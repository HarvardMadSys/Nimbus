"""The subscriber to the cache events an SGLang engine publishes over ZMQ, which
feeds the mirror (sglang.py): for a host in front of an SGLang engine, on an
asyncio event loop. Needs pyzmq and msgspec, the sglang extra.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import time
from collections.abc import Mapping
from typing import Any

import msgspec
import zmq
import zmq.asyncio

from llm_nimbus.engines.sglang import CacheMirror

# The router's logger still, whose tests read these messages.
log = logging.getLogger("nimbus")


def publisher_binds(config: Mapping[str, Any]) -> bool:
    """Whether SGLang's event publisher binds its endpoint, for subscribers to
    connect to, rather than connecting to it, as for a collector that binds: as
    `bind` says, or when it is unset, for a wildcard host, IPC, or in-process
    endpoint (its ZmqEventPublisher)."""
    if config.get("bind") is not None:
        return bool(config["bind"])
    endpoint = config.get("endpoint", "tcp://*:5557")
    return (
        "*" in endpoint
        or "::" in endpoint
        or "0.0.0.0" in endpoint
        or endpoint.startswith(("ipc://", "inproc://"))
    )


def on_host(endpoint: str, host: str) -> str:
    """A TCP endpoint with a wildcard host replaced by the engine's host."""
    scheme, sep, rest = endpoint.partition("://")
    address, colon, port = rest.rpartition(":")
    if (
        scheme != "tcp"
        or not sep
        or not colon
        or not host
        or address not in ("*", "0.0.0.0", "::", "[::]")
    ):
        return endpoint
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        host = f"[{host}]"
    return f"{scheme}://{host}:{port}"


def valid_endpoint(endpoint: str, *, allow_inproc: bool = True) -> bool:
    """Whether endpoint is a valid tcp://, ipc://, or (when allowed) inproc://
    ZMQ address."""
    schemes = ("tcp", "ipc", "inproc") if allow_inproc else ("tcp", "ipc")
    scheme, sep, rest = endpoint.partition("://")
    if (
        not sep
        or scheme not in schemes
        or not rest.strip()
        or any(ord(c) < 32 or ord(c) == 127 for c in endpoint)
    ):
        return False
    if scheme != "tcp":
        return True
    if any(c.isspace() for c in endpoint):
        return False
    address, colon, port = rest.rpartition(":")
    if not colon or not address or "/" in address or ";" in address:
        return False
    if "[" in address or "]" in address:
        if not (address.startswith("[") and address.endswith("]")):
            return False
        try:
            ipaddress.IPv6Address(address[1:-1])
        except ValueError:
            return False
    elif ":" in address and address != "::":
        return False
    return port.isascii() and port.isdigit() and 1 <= int(port) <= 65_535


async def uses_ipv6(endpoint: str) -> bool:
    """Whether a TCP endpoint needs ZMQ_IPV6: an IPv6 literal, or a hostname that
    resolves only to IPv6, so a dual-stack name such as localhost still reaches
    SGLang's IPv4 publisher."""
    scheme, sep, rest = endpoint.partition("://")
    address, colon, port = rest.rpartition(":")
    if scheme != "tcp" or not sep or not colon or not address:
        return False
    if address.startswith("[") and address.endswith("]"):
        return True
    if address == "::":
        return True
    if address in ("*", "0.0.0.0"):
        return False
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(address).version == 6
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(address, port)
    except OSError:
        return False
    widths = {len(sockaddr) for *_, sockaddr in infos}
    return 4 in widths and 2 not in widths


class CacheEvents(CacheMirror):
    """The mirror, following the events the engine publishes, on the engine's host
    where the publisher binds a wildcard, or at an endpoint the host gives."""

    # Applying events yields to the event loop once it has run this long, across
    # batches as well as within one, so a cutoff that falls due meanwhile sends its
    # request within about this much of its time; a long run of pages is applied in
    # parts of PART_PAGES, so no single step outlasts the budget by much.
    YIELD_S = 0.002

    def __init__(self) -> None:
        super().__init__()
        # The event stream: its socket's task, the batches received, and the last
        # sequence number.
        self.task: asyncio.Task | None = None
        self.batches = 0
        self.last_batch_s: float | None = None
        self.sequence: int | None = None
        self.sequence_gap_resets: int = 0
        # Prefills should produce events even where no prompt is reused.
        self.prefilled = 0
        self.silent_logged = False

    def cache_state(self) -> dict[str, Any]:
        """What has reached the mirror, and how long since the last batch."""
        return {
            "kind": "zmq",
            "subscribed": self.task is not None and not self.task.done(),
            "batches": self.batches,
            "last_batch_age_ms": None
            if self.last_batch_s is None
            else round((time.monotonic() - self.last_batch_s) * 1_000.0, 1),
            "sequence_gap_resets": self.sequence_gap_resets,
            "prefilled": self.prefilled,
            "silent_logged": self.silent_logged,
            "pages": len(self.pages),
        }

    async def subscribe(
        self,
        info: Mapping[str, Any],
        host: str,
        *,
        endpoint: str | None = None,
    ) -> None:
        """Follow the events `--kv-events-config` publishes over ZMQ; without them,
        every prompt counts as uncached. The engine's publisher binds its endpoint
        and the router connects, to `endpoint` when given or to the one the engine
        reports, on the engine's host for a wildcard, as vLLM's and SGLang's
        consumers do; an endpoint SGLang would connect to instead reaches
        no one, which the router logs as an error. A hybrid model counts as many
        state points as the engine has recurrent state slots on the GPU."""
        if endpoint is not None and not valid_endpoint(endpoint):
            raise ValueError(f"invalid cache events endpoint: {endpoint!r}")
        self.page_size = int(info.get("page_size") or 1)
        if info.get("uses_mamba_radix_cache"):
            self.recurrent_model(info)
        config = info.get("kv_events_config")
        if isinstance(config, str):
            config = json.loads(config)
        if not config or config.get("publisher") != "zmq":
            log.warning(
                "the engine publishes no cache events; plans assume nothing is cached"
            )
            return
        published = config.get("endpoint", "tcp://*:5557")
        if not publisher_binds(config):
            log.error(
                "cache events: the engine's publisher connects to %s rather than "
                "listening there, so no event reaches the router and plans assume "
                'nothing is cached; give --kv-events-config "bind": true or a '
                "wildcard endpoint",
                published,
            )
            return
        target = on_host(published if endpoint is None else endpoint, host)
        ipv6 = await uses_ipv6(target)
        socket = zmq.asyncio.Context.instance().socket(zmq.SUB)
        try:
            if ipv6:
                socket.setsockopt(zmq.IPV6, 1)
            socket.setsockopt(zmq.SUBSCRIBE, config.get("topic", "").encode())
            socket.connect(target)
        except Exception:
            socket.close(linger=0)
            raise
        log.info("cache events: subscribed to %s", target)
        self.task = asyncio.create_task(self.follow(socket))

    async def unsubscribe(self) -> None:
        """Stop following the events."""
        if self.task is not None:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task

    async def follow(self, socket: zmq.asyncio.Socket) -> None:
        """Apply every batch the engine publishes: a topic, a sequence number, and
        a msgpack array holding a timestamp and the events; yielding to the event
        loop whenever applying them has run YIELD_S, since batches that queue up
        arrive without the receive itself yielding."""
        deadline = time.perf_counter() + self.YIELD_S
        try:
            while True:
                waited = time.perf_counter()
                frames = await socket.recv_multipart()
                now = time.perf_counter()
                if now - waited >= self.YIELD_S:
                    # The receive waited for the batch, so the loop ran meanwhile.
                    deadline = now + self.YIELD_S
                self.check_sequence(frames[1] if len(frames) >= 3 else b"")
                try:
                    events = msgspec.msgpack.decode(frames[-1])[1]
                    if not isinstance(events, list):
                        raise TypeError("expected a list of cache events")
                except (msgspec.DecodeError, LookupError, TypeError):
                    log.warning(
                        "skipped an unreadable cache event batch", exc_info=True
                    )
                    continue
                if not self.batches:
                    log.info("cache events: the first batch arrived")
                self.batches += 1
                self.last_batch_s = time.monotonic()
                for event in events:
                    try:
                        parts = self.parts(event)
                    except (KeyError, IndexError, TypeError, ValueError):
                        log.warning("skipped an unreadable cache event", exc_info=True)
                        continue
                    for part, run_end in parts:
                        try:
                            self.apply_event(part, run_end=run_end)
                        except (
                            KeyError,
                            IndexError,
                            TypeError,
                            ValueError,
                            OverflowError,
                        ):
                            log.warning(
                                "skipped an unreadable cache event", exc_info=True
                            )
                        if time.perf_counter() >= deadline:
                            self.report_lost()
                            await asyncio.sleep(0)
                            deadline = time.perf_counter() + self.YIELD_S
                self.report_lost()
        finally:
            socket.close(linger=0)

    def check_sequence(self, frame: bytes) -> None:
        """Start the mirror over when batches went missing, since a page they
        removed would stay in it: the publisher drops what a slow subscriber cannot
        take, and numbers its batches from zero again when the engine restarts."""
        if len(frame) != 8:
            return
        number = int.from_bytes(frame, "big", signed=True)
        if self.sequence is not None and number != self.sequence + 1:
            log.warning(
                "cache events: batch %d followed batch %d, so some never arrived; "
                "the mirror starts over",
                number,
                self.sequence,
            )
            self.clear()
            self.sequence_gap_resets += 1
            self.report_lost()
        self.sequence = number
