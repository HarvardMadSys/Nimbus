"""A caller that streams from the engine itself takes a lease over a Unix
socket. One connection carries all its requests, their decisions and the events
the caller sees on each stream. Only an acquire waits for a reply."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import socket
import struct
import sys
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import msgspec

from llm_nimbus.server.sockets import bind_unix_socket

if TYPE_CHECKING:
    from llm_nimbus.router import Route
    from llm_nimbus.server.service import Service

log = logging.getLogger("nimbus")
VERSION = 1
LENGTH = struct.Struct(">I")
MAX_FRAME = 16 * 1024 * 1024
WRITE_HIGH = 64 * 1024
WRITE_LOW = 16 * 1024
DRAIN_TIMEOUT_S = 30.0
CLOSE_TIMEOUT_S = 5.0
MAX_WRITE_BUFFER_BYTES = 4 * 1024 * 1024
MAX_OUTBOX_FRAMES = 4_096
MAX_CONTROL_BYTES = 4 * 1024 * 1024
MAX_CONTROL_FRAMES = 4_096
MAX_PENDING_ACQUIRES = 4_096


# The tag and the fields in order, with no field names on the wire.


class _Frame(msgspec.Struct, array_like=True, frozen=True, forbid_unknown_fields=True):
    pass


class Hello(_Frame, tag="hello"):
    version: int = VERSION
    boot_id: str = ""
    engine: str = ""


class Admitted(_Frame, tag="admitted"):
    """The decision and cached prefix the router planned with at dispatch."""

    seq: int
    lease_id: str
    request_id: str
    decision: str
    prompt_tokens: int
    cached_tokens_estimated: int
    ttft_left_ms: float
    engine_fields: dict[str, Any]
    expires_mono_ns: int = 0


class Revoked(_Frame, tag="revoked"):
    lease_id: str
    reason: str = "idle_timeout"


class Renewed(_Frame, tag="renewed"):
    lease_ids: list[str]
    expires_mono_ns: int


class DeclinedFrame(_Frame, tag="declined"):
    seq: int
    request_id: str
    decision: str
    ttft_left_ms: float
    deadline_mono_ns: int = 0


class AcquireError(_Frame, tag="error"):
    seq: int
    code: int
    message: str


class Acquire(_Frame, tag="acquire"):
    seq: int
    ids: list[int] | None = None
    prompt_tokens: int | None = None
    prefix_ids: list[int] | None = None
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    tools: list[Any] | None = None
    tool_choice: Any = None
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    session_id: str | None = None
    caller_request_id: str | None = None
    elapsed_ms: float | None = None
    remote_ttft_ms: float | None = None
    remote_ttft_fixed_ms: float | None = None
    remote_ttft_per_token_ms: float | None = None
    nimbus_sim: bool = False
    # The caller sends these straight to the engine. Neither changes the prompt.
    response_format: Any = None
    parallel_tool_calls: bool | None = None
    sent_mono_ns: int = 0


class CancelAcquire(_Frame, tag="cancel_acquire"):
    seq: int


class Sent(_Frame, tag="sent"):
    lease_id: str
    at_mono_ns: int = 0


class FirstToken(_Frame, tag="first_token"):
    lease_id: str
    total_tokens: int = 1
    at_mono_ns: int = 0


class Progress(_Frame, tag="progress"):
    items: list[tuple[str, int]]
    # First and last observations for each count, in the same order.
    spans: list[tuple[int, int]] = []


class Heartbeat(_Frame, tag="heartbeat"):
    lease_ids: list[str]


class Complete(_Frame, tag="complete"):
    lease_id: str
    output_tokens: int | None = None
    cached_tokens_reported: int | None = None
    at_mono_ns: int = 0
    dirty_tokens: int = 0
    first_mono_ns: int = 0
    last_mono_ns: int = 0


class Release(_Frame, tag="release"):
    lease_id: str
    ended: str = "cancelled"
    abort: bool = False
    output_tokens: int | None = None
    first_mono_ns: int = 0
    last_mono_ns: int = 0
    at_mono_ns: int = 0


Reply = Admitted | DeclinedFrame | AcquireError | Revoked | Renewed
Event = (
    Acquire
    | CancelAcquire
    | Sent
    | FirstToken
    | Progress
    | Heartbeat
    | Complete
    | Release
)
EVENTS = msgspec.msgpack.Decoder(Event)
REPLIES = msgspec.msgpack.Decoder(Reply)


def encode(frame: _Frame) -> bytes:
    """One length-prefixed MessagePack array."""
    data = msgspec.msgpack.encode(frame)
    if not 1 <= len(data) <= MAX_FRAME:
        raise ValueError("invalid lease frame length")
    return LENGTH.pack(len(data)) + data


async def read_payload(reader: asyncio.StreamReader) -> bytes:
    """Read one frame, bounding the length before reading its payload."""
    (size,) = LENGTH.unpack(await reader.readexactly(LENGTH.size))
    if not 1 <= size <= MAX_FRAME:
        raise ValueError("invalid lease frame length")
    return await reader.readexactly(size)


# The server -------------------------------------------------------------------


@dataclass(slots=True)
class LeaseEntry:
    """A request from its arrival through its settlement, which can outlive
    the connection when a completion awaits its boundary."""

    owner: _Connection
    request_id: str
    lease_id: str
    routed: asyncio.Future[Route]
    caller_id: str | None
    elapsed_ms: float | None
    remote_ttft_ms: float | None
    ids: Sequence[int] = ()
    prompt_tokens: int = 0
    acquired: asyncio.Task[dict[str, Any]] | None = None
    status: str = "waiting"
    decision: str = ""
    cached_tokens_estimated: int = 0
    dispatch_ms: float = 0.0
    sent_ms: float = math.inf
    cached_tokens_reported: int | None = None
    token_ms: list[float] = field(default_factory=list)
    deadline_ns: int = 0

    @property
    def reported_tokens(self) -> int:
        return len(self.token_ms)

    def observed(self, at_ns: int) -> float:
        """Put a reading of the host's monotonic clock on the driver's clock,
        no earlier than the preceding event and no later than receipt."""
        now_ns = time.monotonic_ns()
        at_ms = self.owner.service.now_ms()
        if 0 < at_ns <= now_ns:
            at_ms -= (now_ns - at_ns) / 1_000_000
        if self.token_ms:
            return max(at_ms, self.token_ms[-1])
        if math.isfinite(self.sent_ms):
            return max(at_ms, self.sent_ms)
        return max(at_ms, self.dispatch_ms)

    def sent(self, at_ms: float) -> None:
        if self.sent_ms == math.inf:
            self.sent_ms = at_ms

    def advance(self, total: int, first_ns: int = 0, last_ns: int = 0) -> bool:
        """Accept a valid count, spreading only new tokens over the interval
        in which the caller saw them."""
        service = self.owner.service
        # Each token costs a timestamp and a driver event.
        if not 1 <= total <= service.profile.model_context:
            return False
        delta = total - self.reported_tokens
        if delta <= 0:
            return True
        last = self.observed(last_ns)
        first = last
        if first_ns and first_ns != last_ns and delta > 1:
            first = self.observed(first_ns)
        self.sent(first)
        self.token_ms = service.driver.tokens(
            self.request_id, delta, observed_ms=first, last_ms=last
        )
        return True

    def complete(self, frame: Complete) -> None:
        """Gather any last tokens into the boundary before the completion."""
        service = self.owner.service
        if (frame.output_tokens is not None and frame.output_tokens < 0) or (
            frame.cached_tokens_reported is not None
            and frame.cached_tokens_reported < 0
        ):
            return
        if frame.dirty_tokens > 0:
            self.advance(frame.dirty_tokens, frame.first_mono_ns, frame.last_mono_ns)
        output = (
            self.reported_tokens if frame.output_tokens is None else frame.output_tokens
        )
        if output > service.profile.model_context:
            log.warning(
                "lease %s reported %d output tokens, limiting to %d",
                self.lease_id,
                output,
                service.profile.model_context,
            )
            output = service.profile.model_context
        self.advance(output, last_ns=frame.at_mono_ns)
        ended_ms = self.observed(frame.at_mono_ns)
        self.sent(ended_ms)
        self.cached_tokens_reported = frame.cached_tokens_reported
        self.status = "completing"
        service.engine.release(self.request_id, prefilled=bool(self.reported_tokens))
        service.driver.complete(self.request_id, output, observed_ms=ended_ms)

    def cancel(
        self, ended: str = "cancelled", abort: bool = False, at_ns: int = 0
    ) -> None:
        """Abort by rid before releasing it, even if Sent is still in transit."""
        if self.status in ("completing", "cancelling"):
            return
        self.status = "cancelling"
        if self.acquired is not None:
            if not self.acquired.done():
                self.acquired.cancel()
            elif not self.acquired.cancelled():
                self.acquired.exception()
        service = self.owner.service
        if abort:
            service.engine.abort(self.request_id)
        service.engine.release(self.request_id, prefilled=bool(self.token_ms))
        service.driver.cancel(self.request_id, observed_ms=self.observed(at_ns))
        service._record(self.request_id, self, ended=ended)

    def expire(self) -> None:
        """Revoke once, whether a report or the watchdog noticed the timeout."""
        log.warning("lease %s expired, cancelling", self.lease_id)
        self.cancel(abort=True)
        self.owner._reply(Revoked(self.lease_id))


class _Connection:
    """The acquires still pending on one socket and the leases it owns."""

    def __init__(self, service: Service, writer: asyncio.StreamWriter) -> None:
        self.service = service
        self.idle_ns = math.ceil(service.lease_idle_timeout_s * 1_000_000_000)
        self.writer = writer
        writer.transport.set_write_buffer_limits(high=WRITE_HIGH, low=WRITE_LOW)
        self.pending: dict[int, asyncio.Task] = {}
        self.draining: asyncio.Task | None = None

    def _reply(self, frame: Hello | Reply) -> None:
        """Acquires finish independently. Give all their writes one drain
        and keep reading cancellations and progress while it waits."""
        if self.writer.is_closing():
            return
        transport = self.writer.transport
        data = encode(frame)
        if transport.get_write_buffer_size() + len(data) > MAX_WRITE_BUFFER_BYTES:
            transport.abort()
            return
        self.writer.write(data)
        if self.draining is None and transport.get_write_buffer_size() >= WRITE_HIGH:
            self.draining = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        try:
            async with asyncio.timeout(DRAIN_TIMEOUT_S):
                await self.writer.drain()
        except OSError:
            self.writer.transport.abort()
        finally:
            self.draining = None

    async def run(self, reader: asyncio.StreamReader) -> None:
        service = self.service
        try:
            self._reply(Hello(VERSION, service.boot_id, service.engine.name))
            while not self.writer.is_closing():
                data = await read_payload(reader)
                try:
                    frame = EVENTS.decode(data)
                except msgspec.ValidationError as error:
                    self._invalid(data, error)
                else:
                    self._receive(frame)
                    del frame
                del data
        except (asyncio.IncompleteReadError, OSError, ValueError, msgspec.MsgspecError):
            pass
        finally:
            self.writer.transport.abort()
            for task in self.pending.values():
                task.cancel()
            await asyncio.gather(*self.pending.values(), return_exceptions=True)
            for entry in list(service.leases.values()):
                if entry.owner is self and entry.status == "active":
                    try:
                        entry.cancel(abort=True)
                    except Exception:
                        log.exception(
                            "failed to cancel disconnected lease %s", entry.lease_id
                        )
            if self.draining is not None:
                await self.draining
            with contextlib.suppress(OSError):
                await self.writer.wait_closed()

    def _invalid(self, data: bytes, error: msgspec.ValidationError) -> None:
        """Recover the seq of a bad acquire and the good items in a bad batch.
        The typed decoder rejects a bool in an integer's place, for instance."""
        match msgspec.msgpack.decode(data):
            case ["acquire", seq, *_] if type(seq) is int:
                self._reply(AcquireError(seq, 400, str(error)))
            case ["progress", list() as items, *rest]:
                spans = rest[0] if rest and isinstance(rest[0], list) else []
                valid, intervals = [], []
                for i, item in enumerate(items):
                    try:
                        key, total = msgspec.convert(item, type=tuple[str, int])
                        span = (
                            msgspec.convert(spans[i], type=tuple[int, int])
                            if i < len(spans)
                            else (0, 0)
                        )
                    except msgspec.ValidationError:
                        continue
                    valid.append((key, total))
                    intervals.append(span)
                self._receive(Progress(valid, intervals))

    def _active(self, lease_id: str, now_ns: int) -> LeaseEntry | None:
        """A request id can recur after a restart. Both boot and owner must match."""
        entry = self.service.leases.get(lease_id.partition(":")[2])
        if (
            entry is not None
            and entry.owner is self
            and entry.lease_id == lease_id
            and entry.status == "active"
        ):
            if entry.deadline_ns and now_ns >= entry.deadline_ns:
                entry.expire()
                return None
            return entry
        return None

    def _receive(self, frame: Event) -> None:
        if isinstance(frame, Acquire):
            seq = frame.seq
            if seq in self.pending:
                self._reply(AcquireError(frame.seq, 400, "duplicate pending seq"))
                return
            if len(self.pending) >= MAX_PENDING_ACQUIRES:
                self._reply(AcquireError(frame.seq, 429, "too many pending acquires"))
                return
            now_ns = time.monotonic_ns()
            arrival_ms = self.service.now_ms()
            wire_ms = (
                (now_ns - frame.sent_mono_ns) / 1_000_000
                if 0 < frame.sent_mono_ns <= now_ns
                else 0.0
            )
            task = asyncio.create_task(self._acquire(frame, arrival_ms, wire_ms))
            self.pending[seq] = task
            task.add_done_callback(lambda _: self.pending.pop(seq, None))
            return
        if isinstance(frame, CancelAcquire):
            if task := self.pending.get(frame.seq):
                task.cancel()
            return

        now_ns = time.monotonic_ns()
        renewed: dict[str, LeaseEntry] = {}
        if isinstance(frame, Progress):
            for i, (lease_id, total) in enumerate(frame.items):
                if entry := self._active(lease_id, now_ns):
                    span = frame.spans[i] if i < len(frame.spans) else (0, 0)
                    if entry.advance(total, *span):
                        renewed[lease_id] = entry
        elif isinstance(frame, Heartbeat):
            for lease_id in frame.lease_ids:
                if entry := self._active(lease_id, now_ns):
                    renewed[lease_id] = entry
        elif entry := self._active(frame.lease_id, now_ns):
            if isinstance(frame, Sent):
                entry.sent(entry.observed(frame.at_mono_ns))
                renewed[entry.lease_id] = entry
            elif isinstance(frame, FirstToken):
                if entry.advance(frame.total_tokens, last_ns=frame.at_mono_ns):
                    renewed[entry.lease_id] = entry
            elif isinstance(frame, Complete):
                entry.complete(frame)
            elif isinstance(frame, Release) and frame.ended in ("cancelled", "failed"):
                if frame.output_tokens is not None:
                    entry.advance(
                        frame.output_tokens,
                        frame.first_mono_ns,
                        frame.last_mono_ns or frame.at_mono_ns,
                    )
                entry.cancel(frame.ended, frame.abort, frame.at_mono_ns)
        if self.idle_ns > 0 and renewed:
            deadline = now_ns + self.idle_ns
            for entry in renewed.values():
                entry.deadline_ns = deadline
            self._reply(Renewed(list(renewed), deadline))

    async def _acquire(
        self, request: Acquire, arrival_ms: float, wire_ms: float
    ) -> None:
        """A prompt can take a worker thread and a decision can wait.
        Keep reading the other streams, including this acquire's cancellation."""
        service = self.service
        seq = request.seq
        try:
            elapsed = request.elapsed_ms
            if elapsed is not None and not 0 <= elapsed < math.inf:
                raise ValueError("elapsed_ms must be finite and nonnegative")
            received_ms = arrival_ms - wire_ms - (elapsed or 0.0)
            prompt, ids, remote = await service.prepare_lease(request)
        except (ValueError, TypeError) as error:
            self._reply(AcquireError(seq, 400, str(error)))
            return
        except Exception as error:
            log.exception("could not prepare lease prompt")
            self._reply(AcquireError(seq, 500, str(error)))
            return

        if service.stopping:
            self._reply(AcquireError(seq, 503, "the router is stopping"))
            return
        await service.wait_for_flush()
        if service.stopping:
            self._reply(AcquireError(seq, 503, "the router is stopping"))
            return
        request_id = service.next_request_id()
        entry = LeaseEntry(
            self,
            request_id,
            f"{service.boot_id}:{request_id}",
            service.loop.create_future(),
            request.caller_request_id,
            elapsed,
            remote,
            ids=ids,
            prompt_tokens=prompt,
        )
        try:
            now_ms = service.now_ms()
            service.leases[request_id] = entry
            cached = service.engine.claim(request_id, ids, prompt)
            service.driver.arrive(
                request_id,
                prompt,
                session_id=request.session_id,
                max_new_tokens=None if request.nimbus_sim else request.max_tokens,
                cached_tokens=min(prompt, cached),
                received_ms=received_ms,
                output_limit=request.max_tokens,
                remote_ttft_ms=remote,
                now_ms=now_ms,
            )
            del request, ids
            if await entry.routed == "remote":
                decline = service._decline(request_id, entry)
                # A very large elapsed_ms can put the deadline outside uint64.
                deadline = time.monotonic_ns() + decline.ttft_left_ms * 1_000_000
                self._reply(
                    DeclinedFrame(
                        seq,
                        request_id,
                        decline.decision,
                        decline.ttft_left_ms,
                        round(deadline) if 0 < deadline < 2**64 else 0,
                    )
                )
                return

            state = service.driver.requests[request_id]
            assert entry.acquired is not None
            fields = await entry.acquired
            if self.idle_ns > 0:
                entry.deadline_ns = time.monotonic_ns() + self.idle_ns
            admitted = Admitted(
                seq,
                entry.lease_id,
                request_id,
                entry.decision,
                prompt,
                entry.cached_tokens_estimated,
                state.ttft_deadline_ms - service.now_ms(),
                fields,
                entry.deadline_ns,
            )
            self._reply(admitted)
            entry.status = "active"
        except asyncio.CancelledError:
            entry.cancel()
            raise
        except Exception as error:
            log.exception("lease %s failed", request_id)
            if request_id in service.driver.requests:
                entry.cancel("failed")
            else:
                service.engine.release(request_id)
                service.leases.pop(request_id, None)
            self._reply(AcquireError(seq, 500, str(error)))


class LeaseServer:
    """The service's Unix listener, its open connections and the idle check."""

    def __init__(self, service: Service) -> None:
        self.service = service
        self.bound = contextlib.ExitStack()
        self.sock: socket.socket
        self.listener: asyncio.Server | None = None
        self.connections: dict[asyncio.StreamWriter, asyncio.Task] = {}
        self.watchdog: asyncio.Task | None = None
        self.stopping = False

    def bind(self) -> None:
        """Reserve the path before the service probes the engine."""
        path = self.service.lease_socket
        self.sock = (
            path
            if isinstance(path, socket.socket)
            else self.bound.enter_context(bind_unix_socket(Path(path)))
        )

    async def start(self) -> None:
        """Accept connections once the engine and driver are ready."""
        # bind_unix_socket owns cleanup, including when the path is replaced.
        options = {"cleanup_socket": False} if sys.version_info >= (3, 13) else {}
        self.listener = await asyncio.start_unix_server(
            self._accept, sock=self.sock, **options
        )
        if self.service.lease_idle_timeout_s > 0:
            self.watchdog = asyncio.create_task(self._watch())

    def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self.stopping:
            writer.close()
            return
        task = asyncio.create_task(_Connection(self.service, writer).run(reader))
        self.connections[writer] = task
        task.add_done_callback(lambda _: self.connections.pop(writer))

    async def _watch(self) -> None:
        timeout = self.service.lease_idle_timeout_s
        while True:
            await asyncio.sleep(min(1.0, timeout / 2))
            now = time.monotonic_ns()
            for entry in list(self.service.leases.values()):
                if entry.status == "active" and now >= entry.deadline_ns:
                    entry.expire()

    async def stop(self) -> None:
        """Close every connection, which cancels what it still owns."""
        self.stopping = True
        try:
            if self.listener is not None:
                self.listener.close()
            if self.watchdog is not None:
                self.watchdog.cancel()
            for writer in self.connections:
                writer.transport.abort()
            for result in await asyncio.gather(
                *self.connections.values(), return_exceptions=True
            ):
                if isinstance(result, Exception):
                    log.exception("lease connection task failed", exc_info=result)
            if self.listener is not None:
                await self.listener.wait_closed()
            if self.watchdog is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await self.watchdog
        finally:
            self.bound.close()


# The caller -------------------------------------------------------------------


class LeaseClient:
    """One persistent connection, used as an async context or opened with
    connect(). Each acquire waits only for its own decision."""

    def __init__(self, path: Path | str) -> None:
        self.path = path
        self.hello: Hello
        self.writer: asyncio.StreamWriter | None = None
        self._reader: asyncio.Task | None = None
        self._seq = 0
        self._closing = False
        self._pending: dict[
            int, asyncio.Future[ClientLease | DeclinedFrame | AcquireError]
        ] = {}
        self._leases: dict[str, ClientLease] = {}
        self._outbox: deque[tuple[bytes, str | None, bool]] = deque()
        self._queued_starts: Counter[str] = Counter()
        self._acquire_bytes = self._control_bytes = self._control_frames = 0
        self._dirty_progress: dict[str, tuple[int, int, int]] = {}
        self._dirty_heartbeats: set[str] = set()
        self._flush_handle: asyncio.Handle | None = None
        self._drain_task: asyncio.Task | None = None

    @classmethod
    async def connect(cls, path: Path | str) -> Self:
        """Open a connection and read the engine and the router's boot id."""
        return await cls(path).__aenter__()

    async def __aenter__(self) -> Self:
        if self.writer is not None:
            raise RuntimeError("lease client already opened")
        reader, self.writer = await asyncio.open_unix_connection(self.path)
        self.writer.transport.set_write_buffer_limits(high=WRITE_HIGH, low=WRITE_LOW)
        try:
            self.hello = msgspec.msgpack.decode(await read_payload(reader), type=Hello)
            if self.hello.version != VERSION:
                raise ValueError(
                    f"unsupported lease protocol version {self.hello.version}"
                )
        except (asyncio.IncompleteReadError, msgspec.MsgspecError) as error:
            await self.close()
            raise ConnectionError(f"lease handshake failed: {error}") from error
        except BaseException:
            await self.close()
            raise
        self._reader = asyncio.create_task(self._read_replies(reader))
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self, timeout: float = CLOSE_TIMEOUT_S) -> None:
        """Report the last counts before EOF, giving the peer up to timeout seconds."""
        if self.writer is None:
            return
        try:
            if self._reader is None or self._reader.done():
                return
            async with asyncio.timeout(timeout):
                if not self._closing and not self.writer.is_closing():
                    self._closing = True
                    if self._flush_handle is not None:
                        self._flush_handle.cancel()
                    self._flush()
                    if self._drain_task is not None:
                        await asyncio.shield(self._drain_task)
                    await self.writer.drain()
                    if not self.writer.is_closing():
                        self.writer.write_eof()
                await asyncio.shield(self._reader)
        except (TimeoutError, OSError):
            pass
        finally:
            self.writer.transport.abort()
            tasks = [t for t in (self._drain_task, self._reader) if t is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            with contextlib.suppress(OSError):
                await self.writer.wait_closed()

    async def _read_replies(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                reply = REPLIES.decode(await read_payload(reader))
                if isinstance(reply, Renewed):
                    for key in reply.lease_ids:
                        if lease := self._leases.get(key):
                            lease.expires_mono_ns = reply.expires_mono_ns
                    continue
                if isinstance(reply, Revoked):
                    if lease := self._leases.get(reply.lease_id):
                        lease._forget()
                    continue
                pending = self._pending.get(reply.seq)
                if pending is not None and not pending.done():
                    if isinstance(reply, Admitted):
                        # A revocation can arrive before acquire wakes.
                        lease = ClientLease(self, reply)
                        self._leases[reply.lease_id] = lease
                        pending.set_result(lease)
                    else:
                        pending.set_result(reply)
                elif isinstance(reply, Admitted) and not self._closing:
                    # Admission crossed a cancellation on the wire.
                    self._send(Release(reply.lease_id, abort=True))
        except (
            asyncio.CancelledError,
            asyncio.IncompleteReadError,
            OSError,
            ValueError,
            msgspec.MsgspecError,
        ) as error:
            for pending in self._pending.values():
                if not pending.done():
                    pending.set_exception(
                        ConnectionError(f"lease connection lost: {error}")
                    )
            if isinstance(error, asyncio.CancelledError):
                raise
        finally:
            self.writer.transport.abort()
            if self._flush_handle is not None:
                self._flush_handle.cancel()
            self._leases.clear()
            self._outbox.clear()
            self._queued_starts.clear()
            self._acquire_bytes = self._control_bytes = self._control_frames = 0
            self._dirty_progress.clear()
            self._dirty_heartbeats.clear()

    @property
    def is_open(self) -> bool:
        """Whether this connection can still carry requests and reports."""
        return (
            not self._closing
            and self.writer is not None
            and not self.writer.is_closing()
        )

    def _check_open(self) -> None:
        if not self.is_open:
            raise ConnectionError("lease connection closed")

    async def _send_acquire(self, request: Acquire) -> None:
        self._check_open()
        data = encode(request)
        while self._drain_task is not None:
            if len(self._outbox) >= MAX_OUTBOX_FRAMES:
                raise BufferError("lease outbox full")
            # A single valid acquire can exceed the usual byte budget.
            if (
                not self._acquire_bytes
                or self._acquire_bytes + len(data) <= MAX_WRITE_BUFFER_BYTES
            ):
                break
            await asyncio.shield(self._drain_task)
            self._check_open()
        self._send(request, data)

    def _send(self, frame: _Frame, data: bytes | None = None) -> None:
        """Write discrete events in order. Only a slow peer needs a queue."""
        self._check_open()
        if data is None:
            data = encode(frame)
        if self._drain_task is None:
            self.writer.write(data)
            if self.writer.transport.get_write_buffer_size() > WRITE_HIGH:
                self._drain_task = asyncio.create_task(self._drain())
            return
        # Keep one wire order, but reserve room for other streams to end.
        acquire = isinstance(frame, Acquire)
        if acquire:
            self._acquire_bytes += len(data)
        elif (
            self._control_frames >= MAX_CONTROL_FRAMES
            or self._control_bytes + len(data) > MAX_CONTROL_BYTES
        ):
            self.writer.transport.abort()
            raise ConnectionError("lease outbox full")
        else:
            self._control_frames += 1
            self._control_bytes += len(data)
        start = frame.lease_id if isinstance(frame, (Sent, FirstToken)) else None
        if start is not None:
            self._queued_starts[start] += 1
        self._outbox.append((data, start, acquire))

    async def _drain(self) -> None:
        try:
            while True:
                async with asyncio.timeout(DRAIN_TIMEOUT_S):
                    await self.writer.drain()
                if self.writer.is_closing() or self._write_ready():
                    return
        except OSError:
            self.writer.transport.abort()
        finally:
            self._drain_task = None

    def _schedule(self) -> None:
        if self._flush_handle is None and self._drain_task is None:
            self._flush_handle = asyncio.get_running_loop().call_soon(self._flush)

    def _flush(self) -> None:
        self._flush_handle = None
        if self._drain_task is not None or self.writer.is_closing():
            return
        if not self._write_ready():
            self._drain_task = asyncio.create_task(self._drain())

    def _write_ready(self) -> bool:
        """Leave counts and heartbeats in place until the socket takes them.
        A completion or release can still fold its own count into its frame."""
        batch = True
        while self.writer.transport.get_write_buffer_size() <= WRITE_HIGH:
            if self._dirty_heartbeats:
                data = encode(Heartbeat(list(self._dirty_heartbeats)))
                self._dirty_heartbeats.clear()
            elif self._dirty_progress and (batch or not self._outbox):
                # Pass unrelated writes, but never the same stream's Sent or
                # FirstToken. Batch the rest on the next drain or at queue end.
                batch = False
                items, spans = [], []
                blocked = {}
                for key, update in self._dirty_progress.items():
                    if key in self._queued_starts:
                        blocked[key] = update
                        continue
                    total, first, last = update
                    items.append((key, total))
                    spans.append((first, last))
                self._dirty_progress = blocked
                if not items:
                    continue
                data = encode(Progress(items, spans))
            elif self._outbox:
                data, start, acquire = self._outbox.popleft()
                if start is not None:
                    self._queued_starts[start] -= 1
                    if not self._queued_starts[start]:
                        del self._queued_starts[start]
                if acquire:
                    self._acquire_bytes -= len(data)
                else:
                    self._control_frames -= 1
                    self._control_bytes -= len(data)
            else:
                return True
            self.writer.write(data)
        return False

    async def acquire(
        self, **fields: Any
    ) -> ClientLease | DeclinedFrame | AcquireError:
        """Give the fields of Acquire apart from seq and sent_mono_ns. A decline
        or error gives its reason, an admission a lease on this connection."""
        self._seq += 1
        seq = self._seq
        try:
            request = Acquire(seq, **fields, sent_mono_ns=time.monotonic_ns())
            await self._send_acquire(request)
        except (OverflowError, ValueError) as error:
            return AcquireError(seq, 400, str(error))
        except BufferError as error:
            return AcquireError(seq, 429, str(error))
        # A cancellation while waiting for room has nothing to cancel on the wire.
        pending = asyncio.get_running_loop().create_future()
        self._pending[seq] = pending
        try:
            reply = await pending
            if isinstance(reply, DeclinedFrame) and reply.deadline_mono_ns > 0:
                return DeclinedFrame(
                    reply.seq,
                    reply.request_id,
                    reply.decision,
                    (reply.deadline_mono_ns - time.monotonic_ns()) / 1_000_000,
                    reply.deadline_mono_ns,
                )
            if isinstance(reply, ClientLease) and reply.expired:
                reply._forget()
                with contextlib.suppress(OSError):
                    self._send(Release(reply.lease_id))
                return AcquireError(seq, 408, "lease expired before use")
            return reply
        except asyncio.CancelledError:
            with contextlib.suppress(OSError):
                self._send(CancelAcquire(seq))
                # The reader may have received the lease before this task woke.
                if (
                    pending.done()
                    and not pending.cancelled()
                    and not pending.exception()
                ):
                    reply = pending.result()
                    if isinstance(reply, ClientLease):
                        reply.release(abort=True)
            raise
        finally:
            self._pending.pop(seq)

    def heartbeat(self, lease_ids: list[str]) -> None:
        """Keep quiet streams, such as long prefills, alive."""
        self._check_open()
        for key in lease_ids:
            if key in self._leases:
                self._dirty_heartbeats.add(key)
        self._schedule()


class ClientLease:
    """An admission and the events its caller reports as it streams."""

    def __init__(self, client: LeaseClient, admitted: Admitted) -> None:
        self.client = client
        self.admitted = admitted
        self.lease_id = admitted.lease_id
        self.request_id = admitted.request_id
        self.decision = admitted.decision
        self.prompt_tokens = admitted.prompt_tokens
        self.cached_tokens_estimated = admitted.cached_tokens_estimated
        self.ttft_left_ms = admitted.ttft_left_ms
        self.engine_fields = admitted.engine_fields
        self.expires_mono_ns = admitted.expires_mono_ns
        # Deduct even the time the grant spent on its way here.
        self._idle_ns = max(0, self.expires_mono_ns - time.monotonic_ns())
        self._sent = False
        self._settled = False
        self._total = 0
        self._heartbeat_task: asyncio.Task[None] | None = None

    @property
    def _send_guard_ns(self) -> int:
        return 0 if self._sent else min(self._idle_ns // 5, 50_000_000)

    @property
    def is_open(self) -> bool:
        """Whether the router still holds this grant on an open connection."""
        return self.lease_id in self.client._leases and self.client.is_open

    @property
    def expired(self) -> bool:
        """Whether the caller must no longer start a stream on this grant."""
        return not self.is_open or (
            self.expires_mono_ns > 0
            and time.monotonic_ns() >= self.expires_mono_ns - self._send_guard_ns
        )

    async def __aenter__(self) -> Self:
        if self._idle_ns > 0 and self._heartbeat_task is None:
            self._heartbeat_task = asyncio.create_task(self._keep_alive())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        if not self._settled:
            cancelled = exc_type is None or issubclass(
                exc_type, (asyncio.CancelledError, GeneratorExit)
            )
            with contextlib.suppress(OSError):
                self.release(
                    ended="cancelled" if cancelled else "failed",
                    abort=True,
                )
        await self._stop_heartbeat()

    async def _keep_alive(self) -> None:
        interval = max(0.001, self._idle_ns / 3_000_000_000)
        while self.is_open:
            await asyncio.sleep(interval)
            if self.is_open:
                with contextlib.suppress(OSError):
                    self.heartbeat()

    async def _stop_heartbeat(self) -> None:
        task = self._heartbeat_task
        self._heartbeat_task = None
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _forget(self) -> None:
        self._settled = True
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
        self.client._leases.pop(self.lease_id, None)
        self.client._dirty_progress.pop(self.lease_id, None)
        self.client._dirty_heartbeats.discard(self.lease_id)

    def sent(self) -> None:
        """Call just before writing the request to the engine."""
        if self.expired:
            raise ConnectionError("lease expired")
        self.client._send(Sent(self.lease_id, time.monotonic_ns()))
        self._sent = True

    def observe(self, produced_tokens: int = 0) -> int:
        """Check that the grant is still active, report any newly produced
        tokens, and return the running output token total."""
        if type(produced_tokens) is not int or produced_tokens < 0:
            raise ValueError("produced_tokens must be a nonnegative integer")
        self.client._check_open()
        if not self.is_open:
            raise ConnectionError("lease revoked")
        if self.expired:
            raise ConnectionError("lease expired")
        if produced_tokens:
            total = self._total + produced_tokens
            if self._total == 0:
                self.first_token(total)
            else:
                self.progress(total)
        return self._total

    def first_token(self, total_tokens: int = 1) -> None:
        """Report the first token at once, even in a chunk of several."""
        if type(total_tokens) is not int or not 1 <= total_tokens < 2**64:
            raise ValueError("total_tokens must be a positive uint64")
        self.client._check_open()
        if not self.is_open:
            return
        self.client._send(FirstToken(self.lease_id, total_tokens, time.monotonic_ns()))
        self._sent = True
        self._total = max(self._total, total_tokens)

    def progress(self, total_tokens: int) -> None:
        """The running count. One frame carries every stream's latest count
        at the end of this turn of the loop."""
        if type(total_tokens) is not int or not 1 <= total_tokens < 2**64:
            raise ValueError("total_tokens must be a positive uint64")
        client = self.client
        client._check_open()
        if total_tokens <= self._total or not self.is_open:
            return
        self._total = total_tokens
        now = time.monotonic_ns()
        previous = client._dirty_progress.get(self.lease_id)
        first = previous[1] if previous else now
        client._dirty_progress[self.lease_id] = (total_tokens, first, now)
        client._schedule()

    def heartbeat(self) -> None:
        """Keep this lease alive while the engine is quiet."""
        self.client.heartbeat([self.lease_id])

    def complete(
        self,
        output_tokens: int | None = None,
        cached_tokens_reported: int | None = None,
    ) -> None:
        """Report the engine's counts, folding in this turn's last tokens."""
        for count in (output_tokens, cached_tokens_reported):
            if count is not None and (type(count) is not int or not 0 <= count < 2**64):
                raise ValueError("a token count must be a nonnegative uint64")
        if self._settled:
            return
        self.client._check_open()
        now = time.monotonic_ns()
        dirty, first, last = self.client._dirty_progress.get(self.lease_id, (0, 0, 0))
        if dirty and output_tokens is None:
            output_tokens = self._total
        self._forget()
        self.client._send(
            Complete(
                self.lease_id,
                output_tokens,
                cached_tokens_reported,
                at_mono_ns=now,
                dirty_tokens=dirty,
                first_mono_ns=first,
                last_mono_ns=last,
            )
        )

    def release(self, ended: str = "cancelled", abort: bool = False) -> None:
        """Give up the lease, asking the router to abort the engine's request
        where closing the stream would leave it running."""
        if ended not in ("cancelled", "failed"):
            raise ValueError("ended must be cancelled or failed")
        if self._settled:
            return
        now = time.monotonic_ns()
        _, first, last = self.client._dirty_progress.get(self.lease_id, (0, 0, 0))
        self._forget()
        self.client._send(
            Release(
                self.lease_id,
                ended,
                abort,
                self._total,
                first_mono_ns=first,
                last_mono_ns=last,
                at_mono_ns=now,
            )
        )
