"""python -m llm_nimbus.server: serve the router in front of an engine. It takes
what the engine can serve within the SLOs and declines the rest back to its caller,
which sends them to a remote route of its own."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import math
import sys
from contextlib import ExitStack
from pathlib import Path

import uvicorn

from llm_nimbus.engines.sglang_events import valid_endpoint
from llm_nimbus.policies import POLICIES
from llm_nimbus.profile import Profile
from llm_nimbus.server.engines import ENGINES
from llm_nimbus.server.service import REMOTE_TTFT_HEADER, Service, create_app
from llm_nimbus.server.sockets import bind_unix_socket
from llm_nimbus.server.telemetry import Telemetry
from llm_nimbus.server.tokenizer import Tokenizer
from llm_nimbus.server.upstream import Upstream

log = logging.getLogger("nimbus")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m llm_nimbus.server",
        description="Serve an OpenAI-compatible endpoint in front of a local engine "
        "that decides, under TTFT and TPOT SLOs, whether the engine takes each "
        "request: one it does not take is declined back to the caller, with "
        "status 409, to send to a remote route of its own.",
    )
    parser.add_argument(
        "--listen",
        default="127.0.0.1:8000",
        help="host:port, [IPv6]:port or unix://path to bind",
    )
    parser.add_argument(
        "--lease-socket",
        help="Unix socket path for callers that stream from SGLang themselves",
    )
    parser.add_argument(
        "--lease-idle-timeout",
        type=float,
        default=300.0,
        help="seconds without a report before a lease is cancelled, 0 to turn off",
    )
    parser.add_argument(
        "--policy", default="certified_commit", choices=sorted(POLICIES)
    )
    parser.add_argument(
        "--engine",
        default="sglang",
        choices=sorted(ENGINES),
        help="engine kind, for its startup check, load snapshots, and cache events",
    )
    parser.add_argument("--engine-url", required=True)
    parser.add_argument(
        "--qwen4-tokenizer-package",
        metavar="PACKAGE",
        help="import the native Qwen4 tokenizer and encoder from this trusted local Python package",
    )
    parser.add_argument(
        "--tokenizer-cache-mib",
        type=int,
        default=128,
        help="MiB for reusing tokenized chat prefixes, 0 to disable",
    )
    parser.add_argument(
        "--kv-events-endpoint",
        default=None,
        help="ZMQ endpoint for SGLang's cache events, in place of the one "
        "/server_info reports, as across a port forward or a container bridge",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="profile file: the engine's step model and margins, the SLO, and the "
        "remote route's stream interval, margin, and, for callers that send no "
        f"{REMOTE_TTFT_HEADER} header, its latency line",
    )
    parser.add_argument(
        "--telemetry",
        type=Path,
        default=None,
        help="JSONL file for per-request records",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.5,
        help="seconds between load snapshots",
    )
    parser.add_argument(
        "--quiet-requests", action="store_true", help="hide per-request log messages"
    )
    args = parser.parse_args(argv)
    if any(ord(c) < 32 or ord(c) == 127 for c in args.listen):
        parser.error("--listen must contain no control characters")
    if args.listen.startswith("unix://"):
        path = args.listen.removeprefix("unix://")
        if not path.strip() or path.endswith("/") or path.split("/")[-1] in {".", ".."}:
            parser.error("--listen unix:// needs a socket path")
    else:
        if any(c.isspace() for c in args.listen):
            parser.error("--listen must contain no whitespace")
        host, colon, port = args.listen.rpartition(":")
        if not colon or "/" in host or not port.isascii() or not port.isdigit():
            parser.error("--listen must be host:port or unix://path")
        bracketed = host.startswith("[") and host.endswith("]")
        bare = host[1:-1] if bracketed else host
        if "[" in bare or "]" in bare:
            parser.error("--listen needs a valid host")
        if bracketed or ":" in bare:
            try:
                ipaddress.IPv6Address(bare)
            except ValueError:
                parser.error("--listen needs a valid host")
        try:
            number = int(port)
        except ValueError:
            number = -1
        if not 0 <= number <= 65_535:
            parser.error("--listen needs a port from 0 to 65535")
    if args.lease_socket is not None:
        if args.engine != "sglang":
            parser.error("--lease-socket is only for --engine sglang")
        path = args.lease_socket
        if (
            not path.strip()
            or path.endswith("/")
            or "://" in path
            or any(ord(c) < 32 or ord(c) == 127 for c in path)
            or path.split("/")[-1] in {".", ".."}
        ):
            parser.error("--lease-socket needs a socket path")
        args.lease_socket = Path(path)
        if args.listen.startswith("unix://") and (
            Path(args.listen.removeprefix("unix://")).resolve()
            == args.lease_socket.resolve()
        ):
            parser.error("--lease-socket and --listen need separate sockets")
    if not 0 <= args.lease_idle_timeout < math.inf:
        parser.error("--lease-idle-timeout must be finite and nonnegative")
    if args.tokenizer_cache_mib < 0:
        parser.error("--tokenizer-cache-mib must be nonnegative")
    if args.kv_events_endpoint is not None:
        if args.engine != "sglang":
            parser.error("--kv-events-endpoint is only for --engine sglang")
        if not valid_endpoint(args.kv_events_endpoint, allow_inproc=False):
            parser.error(
                "--kv-events-endpoint must be a tcp:// or ipc:// ZMQ "
                f"endpoint, not {args.kv_events_endpoint!r}"
            )
    return args


def _service(args: argparse.Namespace, profile: Profile) -> Service:
    upstream = Upstream(args.engine_url)
    engine = (
        ENGINES[args.engine](upstream, kv_events_endpoint=args.kv_events_endpoint)
        if args.engine == "sglang"
        else ENGINES[args.engine](upstream)
    )
    return Service(
        profile,
        engine,
        Tokenizer(
            profile.name,
            qwen4_package=args.qwen4_tokenizer_package,
            cache_bytes=args.tokenizer_cache_mib * 1024**2,
            precompute_hashes=args.engine == "sglang",
        ),
        Telemetry(args.telemetry),
        policy=args.policy,
        model=profile.name,
        poll_interval_s=args.poll_interval,
        lease_socket=args.lease_socket,
        lease_idle_timeout_s=args.lease_idle_timeout,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    logging.getLogger("nimbus.requests").setLevel(
        logging.WARNING if args.quiet_requests else logging.INFO
    )
    profile = Profile.read(args.profile)
    if not (profile.slo.ttft_fixed_ms or profile.slo.ttft_per_token_ms):
        sys.exit(
            f"{args.profile} gives no TTFT budget; fill in its slo section before "
            "serving"
        )
    if not (profile.provider.ttft_fixed_ms or profile.provider.ttft_per_input_token_ms):
        log.warning(
            "%s gives the provider no latency line: every request must give its "
            "remote route's first-token latency in %s, and one without it gets a "
            "400",
            args.profile,
            REMOTE_TTFT_HEADER,
        )

    with ExitStack() as stack:
        if args.listen.startswith("unix://"):
            path = Path(args.listen.removeprefix("unix://"))
            try:
                sock = stack.enter_context(bind_unix_socket(path))
            except OSError as error:
                sys.exit(f"cannot bind Unix socket {path}: {error}")
            # Give Uvicorn only the descriptor so it never unlinks the path.
            listen = {"fd": sock.fileno()}
        else:
            host, _, port = args.listen.rpartition(":")
            if host.startswith("[") and host.endswith("]"):
                host = host[1:-1]
            listen = {"host": host or "127.0.0.1", "port": int(port)}
        if args.lease_socket is not None:
            try:
                args.lease_socket = stack.enter_context(
                    bind_unix_socket(args.lease_socket)
                )
            except OSError as error:
                sys.exit(f"cannot bind Unix socket {args.lease_socket}: {error}")
        uvicorn.run(
            create_app(_service(args, profile)),
            **listen,
            log_level="info",
            access_log=False,
        )


if __name__ == "__main__":
    main()
