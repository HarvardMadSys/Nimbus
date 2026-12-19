# llm-nimbus Python API

This page documents the public Python API exported by `llm_nimbus` (base
package, zero runtime dependencies) and its optional extras (`[sglang]`,
`[calibrate]`, `[server]`).

## Top-level exports (`llm_nimbus`)

```python
import llm_nimbus
```

`llm_nimbus.__all__` exports:

| Category | Public names |
| --- | --- |
| Sans-I/O driver | `Delivery`, `Delivered`, `Summary` |
| Asyncio driver | `Nimbus`, `Lease` |
| Profile & model | `Profile`, `StepModel`, `SLO`, `Provider` |
| Core state machine | `Router`, `Policy`, `RequestState`, `Snapshot` |
| Router events | `Arrival`, `FirstToken`, `Step`, `Completion`, `Timer`, `Cancel`, `CacheLost` |
| Router intents | `Dispatch`, `SetTimer` |
| Internal policy action | `Mark` |
| Policies & scoring | `make_policy`, `POLICIES`, `slo_outcome` |
| Offline testing | `ModeledEngine` |

The package version is `llm_nimbus.__version__`, which is not in `__all__`.

## 1. Asyncio driver (`Nimbus` & `Lease`)

### Context-manager interface (`Lease`)

Best for asyncio hosts that can accept one event-loop turn of wakeup latency
for queued requests.

Call `start_driver` once per engine inside a running asyncio loop with the path
to a [calibrated profile with SLOs](../guide/calibration.md). Share the driver across requests.
Your host supplies the tokenized prompt, original request, two async streaming
clients and a `relay` coroutine. Each chunk's `count` is the number of new
tokens on either route. The example assumes 420 ms to the first remote token.
Call `nimbus.close()` at shutdown after all requests finish.

```python
import asyncio
from pathlib import Path

from llm_nimbus import Nimbus, Profile


def start_driver(path):
    profile = Profile.read(Path(path))
    return Nimbus(profile, "certified_commit", loop=asyncio.get_running_loop())


async def serve(nimbus, request_id, prompt_ids, request, engine, provider, relay):
    async with nimbus.lease(
        request_id, prompt_tokens=len(prompt_ids), remote_ttft_ms=420.0
    ) as lease:
        if lease.route == "local":
            stream = engine.stream(prompt_ids)
        else:
            stream = provider.stream(request)
        async for chunk in stream:
            lease.tokens(chunk.count)
            await relay(chunk)
    return lease.summary
```

Leaving the `async with` block settles and releases the request automatically
(marking `failed` on exception or `cancelled` on `asyncio.CancelledError`).

### Callback interface (`Nimbus`)

Used when dispatches must be written on the exact event-loop turn they are
decided (as `llm_nimbus.server` does):

```python
import asyncio

from llm_nimbus import Nimbus


def start_callbacks(profile, handle_dispatch, handle_applied, handle_settled):
    return Nimbus(
        profile,
        "certified_commit",
        on_dispatch=handle_dispatch,
        on_applied=handle_applied,
        on_settled=handle_settled,
        loop=asyncio.get_running_loop(),
    )
```

Call `start_callbacks` on the running event loop. Your host implements
`handle_dispatch(request_id, route)` to dispatch immediately and `handle_applied()`
to run after all intents have been applied.

For a local stream, call `tokens` with each new token count and `complete` at
the end. Wait for `handle_settled(request_ids)`, then call
`settle(request_id, token_ms)` for each ID to get a summary and release it.
Omit `token_ms` to use the arrival times already reported for the local stream.
For delayed reports, pass `observed_ms` on the same monotonic clock as Nimbus.
For tokens collected over an interval, `last_ms` marks the end of the interval.
Use `release(request_id)` if you need no summary.

For a remote stream, call `remote_first_token` at its first token and
`remote_complete` at the end. Settle or release the request as soon as
`remote_complete` or `cancel` returns.

Key methods on `Nimbus`:

- `arrive(request_id, prompt_tokens, *, session_id=None, max_new_tokens=None, cached_tokens=0, received_ms=None, output_limit=None, remote_ttft_ms=None, now_ms=None)`
- `tokens(request_id, count, *, observed_ms=None, last_ms=None) -> list[float]`
- `complete(request_id, output_tokens, *, observed_ms=None)`
- `remote_first_token(request_id)` / `remote_complete(request_id, output_tokens)`
- `cache_lost(request_id, cached_tokens=0)` / `cancel(request_id, *, observed_ms=None)`
- `flush()` delivers the pending token boundary without advancing timers.
- `settle(request_id, token_ms=None, *, ended=None) -> Summary`
- `lease(request_id, prompt_tokens, **fields) -> Lease`, whose fields are `arrive`'s, and `release(request_id)`
- `decision(request_id) -> str`, `snapshot() -> Snapshot`, `requests` (read-only mapping), `completed`, `close()`

`decision`, `Lease.decision`, and `Summary.decision` give why a request took
its route: `admitted` or `committed` for the engine, and `remote_at_arrival`,
`remote_at_cutoff`, `remote_at_latest_start`, or `remote_over_context` for the
provider. The server reports the last four to its caller as `declined_*`.

## 2. Sans-I/O driver (`Delivery`)

For custom event loops, synchronous schedulers, or tests on a caller's
own monotonic clock:

```python
from pathlib import Path

from llm_nimbus import Delivery, Profile


delivery = Delivery(Profile.read(Path("profile.json")), "certified_commit")
now_ms = 0.0
dispatches = delivery.arrive(now_ms, "r1", prompt_tokens=1_200, remote_ttft_ms=400.0)
wake_ms = delivery.next_wake_ms()
```

This example starts a monotonic clock at zero. Write the returned dispatches
immediately in order. When a wake is due, call `delivery.poll(now_ms)`.
If it returns a `Delivered` object, write its `dispatches` and settle or
release each local ID in `settled`.
Check `next_wake_ms()` again before polling the next item. The same cleanup
rules as for callbacks apply after remote completion or cancellation.

`delivery.flush(now_ms)` immediately delivers any gathered boundary regardless
of `step_window_ms`.

## 3. Optional extras

### SGLang cache mirror (`llm-nimbus[sglang]`)

- `llm_nimbus.engines.sglang`: `read_back`, `problems`, `warnings`, `formats_replies`, `CacheMirror`
- `llm_nimbus.engines.sglang_events`: `CacheEvents` (ZMQ subscriber on `asyncio`)

### Calibration (`llm-nimbus[calibrate]`)

- `llm_nimbus.calibrate`: `calibrate()`, `CalibrationError`, `WORKLOAD_SWEEPS`,
  and host protocols `Engine`, `Client`, `Chunk`, `Usage`.

### Admission server (`llm-nimbus[server]`)

- `python -m llm_nimbus.server` (`llm_nimbus.server.service`: `Service`, `create_app`, `Declined`)
- `python -m llm_nimbus.server.calibrate`
- `llm_nimbus.server.leases` provides `LeaseClient`, `ClientLease`, `DeclinedFrame`, and `AcquireError` for [SGLang gateways](../guide/server.md).
- `llm_nimbus.server.telemetry`: `Record`, `Telemetry`, `LatencyReadings`, `latency_readings`
