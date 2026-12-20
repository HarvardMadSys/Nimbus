# Integration Guide

Nimbus decides whether and when the local engine can serve a request.
Your application or gateway keeps the provider credentials and handles
remote requests. You can [run Nimbus as a service](#standalone) or
[embed it in your gateway or engine](#embed).

## Standalone { #standalone }

### Connect over HTTP { #http }

Start Nimbus beside [SGLang](sglang.md) or [llama.cpp](llama-cpp.md).
Point the gateway's local route at Nimbus (`http://127.0.0.1:8000/v1` in these
guides). Match the port to the one you set with `--listen`. Keep the original
request and send it with `stream: true`.

| Response | Gateway action |
| --- | --- |
| `200` | Relay the local SSE stream. Surface any subsequent stream error to the caller. |
| `409` with `error.type == "nimbus_declined"` | Send the original request to your provider once. Use only the provider's headers. |
| Other `409`, `400`, timeout or disconnect | Handle the error. None of these establishes that Nimbus declined the request. |

[standalone.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py)
implements this contract with two separate HTTP clients. After a successful
local streaming test, set `PROVIDER_API_KEY` in the application environment.
Run the following command from the [repository root](installation.md#run-a-simulation) with
`httpx` installed (included in `[server]`). Replace the provider URL and use
a model name accepted by both endpoints. A fallback can incur charges.

```bash
python -m examples.standalone --model Qwen/Qwen3.6-35B-A3B-FP8 \
  --provider https://provider.example/v1
```

If the request waited at the gateway, report that time in
[`X-Nimbus-Elapsed-Ms`](server.md#request-headers). Pass a live estimate of
provider latency in `X-Nimbus-Remote-TTFT-Ms` when available.

### Stream directly from SGLang { #leases }

A gateway on the same host can request admission over a Unix socket and
read the response directly from SGLang over HTTP. Reuse one
[`LeaseClient`](../reference/leases.md) per worker.
Only `DeclinedFrame` signals overflow. Handle `AcquireError` as an error.
Use HTTP admission for llama.cpp.

## Gateway and Engine { #embed }

Call [`Nimbus.lease()`](../reference/api.md) in your own process. Share one `Nimbus` instance per
engine on one asyncio event loop. Both examples use synthetic streams and
run offline.

| Where Nimbus runs | When `lease.route == "remote"` |
| --- | --- |
| [Gateway](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/gateway.py) | Open the provider stream and report new tokens just as you would for a local stream. |
| [Engine HTTP server](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/engine.py) | Return `409 nimbus_declined` before generation. The upstream gateway calls the provider. |

If your host manages its own clock and timers, use [`Delivery`](../reference/api.md)
to drive scheduling.

### Host responsibilities

The core library handles scheduling. The host owns tokenization, transport,
authentication and billing. For accurate scheduling, observe these constraints.

1. **Exact prompt length in tokens** at arrival, computed with the engine's own
   tokenizer and chat template.
2. **Cached prefix length** (`cached_tokens`, or `0` conservatively) at arrival,
   plus `cache_lost(...)` updates whenever a waiting request's cached prefix
   shrinks.
3. **Report the tokens you serve.** With `Lease`, call `lease.tokens(count)`
   for each local or remote chunk. An engine that declines a request leaves the
   lease without reporting tokens. Context exit settles the request. Callback
   and `Delivery` hosts must [report stream events](../reference/api.md) and
   call `settle` or `release` when the request ends.
4. **Exclusive engine ownership, colocated on the engine's host**—all traffic must pass through admission, including requests streamed under a lease.
5. **Immediate dispatch** when `on_dispatch` / `Delivery` emits a `Dispatch`
   intent (note: `Lease` yields one event-loop turn for queued requests).
6. **A calibrated profile** matching the exact engine, model, GPU, and launch
   flags (`llm_nimbus.calibrate` or `python -m llm_nimbus.server.calibrate`).
7. **One monotonic clock** for all timestamps (`now_ms`, `received_ms`,
   `due_ms`); never mix wall-clock timestamps.

## Platform integrations { #integrations }

The [HybridInference tutorial](https://www.hybridinference.org/tutorial/#nimbus)
shows how to use Nimbus for local admission while the gateway handles cloud
fallback. The tutorial runs Nimbus on port `8001`. If you followed the deployment
guides here, use `8000` for the gateway's local route instead.
