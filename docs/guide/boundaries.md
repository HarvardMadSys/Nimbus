# API boundaries

`llm_nimbus` is deliberately narrow so the core library stays zero-dependency
and deterministic. This page states what the library does **not** do and what
any host embedding it must provide.

## Choose an integration

| Where Nimbus runs | Entry point | What the caller does |
| --- | --- | --- |
| In a gateway or an engine's HTTP server | [`Nimbus.lease()`](../reference/api.md) | Dispatch on the selected route and report new tokens from each chunk. |
| In a host with its own clock and timers | [`Delivery`](../reference/api.md) | Supply timestamps, advance timers, and apply dispatches. |
| In a separate process | [Streaming HTTP](server.md#gateway-http-contract) | Relay the local stream or call the provider on an explicit `409 nimbus_declined`. |

The gateway or application keeps the provider credentials in all three cases.

## What `llm_nimbus` does not do

- **No network transport or provider calls.** The base library never opens
  sockets, reads API keys, sends HTTP requests, or parses SSE streams. Even the
  optional `llm_nimbus.server` extra calls no provider: it talks to the local
  engine, loads the model's tokenizer and chat template with `transformers`
  from the Hugging Face name or local path in the profile's `name`, and
  declines overflow back to the caller (`HTTP 409`).
- **No tokenization or chat templating.** The core library takes exact integer
  token counts, never raw messages or text.
- **No engine internals modification.** Nimbus is a request-level scheduler
  outside the engine; batching, chunking, and KV allocation remain the engine's
  job.
- **No cross-process state or multi-engine pooling.** One `Delivery` / `Nimbus`
  instance tracks one local engine in one process; nothing is persisted across
  restarts.
- **No billing, auth, or multi-cloud selection.** Pair Nimbus with a gateway
  when you need multi-tenant auth, quotas, or cloud provider selection.

## What a host owes the library

To make Certified Commitment's plans accurate, a host embedding `llm_nimbus`
must:

1. **Exact prompt length in tokens** at arrival, computed with the engine's own
   tokenizer and chat template.
2. **Cached prefix length** (`cached_tokens`, or `0` conservatively) at arrival,
   plus `cache_lost(...)` updates whenever a waiting request's cached prefix
   shrinks.
3. **Report output on both routes.** With `Lease`, call `lease.tokens(count)`
   for each local or remote chunk. Context exit settles the request. Callback
   and `Delivery` hosts must [report stream events](../reference/api.md) and
   call `settle` or `release` when the request ends.
4. **Exclusive engine ownership, colocated on the engine's host**—no other
   sender may bypass Nimbus and push traffic directly to the GPU.
5. **Immediate dispatch** when `on_dispatch` / `Delivery` emits a `Dispatch`
   intent (note: `Lease` yields one event-loop turn for queued requests).
6. **A calibrated profile** matching the exact engine, model, GPU, and launch
   flags (`llm_nimbus.calibrate` or `python -m llm_nimbus.server.calibrate`).
7. **One monotonic clock** for all timestamps (`now_ms`, `received_ms`,
   `due_ms`); never mix wall-clock timestamps.
