# Troubleshooting

Start on the Nimbus host. Replace `8000` if you changed `--listen`.
`/health` reports whether the HTTP server answers. Inspect `/router/state`
to check the engine and scheduler.

--8<-- "docs/snippets/deploy.md:state"

## The server fails to start

| Symptom | What to check |
| --- | --- |
| No TTFT budget | A fresh calibration leaves the first-token budget at zero. [Set your timings](calibration.md#filling-in-slos-and-provider-defaults) and pass `serving.json` to `--profile`. |
| Prompt counts disagree | Check the model revision, tokenizer and chat template. For llama.cpp, the tokenizer must match the GGUF file. Align both sides before restarting. |
| Unix socket already exists | Check whether another server owns the path. Remove a leftover socket only after the owning process has stopped. |

## A request returns an error

- **`400`** — Read `detail`. Check `"stream": true`, text-only messages and
  the [supported request options](server.md#gateway-http-contract). If the
  profile lacks provider timings, supply [remote TTFT headers](server.md#request-headers).
  With no remote route, send `X-Nimbus-Remote-TTFT-Ms: inf`.
- **`409`** — For a generation request, check `error.type`. Only
  `nimbus_declined` permits [provider fallback](boundaries.md#http).
  Look at `nimbus.decision` and `nimbus.ttft_left_ms` to see why it was
  declined and how much time remained. A busy `/router/flush` also returns
  `409`. It is safe to retry the flush once the engine is idle.
- **Lease unavailable** — Check `engine` is `sglang` and
  `capabilities.leases` is `true`. Both processes need access to the same
  `--lease-socket` path. The HTTP listener has a separate address.

## The engine seems idle or cache hits look wrong

Compare multiple snapshots during traffic. `waiting` counts requests in the
queue. `committed_waiting` counts those already promised local execution.
A single snapshot can catch the engine between batches.

- **SGLang** — Check `cache_mirror.subscribed` and confirm `batches` increases
  during new prefills. A subscription alone does not confirm delivery.
  Check the published ZMQ address and `--kv-events-endpoint` across a tunnel
  or container bridge. Increasing `sequence_gap_resets` means the mirror missed events.
- **llama.cpp** — Compare `cache_mirror.busy_slots` and `warm_slots` with
  `total_slots`. A warm slot may hold a different prompt.
- **Either engine** — When `engine_sync.enabled` is true, check `last_poll_ok`
  and `last_success_age_ms`. If `load_apart` keeps increasing, check for
  traffic that bypasses Nimbus.

## Trace one request

Start the server with `--telemetry requests.jsonl`. Pass a unique
`X-Nimbus-Request-Id`, for example `debug-1`, on a test request.
After it finishes, find the matching record.

--8<-- "docs/snippets/deploy.md:trace"

Compare `cached_tokens_estimated` with `cached_tokens_reported` when the
engine supplies it. A missing report is different from zero cache hits.
On hybrid models, [the mirror can overestimate reuse](https://github.com/HarvardMadSys/Nimbus/issues/2)
even when the ZMQ connection is healthy.
On a decline the record ends at handoff. Inspect gateway logs for the
provider's actual first-token latency.
