# Core concepts

Nimbus decides which requests a local GPU engine serves and when, while leaving
overflow to a caller's elastic remote provider. Each request runs wholly local
or wholly remote.

## The serving setting

- **Local GPU engine**: zero marginal cost per token, fixed compute throughput,
  fixed KV memory pool, and a running-request cap. Idle sessions keep cached
  prefixes in the shared KV pool until evicted (LRU).
- **Remote provider**: elastic capacity billed per input and output token,
  with higher network and queueing latency than an idle local GPU.
- **Per-request SLOs**:
    - **TTFT** (*Time to First Token*): a deadline counted from receipt that
      stays flat up to `ttft_threshold_tokens` and then increases by
      `ttft_per_token_ms` for each additional prompt token.
    - **TPOT** (*Time per Output Token*): a mean inter-token interval over the
      response after the first token. Because output length is unknown online,
      Nimbus paces every resident so each token stays on or ahead of its
      prefix-pace target; faster decoding banks *slack* for later prefill pauses.

## Remote cutoff

When the remote route can meet TPOT and has a finite first-token latency,
Nimbus computes the latest time to send the request there.

```text
cutoff_ms = ttft_deadline_ms - remote_ttft_ms - margin_ms
```

where `ttft_deadline_ms` is the TTFT deadline, `remote_ttft_ms` is the expected
first-token latency of the remote route (supplied per request via
`remote_ttft_ms` or taken from the profile's provider line), and `margin_ms` is
a dispatch/network margin.

- Up to the cutoff, dispatching to the remote provider is expected to meet TTFT.
- If the cutoff has passed when a request arrives, `certified_commit` decides
  immediately. It can admit the request locally, commit to serving it locally
  later, or decline it if neither option is feasible.
- A request has no remote cutoff if `remote_ttft_ms=math.inf` or the provider's
  `stream_ms_per_token` exceeds `slo.tpot_ms`.

## Certified Commitment

Sending a request remote too early can waste a cached local prefix.
Waiting too long can leave too little time for the first token.

Nimbus's default policy, **`certified_commit`**, checks three conditions under
a calibrated step model before admitting or committing a request:

1. **KV & concurrency capacity**: the KV pool and running-request cap can hold
   all active residents plus the candidate batch, reserving an output allowance
   (default `4,096` tokens) per request.
2. **TPOT safety**: prefilling the batch will not push any currently decoding
   resident past its next prefix-pace target (accounting for either
   prefill-prioritizing passes or mixed chunked-prefill passes).
3. **TTFT safety**: every request in the committed plan reaches its first token
   before its TTFT deadline.

At a request's remote cutoff, `certified_commit` looks ahead across upcoming
decode steps:

- If a plan satisfies these checks, Nimbus commits to serving the request
  locally and can keep it waiting past its cutoff.
- Otherwise, Nimbus declines the request so the caller can send it remote.

## Policies included

| Policy | SLO-aware | Behavior |
| --- | --- | --- |
| `certified_commit` *(default)* | Yes | Admits safe batches and holds past cutoff only with a certified plan |
| `greedy` | Yes | Admits safe batches in FCFS order; offloads at cutoff without commitments |
| `fcfs_spillover` | No | Admits at arrival only if the engine can start it immediately; else offloads |
| `fcfs_cutoff` | No | Queues in FCFS order and offloads any waiting request at its cutoff |
| `fcfs` | No | Dispatches everything locally (except requests exceeding KV/context) |
| `all_remote` | No | Routes every request remote at arrival |

## Delivery rules & step boundaries

The sans-I/O `Router` depends on strict event ordering that `Delivery` enforces
automatically:

- Local stream tokens arriving within a quarter of the shortest predicted
  decode step are coalesced into a single **boundary** (`FirstToken` →
  `Completion` → `Step`), so the policy decides roughly once per engine step.
- Each request keeps at most one pending timer per kind (`cutoff`,
  `latest_local`); timers are invalidated the instant its first token is
  relayed.
- `Nimbus` drives `Delivery` on an `asyncio` loop with a single timer handle.
