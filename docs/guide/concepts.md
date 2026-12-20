# Architecture

When a request arrives, Nimbus can dispatch it locally, keep it waiting or
ask the caller to offload it. Waiting can save a cached local prefix. Wait
too long and even the remote provider may miss the first-token deadline.

![Arrivals enter the waiting queue. Engine updates feed a state snapshot to the planner, which uses a calibrated timing model to make a routing decision.](../assets/nimbus-internals.svg){ .nimbus-internals }

Each request arrival, token update, or timer event gives the planner a fresh
snapshot of the queue and engine state. The planner uses a
[calibrated timing model](calibration.md) to estimate how long the next batch
will take. The host carries out the planner's decision.

## The serving setting

- **Local GPU engine**: modeled with zero marginal cost per token, fixed compute throughput,
  fixed KV memory pool, and a running-request cap. Idle sessions keep cached
  prefixes in the shared KV pool until evicted (LRU).
- **Remote provider**: capacity billed per input and output token,
  with higher network and queueing latency than an idle local GPU.
- **Per-request SLOs**:
    - **TTFT** (*Time to First Token*): a deadline counted from receipt that
      stays flat up to `ttft_threshold_tokens` and then increases by
      `ttft_per_token_ms` for each additional prompt token.
    - **TPOT** (*Time per Output Token*): a mean inter-token interval over the
      response after the first token. Because output length is unknown online,
      Nimbus paces every resident so each token stays on or ahead of its
      prefix-pace target; faster decoding banks *slack* for later prefill pauses.

See how [scheduling](scheduling.md) sets the remote cutoff and how
[Certified Commitment](commitment.md) lets a request wait beyond it.
