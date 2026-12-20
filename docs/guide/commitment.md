# Certified Commitment

In the [offline simulation](installation.md#run-a-simulation), request `r3` needs its first token within
500 ms. The provider needs 300 ms and the dispatch margin is 30 ms. That
leaves **170 ms** to decide whether to offload. The GPU might still be busy
at that point. Nimbus can keep a request local past 170 ms if it finds a
plan that meets the new request's deadline and protects active streams.

The server's default policy, **`certified_commit`**, checks three conditions under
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

See how Nimbus [calculates the cutoff](scheduling.md#remote-cutoff) and [compare the policies](scheduling.md#policies).
