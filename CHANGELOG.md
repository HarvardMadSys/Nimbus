# Changelog

The llm-nimbus distribution: the library in `llm_nimbus/`, and in its server
extra the router as a process, `llm_nimbus/server/`.

## 0.4.1, 2026-12-25

- The server reuses identical prompt prefixes and SGLang hashes across
  requests when it finds a safe token boundary. The default cache holds
  up to 128 MiB per server. Set `--tokenizer-cache-mib 0` when starting
  the server directly to disable reuse.

## 0.4.0, 2026-12-23

- Added the local manager, control client and managed lease context. The
  existing engine profiles, lease frames and HTTP 409 offload contract remain
  compatible. Server and manager share a multi-architecture container image.

## 0.3.0, 2026-12-20

- Renamed `fcfs_spillover` to `eager` and `fcfs_cutoff` to `lazy`. Update Python
  calls and `--policy` arguments when upgrading. The old names are no longer
  accepted. Both policies make the same routing decisions as before.
- Removed `fcfs`, `all_remote`, and `greedy` from the Python library and the
  server CLI. The server default remains `certified_commit`.
- The offline simulation compares all three policies on the same requests.
  The guides cover standalone, gateway and engine deployments, with separate
  setup instructions for SGLang and llama.cpp.

## 0.2.0, 2026-12-20

- With `--engine sglang`, `--lease-socket` (`LeaseClient`) lets a gateway on
  the same host request admission and report progress over one Unix socket
  while streaming directly from SGLang over HTTP. Both Unix listeners bind
  before startup checks and remove only the paths they still own.
- The mirror accepts a known prefix with the full prompt count. Full prompts
  update recurrent states at dispatch just as HTTP requests do.
- HTTP and lease reports share `Delivery`'s observation times and SLO scoring.
  A cancellation counts tokens still awaiting their boundary. `Nimbus.flush()`
  delivers that boundary without advancing any timers.
- Decline replies compute `ttft_left_ms` (and `deadline_mono_ns` on leases)
  after recording telemetry, deducting any logging delay on both paths.
- Reorganized `examples/` into self-contained guides for offline simulation
  (`simulation.py`), standalone HTTP (`standalone.py`), an in-process gateway
  (`gateway.py`), and an engine HTTP handler (`engine.py`).

## 0.1.0, 2026-12-19

- The decision core: the profile, the sans-I/O Router, what the SLO-aware
  policies share, and the six policies.
- `Delivery`, the Router with its timers and boundaries on its caller's clock,
  and `Nimbus`, the same on an asyncio event loop.
- A host hands each request's events to the library as methods and settles each
  request into a `Summary`, with its decision label and its SLO outcome.
- A host may give its remote route's first-token latency, `remote_ttft_ms`,
  which sets the cutoff in place of the profile's provider line. If the
  cutoff has already passed at arrival, `certified_commit` can still admit
  the request or commit to serving it locally. Otherwise it sends it remote.
  With `inf` for a request without a remote route, there is no cutoff.
- `ModeledEngine`, an engine modeled on a profile's step model, on a scripted
  clock.
- `Lease`, a request through `Nimbus` as an async context, which settles it
  as the block ends; `Nimbus`'s callbacks are optional.
- SGLang's parts, in the sglang extra: its settings read back, its contract
  checks, `CacheMirror`, and `CacheEvents`, which follows its cache events.
- Calibration, in the calibrate extra: `llm_nimbus.calibrate` measures the
  engine through the object its host gives it, fits and validates the step
  model, and writes the profile.
- Decode steps by resident count, for an engine whose step is no line in its
  residents, as llama.cpp's is on CUDA: calibration measures the step at each
  resident count of a grid (`decode_by_rows` on its engine), the step model
  reads a step off those points (`StepModel.decode_rows_ms`), and a planned
  step is the longest of at most its residents (`StepModel.decode_bound_ms`).
- The server, in the server extra: `python -m llm_nimbus.server` serves an
  OpenAI-compatible endpoint in front of one engine, SGLang or llama.cpp,
  streams what the engine takes, and declines the rest back to its caller with
  a 409, whose `nimbus` object gives the decision and what is left of the TTFT
  budget. It calls no provider: the caller owns the remote route, and gives
  its latency in `X-Nimbus-Remote-TTFT-Ms`, the time it held the request in
  `X-Nimbus-Elapsed-Ms`, and its own id in `X-Nimbus-Request-Id`. A request
  with no latency header gets a 400 where the profile gives the provider no
  latency line. `python -m llm_nimbus.server.calibrate` runs calibration
  against the engine as the server reaches it.
- `CacheEvents.subscribe` takes an optional `endpoint`, and
  `python -m llm_nimbus.server` takes `--kv-events-endpoint` (`--engine sglang`
  only), to connect to SGLang's ZMQ cache-event socket at another address than
  `/server_info` reports, as across a port forward or a container bridge.
- The server sends a chat request the engine takes to the engine's chat
  endpoint, with the ids it rendered where the engine takes them, and relays the
  reply as the engine split it into reasoning, answer, and tool calls. It no
  longer reads any model's reply format itself, so `replies.py` is gone and
  tools are served for every model the engine parses.
- Local streams carry `X-Nimbus-Local-Request-Id`, `X-Nimbus-Decision` and
  `X-Nimbus-Cached-Tokens-Estimated` from dispatch, even on a first-frame error.
- `GET /router/state` also reports the engine, policy, running cap, KV in use,
  waiting commitments, SLOs, provider margin, flush support, cache mirror and
  last load comparison.
- `--listen` accepts Unix sockets (`unix:///run/nimbus/router.sock`) and
  bracketed IPv6 addresses (`[::1]:8000`). The server leaves existing paths
  untouched at startup and removes only its own socket on shutdown. The
  deployment clears any socket left after a crash.
- The server passes a chat request's `response_format` of `json_object` or
  `json_schema` on to an engine whose chat endpoint holds the reply to it,
  SGLang with a grammar backend, which it reads from `/server_info` at startup,
  where it refused one with a 400 before; `formats_replies` in
  `llm_nimbus.engines.sglang` says whether the engine does, and
  `/router/state` gives the answer as `json_formats`. The completions
  endpoint, and an engine without a backend, still refuse any format but text.
- SGLang's cache mirror validates a whole store or removal before applying
  any part of it. The ZMQ subscriber skips malformed events and keeps reading.
- A request whose body is not a JSON object gets a 400, where it raised an
  error inside the server before.
