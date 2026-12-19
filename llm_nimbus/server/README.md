# Nimbus

```text
            OpenAI-compatible HTTP            streamed tokens
  caller  ---------------------->  Nimbus  ------------------>  local engine, one GPU
    |   <----------------------      |
    |      409: declined             |  holds each request on its own clock and
    v                                |  decides whether and when the engine takes it
  remote provider, the caller's
```

Nimbus is a router for serving a model on one GPU with a remote provider for
overflow. This is its server: one process that sits in front of the engine as an
OpenAI-compatible endpoint, keeps every request in its own queue, and decides
whether the engine serves each request, and when. A request the engine takes
streams from it. One it does not take is declined back to the caller with a 409,
and the caller, a gateway that owns the remote route, sends it to its provider.
The router aims to meet every request's SLOs, a deadline for the first token and
a mean time per token after it, while leaving the provider as little as possible.
It controls which requests the engine takes and when they are dispatched,
observes the token streams it relays, and leaves batching, chunking, and memory
to the engine, which it reaches through the OpenAI-compatible API. With SGLang
a gateway can also take a lease and stream directly from the engine (Section 6.6).

The default policy is certified commitment. A request may stay local past its
cutoff, the last moment the remote route could still meet its first-token
deadline, only with a certificate: a plan of the GPU's next steps, under a model
of the engine calibrated on it, in which every request committed to the engine
meets its SLOs. Without one, it is declined at its cutoff, while the caller's
provider can still serve it on time.

This file says how to set the server up and run it. [ARCHITECTURE.md](ARCHITECTURE.md)
says how it works: its parts, the invariants they keep, the policies, and the
models they plan with. Serving takes three steps: launch the engine for its
workload with the settings of Section 4, calibrate a profile against it and fill
in its SLOs (Section 5), and start the router (Section 6). Section 6.2 gives what
a caller sends and what it gets back.

## 1. Deployments

Two deployments are the targets, each launched for one workload, chat or coding.

| Setting | Engine | Hardware | Model |
|---|---|---|---|
| personal | llama.cpp | one DGX Spark | GPT-OSS-20B |
| on-prem | SGLang | one H200 | Qwen3.6-35B-A3B-FP8 |

The router runs on the CPU of the engine's machine and fronts either engine:
SGLang on a local GPU, and llama.cpp's llama-server on the Spark. The remote
route is the caller's, and the router never calls it.

The workload is fixed when the engine launches. It sets the engine settings that
divide its memory, as the size of llama.cpp's slots does (Section 4.2), and the
sweep calibration measures the engine at (Section 5.1). A
deployment serves one workload, so serving chat and coding takes two launches,
each with a profile of its own.

## 2. SLOs

Each request has two SLOs, which the profile's `slo` section sets (Section 5):

- **TTFT.** The first token is due within a budget, counted from when the router receives the request, that grows with the full prompt length, cached or not: a fixed part plus a time per prompt token. The remote route's first-token latency should stay within it at every prompt length, so that a request declined at its cutoff still meets its deadline there: set the budget with the caller's provider in mind, no lower than either route needs to serve any prompt alone, the provider at its latency and the engine when idle.
- **TPOT.** The tokens after the first must take no more than the TPOT on average, from the first token to the last: the mean time per output token that serving benchmarks report. The router does not know how long a response will run, so it keeps every token within one TPOT per token of the first, and only decoding faster than that banks slack for later pauses; a first token that beats its deadline banks none. The TPOT is the deployment's, the interval its engine keeps with most of its slots decoding: the deployments of Section 1 took 50 ms on the H200 and 100 ms on the DGX Spark, whose decode step with every slot full takes longer than that. A request that misses TTFT counts as a TTFT miss only; one that meets it but whose later tokens average more than the TPOT misses TPOT.

## 3. Install

The server is the `server` extra of the llm-nimbus distribution, which needs
Python 3.11 or later. From a checkout of the repository:

```bash
pip install '.[server]'
```

The extra holds FastAPI and uvicorn for the endpoint, httpx and h11 for the
engine's upstream, orjson, pyzmq and msgspec for the engine's cache events, numpy
for the slot mirror and calibration's fit, and transformers with jinja2 for the
tokenizer, the chat template, and the model's configuration. The library the
router decides with, the rest of `llm_nimbus/`, needs no package of its own
([its README](../README.md)). The router loads the model's tokenizer and chat
template, without weights, from the Hugging Face name or path in the profile's
`name`; the engine is installed on its own, at the release Section 4 pins.

## 4. Engine setup

Launch the engine before the router, with the settings below for the workload it
will serve. Let only the router and callers holding a lease from it send requests.
Plans count on the router admitting every request (ARCHITECTURE.md Section 4).
At startup the router
reads the engine's limits back over the profile's and checks its settings: it
refuses to serve an engine that breaks the contract, logs a warning for a
setting that costs accuracy or reuse, logs the workload with the KV pool,
context, running-request cap, chunk size, and page size it serves with, and
warns if the engine mixes but the profile was calibrated without mixing. It also
sends three short conversations through the engine's chat endpoint, and refuses to
serve if the engine counts their prompts differently from the router's
tokenizer.

### 4.1. SGLang

SGLang, pinned to release v0.5.23, meets the contract with its defaults. The
settings that matter are:

- **One GPU.** The router assumes tensor parallelism of one, SGLang's default `--tp-size`.
- **CUDA toolkit.** SGLang compiles kernels with `nvcc` as it starts, and on Hopper so does DeepGEMM, which runs an FP8 checkpoint's dense layers: the first start takes minutes, and later starts reuse the kernels. Leave `CUDA_HOME` unset or point it at a complete toolkit such as `/usr/local/cuda`, not at the `nvidia/cu13` directory of a Python environment's CUDA wheels: its compiler and headers can come from different releases and it has no `lib64`, so the engine fails to start.
- **Memory.** `--mem-fraction-static` sizes the KV pool. The router reads the pool's size back rather than assuming it, and its reservations keep the engine from retracting requests under pressure. Requests share the pool page by page, so the context does not divide it as llama.cpp's slots do, and the model's own context serves either workload.
- **Running cap.** `--max-running-requests` caps the requests the engine runs at once, decoding or prefilling; the router reads back the cap the scheduler settled on and plans within it. Left unset, it is in the thousands for a model whose every layer attends, so the KV pool fills first. A hybrid model, whose recurrent layers keep a state for each request, as most of Qwen3.6-35B-A3B's do, is capped by its state slots instead, far lower: SGLang gives the slots `--mamba-full-memory-ratio` times the KV pool's memory, 0.9 by default, so nearly half of what `--mem-fraction-static` leaves after the weights, and runs as many requests as the slots serve at three to five each, 129 on an H200, which it logs as it starts. The cap follows from that split of memory, not from any latency target: chat's short requests reach it well short of filling the pool, while a few long coding requests fill the pool with most of the slots idle. The ratio, or `--max-mamba-cache-size`, which sets the slots outright, moves memory between the two, though the slots also hold the states of cached prefixes, so fewer slots keep fewer prefixes; a lower `--max-running-requests` only lowers the cap. Calibrate with the settings you serve with, since the cap also caps the requests a pass decodes.
- **Batch cap.** `--max-prefill-tokens` caps a prefill batch, at 16,384 tokens by default; raise it to the context length so a planned batch runs as one.
- **Chunk size.** `--chunked-prefill-size` sets the chunks a prompt prefills in, which the router reads back. Prefilling first, each chunk past the first adds the step model's chunk overhead; mixing, a chunk is a pass, decode rows included, so it sets how long running requests wait between tokens while a prompt prefills. The `pass_size` guide calibration records helps choose it (Section 5.1).
- **Overlap.** The overlap scheduler, on by default, forms each step while the one before it runs, so when a step's tokens reach the router the engine has started the next and formed the one after: a request the router sends then joins the step after those. The router reads `--disable-overlap-schedule` back and plans either, two steps ahead with the overlap scheduler and one without (ARCHITECTURE.md Section 2.2).
- **Mixing.** `--enable-mixed-chunk` decodes the running requests in every prefill pass, which gets each a token per chunk instead of pausing it for a whole prompt, and delays the prompt's first token by a decode step per pass. The router reads it back and plans the passes, at the cost calibration measures on the mixing engine, so calibrate with the flag as you serve with it (Section 5.1).
- **Reply formats.** With a grammar backend, xgrammar unless `--grammar-backend` names another, the chat endpoint holds a reply to a `response_format` of `json_object` or `json_schema` by grammar-guided decoding, and with the model's reasoning parser holds only the answer to it, leaving the reasoning free. The router reads the backend back and passes such a format on; `--grammar-backend none` makes it refuse one (Section 6.2). A request whose schema the backend has not compiled waits outside the engine's queue while it compiles, so it can start after requests sent behind it, later than the router planned; the backend keeps what it compiled, so requests that share a schema, as a batch's do, wait only the first time.
- **Prefix cache.** The radix cache, on by default, keeps finished requests' prefixes in the KV pool beside the running requests' KV until it needs the room, and a hybrid model's recurrent states in its state slots beside theirs. `/flush_cache` empties it.
- **Observations.** The OpenAI endpoints report cached tokens with `--enable-cache-report`; `--stream-interval` 1 streams every token, and `continuous_usage_stats` the running output count with each chunk; `max_tokens` and `ignore_eos` force output lengths. A closed stream stops a running request at once, but a queued or prefilling one only seconds later, so the router sends each local request with an id of its own, `rid`, and aborts one it stops early through `/abort_request`. `--kv-events-config` publishes the cache events the router mirrors, over ZMQ. The engine's publisher binds the endpoint and the router connects to it, on the engine's host for a wildcard, and logs when the first batch arrives. SGLang binds a wildcard endpoint, as its default `tcp://*:5557`, or any endpoint with `"bind": true`, but connects to any other, as to a collector, which the router logs as an error: for an engine of its own port per host, use `{"publisher": "zmq", "endpoint": "tcp://127.0.0.1:<port>", "bind": true}`, which also keeps the events, which carry every prompt's tokens, off the network. Where a port forward or a container bridge puts that socket at another address than `/server_info` reports, `--kv-events-endpoint` gives the router the endpoint it reaches (Section 6.1). Without the events the router plans every prompt as uncached, and it logs an error once the engine has prefilled requests and none has arrived. A hybrid model such as Qwen3.6, whose linear-attention layers carry a recurrent state, resumes a prompt only where the engine saved that state, so the router counts reuse only up to those points (ARCHITECTURE.md Section 2.1). `/server_info` gives the configuration, and `/v1/loads` a load snapshot refreshed every 15 decode steps and at once on prefill or idle.

For example, on the H200:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.6-35B-A3B-FP8 --port 30000 \
  --max-prefill-tokens 262144 --enable-cache-report \
  --kv-events-config '{"publisher": "zmq"}'
```

At startup the router reads `/server_info`: a stream interval other than one
makes it refuse to serve, a prefill batch cap below the context logs a
warning, and it logs whether a grammar backend lets it pass JSON reply formats
on.

### 4.2. llama.cpp

llama.cpp, pinned to release v0.9.0 (`llama-server`, build b12110), mixes every
pass and fills it in slot order, and forms each pass as it sends the last one's
tokens, so a request the router sends then joins the pass after next. The router
puts each local request in a slot with `id_slot`, keeps prompt caching on, and
asks for the running output count with `timings_per_token`. The settings that
matter are:

- **Slots.** `-np` is the running-request cap. `--kv-unified --kv-unified-per-slot N`, without `-c`, makes one pool of every slot's N tokens, which requests that keep within a slot each cannot overflow, so the engine neither fails every running request for want of KV nor purges an idle slot's prompt. The router reads N back as the context and takes the pool to be the slots times N. llama-server reports each slot's context but not the pool, so the router cannot tell when `-c` is given as well, which makes every slot share a pool of only that many tokens: it would then plan for up to the slot count times the pool the engine has. The KV tokens the router logs at startup should match the cells llama-server logs for its KV cache.
- **Slot size.** N is the longest request the engine serves, prompt plus output. A longer one, within the model's context, is declined as it arrives, whatever the policy and however idle the engine, and only one past the model's context is refused (Section 6.2). Set N for the workload, up to the model's context, at which llama-server caps a slot whatever N says: each slot keeps one session's prompt, so the slots are the engine's whole prefix cache, and a larger N leaves room for fewer of them, while a smaller one declines more requests to the caller's provider. Size the slots times N to the memory the weights, every slot's context checkpoints, and the system leave, with more slots than sessions active at once, and calibrate with the same slots, since `-np` also caps the requests a pass decodes.
- **Prompt cache.** `--cache-ram 0`. By default the host prompt cache saves every idle slot and clears it whenever a request starts, so a session's next turn would find its slot empty. On a DGX Spark, whose CPU and GPU share one memory, the cache could only copy prompts within that memory, through the server's one loop, so give the memory to slots instead. On a GPU with host memory of its own, `--cache-ram N --no-cache-idle-slots` keeps the slots and saves a slot's prompt to host memory only when another prompt overwrites it; the router mirrors no such cache, so it plans a prompt the engine brings back as uncached, and the copy back pauses every slot.
- **Model loading.** On a DGX Spark, `--load-mode dio`, which reads the model file with direct I/O instead of through the page cache. The GPU's memory there is the host's, and its driver backs each buffer the engine allocates with 64 KiB pages only when it gets the whole buffer in contiguous chunks of that size, and with 4 KiB pages otherwise, for as long as the engine runs. With the pool on 4 KiB pages a pass beside long contexts takes from a seventh to three quarters longer and a decode step with every slot full over half longer, and nothing the engine logs says so. The default load fills the page cache out of the same chunks just before the pool asks for them, and a host up for days has few to spare. Direct I/O leaves them to the pool, yet a launch still falls back when the host's free memory is too broken up, so time one before a calibration or a long run: on the launches below, a 512-token pass beside 15 requests of 16,384 tokens that decode takes about 0.8 s on 64 KiB pages and 1 s or more on 4 KiB.
- **Checkpoints.** Keep the context checkpoints, on by default, for a sliding-window or recurrent model, rather than `--swa-full`, which turns them off, and keep `--ctx-checkpoints` and `--checkpoint-min-step` at their defaults, which the router mirrors. Once the cache recycles a slot's window, a prompt resumes a slot's prompt only at a checkpoint (ARCHITECTURE.md Section 2.1); the router plans the passes that save them and counts reuse as the engine resumes, and with `--swa-full` it would count reuse the engine cannot deliver.
- **Batch size.** `-b` is the chunk size every pass fills, decode rows included. A smaller one keeps running responses closer to their pace while a prompt prefills, at the cost of more passes per prompt. Set `-ub` to the same size: a pass runs in micro-batches of `-ub` tokens, back to back, each paying the fixed cost the step model charges once per pass. Calibration records a guide to the size (Section 5.1).
- **Defaults.** Continuous batching, no speculative decoding, no context shift, and the slots endpoint, which the load poll reads.

On a DGX Spark, build for the GB10 with
`cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real` and
`cmake --build build --target llama-server`; its unified memory holds the
weights and the pool together.

GPT-OSS-20B's context is 131,072 tokens, and its cache takes 24 KiB a token.
Public traces of each workload suggest its slot size, by the prompts plus
outputs of their requests:

| Workload | Requests past N | N |
|---|---|---|
| chat | none in BurstGPT, whose longest is 30,306 tokens; 19 of Bailian's 43,058, all in one session that grows to 89,968 | 32,768 |
| coding | none short of the model's context; about half of TraceLab's and FreeInference's requests, up to about a million tokens, run past it and are refused | 131,072, the model's context |

A smaller chat slot would send Bailian's long sessions to the provider: 16,384
sends 314 of its requests, which hold 6% of its tokens, and over a quarter of
them reuse all but a thousand tokens of the turn before, so they cost little to
serve locally. A pool of about two million tokens, 48 GiB, then holds 64 chat
slots or 16 coding slots, beside the slots' checkpoints:

```bash
# chat
llama-server -m gpt-oss-20b-mxfp4.gguf --port 30000 -np 64 --kv-unified \
  --kv-unified-per-slot 32768 --cache-ram 0 --load-mode dio -fa on -ngl all \
  -b 512 -ub 512
# coding
llama-server -m gpt-oss-20b-mxfp4.gguf --port 30000 -np 16 --kv-unified \
  --kv-unified-per-slot 131072 --cache-ram 0 --load-mode dio -fa on -ngl all \
  -b 512 -ub 512
```

llama-server reports its slots and their context in `/props`, and nothing about
its passes, so at startup the router probes it with a few requests of random
tokens for its batch size, the points where it splits off a prompt's last
tokens, and whether a slot keeps its prompt (`LlamaCpp.probe` in `engines.py`).
It refuses to serve if the passes are not those the batch size and split points
give, or if the slot did not keep its prompt, and warns if it could only bound
the batch size from below. `/router/flush` overwrites every slot's prompt, and
the router's mirror starts over with every slot empty.

## 5. Profile

The profile is one JSON file, the router's model of its deployment and the
workload it was launched for, named in its `workload` field, read once at
startup. Its `name` is the model's Hugging Face name or tokenizer directory.
Its `slo` and `provider` sections are the operator's: the SLOs of Section 2,
and what the router needs to know of the caller's remote route. Calibration
writes the rest from measurements of the engine: the
step model's coefficients
(`step`), with, on llama.cpp alone, the decode step's cost at each resident count
it measured (`decode_rows_ms`), which the router reads a step off in place of the
line every engine gets, and margins (`margins_ms`), the engine's limits (`kv_capacity_tokens`,
`context_tokens`, `max_running_requests`, `chunk_size_tokens`, `page_size`), how
it composes its passes (`mixed_batches`, `min_chunk_tokens`, `slot_order`,
`tail_tokens`), the decode steps it runs ahead of the router (`steps_ahead`),
and `provenance`; and from the model's configuration, the model's context
(`model_context_tokens`), the longest prompt plus output either route serves,
which may pass the engine's `context_tokens`, as llama.cpp's slots do, and which
the operator may lower to what the provider serves. At startup the engine's own
limits are read back over the file's (ARCHITECTURE.md Section 2.1).

The `slo` section, of which calibration gives a new profile the TPOT and the
allowance, leaving the TTFT budget empty:

| Field | Meaning |
|---|---|
| `ttft_fixed_ms`, `ttft_per_token_ms`, `ttft_threshold_tokens` | the TTFT budget: the fixed part, plus the time per prompt token past the threshold, which is 0 where every token counts |
| `tpot_ms` | the TPOT: the most the tokens after the first may take on average |
| `output_allowance_tokens` | the most output tokens admission reserves KV for, 4,096 by default |

The `provider` section, which a new profile leaves empty:

| Field | Meaning |
|---|---|
| `ttft_fixed_ms`, `ttft_per_input_token_ms` | the remote route's first-token latency line, fixed plus per input token, every token counted as uncached, which places the cutoff of a request whose caller gives no latency of its own (Section 6.2); left empty, every request must give one |
| `stream_ms_per_token` | the interval between later tokens; a provider slower than the TPOT gives no request a cutoff, so only the engine can meet its SLOs |
| `margin_ms` | what the decline, the caller's dispatch, and the network add before the remote route's first token, 30 ms by default, which a profile keeps once written |
| `input_usd_per_token`, `output_usd_per_token`, `cached_input_discount` | the provider's prices, for a host that prices remote responses; the router serves none and does not read them |

### 5.1. Calibration

`python -m llm_nimbus.server.calibrate` measures the engine and writes the profile. Run it
before serving, against the engine launched for the workload with the flags the
router will serve with, SGLang's `--enable-mixed-chunk` and llama.cpp's slots
included, and with no other traffic, since the timings are the measurement and
it flushes the engine's cache before each run:

```bash
python -m llm_nimbus.server.calibrate --workload coding \
  --profile onprem-coding-prefill-prio.json \
  --model Qwen/Qwen3.6-35B-A3B-FP8 --engine sglang --engine-url http://127.0.0.1:30000
python -m llm_nimbus.server.calibrate --workload chat --profile personal-chat.json \
  --model openai/gpt-oss-20b --engine llama.cpp --engine-url http://127.0.0.1:30000
```

`--workload`, `chat` or `coding`, names the workload the engine was launched for:
it picks the sweep. Calibrate each workload into
a profile file of its own, against its own launch. An existing file must be for
the same workload, and calibration refuses one for the other before it touches
the engine; it keeps its SLO, provider, and model's context, and its KV capacity
and context cap what the engine reports, so start a new file when the slots grow.
A new file takes the TPOT, an empty TTFT budget and provider, and the model's
context from its configuration: fill in the budget before serving, since the
router refuses to serve without one, and the provider's latency line too,
unless every caller gives its remote route's latency with each request (Section
6.2). On the `generic` engine, which reports no
limits, calibrate over an existing profile that sets `kv_capacity_tokens` and
`context_tokens`.

Calibration writes every run as a row beside the profile,
`onprem-coding-prefill-prio.measurements.jsonl` for
`onprem-coding-prefill-prio.json`, and `--rows <file>`
fits a file's rows instead of running the sweep. It writes the profile only if
holdout cases, measured live, validate the fit; otherwise it exits with an error
and leaves any previous profile untouched. Reuse a profile only on an engine,
model, settings, and accelerator its provenance matches, llama.cpp's slots
included, since its step model describes that engine alone. On an engine that
mixes, the provenance's `pass_size` guide
brackets the pass size to launch with, `-b` on llama.cpp and
`--chunked-prefill-size` on SGLang; calibration only measures the size it finds,
so a new size needs a new calibration. The module docstring of
`llm_nimbus/calibrate.py`, the library's calibration that the command runs,
says what calibration measures, how it fits and validates, and what the rows,
the provenance, and the guide hold.

## 6. Serving

```bash
python -m llm_nimbus.server --listen 0.0.0.0:8000 \
  --profile onprem-coding-prefill-prio.json \
  --engine sglang --engine-url http://127.0.0.1:30000
python -m llm_nimbus.server --listen 0.0.0.0:8000 --profile personal-chat.json \
  --engine llama.cpp --engine-url http://127.0.0.1:30000
```

A caller then streams from the router as from any OpenAI-compatible endpoint,
and sends a request that comes back with a 409 to its own provider:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'X-Session-Id: demo' -H 'X-Nimbus-Remote-TTFT-Ms: 400' \
  -d '{"model": "Qwen/Qwen3.6-35B-A3B-FP8", "stream": true,
       "messages": [{"role": "user", "content": "Hello"}]}'
```

### 6.1. Command line

| Flag | Default | Meaning |
|---|---|---|
| `--profile` | required | the profile file (Section 5) |
| `--engine-url` | required | the engine's base URL, such as `http://127.0.0.1:30000` |
| `--engine` | `sglang` | `sglang`, `llama.cpp`, or `generic`, for an engine with nothing beyond the OpenAI-compatible API, whose limits the router takes from the profile, with no cache mirror, load poll, or flush |
| `--kv-events-endpoint` | none | the `tcp://` or `ipc://` ZMQ endpoint for SGLang's cache events, in place of the one `/server_info` reports, such as `tcp://127.0.0.1:15557` or `tcp://host.docker.internal:5557`; a wildcard host resolves to `--engine-url`'s host (`--engine sglang` only; Section 4.1) |
| `--policy` | `certified_commit` | the policy (Section 6.3) |
| `--listen` | `127.0.0.1:8000` | `host:port`, bracketed IPv6 such as `[::1]:8000`, or a Unix socket such as `unix:///run/nimbus/router.sock` |
| `--lease-socket` | none | a separate Unix socket path such as `/run/nimbus/leases.sock`, for `--engine sglang` only (Section 6.6) |
| `--lease-idle-timeout` | `300` | seconds a grant may go without a report, or 0 to disable expiry |
| `--telemetry` | none | the JSONL file for per-request records (Section 6.4) |
| `--poll-interval` | `0.5` | seconds between the engine's load snapshots, checked against the router's state; 0 turns them off |
| `--quiet-requests` | off | hide per-request log messages |

The router binds both Unix sockets before probing the engine. It creates
missing parent directories and refuses to start if either path is occupied.
On shutdown, including SIGTERM, it removes a socket only if its device and
inode still match. Have the deployment clean up any socket left
in the runtime directory after a crash, once the old process has stopped.

### 6.2. API

The router serves streaming requests only, and refuses any other with a 400.

- `/v1/chat/completions`: renders the chat template with the request's tools, unless its `tool_choice` is none, and with its `chat_template_kwargs` and `reasoning_effort` as variables, and tokenizes the prompt with the model's tokenizer, since its deadline, cutoff, and reservation need its exact length; a conversation the template refuses gets a 400. A request the engine takes goes to the engine's own chat endpoint, with the ids the router rendered where the engine takes them, as SGLang does, so the engine splits the reply into `reasoning_content`, `content`, and `tool_calls` in the model's format, and the router relays it; launch the engine with the reasoning and tool-call parsers its model needs (ARCHITECTURE.md Section 2.2).
- `/v1/completions`: a prompt of token ids passes through untouched, and text is tokenized without a template.
- `GET /health` answers while the router runs.
- `GET /router/state` reports the clock, counts of resident, in-flight, waiting and completed requests, reserved KV and its capacity, both context lengths and the model. It also gives `engine`, `policy`, `max_running_requests`, `kv_in_use`, `committed_waiting` (only requests still waiting), `slo`, `provider_margin_ms`, `capabilities.flush`, and `json_formats`, whether the router passes a JSON `response_format` on to the engine.
  - `cache_mirror.kind` is `zmq` for SGLang, `slots` for llama.cpp, or `none` for a generic engine. SGLang reports its subscription, batches, `last_batch_age_ms`, `sequence_gap_resets`, prefills, silence warning and page count. llama.cpp reports total, busy and warm slots.
  - `engine_sync` reports whether polling is enabled, whether the last poll succeeded, how many polls the counts have stayed apart, and the engine and router counts at the last successful poll. Both `last_success_age_ms` and `last_batch_age_ms` are null until the first successful poll or batch, respectively.
- With leases enabled, `GET /router/state` also gives `capabilities.leases` and `leases`, including pending decisions and completions awaiting their boundary.
- `POST /router/flush` empties the engine's cache and the router's mirror of it. It answers 409 while the router holds a request or another flush runs, 501 on an engine that cannot flush, and 502 when the engine refuses. HTTP requests and leases wait for a flush in progress.

The router refuses with a 400, and logs, what the engine's route cannot serve as
asked, for its caller to send elsewhere: content other than text, a `tool_choice`
that forces a call, `parallel_tool_calls` false, the legacy `functions` and
`function_call` fields, a
`response_format` other than text, which the engine's route would drop, but
`json_object`, or `json_schema` with the `name` and `schema` SGLang needs, on the
chat endpoint of an engine that holds the reply to it, and a prompt that fills the model's context or an output limit past
the room it leaves. SGLang holds a chat reply to a JSON format where it runs a
grammar backend (Section 4.1), which the router reads at startup; the
completions endpoint sends the engine a prompt alone, so it refuses any format
but text, as the route to any other engine does.

- **Local replies.** Both completions endpoints return the router's id in `X-Nimbus-Local-Request-Id`, `admitted` or `committed` in `X-Nimbus-Decision`, and the cached prefix length at dispatch in `X-Nimbus-Cached-Tokens-Estimated`. Every 200 stream carries these headers, even when its first frame is an error.
- **Sessions.** A request's session is its `X-Session-Id` header, or else its body's `session_id` or `user` field. The router records it and passes it on to the engine as `X-Session-Id`.
- **The engine** gets the model the profile's `name` identifies and, of the client's fields, only the output limit, `max_completion_tokens` or `max_tokens`, or else the context the prompt leaves, and the sampling parameters `temperature`, `top_p`, `top_k`, `stop`, `seed`, `ignore_eos`, `frequency_penalty`, `presence_penalty`, and `repetition_penalty`, and, on the chat endpoint, the `response_format` the router lets through.
- **Declines.** A request the policy routes remote, as it arrives or later, gets a 409 with an OpenAI-style error, whose `nimbus` field holds its `request_id`, its `decision`, a `declined_` label (Section 6.4), and `ttft_left_ms`, what is left of its TTFT budget; the router calls no provider. The response starts only with its first chunk or its decline, so a decline has a status of its own, and a request is never declined once its first chunk is out. A request within the model's context but past the engine's is declined as it arrives, whatever the policy: one whose prompt plus output limit, or without a limit plus the output allowance, passes the engine's context, which can be the shorter, as llama.cpp's slots are (Section 4.2).
- **The caller's remote route.** The caller gives its remote route's expected first-token latency for the request, in milliseconds, in an `X-Nimbus-Remote-TTFT-Ms` header, and the cutoff counts from it. A caller that counts the prompt only roughly, a gateway that estimates it from its bytes, gives the line its remote latency follows as well, in `X-Nimbus-Remote-TTFT-Fixed-Ms` and `X-Nimbus-Remote-TTFT-Per-Token-Ms`, milliseconds and milliseconds per prompt token, both or neither: the latency is then that line at the prompt's exact token count, the count the deadline comes from, so the cutoff falls the line and the margin before the deadline whatever the caller's own count missed. Without the headers the profile's provider line counts, and with neither the request gets a 400. A latency past the request's TTFT budget puts the cutoff before the arrival: the remote route cannot meet the deadline either, so the request is declined at once unless the engine takes it as it arrives. `inf` says the caller has no remote route for the request, even when the line is also sent: it has no cutoff, and is declined only where the engine cannot serve it, past its context, as it arrives if no prefill could meet its deadline, or at its latest local start.
- **The caller's clock and id.** `X-Nimbus-Elapsed-Ms` gives how many milliseconds the caller held the request before it sent it: the request's deadline, and so its cutoff and its latest local start, count that much earlier. `X-Nimbus-Request-Id` gives the caller's own id for the request, which its record carries as `caller_request_id`, cut to 128 characters. The record also keeps the held time and the remote latency, in `elapsed_ms` and `remote_ttft_ms`, beside the arrival and the cutoff that count them. A header that is not a number of milliseconds gets a 400.
- **Sim requests.** A request that sets `"nimbus_sim": true` runs exactly its `max_tokens`, which it must set: the engine gets the limit with `ignore_eos`, while the router plans the allowance of a request without a limit, since a real client cannot know its response's length. A replay of recorded traffic sets it to reproduce each response's length; the engine's context must hold that length.

### 6.3. Policies

`--policy` selects one of the library's policies. Where one sends a request
remote, or to the provider, the router declines it to its caller (Section 6.2):

- `certified_commit`, the default: certified commitment (ARCHITECTURE.md Section 3.1); a request with no certificate at its cutoff goes remote.
- `greedy`: at each boundary, dispatch every waiting request, in FCFS order, that the admission checks allow beside those chosen before it; a request still waiting at its cutoff goes remote.
- `fcfs`: dispatch every request at arrival and let the engine's scheduler order the queue, with prefill priority on an engine that prefills first and mixed batches on one that mixes, whose every pass decodes the running requests first and gives the rest of its chunk to prefill, as llama.cpp always does; a request whose reservation cannot fit the KV pool or the context goes remote.
- `fcfs_cutoff`: hold each request in the router and release them to the engine one batch at a time, in arrival order: once every request released has its first token, as many as the engine's next pass takes while their reservations fit the KV pool and the running cap; a request still held at its cutoff goes to the provider, and a released one stays local, however late.
- `fcfs_spillover`: dispatch a request at arrival only if the engine could start it at its next boundary, with its reservation and a place under the running cap free beside every request running or sent, and no request sent lacking its first token, or the prompt work of those that do, whole, and its own within one chunk; send any other to the provider at once. Neither route is revisited.

Each FCFS baseline serves whichever kind of engine it fronts, as the router reads it back at startup.
- `all_remote`: everything to the provider.

The first two check SLOs before keeping a request local; the rest are
baselines that do not.

### 6.4. Telemetry

The router logs each decline as it happens, with its request and session IDs,
prompt length, and decision below. `--quiet-requests` hides these messages.

`--telemetry <file>` appends one JSON line per request: its `request_id`,
`session_id`, `policy`, `route`, and `decision`; its times in milliseconds on
the router's clock, `arrival_ms`, `dispatch_ms`, when the policy sent or declined
it, `sent_ms`, when its request was written to the engine, `first_token_ms`,
`completion_ms`, and in `token_ms` every token's arrival from the engine;
`prompt_tokens`; `cached_tokens_estimated`, the router's estimate of the engine's
cached prefix for a local request, beside `cached_tokens_reported`, the engine's
own count; `output_tokens`; its deadlines, `ttft_deadline_ms` and `cutoff_ms`;
its outcome, `ttft_miss`, `tpot_miss`, and how far its last token came after one
TPOT per token from its first, in `tpot_overrun_ms`; `caller_request_id`,
its caller's own id for it, else null; and `elapsed_ms` and `remote_ttft_ms`,
what its caller said with it, how long it had held the request and its remote
first-token latency, as given or, from a caller that gave the latency's line,
that line at the prompt's tokens, each null when not given. A time that never
came, such as the cutoff of a request without one, is null, and so is a remote
latency the caller gave as `inf`. The decision is one of:

- `admitted` or `committed`: served locally, dispatched when the checks allowed, or held past its cutoff on a certificate;
- `declined_at_arrival`, `declined_at_cutoff`, or `declined_at_latest_start`: declined back to the caller as it arrived, at its cutoff, or, without a cutoff, at its latest local start;
- `declined_over_context`: declined as it arrived, since the engine's context cannot hold it (Section 6.2);
- `cancelled` or `failed`: its client left, or a stream failed.

A declined request's record has the route `remote` and no tokens, and counts as
a TTFT miss here: whether it met its SLOs is its caller's to record, which the
`caller_request_id` lets it join.

`llm_nimbus.server.telemetry.latency_readings` reads a set of records as the P50,
P90, and P99 of TTFT, from arrival to the first token, and of TPOT, each
response's mean interval after its first token, over the responses of two or more
tokens that the engine served.

### 6.5. Operations

- One router fronts one engine, on the engine's machine. Colocation costs a few cores, for the relay and the decisions; pin the router off the engine scheduler's cores.
- The router keeps no state beyond its process, and its mirror of the engine's cache starts empty, so restart the router and the engine together.
- The operator runs and watches both, so the router does not check the engine's health: when the engine dies, its streams fail with an error, and while it hangs, its requests wait until their clients leave.
- The log shows, at startup, the profile after read-back, the contract's warnings and errors, and the tokenizer check; while serving, failed streams, load snapshots that stay apart from the router's count of running requests for 40 polls in a row, and llama.cpp slots that go to another request than the one that claimed their prefix.

### 6.6. Leases

With `--engine sglang --lease-socket /run/nimbus/leases.sock`, a gateway on
the same host can take a lease for each request. HTTP stays available.
The `llama.cpp` and `generic` adapters serve HTTP only.

Keep one `llm_nimbus.server.leases.LeaseClient` open for all streams with
`async with LeaseClient(path) as client`. The server's `hello` gives the
protocol version, boot id and engine.

- Give `await client.acquire(...)` one of `ids`, a text `prompt`, chat `messages` with the template fields of Section 6.2, or the full `prompt_tokens` count with optional `prefix_ids`. Give only the leading ids you know. The count must match the prompt SGLang runs.
- Pass `max_tokens`, `session_id`, `caller_request_id`, `elapsed_ms` and `remote_ttft_ms` as needed. The latency line uses `remote_ttft_fixed_ms` and `remote_ttft_per_token_ms`. Include only time before the call in `elapsed_ms`. The client accounts for queueing on the socket. With `nimbus_sim`, set `ignore_eos` on the engine.
- A `DeclinedFrame` gives the decision and `ttft_left_ms` for the remote route. An `AcquireError` gives the code and message for this request. Cancelling the acquire ends its wait.
- A `ClientLease` gives the local decision and `cached_tokens_estimated` at dispatch. Include its `engine_fields`, in particular `rid`, in the request to SGLang. Call `lease.sent()` just before writing. A grant that expires on the way back gives code 408. If `sent()` raises `ConnectionError`, get a fresh grant before sending.
- Wrap the stream in `async with lease:`. It sends heartbeats during long quiet periods and releases with `abort=True` (`ended="failed"` on an exception, `"cancelled"` otherwise) unless settled first. Call `lease.observe(produced)` on each chunk to verify the grant is still active and report `first_token` or `progress` automatically, or call `lease.first_token(total)`, `lease.progress(total)` and `lease.heartbeat()` directly. Only a renewal received before use lets the client rely on a later deadline.
- End a completed stream with `lease.complete(output_tokens, cached_tokens_reported)`, either count optional. Expiry and disconnection also cause the router to abort by `rid`.

The router scores the stream from the gateway's observations, including
tokens reported just before cancellation. Full prompts refresh a hybrid
model's matched recurrent state at dispatch just as HTTP requests do, while
a partial `prefix_ids` request counts reuse within that prefix without
reordering saved states (ARCHITECTURE.md Section 2.1).

## 7. Tests

`python -m unittest discover -s tests/server -t .` runs the server's
suite without a GPU or a network, and
`python -m unittest discover -s tests/core -t .` the library's, which
tests the Router and the policies. ARCHITECTURE.md Section 7 says how the suites
are built, and each suite's docstring what it covers.
