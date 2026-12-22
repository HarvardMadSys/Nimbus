# HTTP server and leases

Run one `llm_nimbus.server` per local engine. Applications can stream through
Nimbus over HTTP. On the same host they can also [request a lease and stream
directly from SGLang](#streaming-directly-from-sglang). In both cases the
caller keeps the provider credentials.

## Starting the server

For a first deployment, follow the [SGLang](sglang.md) or [llama.cpp](llama-cpp.md)
guide to start the engine and prepare `serving.json`. With that profile ready,
start the admission server for your engine.

=== "SGLang"

    --8<-- "docs/snippets/deploy.md:serve-sglang"

=== "llama.cpp"

    --8<-- "docs/snippets/deploy.md:serve-llama"

| Flag | Default | Meaning |
| --- | --- | --- |
| `--profile` | required | Calibrated profile JSON |
| `--engine-url` | required | Local engine base URL (e.g. `http://127.0.0.1:30000`) |
| `--engine` | `sglang` | `sglang`, `llama.cpp`, or `generic` |
| `--kv-events-endpoint` | none | `tcp://` or `ipc://` ZMQ endpoint for SGLang's cache events, in place of the one `/server_info` reports, as across a port forward or a container bridge (`--engine sglang` only) |
| `--policy` | `certified_commit` | One of the [built-in policies](scheduling.md#policies) in `llm_nimbus.POLICIES` |
| `--listen` | `127.0.0.1:8000` | Bind `host:port`, bracketed IPv6 such as `[::1]:8000`, or a Unix socket such as `unix:///run/nimbus/router.sock` |
| `--lease-socket` | none | Separate Unix socket path for SGLang leases, e.g. `/run/nimbus/leases.sock` |
| `--lease-idle-timeout` | `300` | Seconds without a report before a lease expires (`0` disables expiry) |
| `--tokenizer-factory` | none | Load a native text encoder from a trusted local Python function. |
| `--tokenizer-cache-mib` | `128` | MiB per server for rendered prompt prefixes, token IDs and prefix hashes. Set to `0` to disable reuse. |
| `--telemetry` | none | Append-only JSONL telemetry file |
| `--poll-interval` | `0.5` | Load-snapshot consistency check interval in seconds (`0` disables) |
| `--quiet-requests` | off | Suppress per-request dispatch logs |

For a Unix socket, Nimbus refuses to start if anything already occupies the
path. On shutdown it removes only its own socket. Clear a socket left by a
crash before restarting.

### Tokenization

Nimbus renders each chat again so changes to reasoning and tools take effect.
By default it loads `AutoTokenizer` with remote code disabled. For compatible
BPE tokenizers, Nimbus looks for an isolated special token in a rendered
chat or at the end of a sequence. It reuses the common prefix through that
token. If no safe boundary exists, it encodes the full prompt. The cache
budget excludes requests in progress and the engine's KV cache.

If the engine uses a native encoder, pass the same `--tokenizer-factory module:function`
to calibration and serving. This executes local Python code. Use a trusted
package matching the engine revision. The function receives the served
model name and returns one of two pairs.

- `(tokenizer, None)` encodes the original messages in full with
  `tokenizer.apply_chat_template(messages, tools=..., add_generation_prompt=True, tokenize=True, return_dict=False, **kwargs)`.
  It must return a flat list of integer token IDs.
- `(tokenizer, render)` calls `render(messages, tools=..., add_generation_prompt=True, **kwargs)`.
  Return a list of independent segments with `text` and a boolean `allow_special`.
  Nimbus calls `tokenizer.tokenize_segment(text, allow_special=...)` and
  reuses only complete segments where both fields match.

Both forms must support `len(tokenizer)` for calibration and
`tokenizer(text, add_special_tokens=False)["input_ids"]` for plain text.
Keep encoding deterministic and safe for concurrent calls. A cache size
of `0` keeps the selected encoder.

For example, Qwen4 treats a literal `<|im_end|>` in user text differently
from a control token. Install `tiktoken` and put the reviewed
`tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model` and
`tokenizer_config.json` in `/opt/models/fi_qwen4/`. Put this function in
that directory's `__init__.py`.

--8<-- "docs/snippets/deploy.md:tokenizer-factory"

Set `PYTHONPATH=/opt/models` and use `--tokenizer-factory fi_qwen4:load`.
Keep the engine's served name for `--model`.

## Engine launch requirements

=== "SGLang (v0.5.23)"

    --8<-- "docs/snippets/deploy.md:sglang"

    Nimbus sends prompt token IDs to SGLang's `/v1/chat/completions`.
    SGLang parses the reply into `reasoning_content`, `content` and `tool_calls`.
    The two parsers above are specific to Qwen3.6. Choose the parsers that
    match your model.

    At startup, Nimbus reads `/server_info`, verifies the engine contract,
    subscribes to ZMQ KV-cache events, and sends three probe conversations
    through the engine's chat endpoint, one of them offering a tool with its
    call and result in the history. If the engine's prompt count differs from
    Nimbus's, the server refuses to start. A model whose chat template renders
    no tools skips the tool probe, with a warning.

=== "llama.cpp (`llama-server` v0.9.0, b12110)"

    --8<-- "docs/snippets/deploy.md:llama"

    This is the launch for a coding workload: 16 slots of 131,072 tokens each.
    Nimbus reads `/props`, probes batch/slot behavior at startup, and manages
    explicit slot assignment (`id_slot`). `llama-server`'s chat endpoint takes
    no token ids, so it renders the conversation itself; the startup probes
    check that its prompt count matches Nimbus's.

## Streaming directly from SGLang

With `--engine sglang`, add `--lease-socket /run/nimbus/leases.sock` to the
Nimbus startup command. A gateway on the same host can then request admission
over this socket and stream the response directly from SGLang.
The HTTP endpoints stay available.

See the [lease API](../reference/leases.md) for connection setup, admission
and token reporting.

## Gateway HTTP contract

For a generation request, forward the local SSE stream on success. Only
`409` with `error.type == "nimbus_declined"` signals overflow. See the
[gateway example](boundaries.md#http) for how to handle other responses.

- `POST /v1/chat/completions` and `POST /v1/completions` (**streaming only**,
  `"stream": true`). Nimbus relays the engine's chat events, including
  `reasoning_content`, `content` and `tool_calls`.
- `GET /health` returns `{"status": "ok"}` when the HTTP server responds.
- `GET /router/state`: a JSON snapshot of the router: its counts of requests
  (`residents`, `in_flight`, `waiting`, `committed_waiting`, `completed`), its
  KV accounting and limits (`kv_reserved`, `kv_in_use`, `kv_capacity`,
  `context_tokens`, `model_context_tokens`, `max_running_requests`), its
  configuration (`model`, `engine`, `policy`, `slo`, `provider_margin_ms`,
  `capabilities`, and `json_formats`, whether a JSON `response_format` is
  passed on), and the state of its cache mirror (`cache_mirror`) and of its
  last load comparison with the engine (`engine_sync`). With leases enabled,
  it also reports `capabilities.leases` and the count in `leases`.
- `POST /router/flush`: empties the engine's cache and Nimbus's mirror of it.
  Returns `{"flushed": true}`, or `{"flushed": false, "reason": ...}` with
  `409` while Nimbus holds any request, `501` on an engine that cannot flush
  (`generic`), and `502` when the engine refuses. This `409` is not a decline
  and carries no `nimbus` object.

### Request headers

| Header | Meaning |
| --- | --- |
| `X-Nimbus-Remote-TTFT-Ms` | Expected first-token latency (ms) of the caller's remote route. Pass `inf` if the caller has no remote route. |
| `X-Nimbus-Remote-TTFT-Fixed-Ms` and `X-Nimbus-Remote-TTFT-Per-Token-Ms` | The line the remote latency follows: a fixed part (ms) and a time per prompt token (ms). Send both or neither. For a caller that counts the prompt only roughly (e.g. a gateway estimating from bytes): the latency becomes this line at the prompt's exact token count, the same count the TTFT deadline uses. |
| `X-Nimbus-Elapsed-Ms` | Milliseconds the caller already held the request before forwarding; backdates the TTFT deadline and cutoff without clock sync. |
| `X-Nimbus-Request-Id` | Caller's own request ID (stored in telemetry as `caller_request_id`, truncated to 128 chars). |
| `X-Session-Id` | Multi-turn session ID (falls back to body `session_id` or `user`). |

How the remote latency is chosen, which the cutoff counts from:

1. `X-Nimbus-Remote-TTFT-Ms: inf` always means no remote route, even when the
   line is also sent: the request has no cutoff.
2. Otherwise, if the line headers are sent, the latency is the line at the
   prompt's exact token count.
3. Otherwise, `X-Nimbus-Remote-TTFT-Ms` as given.
4. With no header at all, the profile's provider line counts. If the profile
   gives none either, the request gets an `HTTP 400`.

Only one of the two line headers, or a value that is not a number of
milliseconds, also gets an `HTTP 400`.

### Response headers

| Header | Meaning |
| --- | --- |
| `X-Nimbus-Local-Request-Id` | Nimbus's own ID for the request (e.g. `r17`), the `request_id` of its telemetry record. |
| `X-Nimbus-Decision` | `admitted`, or `committed` for a request held past its cutoff on a certificate. |
| `X-Nimbus-Cached-Tokens-Estimated` | Nimbus's estimate, at dispatch, of the tokens of the prompt the engine already holds. |

Every stream the engine serves carries them, even one whose first frame is an
error. A `409` carries none.

### Decline response (`HTTP 409`)

A response begins only with its first local SSE chunk or with a decline, so a
request is never declined after any token has streamed. When declined:

```json
{
  "error": {
    "message": "the engine declines this request; send it remote",
    "type": "nimbus_declined",
    "code": "declined_at_cutoff"
  },
  "nimbus": {
    "request_id": "r17",
    "decision": "declined_at_cutoff",
    "ttft_left_ms": 812.4
  }
}
```

| `decision` | Why Nimbus declined the request |
| --- | --- |
| `declined_at_arrival` | Nimbus declined immediately. For example, even an idle engine would miss TTFT, or `eager` found no room in the next step. |
| `declined_at_cutoff` | The request was still waiting at its remote cutoff with no local commitment. |
| `declined_at_latest_start` | The request had no remote cutoff and reached its latest safe local start time. |
| `declined_over_context` | The input fits the model’s context but exceeds the local engine’s slot or context limit. |

If a client disconnects before the first chunk, Nimbus cancels a queued request.
For an active request, the SGLang adapter sends `/abort_request`. Other adapters
close the stream.

### Unsupported requests (`HTTP 400`)

A request the local route cannot serve as asked returns `HTTP 400` with
`{"detail": "<reason>"}`. Inspect the reason before retrying. Examples include a non-streaming
request, content parts other than text, a `tool_choice` that forces a call,
`parallel_tool_calls: false`, the legacy `functions` and `function_call`
fields, a conversation the chat template refuses, and a prompt or output limit
past the model's context.

A `response_format` of `text` is always accepted. On `/v1/chat/completions`,
`json_object` and `json_schema`, with its `name` and `schema`, are passed on to
an engine whose chat endpoint holds the reply to them: SGLang launched with a
grammar backend. Nimbus reads this from `/server_info` at startup and reports
it as `json_formats` in `GET /router/state`. Everything else returns
`HTTP 400`: any other format type, any format but `text` on `/v1/completions`,
and any format but `text` in front of llama.cpp or a `generic` engine.
