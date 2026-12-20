# Admission server

[Install the `[server]` extra](installation.md) to run `llm_nimbus.server`
alongside a local SGLang or llama.cpp engine. Run one admission server per engine.

```text
            OpenAI-compatible HTTP            streamed tokens
  caller  ---------------------->  Nimbus  ------------------>  local engine, one GPU
    |   <----------------------      |
    |      409: declined             |  holds each request on its own clock and
    v                                |  decides whether and when the engine takes it
  remote provider, the caller's
```

It never calls a remote provider itself. Requests admitted locally stream back
as SSE; requests routed remote are **declined with HTTP `409`** so the caller
(for example, a central multi-tenant gateway) sends them to its own remote
provider.

## Starting the server

Start the engine as described below, then [calibrate the profile and set the SLOs](calibration.md).

```bash
python -m llm_nimbus.server \
  --listen 127.0.0.1:8000 \
  --profile onprem-coding-prefill-prio.json \
  --engine sglang \
  --engine-url http://127.0.0.1:30000
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--profile` | required | Calibrated profile JSON |
| `--engine-url` | required | Local engine base URL (e.g. `http://127.0.0.1:30000`) |
| `--engine` | `sglang` | `sglang`, `llama.cpp`, or `generic` |
| `--kv-events-endpoint` | none | `tcp://` or `ipc://` ZMQ endpoint for SGLang's cache events, in place of the one `/server_info` reports, as across a port forward or a container bridge (`--engine sglang` only) |
| `--policy` | `certified_commit` | Any policy in `llm_nimbus.POLICIES` |
| `--listen` | `127.0.0.1:8000` | Bind `host:port`, bracketed IPv6 such as `[::1]:8000`, or a Unix socket such as `unix:///run/nimbus/router.sock` |
| `--lease-socket` | none | Separate Unix socket path for SGLang leases, e.g. `/run/nimbus/leases.sock` |
| `--lease-idle-timeout` | `300` | Seconds without a report before a lease expires (`0` disables expiry) |
| `--telemetry` | none | Append-only JSONL telemetry file |
| `--poll-interval` | `0.5` | Load-snapshot consistency check interval in seconds (`0` disables) |
| `--quiet-requests` | off | Suppress per-request dispatch logs |

For a Unix socket, Nimbus refuses to start if anything already occupies the
path. On shutdown it removes only its own socket; clear a socket left by a
crash before restarting.

## Engine launch requirements

=== "SGLang (v0.5.23)"

    ```bash
    python -m sglang.launch_server \
      --model-path Qwen/Qwen3.6-35B-A3B-FP8 \
      --port 30000 \
      --max-prefill-tokens 262144 \
      --enable-cache-report \
      --reasoning-parser qwen3 \
      --tool-call-parser qwen3_coder \
      --kv-events-config '{"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557", "bind": true}'
    ```

    A chat request the engine takes goes to SGLang's own `/v1/chat/completions`,
    with the token ids Nimbus rendered, and SGLang splits the reply into
    `reasoning_content`, `content`, and `tool_calls`. Launch it with the
    reasoning and tool-call parsers your model needs; the two above are
    Qwen3.6's.

    At startup, Nimbus reads `/server_info`, verifies the engine contract,
    subscribes to ZMQ KV-cache events, and sends three probe conversations
    through the engine's chat endpoint, one of them offering a tool with its
    call and result in the history. If the engine's prompt count differs from
    Nimbus's, the server refuses to start. A model whose chat template renders
    no tools skips the tool probe, with a warning.

=== "llama.cpp (`llama-server` v0.9.0, b12110)"

    ```bash
    llama-server -m gpt-oss-20b-mxfp4.gguf --port 30000 \
      -np 16 --kv-unified --kv-unified-per-slot 131072 \
      --cache-ram 0 --load-mode dio -fa on -ngl all -b 512 -ub 512
    ```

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

Open one connection per gateway worker with
`async with LeaseClient("/run/nimbus/leases.sock") as client:` and reuse it
across requests. The example below assumes the gateway has already tokenized
the prompt and the [profile includes provider timings](calibration.md#filling-in-slos-and-provider-defaults).
The gateway supplies the two streaming clients and `relay`.

```python
from llm_nimbus.server.leases import AcquireError, DeclinedFrame, LeaseClient


async def serve(client: LeaseClient, prompt_ids, request, engine, provider, relay):
    lease = await client.acquire(ids=prompt_ids)
    if isinstance(lease, AcquireError):
        raise RuntimeError(lease.message)
    if isinstance(lease, DeclinedFrame):
        async for chunk in provider.stream(request):
            await relay(chunk)
        return

    async with lease:
        lease.sent()
        async for chunk in engine.stream(prompt_ids, **lease.engine_fields):
            lease.observe(chunk.count)
            await relay(chunk)
        lease.complete()
```

Pass `lease.engine_fields` through to SGLang, including the request ID
(`rid`) Nimbus needs for cancellation. Call `lease.sent()` immediately before
sending. Each `chunk.count` is the number of **new tokens** in that chunk.
The context manager handles heartbeats and releases an unfinished lease on exit.

## Gateway HTTP contract

Endpoints:

- `POST /v1/chat/completions` and `POST /v1/completions` (**streaming only**,
  `"stream": true`). A local chat reply streams as the engine's chat endpoint
  split it, with `reasoning_content`, `content`, and `tool_calls`; Nimbus
  relays it and holds no model's reply format itself.
- `GET /health`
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

Possible `decision` values:

- `declined_at_arrival`: rejected immediately (e.g. engine cannot meet TTFT even
  idle, or spillover when busy).
- `declined_at_cutoff`: held until remote cutoff, then declined without a
  certificate.
- `declined_at_latest_start`: no cutoff (e.g. `inf` remote latency), reached
  latest safe local start.
- `declined_over_context`: fits the model's context but exceeds the local
  engine's slot/context cap.

If a client disconnects before the first chunk, Nimbus cancels a queued request.
For an active request, the SGLang adapter sends `/abort_request`. Other adapters
close the stream.

### Unsupported requests (`HTTP 400`)

A request the local route cannot serve as asked returns `HTTP 400` with
`{"detail": "<reason>"}`, for the caller to send elsewhere: a non-streaming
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
