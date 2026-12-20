# Deploy with SGLang

This guide uses SGLang v0.5.23 on one GPU with Qwen3.6-35B-A3B-FP8. Install SGLang in the engine environment and make the model weights available there.
On the same host, use Python 3.11–3.14, `jq`, `curl` and a fresh directory for
the profile. You can test the setup without a provider key.

## 1. Start the engine

In the first terminal, start SGLang and wait for it to accept requests on
port `30000`. You can reuse an idle engine with the same settings.

--8<-- "docs/snippets/deploy.md:sglang"

- `--kv-events-config` publishes the events Nimbus uses to estimate prefix reuse.
- `--enable-cache-report` lets SGLang report actual cache hits.
- The two parser flags are specific to Qwen3.6. Choose parsers for your model.

## 2. Install Nimbus and calibrate

In a second terminal, install the admission server. You can use a separate
virtual environment for Nimbus.

--8<-- "docs/snippets/deploy.md:install"

**Calibration flushes the engine cache.** Pause other traffic and use the
same GPU, model and launch settings you will use for serving.

--8<-- "docs/snippets/deploy.md:fit-sglang"

A successful run writes `fit.json` after validation. [Calibrate again](calibration.md)
if you change the model, GPU or engine configuration.

## 3. Set latency targets and start Nimbus

The example allows two seconds for the first token. It assumes a provider
that takes 300 ms to return the first token and 10 ms per token thereafter.
Replace these numbers with [your targets and measured timings](calibration.md#filling-in-slos-and-provider-defaults).

--8<-- "docs/snippets/deploy.md:timings"

Start Nimbus in the same terminal. Run one admission server per engine and
route all requests through admission.

--8<-- "docs/snippets/deploy.md:serve-sglang"

## 4. Send a streaming request

In a third terminal, send a request to Nimbus on port `8000`. This test stays
on your machine.

--8<-- "docs/snippets/deploy.md:test-sglang"

- **`200`** starts a local response. Look for `X-Nimbus-Decision` followed by the SSE stream.
- **`409` with `error.type == "nimbus_declined"`** returns the request before generation. The caller decides whether to send it to a provider.

[Connect a gateway](boundaries.md#http) to handle overflow or
[troubleshoot the response](troubleshooting.md). A gateway on the same host can also
[stream directly from SGLang](server.md#streaming-directly-from-sglang).
