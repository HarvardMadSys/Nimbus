# Deploy with llama.cpp

This guide uses `llama-server` v0.9.0 (b12110) and a local GPT-OSS 20B checkpoint. Replace `gpt-oss-20b-mxfp4.gguf` with the path to your GGUF file.
On the same host, use Python 3.11–3.14, `jq`, `curl` and a fresh directory for
the profile. You can test the setup without a provider key.

## 1. Start the engine

In the first terminal, start llama.cpp and wait for it to accept requests on
port `30000`. You can reuse an idle engine with the same settings.

--8<-- "docs/snippets/deploy.md:llama"

This coding workload uses 16 slots of 131,072 tokens each. Adjust `-np` and
the per-slot limit to fit available memory. Adding `-c` to this unified KV
configuration can cause Nimbus to overestimate total capacity. Compare the KV
capacity in both startup logs.

## 2. Install Nimbus and calibrate

In a second terminal, install the admission server. You can use a separate
virtual environment for Nimbus.

--8<-- "docs/snippets/deploy.md:install"

**Calibration flushes the engine cache.** Pause other traffic and use the
same GPU, model and launch settings you will use for serving.

--8<-- "docs/snippets/deploy.md:fit-llama"

Use the tokenizer and chat template that match the GGUF file for `--model`.
At startup Nimbus checks that its prompt counts agree with `llama-server`.

## 3. Set latency targets and start Nimbus

The example allows two seconds for the first token. It assumes a provider
that takes 300 ms to return the first token and 10 ms per token thereafter.
Replace these numbers with [your targets and measured timings](calibration.md#filling-in-slos-and-provider-defaults).

--8<-- "docs/snippets/deploy.md:timings"

Start Nimbus in the same terminal. Run one admission server per engine and
route all requests through admission.

--8<-- "docs/snippets/deploy.md:serve-llama"

## 4. Send a streaming request

In a third terminal, send a request to Nimbus on port `8000`. This test stays
on your machine.

--8<-- "docs/snippets/deploy.md:test-llama"

- **`200`** starts a local response. Look for `X-Nimbus-Decision` followed by the SSE stream.
- **`409` with `error.type == "nimbus_declined"`** returns the request before generation. The caller decides whether to send it to a provider.

[Connect a gateway](boundaries.md#http) to handle overflow or
[troubleshoot the response](troubleshooting.md).
