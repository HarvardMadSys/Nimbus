# Nimbus

**Serving LLMs on Local GPUs with SLO-Aware Remote Offloading**

Nimbus decides which requests a local GPU can serve and when to start them.
It aims to limit remote spending while meeting targets for time to first
token (TTFT) and time per output token (TPOT). Your application sends overflow
requests to its remote provider.

<div class="grid cards" markdown>

-   :material-download: **Installation**

    Python 3.11–3.14, zero runtime dependencies for the core library, plus
    `[sglang]`, `[calibrate]`, and `[server]` extras.

    [:octicons-arrow-right-24: Install](guide/installation.md)

-   :material-lightbulb-on: **Core concepts**

    How latency targets, cached prefixes and remote cutoffs affect routing.

    [:octicons-arrow-right-24: Concepts](guide/concepts.md)

-   :material-server-network: **Admission server**

    Run `python -m llm_nimbus.server` beside SGLang or llama.cpp—stream
    admitted requests and decline overflow with HTTP `409`.

    [:octicons-arrow-right-24: Server](guide/server.md)

-   :material-api: **API reference**

    `Delivery`, `Nimbus`, `Lease`, `Profile`, `Router`, and optional engine and
    calibration modules.

    [:octicons-arrow-right-24: Python API](reference/api.md)

</div>

## Install

=== "Library only"

    ```bash
    python -m pip install llm-nimbus
    ```

=== "Admission server and CLI"

    ```bash
    python -m pip install 'llm-nimbus[server]'
    ```

## Two ways to integrate

=== "In-process Python library (`Lease`)"

    Call `start_driver` once per engine inside a running asyncio loop with the path
    to a [calibrated profile with SLOs](guide/calibration.md). Share the driver across requests.
    Your host supplies the tokenized prompt, original request, two async streaming
    clients and a `relay` coroutine. Each chunk's `count` is the number of new
    tokens on either route. The example assumes 420 ms to the first remote token.
    Call `nimbus.close()` at shutdown after all requests finish.

    ```python
    import asyncio
    from pathlib import Path

    from llm_nimbus import Nimbus, Profile


    def start_driver(path):
        profile = Profile.read(Path(path))
        return Nimbus(profile, "certified_commit", loop=asyncio.get_running_loop())


    async def serve(nimbus, request_id, prompt_ids, request, engine, provider, relay):
        async with nimbus.lease(
            request_id, prompt_tokens=len(prompt_ids), remote_ttft_ms=420.0
        ) as lease:
            if lease.route == "local":
                stream = engine.stream(prompt_ids)
            else:
                stream = provider.stream(request)
            async for chunk in stream:
                lease.tokens(chunk.count)
                await relay(chunk)
        return lease.summary
    ```

=== "Colocated HTTP admission server (`409`)"

    Install the `[server]` extra, [launch the engine](guide/server.md) and
    [calibrate the profile](guide/calibration.md). Run one server per engine.

    ```bash
    python -m llm_nimbus.server \
      --listen 127.0.0.1:8000 \
      --profile onprem-coding-prefill-prio.json \
      --engine sglang \
      --engine-url http://127.0.0.1:30000
    ```

    Send streaming requests with the [gateway headers](guide/server.md#request-headers).
    Forward the response stream on success. On **HTTP `409`**, send the original
    request to your remote provider. See [API boundaries](guide/boundaries.md)
    for the host's responsibilities.
