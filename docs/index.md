---
hide:
  - navigation
  - toc
---

<div class="nimbus-home" markdown>

# Nimbus

Nimbus is a Python library for hybrid LLM inference. It decides **which
requests to run locally and when to start them** based on your targets for
time to first token and time per output token.

<div class="nimbus-modes" markdown>

-   [Standalone :octicons-arrow-right-16:](guide/installation.md#standalone)

    Run a separate admission server beside SGLang or llama.cpp.

-   [Gateway :octicons-arrow-right-16:](guide/gateway.md)

    Embed Nimbus in your gateway to route requests locally or to the cloud.

-   [Engine :octicons-arrow-right-16:](guide/engine.md)

    Embed Nimbus in the engine’s HTTP server and return overflow to the gateway.

</div>

[Quickstart](guide/installation.md){ .md-button .md-button--primary }
[Integration Guide](guide/boundaries.md){ .md-button }

![Request flow and the three places Nimbus can run — a standalone server, a gateway, or an engine’s HTTP server.](assets/nimbus-admission.svg){ .nimbus-overview }

[How Nimbus works](guide/concepts.md) · [Python API](reference/api.md) · [HTTP API](guide/server.md#gateway-http-contract) · [Paper](https://arxiv.org/abs/2612.26123)

</div>
