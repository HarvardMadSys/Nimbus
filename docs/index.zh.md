---
hide:
  - navigation
  - toc
---

<div class="nimbus-home" markdown>

# Nimbus

Nimbus 是一个 Python 库，帮你在本地 GPU 和云端 API 之间分配推理请求。
根据你对首个 token 延迟和后续输出速度的要求，Nimbus 会判断**哪些请求能留在本地，什么时候开始处理**。

<div class="nimbus-modes" markdown>

-   [Standalone :octicons-arrow-right-16:](guide/installation.md#standalone)

    单独运行 Nimbus，无需改动 SGLang 或 llama.cpp。

-   [Gateway :octicons-arrow-right-16:](guide/gateway.md)

    把 Nimbus 放进网关，由网关调用本地引擎或云端 API。

-   [Engine :octicons-arrow-right-16:](guide/engine.md)

    引擎在生成前判断能否接下请求，处理不了就退回网关。

</div>

[快速上手](guide/installation.md){ .md-button .md-button--primary }
[接入指南](guide/boundaries.md){ .md-button }

![请求流向和三种部署位置，包括独立服务、网关和引擎的 HTTP 服务。](assets/nimbus-admission.svg){ .nimbus-overview }

[工作原理](guide/concepts.md) · [Python API](reference/api.md) · [HTTP API](guide/server.md#gateway-http-contract) · [论文](https://arxiv.org/abs/2612.26123)

</div>
