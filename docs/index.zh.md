# Nimbus

**在本地 GPU 上提供 LLM 服务，并以 SLO 感知的方式向远端卸载**

Nimbus 在本地 GPU 与按 token 计费的远端服务之间分配推理请求。
它根据首字延迟（TTFT）和后续 token 的平均间隔（TPOT）目标判断本地引擎
何时能接收请求，尽量减少远端开销。调用方负责把溢出的请求发往远端。

<div class="grid cards" markdown>

-   :material-download: **安装**

    支持 Python 3.11–3.14，核心库零第三方依赖，按需选装 `[sglang]`、
    `[calibrate]` 与 `[server]`。

    [:octicons-arrow-right-24: 安装](guide/installation.md)

-   :material-lightbulb-on: **核心概念**

    了解延迟目标、前缀缓存和上云截止线如何影响路由决策。

    [:octicons-arrow-right-24: 核心概念](guide/concepts.md)

-   :material-server-network: **准入服务**

    在 SGLang 或 llama.cpp 旁运行 `llm_nimbus.server`：能接就本地流式返回，
    溢出的请求以 HTTP `409` 退回给上游网关。

    [:octicons-arrow-right-24: 准入服务](guide/server.md)

-   :material-api: **API 参考**

    `Delivery`、`Nimbus`、`Lease`、`Profile`、`Router` 以及可选引擎与标定模块。

    [:octicons-arrow-right-24: Python API](reference/api.md)

</div>

## 安装

=== "仅核心库"

    ```bash
    python -m pip install llm-nimbus
    ```

=== "准入服务与标定命令行"

    ```bash
    python -m pip install 'llm-nimbus[server]'
    ```

## 两种接入方式

=== "进程内嵌入 Python 库（`Lease`）"

    在运行中的 asyncio 事件循环内，每台引擎调用一次 `start_driver`，传入
    [已标定并填好 SLO 的配置文件](guide/calibration.md)。同一台引擎的所有请求共用这个实例。
    宿主提供分词后的 `prompt_ids`、原始请求、两个异步流客户端和转发函数 `relay`。
    `chunk.count` 是本次新增的 token 数。示例假设远端首字延迟为 420 毫秒。
    所有请求结束后，在关闭服务时调用 `nimbus.close()`。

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

=== "同机 HTTP 准入进程（`409` 退回）"

    先安装 `[server]`，再按[准入服务指南](guide/server.md)启动引擎并
    [标定配置文件](guide/calibration.md)。每台引擎运行一个准入服务。

    ```bash
    python -m llm_nimbus.server \
      --listen 127.0.0.1:8000 \
      --profile onprem-coding-prefill-prio.json \
      --engine sglang \
      --engine-url http://127.0.0.1:30000
    ```

    网关按[请求头约定](guide/server.md#request-headers)发送流式请求。
    本地引擎接下请求时，网关转发响应流。收到 **HTTP `409`** 时，网关将原请求
    发往自己的远端服务。详见[能力边界](guide/boundaries.md)。
