# 能力边界

`llm_nimbus` 刻意保持极窄的职责范围，以确保核心库零第三方依赖、完全确定性。本页明确
说明这个库**不做什么**，以及嵌入它的宿主必须承担哪些义务。

## 选择接入方式

| 运行位置 | 接口 | 调用方职责 |
| --- | --- | --- |
| 网关内 | [`Nimbus.lease()`](../reference/api.md) | 按决策调用本地引擎或云端，逐块上报新增的 token 数。 |
| 本地引擎的 HTTP 服务内 | [`Nimbus.lease()`](../reference/api.md) | 在本地生成并上报 token，或在生成前向网关返回 `409 nimbus_declined`。 |
| 自行管理时钟和定时器的宿主内 | [`Delivery`](../reference/api.md) | 提供时间戳、推进定时器并执行分发。 |
| 独立进程，通过 HTTP 接入 | [流式 HTTP](server.md#gateway-http-contract) | 从 Nimbus 读取本地响应流，仅在收到 `409 nimbus_declined` 时调用云端。 |
| 独立进程，通过 Unix socket 接入（仅限 SGLang） | [`LeaseClient.acquire()`](server.md#streaming-directly-from-sglang) | 同机网关向 Nimbus 申请准入，获准后直接从 SGLang 读取响应流，用 `lease.observe(count)` 上报新增的 token 数。 |

云端凭据始终由网关或应用管理。使用 `LeaseClient` 时，网关仅在收到
`DeclinedFrame` 后调用云端。收到 `AcquireError` 时按请求错误处理。

## `llm_nimbus` 不做什么

- **不做网络传输，也不调云端 API。** 基础库不建 socket、不读 API Key、不发 HTTP、
  不解析 SSE。即便是可选的 `llm_nimbus.server` 也不调用任何云端 API：它只对接本地引擎，
  用 `transformers` 按 profile 的 `name`（Hugging Face 模型名或本地路径）加载分词器与
  chat 模板，并将拒单决定返回给调用方。
- **不做分词与模板渲染。** 核心库只接收精确的整数 token 长度，不处理原始文本或对话消息。
- **不改推理引擎内核。** Nimbus 是在引擎门外工作的请求级调度器，批处理、分块与显存
  分配仍由引擎自行管理。
- **不做跨进程状态共享或多引擎池化。** 一个 `Delivery` / `Nimbus` 实例在单进程内对应
  一台本地引擎，重启不持久化状态。
- **不做鉴权、计费或多云选路。** 若需要多租户鉴权、配额、计费或多云厂商选择，请在外层
  配合网关使用。

## 宿主必须履行的 7 项契约

为了让 Certified Commitment 的推演准确可信，嵌入 `llm_nimbus` 的宿主需要保证：

1. **精确的输入 token 数**：请求到达时使用引擎同款分词器与 chat template 计算。
2. **前缀缓存命中数与失效通知**：到达时传入 `cached_tokens`（或保守传 `0`），并在
   排队期间前缀被淘汰缩水时调用 `cache_lost(...)`。
3. **报告流式输出并释放请求**。使用 `Lease` 时，对自己转发的每个本地或远端响应块
   调用 `lease.tokens(count)`。引擎拒绝请求时直接退出上下文，无需上报 token。
   退出上下文时自动结算。使用回调或 `Delivery` 时，
   宿主需按 [Python API](../reference/api.md) 的说明报告首字、完成或取消事件，
   并在请求结束后调用 `settle` 或 `release`。
4. **独占本地引擎且同机部署**：不能有其他调用方绕过 Nimbus 直接向这台 GPU 发请求。
5. **收到 `Dispatch` 立即写出**：尽量在事件循环同一轮发往目标路由（注意：`Lease` 对
   排队后放行的请求会晚一轮事件循环）。
6. **使用同配置标定过的 Profile**：引擎、模型、GPU 与启动参数必须与标定产物严格一致。
7. **统一单调时钟**：传入的所有时间参数（`now_ms`、`received_ms`、`due_ms`）必须来自
   同一个单调时钟，不得混入墙上时钟。
