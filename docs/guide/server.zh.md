# 准入服务（Admission Server）

[安装 `[server]` 扩展](installation.md)后，在每台本地 GPU 引擎（SGLang 或 llama.cpp）
旁运行一个 `llm_nimbus.server` 进程。

```text
            OpenAI 兼容 HTTP                   流式 tokens
  调用方   ---------------------->  Nimbus  ------------------>  本地单卡 GPU 引擎
    |     <----------------------      |
    |        409: 退回（declined）      |  按自身时钟排队，决定是否由本地接纳及何时派发
    v                                  |
  调用方自己的远端云供应商
```

它自身不调用任何云端 API：本地接纳的请求直接流式返回 SSE；判定走远端的请求统一返回
**HTTP `409`**，由调用方（如多租户中心网关）发往自己的云端供应商。

## 启动服务

先按下文要求启动引擎，然后[标定配置文件并填写 SLO](calibration.md)。

```bash
python -m llm_nimbus.server \
  --listen 127.0.0.1:8000 \
  --profile onprem-coding-prefill-prio.json \
  --engine sglang \
  --engine-url http://127.0.0.1:30000
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--profile` | 必填 | 标定好的 profile JSON 路径 |
| `--engine-url` | 必填 | 本地引擎地址（如 `http://127.0.0.1:30000`） |
| `--engine` | `sglang` | `sglang`、`llama.cpp` 或 `generic` |
| `--kv-events-endpoint` | 无 | SGLang 缓存事件的 ZMQ 地址（`tcp://` 或 `ipc://`），用于替代 `/server_info` 上报的地址，例如经端口转发或容器网桥访问时（仅 `--engine sglang`） |
| `--policy` | `certified_commit` | `llm_nimbus.POLICIES` 中的任意策略 |
| `--listen` | `127.0.0.1:8000` | 监听地址 `host:port`、带方括号的 IPv6（如 `[::1]:8000`）或 Unix socket（如 `unix:///run/nimbus/router.sock`） |
| `--lease-socket` | 无 | SGLang 租约专用的 Unix socket 路径，例如 `/run/nimbus/leases.sock` |
| `--lease-idle-timeout` | `300` | 服务端连续多久未收到上报就撤销租约（秒），设为 `0` 关闭超时 |
| `--telemetry` | 无 | 追加写入请求级 JSONL 遥测日志 |
| `--poll-interval` | `0.5` | 引擎负载快照一致性巡检周期（秒，`0` 关闭） |
| `--quiet-requests` | 关 | 关闭逐请求调度日志 |

使用 Unix socket 时，若该路径已被占用，Nimbus 会拒绝启动。退出时只删除自己创建的
socket；进程崩溃后残留的 socket 需在重启前手动清理。

## 本地引擎启动要求

=== "SGLang（v0.5.23）"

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

    本地接下的 chat 请求会带着 Nimbus 渲染好的 token ids 发到 SGLang 自己的
    `/v1/chat/completions`，由 SGLang 把回复拆成 `reasoning_content`、`content` 和
    `tool_calls`。所以启动 SGLang 时要带上模型对应的 reasoning parser 和 tool-call
    parser，上面两个是 Qwen3.6 用的。

    启动时 Nimbus 会读取 `/server_info`、校验引擎契约、订阅 ZMQ KV 缓存事件，并通过引擎的
    chat 接口发三个探针对话，其中一个带工具，历史里有工具调用和结果。引擎报的 prompt
    token 数和 Nimbus 算的不一致，服务就拒绝启动。若模型的 chat template 渲染不了工具，
    就跳过带工具的那个探针，并打一条 warning。

=== "llama.cpp（`llama-server` v0.9.0, b12110）"

    ```bash
    llama-server -m gpt-oss-20b-mxfp4.gguf --port 30000 \
      -np 16 --kv-unified --kv-unified-per-slot 131072 \
      --cache-ram 0 --load-mode dio -fa on -ngl all -b 512 -ub 512
    ```

    以上是 coding 场景的启动参数：16 个 slot，每个 131,072 token。
    Nimbus 会读取 `/props`、在启动时探测批大小与 slot 行为，并显式管理 `id_slot`。
    `llama-server` 的 chat 接口不接受 token ids，会自己再渲染一遍对话，由启动探针检查它的
    prompt token 数与 Nimbus 一致。

## 网关直接从 SGLang 读取流 { #streaming-directly-from-sglang }

使用 `--engine sglang` 且网关与 Nimbus 同机时，可在 Nimbus 启动命令中加上
`--lease-socket /run/nimbus/leases.sock`。网关通过这个 socket 向 Nimbus
申请准入，获准后直接从 SGLang 读取响应流。原有 HTTP 接口仍可使用。

每个网关工作进程用 `async with LeaseClient("/run/nimbus/leases.sock") as client:`
建立一条连接，供多个请求复用。下面的示例假设网关已完成分词，且 profile
中已配置云端时延。网关提供本地和云端的流式客户端以及转发函数 `relay`。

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

将 `lease.engine_fields` 传给 SGLang，其中的请求 ID（`rid`）用于取消请求。
在发送前调用 `lease.sent()`。每个 `chunk.count` 表示该块**新增的 token 数**。
上下文管理器负责发送心跳，退出时会释放未完成的租约。

## 与上游网关的 HTTP 协议契约 { #gateway-http-contract }

暴露接口：

- `POST /v1/chat/completions` 与 `POST /v1/completions`（**仅支持流式** `"stream": true`）。
  本地 chat 回复按引擎 chat 接口拆好的样子流式返回（`reasoning_content`、`content`、
  `tool_calls`），Nimbus 只转发，自己不解析任何模型的回复格式。
- `GET /health`
- `GET /router/state`：返回路由器状态的 JSON 快照：请求计数（`residents`、`in_flight`、
  `waiting`、`committed_waiting`、`completed`）、KV 用量与上限（`kv_reserved`、
  `kv_in_use`、`kv_capacity`、`context_tokens`、`model_context_tokens`、
  `max_running_requests`）、配置（`model`、`engine`、`policy`、`slo`、
  `provider_margin_ms`、`capabilities`，以及表示是否透传 JSON `response_format` 的
  `json_formats`），还有缓存镜像（`cache_mirror`）与最近一次引擎负载比对
  （`engine_sync`）的状态。启用租约后，还会返回 `capabilities.leases` 和租约计数 `leases`。
- `POST /router/flush`：清空引擎缓存及 Nimbus 的缓存镜像。成功时返回
  `{"flushed": true}`；否则返回 `{"flushed": false, "reason": ...}`：Nimbus 仍持有请求时
  为 `409`，引擎不支持清空（`generic`）时为 `501`，引擎拒绝时为 `502`。这里的 `409`
  不是退回，不带 `nimbus` 对象。

### 请求头 { #request-headers }

| 请求头 | 含义 |
| --- | --- |
| `X-Nimbus-Remote-TTFT-Ms` | 调用方远端路由的预期首字延迟（毫秒）。若无可用远端请传 `inf`。 |
| `X-Nimbus-Remote-TTFT-Fixed-Ms` 与 `X-Nimbus-Remote-TTFT-Per-Token-Ms` | 远端延迟所遵循的直线：固定部分（毫秒）和每个 prompt token 的耗时（毫秒）。两个要么都传、要么都不传。适合只能粗略估计 prompt 长度的调用方（如按字节估算的网关）：远端延迟取这条线在 prompt 精确 token 数处的值，与 TTFT 截止时刻用的是同一个数。 |
| `X-Nimbus-Elapsed-Ms` | 调用方转发前已持有的毫秒数；用于将 TTFT 截止时刻与 cutoff 向前扣减，无需跨机时钟同步。 |
| `X-Nimbus-Request-Id` | 调用方自己的请求 ID（写入 telemetry 的 `caller_request_id`，截断至 128 字符）。 |
| `X-Session-Id` | 多轮会话 ID（未传时依次回退到请求体 `session_id` 或 `user`）。 |

远端延迟决定 cutoff 的位置，取值顺序如下：

1. `X-Nimbus-Remote-TTFT-Ms: inf` 永远表示没有远端路由，即使同时传了直线，请求也没有 cutoff。
2. 否则，传了直线的两个请求头，就取直线在 prompt 精确 token 数处的值。
3. 否则，取 `X-Nimbus-Remote-TTFT-Ms` 传入的值。
4. 三个请求头都没传，就用 profile 里的远端延迟线；profile 也没配，请求返回 `HTTP 400`。

直线的两个请求头只传了一个，或者值不是合法的毫秒数，同样返回 `HTTP 400`。

### 响应头

| 响应头 | 含义 |
| --- | --- |
| `X-Nimbus-Local-Request-Id` | Nimbus 为该请求分配的 ID（如 `r17`），即 telemetry 记录中的 `request_id`。 |
| `X-Nimbus-Decision` | `admitted`；凭证书在 cutoff 之后仍留在本地的请求为 `committed`。 |
| `X-Nimbus-Cached-Tokens-Estimated` | 派发时 Nimbus 估计的、引擎已缓存的 prompt token 数。 |

凡由引擎服务的流都带这三个响应头，即使首帧就是错误。`409` 响应不带。

### 退回响应（`HTTP 409`）

响应在首个本地 chunk 到达或退回前不会发送状态码，因此绝不会在吐字后中途退回。退回时返回：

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

`decision` 的四种取值：

- `declined_at_arrival`：到达时即退回（例如本地空机都赶不上预算，或 Spillover 见忙即退）。
- `declined_at_cutoff`：等到上云截止线仍无法签发安全证书，准时退回。
- `declined_at_latest_start`：无 cutoff（如传入 `inf`）时等到本地最晚启动时刻仍无法排上。
- `declined_over_context`：未超模型上下文，但超出本地引擎单槽/上下文上限。

若客户端在首字到达前断开连接，服务会取消排队中的请求。对于已派发的请求，
SGLang 适配器会发送 `/abort_request`，其他适配器则关闭响应流。

### 不支持的请求（`HTTP 400`）

本地路由无法按要求服务的请求返回 `HTTP 400`，响应体为 `{"detail": "<原因>"}`，由调用方
转发到别处：非流式请求、文本以外的 content part、强制调用工具的 `tool_choice`、
`parallel_tool_calls: false`、旧版 `functions` 与 `function_call` 字段、chat 模板拒绝
渲染的对话，以及超出模型上下文的 prompt 或输出上限。

`response_format` 为 `text` 时始终接受。在 `/v1/chat/completions` 上，`json_object` 与
带 `name` 和 `schema` 的 `json_schema` 会透传给 chat 接口能按格式约束回复的引擎，即
启用了 grammar backend 的 SGLang。Nimbus 在启动时从 `/server_info` 读取这一能力，并在
`GET /router/state` 的 `json_formats` 中给出。其余情况一律返回 `HTTP 400`：其他格式
类型、`/v1/completions` 上任何非 `text` 的格式，以及 llama.cpp 或 `generic` 引擎前
任何非 `text` 的格式。
