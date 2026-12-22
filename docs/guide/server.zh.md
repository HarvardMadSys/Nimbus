# HTTP 服务与租约

每台本地引擎只运行一个 `llm_nimbus.server`。通常，应用把请求发给 Nimbus，再从 Nimbus 读取响应。
如果网关和 SGLang 在同一台机器上，网关还可以[申请租约，直接读取 SGLang 的响应](#streaming-directly-from-sglang)。
两种方式都由应用或网关保管云端密钥。

## 启动服务

第一次部署时，先按 [SGLang](sglang.md) 或 [llama.cpp](llama-cpp.md) 教程启动引擎，完成标定并准备好 `serving.json`。
如果已经有了配置文件，选下面对应的命令启动 Nimbus。

=== "SGLang"

    --8<-- "docs/snippets/deploy.md:serve-sglang"

=== "llama.cpp"

    --8<-- "docs/snippets/deploy.md:serve-llama"

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--profile` | 必填 | 标定后填写了延迟目标的 JSON 配置文件路径 |
| `--engine-url` | 必填 | 本地引擎地址（如 `http://127.0.0.1:30000`） |
| `--engine` | `sglang` | `sglang`、`llama.cpp` 或 `generic` |
| `--kv-events-endpoint` | 无 | 如果端口转发或容器网桥让 Nimbus 无法连接 `/server_info` 给出的地址，在这里指定能访问的 ZMQ 地址（`tcp://` 或 `ipc://`）。仅适用于 `--engine sglang`。 |
| `--policy` | `certified_commit` | `llm_nimbus.POLICIES` 中的[内置策略](scheduling.md#policies) |
| `--listen` | `127.0.0.1:8000` | 监听地址 `host:port`、带方括号的 IPv6（如 `[::1]:8000`）或 Unix socket（如 `unix:///run/nimbus/router.sock`） |
| `--lease-socket` | 无 | SGLang 租约专用的 Unix socket 路径，例如 `/run/nimbus/leases.sock` |
| `--lease-idle-timeout` | `300` | 服务端连续多久未收到上报就撤销租约（秒），设为 `0` 关闭超时 |
| `--tokenizer-factory` | 无 | 从可信的本地 Python 函数加载原生文本编码器。 |
| `--tokenizer-cache-mib` | `128` | 每个服务进程用于缓存已渲染的提示词前缀、token ID 和前缀哈希的预算，单位为 MiB。设为 `0` 关闭复用。 |
| `--telemetry` | 无 | 把每条请求的记录追加到指定的 JSONL 文件 |
| `--poll-interval` | `0.5` | 每隔多少秒核对一次 Nimbus 和引擎记录的负载，设为 `0` 关闭 |
| `--quiet-requests` | 关 | 不再为每条请求打印调度日志 |

如果 Unix socket 的路径已被占用，Nimbus 会拒绝启动。正常退出时，Nimbus 只删除自己创建的 socket。
如果上次进程异常退出，先确认没有其他进程在用这个 socket，再手动清理。

### 分词

Nimbus 每轮都会重新渲染对话，以反映历史推理内容和工具定义的变化。
默认通过 `AutoTokenizer` 加载分词器，禁用远程代码。对于兼容的 BPE 分词器，
Nimbus 会检查示例对话的渲染结果和序列结束符，寻找能独立编码的特殊标记。
相同的前缀可以复用到该标记为止。找不到安全边界时，Nimbus 会全量分词。
缓存预算不包括正在处理的请求和引擎的 KV 缓存。

如果引擎使用原生编码器，请在标定和启动服务时传入相同的 `--tokenizer-factory module:function`。
该选项会执行本地 Python 代码，请使用与引擎版本一致的可信包。
函数接收引擎对外提供的模型名，返回以下两种组合之一。

- 返回 `(tokenizer, None)` 时，Nimbus 把原始消息传给
  `tokenizer.apply_chat_template(messages, tools=..., add_generation_prompt=True, tokenize=True, return_dict=False, **kwargs)`，
  每次全量编码，结果应为一维整数 token ID 列表。
- 返回 `(tokenizer, render)` 时，Nimbus 调用 `render(messages, tools=..., add_generation_prompt=True, **kwargs)`。
  返回的列表中，每个片段都应能独立编码，并提供 `text` 和布尔值 `allow_special`。
  Nimbus 调用 `tokenizer.tokenize_segment(text, allow_special=...)`，只复用这两个字段都相同的完整片段。

两种方式都需要支持标定用的 `len(tokenizer)` 和纯文本分词用的
`tokenizer(text, add_special_tokens=False)["input_ids"]`。
请确保编码结果稳定且支持并发调用。缓存设为 `0` 时，仍使用所选编码器。

以 Qwen4 为例，用户正文中的 `<|im_end|>` 字样和同名的控制符会得到不同的 token ID。
请安装 `tiktoken`，把已审查的 `tokenization_qwen4.py`、`encoding_qwen4.py`、
`tiktoken.model` 和 `tokenizer_config.json` 放入 `/opt/models/fi_qwen4/`，
并在该目录的 `__init__.py` 中写入以下函数。

--8<-- "docs/snippets/deploy.md:tokenizer-factory"

设置 `PYTHONPATH=/opt/models` 并传入 `--tokenizer-factory fi_qwen4:load`。
`--model` 仍填引擎对外提供的模型名。

## 本地引擎启动要求

=== "SGLang（v0.5.23）"

    --8<-- "docs/snippets/deploy.md:sglang"

    Nimbus 先把对话转成 token ID，再发到 SGLang 的 `/v1/chat/completions`。
    SGLang 负责把回复拆成 `reasoning_content`、`content` 和 `tool_calls`。
    因此，启动时要选对推理过程和工具调用的解析器。上面的两个解析器适用于 Qwen3.6。

    启动时，Nimbus 会读取 `/server_info`，检查引擎配置并订阅 ZMQ 缓存事件。
    它还会发三组测试对话，核对双方算出的输入 token 数。如果对不上，Nimbus 就不会启动。

    其中一组对话包含工具定义、历史工具调用和调用结果。如果模型的对话模板不支持工具，
    Nimbus 会跳过这组测试并记录一条警告。

=== "llama.cpp（`llama-server` v0.9.0, b12110）"

    --8<-- "docs/snippets/deploy.md:llama"

    这组参数用于编程任务，共 16 个槽位，每个槽位可容纳 131,072 个 token。
    Nimbus 启动时会读取 `/props`，检查批大小和槽位分配方式。处理请求时，Nimbus 用 `id_slot` 指定槽位。

    `llama-server` 的对话接口不接受 token ID，它会用自己的模板重新处理整段对话。
    因此 Nimbus 启动时会发测试请求，确认双方算出的输入 token 数一致。

## 直接从 SGLang 读取响应 { #streaming-directly-from-sglang }

网关和 Nimbus 在同一台机器上时，可以在 `--engine sglang` 的启动命令里加上
`--lease-socket /run/nimbus/leases.sock`。网关通过这个 socket 向 Nimbus 申请租约，
拿到租约后直接从 SGLang 读取响应。原有的 HTTP 接口仍然可用。

具体的连接方式和上报流程见[租约 API](../reference/leases.md)。

## 网关怎么调用 Nimbus { #gateway-http-contract }

`POST /v1/chat/completions` 和 `POST /v1/completions` 都**只支持流式请求**，请设置 `"stream": true`。
引擎负责解析对话回复，Nimbus 原样转发 SSE 流，包括 `reasoning_content`、`content` 和 `tool_calls`。

网关只有在收到 **`409` 且 `error.type == "nimbus_declined"`** 时，才能把请求转到云端。
[网关示例](boundaries.md#http)里列出了其他响应的处理方式。

**检查服务。** `GET /health` 返回 `{"status": "ok"}`，表示 HTTP 服务能响应请求。

**查看负载。** `GET /router/state` 返回当前状态，可以按下面的分类查找字段。

| 想查什么 | 字段 |
| --- | --- |
| 多少请求正在处理、排队或已经完成 | `residents`、`in_flight`、`waiting`、`committed_waiting`、`completed` |
| KV 缓存用量、上下文和并发上限 | `kv_reserved`、`kv_in_use`、`kv_capacity`、`context_tokens`、`model_context_tokens`、`max_running_requests` |
| 模型、调度策略和延迟目标 | `model`、`engine`、`policy`、`slo`、`provider_margin_ms` |
| 引擎支持的功能和 JSON 输出格式 | `capabilities`、`json_formats` |
| 缓存镜像和上一次负载核对结果 | `cache_mirror`、`engine_sync` |
| 是否启用租约及当前租约数 | `capabilities.leases`、`leases`（启用租约后） |

**清空缓存。** `POST /router/flush` 会同时清空引擎缓存和 Nimbus 的缓存镜像。
成功时返回 `{"flushed": true}`。失败时返回 `{"flushed": false, "reason": ...}`。

- `409` 表示 Nimbus 还有请求没处理完。等引擎空闲后再试。这个响应没有 `nimbus` 对象，不能触发转云。
- `501` 表示引擎不支持清空缓存，例如 `generic`。
- `502` 表示引擎拒绝清空缓存。

### 请求头 { #request-headers }

| 请求头 | 什么时候用 |
| --- | --- |
| `X-Nimbus-Remote-TTFT-Ms` | 已知云端返回首个 token 大约需要多少毫秒时，直接填这个值。没有可用的云端服务时传 `inf`。 |
| `X-Nimbus-Remote-TTFT-Fixed-Ms` 和 `X-Nimbus-Remote-TTFT-Per-Token-Ms` | 网关只能粗略估算输入长度时，同时传入固定耗时和每个输入 token 增加的耗时，单位都是毫秒。Nimbus 会用准确的输入 token 数计算云端延迟和首个 token 的截止时间。 |
| `X-Nimbus-Elapsed-Ms` | 请求在网关里已经花了多少毫秒。Nimbus 会相应提前首个 token 的截止时间和最晚转云时间，两台机器不需要对时。 |
| `X-Nimbus-Request-Id` | 网关自己的请求 ID。Nimbus 把它记在日志的 `caller_request_id` 里，最多保留 128 个字符。 |
| `X-Session-Id` | 多轮对话的会话 ID。如果没传，Nimbus 会依次查找请求体里的 `session_id` 和 `user`。 |

如果有多个云端延迟估计值，Nimbus 按以下顺序选用。

1. `X-Nimbus-Remote-TTFT-Ms: inf` 表示没有可用的云端服务。即使同时传了另外两个参数，也不设最晚转云时间。
2. 如果传了固定耗时和每个输入 token 增加的耗时，就用两者算出总延迟。
3. 否则，直接使用 `X-Nimbus-Remote-TTFT-Ms` 的值。
4. 三个请求头都没传时，使用配置文件里的 `provider` 参数。配置文件里也没有可用的值，就返回 `HTTP 400`。

固定耗时和每个 token 的耗时必须成对传入。只传一个，或者传入无效的毫秒数，都会返回 `HTTP 400`。

### 响应头

| 响应头 | 含义 |
| --- | --- |
| `X-Nimbus-Local-Request-Id` | Nimbus 分配的请求 ID，例如 `r17`。用它可以查到日志中对应的 `request_id`。 |
| `X-Nimbus-Decision` | `admitted` 表示本地已接下请求。`committed` 表示 Nimbus 已承诺在本地执行，即使过了最晚转云时间也可以继续等。 |
| `X-Nimbus-Cached-Tokens-Estimated` | 请求发给引擎时，Nimbus 估计有多少个输入 token 可以复用缓存。 |

本地引擎返回的流都带这三个响应头，哪怕第一帧就是错误。`409` 响应不带这三个头。

### 本地无法接下请求（`HTTP 409`）

Nimbus 会等到收到本地的第一块响应，或确定要把请求退回时，才发送 HTTP 状态码。
因此，客户端不会收到一半回复又被要求转到云端。下面是一条退回响应。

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

看 `nimbus.decision` 就能知道为什么退回。

| 值 | 原因 |
| --- | --- |
| `declined_at_arrival` | 请求一到就被退回。比如，即使引擎空闲也来不及返回首个 token，或是使用 `eager` 时引擎下一轮排不下这条请求。 |
| `declined_at_cutoff` | 到了最晚转云时间，请求还在排队，Nimbus 也没有承诺在本地处理。 |
| `declined_at_latest_start` | 请求没有最晚转云时间（例如传了 `inf`），但等到本地最晚可以开始的时刻也没排上。 |
| `declined_over_context` | 输入还在模型的上下文范围内，但超过了本地引擎的单个槽位或上下文上限。 |

如果客户端在第一块响应到达前断开连接，Nimbus 会取消仍在排队的请求。
如果请求已经发给引擎，SGLang 适配器会调用 `/abort_request`，其他适配器会关闭响应流。

### 不支持的请求（`HTTP 400`）

响应体的格式是 `{"detail": "<原因>"}`。先看 `detail`，再决定怎么修改请求。常见原因有以下几种。

- 没有开启流式输出，或消息里含有非文本内容。
- 用 `tool_choice` 强制调用工具，设置了 `parallel_tool_calls: false`，或使用了旧版的 `functions`、`function_call` 字段。
- 对话模板无法处理这组消息，或者输入长度、输出上限超出了模型的上下文范围。

如果错误和 `response_format` 有关，先检查接口和引擎是否支持你要的格式。

| 接口和引擎 | 支持的格式 |
| --- | --- |
| `/v1/chat/completions`，SGLang 已启用 grammar backend | `text`、`json_object`、带 `name` 和 `schema` 的 `json_schema` |
| `/v1/chat/completions`，其他配置（包括 llama.cpp 和 `generic`） | 仅 `text` |
| `/v1/completions`，所有引擎 | 仅 `text` |

Nimbus 启动时从 `/server_info` 读取引擎支持的格式。可以在 `GET /router/state` 的 `json_formats` 里查看结果。
支持的 JSON 格式会原样传给引擎，其他格式会返回 `HTTP 400`。
