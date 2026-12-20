# 接入指南

接入 Nimbus 时，先看谁负责把请求发到云端。一般是网关，也可以是应用本身。
云端密钥就放在发请求的那一端。

如果已经[单独启动了 Nimbus](#standalone)，下面介绍网关怎么处理它的响应。
如果打算在网关或引擎里直接调用 Python 库，可以跳到[进程内接入](#embed)。

## Standalone · 独立服务 { #standalone }

### 通过 HTTP 接入 { #http }

按 [SGLang](sglang.md) 或 [llama.cpp](llama-cpp.md) 教程启动 Nimbus 后，
把网关里的本地推理地址改成 `http://127.0.0.1:8000/v1`。如果改过 `--listen`，这里也要跟着改。

网关要保留原始请求，发给 Nimbus 时设置 `stream: true`。接下来怎么做，取决于 Nimbus 返回的结果。

| Nimbus 返回什么 | 网关怎么处理 |
| --- | --- |
| `200` | 把本地 SSE 流转发给用户。如果中途出错，直接报错，不要把请求再发一遍。 |
| `409` 且 `error.type == "nimbus_declined"` | 可以把原始请求发到云端一次。只带云端 API 需要的请求头。 |
| 其他 `409`、`400`、超时或断连 | 按错误处理。不要自动转到云端。 |

[standalone.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py)
分别用两个 HTTP 客户端访问 Nimbus 和云端。先确认本地能正常返回流式响应，再在应用里设置 `PROVIDER_API_KEY`。

在[仓库根目录](installation.md#run-a-simulation)运行下面的命令。需要安装 `httpx`（`[server]` 已包含）。
把 `--provider` 换成实际的云端地址，`--model` 填两端都能识别的模型名。**调用云端可能产生费用。**

```bash
python -m examples.standalone --model Qwen/Qwen3.6-35B-A3B-FP8 \
  --provider https://provider.example/v1
```

如果请求在网关里已经等了 80 毫秒，就把 [`X-Nimbus-Elapsed-Ms`](server.md#request-headers) 设为 `80`。
Nimbus 会从首个 token 的时间预算里扣掉这 80 毫秒。网关如果能实时估算云端首个 token 的延迟，
还可以通过 `X-Nimbus-Remote-TTFT-Ms` 把这个值传给 Nimbus。

### 用租约直连 SGLang { #leases }

网关和 SGLang 在同一台机器上时，网关可以先通过 Unix socket 向 Nimbus 申请租约。
拿到租约后，网关就能通过 HTTP 直接读取 SGLang 的响应，数据不用再经过 Nimbus。

每个工作进程只需创建一个 [`LeaseClient`](../reference/leases.md)。
收到 `DeclinedFrame` 才可以转到云端，收到 `AcquireError` 要按请求错误处理。
如果用的是 llama.cpp，请走上面的 HTTP 接口。

## Gateway 与 Engine · 进程内接入 { #embed }

在网关或引擎里都可以直接调用 [`Nimbus.lease()`](../reference/api.md)。
同一台引擎的请求要在同一个 asyncio 事件循环里共用一个 `Nimbus` 实例。

两种接法最大的区别在于谁来处理 `remote`。下面两个示例都可以离线运行。

| Nimbus 放在哪里 | 如果 `lease.route == "remote"` |
| --- | --- |
| [网关](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/gateway.py) | 网关直接调用云端 API。和处理本地响应一样，每收到一块就上报新增的 token 数。 |
| [引擎的 HTTP 服务](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/engine.py) | 引擎在生成前返回 `409 nimbus_declined`，让上游网关调用云端。 |

如果你的程序自己管理时钟和定时器，可以用 [`Delivery`](../reference/api.md) 处理调度事件。

### 你的程序还需要做什么

Nimbus 负责调度。分词、收发数据、鉴权和计费仍由你的程序处理。接入时有几个地方容易出错。

- **让 Nimbus 看到完整的负载。** 把 Nimbus 和引擎部署在同一台机器上。发给这台引擎的所有请求都要先经过 Nimbus，包括拿到租约后直连引擎的请求。
- **用实际部署的配置做标定。** 模型、GPU、引擎或启动参数变了，都要重新标定。
- **算准输入长度。** 使用和引擎相同的分词器和对话模板。把能复用的前缀长度传给 `cached_tokens`。不确定时可以填 `0`。排队期间如果有一部分前缀被淘汰，用 `cache_lost(...)` 更新剩余的缓存长度。
- **及时发出请求。** 用回调或 `Delivery` 时，收到 `Dispatch` 后尽量在这一轮事件循环里就发出请求。用 `Lease` 时，排过队的请求会晚一轮被唤醒。
- **用同一个时钟。** `now_ms`、`received_ms` 和 `due_ms` 都要取自同一个单调时钟。不要混用系统日期时间。

处理响应时，用 `Lease` 的程序每收到一块就调用 `lease.tokens(count)`。
引擎如果没接下请求，直接退出上下文即可，不用上报 token。退出时 Nimbus 会自动结算。
用回调或 `Delivery` 的程序要按 [Python API](../reference/api.md) 的说明上报首个 token、完成或取消事件，
最后调用 `settle` 或 `release`。

## 平台集成 { #integrations }

[HybridInference 接入教程](https://www.hybridinference.org/tutorial/#nimbus)演示了一个完整的例子。
Nimbus 判断本地能不能接下请求，HybridInference 负责在需要时调用云端。

注意端口。HybridInference 的示例用 `8001`，本站的示例用 `8000`。
网关里填写的端口要和 Nimbus 实际监听的端口一致。
