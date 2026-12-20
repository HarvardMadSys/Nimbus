# 故障排查

先在运行 Nimbus 的机器上试这两条命令。如果你改过 `--listen`，记得换成实际的地址和端口。

--8<-- "docs/snippets/deploy.md:state"

`/health` 能返回 `ok`，说明 HTTP 服务能响应请求。要看引擎有没有接到请求、队列里还有多少条在等，查 `/router/state`。

## 服务启动失败

| 遇到的问题 | 怎么处理 |
| --- | --- |
| 缺少 TTFT 预算 | 第一次标定后，首个 token 的时间预算默认为零。先[填好延迟参数](calibration.md#filling-in-slos-and-provider-defaults)，再用 `--profile serving.json` 启动服务。 |
| 输入 token 数对不上 | 检查 Nimbus 和引擎是否使用同一版模型、分词器和对话模板。如果用的是 llama.cpp，分词器要和 GGUF 文件匹配。改好后重启。 |
| Unix socket 路径被占用 | 先查有没有进程还在使用这个 socket。确认原进程已退出后，再清理残留的 socket。 |

## 请求出错了

**收到 `400`，先看响应里的 `detail`。** 常见原因是忘了设置 `"stream": true`，消息里含有非文本内容，
或引擎不支持某个[请求选项](server.md#gateway-http-contract)。
如果配置文件里没填云端延迟，就要用[请求头](server.md#request-headers)传入。
没有可用的云端服务时，传 `X-Nimbus-Remote-TTFT-Ms: inf`。

**收到 `409`，先看调用的是哪个接口。**

- 发起推理请求时，只有 `error.type` 为 `nimbus_declined` 才可以[转到云端](boundaries.md#http)。
  `nimbus.decision` 说明退回原因，`nimbus.ttft_left_ms` 告诉你还剩多少毫秒。
- 调用 `/router/flush` 时，`409` 表示还有请求没处理完。等引擎空闲后再清空缓存。

**申请不到租约时**，先看 `/router/state` 里的 `engine` 是否为 `sglang`，`capabilities.leases` 是否为 `true`。
即使 HTTP 能连通，也要单独检查网关和 Nimbus 能否访问同一个 `--lease-socket` 路径。

## 引擎看起来没在跑，或者缓存命中数不对

有请求进来时，连续查几次 `/router/state`。只看一次，可能刚好赶上两个批次之间的空档。
`waiting` 是正在排队的请求数，`committed_waiting` 是其中已经确定留在本地的请求数。

- **用 SGLang 时**，检查 `cache_mirror.subscribed`。订阅成功后，再看引擎处理新输入时 `batches` 有没有增加。
  如果没有，检查 ZMQ 发布地址和 `--kv-events-endpoint`，尤其是用了隧道或容器网桥时。
  `sequence_gap_resets` 增加，说明 Nimbus 漏收了缓存事件。
- **用 llama.cpp 时**，对比 `cache_mirror.busy_slots`、`warm_slots` 和 `total_slots`。
  有些槽位虽然有缓存，存的却是其他请求的内容，这次不一定能复用。

两种引擎都可以核对负载。如果 `engine_sync.enabled` 为真，先看 `last_poll_ok` 和 `last_success_age_ms`，
确认上次检查是否成功、距今多久。如果 `load_apart` 一直在增加，检查有没有请求绕过 Nimbus 直接发给了引擎。

## 追踪一条请求

启动 Nimbus 时加上 `--telemetry requests.jsonl`，给测试请求指定一个唯一的 `X-Nimbus-Request-Id`，比如 `debug-1`。
请求结束后，用这个 ID 查日志。

--8<-- "docs/snippets/deploy.md:trace"

`cached_tokens_estimated` 是 Nimbus 估计的缓存命中数，`cached_tokens_reported` 是引擎报告的实际值。
如果引擎没上报，不能把它当作零命中。对于混合架构的模型，即使 ZMQ 连接正常，
[Nimbus 也可能高估能复用的 token 数](https://github.com/HarvardMadSys/Nimbus/issues/2)。

如果请求被退回，Nimbus 的记录就到此为止。要查用户等了多久才收到云端的第一个 token，请看网关日志。
