# 请求调度

## 最晚什么时候要转到云端？ { #remote-cutoff }

从首个 token 的截止时间里，减去云端预计要花的时间，再留出转发和网络传输的余量，
就能算出最晚转云时间（Remote Cutoff）。

```text
cutoff_ms = ttft_deadline_ms - remote_ttft_ms - margin_ms
```

`ttft_deadline_ms` 是用户最晚应该收到首个 token 的时刻，`margin_ms` 是预留的时间。
云端首个 token 的预计延迟 `remote_ttft_ms` 可以随请求传入，也可以由 Nimbus 根据配置文件中的
`provider` 参数和输入长度估算。

请求到达时，如果已经过了最晚转云时间，`certified_commit` 会立刻判断本地能否按时返回首个 token。
能马上开始就直接执行，能[承诺稍后执行](commitment.md)就继续排队。两种办法都行不通时，Nimbus 会退回请求。

如果没有可用的云端服务（`remote_ttft_ms=math.inf`），或者云端输出太慢
（`provider.stream_ms_per_token` 大于 `slo.tpot_ms`），Nimbus 就不设最晚转云时间。

## 内置策略 { #policies }

| 策略 | 本地引擎忙时怎么处理？ |
| --- | --- |
| `certified_commit`（独立服务默认） | 如果[本地执行计划](commitment.md)能同时满足 TTFT 和 TPOT 的要求，即使过了最晚转云时间，请求也可以继续等。 |
| `eager` | 如果本地引擎下一轮还处理不了，就立即转云。 |
| `lazy` | 按到达顺序排队，分批交给引擎。到了最晚转云时间还没轮到，就转到云端。 |

想试试 `lazy`，启动服务时加上 `--policy lazy`，或在 Python 里用 `Nimbus(profile, policy="lazy")`。
也可以先跑一遍[离线示例](installation.md#run-a-simulation)，看看三种策略会怎么处理同一条请求。

## 同一轮解码的结果怎么处理

同一轮解码里，不同请求的 token 可能相隔很短的时间陆续到达。
为了让调度频率接近引擎的解码频率，`Delivery` 会把这段时间内收到的本地 token 放在一起处理。

- 合并窗口取预计最短单步解码耗时的四分之一。窗口内的事件按 `FirstToken` → `Completion` → `Step` 的顺序交给 `Router`。
- 每条请求最多各有一个 `cutoff` 和 `latest_local` 定时器。转发首个 token 后，这两个定时器就失效了。
- `Nimbus` 只用一个 `asyncio` 定时器来驱动 `Delivery`。
