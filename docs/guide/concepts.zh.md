# 核心概念

Nimbus 决定每个请求是由本地 GPU 引擎执行还是溢出给调用方的远端云 API，以及何时放行入
引擎。每个请求要么完全在本地完成，要么完全在远端完成。

## 服务模型

- **本地 GPU 引擎**：单 token 边际成本为 0，但算力、KV 显存池和最大并发数均固定；
  空闲会话的前缀缓存在共享 KV 池中按 LRU 保留。
- **远端云供应商**：弹性容量无限、按输入/输出 token 计费，但存在网络开销与高并发
  排队延迟。
- **请求级 SLO**：
    - **TTFT（首字延迟）**：从请求到达起算的截止时间，输入长度不超过
      `ttft_threshold_tokens` 时预算固定，超过后每多一个 token 增加 `ttft_per_token_ms` 毫秒。
    - **TPOT（每输出 token 平均间隔）**：首字之后的平均吐字间隔。由于在线服务无法
      预知回答总长度，Nimbus 为每个在跑请求维护逐字步调线（Prefix Pace），吐字快于
      TPOT 时积攒**时间余量（Slack）**，用于吸收后续新请求 prefill 带来的暂停。

## 上云截止线（Remote Cutoff）

远端吐字速度满足 TPOT 且首字延迟有限时，Nimbus 按下式计算最晚派发到远端的时刻。

```text
cutoff_ms = ttft_deadline_ms - remote_ttft_ms - margin_ms
```

其中 `ttft_deadline_ms` 是 TTFT 截止时刻，`remote_ttft_ms` 是远端路由的预期首字延迟
（可按请求通过 `remote_ttft_ms` 动态传入，或取 profile 里的 provider 延迟线），
`margin_ms` 是派发与网络余量。

- 截止线之前，按预估延迟派发到远端仍有望满足 TTFT 目标。
- 如果截止线在请求到达时已经过去，`certified_commit` 会立刻决策。它可以直接
  放行到本地，承诺稍后在本地执行，或在两者都不可行时退回调用方。
- 若传入 `remote_ttft_ms=math.inf`，或 `provider.stream_ms_per_token` 大于
  `slo.tpot_ms`，则不设上云截止线。

## 认证承诺（Certified Commitment）

过早转发到远端会浪费本地已缓存的前缀。等待过久可能错过首字截止时刻。

Nimbus 默认策略 **`certified_commit`** 基于离线标定好的引擎步长模型，在放行或承诺
留队前依次做三项检查：

1. **KV 与并发容量**：在跑请求加上候选批次（每个请求预留默认 `4,096` token 输出空间）
   不超过引擎 KV 池和并发上限。
2. **TPOT 安全**：新批次的 prefill 不会把任何正在 decode 的请求拖过下一个步调目标
   （同时支持 Prefill 优先引擎与 Mixed Chunk 混合批处理引擎）。
3. **TTFT 安全**：计划中所有已承诺请求都能在各自 TTFT 截止时刻前产出首字。

当请求等到它的上云截止线时，`certified_commit` 会向前推演未来若干 decode 步：

- 如果能找到满足以上条件的计划，Nimbus 就承诺在本地执行，可以让请求越过截止线继续等待。
- 如果没有可行的计划，Nimbus 会将请求退回给调用方。

## 内置策略一览

| 策略名 | SLO 感知 | 行为 |
| --- | --- | --- |
| `certified_commit` *（默认）* | 是 | 安全放行，且仅在具备认证计划时越过 cutoff 留队 |
| `greedy` | 是 | 按 FCFS 做安全准入；到 cutoff 直接卸载，不做承诺 |
| `fcfs_spillover` | 否 | 到达时引擎能立刻启动才留本地，否则直接卸载 |
| `fcfs_cutoff` | 否 | 按 FCFS 排队，等到 cutoff 仍未进场则卸载 |
| `fcfs` | 否 | 全部放本地（仅超上下文/显存上限的请求除外） |
| `all_remote` | 否 | 到达时全部路由远端 |

## 交付规则与步边界聚拢

无 I/O 的 `Router` 依赖严格的事件到达顺序，由交付层 `Delivery` 自动保障：

- 在最短预测 decode step 的 1/4 窗口内到达的本地 token 会聚拢为同一个**步边界
  （Boundary）**，并严格按 `FirstToken` → `Completion` → `Step` 顺序送入 `Router`，
  确保策略大约每个引擎步决策一次。
- 每个请求的每种定时器（`cutoff`、`latest_local`）最多保留一个，一旦转发首字立即作废。
- `Nimbus` 用单个 `asyncio` 定时器句柄驱动 `Delivery`。
