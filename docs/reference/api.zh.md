# llm-nimbus Python API

本页列出 `llm_nimbus` 基础包（零第三方依赖）以及可选 extras（`[sglang]`、
`[calibrate]`、`[server]`）的公开 Python API。

## 顶层导出（`llm_nimbus`）

```python
import llm_nimbus
```

`llm_nimbus.__all__` 导出的全部符号：

| 分类 | 公开名称 |
| --- | --- |
| 无事件循环交付层 | `Delivery`、`Delivered`、`Summary` |
| Asyncio 驱动 | `Nimbus`、`Lease` |
| Profile 与模型 | `Profile`、`StepModel`、`SLO`、`Provider` |
| 核心状态机 | `Router`、`Policy`、`RequestState`、`Snapshot` |
| Router 事件 | `Arrival`、`FirstToken`、`Step`、`Completion`、`Timer`、`Cancel`、`CacheLost` |
| Router 意图 | `Dispatch`、`SetTimer` |
| 策略内部动作 | `Mark` |
| 策略与打分 | `make_policy`、`POLICIES`、`slo_outcome` |
| 离线测试桩 | `ModeledEngine` |

包版本号是 `llm_nimbus.__version__`，它不在 `__all__` 里。

## 1. Asyncio 驱动（`Nimbus` 与 `Lease`）

### 上下文管理器入口（`Lease`）

排队请求可能晚一轮事件循环才被唤醒。

在运行中的 asyncio 事件循环内，每台引擎调用一次 `start_driver`，传入
[已标定并填好 SLO 的配置文件](../guide/calibration.md)。同一台引擎的所有请求共用这个实例。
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

离开 `async with` 块时自动结算并释放请求（遇异常记为 `failed`，遇 `CancelledError`
记为 `cancelled`）。

### 回调入口（`Nimbus`）

适用于要求决策产生当轮立即写出派发的低延迟宿主（`llm_nimbus.server` 采用此方式）：

```python
import asyncio

from llm_nimbus import Nimbus


def start_callbacks(profile, handle_dispatch, handle_applied, handle_settled):
    return Nimbus(
        profile,
        "certified_commit",
        on_dispatch=handle_dispatch,
        on_applied=handle_applied,
        on_settled=handle_settled,
        loop=asyncio.get_running_loop(),
    )
```

在运行中的事件循环里调用 `start_callbacks`。宿主实现三个回调。
`handle_dispatch(request_id, route)` 立即派发请求，`handle_applied()` 在本轮所有指令
执行完后运行。对于本地请求，每次调用 `tokens` 报告新增 token 数，流结束时调用
`complete`。等 `handle_settled(request_ids)` 通知完成后，逐个调用
`settle(request_id, token_ms)` 获取摘要并释放请求。省略 `token_ms` 时使用本地流
已上报的 token 到达时间。延迟上报时，按 Nimbus 使用的单调时钟传入观察时间
`observed_ms`（毫秒）。合并上报一段时间内的 token 时，用 `last_ms` 指定区间
终点。无需摘要时可改用 `release(request_id)`。

远端流首个 token 到达时调用 `remote_first_token`，结束时调用 `remote_complete`。
`remote_complete` 或 `cancel` 返回后即可结算或释放请求。

`Nimbus` 常用方法：

- `arrive(request_id, prompt_tokens, *, session_id=None, max_new_tokens=None, cached_tokens=0, received_ms=None, output_limit=None, remote_ttft_ms=None, now_ms=None)`
- `tokens(request_id, count, *, observed_ms=None, last_ms=None) -> list[float]`
- `complete(request_id, output_tokens, *, observed_ms=None)`
- `remote_first_token(request_id)` / `remote_complete(request_id, output_tokens)`
- `cache_lost(request_id, cached_tokens=0)` / `cancel(request_id, *, observed_ms=None)`
- `flush()` 立即交付已收集的 token 边界，不推进定时器。
- `settle(request_id, token_ms=None, *, ended=None) -> Summary`
- `lease(request_id, prompt_tokens, **fields) -> Lease`（fields 即 `arrive` 的参数）与 `release(request_id)`
- `decision(request_id) -> str`、`snapshot() -> Snapshot`、`requests`（只读映射）、`completed`、`close()`

`decision`、`Lease.decision` 与 `Summary.decision` 说明请求为何走该路由：留在引擎的为
`admitted` 或 `committed`，交给云端的为 `remote_at_arrival`、`remote_at_cutoff`、
`remote_at_latest_start` 或 `remote_over_context`。准入服务向调用方返回时把后四个写作
`declined_*`。

## 2. 无事件循环交付层（`Delivery`）

适用于自定义事件循环、同步调度器或基于虚拟单调时钟的离线测试：

```python
from pathlib import Path

from llm_nimbus import Delivery, Profile


delivery = Delivery(Profile.read(Path("profile.json")), "certified_commit")
now_ms = 0.0
dispatches = delivery.arrive(now_ms, "r1", prompt_tokens=1_200, remote_ttft_ms=400.0)
wake_ms = delivery.next_wake_ms()
```

此处使用从零开始的单调时钟。立即按顺序派发 `dispatches` 中的请求。
到达 `wake_ms` 时调用 `delivery.poll(now_ms)`。如果返回 `Delivered` 对象，先处理
其 `dispatches`，再逐个结算或释放 `settled` 中的本地请求。处理下一项前，重新查询
`next_wake_ms()`。远端请求结束或请求被取消时，按上文的回调规则释放请求。

`delivery.flush(now_ms)` 可忽略窗口立即交付已聚拢的步边界。

## 3. 可选 Extras

### SGLang 缓存镜像（`llm-nimbus[sglang]`）

- `llm_nimbus.engines.sglang`：`read_back`、`problems`、`warnings`、`formats_replies`、`CacheMirror`
- `llm_nimbus.engines.sglang_events`：`CacheEvents`（基于 `asyncio` 的 ZMQ 订阅器）

### 标定模块（`llm-nimbus[calibrate]`）

- `llm_nimbus.calibrate`：`calibrate()`、`CalibrationError`、`WORKLOAD_SWEEPS`，以及
  宿主协议 `Engine`、`Client`、`Chunk`、`Usage`。

### 同机准入服务（`llm-nimbus[server]`）

- `python -m llm_nimbus.server`（`llm_nimbus.server.service`：`Service`、`create_app`、`Declined`）
- `python -m llm_nimbus.server.calibrate`
- `llm_nimbus.server.leases` 为 [SGLang 网关](../guide/server.md)提供 `LeaseClient`、`ClientLease`、`DeclinedFrame` 和 `AcquireError`。
- `llm_nimbus.server.telemetry`：`Record`、`Telemetry`、`LatencyReadings`、`latency_readings`
