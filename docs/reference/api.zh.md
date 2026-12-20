# llm-nimbus Python API

如果你在写异步服务，可以先看 [`Nimbus` 和 `Lease`](#1-asyncio-nimbus-lease)。
如果程序自己管理时钟和事件循环，直接看 [`Delivery`](#2-delivery)。

核心库只依赖 Python 标准库。接入 SGLang、标定引擎或运行独立服务时，再按需[安装可选依赖](#3-extras)。

## 顶层导出（`llm_nimbus`）

```python
import llm_nimbus
```

以下名称都可以从 `llm_nimbus` 直接导入。

| 分类 | 公开名称 |
| --- | --- |
| 手动处理调度事件 | `Delivery`、`Delivered`、`Summary` |
| asyncio 接口 | `Nimbus`、`Lease` |
| Profile 与模型 | `Profile`、`StepModel`、`SLO`、`Provider` |
| 核心状态机 | `Router`、`Policy`、`RequestState`、`Snapshot` |
| Router 事件 | `Arrival`、`FirstToken`、`Step`、`Completion`、`Timer`、`Cancel`、`CacheLost` |
| Router 发出的指令 | `Dispatch`、`SetTimer` |
| 策略内部动作 | `Mark` |
| [调度策略](../guide/scheduling.md#policies)与打分 | `make_policy`、`POLICIES`、`slo_outcome` |
| 模拟引擎 | `ModeledEngine` |

包版本号是 `llm_nimbus.__version__`，它不在 `__all__` 里。

## 1. asyncio 接口（`Nimbus` 与 `Lease`）

### 用 `Lease` 管理一条请求

在运行中的 asyncio 事件循环里，为每台引擎调用一次 `start_driver`，传入[标定好的配置和延迟目标](../guide/calibration.md)。
同一台引擎的所有请求共用这个实例。关闭服务时，等请求全部结束再调用 `nimbus.close()`。

下面的网关示例需要你提供分词后的 `prompt_ids`、原始请求、两个异步流式客户端和转发函数 `relay`。
示例假设云端返回首个 token 需要 420 毫秒。`chunk.count` 只统计当前这块响应新增的 token。

--8<-- "docs/snippets/embed.md:gateway"

退出 `async with` 时，Nimbus 会自动结算并释放请求。如果抛出 `CancelledError`，
结果记为 `cancelled`，其他异常记为 `failed`。

### 用回调处理请求（`Nimbus`）

使用 `Lease` 时，排过队的请求可能晚一轮事件循环才被唤醒。如果你需要在调度结果出来的这一轮就发出请求，
可以像 `llm_nimbus.server` 一样使用回调。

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

在事件循环里调用 `start_callbacks`，传入三个回调函数。

| 回调 | 什么时候调用 | 需要做什么 |
| --- | --- | --- |
| `handle_dispatch(request_id, route)` | Nimbus 选好执行位置时 | 立即把请求发往对应的引擎或云端。 |
| `handle_applied()` | 本轮所有指令执行完时 | 如果要查看本轮调度后的状态，可以在这里读取快照。 |
| `handle_settled(request_ids)` | 本地请求可以结算时 | 逐个调用 `settle(request_id, token_ms)` 获取摘要并释放请求。只想释放请求时，用 `release(request_id)` 即可。 |

**本地请求**每收到一块响应就调用 `tokens` 上报新增的 token 数，流结束时调用 `complete`。
等 `handle_settled` 通知后再结算。省略 `token_ms` 时，Nimbus 会使用之前上报的 token 到达时间。

如果收到 token 后没能马上上报，用 `observed_ms` 传入实际收到的时间，单位为毫秒。
合并上报一段时间内的 token 时，用 `last_ms` 指定结束时间。时间戳要和 Nimbus 使用同一个单调时钟。

**云端请求**收到首个 token 时调用 `remote_first_token`，流结束时调用 `remote_complete`。
`remote_complete` 或 `cancel` 返回后，就可以直接结算或释放请求。

**常用方法和属性**

- `arrive(request_id, prompt_tokens, *, session_id=None, max_new_tokens=None, cached_tokens=0, received_ms=None, output_limit=None, remote_ttft_ms=None, now_ms=None)`
- `tokens(request_id, count, *, observed_ms=None, last_ms=None) -> list[float]`
- `complete(request_id, output_tokens, *, observed_ms=None)`
- `remote_first_token(request_id)` / `remote_complete(request_id, output_tokens)`
- `cache_lost(request_id, cached_tokens=0)` / `cancel(request_id, *, observed_ms=None)`
- `flush()` 立即处理已经收到的 token 事件，不触发定时器。
- `settle(request_id, token_ms=None, *, ended=None) -> Summary`
- `lease(request_id, prompt_tokens, **fields) -> Lease`（`fields` 和 `arrive` 的参数相同）与 `release(request_id)`
- `decision(request_id) -> str`、`snapshot() -> Snapshot`、`requests`（只读映射）、`completed`、`close()`

想知道请求为什么留在本地或转到云端，可以查看 `decision`、`Lease.decision` 或 `Summary.decision`。

- 留在本地的请求会标为 `admitted` 或 `committed`。
- 转到云端的请求会标为 `remote_at_arrival`、`remote_at_cutoff`、`remote_at_latest_start` 或 `remote_over_context`。独立服务在 HTTP 响应里用 `declined_*` 表示这四种情况。

## 2. 自己管理事件循环（`Delivery`）

如果你在用自定义事件循环或同步调度器，或者想用模拟时钟做离线测试，可以直接调用 `Delivery`。

```python
from pathlib import Path

from llm_nimbus import Delivery, Profile


delivery = Delivery(Profile.read(Path("profile.json")), "certified_commit")
now_ms = 0.0
dispatches = delivery.arrive(now_ms, "r1", prompt_tokens=1_200, remote_ttft_ms=400.0)
wake_ms = delivery.next_wake_ms()
```

这个例子里的单调时钟从零开始。先按顺序发出 `dispatches` 里的请求。
到 `wake_ms` 时调用 `delivery.poll(now_ms)`。如果返回 `Delivered`，先发出其中的 `dispatches`，
再逐个结算或释放 `settled` 里的本地请求。每次处理完都要重新调用 `next_wake_ms()`，确认下次唤醒时间。

云端请求结束或请求被取消时，和使用回调时一样，可以直接释放请求。
想立即处理已经收到的 token 事件，可以调用 `delivery.flush(now_ms)`，不用等合并窗口结束。

## 3. 可选依赖 { #3-extras }

### SGLang 缓存镜像（`llm-nimbus[sglang]`）

- `llm_nimbus.engines.sglang`：`read_back`、`problems`、`warnings`、`formats_replies`、`CacheMirror`
- `llm_nimbus.engines.sglang_events`：`CacheEvents`（基于 `asyncio` 的 ZMQ 订阅器）

### 标定模块（`llm-nimbus[calibrate]`）

- `llm_nimbus.calibrate`：`calibrate()`、`CalibrationError`、`WORKLOAD_SWEEPS`，以及引擎适配器需要实现的接口 `Engine`、`Client`、`Chunk`、`Usage`。

### 同机准入服务（`llm-nimbus[server]`）

- `python -m llm_nimbus.server`（`llm_nimbus.server.service`：`Service`、`create_app`、`Declined`）
- `python -m llm_nimbus.server.calibrate`
- `llm_nimbus.server.leases` 为[直连 SGLang 的网关](leases.md)提供 `LeaseClient`、`ClientLease`、`DeclinedFrame` 和 `AcquireError`。
- `llm_nimbus.server.telemetry`：`Record`、`Telemetry`、`LatencyReadings`、`latency_readings`
