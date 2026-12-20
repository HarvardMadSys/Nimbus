# SGLang 租约 API

网关和 Nimbus 运行在同一台机器上时，网关可以通过 Unix socket 问 Nimbus 能不能把请求发给 SGLang。
拿到租约后，网关就能通过 HTTP 直接读取 SGLang 的响应。只有调度消息走 socket。

## 建立连接

在 Nimbus 上[启用租约接口](../guide/server.md#streaming-directly-from-sglang)，确认两个进程都能访问 socket 所在的目录。
在网关环境里安装 `llm-nimbus[server]`（0.2.0 或更高版本）。每个工作进程只建一条连接，并发请求共用它。

```python
from llm_nimbus.server.leases import AcquireError, DeclinedFrame, LeaseClient


async def run_worker(serve_requests):
    async with LeaseClient("/run/nimbus/leases.sock") as client:
        await serve_requests(client)
```

## 申请租约并转发响应

传给 `client.acquire()` 的 `prompt_ids` 要和发给 SGLang 的完全一致。
示例假设你已经[填好云端延迟](../guide/calibration.md#filling-in-slos-and-provider-defaults)，
并在网关里准备好了本地和云端的流式客户端，以及转发响应的函数 `relay`。

```python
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

## 拿到结果后怎么处理

如果返回 `DeclinedFrame`，网关可以把请求发到云端。如果返回 `AcquireError`，先看 `code` 和 `message` 排查错误，不要自动转云。

拿到租约后，按下面的顺序处理本地请求。

1. 发给引擎前，调用 `lease.sent()`。将 `lease.engine_fields` 原样传给 SGLang，取消请求时要用到里面的 `rid`。
2. 每收到一块响应，调用 `lease.observe(count)`。传入的是这一块新增的 token 数，返回的是到目前为止的总数。如果这块只有元数据，传 `0`。
3. 正常结束时，调用 `lease.complete()`。如果引擎报告了缓存命中数，可以通过 `cached_tokens_reported` 一起传入。

等待引擎响应时，`async with lease` 会自动发送心跳。请求中断或取消时，退出这个代码块就会释放尚未完成的租约，
并请求引擎停止生成。如果租约过期或连接断开，立即停止读取本地响应。**已经发给用户一部分内容的请求，不要再发到云端。**
