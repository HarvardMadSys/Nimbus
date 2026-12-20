# 将 Nimbus 嵌入网关

如果你的网关已经能调用本地引擎和云端 API，可以让 Nimbus 决定每条请求发往哪里。
在网关的 Python 环境里[安装 `llm-nimbus`](installation.md#installation) 即可。
如果 Nimbus 已经作为独立服务运行，请改用 [HTTP 或租约接口](boundaries.md#standalone)。

## 把请求发到哪一端

先用[标定好的配置](calibration.md)在网关的 asyncio 事件循环里为每台引擎创建一个 `Nimbus` 实例。
发往同一台引擎的请求共用这个实例。

收到请求后，按本地引擎的对话模板和分词器算出 `prompt_ids`。原始请求也要留着，转到云端时会用到。

--8<-- "docs/snippets/embed.md:gateway"

示例假设云端需要 420 毫秒才能返回首个 token。接入时换成你自己的估计值。

每收到一块响应，就调用 `lease.tokens(chunk.count)`。这里只传**这一块新增的 token 数**，本地和云端都一样。
退出 `async with` 时，Nimbus 会自动结算这条请求。关闭网关前，等所有请求结束再调用 `nimbus.close()`。

## 试跑示例

在[仓库根目录](installation.md#run-a-simulation)运行 [gateway.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/gateway.py)。

```bash
python -m examples.gateway
```

短请求由本地引擎处理。长请求超过了本地单个槽位的容量，网关会调用模拟的云端服务。
你会看到两条请求都收到了回复。
