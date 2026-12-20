# 将 Nimbus 嵌入引擎

如果你维护引擎的 HTTP 服务，可以在生成开始前让 Nimbus 判断本地能否接下请求。
引擎只处理能留在本地的请求，其余的退回给上游网关。云端密钥也只需要放在网关里。

如果只想运行现成的引擎，直接按 [SGLang](sglang.md) 或 [llama.cpp](llama-cpp.md) 教程部署即可。

## 在生成前决定是否接下请求

[安装核心库](installation.md#installation)后，先[标定引擎并填好云端延迟](calibration.md)，
再为每台引擎[创建一个调度器](../reference/api.md)。把 `nimbus.lease()` 放在分词之后、开始生成之前。

--8<-- "docs/snippets/embed.md:engine"

这里的 `generate` 是引擎自己的生成函数，`relay` 负责把每批 token 发给客户端。
如果 Nimbus 返回 `remote`，就调用 `decline`，按 [HTTP 接口约定](server.md#gateway-http-contract)返回错误信息。

只有收到 `409` 且 `error.type == "nimbus_declined"`，网关才能把原始请求转到云端。
如果本地已经开始输出，即使连接中断，也不要把同一条请求再发一次。

## 试跑示例

在[仓库根目录](installation.md#run-a-simulation)运行 [engine.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/engine.py)。

```bash
python -m examples.engine
```

短请求返回 `200` 和本地生成的 token ID。长请求返回 `409`。
引擎的工作到这里就结束了。接下来由[网关](gateway.md)决定是否调用云端。
