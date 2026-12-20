# 在 SGLang 前部署 Nimbus

本例用一张 GPU 运行 SGLang v0.5.23 和 Qwen3.6-35B-A3B-FP8。先装好 SGLang，确认能加载模型权重。

在同一台机器上准备好 Python 3.11–3.14、`jq` 和 `curl`，再建一个空目录存放标定结果。
下面只测试本地推理，用不到云端密钥。

## 1. 启动本地引擎

在第一个终端启动 SGLang，等它能在 `30000` 端口接收请求。如果已有配置相同的空闲实例，可以跳过这一步。

--8<-- "docs/snippets/deploy.md:sglang"

有两个参数和缓存有关。`--kv-events-config` 让 SGLang 发布缓存变化，Nimbus 据此估算一条请求能复用多少个 token。
`--enable-cache-report` 让 SGLang 在处理请求后报告实际命中的 token 数。

`--reasoning-parser` 和 `--tool-call-parser` 这两个参数是给 Qwen3.6 配的。换模型时，记得一起调整。

## 2. 安装 Nimbus 并标定

另开一个终端，进入刚才建好的目录，安装 Nimbus。你可以给 Nimbus 单独建一个虚拟环境。

--8<-- "docs/snippets/deploy.md:install"

接下来要测量引擎处理输入和生成 token 的耗时。**标定会清空引擎缓存，请先暂停其他请求。**
标定时用的 GPU、模型和启动参数要和实际部署时一致。

--8<-- "docs/snippets/deploy.md:fit-sglang"

验证通过后，当前目录下会生成 `fit.json`。换了模型、GPU 或引擎参数之后，需要重新[标定](calibration.md)。

## 3. 设定延迟目标并启动服务

假设你希望用户在 2 秒内看到第一个 token。云端通常需要 300 毫秒返回第一个 token，
之后平均每 10 毫秒输出一个。下面把这些数字写进 `serving.json`。
实际部署时，请换成[你的延迟目标和云端实测值](calibration.md#filling-in-slos-and-provider-defaults)。

--8<-- "docs/snippets/deploy.md:timings"

在同一个终端启动 Nimbus。每台引擎只运行一个 Nimbus 服务，之后发往这台引擎的请求都要先经过它。

--8<-- "docs/snippets/deploy.md:serve-sglang"

## 4. 发送流式请求

打开第三个终端，把这条请求发到 Nimbus 的 `8000` 端口。注意，`30000` 是引擎的端口。

--8<-- "docs/snippets/deploy.md:test-sglang"

先看 HTTP 状态码。

- **`200`** 表示本地引擎接下了请求。响应头里的 `X-Nimbus-Decision` 记录了调度结果，后面是逐块返回的 SSE 数据。
- **`409` 且 `error.type == "nimbus_declined"`** 表示本地没有开始生成。上面的 `curl` 命令到这里就结束了。要让请求自动转到云端，请[接入网关](boundaries.md#http)。

如果结果和预期不同，可以先按[故障排查指南](troubleshooting.md)检查服务状态。
如果网关和 SGLang 在同一台机器上，网关还可以[申请租约后直接读取 SGLang 的响应](server.md#streaming-directly-from-sglang)。
