# 快速上手

Nimbus 支持 Python 3.11–3.14。如果你已经在用 SGLang 或 llama.cpp，从下面的独立服务开始就行。
如果你在开发自己的推理服务，也可以把 Nimbus 直接放进[网关](#gateway)或[引擎](#engine)。
无论选哪种方式，云端密钥都放在应用或网关里。

## Standalone · 独立服务 { #standalone }

在引擎所在的机器上安装 Nimbus，单独启动 `llm_nimbus.server`，不用改引擎代码。

--8<-- "docs/snippets/deploy.md:install"

接下来，按 [SGLang](sglang.md) 或 [llama.cpp](llama-cpp.md) 教程测出引擎的实际耗时，启动 Nimbus，再发一条流式请求。
[standalone.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py)
演示了两种情况。引擎接下请求时，应用把响应转给用户。收到 `409 nimbus_declined` 时，应用再调用云端。

一般用 [HTTP](boundaries.md#http) 接入即可。如果网关和 SGLang 在同一台机器上，
还可以向 Nimbus [申请租约](boundaries.md#leases)，再直接从 SGLang 读取响应。具体配置见[网关接入示例](boundaries.md#integrations)。

## Gateway · 嵌入网关 { #gateway }

如果网关已经能调用本地引擎和云端 API，可以在网关的 Python 环境里[安装 `llm-nimbus`](#installation)。
每台引擎只需创建一个 `Nimbus` 实例。收到请求时，调用 [`nimbus.lease()`](../reference/api.md) 决定发往哪里。

结果是 `local` 就调用本地引擎，是 `remote` 就调用云端。无论哪一端返回响应，
都要用 `lease.tokens(count)` 告诉 Nimbus 这一块新增了多少个 token。

[查看网关示例](gateway.md) · [接入时要注意什么](boundaries.md#embed)

## Engine · 嵌入引擎 { #engine }

如果你能修改引擎的 HTTP 服务，就在引擎的 Python 环境里[安装 `llm-nimbus`](#installation)，
处理请求时先调用 [`nimbus.lease()`](../reference/api.md)，再决定是否开始生成。

结果是 `local` 就开始生成，每返回一块响应都上报新增的 token 数。
如果是 `remote`，直接返回 `409 nimbus_declined`，让上游网关去调用云端。引擎不需要云端密钥。

[查看引擎示例](engine.md) · [接入时要注意什么](boundaries.md#embed)

## 安装 { #installation }

在应用的虚拟环境里选择一种安装方式。部署准入服务时选 `[server]`。
`[sglang]` 提供缓存跟踪功能，SGLang 引擎需单独安装。

=== "仅核心库"

    ```bash
    python -m pip install llm-nimbus
    ```

=== "SGLang 缓存镜像"

    ```bash
    python -m pip install 'llm-nimbus[sglang]'
    ```

=== "标定 API"

    ```bash
    python -m pip install 'llm-nimbus[calibrate]'
    ```

=== "准入服务与标定命令行"

    --8<-- "docs/snippets/deploy.md:install"

=== "从源码安装"

    ```bash
    git clone https://github.com/HarvardMadSys/Nimbus.git
    cd Nimbus
    python -m pip install '.[server]'
    ```

## 各安装选项包含哪些功能 { #extras }

| 安装选项 | 额外依赖 | 可用功能 |
| --- | --- | --- |
| *（基础包）* | 无（仅标准库） | `Router`、`Delivery`、`Nimbus`、`Lease`、`Profile`、`make_policy`、`slo_outcome`、`ModeledEngine` |
| `sglang` | `numpy`、`pyzmq`、`msgspec` | `llm_nimbus.engines.sglang`（`CacheMirror`、`read_back`、`problems`、`warnings`、`formats_replies`）与 `sglang_events`（`CacheEvents`） |
| `calibrate` | `numpy`、`orjson` | `llm_nimbus.calibrate.calibrate()`，用你传入的引擎对象做标定 |
| `server` | `sglang` + `calibrate` + `fastapi`、`uvicorn`、`httpx`、`h11`、`transformers`、`jinja2` | `python -m llm_nimbus.server` 准入服务与 `python -m llm_nimbus.server.calibrate` 标定命令 |

## 验证安装

```python
import llm_nimbus

print(llm_nimbus.__version__)
```

如果安装了 `[server]`，再试试下面两条命令，确认都能看到帮助信息。

```bash
python -m llm_nimbus.server --help
python -m llm_nimbus.server.calibrate --help
```

## 没有 GPU 也能试 { #run-a-simulation }

只想看看 Nimbus 会把请求发到哪里？下面的模拟只依赖 Python 标准库，不需要模型权重或 API 密钥。
PyPI 包里没有 `examples/`，所以要先下载源码，再从仓库根目录运行示例。

```bash
git clone --depth 1 https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
python -m examples.simulation
```

[simulation.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/simulation.py)
用三种策略分别跑了同一组 12 个请求。看看输出里的三行 `r3`。这条请求要在 500 毫秒内拿到首个 token，
如果要转到云端，[最晚得在第 170 毫秒发出去](scheduling.md#remote-cutoff)。

- `eager` 发现本地引擎下一轮还腾不出空，立即转云。
- `lazy` 先让请求排队。等到第 170 毫秒还没轮到它，就转到云端。
- `certified_commit` 算出留在本地也来得及，于是继续等。请求在第 292.1 毫秒交给本地引擎，第 462.4 毫秒拿到首个 token。

时间从请求到达时算起。请求转云后，模拟器就不再跟踪它了。

还可以用下面两个示例对比网关和引擎怎么处理同一个长请求。它们都用模拟数据，不需要启动引擎。

```bash
python -m examples.gateway
python -m examples.engine
```

输入太长，本地放不下时，[网关](boundaries.md#embed)会直接调用模拟的云端服务，
引擎则在生成前返回 `409 nimbus_declined`。想知道 Nimbus 怎么做出这个判断，可以看[工作原理](concepts.md)。

## 在本地开发和测试

```bash
git clone https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m unittest discover -s tests -t .
uv run --locked python -m examples.simulation
uv run --locked python -m examples.gateway
uv run --locked python -m examples.engine
uv run --locked python -m examples.standalone --help
uv run --locked python scripts/check_wheel.py
```

`scripts/check_wheel.py` 会重新构建 wheel，然后在独立的虚拟环境里分别测试基础包和
`[sglang]`、`[calibrate]`、`[server]` 三种安装选项。

## 构建本站

```bash
uv sync --locked --group docs
uv run --locked mkdocs serve
```
