# 安装

使用 Python 3.11–3.14。建议先激活虚拟环境。核心库只依赖 Python 标准库。

根据所需功能选择一条安装命令。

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

    ```bash
    python -m pip install 'llm-nimbus[server]'
    ```

=== "从源码安装"

    ```bash
    git clone https://github.com/HarvardMadSys/Nimbus.git
    cd Nimbus
    python -m pip install '.[server]'
    ```

## Extras 分层一览

| Extra | 额外依赖 | 提供能力 |
| --- | --- | --- |
| *（基础包）* | 无（仅标准库） | `Router`、`Delivery`、`Nimbus`、`Lease`、`Profile`、`make_policy`、`slo_outcome`、`ModeledEngine` |
| `sglang` | `numpy`、`pyzmq`、`msgspec` | `llm_nimbus.engines.sglang`（`CacheMirror`、`read_back`、`problems`、`warnings`、`formats_replies`）与 `sglang_events`（`CacheEvents`） |
| `calibrate` | `numpy`、`orjson` | `llm_nimbus.calibrate.calibrate()`，通过宿主传入的引擎对象完成标定 |
| `server` | `sglang` + `calibrate` + `fastapi`、`uvicorn`、`httpx`、`h11`、`transformers`、`jinja2` | `python -m llm_nimbus.server` 准入服务与 `python -m llm_nimbus.server.calibrate` 标定命令 |

## 验证安装

```python
import llm_nimbus

print(llm_nimbus.__version__)
```

安装 `[server]` 后，可验证两个命令行入口是否就绪：

```bash
python -m llm_nimbus.server --help
python -m llm_nimbus.server.calibrate --help
```

## 命名说明

| 项目 | 名称 |
| --- | --- |
| PyPI 分发包名 | `llm-nimbus` |
| Python import 名 | `llm_nimbus` |

分发包名使用连字符，import 名使用下划线。

## 仓库本地开发与验证

```bash
git clone https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m unittest discover -s tests -t .
uv run --locked python examples/simulation.py
uv run --locked python examples/gateway.py
uv run --locked python examples/engine.py
uv run --locked python examples/standalone.py --help
uv run --locked python scripts/check_wheel.py
```

`scripts/check_wheel.py` 会构建全新的 wheel，并在隔离虚拟环境中依次验证零依赖基础包、
`[sglang]`、`[calibrate]` 与 `[server]` 四个层级。

## 构建本站

```bash
uv sync --locked --group docs
uv run --locked mkdocs serve
```
