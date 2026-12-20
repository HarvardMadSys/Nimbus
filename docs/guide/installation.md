# Installation

Use Python 3.11–3.14 in a virtual environment. The core library uses only
the standard library.

Choose one command for the features you need.

=== "Library only"

    ```bash
    python -m pip install llm-nimbus
    ```

=== "SGLang cache mirror"

    ```bash
    python -m pip install 'llm-nimbus[sglang]'
    ```

=== "Calibration API"

    ```bash
    python -m pip install 'llm-nimbus[calibrate]'
    ```

=== "Admission server and CLI"

    ```bash
    python -m pip install 'llm-nimbus[server]'
    ```

=== "From source"

    ```bash
    git clone https://github.com/HarvardMadSys/Nimbus.git
    cd Nimbus
    python -m pip install '.[server]'
    ```

## Extras at a glance

| Extra | Added packages | What it enables |
| --- | --- | --- |
| *(base)* | none (stdlib only) | `Router`, `Delivery`, `Nimbus`, `Lease`, `Profile`, `make_policy`, `slo_outcome`, `ModeledEngine` |
| `sglang` | `numpy`, `pyzmq`, `msgspec` | `llm_nimbus.engines.sglang` (`CacheMirror`, `read_back`, `problems`, `warnings`, `formats_replies`) and `sglang_events` (`CacheEvents`) |
| `calibrate` | `numpy`, `orjson` | `llm_nimbus.calibrate.calibrate()` against a host-supplied engine object |
| `server` | `sglang` + `calibrate` + `fastapi`, `uvicorn`, `httpx`, `h11`, `transformers`, `jinja2` | `python -m llm_nimbus.server` and `python -m llm_nimbus.server.calibrate` |

## Verify

```python
import llm_nimbus

print(llm_nimbus.__version__)
```

With `[server]` installed, verify both CLI entry points:

```bash
python -m llm_nimbus.server --help
python -m llm_nimbus.server.calibrate --help
```

## Names

| What | Value |
| --- | --- |
| PyPI distribution | `llm-nimbus` |
| Python import | `llm_nimbus` |

The distribution name contains a hyphen; the import contains an underscore.

## Repository development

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

`scripts/check_wheel.py` builds a fresh wheel and verifies it in an isolated
virtual environment across the zero-dependency base, `[sglang]`, `[calibrate]`,
and `[server]` extras.

## Building this site

```bash
uv sync --locked --group docs
uv run --locked mkdocs serve
```
