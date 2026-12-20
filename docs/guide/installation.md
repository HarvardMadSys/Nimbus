# Quickstart

Use Python 3.11–3.14. Choose **where Nimbus makes the scheduling decision**.
In all three deployments, the application or gateway keeps the provider keys.

## Standalone { #standalone }

Already running SGLang or llama.cpp? Run `llm_nimbus.server` beside the
engine without modifying its code.

--8<-- "docs/snippets/deploy.md:install"

Follow the [SGLang](sglang.md) or [llama.cpp](llama-cpp.md) guide to
calibrate the engine, start Nimbus and send your first streaming request.
[standalone.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py)
shows how the caller relays a local stream or calls the provider after a
`409 nimbus_declined` response.

Both [HTTP admission](boundaries.md#http) and [SGLang leases](boundaries.md#leases)
use a separate Nimbus process. With leases, the gateway reads the stream
directly from SGLang. See the [gateway integration example](boundaries.md#integrations).

## Gateway { #gateway }

If your gateway can call both backends, [install `llm-nimbus`](#installation)
in the gateway process. Share one `Nimbus` instance per engine and call
[`nimbus.lease()`](../reference/api.md) in the request handler.

- On `local`, open the engine stream. On `remote`, open the provider stream.
- On either route, report new tokens in each chunk with `lease.tokens(count)`.

See [the gateway guide](gateway.md)
and the [embedding requirements](boundaries.md#embed).

## Engine { #engine }

If you maintain the engine's HTTP server, [install `llm-nimbus`](#installation)
in that process. Call [`nimbus.lease()`](../reference/api.md) before generation.

- On `local`, generate tokens and report the number of new tokens in each chunk.
- On `remote`, return `409 nimbus_declined` before generation. The upstream
  gateway calls the provider. The engine needs no cloud credentials.

See [the engine guide](engine.md)
and the [embedding requirements](boundaries.md#embed).

## Installation

Choose one command in your application's virtual environment. Use `[server]`
for the admission server. The `[sglang]` extra provides cache tracking.
Install the SGLang engine separately.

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

    --8<-- "docs/snippets/deploy.md:install"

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

## Optional offline examples { #run-a-simulation }

Replay a burst of requests using only the Python standard library. You need
no GPU, weights or API key. Run the examples from the repository root.

```bash
git clone --depth 1 https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
python -m examples.simulation
```

[simulation.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/simulation.py)
replays the same 12 requests under each policy. Compare the three lines for
`r3`. It has 500 ms to get its first token. The [remote cutoff](scheduling.md#remote-cutoff)
is 170 ms after arrival.

- `eager` sends the request to the cloud immediately.
- `lazy` waits for the engine until the cutoff, then offloads at 170 ms.
- `certified_commit` finds a local schedule that meets the deadline. Nimbus
  dispatches the request locally at 292.1 ms. The first token arrives at 462.4 ms.

All times are relative to arrival. The simulation stops tracking a request
when it goes remote.

Compare the gateway and engine handlers with synthetic streams. These
examples run without a live backend.

```bash
python -m examples.gateway
python -m examples.engine
```

For the same oversized prompt, the [gateway](boundaries.md#embed) opens a
simulated provider stream. The engine returns `409 nimbus_declined` before
generation. See [How Nimbus works](concepts.md) for the scheduling logic.

## Repository development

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

`scripts/check_wheel.py` builds a fresh wheel and verifies it in an isolated
virtual environment across the zero-dependency base, `[sglang]`, `[calibrate]`,
and `[server]` extras.

## Building this site

```bash
uv sync --locked --group docs
uv run --locked mkdocs serve
```
