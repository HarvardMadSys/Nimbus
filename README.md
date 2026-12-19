<p align="center">
  <img
    src="https://raw.githubusercontent.com/HarvardMadSys/Nimbus/main/docs/assets/harvard-seas-wordmark.png"
    alt="Harvard John A. Paulson School of Engineering and Applied Sciences"
    width="270"
  >
</p>

<h1 align="center">Nimbus</h1>

<p align="center">
  <strong>Serving LLMs on Local GPUs with SLO-Aware Remote Offloading</strong>
  <br>
  <sub>Keep your GPUs full. Offload only what would run late.</sub>
</p>

<p align="center">
  Developed and maintained by the
  <a href="https://juncheng.seas.harvard.edu/" title="Harvard Measurements and Design of Computer Systems Lab">Harvard MadSys Lab</a>
  at <a href="https://seas.harvard.edu/">Harvard SEAS</a>.
</p>

<p align="center">
  <a href="https://pypi.org/project/llm-nimbus/"><img alt="PyPI" src="https://img.shields.io/pypi/v/llm-nimbus?style=flat-square&amp;label=PyPI&amp;color=A51C30"></a>
  <a href="https://harvardmadsys.github.io/Nimbus/"><img alt="Documentation" src="https://img.shields.io/badge/docs-latest-A51C30?style=flat-square"></a>
  <a href="https://github.com/HarvardMadSys/Nimbus/actions/workflows/package.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/HarvardMadSys/Nimbus/package.yml?branch=main&amp;style=flat-square&amp;label=CI"></a>
  <a href="https://pypi.org/project/llm-nimbus/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/llm-nimbus?style=flat-square&amp;color=4B5563"></a>
  <a href="https://github.com/HarvardMadSys/Nimbus/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/pypi/l/llm-nimbus?style=flat-square&amp;color=4B5563"></a>
  <a href="https://github.com/HarvardMadSys/Nimbus/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/HarvardMadSys/Nimbus?style=flat-square&amp;color=4B5563&amp;label=stars"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.26123">Paper</a>
  ·
  <a href="https://harvardmadsys.github.io/Nimbus/">Documentation</a>
  ·
  <a href="https://harvardmadsys.github.io/Nimbus/reference/api/">English API</a>
  ·
  <a href="https://harvardmadsys.github.io/Nimbus/zh/reference/api/">中文 API</a>
  ·
  <a href="https://www.hybridinference.org/">HybridInference</a>
</p>

```text
            OpenAI-compatible HTTP            streamed tokens
  caller  ---------------------->  Nimbus  ------------------>  local engine, local GPUs
    |   <----------------------      |
    |      409: declined             |  holds each request on its own clock and
    v                                |  decides whether and when the engine takes it
  remote provider, the caller's
```

Nimbus splits LLM inference between fixed local GPUs and an elastic remote
provider. Local GPUs charge nothing but have limited speed and memory; the
provider charges per token and never runs out of capacity. Nimbus decides which
requests the local GPUs serve and when, and leaves the rest to the provider,
without knowing future arrivals or how long responses will be. The goal is to
meet each request's latency targets (SLOs) for time to first token (TTFT) and
time per output token (TPOT) while paying as little for remote service as
possible.

The `llm-nimbus` distribution has two layers:

- [`llm_nimbus/`](https://github.com/HarvardMadSys/Nimbus/blob/main/llm_nimbus/README.md)
  is the library: the profile of a deployment, the Router, which holds the
  queue, the clock, and the state with no I/O, the policies, and the layers that
  run the Router on a host's clock or on an asyncio event loop. It imports only
  the standard library, and a host that does its own I/O embeds it.
- [`llm_nimbus/server/`](https://github.com/HarvardMadSys/Nimbus/blob/main/llm_nimbus/server/README.md),
  in the distribution's `server` extra, is a host ready to run: one process in
  front of an engine, SGLang or llama.cpp, that serves an OpenAI-compatible
  endpoint, streams what the engine takes, and declines the rest back to its
  caller with a 409, for the caller, a gateway that owns the remote route such
  as [HybridInference](https://github.com/HarvardMadSys/hybridInference), to
  send to its provider.

The default policy is certified commitment: a request stays local past its
cutoff, the last moment the remote route could still meet its first-token
deadline, only with a certificate, a plan of the engine's next steps in which
every request committed to the engine meets its SLOs. The reference baselines,
FCFS alone, with cutoff offload, or with spillover, run through the same Router.

## Installation

Nimbus requires Python 3.11 through 3.14. The library by itself has no runtime
dependencies.

```bash
python -m pip install llm-nimbus              # the library alone
python -m pip install 'llm-nimbus[server]'    # with the server: python -m llm_nimbus.server
```

The `sglang` and `calibrate` extras hold the parts of the library that need
numpy, pyzmq, msgspec, or orjson, and the `server` extra includes both.

For repository development:

```bash
git clone https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
uv sync --locked
```

## Quickstart

### Try it offline

[`examples/basic.py`](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/basic.py)
builds a small profile in code and routes a burst of prompts through an engine
modeled on it, under FCFS and under certified commitment. It needs no GPU, no
network, and nothing beyond the library:

```bash
python examples/basic.py
```

### Run the server beside an engine

Serving takes three steps:
[launch the engine](https://harvardmadsys.github.io/Nimbus/guide/server/) for
its workload,
[calibrate a profile](https://harvardmadsys.github.io/Nimbus/guide/calibration/)
against it and fill in its SLOs, and start one server per engine:

```bash
python -m llm_nimbus.server \
  --listen 127.0.0.1:8000 \
  --profile profile.json \
  --engine sglang \
  --engine-url http://127.0.0.1:30000
```

Send it streaming OpenAI-compatible requests with the
[gateway headers](https://harvardmadsys.github.io/Nimbus/guide/server/#request-headers).
Relay the stream when it takes a request. On HTTP `409`, send the original
request to your remote provider. The server calls no provider and reads no API
keys: the caller owns the remote route.

### Embed the library

A host that does its own I/O asks the library for each request's route and
reports the tokens it relays:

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

`engine`, `provider`, and `relay` are the host's own streaming clients and
relay coroutine. Read the
[English API reference](https://harvardmadsys.github.io/Nimbus/reference/api/)
or [中文 API 参考](https://harvardmadsys.github.io/Nimbus/zh/reference/api/)
for the full contract, and
[API boundaries](https://harvardmadsys.github.io/Nimbus/guide/boundaries/) for
what the host owes the library.

## Documentation

- The [user guide](https://harvardmadsys.github.io/Nimbus/), in English and
  [简体中文](https://harvardmadsys.github.io/Nimbus/zh/): installation, core
  concepts, calibration, the server, and the API reference.
- [The library](https://github.com/HarvardMadSys/Nimbus/blob/main/llm_nimbus/README.md):
  what it holds, the rules its driver keeps, what a host owes it, and its API.
- [The server](https://github.com/HarvardMadSys/Nimbus/blob/main/llm_nimbus/server/README.md):
  how to launch an engine for it, calibrate a profile, and serve, and what a
  caller sends and gets back;
  [its architecture](https://github.com/HarvardMadSys/Nimbus/blob/main/llm_nimbus/server/ARCHITECTURE.md)
  says how it works.

## Repository Development

Install the development tools and run the complete checks:

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m unittest discover -s llm_nimbus/tests -t .
uv run --locked python -m unittest discover -s llm_nimbus/server/tests -t .
uv run --locked python examples/basic.py
uv run --locked python scripts/check_wheel.py
```

`scripts/check_wheel.py` builds the wheel and checks it in an environment of
its own, alone and with each extra. The suites need no GPU, no network, and no
trace files.

Maintainer docs live in
[docs/maintainers/](https://github.com/HarvardMadSys/Nimbus/tree/main/docs/maintainers).

## Citation

If you use Nimbus in your research, please cite [our paper](https://arxiv.org/abs/2612.26123):

```bibtex
@misc{liu2026hybridinference,
  title         = {Hybrid Inference: Serving {LLMs} on Local {GPUs} with {SLO}-Aware Remote Offloading},
  author        = {Glen Liu and Muxin Tian and Yiyu Liu and Zhaoyuan Su and Juncheng Yang},
  year          = {2026},
  eprint        = {2612.26123},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2612.26123}
}
```

## License

[MIT](https://github.com/HarvardMadSys/Nimbus/blob/main/LICENSE).
