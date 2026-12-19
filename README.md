<h1 align="center">Nimbus</h1>

<p align="center">
  <strong>SLO-aware scheduling for hybrid LLM inference</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/llm-nimbus/"><img alt="PyPI" src="https://img.shields.io/pypi/v/llm-nimbus?style=flat-square&amp;label=PyPI&amp;color=A51C30"></a>
  <a href="https://github.com/HarvardMadSys/Nimbus/actions/workflows/package.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/HarvardMadSys/Nimbus/package.yml?branch=main&amp;style=flat-square&amp;label=CI"></a>
  <a href="https://pypi.org/project/llm-nimbus/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/llm-nimbus?style=flat-square&amp;color=4B5563"></a>
  <a href="https://github.com/HarvardMadSys/Nimbus/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/pypi/l/llm-nimbus?style=flat-square&amp;color=4B5563"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://arxiv.org/abs/2612.26123">Paper</a> ·
  <a href="https://harvardmadsys.github.io/Nimbus/">Documentation</a> ·
  <a href="https://www.hybridinference.org/">HybridInference</a>
</p>

Nimbus is a Python library that decides **which LLM requests to run on your GPUs
and when to start them**. It uses a calibrated model of the local engine to
reduce remote API costs while meeting your targets for time to first token
(TTFT) and time per output token (TPOT).

![Nimbus routes requests to a local engine or a remote provider. It can run as a standalone server, in a gateway, or in the local engine’s HTTP server.](https://raw.githubusercontent.com/HarvardMadSys/Nimbus/main/docs/assets/nimbus-admission.svg)

Run Nimbus as a [standalone HTTP server](#run-the-http-server) or embed the
Python library in your gateway or your local engine’s HTTP server.
Your application manages provider credentials and sends offloaded requests.

## Installation

The core library supports Python 3.11–3.14 and uses only the standard library.

```bash
python -m pip install llm-nimbus
```

## Quickstart

To try Nimbus without a running engine, [run the offline examples](#try-it-without-a-gpu).

In an asyncio gateway, call `start_driver` once per engine on the running event
loop. Share the driver across requests. Use a [calibrated profile](https://harvardmadsys.github.io/Nimbus/guide/calibration/)
with your [latency targets and provider settings](https://harvardmadsys.github.io/Nimbus/guide/calibration/#filling-in-slos-and-provider-defaults).

```python
import asyncio
from pathlib import Path

from llm_nimbus import Nimbus, Profile


def start_driver(path):
    profile = Profile.read(Path(path))
    return Nimbus(profile, "certified_commit", loop=asyncio.get_running_loop())


async def serve(nimbus, request_id, prompt_ids, request, engine, provider, relay):
    async with nimbus.lease(request_id, prompt_tokens=len(prompt_ids)) as lease:
        if lease.route == "local":
            stream = engine.stream(prompt_ids)
        else:
            stream = provider.stream(request)

        async for chunk in stream:
            lease.tokens(chunk.count)
            await relay(chunk)
    return lease.summary
```

Entering the lease waits for Nimbus to choose a route and a dispatch time.
Your gateway supplies the tokenized prompt, both streaming clients and `relay`.
On either route, pass the number of **new tokens** in each chunk to
`lease.tokens`. After the last request finishes, call `nimbus.close()`.

### Try it without a GPU

The [offline example](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/basic.py)
runs the same 12 requests through two scheduling policies and prints each
routing decision. It needs no model weights, API keys or additional packages.

```bash
git clone --depth 1 https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
python -m examples.basic
python -m examples.gateway
```

The [asyncio gateway](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/gateway.py)
shares one Nimbus driver across two requests. It uses simulated streams to
show how to report token counts on both routes.

### Run the HTTP server

Run one Nimbus server alongside each SGLang or llama.cpp engine. The server
streams local responses back to your gateway. Forward the original request
to the provider only on **HTTP 409** with error type `nimbus_declined`.

```bash
python -m pip install 'llm-nimbus[server]'
```

[Launch the engine](https://harvardmadsys.github.io/Nimbus/guide/server/#engine-launch-requirements),
[calibrate its profile](https://harvardmadsys.github.io/Nimbus/guide/calibration/)
and [start the server](https://harvardmadsys.github.io/Nimbus/guide/server/#starting-the-server).
Send streaming OpenAI-compatible requests with the
[gateway headers](https://harvardmadsys.github.io/Nimbus/guide/server/#request-headers).

The [HTTP client example](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/server.py)
streams the reply and keeps provider credentials on the remote client.
Set `PROVIDER_API_KEY` and use a model served by both endpoints.

```bash
python -m examples.server --model MODEL --provider https://provider.example/v1
```

## Documentation

| Guide | Topics |
| --- | --- |
| [Installation](https://harvardmadsys.github.io/Nimbus/guide/installation/) | Python versions, optional dependencies and setup checks |
| [Gateway integration](https://harvardmadsys.github.io/Nimbus/guide/boundaries/) | Token counts, stream events and engine ownership |
| [HTTP server](https://harvardmadsys.github.io/Nimbus/guide/server/) | SGLang and llama.cpp setup, request headers and responses |
| [Calibration](https://harvardmadsys.github.io/Nimbus/guide/calibration/) | Engine timing, latency targets and provider settings |
| [Core concepts](https://harvardmadsys.github.io/Nimbus/guide/concepts/) | Scheduling policies, remote cutoffs and certified commitment |
| [Python API](https://harvardmadsys.github.io/Nimbus/reference/api/) | Asyncio leases, callbacks and the Sans-I/O driver |

## Contributing

We welcome bug reports and **design specs** through
[GitHub Issues](https://github.com/HarvardMadSys/Nimbus/issues). Pull requests
are accepted **by maintainer invitation only**—see the
[contributing guide](https://github.com/HarvardMadSys/Nimbus/blob/main/CONTRIBUTING.md)
for how to propose a spec or reproduce a routing decision.

## Citation

If you use Nimbus in your research, please cite [our paper](https://arxiv.org/abs/2612.26123).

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

Nimbus is available under the [MIT License](https://github.com/HarvardMadSys/Nimbus/blob/main/LICENSE).

<p align="center">
  Developed by the <a href="https://juncheng.seas.harvard.edu/">Harvard MadSys Lab</a> at <a href="https://seas.harvard.edu/">Harvard SEAS</a>.
</p>

<p align="center">
  <a href="https://seas.harvard.edu/"><img src="https://raw.githubusercontent.com/HarvardMadSys/Nimbus/main/docs/assets/harvard-seas-wordmark.png" alt="Harvard John A. Paulson School of Engineering and Applied Sciences" width="235"></a>
</p>
