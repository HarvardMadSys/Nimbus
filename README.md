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

[Deploy the standalone server](#deploy-with-sglang-or-llamacpp) beside an
existing SGLang or llama.cpp engine, or [embed the Python library](#embed-the-python-library)
in your gateway or your local engine’s HTTP server.
Your application manages provider credentials and sends offloaded requests.

## Installation

The core library supports Python 3.11–3.14 and uses only the standard library.

```bash
python -m pip install llm-nimbus
```

## Quickstart

Run [simulation.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/simulation.py)
without a GPU, model weights or API keys. The examples run from the repository root.

```bash
git clone --depth 1 https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
python -m examples.simulation
```

The simulation replays the same 12 requests under first-come, first-served
(FCFS) and Certified Commitment. Compare the route for each request and
the time to first token for requests served locally.

## Deploy with SGLang or llama.cpp

If you already run SGLang or llama.cpp, deploy `llm_nimbus.server` on the same
host—no changes to the engine are needed. The admission server reads the
engine's limits, loads a matching tokenizer and tracks cached prefixes.

| Integration | When to use |
| --- | --- |
| [HybridInference](https://www.hybridinference.org/tutorial/) | Deploy a complete gateway with local inference and cloud overflow. |
| [Standalone HTTP](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py) | Connect your application to Nimbus over HTTP (`409 nimbus_declined` on overflow). |
| [SGLang admission leases](https://harvardmadsys.github.io/Nimbus/guide/server/#streaming-directly-from-sglang) | Request admission over a Unix socket (`--lease-socket PATH`) and stream directly from SGLang over HTTP. |

Follow the steps at the top of [standalone.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py)
to launch SGLang, calibrate a profile and start `llm_nimbus.server`. For SGLang
admission leases, install from this checkout with `python -m pip install '.[server]'`.

## Embed the Python library

If you are building a custom gateway or modifying an inference engine's HTTP
server, embed the zero-dependency `llm_nimbus` library directly in-process.
Nimbus ships no engine-internal patch; your host supplies [exact token counts,
cache-hit estimates and streaming I/O](https://harvardmadsys.github.io/Nimbus/guide/boundaries/).

Share one `Nimbus` instance per engine on an asyncio loop using a
[calibrated profile](https://harvardmadsys.github.io/Nimbus/guide/calibration/).
Entering `nimbus.lease()` waits for a route and a dispatch time:

```python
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

Report the number of **new tokens** in each chunk on either route. Both
in-process examples use synthetic streams so you can run them offline and watch
how a prompt exceeding the local slot limit is handled:

| Where Nimbus runs | Example | Who handles overflow? |
| --- | --- | --- |
| Inside a gateway | [gateway.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/gateway.py) | The gateway opens the remote stream itself. |
| Inside an engine’s HTTP server | [engine.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/engine.py) | The engine returns `409 nimbus_declined` before generation; the upstream gateway calls the provider. |

```bash
python -m examples.gateway
python -m examples.engine
```

## Documentation

| Guide | Topics |
| --- | --- |
| [Installation](https://harvardmadsys.github.io/Nimbus/guide/installation/) | Python versions, optional dependencies and setup checks |
| [Gateway integration](https://harvardmadsys.github.io/Nimbus/guide/boundaries/) | Token counts, stream events and engine ownership |
| [Admission server](https://harvardmadsys.github.io/Nimbus/guide/server/) | SGLang and llama.cpp setup, HTTP requests and SGLang leases |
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
