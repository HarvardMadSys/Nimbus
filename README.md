<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HarvardMadSys/Nimbus/main/docs/assets/nimbus-white.svg">
    <img src="https://raw.githubusercontent.com/HarvardMadSys/Nimbus/main/docs/assets/nimbus.svg" alt="" width="40" height="40" align="middle">
  </picture>
  Nimbus
</h1>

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

## Quickstart

Choose where Nimbus makes the scheduling decision. In all three setups,
your application or gateway keeps the provider credentials and sends
offloaded requests.

| Deployment | When to use it | Guide |
| --- | --- | --- |
| **Standalone** | Run Nimbus next to an existing engine without changing its code. | [SGLang](https://harvardmadsys.github.io/Nimbus/guide/sglang/) · [llama.cpp](https://harvardmadsys.github.io/Nimbus/guide/llama-cpp/) |
| **Gateway** | Your gateway can dispatch requests to both the local engine and the cloud. | [Embed in a gateway](https://harvardmadsys.github.io/Nimbus/guide/gateway/) |
| **Engine** | Your engine’s HTTP handler can decline requests before generation. | [Embed in an engine](https://harvardmadsys.github.io/Nimbus/guide/engine/) |

### Installation

Use Python 3.11–3.14. To [run the standalone server](#deploy-with-sglang-or-llamacpp),
install the server extra.

```bash
python -m pip install 'llm-nimbus[server]'
```

To [embed Nimbus](#embed-the-python-library) in a gateway or engine, install
the core library. It uses only the Python standard library.

```bash
python -m pip install llm-nimbus
```

### Try it offline

The [simulation](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/simulation.py)
runs without a GPU, model weights or API keys.

```bash
git clone --depth 1 https://github.com/HarvardMadSys/Nimbus.git
cd Nimbus
python -m examples.simulation
```

Look for `r3` in the output. `eager` sends it to the cloud immediately.
`lazy` waits 170 ms before doing the same. The default policy,
`certified_commit`, keeps it local and delivers the first token in 462.4 ms,
within the 500 ms budget.

## Deploy with SGLang or llama.cpp

Follow the [SGLang](https://harvardmadsys.github.io/Nimbus/guide/sglang/) or
[llama.cpp](https://harvardmadsys.github.io/Nimbus/guide/llama-cpp/) guide to
start the engine, calibrate its timing profile and run `llm_nimbus.server`
on the same host. Then choose how your application connects.

| Integration | When to use |
| --- | --- |
| [HybridInference](https://www.hybridinference.org/tutorial/) | Deploy a complete gateway with local inference and cloud overflow. |
| [Standalone HTTP](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/standalone.py) | Connect your application to Nimbus over HTTP (`409 nimbus_declined` on overflow). |
| [SGLang admission leases](https://harvardmadsys.github.io/Nimbus/reference/leases/) | Request admission over a Unix socket (`--lease-socket PATH`) and stream directly from SGLang over HTTP. |

## Embed the Python library

Share one `Nimbus` instance per engine on an asyncio loop using a
[calibrated profile](https://harvardmadsys.github.io/Nimbus/guide/calibration/).
Your code supplies [token counts, cache-hit estimates and streaming I/O](https://harvardmadsys.github.io/Nimbus/guide/boundaries/#embed).
In a gateway, `nimbus.lease()` waits until it is time to open the selected stream.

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
| [Quickstart](https://harvardmadsys.github.io/Nimbus/guide/installation/) | Deployment options, installation and offline examples |
| [Integration guide](https://harvardmadsys.github.io/Nimbus/guide/boundaries/) | Request handling, cloud fallback and engine ownership |
| [Architecture](https://harvardmadsys.github.io/Nimbus/guide/concepts/) | How the host, planner and engine interact |
| [Scheduling](https://harvardmadsys.github.io/Nimbus/guide/scheduling/) | Remote cutoffs, scheduling policies and [Certified Commitment](https://harvardmadsys.github.io/Nimbus/guide/commitment/) |
| [Calibration](https://harvardmadsys.github.io/Nimbus/guide/calibration/) | Engine timing, latency targets and provider settings |
| [Python API](https://harvardmadsys.github.io/Nimbus/reference/api/) | Asyncio leases, callbacks and the Sans-I/O driver |
| [HTTP API](https://harvardmadsys.github.io/Nimbus/guide/server/) | Server flags, request headers and decline responses |
| [Lease API](https://harvardmadsys.github.io/Nimbus/reference/leases/) | SGLang admission and direct streaming over separate connections |
| [Troubleshooting](https://harvardmadsys.github.io/Nimbus/guide/troubleshooting/) | Diagnose deployment and routing problems |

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
