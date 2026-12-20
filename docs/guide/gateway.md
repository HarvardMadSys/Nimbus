# Embed Nimbus in a gateway

Use this setup when your gateway can call both the local engine and the cloud
provider. Install [`llm-nimbus`](installation.md#installation) in the gateway.
If you already run a separate Nimbus server, use [HTTP or a lease socket](boundaries.md#standalone).

## Route a request

Start one driver per engine on the gateway's asyncio loop with a
[calibrated profile](calibration.md). Share it across requests. Tokenize
with the engine's chat template and keep the original request for the provider.

--8<-- "docs/snippets/embed.md:gateway"

Replace the example's 420 ms with the provider's estimated time to first token.
On either route, `chunk.count` is the number of **new tokens** in the chunk.
Exiting the context settles the request. Call `nimbus.close()` after the last
request finishes at shutdown.

## Try both routes

Run [gateway.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/gateway.py)
from the [repository root](installation.md#run-a-simulation).

```bash
python -m examples.gateway
```

The short prompt runs locally. The long prompt exceeds the local slot size,
so the gateway opens the simulated provider stream.
