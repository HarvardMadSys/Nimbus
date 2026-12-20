# Embed Nimbus in an engine

Use this setup when you maintain the engine's HTTP handler. The engine
generates locally or declines the request before sending any tokens.
The upstream gateway keeps the cloud credentials. To run an unmodified engine,
follow the [SGLang](sglang.md) or [llama.cpp](llama-cpp.md) guide.

## Decide before generation

[Install the library](installation.md#installation) and [start one driver](../reference/api.md)
per engine with a [calibrated profile](calibration.md) that includes provider timings.
After tokenization, request admission before opening the response stream.

--8<-- "docs/snippets/embed.md:engine"

Supply the engine's token generator and a `relay` function that writes each
batch to the client. Implement `decline` using the [HTTP contract](server.md#gateway-http-contract).
Only `409` with `error.type == "nimbus_declined"` tells the gateway to call
the provider. Never replay a stream after output has started.

## Verify the decline path

Run [engine.py](https://github.com/HarvardMadSys/Nimbus/blob/main/examples/engine.py)
from the [repository root](installation.md#run-a-simulation).

```bash
python -m examples.engine
```

The short prompt returns `200` with local token IDs. The long prompt returns
`409` without calling a provider.
