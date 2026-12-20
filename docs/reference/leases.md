# SGLang lease API

[Enable the lease socket](../guide/server.md#streaming-directly-from-sglang)
on the same host as the gateway. Use `LeaseClient` to request admission from
Nimbus, then stream admitted requests directly from SGLang over HTTP.

## Connect a worker

Use a socket directory accessible to both processes. Install
`llm-nimbus[server]` (0.2.0 or later) in the gateway environment.
Share one connection across concurrent requests in each worker.

```python
from llm_nimbus.server.leases import AcquireError, DeclinedFrame, LeaseClient


async def run_worker(serve_requests):
    async with LeaseClient("/run/nimbus/leases.sock") as client:
        await serve_requests(client)
```

## Acquire and stream

The request handler below uses the exact prompt IDs sent to the engine.
It assumes [provider timings in the profile](../guide/calibration.md#filling-in-slos-and-provider-defaults).
The gateway supplies both streaming clients and `relay`.

```python
async def serve(client: LeaseClient, prompt_ids, request, engine, provider, relay):
    lease = await client.acquire(ids=prompt_ids)
    if isinstance(lease, AcquireError):
        raise RuntimeError(lease.message)
    if isinstance(lease, DeclinedFrame):
        async for chunk in provider.stream(request):
            await relay(chunk)
        return

    async with lease:
        lease.sent()
        async for chunk in engine.stream(prompt_ids, **lease.engine_fields):
            lease.observe(chunk.count)
            await relay(chunk)
        lease.complete()
```

## Lease lifecycle

Only a `DeclinedFrame` signals overflow. Inspect `AcquireError.code` and
`AcquireError.message` for a request error.

- **Before dispatch**, call `lease.sent()` and pass `lease.engine_fields` to SGLang unchanged. Nimbus uses the included `rid` for cancellation.
- **While streaming**, call `lease.observe(count)` with the number of new tokens in each chunk. Pass `0` for metadata alone. It returns the running total.
- **On success**, call `lease.complete()`. If the engine reports cache hits, include `cached_tokens_reported`.
- **On cancellation or failure**, exit `async with lease`. The context manager sends heartbeats while waiting and releases an unfinished lease on exit, requesting an engine abort. Stop the local stream if the lease expires or the connection fails. Never replay a partially delivered response.
