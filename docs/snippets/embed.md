<!-- --8<-- [start:gateway] -->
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
<!-- --8<-- [end:gateway] -->

<!-- --8<-- [start:engine] -->
```python
async def handle(nimbus, request_id, prompt_ids, generate, decline, relay):
    async with nimbus.lease(request_id, len(prompt_ids)) as lease:
        if lease.route == "remote":
            return decline(request_id, lease.decision)

        async for batch in generate(prompt_ids):
            lease.tokens(len(batch))
            await relay(batch)
```
<!-- --8<-- [end:engine] -->
