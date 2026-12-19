"""Embed Nimbus in an asyncio gateway. Run with python -m examples.gateway.

Both backends return synthetic batches of token IDs. Replace them with your
streaming clients and use a profile calibrated for your local engine.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace

from llm_nimbus import Nimbus, Summary

if __package__:
    from .basic import PROFILE
else:
    from basic import PROFILE


async def stream(backend: str, prompt: list[int]) -> AsyncIterator[list[int]]:
    print(backend, "received", len(prompt), "prompt tokens")
    # One chunk can contain more than one new token.
    for batch in ([42, 43], [44]):
        await asyncio.sleep(0.01)
        yield batch


async def serve(nimbus: Nimbus, request_id: str, prompt: list[int]) -> Summary:
    async with nimbus.lease(request_id, len(prompt), max_new_tokens=16) as lease:
        backend = "engine" if lease.route == "local" else "provider"
        async for batch in stream(backend, prompt):
            lease.tokens(len(batch))
            print(request_id, lease.route, batch)
    return lease.summary


async def main() -> None:
    # The model supports 8K tokens, but the local engine has only 4K per slot.
    profile = replace(PROFILE, context_tokens=4096, model_context_tokens=8192)
    nimbus = Nimbus(profile, "certified_commit", loop=asyncio.get_running_loop())
    try:
        async with asyncio.TaskGroup() as group:
            short = group.create_task(serve(nimbus, "short", [1] * 512))
            long = group.create_task(serve(nimbus, "long", [1] * 5000))
        for task in (short, long):
            result = task.result()
            print(
                result.request_id, result.route, result.decision, result.output_tokens
            )
    finally:
        nimbus.close()


if __name__ == "__main__":
    asyncio.run(main())
