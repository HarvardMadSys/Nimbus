"""Embed Nimbus in a custom asyncio gateway (python -m examples.gateway).

For gateway developers embedding llm_nimbus in-process; to deploy beside an
unmodified SGLang or llama.cpp engine, see examples/standalone.py instead.
The gateway owns both synthetic streams below and holds provider credentials.
"""

import asyncio
from collections.abc import AsyncIterator

from llm_nimbus import SLO, Nimbus, Profile, Provider, StepModel, Summary

# Replace with Profile.read(path) for a calibrated engine. The model supports
# 8K tokens, but each local slot holds only 4K, so the long prompt goes remote.
PROFILE = Profile(
    name="example",
    workload="chat",
    step=StepModel(
        prefill_batch_overhead_ms=10,
        prefill_token_work_ms=0.05,
        prefill_attention_work_ms=0,
        decode_step_overhead_ms=10,
        decode_token_work_ms=0.1,
        decode_kv_attention_work_ms=0,
    ),
    slo=SLO(
        ttft_fixed_ms=500, ttft_per_token_ms=0, ttft_threshold_tokens=0, tpot_ms=50
    ),
    provider=Provider(
        ttft_fixed_ms=300,
        ttft_per_input_token_ms=0,
        stream_ms_per_token=10,
        input_usd_per_token=1e-6,
        output_usd_per_token=2e-6,
    ),
    kv_capacity_tokens=40_000,
    context_tokens=4096,
    model_context_tokens=8192,
)


async def engine(prompt: list[int]) -> AsyncIterator[list[int]]:
    for batch in ([42, 43], [44]):
        await asyncio.sleep(0.01)
        yield batch


async def provider(prompt: list[int]) -> AsyncIterator[list[int]]:
    for batch in ([81], [82, 83]):
        await asyncio.sleep(0.01)
        yield batch


async def serve(nimbus: Nimbus, request_id: str, prompt: list[int]) -> Summary:
    async with nimbus.lease(request_id, len(prompt), max_new_tokens=16) as lease:
        stream = engine(prompt) if lease.route == "local" else provider(prompt)
        async for batch in stream:
            lease.tokens(len(batch))  # Count new tokens on either route.
            print(request_id, lease.route, batch)
    return lease.summary


async def main() -> None:
    # Share one driver across requests to the same engine.
    nimbus = Nimbus(PROFILE, "certified_commit", loop=asyncio.get_running_loop())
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
