"""Embed Nimbus in an engine's HTTP handler (python -m examples.engine).

For engine developers integrating llm_nimbus into an engine's HTTP server; to
run beside an unmodified SGLang or llama.cpp engine, see examples/standalone.py.
Only the upstream gateway holds provider credentials when a 409 is returned.
"""

import asyncio
from collections.abc import AsyncIterator

from llm_nimbus import SLO, Nimbus, Profile, Provider, StepModel

# Replace with Profile.read(path) for a calibrated engine. The model supports
# 8K tokens, but each local slot holds only 4K, so decline the long prompt.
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


async def generate(prompt: list[int]) -> AsyncIterator[list[int]]:
    # Replace this synthetic stream with the engine's local token batches.
    for batch in ([42, 43], [44]):
        await asyncio.sleep(0.01)
        yield batch


async def handle(
    nimbus: Nimbus, request_id: str, prompt: list[int]
) -> tuple[int, dict]:
    async with nimbus.lease(request_id, len(prompt), max_new_tokens=16) as lease:
        if lease.route == "remote":
            # Decline before generating any tokens. The gateway handles offload.
            decision = "declined_" + lease.decision.removeprefix("remote_")
            deadline = nimbus.requests[request_id].ttft_deadline_ms
            return 409, {
                "error": {
                    "type": "nimbus_declined",
                    "code": decision,
                    "message": "Send this request to the remote provider.",
                },
                "nimbus": {
                    "request_id": request_id,
                    "decision": decision,
                    "ttft_left_ms": deadline - nimbus.now_ms(),
                },
            }

        output = []
        async for batch in generate(prompt):
            lease.tokens(len(batch))
            output.extend(batch)
        return 200, {"token_ids": output}


async def main() -> None:
    nimbus = Nimbus(PROFILE, "certified_commit", loop=asyncio.get_running_loop())
    try:
        for request_id, length in (("short", 512), ("long", 5000)):
            status, body = await handle(nimbus, request_id, [1] * length)
            print(request_id, status, body)
    finally:
        nimbus.close()


if __name__ == "__main__":
    asyncio.run(main())
