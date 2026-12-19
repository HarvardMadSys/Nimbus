"""What the suites share: a small profile and the two SLOs it can take."""

from __future__ import annotations

from llm_nimbus.profile import SLO, Profile, Provider, StepModel

# Two contracts, each a budget flat to its threshold and linear past it.
CHAT_SLO = SLO(
    ttft_fixed_ms=500.0,
    ttft_per_token_ms=0.09,
    ttft_threshold_tokens=4_000,
    tpot_ms=50.0,
)
CODING_SLO = SLO(
    ttft_fixed_ms=2_000.0,
    ttft_per_token_ms=0.152,
    ttft_threshold_tokens=15_000,
    tpot_ms=50.0,
)

PROFILE = Profile(
    name="test",
    workload="chat",
    step=StepModel(
        prefill_batch_overhead_ms=10.0,
        prefill_token_work_ms=0.01,
        prefill_attention_work_ms=0.0,
        decode_step_overhead_ms=10.0,
        decode_token_work_ms=0.1,
        decode_kv_attention_work_ms=0.0,
    ),
    slo=CHAT_SLO,
    provider=Provider(
        ttft_fixed_ms=300.0,
        ttft_per_input_token_ms=0.0,
        stream_ms_per_token=10.0,
        input_usd_per_token=1e-6,
        output_usd_per_token=2e-6,
    ),
    kv_capacity_tokens=10_000,
    context_tokens=8_192,
)
