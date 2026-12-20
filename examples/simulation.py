"""Route a burst of requests offline, with no engine and no provider.

A profile describes one deployment: how long the engine's prefill and decode
steps take, the latency targets (SLOs) each request must keep, and the remote
provider's latency and prices. This example builds a small one in code, sends
a burst of prompts at an engine modeled on it, and prints the route each
request took. ModeledEngine plays the engine on a scripted clock, so the run
is deterministic and needs only the standard library.

    python -m examples.simulation
"""

from __future__ import annotations

from llm_nimbus import SLO, ModeledEngine, Profile, Provider, StepModel, slo_outcome

PROFILE = Profile(
    name="example",
    workload="chat",
    # What the engine's steps cost, as calibration would fit them.
    step=StepModel(
        prefill_batch_overhead_ms=10.0,
        prefill_token_work_ms=0.05,
        prefill_attention_work_ms=0.0,
        decode_step_overhead_ms=10.0,
        decode_token_work_ms=0.1,
        decode_kv_attention_work_ms=0.0,
    ),
    # First token within 500 ms, then at most 50 ms per token on average.
    slo=SLO(
        ttft_fixed_ms=500.0,
        ttft_per_token_ms=0.09,
        ttft_threshold_tokens=4_000,
        tpot_ms=50.0,
    ),
    # The remote route: 300 ms to its first token, priced per token.
    provider=Provider(
        ttft_fixed_ms=300.0,
        ttft_per_input_token_ms=0.0,
        stream_ms_per_token=10.0,
        input_usd_per_token=1e-6,
        output_usd_per_token=2e-6,
    ),
    kv_capacity_tokens=40_000,
    context_tokens=8_192,
)

# (arrival ms, request id, prompt tokens, output tokens): a prompt every 100 ms,
# each a 160 ms prefill, so they arrive faster than the engine can start them.
WORKLOAD = [(100.0 * n, f"r{n}", 3_000, 64) for n in range(12)]


def main() -> None:
    for policy in ("fcfs", "certified_commit"):
        served = ModeledEngine(PROFILE, policy, WORKLOAD).run()
        print(f"{policy}:")
        remote = missed = 0
        for arrival_ms, request_id, prompt_tokens, output_tokens in WORKLOAD:
            result = served[request_id]
            if result.route == "remote":
                # The host sends these to its provider; the model stops here.
                remote += 1
                print(f"  {request_id:>3}  remote")
                continue
            deadline_ms = arrival_ms + PROFILE.slo.ttft_budget_ms(prompt_tokens)
            ttft_miss, tpot_miss, _ = slo_outcome(
                PROFILE.slo, deadline_ms, result.token_ms, output_tokens
            )
            missed += ttft_miss or tpot_miss
            note = "  misses its SLO" if ttft_miss or tpot_miss else ""
            ttft_ms = result.token_ms[0] - arrival_ms
            print(
                f"  {request_id:>3}  local   first token after {ttft_ms:6.1f} ms{note}"
            )
        print(
            f"  {len(WORKLOAD) - remote} local, {remote} remote, "
            f"{missed} local missed an SLO\n"
        )


if __name__ == "__main__":
    main()
