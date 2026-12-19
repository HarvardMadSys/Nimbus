# Calibration

Certified Commitment plans against a calibrated **step model** of the exact
engine, model, GPU, and launch flags you serve with. Calibration sweeps static
prefill and decode batches against an idle engine, fits linear step
coefficients, derives conservative residual margins (95th percentile), validates
live on holdout cases, and writes a JSON `Profile`.

## CLI calibration (`[server]` extra)

[Launch the engine](server.md) with the same flags you will use in production.
Enable SGLang's `--enable-mixed-chunk` only if you serve with mixed batches.
Calibration flushes caches. Keep the engine **free of other traffic** throughout.

=== "SGLang (coding)"

    ```bash
    python -m llm_nimbus.server.calibrate \
      --workload coding \
      --engine sglang \
      --engine-url http://127.0.0.1:30000 \
      --model Qwen/Qwen3.6-35B-A3B-FP8 \
      --profile onprem-coding-prefill-prio.json
    ```

=== "llama.cpp (coding)"

    ```bash
    python -m llm_nimbus.server.calibrate \
      --workload coding \
      --engine llama.cpp \
      --engine-url http://127.0.0.1:30000 \
      --model openai/gpt-oss-20b \
      --profile personal-coding.json
    ```

Calibration writes `<profile>.json` only after validation. The median
holdout error must be at most 15%. On a mixed engine, the mixed holdouts
must also show the engine's passes. Inspect `provenance.validation` for the
results.

`<profile>.measurements.jsonl` stores the measurement rows. Use `--rows <file>`
to reuse measurements for the fit. Keep the engine running and idle for live
holdouts and any missing mixed-batch probes.

## Programmatic calibration (`[calibrate]` extra)

Hosts that embed `llm_nimbus` directly can run calibration through their own
engine client so the fitted intercepts include their own dispatch lag:

```python
from pathlib import Path

from llm_nimbus import Profile
from llm_nimbus.calibrate import calibrate


async def calibrate_coding(engine, vocab_size, out: Path):
    seed = Profile.read(out) if out.exists() else None
    return await calibrate(
        engine,
        model="Qwen/Qwen3.6-35B-A3B-FP8",
        vocab_size=vocab_size,
        workload="coding",
        seed=seed,
        out=out,
    )
```

`llm_nimbus.calibrate` opens no sockets of its own; it sends every probe
through the `Engine`, `Client`, `Chunk`, and `Usage` protocols supplied by the
host.

## Filling in SLOs and provider defaults

A brand-new profile contains the fitted engine model and default TPOT, leaving
the TTFT budget and remote provider fields empty:

- **`slo`**: set `ttft_fixed_ms`, `ttft_per_token_ms`,
  `ttft_threshold_tokens`, `tpot_ms`, and `output_allowance_tokens` (default
  `4096`). The server refuses to start without a TTFT budget.
- **`provider`**:
    - `stream_ms_per_token`: remote provider's inter-token interval (if slower
      than `slo.tpot_ms`, no request gets a remote cutoff).
    - `margin_ms`: dispatch + network margin before remote first token (default
      `30.0` ms).
    - `ttft_fixed_ms` and `ttft_per_input_token_ms`: fallback remote latency line
      when a caller sends neither `X-Nimbus-Remote-TTFT-Ms` nor the latency line
      headers. If left at `0`, every request must send one of them (see
      [Admission server](server.md#request-headers)).

When recalibrating the same workload, the CLI loads the existing profile.
In Python, pass it as `seed` as shown above to retain `slo`, `provider`,
and any configured `model_context_tokens`. With `seed=None` the API creates
a fresh profile.
