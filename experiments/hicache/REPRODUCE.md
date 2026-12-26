# Reproducing the analysis

Run the commands from `experiments/hicache` in a fresh checkout of the draft branch. Python 3.12 was used for the client. Use the repository version of Nimbus at the base of this experiment (v0.4.0, c33e71a). All paths below are relative to this directory.

## Check the results on a laptop

The first three commands use only Python's standard library. The plot reads the aggregate CSVs. These checks verify arithmetic and the metric definitions without access to private data.

```sh
python3 src/analyze.py
python3 src/test_analysis.py
python3 src/plot.py
```

Check the isolated prototype with `patch` and the Nimbus development dependencies installed. The preparation step creates `overlay/E` and `overlay/F` once. E adds arrival instrumentation to the stock manager. F adds the same instrumentation and the tiered residency patch. Neither changes the base package.

```sh
(cd ../.. && uv sync --frozen --python 3.12)
../../.venv/bin/python src/prepare.py
PYTHONPATH="$PWD/overlay/F" ../../.venv/bin/python prototype/check.py
```

## Optional GPU replay

Use a short, writable path on a dedicated Linux host with Bash, NVIDIA tooling, enough host memory for the cache and the selected GPU pairs available. The scripts start local engines, flush their caches and run a loopback mock provider. Use a dedicated checkout separate from production. The original setup used eight GPUs for ABCD and four for EF. The original NUMA layout pinned each pair and client to a separate CPU set. Use `PIN_NUMA=1` only on the matching 384-logical-CPU topology in `src/lanes.py`.

1. Use the model snapshot and revision in [experiment.json](src/experiment.json). Place the weights and tokenizer in `glm/`. Install SGLang 0.5.23 and matching PyTorch/CUDA dependencies in `sgl/` with a working `sgl/bin/python`. The example assumes a compatible system runtime.
2. Place a checkout of [HybridInference](https://github.com/HarvardMadSys/hybridInference) at `hi/`. The local source snapshot was e0625243882a2437b38a4385ff96fbaca5f7678b. Run `(cd hi && uv sync --frozen --python 3.12 --extra nimbus-manager)`. The client environment needs the gateway dependencies, Nimbus 0.4.0 with manager support, Transformers, msgspec and pyzmq.
3. Run the preparation step above once. Without an existing `work/window.json`, it writes a synthetic six-turn input. To use your own workload, supply an array of turns in that format before rendering prompts. Use ascending consecutive zero-based IDs, integer millisecond offsets and think times, prompt/output lengths in tokens, and a predecessor ID smaller than the current ID or -1 for a root. The `reused` field specifies prefix tokens. The renderer uses seeded synthetic words. Original user text is unnecessary.
4. Verify engine readiness before launching a replay. Use fresh tags and keep each run's outputs private. The two batch commands below run sequentially. Each batch synchronizes its workers after flushing their caches.

```sh
hi/.venv/bin/python src/prompts.py
python3 src/lanes.py launch 0 1 2 3
python3 src/lanes.py status 0 1 2 3
# Wait for two True values per selected lane.
python3 src/run.py sample1 ABCD sample
python3 src/run.py sample2 EF sample
python3 src/analyze.py runs/sample2/E/requests.jsonl runs/sample2/F/requests.jsonl --arrivals runs/sample2/F/arrival-tiers.jsonl
python3 src/lanes.py stop 0 1 2 3
```

For a small functional check, select a single arm and launch only its lane. A uses 0, B and E use 1, C uses 2, D and F use 3. Warm up the engines on a separate tag before measuring. The saved profiles are specific to the original setup. Recalibrate on different hardware. The public launcher simplifies the original staging and monitoring scripts.

The private formal input contains 1,711 turns. Formal mode validates its digest in the experiment configuration. Only use `formal` with that input and regenerated prompts. The synthetic fixture verifies execution and cannot reproduce the published numbers. The original interrupted run A is preserved as observed. A new replay does not deliberately stop at 813.

## Metric conventions

`src/analyze.py` accepts one or two local request logs. It computes percentiles by linear interpolation over successful responses, excludes missing TPOT values, and groups cloud chains by immediate predecessor. With two logs it joins turn IDs and checks input fields. Use D then B for the cloud-to-local comparison and E then F for paired error. In the second batch, host predictions are captured separately in each run's local `arrival-tiers.jsonl`. Join the numeric suffix of `caller` to the request index and compare positive host counts with the engine's positive host count on successful local responses. Never treat an offloaded request as a confirmed miss.

Only the aggregate files in `results/` belong in the public record. Blank CSV fields mean unavailable or inapplicable. Prompt files, window metadata, per-turn logs, runtime configs and model files stay outside version control.
