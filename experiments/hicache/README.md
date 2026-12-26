# How much does HiCache change Nimbus admission?

**Experimental record for [Nimbus #10](https://github.com/HarvardMadSys/Nimbus/issues/10). Keep this PR in draft.** The prototype lives in isolated patches. No release code changes.

In one replay, turning on HiCache with the stock mirror reduced simulated cloud spend by **28.48%**. In a separate comparison with HiCache enabled on both sides, the tiered mirror spent **13.16%** less. The two stock HiCache runs themselves differed by **11.57%**. These are single-run observations. We cannot estimate a stable effect size from them.

![Mock spend and offloaded turns by run](results/comparison.svg)

## Six runs, five complete

Each arm had 1,711 planned turns. E and F are the two runs in the second batch, originally named A and B in that batch. The planned GPU swap was cancelled.

| Run | Policy | HiCache | Mirror | Recorded | Errors | Late or failed | Cloud turns | Mock USD | TTFT p95 (s) | TPOT p95 (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | All local | Off | — | **813 (stopped)** | 138 | 576 | 0 | 0 | 354.42 | 1,441.00 |
| B | All local | On | — | 1,711 | 9 | 86 | 0 | 0 | 10.35 | 39.39 |
| C | Certified Commit | Off | Stock | 1,711 | 0 | 0 | 132 | 2.7687 | 59.98 | 23.57 |
| D | Certified Commit | On | Stock | 1,711 | 0 | 1 | 92 | 1.9801 | 59.98 | 20.23 |
| E | Certified Commit | On | Stock | 1,711 | 0 | 0 | 84 | 1.7510 | 55.95 | 22.12 |
| F | Certified Commit | On | Tiered | 1,711 | 0 | 0 | 71 | 1.5205 | 47.67 | 20.65 |

A late turn exceeds 60 s TTFT or 50 ms TPOT. The combined count includes failures and counts each turn once. Percentiles include only successful requests across both routes. The nominal one-hour window refers to source arrivals. Dependent arrivals shift as each replay progresses.

## What the comparisons show

- **A vs B.** A stopped with 898 turns unobserved. On those 813 observed IDs, A had 576 late or failed turns and B had 61. This subset depends on which requests finished in A. Exclude it from full-window comparisons. A recorded 131 request timeouts (900 s), five stream idle errors and two circuit-open errors. B had five stream idle errors and four circuit-open errors.
- **B vs D.** With HiCache enabled, all-local had 86 late or failed turns (5.03%). Nimbus had one local TTFT miss (60.125 s) and sent 92 turns to the mock. Of those 92 IDs, 77 met both deadlines in B, including 23 with host hits. Load and cache state differed, so these counts cannot establish unnecessary offloads.
- **C vs D.** Stock Nimbus offloaded 132 vs 92 turns. In D, 29 of 30 local host hits had a zero estimated *total* cached prefix at admission. The stock mirror does not track the two tiers independently.
- **D vs E.** The stock HiCache configuration produced 92 vs 84 offloads and a USD 0.2292 spend difference. D ran alongside three other arms and E alongside one. The physical GPU pair also changed. This comparison measures observed variation under different conditions, with no estimate of statistical significance.
- **E vs F.** Both met the deadlines on every turn. Forty turns moved from cloud to local, 27 moved the other way, and 44 remained in the cloud. TTFT p95 improved by 8.29 s while TPOT p99 rose from 30.92 to 34.72 ms. The USD 0.2304 cost difference is close to the D/E baseline gap. Do not compound the two reported reductions.

### Host hits and total prefix error

F predicted host reuse on 19 of 37 local host hits, with zero false positives among local requests. Only five of those 19 were among the 40 cloud-to-local changes. Local hit ground truth is unavailable for offloaded turns. The stock mirror has no host label, so its host recall is undefined.

On the 1,600 turns local in both E and F, the mean absolute error of total cached tokens **increased from 1,545.12 to 2,690.40**. The per-tier observation is taken at arrival. Total prefix error compares the estimate at admission against the engine report. The residency patch can change the scheduling estimate, but the per-tier logging hook only observes it. No explicit host restoration cost was added.

### Offloads in consecutive turns

A sequence starts when a cloud turn has no cloud predecessor in the replay. A continuation has an immediate cloud predecessor. Counts include one-turn sequences. Follow the predecessor links within a session, independent of global arrival order.

| Run | Starts | Continuations | Longest | Continuation USD |
|---|---:|---:|---:|---:|
| C | 33 | 99 | 20 | 2.1876 |
| D | 29 | 63 | 16 | 1.4576 |
| E | 29 | 55 | 15 | 1.2378 |
| F | 17 | 54 | 20 | 1.2300 |

F had fewer starts, almost the same number of continuations, and a longer maximum sequence. An offload may leave subsequent turns without locally materialized KV. Sustained load and session length can also produce consecutive offloads. A causal test would hold the starting state fixed, vary one routing decision, and measure subsequent work and spend.

## Method and limits

- **Local inference.** Two H20-3e GPUs per arm, SGLang 0.5.23, PyTorch 2.14.1+cu130, GLM-5.3-Flash W4A16 with speculative decoding disabled. TP 2, 262,144-token context, 8,192-token chunks, BF16 KV. HiCache used ratio 4 and write-through. A–D used GPU pairs 0–1, 2–3, 4–5 and 6–7. E/F used 2–3 and 6–7.
- **Admission.** HybridInference used its in-process gateway adapter with Nimbus v0.4.0 managed leases. C and D used separately calibrated profiles. E and F reused D's profile. The second batch applied the same observation hook to both managers. SLOs and mock parameters override the placeholder fields of the saved profiles at runtime.
- **Traffic.** The FreeInference coding window began on 2026-09-02 at 13:00 UTC. Synthetic token sequences approximate the original prompt lengths and prefix relationships. Cross-session sharing is approximate. Root turns use their arrival offsets. Other turns wait for the predecessor to finish and then wait the recorded think time. Output lengths are fixed. Generated text is not fed back.
- **Cloud.** A loopback SSE server used a Qwen coding proxy with TTFT of 1,228 ms plus 0.082761 ms per input token, 12.02 ms per output interval, USD 0.10/M input and USD 0.95/M output tokens, and no cache discount. Nimbus can wait before offloading. End-to-end TTFT includes that wait. All reported costs are simulated. No live provider was measured.
- **Interpretation.** One window, no swapped repetitions, different hardware pairs and changing concurrency. Repeated arms share inputs. No inference about production savings or real cloud SLOs follows from these measurements alone.

## Files and reproducibility

[Reproduction guide](REPRODUCE.md) · [Run metrics](results/summary.csv) · [Cache estimates](results/cache_accuracy.csv) · [Offload sequences](results/offload_sequences.csv) · [Matched counts](results/pairs.json)

The public data contain aggregates only. The analysis can check pricing, counts and paired errors from those aggregates. Independent reconstruction of the original per-request measurements requires the private workload and logs. The public synthetic fixture exercises the code path with a different workload.
