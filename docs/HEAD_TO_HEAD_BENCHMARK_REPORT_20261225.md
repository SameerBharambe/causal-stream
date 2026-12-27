# Head-to-Head Benchmark Report — 2026-12-25

**Commands and artifacts:** `benchmarks/run_bench.py` (fresh run logged in `docs/acceptance/architecture-product-audit-20261225/benchmark.log`), frozen real-data artifacts under `research/experiments/*/{final,validation}.json`, frozen manifests under `research/benchmarks/`, and the independent verifier `research/benchmarks/verify_artifacts.py` (log: `verify_artifacts.log`). Detailed real-data tables, seeds, CIs, limitations and licenses are in [COMPETITIVE_BENCHMARK_REPORT.md](COMPETITIVE_BENCHMARK_REPORT.md) and per-experiment manifests.

**Environment:** CPU-only cloud sandbox, 4 vCPU / 16 GB RAM, no GPU; Python 3.12.3; shared host (latency numbers are shared-VM measurements, not fixed-hardware SLOs). The fresh synthetic benchmark ran on the working tree based on commit `6673b9b` with this pass's uncommitted changes (algorithm code unchanged; frozen canonical artifacts predate this pass and remain verified with `failures: []`).

## 1. Claim boundary

- Direct head-to-head means CausalStream variants and open-source baselines implemented **in this repository** evaluated under an identical protocol on the same data/candidates.
- No published leaderboard number was reproduced on an identical protocol. No competitor repo/package was executed in this pass.
- Real-data results include baseline wins and negative results and are reported unchanged.
- Synthetic benchmarks show controlled properties and relative estimator behavior; they are **not** evidence of production ranking quality or customer uplift.

## 2. Fresh controlled/synthetic benchmark (`run_bench.py`)

| Test | Result (2026-12-25 run) | Interpretation / limit |
| :--- | :--- | :--- |
| Spatial Graphon/hex weight | shape 7×7, row sum 1.00 | Numerical sanity check |
| Point-in-time vs leaky join RMSE | **PIT 2.6664** vs naive leaky **8.5424** | Temporal leakage costs accuracy; controlled fixture |
| Walk-forward forecast | SM_RMSE **2.4215** (MAPE 0.0141) vs TSFM_RMSE **2.5667** (MAPE 0.0159), 7 folds | Small controlled series; not a production forecast claim |
| Split conformal (90%) | q_hat 3.6618, empirical coverage **0.93** | Coverage check on controlled split |
| Causal DML and refutation | ATE **2.1152** (true 2.2), placebo **-0.1231**, random common cause **2.1002**, refuted OK, AUUC **1.8649** | Refutation helpers work on fixture; not a real-data causal guarantee |
| Two-stage retrieval 10K synthetic | Final post-audit rerun P50 **5.98 ms**, P99 **13.75 ms**, FullPool NDCG@10 **0.9292**, DR_OPE **0.7388** | Single-process synthetic catalog; pass range P50 5.68–9.19 ms / P99 11.67–16.29 ms, prior pass 5.06/9.97 ms; shared-host variance |
| Zipfian OPE standard deviation (30 runs) | Raw IPS std **0.2123** vs Doubly Robust std **0.1039** | DR variance reduction under controlled logging |
| PyTorch DCN-MMoE ranker (offline) | NDCG@10 **0.8342** (3-seed 0.8494 ± 0.0749; cosine similarity 0.5276), ECE **0.3645 → 0.1279** (mean 0.1044), AUUC **0.769** | Offline controlled benchmark only; not wired into online serving; high seed variance |

## 3. Real-data head-to-head results (frozen final-test artifacts)

Protocols: validation and one locked final test per experiment; seeds 7, 13, 42 where applicable; paired cluster/hierarchical bootstrap (2,000 resamples); exact manifests, dataset hashes and code hashes verified by `verify_artifacts.py` (**11 artifacts, 22 manifests, 34 dataset hashes, 98 matching code hashes, 60 disclosed drift entries, 0 failures**). Per-user final-test data preserved under `research/experiments/_per_user/`.

### 3.1 HetRec 2011 Last.fm 2K — `lastfm2k-group-holdout-full-v1`

Final test locked sequence 1, key `9f0da9523c27…`; runtime 307.6 s; 3 seeds; shared sampled candidates for engine variants; grouped non-temporal split (no timestamps in source).

| Model | Mean NDCG@10 | Hierarchical 95% CI | Scope |
| :--- | ---: | :--- | :--- |
| `cs_engine_relevance` | 0.6909 | [0.6873, 0.6931] | shared sampled candidates |
| `cs_engine_default` | 0.6840 | [0.6760, 0.6886] | shared sampled candidates |
| `item_knn_sampled` | **0.7408** | — | same sampled candidates |
| `bpr_mf_sampled` | 0.7091 | — | same sampled candidates |
| `item_knn` | 0.1483 | [0.1296, 0.1609] | full catalog |
| `bpr_mf` | 0.1280 | [0.1143, 0.1352] | full catalog |
| `popularity` | 0.0444 | [0.0376, 0.0493] | full catalog |
| `two_tower` | 0.0003 | [0.0001, 0.0006] | full catalog |

**Outcome:** baseline win. `cs_engine_relevance` vs best sampled baseline (`item_knn_sampled`): Δ **-0.0427**, 95% CI [-0.0492, -0.0366], p=0.001. `cs_engine_relevance` beats `cs_engine_default` by Δ +0.0112 [0.0075, 0.0153]. Full-catalog numbers are not directly comparable to sampled-scope rows.

### 3.2 MovieLens 32M — `movielens32m-per-user-temporal-cohort-v1`

Final test locked sequence 10, key `b933f31550d0…`; runtime 797.7 s; 3 seeds; 600-user evaluation cohort of 200,948 users; all models scored on shared sampled candidates.

| Model | Mean NDCG@10 | Hierarchical 95% CI |
| :--- | ---: | :--- |
| `item_knn` | **0.9212** | [0.9132, 0.9287] |
| `popularity` | 0.8875 | [0.8802, 0.8942] |
| `bpr_mf` | 0.8864 | [0.8785, 0.8937] |
| `time_popularity` | 0.8376 | [0.8282, 0.8474] |
| `cs_engine_default` | 0.5906 | [0.5784, 0.6032] |
| `cs_engine_relevance` | 0.3419 | [0.3295, 0.3539] |

**Outcome:** baseline wins. `cs_engine_default` vs `popularity`: Δ **-0.2956** [-0.3177, -0.2734], p=0.001; `cs_engine_relevance` vs best baseline `item_knn`: Δ **-0.5825** [-0.6044, -0.5592], p=0.001. Full retrieval-to-slate pipeline (separate scope, seed 7, 50 users, real retrieval pool): NDCG@10 **0.0222**, retrieval hit@50 **0.0435**, latency P50 **942.6 ms** / P95 **1079.0 ms**, repetition violations **149**. This is a clear product-quality gap and a release blocker for any ranking-quality claim.

### 3.3 KuaiRec v2.0 — `kuairec-v2-temporal-v1`

Final test locked sequence 6, key `e4c3e352d075…`; 3 seeds; shared sampled candidates.

| Model | Mean NDCG@10 | Hierarchical 95% CI |
| :--- | ---: | :--- |
| `cs_engine_relevance` | **0.1740** | [0.1657, 0.1823] |
| `cs_engine_default` | 0.1259 | [0.1175, 0.1342] |

**Outcome:** mixed. On shared sampled candidates `cs_engine_relevance` vs best baseline (`sasrec`): Δ **+0.0631** [0.0471, 0.0792], p=0.001; `cs_engine_default` vs `popularity` Δ **+0.0880** [0.0763, 0.1006], p=0.001. But the **full pipeline** (seed 7, 50 users) scored NDCG@10 **0.0000**, retrieval hit@50 **0.0033**, repetition violations **276**. Positive sampled-candidate result does not survive full retrieval-to-slate evaluation.

### 3.4 Amazon Reviews 2023 categories

Four categories (Subscription_Boxes 85 eligible users, Gift_Cards, Magazine_Subscriptions, Digital_Music); review events only (no exposures/negatives). Shared sampled candidates. Only Digital_Music shows a positive default-vs-popularity delta; relevance variants lose to strong baselines on every category except comparisons not listed here.

| Category | `cs_engine_default` mean NDCG@10 | Default vs popularity Δ [95% CI], p | Relevance vs best baseline |
| :--- | ---: | :--- | :--- |
| Subscription_Boxes | 0.1755 | Δ -0.0064 [-0.0774, 0.0655], p=0.8856 | -0.1672 vs item_knn |
| Gift_Cards | 0.4017 | Δ -0.1448 [-0.1821, -0.1083], p=0.001 | -0.2853 vs popularity |
| Magazine_Subscriptions | 0.3163 | Δ -0.0497 [-0.0790, -0.0222], p=0.002 | -0.1586 vs popularity |
| Digital_Music | 0.2457 | Δ +0.0606 [0.0241, 0.0959], p=0.004 | -0.0774 vs bpr_mf |

Cross-category zero-shot transfer is a small-N pilot and **target popularity wins**: Gift_Cards popularity 0.7745 vs zero-shot engine 0.2764; Magazine_Subscriptions popularity 0.3213 vs 0.1150. Subscription_Boxes had 1 shared user and was excluded from transfer conclusions.

### 3.5 Open Bandit Dataset (men campaign) — `obd-men-offpolicy-v1`

Final test locked sequence 3, key `aeeab93fcb2c…`; 258,892 rows / 1,310 clicks / ~86,297 impressions; 4 evaluation days; 74,476 timestamp clusters. Behavior propensity `random/men` = 0.0294117648; support violations 0.

| Target policy | Estimator | Macro policy value (CTR) | 95% timestamp-cluster CI | ESS fraction | Max weight |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `uniform_random` | IPS | 0.506% | [0.477%, 0.533%] | 1.000 | 1.0 |
| `uniform_random` | DR | 0.503% | [0.474%, 0.530%] | 1.000 | 1.0 |
| `empirical_greedy_eps` | IPS | 0.585% | [0.440%, 0.723%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | DR | 0.604% | [0.456%, 0.743%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | DRos | 1.172% | [1.166%, 1.178%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | Switch-DR | 1.180% | [1.174%, 1.185%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | DM | 1.190% | [1.190%, 1.190%] | 0.045 | 27.4 |

**Checks:** `uniform_random` on-policy CTR 0.50600%; IPS minus on-policy = **-1.885e-11** (exact by construction); DR minus on-policy = -2.676e-05. **Finding:** for the greedy target, overlap is poor (ESS fraction 0.045) and model-based estimators disagree strongly with IPS/SNIPS; the promotion gate fails closed on weak overlap/ESS rather than presenting false precision. **No production CTR claim**; target policies are research policies.

### 3.6 Criteo 1TB one shard (partial scope) — `criteo-shard-roworder-70-15-15-v1`

One 93 MB shard of day 2015-02-15, 1,529,035 rows; test 229,356 rows; no timestamp column (row-order proxy). **Not** a full 1 TB result.

| Model | AUC | Log loss (raw → calibrated) | Brier (raw → calibrated) | ECE-15 (raw → calibrated) |
| :--- | ---: | :--- | :--- | :--- |
| `base_rate` | 0.50000 | 0.13782 → 0.13782 | 0.02993 → 0.02993 | 0.00159 → 0.00159 |
| `deep_hashed_mlp` | 0.72291 | 0.13043 → 0.12730 | 0.02921 → 0.02902 | 0.00864 → 0.00269 |
| `numeric_logreg` | 0.60346 | 0.14627 → 0.13575 | 0.03140 → 0.02979 | 0.02177 → 0.00059 |
| `wide_logreg_hashed` | **0.72463** | 0.12736 → 0.12716 | 0.02905 → 0.02904 | 0.00210 → 0.00061 |

Block bootstrap (50 contiguous blocks, 200 resamples): AUC 0.72463, 95% CI [0.71907, 0.73132]; log loss 0.12716 [0.12463, 0.12967]; Brier 0.02904 [0.02839, 0.02977]; pooled ECE 0.00061 [0.00036, 0.00143]. **Caveat:** stored per-block mean ECE 0.00411 is not the pooled ECE and is not comparable to the pooled CI.

## 4. Stage-wise feature and retrieval measurements

| Stage / workload | Result | Environment / limit |
| :--- | :--- | :--- |
| Feature history writes | 2,000 synthetic events in 75.1 ms = **26,633 events/s** | Single process, synthetic, no HTTP/auth/network |
| Feature PIT reads | P50 **0.0249 ms**, P95 0.0403 ms, P99 0.0985 ms (1,000 queries) | Synthetic 200 entities; 0 future leaks, 0 latest mismatches, 0 as-of parity mismatches |
| Delivery/parity | 20 as-of parity checks, 0 mismatches; pre-history status missing/degraded as expected | Supports PIT semantics, not distributed feature-store parity |
| Vector retrieval (87,585 real MovieLens metadata items, dim 19) | Exact NumPy: P50 **1.893 ms**, ~528 qps, recall@K **1.0**; FAISS flat: P50 2.532 ms, recall 0.7088 (tie-aware 1.0); FAISS HNSW: P50 **0.176 ms**, recall **0.0473**; FAISS IVF: P50 0.206 ms, recall 0.5836 | Single-process CPU, untuned indexes, genre metadata embeddings not a trained semantic encoder |
| Serving latency (`run_bench.py`, 10K synthetic, two-stage) | Final post-audit rerun P50 **5.98 ms**, P99 **13.75 ms** (pass range 5.68–9.19 / 11.67–16.29 ms), NDCG 0.9292, DR_OPE 0.7388 | In-memory synthetic, outcome ledger disabled; not production capacity |
| Full real pipeline latency (MovieLens 32M seed 7) | P50 **942.6 ms**, P95 **1079.0 ms** per 50-user cohort | Pure-Python scoring over retrieval pool; too slow for production SLO |
| Prior k6 load/stress (shared 4 vCPU VM) | Smoke: 133 req, 0 failed, P95 23.65/P99 34.43 ms; Steady 5 VUs: 796 req, 0 failed, P95 599.26/P99 772.39 ms; Stress: 361 req, P95 4318.77/P99 15120.25 ms | Shared host, synthetic demo catalog; not fixed-hardware SLO; see [PERFORMANCE_SCALABILITY_REPORT_20261225.md](PERFORMANCE_SCALABILITY_REPORT_20261225.md) |

## 5. Negative results and limitations that must remain visible

1. CausalStream's engine variants lose to sampled ItemKNN on Last.fm and MovieLens; full pipeline is very weak on MovieLens/KuaiRec; Amazon results are mostly negative; zero-shot transfer loses to target popularity.
2. Baseline implementations (SASRec-style, two-tower, BPR-MF, ItemKNN) are compact and untuned; their weakness is not a claim about the best achievable performance of those families.
3. Shared sampled-candidate evaluation (all positives + 99/199 negatives) overstates realism relative to full-catalog ranking; the engine uses pure-Python scoring that exceeds the local CPU budget at full catalog.
4. Last.fm has no timestamps; Criteo row-order split is not verified chronological; KuaiRec has missing timestamps; Amazon has reviews only (no exposure/negative feedback); OBD men only (4 days, non-contextual reward model).
5. Canonical final test v2 is synthetic with a locked manifest; pooled bootstrap ignores seed clustering; single final-test use per protocol. Canonical v1 and v2 are verified unchanged by `verify_artifacts.py`.
6. Dataset licenses restrict reuse (MovieLens commercial restriction, Criteo CC BY-NC-SA, Amazon no explicit license in README, KuaiRec conflicting licenses, HetRec research use, OBD CC BY 4.0 citation). No commercial claims may use these datasets.
7. No online A/B test, no production traffic, no customer data, no competitor runtime execution.

**Bottom line:** CausalStream has reproducible causal-inference/OPE plumbing and some positive controlled results, but it has **not** demonstrated competitive ranking quality on real data. Production claims are blocked. See [RELEASE_BLOCKER_REGISTER_20261225.md](RELEASE_BLOCKER_REGISTER_20261225.md).
