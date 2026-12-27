# Benchmark Report

Date: 2026-12-24. Host: 2 logical CPUs, Linux x86_64, Python 3.12.3, NumPy 2.5.5, PyTorch 2.16.0+cpu. Physical CPU model, memory and load were not recorded by the harness. All timings are local VM snapshots, not production SLO certification. All recommendation numbers are `SYNTHETIC`.

## 1. Commands and results run in this pass

### Core benchmark

Command: `.venv/bin/python benchmarks/run_bench.py` — exit 0.

| Section | Result |
| :--- | :--- |
| Spatial graphon/hex | 7×7 shape, row sum 1.00 |
| PIT vs leaky join | PIT RMSE **2.6664** vs leaky RMSE **8.5424** |
| Walk-forward forecast | SM RMSE 2.4215 (MAPE 0.0141); TSFM RMSE 2.5667 (MAPE 0.0159); 7 folds |
| Split conformal 90% | q_hat 3.6618; empirical coverage 0.93 |
| Causal DML | ATE 2.1152 (true 2.2); placebo -0.1231; RCC 2.1002; refuted OK; AUUC 1.8649 |
| Two-stage retrieval 10K | P50 **6.66 ms**, P99 **12.82 ms** (latest run; earlier runs 5.91–5.97 ms P50), full-pool NDCG@10 0.9292, DR-OPE 0.7388 |
| Zipfian OPE std, 30 runs | Raw IPS 0.2123 vs DR 0.1039 |
| PyTorch DCN-MMoE | NDCG@10 0.8342 (3-seed 0.8494 ± 0.0749; cosine 0.5276); ECE 0.3645 → 0.1279 (mean 0.1044); AUUC 0.769 |

### Recommendation engine benchmark (synthetic)

Command: `.venv/bin/python benchmarks/run_recommendation_bench.py --json-out benchmarks/results/recommendation_bench.json` — exit 0.

Dataset: 60 users, 120 items, dimension 8, 6 categories, seed 42, `k=10`, `top_k_retrieve=50`, status `SYNTHETIC`. Artifact: `benchmarks/results/recommendation_bench.json`; manifest records commit `f6dbe04` with `git_dirty: false`. Metric: binary relevance = held-out positive event; NDCG@10 uses full ground-truth IDCG.

| Metric | Engine | Popularity | Cosine |
| :--- | ---: | ---: | ---: |
| NDCG@10 | **0.2222** | 0.0356 | 0.1725 |
| Recall@10 | 0.3750 | 0.0833 | 0.3167 |
| Precision@10 | 0.0667 | 0.0133 | 0.0567 |

Engine quality: diversity 0.4564, novelty 0.9426, catalog coverage 0.7833, long-tail exposure 0.5083, user coverage 1.0. Retrieval: recall@50 **0.8833**, hit rate@50 0.9667, candidate coverage 1.0. Latency: mean 30.50 ms, P50 **28.81 ms**, P95 37.00 ms, P99 53.42 ms; throughput 32.8 requests/s on this host snapshot. Candidate policy: engine uses retrieval top-50 then rerank; baselines rank the full eligible catalog, so pools are not identical.

**Metric correction (commit `5f3ba6a`):** the prior artifact reported 0.3089 / 0.0499 / 0.2414 using slate-only IDCG (ideal computed from returned top-10 labels). Forty-seven of 60 users have two held-out relevant items; missing one relevant item made IDCG too small and inflated NDCG. `RecommendationEngine.evaluate` now uses `ndcg_at_k_from_truth` with all ground-truth relevant items in IDCG. Old 0.1198 (pre-fix repetition behavior) and 0.3089 (slate-only IDCG) are both superseded.

### Synthetic recsys evaluation

Command: `.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25 --json-out benchmarks/results/recsys_synthetic.json` — exit 0. Artifact manifest records commit `a75828c`, `git_dirty: false`; status `SYNTHETIC`, 1920 interactions, dataset SHA-256 `a6662eb90216743b...`.

| Area | Observed result |
| :--- | :--- |
| Retrieval | Recall@50 0.6219; Recall@100 1.0; MRR@100 0.1508; 80 evaluated users; 80 items; 0 cold-start fallbacks |
| Ranking | MMoE rerank NDCG@10 **0.2041** vs **Stage-1 retrieval order** 0.0740 over the full 80-item catalog; 40 test users |
| Calibration | ECE 0.4376 → 0.4278; temperature 0.5656; 3200 samples |
| OPE (2000 rows) | IPS 0.7221; SNIPS 0.7160; DR 0.7052; DRos 0.6776; Switch 0.7052; ESS 1615.35; action coverage 1.0; support violations 0 |
| Uplift | True ATE 1.8; ATE 1.8047; placebo 0.0213; RCC 1.8026; subset 1.8003; refutations passed; AUUC 1.4284; Qini 0.174 |

The legacy key `baseline_cosine_ndcg_at_10` was misleading: the baseline is Stage-1 retriever order, not cosine or popularity. The artifact now also records `baseline_stage1_retrieval_ndcg_at_10` and an explicit `metric_scope`. This protocol differs from the homepage benchmark in dataset, random non-temporal split, labels and candidate scope; numbers are not comparable.

### Canonical temporal protocol

Script: `benchmarks/run_canonical_eval.py`; manifest `benchmarks/results/canonical_eval_manifest.json`; validation artifact `benchmarks/results/canonical_eval_validation.json`; single locked final-test artifact `benchmarks/results/canonical_eval_2026-12-24.json` (recorded commit `9bcd2b1`, `git_dirty: false`; final test run once and committed as `f6dbe04`). Seeds 7, 13, 42, 101, 2024; 60 users, 120 items; shared temporal cutoffs and shared candidate pools for shared-pool models; paired bootstrap 95% CIs over 300 user-seed rows.

| Model | Validation NDCG@10 | Final-test NDCG@10 | Final-test recall@10 | Final-test coverage | Final-test AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `popularity` | 0.0339 | 0.0408 | 0.0694 | 0.100 | 0.4987 |
| `cosine` | 0.1251 | 0.1879 | 0.3117 | 0.932 | 0.7564 |
| `item_item` | 0.1101 | 0.1691 | 0.2467 | 0.888 | 0.6223 |
| `matrix_factorization` | 0.0973 | 0.1551 | 0.2483 | 0.682 | 0.6443 |
| `two_tower` | 0.0601 | 0.0532 | 0.0897 | 0.990 | 0.5041 |
| `hybrid` | 0.1400 | 0.1955 | 0.3028 | 0.892 | 0.7731 |
| `gbdt` | 0.1421 | 0.1778 | 0.2700 | 0.942 | 0.8004 |
| `mmoe` | 0.0460 | 0.0465 | 0.0800 | 0.118 | 0.4942 |
| `engine_rank` | **0.1702** | 0.2081 | 0.3411 | 0.798 | 0.8033 |
| `engine_rank_relevance` | 0.1410 | **0.2309** | 0.3969 | 0.948 | 0.8208 |
| `engine_full_pipeline` | 0.1694 | 0.1975 | 0.3228 | 0.782 | — |

Key paired intervals: final `engine_rank` vs cosine +0.0202 [-0.0048, +0.0452]; final `engine_rank` vs popularity +0.1673 [+0.1418, +0.1942]; final `engine_rank` vs full pipeline +0.0105 [+0.0019, +0.0192]; final relevance-only vs `engine_rank` +0.0229 [+0.0025, +0.0427]; validation `engine_rank` vs cosine +0.0450 [+0.0129, +0.0782]; validation `engine_rank_relevance` vs `engine_rank` -0.0292 [-0.0541, -0.0038]. See `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md` for all intervals, calibration, cold-start, leakage checks and the objective-weight conflict.

Final-test engine diagnostics: retrieval recall@50 0.8578, hit rate@50 0.96, candidate coverage 1.0, repetition violations 0, latency P50 21.69 ms / P95 29.94 ms / P99 43.93 ms (mean of per-seed percentiles), cold-start NDCG@10 0.0540 vs popularity 0.0404. Leakage violations 0; truth missing from candidates 0; candidate sets identical for all shared-pool models.

### OPE known-ground-truth validation (rerun)

Command: `.venv/bin/python benchmarks/run_ope_validation.py --replications 100 --samples 800 --slates 150 --n-bootstrap 150 --seed 42 --json-out benchmarks/results/ope_validation_2026-12-24.json` — exit 0. 9 scenarios, status `SYNTHETIC`; scenario results are identical to `benchmarks/results/ope_validation_2026-12-23.json`.

| Scenario | Key result |
| :--- | :--- |
| Item moderate overlap, oracle Q | DRos bias -0.0012, coverage 0.95; DR coverage 0.93 |
| Item weak overlap, oracle Q | DRos bias +0.0004, coverage 0.94; DR coverage 0.91 |
| Item very weak overlap, oracle Q | DRos bias -0.0013, coverage 0.93; DR coverage 0.87 |
| Item limited support, oracle Q | DRos bias -0.0002, coverage 0.94; IPS bias -0.4533 |
| Item moderate overlap, misspecified Q | DR near-unbiased (0.94 coverage); DRos bias +0.0466, coverage 0.10 (not doubly robust) |
| Slate moderate overlap | IIPS/RIPS/Cascade-DR bias roughly -0.013/-0.016/-0.005 |
| Slate very weak overlap | RIPS/Cascade-DR coverage 0.64-0.70 with high variance |

## 2. Recommendation research harness (synthetic)

`research/autoresearch/` runs a controlled experiment loop (baseline, one change, fixed validation protocol, keep/revert, immutable record). Five seeds (7, 13, 42, 101, 2024), 60 users/120 items, per-user temporal holdout 0.25, paired user-bootstrap 95% intervals (2000 resamples).

Exp-004 (corrected full-truth IDCG; `results/run_exp-004-full-idcg.json`; appended to `results.tsv`; 134.7 s runtime):

| Variant (exp-004) | NDCG@10 | Delta vs default [95% CI] | Decision |
| :--- | ---: | :--- | :--- |
| Default multi-objective | 0.1917 | reference (cosine 0.1329; recall@10 0.3383; pool recall@50 0.8667) | reference |
| Legacy weight dilution | 0.1829 | -0.0088 [-0.0179, +0.0006] | discard |
| No repetition suppression | 0.1390 | -0.0527 [-0.0637, -0.0425] | discard |
| Relevance only | 0.2218 | +0.0301 [+0.0047, +0.0551] | keep diagnostic |
| Relevance, no MMR rerank | 0.2248 | +0.0331 [+0.0078, +0.0590] | keep diagnostic |
| Relevance, full pool | 0.2218 | +0.0301 [+0.0053, +0.0543] | keep diagnostic |
| Pure cosine scorer | 0.1883 | -0.0034 [-0.0337, +0.0223] | discard |
| Affinity-only scorer (3 seeds) | 0.1995 | +0.0275 [-0.0104, +0.0646] | discard |

Weight sensitivity in exp-004 was monotonic in relevance weight: 0.10 → 0.1153, 0.20 → 0.1617, 0.30 → 0.1720, 0.50 → 0.1908, 0.70 → 0.1997, 1.00 → 0.2091 (cosine 0.1313). Cold-start NDCG in exp-004 default was 0.0473; harness P50 24.0 ms; `total_runtime_s` 134.72; artifact records `git_commit 5a31a03`, `git_dirty: true` because the engine fix was not yet committed at run time. `engine.evaluate` parity with the harness is exact (max absolute difference 0.00e+00) for default and relevance-only.

**Important history:** exp-001..exp-003 rows in `research/autoresearch/results.tsv` used slate-only IDCG and are retained unchanged as historical records; do not compare their NDCG values with exp-004. Exp-003 default 0.2575 vs cosine 0.1830 is superseded. Exp-004's relevance-only improvement over default under per-user holdout conflicts with canonical validation and agrees with the locked final test; no production weight change was made (see reconciliation doc).

## 3. Benchmark limitations

- Synthetic generators, not customer or public datasets.
- Single-process in-memory exact retrieval; no network, database, ANN index or feature-store latency.
- Baselines are untuned popularity, cosine, item-item, SVD, two-tower, hybrid, GBDT and MMoE models; not state-of-the-art tuned recommenders.
- Latency depends on host load and logical-CPU allocation; physical hardware and load were not captured.
- Business counts are observed synthetic outcomes, never incremental lift.
- Cold-start personalization is weak; MMoE temperature saturates at the lower clamp and MMoE calibration is poor; catalog CTR scores are not calibrated probabilities.
- Canonical bootstrap CIs treat 300 pooled user-seed rows as independent and ignore seed clustering; per-seed std is shown in `RECOMMENDATION_BENCHMARK_RECONCILIATION.md`.
- Final-test lock is file-based per output path; the independent audit confirmed a second run to a different output path is not blocked by the script. Only one final-test artifact is recorded here (commit `9bcd2b1`, clean tree).
- Candidate consistency in the final artifact is asserted by shared construction, not independently recomputed per model.
- Canonical validation has one relevant item per user while final test has 1–4; objective-weight conclusions differ between them. No post-hoc tuning on final test was performed.
- The committed browser acceptance/accessibility suite was not run in this pass (Chromium system libraries absent locally); see `UI_ACCEPTANCE_REPORT.md`.
