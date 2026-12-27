# Scientific Validation

Date: 2026-12-24. All evidence here is local and synthetic unless explicitly marked otherwise. This document supersedes summary numbers in the older `SCIENTIFIC_VALIDATION_REPORT.md`; that file remains a historical detailed record. The canonical protocol and reconciliation are documented in `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md`; the quality baseline is in `docs/QUALITY_BASELINE.md`.

## 1. Evidence levels

| Label | Meaning | What CausalStream may claim |
| :--- | :--- | :--- |
| `OBSERVED_OFFLINE` | Evaluation against temporal holdout from customer-logged events present through the API | Offline predictive/ranking diagnostics for that tenant data only |
| `SYNTHETIC` | Deterministic generated data or simulated policies | Implementation behavior, bias/variance/coverage sanity checks and regression tests only |
| `BENCHMARK` | Timed local micro/meso benchmark | Snapshot latency/quality on the stated dataset and host only |
| Production | Real traffic, controlled experiment or production OPE with adequate support | Not claimed anywhere in this release |

## 2. Causal evaluation and leakage invariants

- Feature history reads enforce `event_ts <= as_of_ts` and knowledge cutoff `available_at <= knowledge_ts`; the durable feature store accepts late/corrected records as new sequences instead of overwriting history.
- Recommendation evaluation holds out positive interactions; per-user temporal evaluation uses training rows strictly before the split with knowledge cutoff capped at split time; the canonical protocol uses global temporal cutoffs with the same strict invariant. Core benchmark PIT RMSE is 2.6664 versus leaky join 8.5424.
- Canonical protocol checks recorded in the final artifact: temporal leakage violations 0, truth missing from candidates 0, candidate sets identical for all shared-pool models, repetition violations 0.
- OPE validation is a synthetic known-ground-truth 9-scenario study. The full run was repeated on 2026-12-24 (`benchmarks/results/ope_validation_2026-12-24.json`, seed 42, 100 replications, 800 samples, 150 slates, 150 bootstrap draws, status `SYNTHETIC`); all scenario results are identical to the 2026-12-23 artifact. It tests estimator bias, variance and confidence-interval coverage; it is not real-customer evidence.
- The promotion gate remains fail-closed: paired baseline arrays, DR/DRos lower confidence bounds, ESS, support, action coverage, ECE, three refutations, spillover handling and optional segment safety are still required.

## 3. Recommendation evaluation

### 3.1 Metric defect found and fixed

The recommendation benchmark previously computed NDCG with IDCG from only the returned slate labels. In the seed-42 dataset, 47 of 60 users have two held-out relevant items; a slate containing only one relevant item at rank 1 could therefore report NDCG 1.0 instead of about 0.613. This inflated engine and baseline values in the published benchmark and in harness exp-001..exp-003.

Fix (commit `5f3ba6a`): `ndcg_at_k_from_truth` computes DCG from the slate and IDCG from all ground-truth relevances truncated at k. `RecommendationEngine.evaluate` and the research harness use it. Regression tests cover one-of-two, perfect, zero, graded and empty cases. Old artifacts and harness rows are disclosed as slate-IDCG history and superseded by fresh artifacts and exp-004. The recsys synthetic ranker used full-vector IDCG and was not affected, but its legacy baseline key was misnamed (see 3.5).

### 3.2 Published synthetic benchmark (corrected)

Artifact: `benchmarks/results/recommendation_bench.json` (commit `f6dbe04`, `git_dirty: false`), dataset 60 users, 120 items, embedding dim 8, 6 categories, seed 42, `k=10`, `top_k_retrieve=50`, template `homepage_personalization`.

| Metric | Value |
| :--- | ---: |
| Engine NDCG@10 | **0.2222** |
| Popularity baseline NDCG@10 | 0.0356 |
| Embedding-cosine baseline NDCG@10 | 0.1725 |
| Engine Precision@10 / Recall@10 | 0.0667 / 0.3750 |
| Retrieval Recall@50 / Hit rate@50 | 0.8833 / 0.9667 |
| Candidate coverage | 1.0000 |
| Slate diversity / catalog coverage | 0.4564 / 0.7833 |
| Latency P50 / P95 / P99 | 28.81 / 37.00 / 53.42 ms on 2 logical CPUs |
| Throughput | 32.8 requests/s |

The old 0.3089 / 0.2414 / 0.0499 values are superseded by the metric fix. The pre-fix repetition defect 0.1198 remains historical context.

### 3.3 Root-cause fixes already committed before this pass

1. **Repetition suppression used the wrong history.** The engine suppressed all `profile.seen_items`; it now suppresses only `profile.recent_items` (positively consumed items). Exp-004 ablation: no suppression = 0.1390, delta **-0.0527** [-0.0637, -0.0425] vs default.
2. **Missing signals diluted supplied objectives.** `RecommendationEngine._available_objective_weights` now renormalizes over available signals; all-unavailable fallback is relevance=1.0 (prior audit fix).
3. **Relevance weighting and MMR.** Exp-004: relevance-only 0.2218, delta **+0.0301** [+0.0047, +0.0551] vs default; relevance no rerank 0.2248 (+0.0331 [+0.0078, +0.0590]); full-pool relevance 0.2218 (+0.0301 [+0.0053, +0.0543]); pure cosine 0.1883 (-0.0034 [-0.0337, +0.0223]); affinity-only (3 seeds) 0.1995 (+0.0275 [-0.0104, +0.0646]).

### 3.4 Canonical temporal protocol and results

Protocol ID `causalstream-canonical-temporal-eval-v1`; script `benchmarks/run_canonical_eval.py`; frozen manifest `benchmarks/results/canonical_eval_manifest.json`; validation `benchmarks/results/canonical_eval_validation.json`; one recorded final-test artifact `benchmarks/results/canonical_eval_2026-12-24.json`. Seeds 7, 13, 42, 101, 2024; global temporal train/validation/test cutoffs with strict `event_ts < cutoff` histories (final-test histories contain 240 rows per seed: 180 train + 60 validation; truth is `event_ts >= T2`); shared candidate lists for all shared-pool models (consistency flag asserted by construction, not recomputed per model); binary holdout labels; full-truth NDCG; paired bootstrap 95% CIs over 300 user-seed rows; final-test artifact recorded on clean commit `9bcd2b1` (`git_dirty: false`) and committed as `f6dbe04`.

Validation (one relevant item per user): `engine_rank` **0.1702** (std 0.0375) vs cosine 0.1251 (delta +0.0450 [+0.0129, +0.0782]), popularity 0.0339, full pipeline 0.1694 (-0.0008 [-0.0130, +0.0108]), relevance-only 0.1410 (-0.0292 [-0.0541, -0.0038] vs engine rank), GBDT 0.1421, hybrid 0.1400, item-item 0.1101, SVD 0.0973, two-tower 0.0601, MMoE 0.0460. GBDT validation raw ECE 0.0084 (temperatures mean 1.2680); MMoE raw ECE 0.4843 and temperature hit 0.05 clamp; catalog CTR raw ECE 0.6008. Cold start engine NDCG 0.0318 vs popularity 0.0337. Latency P50 19.89 / P95 29.56 / P99 34.63 ms.

Locked final test (1–4 relevant items per user, 764 relevant rows): `engine_rank_relevance` **0.2309** (std 0.0227), `engine_rank` 0.2081, full pipeline 0.1975, hybrid 0.1955, cosine 0.1879, GBDT 0.1778, item-item 0.1691, SVD 0.1551, two-tower 0.0532, MMoE 0.0465, popularity 0.0408. Key intervals: `engine_rank` vs cosine +0.0202 [-0.0048, +0.0452]; vs popularity +0.1673 [+0.1418, +0.1942]; vs full pipeline +0.0105 [+0.0019, +0.0192]; relevance-only vs `engine_rank` +0.0229 [+0.0025, +0.0427]; relevance-only vs cosine +0.0431 [+0.0236, +0.0636]. GBDT final calibrated ECE 0.0163 (raw 0.0220, Brier 0.0232, log loss 0.1117); MMoE raw ECE 0.4787 → calibrated 0.4918 at temperature 0.05; catalog CTR ECE 0.5872. Cold start engine 0.0540 vs popularity 0.0404. Latency P50 21.69 / P95 29.94 / P99 43.93 ms; retrieval recall@50 0.8578; repetition violations 0.

**Uncertainty and lock limits:** bootstrap CIs treat 300 pooled user-seed rows as independent and ignore seed clustering; per-seed standard deviations are reported alongside and seed-clustered/hierarchical intervals are required next. The final-test no-overwrite guard protects only the selected output path; a rerun to a different `--json-out` against the same manifest is not blocked by the script (independent audit finding). The claim is one recorded run plus manifest-hash discipline, not an external global lock.

**Objective-weight conflict:** validation favored default multi-objective weights over relevance-only (one relevant item/user), while exp-004 (per-user holdout with 1–2 items) and the final test (1–4 items) favored relevance-only. No production default was changed after final-test inspection. A new prospective validation split must pre-register this question; the final test must not be tuned against.

### 3.5 Separate synthetic recsys protocol

`benchmarks/results/recsys_synthetic.json` (commit `a75828c`, `git_dirty: false`): 120 users, 80 items, latent dim 16, seed 7; 12 train + 4 random held-out positives per user; retrieval evaluated on first 80 users; ranking calibration/test split on first/last 40 users. Retrieval recall@50 0.6219, recall@100 1.0, MRR@100 0.1508. Ranking MMoE NDCG@10 **0.2041**, baseline Stage-1 retrieval order **0.0740** (legacy key `baseline_cosine_ndcg_at_10`, now also `baseline_stage1_retrieval_ndcg_at_10`; not a cosine baseline), full-corpus IDCG@10 over 80 items. Calibration ECE 0.4376 → 0.4278 (temperature 0.5656, 3200 samples). OPE estimates 0.68–0.72; ESS 1615.35; uplift ATE 1.8047 vs true 1.8 with refutations passing. This protocol is random/non-temporal and must not be mixed with homepage-template numbers.

## 4. Experimentation methods

`experimentation.py` implements SRM, sequential tests, CUPED, segment safety, switchback analysis, Holm correction, power/MDE calculations and report generation. Focused tests validate deterministic outputs on synthetic fixtures and edge/failure cases. The API route validates inputs and maps invalid payloads to HTTP 422. No customer experiment data or external experimentation platform was connected.

## 5. Claims boundaries

- Offline predictive metrics are not incremental business impact.
- Observed revenue/CTR in recommendation evaluation is descriptive; it does not establish causality.
- OPE results depend on overlap, support and Q-model correctness. Shrinkage DRos and Switch-DR are biased under misspecified Q and are not doubly robust.
- No real-customer test or production A/B test was executed in this pass; public-dataset slices in older docs are historical and not rerun.
- Browser acceptance verifies user-interface flow, not statistical validity.
- Final-test lock is file-based manifest/no-overwrite discipline, not an external immutable ledger.

## 2026-12-25 addendum — canonical protocol v2 and M5 closure

Protocol v2 (`causalstream-canonical-temporal-eval-v2`, schema 2, runner `benchmarks/run_canonical_eval_v2.py`) is now the canonical final-test path. It preserves frozen v1 files and hashes and adds global ledger reservation before scoring, manifest freeze, refusal of alternate experiment IDs/output paths/reruns and independent verifier checks. Official v2 validation (`canonical-eval-v2-validation-20261225`) wrote no ledger entry; official final (`canonical-eval-v2-final-20261225`) reserved ledger sequence 11 and completed sequence 12, starting from clean commit `7bd7a42` (validation artifact was untracked at final start, so final records `git_dirty: true`; all protected code hashes match and `verify_artifacts.py` reports 0 failures).

Point estimates match v1 because data/splits/scoring are unchanged: validation `engine_rank` NDCG@10 0.1702 / recall 0.3767 vs cosine 0.1251 / 0.2600 vs popularity 0.0339 / 0.0667; final `engine_rank` 0.2081 / 0.3411, relevance-only 0.2309 / 0.3969, full pipeline 0.1975 / 0.3228, cosine 0.1879 / 0.3117, popularity 0.0408 / 0.0694. Statistical limits remain: synthetic data, pooled bootstrap ignores seed clustering, candidates shared by construction, single final test, no competitive-win claim. M5 is closed; real-data artifacts and blocked dataset status are unchanged. Details and hashes: `docs/CANONICAL_EVAL_V2_PROTOCOL.md`.
