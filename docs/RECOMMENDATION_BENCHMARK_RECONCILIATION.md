# Recommendation Benchmark Reconciliation

Date: 2026-12-24. Status of all numbers: `SYNTHETIC`. This document reconciles the two recommendation evaluation artifacts, records the metric defect that made the older comparison invalid, and defines the single canonical temporal protocol used for future model comparisons.

## 1. Artifacts compared

| Artifact | Script / command | Scope before this pass |
| :--- | :--- | :--- |
| `benchmarks/results/recommendation_bench.json` | `benchmarks/run_recommendation_bench.py` (default seed 42) | End-to-end engine benchmark on 60 users / 120 items with per-user temporal holdout, compared with popularity and embedding-cosine baselines |
| `benchmarks/results/recsys_synthetic.json` | `benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25` | Two-stage retrieval + MMoE rerank on a separate synthetic latent-preference dataset, plus OPE, uplift and calibration sections |
| `benchmarks/results/canonical_eval_manifest.json`, `canonical_eval_validation.json`, `canonical_eval_2026-12-24.json` | `benchmarks/run_canonical_eval.py` | New single protocol: shared temporal split, shared candidate pools for shared-pool models, full-truth metrics, multi-seed paired bootstrap CIs, locked final test |

The reported conflict (engine 0.1198 vs cosine 0.2414, and recsys 0.2041 vs 0.0740) came from different protocols, a since-fixed engine repetition defect, and an additional metric defect found in this pass. The old `0.3089` engine result was also inflated and is now superseded by `0.2222`.

## 2. Reconciliation answers

| Question | `recommendation_bench` | `recsys_synthetic` | Comparable? |
| :--- | :--- | :--- | :--- |
| Identical datasets? | No. Generator in `run_recommendation_bench.py`: 60 users, 120 items, embedding dim 8, 6 categories, seed 42, Zipf popularity, category-mixture history. | No. Generator in `run_recsys_public_eval.py`: 120 users, 80 items, latent dim 16, seed 7; 16 latent-top items per user shuffled; 1920 interactions. | **No** |
| Identical train / validation / test splits? | Per-user temporal holdout: last `round(0.25 * n_positive)` positives (1–2 items/user) held out by `(event_ts, event_id)`; history cutoff at the first holdout timestamp; no separate validation split. | No timestamps. For each user, 4 of 16 latent-top items are randomly held out and 12 train; of the 80 evaluated users, the first 40 are calibration and the last 40 are ranking test users. | **No** |
| Identical candidate pools? | No. Engine ranks a two-stage retrieval pool (top 50) after rerank; popularity/cosine baselines rank the full eligible catalog. Candidate pools differ whenever eligible items exceed 50. | Stage-1 retrieves top 100 from an 80-item catalog, so the candidate pool is the whole catalog; MMoE reranks that pool and the baseline is Stage-1 order over the same 80 items. | **No** across artifacts; within recsys ranking, same pool but baseline is not a cosine model |
| Identical relevance labels? | Binary: item in held-out positive events. | Binary: item in the 4 held-out latent-top items. Latent scores are an oracle generator, not observed behavior. | **No** |
| Identical metric implementation? | Previously **no**: `_slate_ranking_metrics` passed only top-k slate labels to `ndcg_at_k`, so IDCG ignored missed relevant items. Fixed in `5f3ba6a` with `ndcg_at_k_from_truth`; full-truth IDCG now used. | Uses `recsys_ranker.ndcg_at_k` on an 80-item full relevance vector, which truncates ideal top-k correctly; separate implementation, rounded to 4 decimals internally. | **No** (until this pass); after fix both use full-truth NDCG@10 conceptually, still different implementations/scopes |
| Retrieval, ranking, or entire pipeline? | Full engine pipeline (retrieval + scoring + constraints + rerank), plus baselines that skip retrieval. Retrieval recall@50 is reported separately. | Retrieval recall@50/recall@100 measured on Stage-1; ranking measures Stage-2 MMoE rerank of Stage-1 top-100. Entire end-to-end from raw events is not a single metric. | **No** |
| Objective weights differ? | Default `homepage_personalization` weights normalized across available signals; unavailable signals are dropped and remaining weights renormalized. Engine `_score_item` blends 0.65 cosine component + 0.35 affinity into relevance. | MMoE neural CTR/uplift loss with temperature scaling; no multi-objective weight vector. | **No** |
| Any leakage? | No temporal leakage: training events use `event_ts < split_ts`, truth uses holdout events; knowledge cutoff capped at split. Prior defect was repetition suppression removing pre-split impressed items, fixed in `7a49768`; 47/60 users have two holdout items. | No timestamps, so temporal leakage is not defined; random per-user split can be optimistic because future interactions are not respected. Calibration users and test users are disjoint (first half vs second half). No final-test lock existed. | **No temporal leakage in the benchmark; recsys is non-temporal** |
| Baseline tuning and candidate eligibility fair? | Baselines were untuned popularity/cosine. Eligibility used the same hard constraints, but the engine had a top-50 retrieval restriction while baselines ranked the full eligible catalog — not identical candidate access. | Baseline was untuned Stage-1 retriever order (key `baseline_cosine_ndcg_at_10` was misleading); it was not a tuned cosine baseline. Both baseline and MMoE used the same Stage-1 top-100 candidates. | **No** |

## 3. Metric defect and corrected legacy benchmark

The old recommendation metric computed:

```
NDCG@10 = DCG@10(slate top-10 vs truth) / IDCG@10(sorted slate labels only)[:10]
```

For a user with two held-out relevant items, if only one appeared in the slate at rank 1, the old IDCG was 1.0 and NDCG was 1.0. Standard NDCG@10 uses both relevant items in IDCG (`1 + 1/log2(3)`), giving about 0.613. This affects the engine and both baselines whenever relevant items are missed.

Fix and regression evidence:

- `ndcg_at_k_from_truth` added in `src/causal_stream/recommendation.py`; `RecommendationEngine.evaluate` uses it.
- New test `test_ndcg_from_truth_uses_full_ground_truth_ideal` checks the one-of-two case, perfect ordering, zero recall, graded relevance and empty input.
- Research harness uses the same function for engine, pop/cosine and cold start; exp-001..exp-003 are retained unchanged as historical slate-IDCG rows; **exp-004-full-idcg** is the corrected append-only experiment.

Fresh seed-42 recommendation benchmark (`benchmarks/results/recommendation_bench.json`, commit `f6dbe04`, `git_dirty: false`):

| Metric | Engine | Popularity | Cosine |
| :--- | ---: | ---: | ---: |
| NDCG@10 (full truth IDCG) | **0.2222** | 0.0356 | 0.1725 |
| Recall@10 | 0.3750 | 0.0833 | 0.3167 |
| Precision@10 | 0.0667 | 0.0133 | 0.0567 |
| Retrieval recall@50 | 0.8833 | — | — |
| Latency mean / P50 / P95 / P99 | 30.50 / **28.81** / 37.00 / 53.42 ms | — | — |

Old slate-only values 0.3089 / 0.0499 / 0.2414 are superseded. The engine remains above cosine by 0.0497 absolute on this single seed.

Synthetic recsys (`benchmarks/results/recsys_synthetic.json`, commit `a75828c`, `git_dirty: false`):

- Retrieval: recall@50 0.621875, recall@100 1.0, MRR@100 0.150818, 80 users evaluated, 80-item catalog, 0 cold-start fallbacks.
- Ranking: MMoE NDCG@10 **0.204107** versus Stage-1 top-100 order **0.073957**; 40 test users. The legacy key `baseline_cosine_ndcg_at_10` is retained, and the artifact now also exposes `baseline_stage1_retrieval_ndcg_at_10` with the same value and an explicit `metric_scope` string.
- Calibration: ECE 0.4376 → 0.4278, temperature 0.565606, 3200 samples.
- OPE/uplift sections remain synthetic and unchanged: ESS 1615.354, ATE 1.8047 vs true 1.8, refutations passed.

These values are still **not** comparable to the recommendation benchmark because dataset, split semantics, label source, candidate pool and pipeline scope all differ.

## 4. Canonical protocol (`benchmarks/run_canonical_eval.py`)

Protocol ID: `causalstream-canonical-temporal-eval-v1`. Manifest: `benchmarks/results/canonical_eval_manifest.json` (SHA-256 `2b8e747b4486e897…`). Final-test artifact: `benchmarks/results/canonical_eval_2026-12-24.json` (recorded `git_commit 9bcd2b1`, `git_dirty: false`; one recorded final-test run, committed as `f6dbe04`. The only technical guard is a no-overwrite check on the chosen output path plus manifest hash validation; see 4.4).

### 4.1 Dataset and splits

- Generator: `run_recommendation_bench.py::_synthetic_dataset`, 60 users, 120 items, dim 8, 6 categories, seeds **7, 13, 42, 101, 2024**.
- Identity checks: 60 unique non-empty user IDs matching `u0..u59`; 120 unique contiguous catalog item IDs; unique event IDs; every event item exists in the catalog; every event has finite timestamp. Hashes are recorded per seed (`dataset_sha256`, `split_sha256`).
- Global temporal split per seed derived from the hourly positive-event bands, with shared cutoffs across users:
  - **train**: `event_ts < T1`; 3 positive events per user (180 rows per seed).
  - **validation**: `T1 <= event_ts < T2`; 1 positive event per user (60 relevant items per seed).
  - **final test**: `event_ts >= T2`; remaining positives per user (144–163 relevant items per seed; 764 total across seeds). Final-test history contains all positives before `T2` (240 rows per seed: 180 train + 60 validation); truth is strictly `event_ts >= T2`.
- `T1` and `T2` are calculated before any final-test evaluation and stored in the manifest with hashes of every per-user split row.
- All histories, profiles, model parameters and features use events strictly before the stage cutoff. Temporal leakage is asserted; validation and final-test items are checked against consumed history.

### 4.2 Candidate consistency and relevance

- Shared-pool models receive the **identical sorted candidate list per user**: eligible catalog items after experience hard constraints, negative exclusions and positively consumed `recent_items` (matching the product repetition policy). All shared-pool models are scored on that same set and ranking is deterministic by `(-score, item_id)`.
- `engine_full_pipeline` is evaluated separately with the engine's real two-stage retrieval (top 50) and default rerank; its candidate pool differs by design and is reported separately.
- Relevance is binary: 1.0 for an item in the stage's held-out positive events, 0 otherwise. No graded or latent scores are used.
- Features available to learned baselines are point-in-time catalog/profile signals only: profile embedding cosine, category/tag affinity, popularity, quality, freshness, catalog CTR score, item-item co-occurrence cosine and SVD factors. GBDT and MMoE are fit only on history before the stage cutoff.

### 4.3 Models and fixed hyperparameters

Shared-pool models: `popularity`, `cosine`, `item_item`, `matrix_factorization` (truncated SVD rank 8), `two_tower` (`TwoTowerRetriever` emb_dim 16, 8 epochs, 4 negatives, lr 0.05, logq 0.5), `hybrid` (0.40 cosine + 0.25 item-item + 0.20 popularity + 0.15 MF after per-user min-max), `gbdt` (30 NumPy logistic trees, depth 2, lr 0.1, l2 1.0, 8 features), `mmoe` (`TwoTowerMMoERanker`, 3 experts, emb_dim 16, 4 epochs, max 4000 samples), `engine_rank` (default objective weights, available-signal renormalization) and `engine_rank_relevance` (engine relevance objective only). Full pipeline: `engine_full_pipeline`. None of these baselines were tuned on validation.

Calibration: ECE (10 equal-width bins), Brier and log loss over all candidate rows. GBDT/MMoE temperatures are fit on validation predictions only and applied to final-test logits; `engine_catalog_ctr` reports catalog CTR scores as probabilities (not a ranking model).

### 4.4 Final-test lock

- `run_canonical_eval.py` defaults to validation only; `final_test` is `LOCKED`.
- `--evaluate-final-test` writes a final-test artifact for the selected output path. Existing output containing `final_test_evaluated: true` is refused; an existing manifest that differs in config, hashes or evaluation code hashes raises `ManifestMismatchError`; the manifest is never overwritten.
- **Observed lock limit (independent audit):** the overwrite check is per output file. A second final-test run to a different `--json-out` using the same unchanged manifest succeeds. The claim here is therefore one recorded run on clean commit `9bcd2b1` and manifest-hash/no-overwrite discipline for that output, not a global consumption lock. A persistent manifest ledger or external lock is required to refuse all later final evaluations.
- The final-test manifest was committed before unlocking (`9bcd2b1`); the single run wrote to `/tmp` on a clean tree (`git_dirty: false`), then the artifact was copied into the repository. No hyperparameter or default change followed the final-test run.
- This is file-based discipline, not an external immutable ledger.

### 4.5 Verification checks

For both stages in the final artifact:

- `temporal_leakage_violations_total: 0`, `truth_items_missing_from_candidates: 0`, `all_seeds_no_leakage: true`.
- `candidate_sets_identical_for_all_shared_models: true`; shared candidate sets average 117 items/user. This flag is asserted because one candidate list is constructed and passed to every shared-pool model, not an independent per-model recomputation; full pipeline uses its own retrieval pool.
- `repetition_violations_total: 0`; engine full-pipeline retrieval recall@50 is 0.8267 (validation) and 0.8578 (final test); candidate coverage 1.0.
- Temporal split checks, identity checks, manifest mismatch, final-test overwrite refusal and candidate hashes are covered by `tests/test_canonical_eval.py`.

## 5. Canonical results (5 seeds)

All deltas are paired bootstrap 95% intervals over 300 aligned user-seed rows (2000 resamples, seed 20261224). The bootstrap treats those 300 user-seed rows as independent and does not model seed clustering (five seeds share generator structure); `Std seeds` reports per-seed dispersion separately. Seed-clustered or hierarchical intervals are a next-pass requirement. Validation uses one relevant item per user; final test uses the untouched multi-item holdout. NDCG@10 values are full-truth IDCG.

### 5.1 Validation

| Model | NDCG@10 | Std seeds | Recall@10 | AUC | Coverage | Long-tail | Delta vs cosine [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `popularity` | 0.0339 | 0.0169 | 0.0667 | 0.5096 | 0.098 | 0.000 | -0.0913 [-0.1232, -0.0589] |
| `cosine` | 0.1251 | 0.0244 | 0.2600 | 0.7371 | 0.945 | 0.526 | reference |
| `item_item` | 0.1101 | 0.0358 | 0.2200 | 0.5714 | 0.798 | 0.496 | -0.0150 [-0.0502, +0.0227] |
| `matrix_factorization` | 0.0973 | 0.0129 | 0.2067 | 0.5868 | 0.613 | 0.505 | -0.0278 [-0.0631, +0.0083] |
| `two_tower` | 0.0601 | 0.0227 | 0.1300 | 0.5487 | 0.995 | 0.506 | -0.0650 [-0.0976, -0.0315] |
| `hybrid` | 0.1400 | 0.0406 | 0.2833 | 0.7496 | 0.940 | 0.442 | +0.0149 [-0.0170, +0.0474] |
| `gbdt` | 0.1421 | 0.0397 | 0.2967 | 0.7797 | 0.928 | 0.516 | +0.0169 [-0.0166, +0.0527] |
| `mmoe` | 0.0460 | 0.0248 | 0.0900 | 0.5152 | 0.110 | 0.441 | -0.0792 [-0.1087, -0.0462] |
| `engine_rank` | **0.1702** | 0.0375 | 0.3767 | 0.7863 | 0.818 | 0.491 | **+0.0450 [+0.0129, +0.0782]** |
| `engine_rank_relevance` | 0.1410 | 0.0296 | 0.3467 | 0.7994 | 0.962 | 0.508 | +0.0159 [-0.0048, +0.0379] |
| `engine_full_pipeline` | 0.1694 | 0.0390 | 0.3633 | — | 0.778 | 0.469 | **+0.0442 [+0.0092, +0.0800]** |

`engine_rank` vs `engine_full_pipeline`: +0.0008 [-0.0108, +0.0130] (tied); `engine_rank` vs popularity: +0.1363 [+0.1061, +0.1678]; `engine_rank` vs `engine_rank_relevance`: +0.0292 [+0.0038, +0.0541] (default higher on the single-item validation stage).

Calibration (validation): GBDT raw ECE 0.0084 / Brier 0.0099 / log loss 0.0544; fitted temperature mean 1.2680. MMoE raw ECE 0.4843 / Brier 0.2430 / log loss 0.6792; fitted temperature hit the 0.05 lower clamp on all seeds. Catalog CTR raw ECE 0.6008 / Brier 0.3814 / log loss 0.9801. Cold start: engine full-pipeline NDCG@10 0.0318 vs popularity 0.0337 (slightly below popularity). Latency P50 19.89 ms / P95 29.56 ms / P99 34.63 ms in the embedded validation stage of the final artifact (mean of per-seed percentiles). The standalone `canonical_eval_validation.json` run reports P50 20.02 ms / P95 28.13 ms / P99 32.32 ms; difference is host-load variance between reruns.

### 5.2 Final test (one recorded run)

| Model | NDCG@10 | Std seeds | Recall@10 | AUC | Coverage | Long-tail | Delta vs cosine [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `popularity` | 0.0408 | 0.0102 | 0.0694 | 0.4987 | 0.100 | 0.000 | -0.1470 [-0.1741, -0.1212] |
| `cosine` | 0.1879 | 0.0282 | 0.3117 | 0.7564 | 0.932 | 0.519 | reference |
| `item_item` | 0.1691 | 0.0250 | 0.2467 | 0.6223 | 0.888 | 0.508 | -0.0187 [-0.0513, +0.0131] |
| `matrix_factorization` | 0.1551 | 0.0219 | 0.2483 | 0.6443 | 0.682 | 0.500 | -0.0327 [-0.0638, -0.0022] |
| `two_tower` | 0.0532 | 0.0135 | 0.0897 | 0.5041 | 0.990 | 0.499 | -0.1346 [-0.1615, -0.1069] |
| `hybrid` | 0.1955 | 0.0340 | 0.3028 | 0.7731 | 0.892 | 0.465 | +0.0077 [-0.0203, +0.0355] |
| `gbdt` | 0.1778 | 0.0291 | 0.2700 | 0.8004 | 0.942 | 0.527 | -0.0101 [-0.0410, +0.0195] |
| `mmoe` | 0.0465 | 0.0092 | 0.0800 | 0.4942 | 0.118 | 0.534 | -0.1414 [-0.1676, -0.1178] |
| `engine_rank` | **0.2081** | 0.0322 | 0.3411 | 0.8033 | 0.798 | 0.498 | +0.0202 [-0.0048, +0.0452] |
| `engine_rank_relevance` | **0.2309** | 0.0227 | 0.3969 | 0.8208 | 0.948 | 0.513 | **+0.0431 [+0.0236, +0.0636]** |
| `engine_full_pipeline` | 0.1975 | 0.0408 | 0.3228 | — | 0.782 | 0.481 | +0.0097 [-0.0156, +0.0360] |

Final-test key comparisons:

- `engine_rank` vs popularity: +0.1673 [+0.1418, +0.1942]; vs cosine: +0.0202 [-0.0048, +0.0452] (interval includes zero); vs full pipeline: +0.0105 [+0.0019, +0.0192].
- `engine_rank_relevance` vs `engine_rank`: **+0.0229 [+0.0025, +0.0427]**; vs cosine: +0.0431 [+0.0236, +0.0636]; vs full pipeline: +0.0334 [+0.0101, +0.0558].
- `engine_full_pipeline` vs cosine: +0.0097 [-0.0156, +0.0360]; GBDT vs cosine: -0.0101 [-0.0410, +0.0195].

Final-test calibration: GBDT calibrated ECE 0.0163 (raw 0.0220), Brier 0.0232, log loss 0.1117 using validation temperature 1.2680; MMoE raw ECE 0.4787 → calibrated 0.4918 (worse; temperature clamped at 0.05); catalog CTR ECE 0.5872. Cold start: engine 0.0540 vs popularity 0.0404. Latency P50 21.69 ms / P95 29.94 ms / P99 43.93 ms (mean of per-seed percentiles; single-process CPU VM). Engine funnel: source candidates 136.88, deduped 83.63, ranked 50, after repetition 79.78, slate 10.

## 6. Controlled experiments and decisions

`research/autoresearch/` uses a separate protected evaluation harness, fixed seeds, fixed budgets (8 variants + relevance-weight sensitivity), one hypothesis per variant, paired bootstrap decisions and append-only `results.tsv`. Exp-004 (corrected metric, per-user temporal 25% holdout, full pipeline):

| Variant | NDCG@10 | Cosine | Delta vs default [95% CI] | Decision (harness rule) |
| :--- | ---: | ---: | :--- | :--- |
| `default_multi_objective` | 0.1917 | 0.1329 | reference; recall@10 0.3383; pool recall@50 0.8667 | reference |
| `legacy_weight_dilution` | 0.1829 | 0.1329 | -0.0088 [-0.0179, +0.0006] | discard |
| `no_repetition_suppression` | 0.1390 | 0.1329 | -0.0527 [-0.0637, -0.0425] | discard |
| `relevance_only` | 0.2218 | 0.1329 | +0.0301 [+0.0047, +0.0551] | keep diagnostic |
| `relevance_no_rerank` | 0.2248 | 0.1329 | +0.0331 [+0.0078, +0.0590] | keep diagnostic |
| `relevance_full_pool` | 0.2218 | 0.1329 | +0.0301 [+0.0053, +0.0543] | keep diagnostic |
| `pure_cosine_scorer` | 0.1883 | 0.1329 | -0.0034 [-0.0337, +0.0223] | discard |
| `affinity_only_scorer` (3 seeds) | 0.1995 | 0.1313 | +0.0275 [-0.0104, +0.0646] | discard |

Runtime: 134.7 s total; `engine.evaluate` parity with the harness is exact (max absolute difference 0.00e+00) for default and relevance-only. Weight sensitivity in exp-004 was monotonic in relevance weight (0.10 → 0.1153; 0.50 → 0.1908; 1.00 → 0.2091).

**Decision and unresolved conflict:**

- No default production model or weight change was made. The validation stage selected `engine_rank` (point estimate best; significantly above cosine) while the locked final test showed `engine_rank_relevance` significantly above `engine_rank` on the multi-item test labels, and exp-004 also favors relevance-only under per-user holdout. Canonical validation (one relevant item per user) favored default weights.
- This is an unresolved interaction between split/label cardinality and objective weights, not a safe basis for post-hoc tuning. Changing weights now would optimize against the final test. The next experiment must pre-register relevance weight vs multi-item labels on a **new** prospective validation split with a new untouched final test.
- Repetition suppression remains enabled: disabling it reduced harness NDCG by -0.0527 with a negative interval.
- Two-tower, MMoE and GBDT baselines were left untuned and moderately sized; they are comparison baselines on this small synthetic task, not claimed state-of-the-art results. MMoE calibration and cold-start performance are weak, and catalog CTR scores are not calibrated propensities.

## 7. Limitations and next acceptance criteria

- Synthetic latent-category data only; no real-customer relevance or business lift. Observed outcomes are not incremental outcomes.
- Validation has one relevant item per user, while final test has 1–4; this limits the validation stage's ability to rank models for multi-item slates.
- Global early cutoffs mean generator negative/skip events occur after the cutoffs and are absent from training history; early temporal cutoffs are a deliberate no-leakage choice.
- Shared-pool models exclude positively consumed recent items to match the product policy; full pipeline is reported separately because its retrieval pool differs.
- Final-test locking is manifest-hash plus no-overwrite discipline, not an external immutable ledger.
- Final-test lock bypass: the no-overwrite guard is per output path; a rerun with another `--json-out` and the same manifest is not refused. The recorded artifact remains the single run reported here, but technical enforcement needs an external manifest ledger/lock.
- Statistical uncertainty: bootstrap intervals pool user-seed rows and ignore seed clustering; five seeds are not five independent catalogs of users. Report seed-clustered/hierarchical intervals next.
- Candidate-consistency flag is asserted by shared construction; script is a large single module using private engine internals, so it was not refactored after the manifest lock.
- Research harness was developed on the delivery branch; no separate research branch/worktree was created.
- Next: add a persistent final-test consumption ledger and test that a second run to a new output path fails; report seed-clustered intervals; pre-register and run the objective-weight experiment on a new prospective validation set; evaluate on a real/public dataset with tenant-approved relevance; add latency/load SLO evidence on fixed hardware; re-run final acceptance on a browser runner with Chromium libraries.
