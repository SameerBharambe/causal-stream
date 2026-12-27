# Competitive Benchmark Report

Generated at 2026-12-24T07:23:01Z by `research/benchmarks/build_reports.py` from frozen artifacts.

## Claim boundary

This report does **not** show that CausalStream beats competitors, FAANG systems, top labs or any published record. No published number was reproduced on a shared protocol, and no third party has reproduced these runs. The evidence below is category A only in the narrow sense of direct head-to-head runs against open-source baselines implemented in this repository under an identical protocol. Published leaderboard entries are category B/E context only and are not compared numerically in this report.

### Evidence categories

| Category | Meaning | Where it appears |
|---|---|---|
| A | Direct head-to-head on identical real-data protocol, run locally, with frozen manifests | This report; final-test artifacts |
| B | Published or leaderboard evidence from other systems | `INDUSTRY_BENCHMARK_POSITIONING.md` as context only, never as a direct comparison |
| C | Single-system real-data descriptive evidence | CTR calibration, OPE diagnostics, full-pipeline latency/funnel |
| D | Synthetic or controlled evidence (tests, failure injection, simulations) | Kept in existing synthetic benchmark docs and tests; not mixed into real-data tables |
| E | Unverified or external claims not checked locally | Explicitly marked as unverified; not used for conclusions |

## Baselines used (all open source, implemented in this repository)

- Ranking: `popularity`, `time_popularity` (half-life decayed), `item_knn` (cosine item-item KNN on binary feedback), `bpr_mf` (BPR matrix factorization), `sasrec` (compact SASRec-style causal self-attention, reference baseline), `two_tower` (CausalStream `TwoTowerRetriever`), and two CausalStream engine variants (`cs_engine_default` multi-objective and `cs_engine_relevance` relevance-only) applied to shared candidate lists.
- CausalStream full pipeline (`cs_full_pipeline`): real `RecommendationEngine.recommend` retrieval -> funnel -> slate on a small user subcohort; candidate pool comes from real retrieval (top 50), so it is a different scope from the shared sampled-candidate tables.
- CTR: `base_rate`, `numeric_logreg`, `wide_logreg_hashed` (hashed categoricals + numeric), `deep_hashed_mlp`; temperature scaling fit on validation only.
- OPE: IPS, SNIPS, DR, DRos (shrinkage 10), Switch-DR (threshold 10), direct method (DM) on real logged propensities from the Open Bandit Dataset.
- Transfer: target-category `target_popularity` (in-domain reference that uses target train data), source-trained `transfer_content_cosine`, source-trained `transfer_ridge_quality`, and CausalStream engine zero-shot variants on a joint source+target catalog.

## Final-test results by dataset

### HetRec 2011 Last.fm 2K

- Protocol: `lastfm2k-group-holdout-full-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 1, key `9f0da9523c27...`)
- Artifact: `research/experiments/lastfm2k-final-20261224/final.json`; runtime: 307.6 s; seeds: 7, 13, 42
- Dataset summary: `{"n_interactions": 92834, "n_items": 17632, "n_users": 1892}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `cs_engine_relevance` | 0.6909 | [0.6873, 0.6931] | 0.6873 | shared_sampled_candidates |
| `cs_engine_default` | 0.6840 | [0.6760, 0.6886] | 0.6760 | shared_sampled_candidates |
| `item_knn` | 0.1483 | [0.1296, 0.1609] | 0.1546 | full_catalog |
| `bpr_mf` | 0.1280 | [0.1143, 0.1352] | 0.1347 | full_catalog |
| `popularity` | 0.0444 | [0.0376, 0.0493] | 0.0376 | full_catalog |
| `two_tower` | 0.0003 | [0.0001, 0.0006] | 0.0004 | full_catalog |

Sampled-candidate baselines (same candidate lists as the engine rows):

| Baseline (sampled) | Mean NDCG@10 across seeds |
|---|---|
| `item_knn_sampled` | 0.7408 |
| `bpr_mf_sampled` | 0.7091 |
| `popularity_sampled` | 0.5517 |
| `two_tower_sampled` | 0.0712 |

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity_full` | 0.0971 | [0.0905, 0.1039] | 0.0010 | - |
| `cs_engine_relevance_vs_best_sampled_baseline` | -0.0427 | [-0.0492, -0.0366] | 0.0010 | item_knn_sampled |
| `cs_engine_relevance_vs_cs_engine_default_sampled` | 0.0112 | [0.0075, 0.0153] | 0.0010 | - |
| `item_knn_vs_bpr_mf_full` | 0.0199 | [0.0138, 0.0259] | 0.0010 | - |
| `item_knn_vs_popularity_full` | 0.1170 | [0.1101, 0.1237] | 0.0010 | - |
| `two_tower_vs_popularity_full` | -0.0372 | [-0.0413, -0.0331] | 0.0010 | - |

Limitations recorded with this artifact:

- No timestamps in user_artists.dat; split is grouped random per-user, not temporal.
- Listening counts are implicit positive feedback; no exposures or negatives were observed.
- CausalStream engine rankers are scored on a shared sampled candidate subset (all test positives + 99 negatives) because full-catalog pure-Python scoring exceeds the local time budget.
- Three seeds isolate split/model randomness only; seed-level inference with 3 seeds is exploratory.
- Published baselines from the HetRec 2011 papers use different splits and metrics; values here are not directly comparable to those papers.
- License: HetRec 2011 dataset usage terms apply; research use only, not for commercial claims without permission.

### MovieLens 32M

- Protocol: `movielens32m-per-user-temporal-cohort-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 10, key `b933f31550d0...`)
- Artifact: `research/experiments/movielens32m-final-20261224/final.json`; runtime: 797.7 s; seeds: 7, 13, 42
- Dataset summary: `{"cohort_seed": 7, "evaluable_users": 200669, "evaluation_cohort_users": 600, "n_interactions": 32000204, "n_items": 87585, "n_users": 200948, "train_val_test_rows": {"test": 3226375, "train": 25694060, "validation": 3079769}}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `item_knn` | 0.9212 | [0.9132, 0.9287] | 0.9214 | shared_sampled_candidates |
| `popularity` | 0.8875 | [0.8802, 0.8942] | 0.8870 | shared_sampled_candidates |
| `bpr_mf` | 0.8864 | [0.8785, 0.8937] | 0.8892 | shared_sampled_candidates |
| `time_popularity` | 0.8376 | [0.8282, 0.8474] | 0.8348 | shared_sampled_candidates |
| `cs_engine_default` | 0.5906 | [0.5784, 0.6032] | 0.5913 | shared_sampled_candidates |
| `cs_engine_relevance` | 0.3419 | [0.3295, 0.3539] | 0.3389 | shared_sampled_candidates |

- CausalStream full pipeline (seed 7, 50 users, independent retrieval pool; not comparable to shared-candidate rows): NDCG@10 0.0222, retrieval hit rate@50 0.0435, latency p50 942.6 ms / p95 1079.0 ms, repetition violations 149. First 50 cohort users; candidate pool from real engine retrieval (top 50), not the shared sampled set.

- Cold-start auxiliary check (seed 7; one anonymous engine slate vs the popularity top-10 slate, both scored against the cohort's held-out truth): engine NDCG@10 0.0225, popularity-slate NDCG@10 0.0268.

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity` | 0.0022 | [-0.0024, 0.0068] | 0.3328 | - |
| `cs_engine_default_vs_popularity` | -0.2956 | [-0.3177, -0.2734] | 0.0010 | - |
| `cs_engine_relevance_vs_best_baseline` | -0.5825 | [-0.6044, -0.5592] | 0.0010 | item_knn |
| `cs_engine_relevance_vs_cs_engine_default` | -0.2524 | [-0.2661, -0.2392] | 0.0010 | - |
| `cs_engine_relevance_vs_popularity` | -0.5481 | [-0.5709, -0.5258] | 0.0010 | - |
| `item_knn_vs_popularity` | 0.0344 | [0.0218, 0.0464] | 0.0010 | - |
| `time_popularity_vs_popularity` | -0.0522 | [-0.0634, -0.0404] | 0.0010 | - |

Limitations recorded with this artifact:

- Sampled candidate evaluation (all held-out positives + 99 negatives) instead of full 87,585-item ranking; full-catalog scoring across 600 users x 6 models x 3 seeds exceeded the local CPU budget.
- Evaluation cohort is 600 of 200,948 users (uniform sample, seed 7); model fitting uses all training-band interactions from all users. Results describe the cohort, not the complete population, and are not comparable to full-catalog leave-one-out papers.
- Per-user temporal cutoffs differ by user; strict timestamp bands prevent item overlap and future leakage within each user, but there is no single global cutoff.
- Implicit positive = any rating; rating value is used only for item quality, not as graded relevance.
- MovieLens usage terms forbid commercial or revenue-bearing use without GroupLens permission; these results are research-only and must not be used as commercial marketing claims.
- Three seeds isolate candidate sampling and BPR initialization; seed-level inference with 3 seeds is exploratory.

### KuaiRec v2.0

- Protocol: `kuairec-v2-big-temporal-cohort-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 8, key `6bd284b24bbc...`)
- Artifact: `research/experiments/kuairec-v2-final-20261224/final.json`; runtime: 313.3 s; seeds: 7, 13, 42
- Dataset summary: `{"cohort_seed": 7, "cutoffs": {"cut1": 1598650255.457, "cut2": 1598870571.464}, "evaluable_users": 5962, "evaluation_cohort_users": 600, "n_items": 10728, "n_users": 7176, "train_val_test_rows": {"test": 1253082, "train": 10024644, "validation": 1253080}, "watch_ratio_binary_threshold": 2.0}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `cs_engine_relevance` | 0.1740 | [0.1657, 0.1823] | 0.1759 | shared_sampled_candidates |
| `cs_engine_default` | 0.1259 | [0.1175, 0.1342] | 0.1266 | shared_sampled_candidates |
| `time_popularity` | 0.1006 | [0.0935, 0.1084] | 0.1004 | shared_sampled_candidates |
| `sasrec` | 0.0810 | [0.0592, 0.1129] | 0.1127 | shared_sampled_candidates |
| `two_tower` | 0.0644 | [0.0596, 0.0691] | 0.0637 | shared_sampled_candidates |
| `bpr_mf` | 0.0525 | [0.0472, 0.0581] | 0.0507 | shared_sampled_candidates |
| `item_knn` | 0.0423 | [0.0382, 0.0468] | 0.0419 | shared_sampled_candidates |
| `popularity` | 0.0398 | [0.0355, 0.0446] | 0.0387 | shared_sampled_candidates |

Full-catalog secondary scope (seed 7):

| Model | NDCG@10 | Recall@10 | Recall@50 |
|---|---|---|---|
| `time_popularity` | 0.0044 | 0.0025 | 0.0087 |
| `two_tower` | 0.0012 | 0.0006 | 0.0053 |
| `bpr_mf` | 0.0009 | 0.0003 | 0.0013 |
| `item_knn` | 0.0000 | 0.0000 | 0.0007 |
| `popularity` | 0.0000 | 0.0000 | 0.0008 |

- CausalStream full pipeline (seed 7, 50 users, independent retrieval pool; not comparable to shared-candidate rows): NDCG@10 0.0000, retrieval hit rate@50 0.0033, latency p50 137.0 ms / p95 214.8 ms, repetition violations 276. First 50 cohort users; candidate pool from real engine retrieval (top 50), not the shared sampled set.

Small-matrix dense-exposure diagnostic (seed 7, 109 users, 3327 videos; not a temporal holdout):

| Model | NDCG@10 | Graded NDCG@10 | Recall@10 | Recall@50 |
|---|---|---|---|---|
| `item_knn` | 0.0988 | 0.0576 | 0.0058 | 0.0202 |
| `bpr_mf` | 0.0921 | 0.0519 | 0.0044 | 0.0185 |
| `two_tower` | 0.0691 | 0.0412 | 0.0042 | 0.0163 |
| `time_popularity` | 0.0606 | 0.0388 | 0.0032 | 0.0159 |
| `popularity` | 0.0413 | 0.0247 | 0.0019 | 0.0152 |
- Mean big-train positives already seen per user in the small matrix: 0.0000.

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity` | 0.0121 | [0.0057, 0.0183] | 0.0010 | - |
| `cs_engine_default_vs_popularity` | 0.0880 | [0.0763, 0.1006] | 0.0010 | - |
| `cs_engine_relevance_vs_best_baseline` | 0.0631 | [0.0471, 0.0792] | 0.0010 | sasrec |
| `cs_engine_relevance_vs_cs_engine_default` | 0.0492 | [0.0354, 0.0627] | 0.0010 | - |
| `cs_engine_relevance_vs_popularity` | 0.1372 | [0.1244, 0.1517] | 0.0010 | - |
| `item_knn_vs_popularity` | 0.0032 | [-0.0002, 0.0068] | 0.0680 | - |
| `sasrec_vs_popularity` | 0.0740 | [0.0620, 0.0857] | 0.0010 | - |
| `time_popularity_vs_popularity` | 0.0617 | [0.0539, 0.0697] | 0.0010 | - |
| `two_tower_vs_popularity` | 0.0250 | [0.0160, 0.0347] | 0.0010 | - |

Limitations recorded with this artifact:

- Evaluation cohort is 600 users (seed 7) of 7,176; model fitting uses only those users' train-band interactions (documented cohort restriction).
- Primary comparisons use shared sampled candidates (all unseen positives + 199 negatives); full-catalog NDCG is reported only for popularity, time_popularity, item_knn, bpr_mf and two_tower.
- SASRec and two-tower baselines are compact reference implementations, not tuned reproductions of the original papers.
- KuaRec big matrix exposure is natural, open-platform logged exposure rather than randomized; metrics describe ranking on logged test-band positives and are not unbiased estimates of online uplift.
- The small-matrix dense diagnostic is an exposure-shift check, not a strict temporal holdout; engine rankers and SASRec were excluded from it.
- Binary relevance uses watch_ratio>=2; graded NDCG uses min(watch_ratio,5)/5 on the sampled scope only.
- KuaiRec license: repository LICENSE is CC BY-SA 4.0 while the Zenodo record lists CC BY 4.0; treated conservatively as CC BY-SA 4.0 with attribution.

### Amazon Reviews 2023 - Subscription_Boxes

- Protocol: `amazon-2023-category-loo-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 4, key `467a9aaf5920...`)
- Artifact: `research/experiments/amazon-subscription-boxes-2023-final-20261224/final.json`; runtime: 206.5 s; seeds: 7, 13, 42
- Dataset summary: `{"cohort_max_users": 400, "cohort_seed": 7, "duplicate_user_item_rows_removed": 263, "eligible_users_total": 85, "items_kept": 305, "raw_interactions": 16216, "unique_user_item_pairs": 15953, "users_kept": 85}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `item_knn` | 0.2746 | [0.2288, 0.3209] | 0.2876 | shared_sampled_candidates |
| `bpr_mf` | 0.2286 | [0.1863, 0.2728] | 0.2392 | shared_sampled_candidates |
| `popularity` | 0.1898 | [0.1524, 0.2279] | 0.1821 | shared_sampled_candidates |
| `cs_engine_default` | 0.1755 | [0.1429, 0.2115] | 0.1758 | shared_sampled_candidates |
| `time_popularity` | 0.1254 | [0.0953, 0.1589] | 0.1299 | shared_sampled_candidates |
| `cs_engine_relevance` | 0.1215 | [0.0962, 0.1486] | 0.1204 | shared_sampled_candidates |
| `sasrec` | 0.0491 | [0.0298, 0.0688] | 0.0542 | shared_sampled_candidates |
| `two_tower` | 0.0432 | [0.0207, 0.0711] | 0.0659 | shared_sampled_candidates |

- CausalStream full pipeline (seed 7, 85 users, independent retrieval pool; not comparable to shared-candidate rows): NDCG@10 0.0749, retrieval hit rate@50 0.4706, latency p50 22.1 ms / p95 53.6 ms, repetition violations 0. Subcohort of the first 150 users; candidate pool from real engine retrieval (top 50), not the shared sampled set.

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity` | 0.0571 | [-0.0095, 0.1314] | 0.0880 | - |
| `cs_engine_default_vs_popularity` | -0.0064 | [-0.0774, 0.0655] | 0.8856 | - |
| `cs_engine_relevance_vs_best_baseline` | -0.1672 | [-0.2604, -0.0814] | 0.0010 | item_knn |
| `cs_engine_relevance_vs_cs_engine_default` | -0.0553 | [-0.1087, -0.0060] | 0.0250 | - |
| `cs_engine_relevance_vs_popularity` | -0.0617 | [-0.1372, 0.0119] | 0.0970 | - |
| `item_knn_vs_popularity` | 0.1055 | [0.0422, 0.1731] | 0.0010 | - |
| `sasrec_vs_popularity` | -0.1280 | [-0.1884, -0.0664] | 0.0010 | - |
| `time_popularity_vs_popularity` | -0.0522 | [-0.1274, 0.0241] | 0.1819 | - |
| `two_tower_vs_popularity` | -0.1162 | [-0.1899, -0.0467] | 0.0020 | - |

Limitations recorded with this artifact:

- Amazon Reviews 2023 category files contain review events only; exposures, impressions and negative feedback are not observed.
- Per-user leave-one-out is a sequential next-item protocol, not a causal or unbiased policy evaluation.
- Item filter keeps items with >=5 training-pool interactions; results do not describe the full long-tail catalog.
- Small acquired categories have sparse users; Subscription_Boxes has very few eligible users and wide uncertainty.
- Category-specific numbers are not directly comparable to published Amazon benchmark results that use different categories, 5-core filtering and full-catalog ranking.
- License: Amazon Reviews 2023 research terms; results are not for commercial advertising claims without permission.
- Three seeds isolate candidate sampling and model initialization; seed-level inference with 3 seeds is exploratory.

### Amazon Reviews 2023 - Gift_Cards

- Protocol: `amazon-2023-category-loo-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 5, key `4770671dd3d0...`)
- Artifact: `research/experiments/amazon-gift-cards-2023-final-20261224/final.json`; runtime: 84.0 s; seeds: 7, 13, 42
- Dataset summary: `{"cohort_max_users": 400, "cohort_seed": 7, "duplicate_user_item_rows_removed": 2524, "eligible_users_total": 3046, "items_kept": 685, "raw_interactions": 152410, "unique_user_item_pairs": 149886, "users_kept": 400}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `popularity` | 0.5469 | [0.5274, 0.5671] | 0.5477 | shared_sampled_candidates |
| `item_knn` | 0.4429 | [0.4231, 0.4632] | 0.4386 | shared_sampled_candidates |
| `time_popularity` | 0.4345 | [0.4121, 0.4566] | 0.4330 | shared_sampled_candidates |
| `bpr_mf` | 0.4055 | [0.3830, 0.4252] | 0.4166 | shared_sampled_candidates |
| `cs_engine_default` | 0.4017 | [0.3795, 0.4248] | 0.4030 | shared_sampled_candidates |
| `cs_engine_relevance` | 0.2571 | [0.2378, 0.2779] | 0.2624 | shared_sampled_candidates |
| `sasrec` | 0.0957 | [0.0596, 0.1486] | 0.1496 | shared_sampled_candidates |
| `two_tower` | 0.0492 | [0.0405, 0.0583] | 0.0469 | shared_sampled_candidates |

- CausalStream full pipeline (seed 7, 150 users, independent retrieval pool; not comparable to shared-candidate rows): NDCG@10 0.2374, retrieval hit rate@50 0.5800, latency p50 34.4 ms / p95 42.0 ms, repetition violations 0. Subcohort of the first 150 users; candidate pool from real engine retrieval (top 50), not the shared sampled set.

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity` | -0.1312 | [-0.1669, -0.0955] | 0.0010 | - |
| `cs_engine_default_vs_popularity` | -0.1448 | [-0.1821, -0.1083] | 0.0010 | - |
| `cs_engine_relevance_vs_best_baseline` | -0.2853 | [-0.3306, -0.2378] | 0.0010 | popularity |
| `cs_engine_relevance_vs_cs_engine_default` | -0.1406 | [-0.1713, -0.1110] | 0.0010 | - |
| `cs_engine_relevance_vs_popularity` | -0.2853 | [-0.3306, -0.2378] | 0.0010 | - |
| `item_knn_vs_popularity` | -0.1091 | [-0.1419, -0.0772] | 0.0010 | - |
| `sasrec_vs_popularity` | -0.3981 | [-0.4410, -0.3539] | 0.0010 | - |
| `time_popularity_vs_popularity` | -0.1147 | [-0.1422, -0.0870] | 0.0010 | - |
| `two_tower_vs_popularity` | -0.5009 | [-0.5397, -0.4600] | 0.0010 | - |

Limitations recorded with this artifact:

- Amazon Reviews 2023 category files contain review events only; exposures, impressions and negative feedback are not observed.
- Per-user leave-one-out is a sequential next-item protocol, not a causal or unbiased policy evaluation.
- Item filter keeps items with >=5 training-pool interactions; results do not describe the full long-tail catalog.
- Small acquired categories have sparse users; Subscription_Boxes has very few eligible users and wide uncertainty.
- Category-specific numbers are not directly comparable to published Amazon benchmark results that use different categories, 5-core filtering and full-catalog ranking.
- License: Amazon Reviews 2023 research terms; results are not for commercial advertising claims without permission.
- Three seeds isolate candidate sampling and model initialization; seed-level inference with 3 seeds is exploratory.

### Amazon Reviews 2023 - Magazine_Subscriptions

- Protocol: `amazon-2023-category-loo-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 6, key `4cccf249c0e3...`)
- Artifact: `research/experiments/amazon-magazine-subscriptions-2023-final-20261224/final.json`; runtime: 142.3 s; seeds: 7, 13, 42
- Dataset summary: `{"cohort_max_users": 400, "cohort_seed": 7, "duplicate_user_item_rows_removed": 575, "eligible_users_total": 1795, "items_kept": 1537, "raw_interactions": 71497, "unique_user_item_pairs": 70922, "users_kept": 400}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `popularity` | 0.3667 | [0.3459, 0.3872] | 0.3664 | shared_sampled_candidates |
| `cs_engine_default` | 0.3163 | [0.2968, 0.3370] | 0.3167 | shared_sampled_candidates |
| `item_knn` | 0.3071 | [0.2858, 0.3267] | 0.3025 | shared_sampled_candidates |
| `bpr_mf` | 0.2999 | [0.2784, 0.3212] | 0.2936 | shared_sampled_candidates |
| `time_popularity` | 0.2763 | [0.2579, 0.2950] | 0.2795 | shared_sampled_candidates |
| `cs_engine_relevance` | 0.2080 | [0.1921, 0.2247] | 0.2078 | shared_sampled_candidates |
| `sasrec` | 0.0689 | [0.0571, 0.0806] | 0.0747 | shared_sampled_candidates |
| `two_tower` | 0.0501 | [0.0388, 0.0629] | 0.0419 | shared_sampled_candidates |

- CausalStream full pipeline (seed 7, 150 users, independent retrieval pool; not comparable to shared-candidate rows): NDCG@10 0.0563, retrieval hit rate@50 0.3933, latency p50 33.0 ms / p95 40.6 ms, repetition violations 0. Subcohort of the first 150 users; candidate pool from real engine retrieval (top 50), not the shared sampled set.

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity` | -0.0728 | [-0.1076, -0.0391] | 0.0010 | - |
| `cs_engine_default_vs_popularity` | -0.0497 | [-0.0790, -0.0222] | 0.0020 | - |
| `cs_engine_relevance_vs_best_baseline` | -0.1586 | [-0.1961, -0.1237] | 0.0010 | popularity |
| `cs_engine_relevance_vs_cs_engine_default` | -0.1089 | [-0.1356, -0.0824] | 0.0010 | - |
| `cs_engine_relevance_vs_popularity` | -0.1586 | [-0.1961, -0.1237] | 0.0010 | - |
| `item_knn_vs_popularity` | -0.0639 | [-0.0958, -0.0317] | 0.0020 | - |
| `sasrec_vs_popularity` | -0.2916 | [-0.3296, -0.2533] | 0.0010 | - |
| `time_popularity_vs_popularity` | -0.0869 | [-0.1168, -0.0579] | 0.0010 | - |
| `two_tower_vs_popularity` | -0.3244 | [-0.3641, -0.2833] | 0.0010 | - |

Limitations recorded with this artifact:

- Amazon Reviews 2023 category files contain review events only; exposures, impressions and negative feedback are not observed.
- Per-user leave-one-out is a sequential next-item protocol, not a causal or unbiased policy evaluation.
- Item filter keeps items with >=5 training-pool interactions; results do not describe the full long-tail catalog.
- Small acquired categories have sparse users; Subscription_Boxes has very few eligible users and wide uncertainty.
- Category-specific numbers are not directly comparable to published Amazon benchmark results that use different categories, 5-core filtering and full-catalog ranking.
- License: Amazon Reviews 2023 research terms; results are not for commercial advertising claims without permission.
- Three seeds isolate candidate sampling and model initialization; seed-level inference with 3 seeds is exploratory.

### Amazon Reviews 2023 - Digital_Music

- Protocol: `amazon-2023-category-loo-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 7, key `403c9c81a87f...`)
- Artifact: `research/experiments/amazon-digital-music-2023-final-20261224/final.json`; runtime: 410.6 s; seeds: 7, 13, 42
- Dataset summary: `{"cohort_max_users": 400, "cohort_seed": 7, "duplicate_user_item_rows_removed": 1671, "eligible_users_total": 445, "items_kept": 3390, "raw_interactions": 130434, "unique_user_item_pairs": 128763, "users_kept": 400}`

| Model | Mean NDCG@10 (seeds) | Hierarchical seed-bootstrap 95% CI | Seed-7 NDCG@10 | Evaluation scope |
|---|---|---|---|---|
| `bpr_mf` | 0.2533 | [0.2212, 0.2830] | 0.2649 | shared_sampled_candidates |
| `item_knn` | 0.2519 | [0.2303, 0.2745] | 0.2515 | shared_sampled_candidates |
| `cs_engine_default` | 0.2457 | [0.2266, 0.2651] | 0.2447 | shared_sampled_candidates |
| `cs_engine_relevance` | 0.1884 | [0.1706, 0.2047] | 0.1875 | shared_sampled_candidates |
| `popularity` | 0.1828 | [0.1666, 0.1990] | 0.1842 | shared_sampled_candidates |
| `time_popularity` | 0.1378 | [0.1243, 0.1513] | 0.1372 | shared_sampled_candidates |
| `sasrec` | 0.0573 | [0.0462, 0.0695] | 0.0618 | shared_sampled_candidates |
| `two_tower` | 0.0396 | [0.0282, 0.0512] | 0.0465 | shared_sampled_candidates |

- CausalStream full pipeline (seed 7, 150 users, independent retrieval pool; not comparable to shared-candidate rows): NDCG@10 0.0214, retrieval hit rate@50 0.1067, latency p50 50.4 ms / p95 125.6 ms, repetition violations 1. Subcohort of the first 150 users; candidate pool from real engine retrieval (top 50), not the shared sampled set.

| Comparison (seed 7, paired cluster bootstrap, 2000 resamples) | Delta NDCG@10 | 95% CI | Two-sided p | Baseline |
|---|---|---|---|---|
| `bpr_mf_vs_popularity` | 0.0807 | [0.0476, 0.1159] | 0.0010 | - |
| `cs_engine_default_vs_popularity` | 0.0606 | [0.0241, 0.0959] | 0.0040 | - |
| `cs_engine_relevance_vs_best_baseline` | -0.0774 | [-0.1261, -0.0315] | 0.0020 | bpr_mf |
| `cs_engine_relevance_vs_cs_engine_default` | -0.0572 | [-0.0802, -0.0352] | 0.0010 | - |
| `cs_engine_relevance_vs_popularity` | 0.0033 | [-0.0376, 0.0445] | 0.8896 | - |
| `item_knn_vs_popularity` | 0.0673 | [0.0308, 0.1037] | 0.0010 | - |
| `sasrec_vs_popularity` | -0.1224 | [-0.1567, -0.0896] | 0.0010 | - |
| `time_popularity_vs_popularity` | -0.0469 | [-0.0796, -0.0173] | 0.0020 | - |
| `two_tower_vs_popularity` | -0.1377 | [-0.1699, -0.1051] | 0.0010 | - |

Limitations recorded with this artifact:

- Amazon Reviews 2023 category files contain review events only; exposures, impressions and negative feedback are not observed.
- Per-user leave-one-out is a sequential next-item protocol, not a causal or unbiased policy evaluation.
- Item filter keeps items with >=5 training-pool interactions; results do not describe the full long-tail catalog.
- Small acquired categories have sparse users; Subscription_Boxes has very few eligible users and wide uncertainty.
- Category-specific numbers are not directly comparable to published Amazon benchmark results that use different categories, 5-core filtering and full-catalog ranking.
- License: Amazon Reviews 2023 research terms; results are not for commercial advertising claims without permission.
- Three seeds isolate candidate sampling and model initialization; seed-level inference with 3 seeds is exploratory.

### Cross-category zero-shot transfer (Amazon Reviews 2023)

- Protocol: `amazon-cross-category-zeroshot-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 2, key `8fc61ae8563f...`)
- Artifact: `research/experiments/amazon-cross-category-final-20261224/final.json`; runtime: 9.5 s; seeds: [7, 13, 42]
- Source: Digital_Music; targets: ['Gift_Cards', 'Magazine_Subscriptions']; not evaluated: {'Subscription_Boxes': {'shared_users_with_source_history_and_target_history': 1}}
- Transferable features: ['has_meta', 'avg_rating', 'log1p(rating_number)', 'log1p(price)', 'log1p(title_len)'] (source-category scaler only; no target labels or target distribution statistics).

#### Target: Gift_Cards (cohort 25 shared users; 1,137 target items; 25 shared eligible)

| Model | Mean NDCG@10 across seeds | Per-seed NDCG@10 |
|---|---|---|
| `target_popularity` | 0.7745 | 0.8102, 0.7713, 0.7420 |
| `cs_engine_default_zeroshot` | 0.2764 | 0.2861, 0.2900, 0.2531 |
| `transfer_ridge_quality` | 0.0859 | 0.0987, 0.0727, 0.0862 |
| `cs_engine_relevance_zeroshot` | 0.0836 | 0.0942, 0.0786, 0.0779 |
| `transfer_content_cosine` | 0.0351 | 0.0400, 0.0400, 0.0252 |

Seed-7 paired comparisons (user-cluster bootstrap, 2000 resamples):

| Comparison | Delta NDCG@10 | 95% CI | Two-sided p |
|---|---|---|---|
| `cs_engine_default_zeroshot_vs_target_popularity` | -0.5240 | [-0.6704, -0.3837] | 0.0010 |
| `cs_engine_relevance_vs_cs_engine_default` | -0.1919 | [-0.3069, -0.0853] | 0.0010 |
| `cs_engine_relevance_zeroshot_vs_target_popularity` | -0.7159 | [-0.8535, -0.5679] | 0.0010 |
| `transfer_content_cosine_vs_target_popularity` | -0.7702 | [-0.8997, -0.6369] | 0.0010 |
| `transfer_ridge_quality_vs_target_popularity` | -0.7114 | [-0.8166, -0.5991] | 0.0010 |

#### Target: Magazine_Subscriptions (cohort 66 shared users; 3,391 target items; 66 shared eligible)

| Model | Mean NDCG@10 across seeds | Per-seed NDCG@10 |
|---|---|---|
| `target_popularity` | 0.3213 | 0.3169, 0.3455, 0.3016 |
| `cs_engine_default_zeroshot` | 0.1150 | 0.1173, 0.1272, 0.1006 |
| `transfer_content_cosine` | 0.0599 | 0.0522, 0.0657, 0.0617 |
| `cs_engine_relevance_zeroshot` | 0.0479 | 0.0463, 0.0537, 0.0438 |
| `transfer_ridge_quality` | 0.0200 | 0.0170, 0.0226, 0.0205 |

Seed-7 paired comparisons (user-cluster bootstrap, 2000 resamples):

| Comparison | Delta NDCG@10 | 95% CI | Two-sided p |
|---|---|---|---|
| `cs_engine_default_zeroshot_vs_target_popularity` | -0.1996 | [-0.2785, -0.1235] | 0.0010 |
| `cs_engine_relevance_vs_cs_engine_default` | -0.0710 | [-0.1255, -0.0255] | 0.0010 |
| `cs_engine_relevance_zeroshot_vs_target_popularity` | -0.2706 | [-0.3571, -0.1851] | 0.0010 |
| `transfer_content_cosine_vs_target_popularity` | -0.2647 | [-0.3550, -0.1782] | 0.0010 |
| `transfer_ridge_quality_vs_target_popularity` | -0.2999 | [-0.3878, -0.2140] | 0.0010 |

Limitations:

- Subscription_Boxes is not evaluated for user-level transfer: only 1 shared eligible user exists (the category has 641 items and 199 shared users overall, but almost no cross-category history depth).
- Shared-user overlap is a pilot: 25 eligible users for Gift_Cards and 66 for Magazine_Subscriptions; paired bootstrap intervals are wide and the result is exploratory.
- Source users require >=2 unique-item pairs (source history excludes the latest source item) and target users require >=2; no item-support filter is applied because metadata content exists for every item in these target categories.
- Only four Amazon Reviews 2023 categories were acquired; transfer to other categories is untested.
- Source-category metadata is used to fit the content transfer model; target-category metadata features are used without target labels or target distribution statistics, but target item metadata is from the same snapshot.
- Target popularity is an in-domain baseline that uses target train data; it is not a transfer method and sets a strong reference.
- Users are anonymized reviewer IDs shared across categories; transfer cohorts are shared users only and not representative of cold users.
- Amazon Reviews 2023 does not state an explicit license in its README; treat as research terms only, with no commercial claims.
- Validation stage is a dry run on an 80-user subset and does not consume the final-test lock.

### Open Bandit Dataset (men campaign; real logged propensities)

- Protocol: `obd-men-offpolicy-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 3, key `aeeab93fcb2c...`)
- Artifact: `research/experiments/open-bandit-men-final-20261224/final.json`; runtime: 10.0 s
- Evaluation window: days [3, 4, 5, 6] of random/men; 258,892 rows (1,310 clicks; observed row-level CTR 0.506%); three positions per impression give about 86,297 impressions, grouped into 74,476 unique-timestamp clusters for the cluster bootstrap (timestamps repeat across positions and occasionally across impressions).
- Behavior propensity (random/men): [0.029411764815449715]; support floor 0.01; support violations: 0.

| Target policy | Estimator | Macro policy value (CTR) | 95% timestamp-cluster bootstrap CI | ESS fraction | Max weight |
|---|---|---|---|---|---|
| `empirical_greedy_eps` | IPS | 0.585% | [0.440%, 0.723%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | SNIPS | 0.598% | [0.446%, 0.734%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | DR | 0.604% | [0.456%, 0.743%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | DROS | 1.172% | [1.166%, 1.178%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | SWITCH | 1.180% | [1.174%, 1.185%] | 0.045 | 27.4 |
| `empirical_greedy_eps` | DM | 1.190% | [1.190%, 1.190%] | 0.045 | 27.4 |
| `uniform_random` | IPS | 0.506% | [0.477%, 0.533%] | 1.000 | 1.0 |
| `uniform_random` | SNIPS | 0.506% | [0.477%, 0.533%] | 1.000 | 1.0 |
| `uniform_random` | DR | 0.503% | [0.474%, 0.530%] | 1.000 | 1.0 |
| `uniform_random` | DROS | 0.510% | [0.483%, 0.534%] | 1.000 | 1.0 |
| `uniform_random` | SWITCH | 0.503% | [0.474%, 0.530%] | 1.000 | 1.0 |
| `uniform_random` | DM | 0.574% | [0.574%, 0.574%] | 1.000 | 1.0 |

Real-data self-check (`uniform_random` target): on-policy macro CTR 0.50600%; IPS minus on-policy = -1.885e-11 (identical by construction); DR minus on-policy = -2.676e-05.
- Descriptive BTS on-policy reference (separate `bts/men` log, not ground truth for the target policies): macro CTR 0.666% over 2,321,668 rows in the same window.
- Interpretation: `uniform_random` reproduces the observed CTR exactly. For `empirical_greedy_eps`, the IPS/SNIPS estimates are imprecise because overlap is poor (ESS fraction about 4.5%, max weight about 27); DRos/Switch/DM disagree with IPS/SNIPS because they lean on the in-sample direct model. This is a diagnostic dataset, not evidence that the empirical policy improves production CTR.

Limitations:

- Target policies are research policies with known stochastic propensities; they are not claims about production ZOZOTOWN policies.
- The reward model is a context-free position-action smoothed click rate; contextual DR/DRos was not evaluated.
- Only the men campaign is used; results do not generalize to the all or women campaigns.
- The BTS on-policy CTR is descriptive and is not ground truth for the empirical target policy.
- Impression-cluster and day-block intervals rely on exchangeability of clusters; 4 evaluation days are a very coarse temporal check.
- OPE validity requires positivity and unconfoundedness for the behavior log; diagnostics are reported but cannot prove those assumptions.
- Open Bandit Dataset terms (CC BY 4.0 per the paper; cite Saito et al. 2020) apply.

### Criteo 1TB one shard (partial scope: 1,529,035 rows of day 2015-02-15)

- Protocol: `criteo-shard-roworder-70-15-15-v1`; status: **REAL_DATA**; FINAL TEST LOCKED (sequence 9, key `1dd84535210e...`)
- Artifact: `research/experiments/criteo-shard-final-20261224/final.json`; runtime: 54.9 s
- Evaluation split: test (229,356 rows); best calibrated model: `wide_logreg_hashed`

| Model | AUC | Log loss (raw -> calibrated) | Brier (raw -> calibrated) | ECE-15 (raw -> calibrated) | Temperature slope |
|---|---|---|---|---|---|
| `base_rate` | 0.50000 | 0.13782 -> 0.13782 | 0.02993 -> 0.02993 | 0.00159 -> 0.00159 | 1.0000 |
| `deep_hashed_mlp` | 0.72291 | 0.13043 -> 0.12730 | 0.02921 -> 0.02902 | 0.00864 -> 0.00269 | 0.5972 |
| `numeric_logreg` | 0.60346 | 0.14627 -> 0.13575 | 0.03140 -> 0.02979 | 0.02177 -> 0.00059 | 0.3714 |
| `wide_logreg_hashed` | 0.72463 | 0.12736 -> 0.12716 | 0.02905 -> 0.02904 | 0.00210 -> 0.00061 | 1.1320 |

Block bootstrap for `wide_logreg_hashed` calibrated probabilities (50 contiguous row blocks, 200 bootstrap resamples, seed 20261224):

| Metric | Full-evaluation point | Bootstrap draw mean | 95% CI |
|---|---|---|---|
| auc | 0.72463 | 0.72478 | [0.71907, 0.73132] |
| log_loss | 0.12716 | 0.12698 | [0.12463, 0.12967] |
| brier | 0.02904 | 0.02900 | [0.02839, 0.02977] |
| ece_15 | 0.00061 | 0.00085 | [0.00036, 0.00143] |

ECE caveat: the artifact's stored `ece_15.point` (0.00411) is the unweighted mean of per-block ECE values, not the pooled full-evaluation ECE (0.00061); because ECE is non-additive across blocks it lies outside the pooled bootstrap CI. Use the full-evaluation point and the bootstrap draw mean/CI above; the stored per-block ECE mean is retained in the artifact for transparency.

Limitations:

- PARTIAL DATASET: one 93 MB parquet shard of one day; results must not be presented as Criteo 1TB full-dataset benchmark results.
- The original Criteo logs have no timestamp column; the 70/15/15 split follows row order as a chronological proxy and is not verified chronological.
- Anonymized/undisclosed feature semantics prevent domain interpretation; only predictive and calibration metrics are reported.
- Hashed categorical features use FNV-1a into 262,144 buckets; hash collisions are possible and not corrected.
- Criteo license cc-by-nc-sa-4.0 applies: non-commercial use only, share-alike; no commercial claims may be derived.
- Block bootstrap assumes exchangeability of 50 contiguous row blocks; serial correlation beyond block boundaries is not modeled.
- Hyperparameters (2-3 epochs, batch 8192, Adam) were fixed a priori except for validation-split temperature scaling; no extensive tuning was done.

## Cross-dataset synthesis (category A/C, no cross-dataset metric comparison)

- **HetRec 2011 Last.fm 2K**: on the shared sampled candidates the best baseline is `item_knn_sampled` = 0.7408; `cs_engine_relevance` = 0.6909 (default 0.6840), below that sampled baseline. Full-catalog baselines in the table above are a different scope and are not compared with the engine rows.
- **MovieLens 32M**: best baseline mean NDCG@10 in the shared-candidate table is `item_knn` = 0.9212; `cs_engine_relevance` = 0.3419 (default 0.5906), below the best baseline on this scope. Scopes differ across rows; do not compare numbers across datasets.
- **KuaiRec v2.0**: best baseline mean NDCG@10 in the shared-candidate table is `time_popularity` = 0.1006; `cs_engine_relevance` = 0.1740 (default 0.1259), above the best baseline on this scope. Scopes differ across rows; do not compare numbers across datasets.
- **Amazon Reviews 2023 - Gift_Cards**: best baseline mean NDCG@10 in the shared-candidate table is `popularity` = 0.5469; `cs_engine_relevance` = 0.2571 (default 0.4017), below the best baseline on this scope. Scopes differ across rows; do not compare numbers across datasets.
- **Amazon Reviews 2023 - Digital_Music**: best baseline mean NDCG@10 in the shared-candidate table is `bpr_mf` = 0.2533; `cs_engine_relevance` = 0.1884 (default 0.2457), below the best baseline on this scope. Scopes differ across rows; do not compare numbers across datasets.
- **Amazon Reviews 2023 - Magazine_Subscriptions**: best baseline mean NDCG@10 in the shared-candidate table is `popularity` = 0.3667; `cs_engine_relevance` = 0.2080 (default 0.3163), below the best baseline on this scope. Scopes differ across rows; do not compare numbers across datasets.
- **Amazon Reviews 2023 - Subscription_Boxes**: best baseline mean NDCG@10 in the shared-candidate table is `item_knn` = 0.2746; `cs_engine_relevance` = 0.1215 (default 0.1755), below the best baseline on this scope. Scopes differ across rows; do not compare numbers across datasets.
- **Cross-category -> Gift_Cards**: target popularity NDCG@10 0.7745, zero-shot engine default 0.2764; transfer is a small-N pilot and target popularity wins.
- **Cross-category -> Magazine_Subscriptions**: target popularity NDCG@10 0.3213, zero-shot engine default 0.1150; transfer is a small-N pilot and target popularity wins.
- **Open Bandit (men)**: IPS/SNIPS policy value for the empirical epsilon-greedy target is 0.585%/0.598% with ESS fraction 0.045; DRos/Switch/DM give 1.172%/1.180%/1.190%. Estimator disagreement under poor overlap is the finding; no production CTR claim.
- **Criteo shard (partial)**: best calibrated model `wide_logreg_hashed` reaches AUC 0.7246, log loss 0.1272, ECE-15 0.0006 after validation-fit temperature scaling; single shard, not the full 1 TB dataset.
- **CausalStream full retrieval-to-slate pipeline (separate scope, seed 7)**: MovieLens 32M (seed 7, 50 users): NDCG@10 0.0222, retrieval hit/recall@50 0.0435, repetition violations 149; KuaiRec v2.0 (seed 7, 50 users): NDCG@10 0.0000, retrieval hit/recall@50 0.0033, repetition violations 276; Amazon Reviews 2023 - Gift_Cards (seed 7, 150 users): NDCG@10 0.2374, retrieval hit/recall@50 0.5800, repetition violations 0; Amazon Reviews 2023 - Digital_Music (seed 7, 150 users): NDCG@10 0.0214, retrieval hit/recall@50 0.1067, repetition violations 1; Amazon Reviews 2023 - Magazine_Subscriptions (seed 7, 150 users): NDCG@10 0.0563, retrieval hit/recall@50 0.3933, repetition violations 0; Amazon Reviews 2023 - Subscription_Boxes (seed 7, 85 users): NDCG@10 0.0749, retrieval hit/recall@50 0.4706, repetition violations 0. The production engine suppresses only items with positive engagement events (click/cart/conversion/purchase); `view` history counts as impressions, so movie (MovieLens) and short-video (KuaiRec) slates repeat seen items and retrieval misses most held-out positives. Large-catalog retrieval and repeat handling are real product gaps, not just benchmark artifacts.

## What these results do not establish

- No claim of superiority over published SOTA, FAANG, or top-lab recommenders: baselines here are compact reference implementations and the evaluation scopes differ from published leaderboards.
- No claim of production uplift: no online A/B test was run; logged datasets carry self-selection and exposure bias.
- No claim from partial scopes to full datasets: Criteo results are one 93 MB shard of one day; Open Bandit results are the men campaign only; Amazon results are four categories with small evaluation cohorts.
- No causal claim from OPE beyond the stated assumptions: the target policies are research policies with known stochastic propensities, not production policies.

## Threats to validity

- Sampled candidate lists (all positives + 99/199 negatives) simplify ranking relative to full-catalog evaluation; engine rankers are expensive in pure Python and were scored only on shared candidates.
- CausalStream engine scoring uses point-in-time catalog statistics and content embeddings built from training-era data, while baselines use their own training pipelines; this is a system-level comparison, not an architecture-isolated ablation.
- Several baselines (SASRec-style, Two-Tower) are deliberately compact and untuned; their weak results should not be read as the best possible performance of those families.
- Bootstrap intervals assume exchangeability of resampled clusters (users, impressions, row blocks); with three seeds, seed-level hierarchical intervals are exploratory.
- Multiple comparisons are reported with unadjusted two-sided bootstrap p-values; treat them as descriptive, not confirmatory.
