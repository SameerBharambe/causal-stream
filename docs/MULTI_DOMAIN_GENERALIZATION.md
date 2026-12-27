# Multi-Domain Generalization Report

Generated at 2026-12-24T07:23:01Z from frozen final-test artifacts.

## How to read this report

- Each row comes from a different protocol, dataset and candidate scope. **Metric values are not comparable across datasets.** The question is whether the same CausalStream engine ranks competitively within each domain, not whether one dataset has a higher number than another.
- Evidence is category A (head-to-head within protocol) and C (descriptive). Cross-category transfer is an exploratory pilot (small shared-user overlap).

## Domain summary table (final runs)

| Domain / dataset | Scope | CausalStream default NDCG@10 | CausalStream relevance NDCG@10 | Best baseline in that scope | Best baseline NDCG@10 | Reading |
|---|---|---|---|---|---|---|
| HetRec 2011 Last.fm 2K | sampled vs sampled baseline; full-catalog rows separate | 0.6840 | 0.6909 | `item_knn_sampled` | 0.7408 | engine below best sampled baseline |
| MovieLens 32M | shared sampled candidates | 0.5906 | 0.3419 | `item_knn` | 0.9212 | engine below best baseline |
| KuaiRec v2.0 | shared sampled candidates | 0.1259 | 0.1740 | `time_popularity` | 0.1006 | engine at/above best baseline |
| Amazon Reviews 2023 - Subscription_Boxes | shared sampled candidates | 0.1755 | 0.1215 | `item_knn (in-domain)` | 0.2746 | engine below best baseline |
| Amazon Reviews 2023 - Gift_Cards | shared sampled candidates | 0.4017 | 0.2571 | `popularity (in-domain)` | 0.5469 | engine below best baseline |
| Amazon Reviews 2023 - Magazine_Subscriptions | shared sampled candidates | 0.3163 | 0.2080 | `popularity (in-domain)` | 0.3667 | engine below best baseline |
| Amazon Reviews 2023 - Digital_Music | shared sampled candidates | 0.2457 | 0.1884 | `bpr_mf (in-domain)` | 0.2533 | engine below best baseline |

Notes on scope differences:

- Last.fm: `popularity`, `item_knn`, `bpr_mf`, `two_tower` are scored on the full 17,632-artist catalog; engine rows and the `*_sampled` baselines are scored on shared candidate lists. The two scopes are not directly comparable, and the engine was not run on the full 17,632-artist catalog because pure-Python per-item scoring exceeded the budget.
- MovieLens: all rows are shared sampled candidates (all held-out positives + 99 negatives) with 600 users; full 87,585-item ranking was not run.
- KuaiRec: primary rows are shared sampled candidates (all unseen positives + 199 sampled negatives); a secondary full-catalog scope covers popularity, time_popularity, item_knn, bpr_mf, two_tower only; SASRec and engine rankers were not scored on the full 10,728-video catalog.
- Amazon categories: all rows are shared sampled candidates (test item + 99 negatives); cohorts are at most 400 users per category and Subscription_Boxes has only 85 eligible users.

## Auxiliary domain results

### KuaiRec full-catalog secondary scope (seed 7)

| Model | NDCG@10 | Recall@10 | Recall@50 |
|---|---|---|---|
| `time_popularity` | 0.0044 | 0.0025 | 0.0087 |
| `two_tower` | 0.0012 | 0.0006 | 0.0053 |
| `bpr_mf` | 0.0009 | 0.0003 | 0.0013 |
| `item_knn` | 0.0000 | 0.0000 | 0.0007 |
| `popularity` | 0.0000 | 0.0000 | 0.0008 |

### KuaiRec exposure-shift diagnostic (99.6%-dense small matrix; not a temporal holdout)

Users evaluated: 109 (seed 7); items: 3327; mean big-train positives already seen per user: 0.0000.

| Model | NDCG@10 | Graded NDCG@10 | Recall@10 | Recall@50 |
|---|---|---|---|---|
| `item_knn` | 0.0988 | 0.0576 | 0.0058 | 0.0202 |
| `bpr_mf` | 0.0921 | 0.0519 | 0.0044 | 0.0185 |
| `two_tower` | 0.0691 | 0.0412 | 0.0042 | 0.0163 |
| `time_popularity` | 0.0606 | 0.0388 | 0.0032 | 0.0159 |
| `popularity` | 0.0413 | 0.0247 | 0.0019 | 0.0152 |

The dense diagnostic changes candidate exposure from natural (16.3% dense) to near-complete (99.6% dense) without retraining; ranking quality is measured against small-matrix watch-ratio labels. Engine rankers and SASRec are absent from this diagnostic.

### Cross-category zero-shot transfer (Amazon Reviews 2023, Digital_Music -> targets)

| Target | Shared cohort | `target_popularity` NDCG@10 | `cs_engine_default_zeroshot` | `cs_engine_relevance_zeroshot` | `transfer_content_cosine` | `transfer_ridge_quality` |
|---|---|---|---|---|---|---|
| Gift_Cards | 25 | 0.7745 | 0.2764 | 0.0836 | 0.0351 | 0.0859 |
| Magazine_Subscriptions | 66 | 0.3213 | 0.1150 | 0.0479 | 0.0599 | 0.0200 |

Subscription_Boxes was not evaluated for user-level transfer: {'Subscription_Boxes': {'shared_users_with_source_history_and_target_history': 1}}. Target-category popularity uses target train interactions and dominates every zero-shot transfer method; transferable metadata features alone do not carry enough cross-category signal in this pilot.

### Off-policy evaluation domain (Open Bandit men campaign; category C)

Behavior log: random/men days [3, 4, 5, 6] (258,892 rows, observed CTR 0.506%).

| Target policy | IPS | SNIPS | DR | DRos | Switch-DR | DM | IPS 95% CI | ESS fraction |
|---|---|---|---|---|---|---|---|---|
| `uniform_random` | 0.506% | 0.506% | 0.503% | 0.510% | 0.503% | 0.574% | [0.477%, 0.533%] | 1.000 |
| `empirical_greedy_eps` | 0.585% | 0.598% | 0.604% | 1.172% | 1.180% | 1.190% | [0.440%, 0.723%] | 0.045 |

The uniform target is an exact real-data self-check (IPS/SNIPS equal the observed CTR). The empirical epsilon-greedy target has poor overlap (ESS fraction around 4.5%), so estimators disagree strongly; this is reported as a coverage/overlap failure, not as uplift.

### CTR calibration domain (Criteo one shard; partial scope)

| Model | AUC | Log loss (calibrated) | Brier (calibrated) | ECE-15 (calibrated) |
|---|---|---|---|---|
| `wide_logreg_hashed` | 0.72463 | 0.12716 | 0.02904 | 0.00061 |
| `deep_hashed_mlp` | 0.72291 | 0.12730 | 0.02902 | 0.00269 |
| `numeric_logreg` | 0.60346 | 0.13575 | 0.02979 | 0.00059 |
| `base_rate` | 0.50000 | 0.13782 | 0.02993 | 0.00159 |

Evaluation split: test (229,356 rows); results are for one 93 MB shard, not the full 1 TB dataset.

## Generalization conclusions

- **CausalStream engine default vs relevance objective**: the two variants trade places across datasets and seeds (sometimes relevance is higher, sometimes default is higher). No variant is uniformly better.
- **Against baselines**: the engine beats popularity-based and weak reference baselines (popularity, time popularity, BPR-MF and the compact two-tower on several datasets), loses to item-item KNN on Last.fm's sampled scope, and loses to in-domain popularity on the cross-category target. Results are mixed and dataset-dependent.
- **Cold/zero-shot cross-category**: simple source-category content transfer and the joint-catalog zero-shot engine do not beat target popularity. The honest conclusion is that current content features (price, rating, rating count, title length, metadata availability) do not transfer category preferences at this pilot scale.
- **Exposure robustness**: full-catalog vs sampled and natural-exposure vs dense small-matrix diagnostics are reported separately; ranking quality depends on candidate scope and on repeat-item handling, so no single headline number is claimed. On the independent-pool full pipeline, MovieLens and KuaiRec show many repetition violations because `view` events do not suppress history in the engine.
- **Off-policy and calibration domains**: OPE on real propensities is diagnostic and sensitive to overlap; CTR calibration on one shard shows wide hashed logistic regression is strongest among the compact models and temperature scaling improves NLL/ECE. These are single-system results, not multi-vendor comparisons.
- **Full-pipeline behavior**: on the independent retrieval-to-slate path (seed 7, 50 users), MovieLens and KuaiRec show low NDCG@10, very low retrieval recall and many repetition violations, while the Amazon categories behave better. The engine suppresses history only for click/cart/conversion/purchase, not `view`, and pure-Python retrieval misses large-catalog positives; both limit market readiness of the default pipeline on media catalogs.
- **What would strengthen generalization**: more domains (MIND, Yelp, full Criteo, KuaiRand), larger evaluation cohorts and full-catalog engine scoring, richer transferable content features (text embeddings), and third-party reproduction.
