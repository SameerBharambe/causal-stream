# Benchmark Matrix

Generated at 2026-12-24T07:23:01Z by `research/benchmarks/build_reports.py` from the final and validation artifacts and `research/datasets/registry.yaml`.

Status legend: **FINAL LOCKED** = final-test artifact exists and consumed a global ledger key; **VALIDATION ONLY** = only a dry-run validation artifact exists (not protected evidence); **NOT RUN** = no artifact.

| Dataset | Family | Protocol | Split / evaluation window | Primary scope | Seeds | Users / items in evaluation | Models | Status | Artifact |
|---|---|---|---|---|---|---|---|---|---|
| HetRec 2011 Last.fm 2K | general_recommendation | `lastfm2k-group-holdout-full-v1` | grouped non-temporal 80/10/10 | full catalog for CF baselines; shared sampled for engine | 7, 13, 42 | 1,874 users, 17,632 artists | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, two_tower | FINAL LOCKED (seq 1) | `research/experiments/lastfm2k-final-20261224/final.json` |
| MovieLens 32M | general_recommendation | `movielens32m-per-user-temporal-cohort-v1` | per-user chronological three-band split | shared sampled (positives + 99 negatives) | 7, 13, 42 | 600 users, 87,585 items | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, time_popularity (+ cs_full_pipeline full-pipeline scope); cold-start auxiliary check | FINAL LOCKED (seq 10) | `research/experiments/movielens32m-final-20261224/final.json` |
| KuaiRec v2.0 | short_video_ranking | `kuairec-v2-big-temporal-cohort-v1` | global timestamp 80/90 percentile cutoffs; dense small-matrix diagnostic | shared sampled (positives + 199 negatives) + partial full catalog | 7, 13, 42 | 600 users, 10,728 videos (3,327 dense diagnostic) | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, sasrec, time_popularity, two_tower (+ cs_full_pipeline full-pipeline scope) | FINAL LOCKED (seq 8) | `research/experiments/kuairec-v2-final-20261224/final.json` |
| Amazon Digital_Music 2023 | ecommerce_sessions | `amazon-2023-category-loo-v1` | per-user leave-last-two; train support >= 5 | shared sampled (1 + 99) | 7, 13, 42 | 400 users, 3,390 items | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, sasrec, time_popularity, two_tower (+ cs_full_pipeline full-pipeline scope) | FINAL LOCKED (seq 7) | `research/experiments/amazon-digital-music-2023-final-20261224/final.json` |
| Amazon Gift_Cards 2023 | ecommerce_sessions | `amazon-2023-category-loo-v1` | per-user leave-last-two; train support >= 5 | shared sampled (1 + 99) | 7, 13, 42 | 400 users, 685 items | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, sasrec, time_popularity, two_tower (+ cs_full_pipeline full-pipeline scope) | FINAL LOCKED (seq 5) | `research/experiments/amazon-gift-cards-2023-final-20261224/final.json` |
| Amazon Magazine_Subscriptions 2023 | ecommerce_sessions | `amazon-2023-category-loo-v1` | per-user leave-last-two; train support >= 5 | shared sampled (1 + 99) | 7, 13, 42 | 400 users, 1,537 items | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, sasrec, time_popularity, two_tower (+ cs_full_pipeline full-pipeline scope) | FINAL LOCKED (seq 6) | `research/experiments/amazon-magazine-subscriptions-2023-final-20261224/final.json` |
| Amazon Subscription_Boxes 2023 | ecommerce_sessions | `amazon-2023-category-loo-v1` | per-user leave-last-two; train support >= 5 | shared sampled (1 + 99) | 7, 13, 42 | 85 users, 305 items | bpr_mf, cs_engine_default, cs_engine_relevance, item_knn, popularity, sasrec, time_popularity, two_tower (+ cs_full_pipeline full-pipeline scope) | FINAL LOCKED (seq 4) | `research/experiments/amazon-subscription-boxes-2023-final-20261224/final.json` |
| Amazon Reviews 2023 cross-category | cross_domain_transfer | `amazon-cross-category-zeroshot-v1` | Digital_Music -> Gift_Cards, Magazine_Subscriptions; source/target leave-last-out | shared sampled; zero-shot content + joint engine catalog | 7, 13, 42 | 25 / 66 shared users; 1,137 / 3,391 target items | target_popularity, transfer_content_cosine, transfer_ridge_quality, cs_engine_default_zeroshot, cs_engine_relevance_zeroshot | FINAL LOCKED (seq 2) | `research/experiments/amazon-cross-category-final-20261224/final.json` |
| Open Bandit Dataset (men) | off_policy_evaluation | `obd-men-offpolicy-v1` | train days 0-2, eval days 3-6; unique-timestamp cluster bootstrap | real logged propensities; 3 positions x 34 actions | 1 (bootstrap seed 20261224) | 258,892 eval rows (~86,297 impressions; 74,476 timestamp clusters) | IPS, SNIPS, DR, DRos, Switch-DR, DM | FINAL LOCKED (seq 3) | `research/experiments/open-bandit-men-final-20261224/final.json` |
| Criteo 1TB shard (partial) | ctr_calibration | `criteo-shard-roworder-70-15-15-v1` | row-index 70/15/15 (chronological proxy) | one 93 MB shard; hashed features; 50-block bootstrap | 1 (bootstrap seed 20261224) | 229,356 evaluation rows | base_rate, numeric_logreg, wide_logreg_hashed, deep_hashed_mlp (+ temperature scaling) | FINAL LOCKED (seq 9) | `research/experiments/criteo-shard-final-20261224/final.json` |

## Blocked / not-acquired benchmark rows

| Dataset | Status | Blocker |
|---|---|---|
| MIND (Microsoft News Dataset) (`mind-news-recommendation`) | blocked_license_acceptance_required | Requires accepting the Microsoft Research License; accounts/agreements cannot be accepted on the user's behalf. |
| Yelp Open Dataset / Yelp Dataset Challenge (`yelp-open-dataset`) | blocked_http_403_and_terms | Download returned HTTP 403 and the dataset requires accepting Yelp's license/usage terms. |
| Criteo 1TB Click Logs (full 24-day dataset) (`criteo-1tb-full`) | blocked_size_only_one_shard_acquired | Full dataset is ~1 TB; local disk could not hold it. One shard is acquired and reported separately. |
| KuaiRand (short video, randomized exposure) (`kuairand`) | not_acquired_terms_and_size_not_pursued | Registration/terms and size were not pursued within the local budget. |
| KuaiSAR (search and recommendation unified) (`kuaisar`) | not_acquired_terms_and_size_not_pursued | Not pursued within the local budget (terms/size). |
| YOOCHOOSE RecSys 2015 Challenge (`yoochoose-recsys2015`) | not_acquired_terms_not_pursued | Terms/registration and size not pursued within the local budget. |
| RetailRocket E-commerce Dataset (`retailrocket-ecommerce`) | not_acquired_account_required | Kaggle account/login required; not pursued. |
| Netflix Prize Dataset (`netflix-prize`) | not_acquired_account_and_terms_not_pursued | Account/terms not pursued; overlapping domain already covered. |

## Notes

- Validation artifacts are dry runs (no ledger writes) and must not be cited as protected test evidence.
- Final artifacts record the ledger sequence, key, entry hash and pre-lock artifact SHA-256.
- Cross-dataset metric values are not comparable; see `docs/MULTI_DOMAIN_GENERALIZATION.md`.
