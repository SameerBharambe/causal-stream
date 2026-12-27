# Ranking Model Comparison (2026-12-24)

Validation-only comparison on MovieLens-32M shared candidates (all validation
positives + 99 sampled unseen negatives per user; 10 items ranked). Baseline
scores come from train-band artifacts only. `item_knn` is true cosine KNN;
`item_knn_legacy_harness` is the frozen harness weighting (extra 1/sqrt(D_j)).

## Protocol

- Dataset: MovieLens-32M protocol `movielens32m-per-user-temporal-cohort-v1+upgrade-validation-seed7` (validation band).
- Cohort: 600 users; seed 7.
- Ranker fitting: 300 randomly chosen validation users
  (split seed 7); evaluation on the disjoint
  300 validation users. Validation labels were used to fit
  the ranker, so these are model-development numbers, not final-test numbers.
- Features (13): `log_popularity`, `log_time_popularity`, `log_item_count`, `freshness`, `quality`, `content_cosine`, `bpr_score`, `item_knn_cosine_score`, `item_knn_legacy_score`, `gru4rec_score`, `bert4rec_score`, `log_user_activity`, `user_mean_rating`.
- LambdaMART: LightGBM `objective=lambdarank`, 120 trees, lr 0.05, 15 leaves,
  min_child_samples 20, seed 7; no hyperparameter search; ranking scores are
  not calibrated probabilities.

## Single-model baselines (evaluation users)

| Model | NDCG@10 | HR@10 | MRR@10 | Recall@10 | MAP@10 | Candidate AUC |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.8885 | 1.0000 | 0.9185 | 0.7745 | 0.6746 | 0.9809 |
| time_popularity | 0.8447 | 1.0000 | 0.8777 | 0.7453 | 0.6217 | 0.9705 |
| content_genre | 0.3955 | 0.8500 | 0.5433 | 0.3371 | 0.1912 | 0.7799 |
| bpr_mf | 0.8727 | 0.9800 | 0.9048 | 0.7544 | 0.6611 | 0.9640 |
| item_knn | 0.9325 | 1.0000 | 0.9428 | 0.8011 | 0.7325 | 0.9865 |
| item_knn_legacy_harness | 0.9241 | 0.9967 | 0.9325 | 0.7959 | 0.7280 | 0.9850 |
| gru4rec | 0.2293 | 0.7433 | 0.3759 | 0.1949 | 0.0914 | 0.6365 |
| bert4rec | 0.4014 | 0.9100 | 0.5736 | 0.3484 | 0.1920 | 0.7532 |

## LambdaMART and feature-group ablations (evaluation users)

| Ranker / feature set | NDCG@10 | HR@10 | MRR@10 | Recall@10 | MAP@10 | Candidate AUC |
| --- | --- | --- | --- | --- | --- | --- |
| popularity_only | 0.8800 | 1.0000 | 0.9048 | 0.7732 | 0.6629 | 0.9806 |
| cf_only | 0.9191 | 1.0000 | 0.9360 | 0.7924 | 0.7154 | 0.9826 |
| sequential_only | 0.4147 | 0.9233 | 0.5953 | 0.3601 | 0.2058 | 0.7518 |
| content_only | 0.3890 | 0.8533 | 0.5277 | 0.3352 | 0.1853 | 0.7807 |
| all_features | 0.9282 | 1.0000 | 0.9408 | 0.7988 | 0.7278 | 0.9863 |

Best single baseline: `item_knn`. The ablation rows show
whether popularity, collaborative, sequential and content features add value
under this compact protocol. The full feature list includes both ItemKNN
variants; ablations use compact feature groups as recorded in the runner.
**Negative result:** the all-features LambdaMART NDCG@10
(0.9282) is slightly below
single-model cosine ItemKNN (0.9325); the paired
difference (delta -0.0043 [-0.0120, 0.0031], p=0.2439) includes zero. The
ranker does not beat the simple collaborative baseline on this validation
split, and the simple baseline is retained. Feature gain is dominated by
`log_popularity`; the two ItemKNN score columns add smaller gain.

## Paired user-bootstrap comparisons (2,000 resamples)

| Comparison | Paired difference [95% CI], two-sided p |
| --- | --- |
| lambda_all_vs_best_single | delta -0.0043 [-0.0120, 0.0031], p=0.2439 |
| lambda_all_vs_item_knn | delta -0.0043 [-0.0120, 0.0031], p=0.2439 |
| lambda_all_vs_item_knn_legacy_harness | delta 0.0041 [-0.0088, 0.0183], p=0.5497 |
| lambda_all_vs_bert4rec | delta 0.5268 [0.5000, 0.5544], p=0.0010 |

## Feature importance (gain, all-features model, top 8)

`log_popularity` 33679.6, `item_knn_legacy_score` 1677.6, `log_user_activity` 1007.1, `item_knn_cosine_score` 569.9, `content_cosine` 474.2, `quality` 205.8, `gru4rec_score` 196.7, `log_time_popularity` 179.6

## Interpretation and limits

- These are validation results from one seed and one fixed LightGBM
  configuration. They show what a strong classical learning-to-rank baseline
  does with train-only features on the same candidates; they do not establish
  final-test performance or production uplift.
- The ranker is trained on labels from half of the validation cohort only.
  A final protocol would retrain on training-band pseudo-sequences and consume
  a new final-test key with the protocol frozen in advance. That was not done.
- Candidate AUC and NDCG@10 are reported separately because AUC uses the full
  shared candidate list while NDCG@10 evaluates only the top 10.
- The CausalStream engine was not re-scored on the shared candidate lists in
  this run; frozen validation artifacts for engine default/relevance on the
  same protocol are unchanged and remain the reference for the heuristic scorer.
- Feature computation for candidate rows is vectorised per user; training
  features for a production ranker would need a point-in-time feature pipeline
  with lineage and parity tests.
