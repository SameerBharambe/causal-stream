# Retrieval Engine Evaluation (2026-12-24)

Validation-only evidence on real datasets with the existing frozen protocols
(same splits, same cohorts, same train-only fitting). One seed (7). No final-test
key was consumed. Full-catalog top-K uses identical eligibility (exclude the
user's training history) for every method.

## MovieLens-32M validation (cohort 600 users, catalog 87,585 items)

Protocol: `movielens32m-per-user-temporal-cohort-v1+upgrade-validation-seed7`. Retrieval candidates: top-1000 full-catalog.

| Method | Recall@50 | Recall@100 | Recall@500 | Recall@1000 | NDCG@10 | sec/user |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.1447 | 0.2287 | 0.5262 | 0.6912 | 0.0555 | 0.023 |
| time_popularity | 0.1273 | 0.1968 | 0.4620 | 0.6112 | 0.0425 | 0.022 |
| content_genre | 0.0078 | 0.0111 | 0.0443 | 0.0780 | 0.0018 | 0.002 |
| item_knn | 0.2183 | 0.3248 | 0.6746 | 0.8071 | 0.0824 | 0.146 |
| bpr_mf | 0.1334 | 0.2170 | 0.5134 | 0.6770 | 0.0525 | 0.212 |
| gru4rec | 0.0026 | 0.0077 | 0.0304 | 0.0504 | 0.0010 | 0.001 |
| bert4rec | 0.0088 | 0.0198 | 0.0637 | 0.1005 | 0.0006 | 0.002 |
| rrf_hybrid | 0.1917 | 0.2906 | 0.5583 | 0.6760 | 0.0695 | 0.007 |

- Highest Recall@100: `item_knn` (0.3248). Full-catalog ordering is
  ItemKNN > RRF > popularity > BPR > time-popularity > BERT4Rec > GRU4Rec >
  content. LambdaMART and sequential models are compared on shared candidates
  and in `RANKING_MODEL_COMPARISON.md` and `SEQUENTIAL_RECOMMENDATION_REPORT.md`.
- The prior engine's effective retrieval signal was genre content cosine
  (`content_genre`): Recall@100 0.0111
  and NDCG@10 0.0018. This explains
  the low retrieval recall observed in the frozen full-pipeline artifact.
- ItemKNN is **true cosine KNN** in this table. The frozen research harness
  (`csbench.models.ItemKNN.score_batch`) stored 1/sqrt(D_j) in both H and Xn^T,
  which multiplies every history item by an extra 1/sqrt(D_j). That is not
  cosine similarity. On shared candidates the legacy weighting scores NDCG@10
  0.9241 vs 0.9325 for
  corrected cosine KNN. Frozen artifacts were not modified; the defect is
  disclosed here and the upgrade tables use corrected cosine KNN.

### Full pipeline: prior vs upgraded engine (50 cohort users)

| Metric | Prior engine in harness | Upgraded engine in harness |
| --- | --- | --- |
| NDCG@10 | 0.0414 | 0.0506 |
| Retrieval Recall@50 | 0.0557 | 0.1524 |
| All-time repetition violations | 140 | 0 |
| Fallback users (of 50) | 0 | 0 |
| Latency p50 ms | 893.54 | 1167.53 |
| Latency p95 ms | 1015.38 | 1301.67 |

Upgraded configuration: BPR-MF (dim 64) item embeddings as catalog embeddings,
versioned retrieval index (`ml32m-train-seed7-v1`,
index build 114.8 s,
4,379,250 item-item edges,
774,473 transition edges),
sources two_tower/item_item/session/time_aware popularity/cold_start, and
`repetition_policy=suppress_consumed`.

## KuaiRec v2 validation (cohort 600 users, catalog 10,728 items)

Protocol: `kuairec-v2-big-temporal-cohort-v1+upgrade-validation-seed7`. Fit pairs (cohort users, train band): 822,005.

| Method | Recall@50 | Recall@100 | Recall@500 | Recall@1000 | NDCG@10 | sec/user |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.0171 | 0.0249 | 0.0789 | 0.1130 | 0.0066 | 0.004 |
| time_popularity | 0.0240 | 0.0377 | 0.0864 | 0.1259 | 0.0130 | 0.004 |
| content_categories | 0.0110 | 0.0204 | 0.1588 | 0.3409 | 0.0018 | 0.006 |
| item_knn | 0.0145 | 0.0210 | 0.0533 | 0.0927 | 0.0107 | 0.013 |
| bpr_mf | 0.0166 | 0.0299 | 0.1117 | 0.1877 | 0.0047 | 0.134 |
| lightgcn | 0.0072 | 0.0195 | 0.0750 | 0.1181 | 0.0031 | n/a |
| gru4rec | 0.0083 | 0.0133 | 0.0701 | 0.1341 | 0.0043 | 0.001 |
| bert4rec | 0.0132 | 0.0210 | 0.0866 | 0.1528 | 0.0041 | 0.001 |
| rrf_hybrid | 0.0215 | 0.0349 | 0.0921 | 0.1499 | 0.0076 | 0.010 |

- Highest Recall@100: `time_popularity` (0.0377).
- Highest Recall@100 is `time_popularity` (0.0377), ahead of RRF
  (0.0349) and BPR-MF
  (0.0299); collaborative models beat
  content categories at Recall@100 but time-aware popularity wins at every
  reported cutoff in this validation run. The upgraded pipeline below still
  improves over the prior engine.
- LightGCN training time: 47.6 s (dim 32, 2 layers, 80 steps, CPU); its
  scoring time was not recorded separately (n/a in the table). LightGCN Recall@100
  (0.0195) is below BPR-MF in this compact configuration.
  GRU4Rec training time: 17.4 s;
  BERT4Rec training time: 22.5 s.

### Full pipeline: prior vs upgraded engine (50 cohort users)

| Metric | Prior engine in harness | Upgraded engine in harness |
| --- | --- | --- |
| NDCG@10 | 0.0019 | 0.0130 |
| Retrieval Recall@50 | 0.0026 | 0.0250 |
| All-time repetition violations | 301 | 0 |
| Fallback users (of 50) | 0 | 0 |
| Latency p50 ms | 199.99 | 265.32 |
| Latency p95 ms | 260.48 | 363.64 |

Upgraded index: `kuairec-train-seed7-v1`
(build 2.3 s).

## Interpretation

- Replacing genre/category content embeddings with collaborative item embeddings
  and adding offline item-item, transition and time-popularity sources raises
  retrieval recall and full-pipeline NDCG on both datasets in this validation run.
- Hybrid RRF is a diagnostic fusion baseline; it helps only when its component
  lists contain complementary recall. The per-dataset tables show whether it
  beats the best single retriever; no universal rule is claimed.
- **Latency cost:** the upgraded pipeline was slower in these 50-user harness
  runs: MovieLens p50 893.5 ms -> 1167.5 ms,
  KuaiRec p50 200.0 ms -> 265.3 ms. The extra
  index sources and per-call profile work cost time; this run is not a latency
  improvement claim. See `RECOMMENDATION_SERVING_BENCHMARK.md`.
- These are validation numbers from one seed and 50 full-pipeline users. They are
  not final-test results and not evidence against published benchmarks.

## Limitations

- Single seed (7); no seed-level interval. Paired user-level inference was not run
  for retrieval recall in this runner.
- MovieLens LightGCN was not trained (CPU cost). LightGCN is measured on KuaiRec only.
- `seconds_per_user` is a single-process CPU wall-clock measure on a shared
  sandbox, not a latency SLO. See `RECOMMENDATION_SERVING_BENCHMARK.md` for
  dedicated backend latency percentiles.
- Full-catalog top-1000 slices all positives found in top-1000; it does not
  measure downstream novelty or satisfaction.
- Content features for MovieLens are genre metadata, not learned semantic
  embeddings.
