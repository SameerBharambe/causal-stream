# Upgrade Validation Experiment Register (2026-12-24)

This register records the controlled validation experiments run for the advanced
upgrade. All runs are validation-only: they did not call the final-test ledger
writer, did not consume a protected final-test key and did not overwrite the 10
frozen final artifacts. They were run directly with the scripts listed below,
not through `research/autoresearch/real_data_gate.py` (that gate expects the
frozen multi-seed validation artifact schema and appends to
`research/autoresearch/results_real.tsv`); the keep/discard decisions below are
recorded here instead.

| Experiment | Hypothesis | Baseline | Controlled change | Dataset / split | Model / seed | Runtime | Measured metrics | Confidence interval | Keep / discard decision | results.json SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 MovieLens retrieval | Collaborative embeddings plus item-item/transition/time-popularity retrieval recover the near-zero content-genre retrieval recall on MovieLens-32M validation. | content_genre (prior engine embedding); popularity; legacy ItemKNN weighting | Corrected cosine ItemKNN, BPR-MF, LightGCN (not run on ML), GRU4Rec, BERT4Rec, RRF over the same top-1000 full-catalog eligibility | MovieLens-32M, protocol movielens32m-per-user-temporal-cohort-v1+upgrade-validation-seed7, validation band, cohort 600 | csbench.advanced_models + retrieval_backends; seed 7 | 758.3 s | Best Recall@100: item_knn 0.3248; content_genre R@100 0.0111; legacy ItemKNN NDCG@10 0.9241 vs cosine 0.9325 | Not computed (single seed) | KEEP collaborative/KNN/BPR retrieval as validation evidence; DISCARD legacy KNN weighting as a defect; GRU4Rec/BERT4Rec not kept as default (low full-catalog recall) | aef5c1276ecd1313df8d2c816656803d76fa7102ac143037387d9ba5d75ddff9 |
| M2 MovieLens pipeline | Versioned retrieval index with collaborative embeddings, retrieval-index sources and suppress_consumed removes repetition violations and raises retrieval recall/NDCG. | Prior engine (genre embeddings, suppress_recent) | BPR embeddings, retrieval index, two_tower/item_item/session/time popularity/cold_start, suppress_consumed, MMR | MovieLens-32M, protocol movielens32m-per-user-temporal-cohort-v1+upgrade-validation-seed7, validation band, 50 pipeline users | RecommendationEngine; seed 7 | 758.3 s total runner; index build 114.8 s | NDCG@10 0.0414 -> 0.0506; Recall@50 0.0557 -> 0.1524; repetition 140 -> 0 | Not computed (single seed, 50 users) | KEEP as validation evidence for the upgraded engine; final-test protocol not consumed | aef5c1276ecd1313df8d2c816656803d76fa7102ac143037387d9ba5d75ddff9 |
| M3 MovieLens ranking | A strong classical learning-to-rank baseline (LambdaMART) plus feature-group ablations shows which signals matter on shared candidates. | Single-model baselines on the same candidates | LightGBM LambdaMART with four feature-group ablations and paired user bootstrap | MovieLens-32M validation, 300 ranker-train / 300 ranker-eval users, 100 candidates/user | LambdaMART (120 trees, lr 0.05, 15 leaves); seed 7 | 758.3 s total runner | Best single item_knn; LambdaMART all-features NDCG@10 0.9282; delta vs best single -0.0043 [-0.0120, 0.0031] | Paired user bootstrap 2,000 resamples (see RANKING_MODEL_COMPARISON.md) | KEEP LambdaMART as a serious baseline and ablation tool; not promoted to default scorer | aef5c1276ecd1313df8d2c816656803d76fa7102ac143037387d9ba5d75ddff9 |
| K1 KuaiRec retrieval | Collaborative retrieval beats content categories on the temporal validation band. | content_categories; popularity | ItemKNN, BPR-MF, LightGCN (80 CPU steps), GRU4Rec, BERT4Rec, RRF | KuaiRec v2, protocol kuairec-v2-big-temporal-cohort-v1+upgrade-validation-seed7, validation band, cohort 600 | csbench.advanced_models + retrieval_backends; seed 7 | 277.3 s | Best Recall@100: time_popularity 0.0377; bpr 0.0299; lightgcn 0.0195; content 0.0204 | Not computed (single seed) | KEEP BPR/time-popularity as validation evidence; DISCARD LightGCN with this compact CPU configuration as a negative result (below BPR); do not tune on final test | f858bb20822f4babf55f80adba6581d50a313e609cfe6ed185bf179b59c76e8a |
| K2 KuaiRec pipeline | Same upgraded engine configuration improves the KuaiRec full pipeline and removes repetition violations. | Prior engine (category embeddings, suppress_recent) | BPR embeddings, retrieval index, suppress_consumed, MMR | KuaiRec v2, protocol kuairec-v2-big-temporal-cohort-v1+upgrade-validation-seed7, validation band, 50 pipeline users | RecommendationEngine; seed 7 | 277.3 s total runner | NDCG@10 0.0019 -> 0.0130; Recall@50 0.0026 -> 0.0250; repetition 301 -> 0 | Not computed (single seed, 50 users) | KEEP as validation evidence; final-test protocol not consumed | f858bb20822f4babf55f80adba6581d50a313e609cfe6ed185bf179b59c76e8a |
| C1 OBD estimator reference check | CausalStream inline OPE formulas and runtime recsys_ranker functions (IPS/SNIPS/DR/DRos) match Open Bandit Pipeline on the OBD validation rows. | Open Bandit Pipeline 0.4.1 estimators (IPS, SNIPS, DM, DR, DRos lambda 10) | Inline formulas plus runtime functions importance_weighted_policy_value, self_normalized_ips, doubly_robust_policy_value, shrinkage_doubly_robust across four clipping floors and two target policies | Open Bandit Dataset men campaign, days 0-2 validation rows | OBP 0.4.1; context-free reward model; single-slot DRos position | 6.8 s | Inline max abs delta 5.204e-18; runtime max abs delta 4.668e-05 (DR helper rounds to 4 decimals); rows 194,057; observed CTR 0.005210 | Not bootstrapped (equivalence check) | KEEP as implementation-agreement evidence; no estimator change; final days 3-6 artifact unchanged | ece8e027d5158c17e6458d42f4c823f05719f8071413197ee663d78d4975dfb6 |
| F1 Feature PIT microbenchmark | Point-in-time feature reads through PlatformState leak no future events, return the latest eligible event and have low median latency on a synthetic in-process workload. | No prior feature lookup latency evidence | Contract bind, 2,000-event write, 1,000 serving-mode reads, 20 serving/as_of parity checks and a pre-history query via PlatformState | Synthetic 200-entity / 2,000-event feature log (not a public dataset); seed 20261224 | PlatformState + PointInTimeFeatureStore (in-process memory store); seed 20261224 | 0.19 s | Read p50 0.0249 ms, p95 0.0403 ms, p99 0.0985 ms; write 75.1 ms for 2,000 events; future leaks 0; latest-event mismatches 0; parity mismatches 0 | Not computed (microbenchmark) | KEEP as synthetic PIT correctness and latency evidence; not a production capacity result | 53f93e4ec6e69fc82aad3ee8d8b625e7396de9ac5cd16820db0a68ad6d8df65c |
| S1 Serving benchmark | Exact NumPy vs FAISS flat/HNSW/IVF retrieval and end-to-end engine latency/recall on the real MovieLens catalog metadata. | Exact NumPy cosine; exact-engine end-to-end | FAISS flat/HNSW/IVF adapters; vectorised exact top-k; engine heap top-quota selection | MovieLens-32M catalog metadata (87,585 items, 19-d genres), 100 queries, 30 engine calls | ExactEmbeddingBackend, FaissEmbeddingBackend; seed 20261224 | 76.0 s | exact 1.89 ms/query; flat recall 0.7088 strict / 1.0000 tie-aware; HNSW tie-aware 0.1439; IVF tie-aware 0.9192; engine p50 exact 646.4 ms vs HNSW 538.6 ms | Not computed (single-process latency benchmark) | KEEP vectorised exact NumPy as default; KEEP FAISS as optional adapter; DISCARD default HNSW/IVF for this duplicate-heavy 19-d workload; engine Python overhead remains open | 7084b51910ca62a3888fdcb5dd6c6b14dd05f44bf836c094106220c48cd87313 |

## Notes

- Single seed (7) for ML, KuaiRec and OBD-reference runs; seed 20261224 for the
  serving and feature microbenchmarks. Only the LambdaMART comparisons have a
  paired bootstrap interval; all other intervals are not computed and must not
  be quoted.
- Runtime values are runner wall-clock seconds from a shared CPU-only sandbox.
- `results.json` hashes are SHA-256 of the exact evidence files used to generate
  the ten upgrade reports; the files are committed under
  `research/experiments/upgrade-*`,
  `research/experiments/serving-bench-20261224/` and
  `research/experiments/feature-bench-20261224/`.
- "KEEP" means kept as validation evidence or as an evaluated option, not a
  final-test or production claim. "DISCARD" means not chosen as a default or
  configuration under the measured evidence.

> **Release-candidate note (2026-12-24):** the experimental results above were
> not rerun or changed. The benchmark toolkit now records a hash-chained
> final-test reservation before scoring in all seven real-data runners and
> finalizes it with the artifact hash; `verify_artifacts.py` reports 58
> disclosed post-run code-hash drift entries (including `csbench/lock.py` and
> the runner files) and still verifies the 10 frozen final artifacts unchanged.
> The Studio Recommendations form now exposes freshness and repetition/decay
> controls alongside the existing API; see `docs/FINAL_RELEASE_REPORT.md`.
