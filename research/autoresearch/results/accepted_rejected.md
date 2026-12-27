# Accepted and Rejected Experiments

Experiment: `exp-004-full-idcg` · commit `5a31a03f3683761d2e6474c0863695bbf8e90845` · status `SYNTHETIC` · created 2026-12-24T02:01:36.894840+00:00

Protocol: 60 users, 120 items, embedding dim 8, 6 categories, k=10, top_k_retrieve=50, per-user temporal holdout 0.25. Seeds: 7, 13, 42, 101, 2024 (diagnostic affinity-only: 7, 42, 2024). Paired 95% intervals are bootstrap over evaluated users pooled across seeds (2000 resamples, seed 20261224).

| Variant | NDCG@10 | Cosine | Delta vs default | Keep/discard | Why |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `default_multi_objective` | 0.1917 | 0.1329 | 0.0000 [0.0000, 0.0000] | reference | reference; engine.evaluate parity max_abs_diff=0.00e+00 |
| `legacy_weight_dilution` | 0.1829 | 0.1329 | -0.0088 [-0.0179, 0.0006] | discard | diagnostic |
| `no_repetition_suppression` | 0.1390 | 0.1329 | -0.0527 [-0.0637, -0.0425] | discard | diagnostic |
| `relevance_only` | 0.2218 | 0.1329 | 0.0301 [0.0047, 0.0551] | keep | diagnostic; engine.evaluate parity max_abs_diff=0.00e+00 |
| `relevance_no_rerank` | 0.2248 | 0.1329 | 0.0331 [0.0078, 0.0590] | keep | diagnostic |
| `relevance_full_pool` | 0.2218 | 0.1329 | 0.0301 [0.0053, 0.0543] | keep | diagnostic |
| `pure_cosine_scorer` | 0.1883 | 0.1329 | -0.0034 [-0.0337, 0.0223] | discard | diagnostic |
| `affinity_only_scorer` | 0.1995 | 0.1313 | 0.0275 [-0.0104, 0.0646] | discard | diagnostic |

## Relevance-weight sensitivity

Default ratio among the other objectives is preserved as the relevance weight changes.

| Relevance weight | NDCG@10 mean | Std across seeds | Cosine mean |
| ---: | ---: | ---: | ---: |
| 0.10 | 0.1153 | 0.0380 | 0.1313 |
| 0.20 | 0.1617 | 0.0544 | 0.1313 |
| 0.30 | 0.1720 | 0.0591 | 0.1313 |
| 0.50 | 0.1908 | 0.0422 | 0.1313 |
| 0.70 | 0.1997 | 0.0417 | 0.1313 |
| 1.00 | 0.2091 | 0.0410 | 0.1313 |

## Notes

- All numbers are synthetic. They test implementation behavior and scientific protocol, not real customer impact.
- `default_multi_objective` is the published benchmark configuration. It is not tuned.
- A `keep` decision means the paired interval versus the default excludes zero. A kept diagnostic still needs a general product rationale before any production change.
