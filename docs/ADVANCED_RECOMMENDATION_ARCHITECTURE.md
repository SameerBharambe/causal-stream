# Advanced Recommendation Architecture (2026-12-24)

This report describes what was integrated into CausalStream in this upgrade, what
remains a research adapter, and what was assessed but not integrated. All new
model-quality numbers come from validation-only runs on real datasets; no new
method was evaluated on the protected final test, and the existing final-test
artifacts and ledger are unchanged.

## Runtime components added or changed

| Component | File | Role |
| --- | --- | --- |
| Versioned retrieval index artifact | `src/causal_stream/retrieval_backends.py` | Immutable NPZ artifact (`causalstream.retrieval_index.v1`) with popularity, time-aware popularity, CSR item-item neighbor rows, directed transition rows, version, build time, source hash and metadata; validates shapes/finiteness on load and exposes `health()` freshness diagnostics. |
| Embedding backends | `src/causal_stream/retrieval_backends.py` | `ExactEmbeddingBackend` (NumPy cosine) and optional `FaissEmbeddingBackend` (flat, IVF, HNSW) behind one `EmbeddingBackend` protocol; eligibility filtering with exact fallback for selective ANN filters. |
| Hybrid candidate fusion | `src/causal_stream/retrieval_backends.py` | Weighted reciprocal-rank fusion with per-candidate source attribution. |
| Engine retrieval index integration | `src/causal_stream/recommendation.py` | `RecommendationEngine(..., retrieval_index=...)`; `item_item`, `session` and `popularity` sources read the offline index when present (request-local fallback otherwise); results expose `retrieval_index_version`. |
| Tenant index registration and persistence | `src/causal_stream/state.py` | `PlatformState.set_retrieval_index` / `load_retrieval_index` validate item ids against the tenant catalog, attach the artifact, audit the change and persist it inside the tenant snapshot (base64 NPZ, optional snapshot field). The engine factory passes the attached index on every recommendation call. |
| Configurable repetition policy | `src/causal_stream/recommendation.py` | `RerankConfig.repetition_policy` in {`suppress_recent`, `suppress_consumed`, `decay`, `allow`}, optional window, half-life and penalty. Only consumption events (view/click/cart/conversion/purchase) count; impressions never suppress. Repetition and diversity settings are configured through the recommendation-experience API; the Studio tab displays the policy list read-only. |
| Unified method registry | `src/causal_stream/method_registry.py` | 49 entries with family, status, task/dataset compatibility, schemas, interfaces, protocol, hardware, latency/memory profile, artifact version, dependencies, license, reproduction status, evidence and limitations. Statuses: production_approved, native, integrated_adapter, experimental, external_reference. |
| API surface | `src/causal_stream/api.py`, `src/causal_stream/internal_api.py`, `src/causal_stream/state.py` | `GET /v1/methods`, `GET /v1/recommendations/retrieval/status`, `GET /v1/ops/methods`, `GET /v1/ops/retrieval` (all authenticated; Ops routes require the staff key). |
| Studio and Ops | `frontend/src/tabs/MethodsTab.tsx`, `frontend-ops/src/tabs/ModelsTab.tsx` | Studio shows the registry, status definitions, tenant retrieval configuration, index freshness and the read-only list of supported repetition policies (no UI editor for repetition or diversity settings). Ops shows the registry and per-tenant index health without fabricated metrics. |

## Request flow (retrieval → ranking → re-ranking)

1. The tenant catalog and point-in-time profile are built exactly as before.
2. Each configured candidate source produces a ranked list over eligible items.
   With a retrieval index, `item_item` uses offline cosine neighbor rows,
   `session` uses directed transition rows, `popularity` can use time-aware
   decayed counts, and `two_tower` uses the configured embedding backend
   (exact NumPy by default, FAISS when explicitly supplied).
3. Candidates are merged and deduplicated, then scored by the existing
   multi-objective scorer. Predicted scores remain predicted signals, not
   incremental business outcomes.
4. The repetition policy filters or penalizes consumed items, then hard
   constraints (availability, eligibility, price, sponsor cap, category/seller
   caps) and greedy MMR or xQuAD diversity selection produce the slate.
5. The result carries source contributions, funnel counts, constraints applied,
   model/policy provenance and the retrieval index version.

## What is production-approved vs research-only

- **Production-approved and unit-tested:** index artifact loading and search,
  exact NumPy backend, RRF helper (duplicate ids within one source are ignored
  after first occurrence), engine index integration, tenant index registration
  and snapshot persistence, all four repetition policies, registry/API/Ops
  endpoints. See `tests/test_advanced_platform.py`.
- **Optional integrated adapters (not core dependencies, not required at runtime):**
  FAISS (`FaissEmbeddingBackend`, status `integrated_adapter`, adapter unit-tested;
  measured benchmark showed no gain over vectorised exact NumPy on the 19-d
  duplicate-heavy benchmark matrix) and Open Bandit Pipeline (status
  `integrated_adapter`; imported only by the optional validation comparison
  script, never by runtime code).
- **Research-only reference implementations (`research/benchmarks/csbench/advanced_models.py`):**
  true-cosine ItemKNN full-catalog top-K, light Item-item/LightGCN, compact
  GRU4Rec, BERT4Rec and LightGBM LambdaMART adapters. They are not imported by
  runtime code and are not dependencies of the core package.
- **External references, not integrated:** RecBole (1.x/2.0/3.0/GNN), Microsoft
  Recommenders, SASRec.pytorch, TorchRec, Merlin, Qdrant, Vespa, EconML,
  CausalML, Vowpal Wabbit, Feast and autoresearch. See
  `OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`.

## Measured evidence (validation only)

| Dataset | Metric | Prior engine in harness | Upgraded engine in harness |
| --- | --- | --- | --- |
| MovieLens-32M validation, 50 users | NDCG@10 | 0.0414 | 0.0506 |
| MovieLens-32M validation, 50 users | retrieval Recall@50 | 0.0557 | 0.1524 |
| MovieLens-32M validation, 50 users | all-time repetition violations / 500 slots | 140 | 0 |
| KuaiRec v2 validation, 50 users | NDCG@10 | 0.0019 | 0.0130 |
| KuaiRec v2 validation, 50 users | retrieval Recall@50 | 0.0026 | 0.0250 |
| KuaiRec v2 validation, 50 users | all-time repetition violations / 500 slots | 301 | 0 |

Details, negative results and limitations are in `RETRIEVAL_ENGINE_EVALUATION.md`,
`RANKING_MODEL_COMPARISON.md`, `SEQUENTIAL_RECOMMENDATION_REPORT.md`,
`SLATE_OPTIMIZATION_REPORT.md` and `RECOMMENDATION_SERVING_BENCHMARK.md`.

## Limitations of this upgrade

- The upgraded engine was measured on validation data only. A protected
  final-test run of the new protocol would need a new protocol ID and ledger key;
  it was deliberately not consumed in this upgrade.
- One seed (7) was used for the new validation experiments; no seed-level
  confidence interval exists for the upgraded retrieval/ranking results.
- LightGCN was evaluated on KuaiRec only; it was not trained on MovieLens-32M
  because compact CPU propagation over 32M interactions exceeded the local
  time budget. No GPU was available for TorchRec/Merlin evaluation.
- Content-feature matrices for MovieLens/Amazon/KuaiRec remain outside the
  final-test ledger key, as documented in `KNOWN_LIMITATIONS.md`.
- The Studio/Ops additions compile and build, but were not visually inspected
  in a browser in this environment (no working browser backend).
- No new validation runs were made on Amazon Reviews 2023, Last.fm 2K or Criteo
  in this upgrade; their results remain the earlier frozen artifacts.
- Multi-objective tradeoff changes and contextual bandit policies were not newly
  measured in this upgrade. The new evidence covers retrieval, ranking,
  sequential baselines, slate repetition, OPE estimator agreement, feature PIT
  reads and serving latency.
- Feature lookup latency was measured only as a synthetic in-process
  microbenchmark (see `FEATURE_INFRASTRUCTURE_ASSESSMENT.md`), not under HTTP
  load, concurrency or an external online store.
