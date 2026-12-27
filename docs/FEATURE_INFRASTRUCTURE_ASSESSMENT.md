# Feature Infrastructure Assessment (2026-12-24)

## Current CausalStream feature layer

- The point-in-time (PIT) feature store enforces `event_ts <= as_of_ts` on every
  read and is covered by leakage and parity tests (`tests/test_canonical_eval.py`,
  `tests/test_ingestion.py`, `tests/test_model_parity.py`).
- GET `/v1/features` and POST `/v1/features/query` expose feature contracts and
  point-in-time lookups; durable feature history and replay are covered in
  `docs/MODEL_SERVING_PARITY_REPORT.md` and `docs/DATA_AND_FEATURE_GOVERNANCE.md`.
- Training/serving parity for the native ranker is validated by
  `tests/test_model_parity.py` and reported in `docs/MODEL_SERVING_PARITY_REPORT.md`.

## Feast assessment

| Question | Finding |
| --- | --- |
| Fit with CausalStream | Feast provides a registry, offline/online stores, materialization, push serving and historical retrieval. CausalStream already enforces event-time PIT reads in-process and exposes feature contracts/history APIs. |
| New capability needed now | No blocking gap was demonstrated in this upgrade. External online/offline parity, multi-replica materialization and registry versioning would matter for a distributed deployment, not for the current single-process evaluation platform. |
| Operational cost | Adds pandas/pyarrow/dask/FastAPI/protobuf stack and a separate registry/materialization service; Python >= 3.11. |
| Security | Public advisory CVE-2026-18948: critical dill-UDF remote code execution in versions < 0.67.0; older registry deserialization issue < 0.63.0. Any future adoption must pin a fixed release and disable untrusted UDF loading. |
| Decision | **Assessed, not integrated.** No Feast dependency was added to `pyproject.toml`. |

## Measured service performance

### Point-in-time feature read microbenchmark (synthetic, in-process)

- Script: `research/benchmarks/bench_features.py`; results:
  `research/experiments/feature-bench-20261224/results.json`.
- Workload: synthetic 2,000 events over
  200 entities (schema `score: float`, `tier: int`,
  `max_age_s=None`, seed 20261224), bound with
  `PlatformState.set_feature_contract`, written with `write_features`, and read
  through `query_feature` (serving mode, 1,000 queries)
  using the in-process memory store; no HTTP layer, concurrency or external
  online store.
- Write: 2,000 events in 75.1 ms
  (26,633 events/s).
- Read latency (serving mode): p50 0.0249 ms,
  p95 0.0403 ms,
  p99 0.0985 ms;
  mean 0.0459 ms.
- Correctness checks on those queries: 1,000 / 1,000
  returned `status=ok`; future leaks = 0;
  latest-event mismatches = 0;
  `as_of` training-mode parity = 20
  / 20 checks; pre-history query
  returned `status=missing` with
  `degraded=true`.
- These numbers characterize this small synthetic single-process workload only.
  They exclude network, auth, serialization, concurrent writers and an external
  online store, and are not a capacity plan or a Feast comparison.
- No historical range-query or feature-history replay latency benchmark was added;
  only point-in-time serving reads and `as_of` parity were timed.

### Other feature and retrieval service facts

- Index freshness and retrieval-backend health are exposed via
  `GET /v1/recommendations/retrieval/status` and `GET /v1/ops/retrieval`
  (version, backend, build time, age, item-item and transition edges) from a
  tenant index attached with `PlatformState.set_retrieval_index` or
  `load_retrieval_index`; the artifact persists in the tenant snapshot.
- CausalStream recomputes profiles from visible events at request time; the
  serving benchmark in `RECOMMENDATION_SERVING_BENCHMARK.md` covers candidate
  retrieval and end-to-end recommendation only and does not measure feature reads.

## Gaps and recommended next steps

1. Extend the feature benchmark to concurrent writers, the HTTP layer, an
   external online store, historical range/prefix queries and memory profiling.
2. Add a feature-lineage response for the new retrieval-index artifact
   (source hash, protocol, build timestamp already exist; training rows and
   feature-builder version are recorded in metadata when supplied).
3. Re-evaluate Feast or a lightweight local registry only if distributed
   training/serving parity or multi-service materialization becomes a
   requirement; pin fixed versions and run a security review first.
