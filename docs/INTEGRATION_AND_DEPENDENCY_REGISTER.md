# Integration and Dependency Register (2026-12-24)

## Production dependency policy

- Core runtime dependencies in `pyproject.toml` are unchanged: `numpy`,
  `pydantic`, `fastapi`, `uvicorn` (plus existing extras for dev, scale, full).
  `uv.lock` is unchanged and `uv lock --check` passes.
- No external research framework was imported into `src/causal_stream/`. FAISS is
  imported lazily inside `FaissEmbeddingBackend`; import failure raises a clear
  `RuntimeError` and the exact NumPy backend remains the default.
- Optional research packages are listed in `research/requirements-optional.txt`
  and were installed into the development virtual environment only for measured
  validation runs. They are not required to run CausalStream or its tests.

## Optional research extras (installed in the dev venv for validation)

| Package | Installed version | Why it is needed | Scope | Dependency status |
| --- | --- | --- | --- | --- |
| faiss-cpu | 1.16.1 | FAISS embedding backend adapter and serving/retrieval benchmark | optional research extra | not in pyproject/uv.lock |
| lightgbm | 4.7.0 | LambdaMART ranking baseline adapter | optional research extra | not in pyproject/uv.lock |
| scikit-learn | 1.10.0 | Installed transitively with LightGBM/OBP; used by OBP reference | optional research extra | not in pyproject/uv.lock |
| scipy | 1.18.1 | Installed transitively; sparse utilities in research environment | optional research extra | not in pyproject/uv.lock |
| obp | 0.4.1 | Open Bandit Pipeline independent OPE reference (validation runner only) | optional research extra | not in pyproject/uv.lock |

Licenses: faiss-cpu MIT; lightgbm MIT; scikit-learn BSD-3-Clause; scipy
BSD-3-Clause; obp Apache-2.0. Specific advisories found for external projects
are documented in `OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`. An exhaustive package
vulnerability scan (for example `pip-audit`) was not run in this upgrade.

## Method registry summary

Total entries: 49.

| Status | Entries |
| --- | --- |
| experimental | 8 |
| external_reference | 16 |
| integrated_adapter | 4 |
| production_approved | 21 |

| Family | Entries |
| --- | --- |
| autonomous_research | 1 |
| bandit | 3 |
| causal_evaluation | 7 |
| experiment | 2 |
| external_model_framework | 6 |
| feature | 2 |
| large_scale_training | 2 |
| ranking | 4 |
| reranking | 4 |
| retrieval | 13 |
| sequential | 3 |
| vector_search | 2 |

Only `production_approved` entries are enabled runtime code paths. `experimental`
entries live in `research/` and `integrated_adapter` entries require optional
dependencies. `external_reference` entries are assessments only.

## Integration surface added

| Surface | Location |
| --- | --- |
| Retrieval artifact, embedding backends, RRF | `src/causal_stream/retrieval_backends.py` |
| Method registry | `src/causal_stream/method_registry.py` |
| Tenant index registration and snapshot persistence | `src/causal_stream/state.py` (`set_retrieval_index`, `load_retrieval_index`) |
| OPE runtime IPS helper (plus existing SNIPS/DR/DRos) | `src/causal_stream/recsys_ranker.py` |
| Engine retrieval index + repetition policies | `src/causal_stream/recommendation.py` |
| Advanced research validation runner | `research/benchmarks/run_movielens_upgrade.py` |
| Serving benchmark runner | `research/benchmarks/bench_serving.py` |
| Feature PIT microbenchmark runner | `research/benchmarks/bench_features.py` |
| Customer endpoints | `GET /v1/methods`, `GET /v1/recommendations/retrieval/status` |
| Ops endpoints | `GET /v1/ops/methods`, `GET /v1/ops/retrieval` |
| Studio | `frontend/src/tabs/MethodsTab.tsx` (tab “Methods & Retrieval”) |
| Ops | `frontend-ops/src/tabs/ModelsTab.tsx` (tab “Models & Indices”) |
| Tests | `tests/test_advanced_platform.py` (registry, artifact, backends, RRF duplicate-id dedupe, repetition policies, unconfigured and configured API/Ops index status, index snapshot round-trip, load from NPZ, foreign-id rejection) |
| Research adapters | `research/benchmarks/csbench/advanced_models.py` |
| Validation runners | `run_movielens_upgrade.py`, `run_kuairec_upgrade.py`, `run_causal_reference.py`, `bench_serving.py`, `bench_features.py` |

## Reproducibility and ledger status

- All new model-quality experiments are validation-only runs on real datasets.
  They write results under `research/experiments/upgrade-*`,
  `research/experiments/serving-bench-20261224/` and
  `research/experiments/feature-bench-20261224/`, not through the final-test
  ledger writer. The 10 previously frozen final-test artifacts and the ledger
  remain unchanged; `research/benchmarks/verify_artifacts.py` still checks them.
- Existing final-test weaknesses (MovieLens/Last.fm engine losses, cross-category
  target-popularity win, low overlap in OBD, partial Criteo shard) are preserved
  in the earlier reports and are not overwritten.
- New results are single-seed validation evidence; they must not be presented
  as final-test findings or claims of superiority over published systems.
- Experiment-level hypotheses, baselines, runtime, metrics, CI availability,
  keep/discard decisions and results hashes are in
  `research/experiments/UPGRADE_VALIDATION_REGISTER.md`.

## Frontend verification status

Both frontends pass `npm run build` (`tsc --noEmit && vite build`). The new tabs
were **not visually inspected** in a browser in this environment; check layout,
focus handling and empty/error states manually before release. Repetition and
diversity settings are configured through the recommendation-experience API;
the Studio tab only displays the supported repetition policy names.
