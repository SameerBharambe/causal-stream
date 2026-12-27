# Open-Source Reference Integration (2026-12-25)

This report records the attachment, inspection and integration decision for 21 open-source
reference repositories requested for the CausalStream production-quality uplift. Every
repository was cloned into an isolated, ephemeral workspace outside the product tree,
pinned to an exact commit, and inspected from that checkout. No reference source was
vendored into this repository, and no reference was added to the production dependency
tree.

**Claim boundary.** This is a source and metadata inspection, not a benchmark of the
referenced systems and not a security audit of them. Upstream test suites and builds were
not executed from the pinned checkouts (the workspace has Python 3.12, Node/npm and g++
but no Go, Rust, Java/Maven or CMake toolchain, and no GPU). Where a reference is described
as integrated, it is already an optional adapter or development tool in CausalStream, as
cited below. Vulnerability data is a point-in-time OSV query on 2026-12-25 and is not
exhaustive. Machine-readable pins and per-repository notes are in
[`research/references.lock.json`](../research/references.lock.json).

## 1. Method

- **Workspace:** `/tmp/causalstream-references` (ephemeral, not committed).
- **Retrieval:** per repository, `git clone --depth 1 --filter=blob:none --no-checkout
  https://github.com/<owner>/<repo>.git`, followed by `git ls-tree`, `git show HEAD:<path>`
  and `git ls-remote --tags --refs` from the pinned checkout. Blobs were fetched lazily on
  read; no full working tree was checked out for large repositories.
- **Pin verification:** `git rev-parse HEAD` and `git log -1 --format=%cI` at the clone
  date (2026-12-25); the commit SHA, date and resolved GitHub repository are recorded for
  every entry in `research/references.lock.json`.
- **Metadata:** GitHub REST `/repos/{owner}/{repo}` on 2026-12-25 for archived status,
  last push, stars, open issues, default branch and API license signal; license files were
  read directly because GitHub's license detector reports `NOASSERTION` for several
  repositories with compound or non-standard license text.
- **Advisories:** OSV API (`https://api.osv.dev/v1/query`) on 2026-12-25 for the package
  names below, plus direct lookup by CVE/GHSA identifier where a record was not returned by
  package-name query. Package-name queries are ecosystem-specific; Vespa, Qdrant, the
  Merlin meta repository and the OpenFeature specification have no matching package query
  and were not deployed.
- **CausalStream surfaces compared:** `src/causal_stream/retrieval_backends.py`,
  `src/causal_stream/recsys_ranker.py`, `src/causal_stream/lakehouse.py`,
  `src/causal_stream/monitoring.py`, `src/causal_stream/observability.py`,
  `src/causal_stream/method_registry.py`, `src/causal_stream/tracing.py` (worktree addition
  in this uplift), `research/benchmarks/run_causal_reference.py`, `frontend/package.json`,
  and the existing reports `OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`,
  `INTEGRATION_AND_DEPENDENCY_REGISTER.md` and `CAUSAL_METHODS_VALIDATION.md`.
- **Not done here:** no upstream suite/build was run; no reference model was trained; no
  performance benchmark of a reference system was run; no inspection of every file in the
  large repositories (Vespa has ~22,800 files, Playwright ~3,100, Trivy ~3,500, Feast
  ~3,300, Vowpal Wabbit ~3,275, OpenTelemetry Collector ~3,050, Qdrant ~2,950).

## 2. Decision summary

| Decision | Count | Repositories |
| :--- | ---: | :--- |
| **Adopt** | 3 | Trivy (external tool), Playwright (dev tool), axe-core (dev tool) |
| **Adapt** | 4 | FAISS (optional retrieval adapter), zr-obp (OPE reference), OpenTelemetry Collector (OTLP contract), OpenTelemetry Python (tracing semantics) |
| **Benchmark only** | 4 | RecBole, Microsoft Recommenders, EconML, Grafana k6 |
| **Defer** | 7 | TorchRec, NVIDIA Merlin, NVIDIA Merlin Models, CausalML, Vowpal Wabbit, Evidently, OpenFeature spec (design reference only; no adapter built) |
| **Reject** | 3 | Vespa, Qdrant, Feast |

| Repository | Pinned commit | Commit date | License | Latest tag seen | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RUCAIBox/RecBole | `413e7b8652f8` | 2026-12-24 | MIT | v1.2.1 | Benchmark only |
| microsoft/recommenders (resolved to recommenders-team/recommenders) | `cc47866b0599` | 2026-11-05 | MIT | 1.2.1 | Benchmark only |
| facebookresearch/faiss | `b5f564c3caf1` | 2026-12-23 | MIT | v1.16.1 | Adapt |
| meta-pytorch/torchrec | `972073f92b0b` | 2026-12-23 | BSD-3-Clause | v2026.12.14.00 | Defer |
| NVIDIA-Merlin/Merlin | `37eee9a2952f` | 2026-07-21 | Apache-2.0 | v24.06.00 | Defer |
| NVIDIA-Merlin/models | `eb1e54196a64` | 2024-04-25 | Apache-2.0 | v23.12.00 | Defer |
| vespa-engine/vespa | `c8ddfca2889e` | 2026-12-23 | Apache-2.0 | v8.806.16 | Reject |
| qdrant/qdrant | `59dc45d1027f` | 2026-12-21 | Apache-2.0 | v1.21.0 | Reject |
| st-tech/zr-obp | `8cbd5fa4558b` | 2022-11-04 | Apache-2.0 | 0.5.5 | Adapt |
| py-why/EconML | `0a42032ece0e` | 2026-11-20 | MIT (LICENSE file) | v0.17.1 | Benchmark only |
| uber/causalml | `79de11398a8c` | 2026-12-23 | Apache-2.0 (LICENSE file) | v0.18.0 | Defer |
| VowpalWabbit/vowpal_wabbit | `00196b35f63b` | 2026-09-28 | BSD-3-Clause (LICENSE text) | 9.11.9 (`version.txt`) | Defer |
| feast-dev/feast | `6a108df7cb8d` | 2026-12-24 | Apache-2.0 | v0.69.0 | Reject |
| evidentlyai/evidently | `34771fe41c08` | 2026-09-11 | Apache-2.0 | v0.7.23 | Defer |
| open-telemetry/opentelemetry-collector | `b9b1982ddf5d` | 2026-12-23 | Apache-2.0 | v1.73.0 | Adapt |
| open-telemetry/opentelemetry-python | `1ff117a4037c` | 2026-12-24 | Apache-2.0 | v1.46.2 | Adapt |
| aquasecurity/trivy | `f698ead61906` | 2026-12-24 | Apache-2.0 | v0.77.0 | Adopt |
| microsoft/playwright | `d1e04e6a1238` | 2026-12-24 | Apache-2.0 | v1.66.1 | Adopt |
| dequelabs/axe-core | `a2d21d2becd4` | 2026-12-17 | MPL-2.0 | v4.14.1 | Adopt |
| grafana/k6 | `b1c03a003d43` | 2026-12-23 | **AGPL-3.0** | v2.4.0 | Benchmark only |
| open-feature/spec | `1a20275d6084` | 2026-12-17 | Apache-2.0 | v0.9.0 | Defer |

Full 40-character SHAs, resolved URLs, inspected paths, per-repository OSV results and
dependency notes are in `research/references.lock.json`. Vowpal Wabbit's Git tags are not a
clean numeric sequence (the newest numeric-filtered tag was `v8.0.0`, while `version.txt`
at HEAD is 9.11.9); the pinned commit is authoritative.

## 3. Recommendation and ranking

### RUCAIBox/RecBole — Benchmark only

- **Pinned:** `413e7b8652f8746b203fb1306a680a880e698b15` (2026-12-24); setup.py version
  1.2.1; MIT. Active repository (4,642 stars, 353 open issues, pushed 2026-12-24).
- **Studied:** README, LICENSE, `setup.py`, `requirements.txt`, and the
  `recbole/model/` tree with general, sequential (`bert4rec`, `gru4rec`, `sasrec`-style
  and other sequence models), context-aware and knowledge-aware model families; training
  and evaluation modules (`recbole/trainer`, `recbole/evaluator`) and `tests/`.
- **Dependencies and limits:** `torch>=1.10.0`, `numpy>=1.17.2`, `scipy>=1.6.0`,
  `hyperopt==0.2.5`, `ray>=1.13.0,<=2.6.3`, `tensorboard`, `thop`, `plotly` and others.
  The Ray and Hyperopt pins conflict with the Python 3.12 environment and were not
  installed. Evaluation is model-training centric; there is no bandit/OPE or
  propensity-logging policy workflow in the inspected tree.
- **CausalStream comparison:** CausalStream already has a method registry and compact
  in-repo baselines (item KNN, BPR-MF, LightGCN, SASRec/GRU4Rec/BERT4Rec/EASE^R variants)
  under `research/benchmarks/csbench` and its own frozen real-data protocol. RecBole is a
  useful model taxonomy and baseline reference, not a serving component.
- **Decision and rationale:** Benchmark only. Importing it would pull a heavy training
  framework into a product whose research baselines are deliberately small, reproducible
  and protocol-bound. No code was copied or installed.
- **Verification:** inspection only; upstream tests not run (pins conflict; no isolated
  environment built). OSV query for PyPI `recbole` returned 0 records on 2026-12-25.
- **Follow-up:** If a new baseline family is needed, port one model definition into
  `research/benchmarks/csbench` under the shared protocol instead of importing RecBole.

### microsoft/recommenders — Benchmark only

- **Pinned:** `cc47866b0599721f8544d1cc850a5a1db091acb3` (2026-11-05); tag 1.2.1; MIT.
  The requested URL resolves to `recommenders-team/recommenders` (22,047 stars, pushed
  2026-12-22).
- **Studied:** README, LICENSE, SECURITY.md, `pyproject.toml`, `recommenders/models/`
  (SAR, LightGBM, Vowpal Wabbit, NCF, news recommendation, SASRec, wide-and-deep, RLRMC,
  geoimc and others), `recommenders/evaluation/` (Python and Spark evaluation),
  `recommenders/datasets/`, `recommenders/tuning/`, `utils/` and `tests/`.
- **Dependencies and limits:** Broad optional stacks include Spark, TensorFlow, PyTorch
  and Vowpal Wabbit; it is largely notebook-and-utility oriented and has no single runtime
  architecture. A Git-range advisory, CVE-2026-95928 (published 2026-09-23), covers
  `pickle.load` in `mind_iterator.py`; `last_affected` is commit
  `5c862afa751f53559b5ad98b92e098760f530ad8`, and the pinned HEAD is later. The PyPI
  package-name query returned 0 records.
- **CausalStream comparison:** CausalStream's baseline suite already covers popularity,
  item-item KNN, BPR-MF, sequential and neural baselines on the shared protocol. The
  Microsoft repository is an algorithm and evaluation cross-check.
- **Decision and rationale:** Benchmark only. No runtime dependency and no code reuse;
  copying notebook code would require a separate license and review step.
- **Verification:** inspection only; upstream tests not run (heavy extras not installed).
  OSV records noted above.
- **Follow-up:** Keep as a benchmark reference; check any utility before copying rather
  than adding the package.

### facebookresearch/faiss — Adapt (already integrated as an optional adapter)

- **Pinned:** `b5f564c3caf134ca3a48bf52fd4d3200031829b1` (2026-12-23); tag v1.16.1; MIT.
  42,179 stars, pushed 2026-12-24.
- **Studied:** README, LICENSE, `pyproject.toml` (`requires-python >=3.10`),
  `CMakeLists.txt`, `faiss/Index.h`/`Index.cpp` class hierarchy, `benchs/`, `tests/`,
  `c_api/` and `contrib/`. The library is C++ with Python wrappers over flat, IVF and
  graph-based ANN indexes plus clustering, quantisation and evaluation utilities.
- **CausalStream comparison:** `src/causal_stream/retrieval_backends.py` defines the
  backend protocol, `ExactEmbeddingBackend`, `RetrievalIndexArtifact` and
  `FaissEmbeddingBackend` (lazy import; `IndexFlatIP`, `IndexIVFFlat` with `nprobe`,
  `IndexHNSWFlat`). FAISS is optional and the exact NumPy backend is the default. The
  development environment has `faiss-cpu` 1.16.1 installed as an optional research extra
  (not a core dependency); prior benchmark evidence on the small duplicate-heavy matrix
  showed no gain over vectorised exact search.
- **Decision and rationale:** Adapt. Keep the adapter and exact fallback; do not make
  FAISS a mandatory dependency or change the default without measured recall and latency
  benefit.
- **Verification:** source inspection; upstream tests not built. OSV query for PyPI
  `faiss-cpu` returned 0 records. The installed wheel and the latest tag are both 1.16.1;
  the pinned checkout HEAD is a later commit than that tag.
- **Follow-up:** Any ANN-default change must report Recall@K loss, build time, index size,
  latency and memory against exact search.

### meta-pytorch/torchrec — Defer

- **Pinned:** `972073f92b0b75d8c9f4e8ed1d6d87071cda45d6` (2026-12-23);
  `version.txt` 1.11.0a0; BSD-3-Clause. Active (pushed 2026-12-23).
- **Studied:** README, LICENSE, `version.txt`, `pyproject.toml`; `torchrec/` modules
  (distributed, modules, models, inference, sparse, optim, quant), planner estimator
  sources under `torchrec/distributed/planner/estimator/`, `test/` and `examples/`.
  TorchRec provides sharded embedding tables, planners, two-tower/DLRM primitives and
  distributed training/inference.
- **Dependencies and limits:** GPU-centric (CUDA/FBGEMM-GPU); requires a matching
  PyTorch stack. CausalStream runs CPU-only PyTorch/NumPy serving; there is no sharded
  embedding-table workload at current catalog sizes.
- **Decision and rationale:** Defer as an optional scale-out integration. It is the
  appropriate reference if embedding volume later exceeds single-process memory, but it
  has no value in the default install and would conflict with the CPU environment.
- **Verification:** inspection only; upstream tests not run (no GPU, pinned checkout not
  built). OSV query for PyPI `torchrec` returned 0 records.
- **Follow-up:** Document a scale-out boundary (embedding sharding) behind an optional
  adapter if needed; keep it out of core dependencies.

### NVIDIA-Merlin/Merlin — Defer

- **Pinned:** `37eee9a2952f201353005c612a8e0e965ba69aad` (2026-07-21); tag v24.06.00;
  Apache-2.0. 921 stars, last push 2026-07-22.
- **Studied:** README, LICENSE, `setup.py`, `setup.cfg`, `requirements.txt`, `tests/`,
  `ci/`, `docker/`, `docs/` and `examples/`. At this commit the root repository is a
  meta/integration project describing component libraries (NVTabular, Merlin core,
  HugeCTR, models) with GPU containers, CI scripts and examples; the core library source
  is in sibling repositories.
- **Dependencies and limits:** CUDA/GPU stack with NVIDIA containers; no CPU-only value
  for CausalStream. The repository is less active than the other NVIDIA references (last
  push July 2026, 219 open issues).
- **Decision and rationale:** Defer. It would add GPU infrastructure and operational
  complexity without a measured CPU bottleneck. If a GPU training stack is scoped later,
  evaluate the component libraries directly rather than this meta repository.
- **Verification:** inspection only; no upstream tests (GPU containers not available).
  No OSV package query maps to the meta repository; it is not deployed.
- **Follow-up:** None for this release.

### NVIDIA-Merlin/models — Defer

- **Pinned:** `eb1e54196a64a70950b2a7e7744d2150e052d53e` (2024-04-25); tag v23.12.00;
  Apache-2.0. 304 stars, **last push 2024-05-04**, 159 open issues.
- **Studied:** README, LICENSE, `pyproject.toml`, `setup.py`, `merlin/models/` (TF
  backends, config, loader, implicit and LightFM models), `docs/` and `tests/`. It is a
  model zoo spanning classic and deep recommenders (DLRM, DCN, MMoE, two-tower, etc.) on
  TensorFlow/PyTorch.
- **Dependencies and limits:** Old TensorFlow/PyTorch/Merlin pins and GPU focus; inactive
  since 2024 with many open issues.
- **Decision and rationale:** Defer (effectively do not adopt). CausalStream's compact
  neural ranker and research baselines already capture the relevant DLRM/MMoE/two-tower
  ideas without a stale dependency stack.
- **Verification:** inspection only; upstream tests not run. OSV query for PyPI
  `nvidia-merlin-models` returned 0 records.
- **Follow-up:** Use only as a model-zoo reference if a TF baseline is ever required.

### vespa-engine/vespa — Reject (for this architecture)

- **Pinned:** `c8ddfca2889e7c4a358f462e1c7b55a9ff12678d` (2026-12-23); `VERSION` 8.0.0;
  tag v8.806.16; Apache-2.0. Very active (pushed 2026-12-24, 7,223 stars, 291 open issues).
- **Studied:** README, LICENSE, ATTRIBUTIONS.md, SECURITY.md, `CMakeLists.txt`, `pom.xml`,
  `searchlib/`, `container-search/`, `document/`, `indexinglanguage/`, `model-evaluation/`
  and `config-model/`. Vespa is a Java/C++ distributed search and ranking cluster with
  tens of thousands of files, configuration models, streaming search, ranking
  expressions/ML and document processing.
- **Dependencies and limits:** Requires JVM/CMake build and a multi-node operational
  footprint; no Java/Maven/CMake toolchain in this workspace. Introducing it would create
  a second retrieval/ranking source of truth next to CausalStream's in-process retrieval,
  ranker and lock-free C++ ring.
- **Decision and rationale:** Reject for the current release. Current catalog sizes and
  benchmark scopes do not justify a distributed search cluster; a dedicated serving team
  and a measured filtered-ANN requirement would be prerequisites to revisit.
- **Verification:** inspection only; upstream tests not run (toolchains absent). Not
  deployed; third-party advisories were not queried for an unused component.
- **Follow-up:** Re-evaluate only for very-large-catalog filtered retrieval behind the
  existing `EmbeddingBackend`/retrieval protocol boundary.

### qdrant/qdrant — Reject (for this release)

- **Pinned:** `59dc45d1027ff33546093a6448b28a53d719544b` (2026-12-21); `Cargo.toml`
  1.21.0; tag v1.21.0; Apache-2.0. Very active (pushed 2026-12-25, 36,182 stars, 958 open
  issues).
- **Studied:** README, LICENSE, `Cargo.toml`, `lib/` (segment, shard, storage,
  quantization, sparse, collection, posting lists, WAL), `src/` (startup, settings,
  migrations, snapshots, gRPC), `tests/`, `openapi/` and `docs/`. Qdrant is a Rust
  filterable HNSW vector database service with payload filtering, quantization and
  distributed deployment features.
- **Dependencies and limits:** External Rust service and network endpoint, with its own
  authentication, snapshot, migration and upgrade lifecycle. No `SECURITY.md` was observed
  at the repository root; Rust toolchain/cargo is absent, so it was not built or run.
  It would duplicate vector storage and consistency/tenant semantics already handled by
  CausalStream artifacts and the existing backend protocol.
- **Decision and rationale:** Reject for this release. At current catalog sizes the
  in-process exact backend and optional FAISS adapter suffice; an external vector database
  adds operational and security surface without measured retrieval benefit here.
- **Verification:** inspection only; upstream tests not run (cargo absent). Not deployed;
  no OSV package query applies and no service scan was performed.
- **Follow-up:** Revisit behind the `EmbeddingBackend` protocol only if filtered,
  multi-tenant ANN at large scale is required, with an endpoint-auth/network threat review.

## 4. Causal evaluation and decision intelligence

### st-tech/zr-obp (Open Bandit Pipeline) — Adapt (reference-validated)

- **Pinned:** `8cbd5fa4558b7ad2ba4781546d6604e4cc3e07c4` (2022-11-04); pyproject version
  0.5.5; Apache-2.0. Last push 2024-06-03; 725 stars, 34 open issues.
- **Studied:** README, LICENSE, `pyproject.toml`, `setup.py`, `obp/ope/estimators.py`
  (classes `InverseProbabilityWeighting`, `SelfNormalizedInverseProbabilityWeighting`,
  `DirectMethod`, `DoublyRobust`, `SelfNormalizedDoublyRobust`, `SwitchDoublyRobust`,
  `DoublyRobustWithShrinkage`, sub-Gaussian and balanced variants, replay method),
  `obp/ope/estimators_slate.py`, `obp/ope/estimators_multi.py`, `obp/policy/`,
  `obp/dataset/` and `tests/`. The DRos class documents
  `w_o = lambda * w / (w^2 + lambda)`; Switch-DR uses `w` when `w <= tau`, else 0.
- **Dependencies and limits:** The pinned pyproject requires Python
  `>=3.7.1,<3.10`, `torch ^1.9`, `scikit-learn 1.0.2`, `numpy ^1.21`, `scipy 1.7.3` and
  old pandas; it cannot be installed into the Python 3.12 environment. The earlier
  project validation used the optional PyPI wheel `obp` 0.4.1 in the dev environment.
- **CausalStream comparison and local check:** `src/causal_stream/recsys_ranker.py`
  implements IPS, SNIPS, DR, DRos and Switch-DR plus support diagnostics (overlap, ESS,
  max weights), bootstrap/paired comparisons and a promotion gate. On 2026-12-25 a fixed
  200-row synthetic fixture (seed 7) was scored with CausalStream `evaluate_ope` and
  installed `obp` 0.4.1; IPS, SNIPS, DM, DRos and Switch-DR (`tau=10`) agreed to floating
  point rounding (<1e-16), as shown in section 8. The earlier real Open Bandit Dataset
  validation (194,057 rows; `docs/CAUSAL_METHODS_VALIDATION.md`) is preserved unchanged.
- **Decision and rationale:** Adapt. Keep OBP as an independent reference and optional
  research dependency; do not add it to runtime dependencies because the pinned source is
  incompatible with Python 3.12 and stale.
- **Verification:** partial external check only (see section 6); upstream repo suite not
  run. OSV query for PyPI `obp` returned 0 records.
- **Follow-up:** Extend agreement checks to slate OPE if slate estimators become runtime
  features; keep the optional wheel pinned in `research/requirements-optional.txt`.

### py-why/EconML — Benchmark only

- **Pinned:** `0a42032ece0e6d662d32dc135713422604a8e49e` (2026-11-20); tag v0.17.1;
  MIT per LICENSE file (`requires-python >=3.10`). Active (pushed 2026-12-21, 4,889
  stars, 438 open issues).
- **Studied:** README, LICENSE, `pyproject.toml`, `econml/dml/` (DML, R-learner, causal
  forest), `econml/dr/`, `econml/metalearners/`, `econml/policy/` (DR policy tree/forest),
  `econml/inference/`, `econml/tests/` and `monte_carlo_tests/`. It estimates
  treatment-effect heterogeneity and policies from observational/experimental data.
- **Dependencies and limits:** numba, scipy, scikit-learn, sparse, joblib, statsmodels,
  pandas, shap, lightgbm, graphviz and packaging. It is not a logged-bandit OPE library
  and does not replace propensity-based policy evaluation; its policy learners target
  treatment assignment, not ranked recommendation logs.
- **Decision and rationale:** Benchmark only. Use as an offline methodology reference for
  DML/DR-learner/CATE validation; CausalStream's `causal_dml.py` remains the native
  treatment-effect implementation and `recsys_ranker.py` remains the OPE implementation.
- **Verification:** inspection only; not installed; upstream tests not run. OSV query for
  PyPI `econml` returned 0 records.
- **Follow-up:** Optional future comparison of native DML with EconML on a shared
  synthetic/semi-synthetic fixture; no runtime integration.

### uber/causalml — Defer

- **Pinned:** `79de11398a8c39f472ae8d7693c3227ddfeb59c2` (2026-12-23); pyproject version
  0.18.0; tag v0.18.0; Apache-2.0 per LICENSE file; `requires-python >=3.11`. Active
  (6,068 stars, 46 open issues).
- **Studied:** README, LICENSE, `pyproject.toml`, `setup.py`, `causalml/inference/meta/`
  (S/T/X/DR/TMLE learners), `causalml/inference/iv/`, `causalml/dataset/`,
  `causalml/feature_selection/` and `tests/`. It focuses on uplift modelling and CATE.
- **Dependencies and limits:** tensorflow, jax, xgboost, lightgbm, pandas, scipy and
  scikit-learn. Uplift/CATE is a different question from logged-bandit policy value.
- **Decision and rationale:** Defer. No validated uplift product use case exists in
  CausalStream and the release should not add TensorFlow/JAX dependencies.
- **Verification:** inspection only; not installed; upstream tests not run. OSV query for
  PyPI `causalml` returned 0 records.
- **Follow-up:** Reconsider only if treatment-effect products are added, via an optional
  adapter and a shared validation fixture.

### VowpalWabbit/vowpal_wabbit — Defer

- **Pinned:** `00196b35f63bcb8a6d66966e2b4cf67d6a2bd335` (2026-09-28); `version.txt`
  9.11.9; BSD-3-Clause per LICENSE text (three clauses, no-endorsement; GitHub API reports
  `NOASSERTION`). Active (pushed 2026-10-15, 8,758 stars, 1 open issue).
- **Studied:** README, LICENSE, `version.txt`, `CMakeLists.txt`, `pyproject.toml`,
  `python/` (bindings, tests, docs including `off_policy_evaluation.md`), `test/`, `utl/`
  and `library/`. It provides online learning, contextual bandit algorithms and
  OPE evaluation tools built on a native C++ core.
- **Dependencies and limits:** Native C++/Boost build with Python bindings; not installed
  and not built here. CausalStream already has LinUCB/Thompson sampling and OPE
  estimators; no measured gap requires VW.
- **Decision and rationale:** Defer. Keep as a possible external online-bandit baseline
  (run as a separate process, never linked) if a future validation study needs one.
- **Verification:** inspection only; upstream tests not run. OSV query for PyPI
  `vowpalwabbit` returned 0 records.
- **Follow-up:** None for this release.

## 5. Feature engineering and data correctness

### feast-dev/feast — Reject (for the core runtime)

- **Pinned:** `6a108df7cb8dd95a32a3ee4dde7c98a97822f1e1` (2026-12-24); tag v0.69.0;
  Apache-2.0; `requires-python >=3.11`. Active (7,410 stars, 430 open issues, pushed
  2026-12-24), with Python/Go/Java components.
- **Studied:** README, LICENSE, SECURITY.md, `pyproject.toml`, `go.mod`,
  `sdk/python/feast/feature_store.py`, `sdk/python/feast/dqm/`,
  `sdk/python/feast/infra/offline_stores/` (BigQuery, Redshift, Snowflake, DuckDB, Dask,
  file, remote, hybrid) and `sdk/python/feast/infra/online_stores/` (Redis, DynamoDB,
  Bigtable, Postgres, MongoDB, vector stores and others). Feast provides a feature
  registry, entity/feature views, offline point-in-time joins, online retrieval and
  materialisation.
- **Dependencies and limits:** pandas, pyarrow, dask, SQLAlchemy, protobuf, dill,
  Jinja2, PyYAML and optional Go/Java services. It would be a second source of truth for
  feature definitions and history next to CausalStream's feature contracts and durable
  store. **OSV returned 6 records**, including UDF deserialisation RCEs fixed in 0.63.0
  and 0.67.0 (see section 9); the latest tag v0.69.0 is above those fix versions, but an
  unused component adds unnecessary attack surface.
- **CausalStream comparison:** `src/causal_stream/lakehouse.py` defines `FeatureContract`,
  `FeatureRecord` (`event_ts`, `ingested_at`, `available_at`), `FeatureRead` and a point-
  in-time store that enforces `event_ts <= as_of_ts` plus bitemporal availability, with
  training/serving parity tests and durable feature history. Feast's registry and
  materialisation concepts were reviewed as design references only.
- **Decision and rationale:** Reject for core runtime. Keep CausalStream's store as the
  single source of truth. If a customer mandates Feast as an external platform, add an
  export/materialisation adapter at the boundary rather than adopting Feast internally.
- **Verification:** inspection only; upstream tests not run (large multi-language repo).
  OSV results recorded above.
- **Follow-up:** Boundary adapter only on explicit customer requirement.

## 6. Observability and evaluation

### evidentlyai/evidently — Defer

- **Pinned:** `34771fe41c08ca074d96a52aaf4a45cd640cbaf5` (2026-09-11); tag v0.7.23;
  Apache-2.0; `requires-python >=3.10`. 8,176 stars, last push 2026-09-29, 401 open
  issues.
- **Studied:** README, LICENSE, `pyproject.toml`, `src/evidently/` (`_registry.py`,
  `metrics/`, `presets/`, `llm/`, `guardrails/`, `sdk/`, `ui/`),
  `src/evidently/legacy/calculations/` (data drift, data quality, classification
  performance, recommender systems) and the large `tests/` tree. It provides report and
  test-suite presets, drift/data-quality/performance metrics, and an optional UI.
- **Dependencies and limits:** plotly, statsmodels, scikit-learn, pandas[parquet], nltk,
  scipy, requests, PyYAML, pydantic and litestar — a large stack for reporting. No
  runtime need: CausalStream already has native PSI, ECE, CTR-drop and p99-latency
  alerts, sample-ratio-mismatch diagnostics and Ops health/drift surfaces in
  `src/causal_stream/monitoring.py`.
- **Decision and rationale:** Defer. Evidently's calculation presets and metric-registry patterns
  are useful references for richer offline reports, but embedding it would bloat the
  runtime; a separate offline report adapter is possible later.
- **Verification:** inspection only; not installed; upstream tests not run. OSV query for
  PyPI `evidently` returned 0 records; no SECURITY.md observed at the root.
- **Follow-up:** Offline report adapter only if a customer needs Evidently-format output.

### open-telemetry/opentelemetry-collector — Adapt (OTLP contract; collector external)

- **Pinned:** `b9b1982ddf5d86996b4edfd8a2c57de36e1eca42` (2026-12-23); tag v1.73.0;
  Apache-2.0; `go.mod` Go 1.26.0. Active (7,925 stars, 756 open issues, pushed
  2026-12-23).
- **Studied:** README, LICENSE, `THREAT_MODEL.md`, `go.mod`, `receiver/` (otlpreceiver),
  `processor/` (batch, memory limiter, queue+batch), `exporter/` (otlpexporter,
  otlphttpexporter), `connector/`, `service/`, `confmap/`, `featuregate/` and `pdata/`.
  The Collector is a Go pipeline framework: receivers → processors → exporters, with
  connectors and YAML configuration; the OTLP receiver/exporter pair defines the wire
  contract for traces, metrics and logs. Its `THREAT_MODEL.md` states that authentication
  is the trust boundary and treats unauthenticated network input and backend responses as
  untrusted.
- **Dependencies and limits:** External Go binary/service; not built here (Go absent).
  Running a collector adds an operational component and network endpoint.
- **CausalStream comparison:** CausalStream emits structured JSON access logs with
  request IDs and has an optional tracing bridge (`src/causal_stream/tracing.py`) that
  follows W3C Trace Context and exports OTLP/HTTP JSON spans, opt-in and failure-isolated,
  to a customer-operated collector endpoint. It does not bundle or require the Collector.
- **Decision and rationale:** Adapt the protocol/contract and deployment model; keep the
  Collector external and customer-operated.
- **Verification:** inspection only; upstream tests not run. No OSV query mapped to the
  Collector distribution; not deployed.
- **Follow-up:** Document that customer OTLP endpoints must use TLS and authentication at
  the collector; keep tracing opt-in and keep logs free of request bodies, headers and
  user identifiers.

### open-telemetry/opentelemetry-python — Adapt (tracing semantics, no SDK dependency)

- **Pinned:** `1ff117a4037c32ab73c5b23ace910ede2d78b34e` (2026-12-24); tag v1.46.2;
  Apache-2.0; `requires-python >=3.10`. Very active (2,770 stars, 422 open issues, pushed
  2026-12-24).
- **Studied:** README, LICENSE, `pyproject.toml`, SDK packages
  (`opentelemetry-sdk/src/opentelemetry/sdk/`: trace, metrics, logs, resources, error
  handler), export packages (`opentelemetry-exporter-otlp-proto-http`,
  `-proto-grpc`, `-http-transport`, `-otlp-json-http`) and the propagator packages. It is
  a monorepo of API, SDK, exporters and context propagators for traces, metrics and logs.
- **Dependencies and limits:** Full SDK/exporter packages would add runtime dependencies
  for a pipeline that is optional in CausalStream. The OSV query for PyPI
  `opentelemetry-api` returned 2 records: quadratic-time `traceparent` parsing DoS fixed
  in 1.45.2 (GHSA-mf5v-w3w3-f6cg / CVE-2026-126360) and unbounded `tracestate` parsing
  DoS fixed in 1.45.1 (GHSA-xcq7-p3pf-p88h / CVE-2026-114603). The installed dev
  environment has `opentelemetry-api` 1.46.2 transitively; the pinned tag is v1.46.2.
- **CausalStream comparison:** `src/causal_stream/tracing.py` provides zero-dependency
  W3C traceparent/tracestate parsing and formatting, span construction and an
  OTLP/HTTP JSON exporter with a bounded background queue; `observability.py` adds a
  SERVER span per request and writes trace identifiers to access logs. No
  `opentelemetry-*` package is imported by runtime code. CausalStream also bounds
  traceparent/tracestate lengths.
- **Decision and rationale:** Adapt the semantics with a dependency-free bridge; keep the
  full SDK out of the runtime. If the SDK is later required, pin `>=1.46.2` and avoid
  running two tracing pipelines.
- **Verification:** inspection only; the upstream monorepo suite was not run. The
  CausalStream tracing bridge has its own tests in the main test suite (not part of this
  inspection).
- **Follow-up:** Keep trace attributes free of request bodies, query strings, headers,
  credentials and raw user identifiers; keep export opt-in.

## 7. Deployment, security and testing tools

### aquasecurity/trivy — Adopt (external security tool)

- **Pinned:** `f698ead619065499739c2ee71d6dd648e958ff37` (2026-12-24); tag v0.77.0;
  Apache-2.0; `go.mod` Go 1.27.0. Active (41,358 stars, 408 open issues).
- **Studied:** README, LICENSE, NOTICE, SECURITY.md, `go.mod`, and `pkg/` subtrees for
  `fanal`, `detector`, `sbom`, `k8s`, `iac`, `vulnerability`, `misconf`, `report` and
  `policy`. Trivy scans filesystems, images, repositories and IaC for vulnerabilities,
  secrets and misconfiguration, and generates SBOMs.
- **Advisories:** The OSV Go query returned **10 records**, including path traversal via
  a crafted vulnerability database/downloaded artifacts (GO-2026-6294 /
  GHSA-mcj4-mphf-j9ff, fixed 0.71.1) and plugin-manager path traversal
  (GO-2026-6250 / GHSA-8rc5-4fr6-64pw, fixed 0.72.0). **Use v0.72.0 or newer**; the
  latest tag seen is v0.77.0.
- **CausalStream comparison:** CausalStream has Bandit SAST, Ruff and hash-pinned
  `uv.lock`/npm lockfiles, but before this uplift lacked a dependency-vulnerability,
  secret/misconfiguration scanner and SBOM step. Trivy complements Bandit without
  changing runtime code.
- **Decision and rationale:** Adopt as an external CI/local tool and pin the binary
  version and checksum; never a runtime or Python dependency. Do not install Trivy
  plugins from untrusted sources.
- **Verification:** source inspection only; no Trivy binary was downloaded or run by this
  reference inspection. Scan/SBOM run evidence belongs with the security acceptance
  records, not this document.
- **Follow-up:** Wire Trivy fs scan and CycloneDX SBOM into security evidence/CI; record
  any unfixed findings in the defect register.

### microsoft/playwright — Adopt (development/test tool, already in use)

- **Pinned:** `d1e04e6a123802949452704adbae8126e7f86165` (2026-12-24); latest tag
  v1.66.1 (repo `package.json` at HEAD is `1.67.0-next`); Apache-2.0; Node >= 20. Very
  active (103,363 stars, 33 open issues, pushed 2026-12-25).
- **Studied:** README, LICENSE, NOTICE, SECURITY.md, `package.json`, and `packages/`
  (playwright-core, playwright, playwright-client, playwright-test, browser packages for
  Chromium/Firefox/WebKit) plus the `tests/` tree. Playwright is a single API and driver
  architecture for Chromium, Firefox and WebKit, with tracing, codegen, test runner and
  browser-specific protocol backends.
- **Advisories:** npm query returned 1 record: GHSA-7mvr-c777-76hp / CVE-2025-59288
  (browser downloads without verifying SSL certificate authenticity), fixed in 1.55.1.
  CausalStream's `frontend/package.json` uses `^1.66.1`, above the fix.
- **CausalStream comparison:** `frontend/e2e/acceptance.mjs` and
  `accessibility.mjs` drive Studio and Ops through Playwright; committed evidence covers
  Chromium only. Cross-browser coverage is an execution gap, not an adoption gap.
- **Decision and rationale:** Adopt as the existing dev/test tool. Keep it out of the
  Python runtime; browser binaries must be installed from the pinned Playwright version.
- **Verification:** inspection only; the Playwright repository suite was not built or
  run. CausalStream runs its own e2e scripts separately.
- **Follow-up:** Add Firefox/WebKit runs where binaries can be installed; keep Chromium as
  the committed baseline.

### dequelabs/axe-core — Adopt (development/test tool, already in use)

- **Pinned:** `a2d21d2becd4d3c6fe391b5b54f48b71119e744d` (2026-12-17); package version
  4.14.1; tag v4.14.1; **MPL-2.0**; Node >= 4. Active (8,074 stars, 532 open issues,
  pushed 2026-12-24).
- **Studied:** README, LICENSE (MPL 2.0), LICENSE-3RD-PARTY.txt, SECURITY.md,
  `package.json`, `lib/rules/` (155 rule entries), `lib/checks/`, `lib/core/`,
  `lib/standards/` and `test/`. Axe-core is a browser-injected rule engine for automated
  accessibility checks; it reports violations, passes, incomplete items and inapplicable
  rules.
- **Licensing and limits:** MPL-2.0 is file-level copyleft. CausalStream uses the
  unmodified npm package as a dev tool and does not copy axe-core source, so no source
  file obligations arise for CausalStream code. Axe cannot certify WCAG conformance and
  returns "incomplete" items that need manual review (prior evidence recorded 77 runs /
  12,635 incomplete contrast nodes alongside 0 violations).
- **CausalStream comparison:** `frontend/e2e/accessibility.mjs` injects axe-core 4.14.1
  (matching the pinned repository package version) and treats any violation as failure.
- **Decision and rationale:** Adopt (retain dev-only). Treat incomplete results as manual
  review work; never claim WCAG certification from axe alone.
- **Verification:** inspection only; upstream tests not run (needs pnpm/browser builds).
  OSV query for npm `axe-core` returned 0 records; SECURITY.md present.
- **Follow-up:** Keep manual keyboard/screen-reader/zoom review separate from the axe
  gate.

### grafana/k6 — Benchmark only (external load-generation tool)

- **Pinned:** `b1c03a003d43c1ce29e10b65124a2dd504e2955d` (2026-12-23); tag v2.4.0;
  **AGPL-3.0** (LICENSE.md); `go.mod` Go 1.26.0. Active (32,620 stars, 751 open issues,
  pushed 2026-12-24).
- **Studied:** README, LICENSE.md, SUPPORT.md, `go.mod`, `lib/executor/` (constant VUs,
  ramping VUs, constant/ramping arrival rate, per-VU/shared iterations), `lib/` runner/
  options/summary, `metrics/`, `js/modules/k6/`, `examples/` and `cmd/`. k6 is a Go load
  generator with JavaScript test scripts, executors, thresholds and built-in/custom
  metrics.
- **Licensing:** AGPL-3.0 is a strong copyleft license. CausalStream must not copy k6
  source into the product, vendor it or link it into a distributed binary. Running an
  unmodified k6 binary as a separate process for testing is a benchmarking use; the
  k6 test scripts written for CausalStream are independent files.
- **CausalStream comparison:** Prior evidence includes in-process Python latency
  benchmarks, but no protocol-level HTTP load test. Scripts can target `/healthz`,
  `/v1/overview`, `/v1/rank` and recommendation endpoints with thresholds and report
  p50/p95/p99, throughput and error rate.
- **Decision and rationale:** Benchmark only, as an external tool. Pin the binary version
  and checksum; keep it out of distributed artifacts.
- **Verification:** inspection only; Go is absent so k6 was neither built nor run by this
  inspection. OSV Go query for `github.com/grafana/k6` returned 0 records on 2026-12-25.
- **Follow-up:** Store load scripts and raw results with the performance evidence; do not
  add k6 to the dependency tree.

### open-feature/spec — Defer (design reference only; no adapter built)

- **Pinned:** `1a20275d60843a4e9aa3f0b0b04bf89c13d075e5` (2026-12-17); `version.txt`
  0.9.0; tag v0.9.0; Apache-2.0. Active (1,316 stars, 60 open issues, pushed
  2026-12-24).
- **Studied:** README, LICENSE, `version.txt`, `package.json`, and the six specification
  sections (`01-flag-evaluation.md` with API initialization, client usage, flag
  evaluation, detailed evaluation, options, shutdown, provider lifecycle and isolated
  instances; `02-providers`; `03-evaluation-context`; `04-hooks`; `05-events`;
  `06-tracking`) plus the Gherkin conformance assets.
- **Dependencies and limits:** A specification, not a runtime. CausalStream does not
  expose a generic feature-flag evaluation API; its rollout is governed by policy
  versions, approvals and staged rollout transitions.
- **Decision and rationale:** Defer implementation. The spec remains a design reference
  for evaluation context, provider lifecycle and hooks if a flag-provider adapter is ever
  added; no adapter, SDK or conformance code was built in this uplift. Do not introduce
  flagd or an external feature-flag control plane now; that would duplicate the
  governance/rollout source of truth.
- **Verification:** inspection only; no conformance runner installed or run.
- **Follow-up:** If a provider adapter is added, align context/evaluation semantics with
  spec v0.9.0 and document the mapping in API docs.

## 8. Local verification performed on 2026-12-25

No upstream reference test suite or build was executed. The one executable check was a
read-only cross-check of the CausalStream OPE runtime against the already installed
optional reference `obp` 0.4.1 (same project as the pinned zr-obp checkout; the pinned
0.5.5 source is not Python 3.12 compatible). It used a fixed synthetic fixture
(`n=200`, seed 7, logged action always 1, `p ~ U(0.15, 0.9)`, target action
probability `pe ~ U(0.05, 0.95)`, `q_log = 0.2 + 0.3p`, reward
`r ~ Bernoulli(0.1 + 0.5*pe)`, target direct value `pe*q_log`, `clip_min=0.05`,
DRos `lambda=10`, Switch `tau=10`).

| Estimator | CausalStream `evaluate_ope` | OBP 0.4.1 reference | Result |
| :--- | ---: | ---: | :--- |
| IPS | 0.4355632955790452 | 0.43556329557904516 | agree to float rounding |
| SNIPS | 0.34991064917002573 | 0.34991064917002573 | agree |
| DM | 0.18030370892721448 | 0.18030370892721448 | agree |
| DRos (`lambda=10`) | 0.17753370509738053 | 0.1775337050973805 | agree to float rounding |
| Switch-DR (`tau=10`) | 0.2154509323639182 | 0.21545093236391819 | agree to float rounding |
| DR | 0.2154509323639182 | not re-run here | equals Switch because the fixture's max weight is 5.87 < 10 |

The DRos and Switch-DR definitions in the pinned zr-obp source (`obp/ope/estimators.py`)
were read and match CausalStream: DRos weight `lambda*w/(w^2+lambda)`, Switch weight `w`
for `w <= tau` and `0` otherwise. The existing real-data validation in
`docs/CAUSAL_METHODS_VALIDATION.md` (Open Bandit Dataset men days 0–2, 194,057 rows,
four clipping floors, two policies) was not re-run and its numbers are preserved.

## 9. Security and license findings (point-in-time, 2026-12-25)

| Package / repository | Ecosystem | OSV records | Key finding and fixed version | Relevance to CausalStream |
| :--- | :--- | ---: | :--- | :--- |
| feast | PyPI | 6 | UDF `dill` deserialisation RCE fixed 0.67.0; registry UDF proto RCE fixed 0.63.0; untrusted-data deserialisation fixed 0.54.0; CORS last affected 0.40.0 | Not adopted; latest tag v0.69.0 is above fixes, but Feast remains rejected for core |
| opentelemetry-api | PyPI | 2 | Quadratic-time `traceparent` parsing DoS fixed 1.45.2; unbounded `tracestate` parsing DoS fixed 1.45.1 | Runtime does not import it; dev env has 1.46.2; pinned tag v1.46.2 |
| playwright | npm | 1 | Browser-download TLS authenticity check fixed 1.55.1 (GHSA-7mvr-c777-76hp) | Dev dependency `^1.66.1`, above fix |
| trivy | Go | 10 | Path traversal via crafted DB/artifacts fixed 0.71.1; plugin-manager path traversal fixed 0.72.0 | External tool must be >=0.72.0 (latest tag v0.77.0) |
| recommenders | Git range (CVE-2026-95928) | 1 by ID; 0 by PyPI name | `pickle.load` in `mind_iterator.py`; `last_affected` commit `5c862afa...`; pinned HEAD `cc47866b` is later | Not used at runtime; benchmark reference only |
| recbole, faiss-cpu, torchrec, nvidia-merlin-models, obp, econml, causalml, evidently, vowpalwabbit, axe-core, github.com/grafana/k6 | PyPI / npm / Go | 0 | No records returned for these package queries on this date | Not a clean bill of health: OSV is one data source and query results are time-stamped |
| Vespa, Qdrant, Merlin meta repo, OpenFeature spec | — | not queried | External services or specifications, not deployed | No security conclusion is drawn |

License observations:

- **AGPL-3.0 (k6):** external tool only; do not vendor or link. The repository itself is
  not distributed with CausalStream.
- **MPL-2.0 (axe-core):** file-level copyleft; used unmodified as a dev tool, no source
  copied.
- **BSD-3-Clause (TorchRec, Vowpal Wabbit):** Vowpal Wabbit's LICENSE is a three-clause
  BSD text even though GitHub's license API returns `NOASSERTION`.
- **MIT with compound/extra terms:** EconML and CausalML license files are MIT and
  Apache-2.0 respectively, while GitHub returns `NOASSERTION`; any future copy must be
  reviewed against the actual file.
- **Repository relocation:** `microsoft/recommenders` now resolves to
  `recommenders-team/recommenders`; pin by full commit and resolved owner.

Supply-chain cautions that follow from the table: pin Trivy at >=0.72.0 and verify its
checksum; pin Playwright browsers to the npm package version; keep `obp` out of runtime
dependencies; do not expose Feast UDF/registry surfaces (not adopted); if the optional
tracing bridge or a future SDK is used, keep `opentelemetry-api >= 1.46.2` and bound
propagation parsing.

## 10. Dependency footprint and conflict assessment

| Repository | Main dependency footprint | Conflict / availability | Action taken |
| :--- | :--- | :--- | :--- |
| RecBole | torch, hyperopt==0.2.5, ray<=2.6.3, sklearn, plotly | Ray/Hyperopt pins clash with Python 3.12 environment; no Ray | None (benchmark reference) |
| Microsoft Recommenders | Spark/TF/PyTorch/VW extras | Heavy optional stacks; not installed | None (benchmark reference) |
| FAISS | `faiss-cpu` wheel (optional) | Compatible with NumPy 2.5; dev-only install | Existing optional adapter; no core dependency |
| TorchRec | torch, FBGEMM-GPU, CUDA | GPU-only; CPU torch environment | Deferred |
| Merlin / Merlin Models | CUDA, TF/PyTorch, old Merlin pins | GPU-only; models repo stale since 2024-05 | Deferred |
| Vespa | Java/Maven, CMake/C++ | Toolchains absent; external cluster | Rejected for current architecture |
| Qdrant | Rust/cargo service | Toolchain absent; external service | Rejected for this release |
| Open Bandit Pipeline | Python <3.10, torch ^1.9, old sklearn/pandas | Pinned source incompatible with Python 3.12 | Research reference only; optional wheel `obp` 0.4.1 installed dev-only |
| EconML | numba, shap, lightgbm, pandas, statsmodels, graphviz | Heavy; not installed | None (benchmark reference) |
| CausalML | tensorflow, jax, xgboost, lightgbm | Heavy; not installed | Deferred |
| Vowpal Wabbit | C++/Boost build, Python bindings | Native build not attempted; not installed | Deferred |
| Feast | pandas, pyarrow, dask, SQLAlchemy, protobuf, dill, Go/Java | Heavy; advisories | Rejected for core |
| Evidently | plotly, nltk, litestar, pandas, sklearn, statsmodels | Heavy; not installed | Deferred |
| OpenTelemetry Collector | Go binary/service | Not built; external | Adapted as export contract only |
| OpenTelemetry Python | SDK/exporter packages | Not added; `opentelemetry-api` 1.46.2 exists transitively in dev env only | Adapted as dependency-free bridge semantics |
| Trivy | Go binary | Not built here; adopt as external tool | Pin >=0.72.0; no runtime dependency |
| Playwright | Node dev dependency + browser binaries | Already installed in `frontend/` dev deps `^1.66.1` | Adopt as dev tool; cross-browser runs are a gap |
| axe-core | Node dev dependency | Already installed at 4.14.1 | Adopt as dev tool |
| k6 | Go binary / JS scripts | Not installed here; AGPL-3.0 | Benchmark only as external process |
| OpenFeature spec | Specification only | No package | Design reference only |

No core dependency was added or removed by this inspection. CausalStream's core runtime
remains `numpy`, `pydantic`, `fastapi` and `uvicorn`; optional research packages remain in
`research/requirements-optional.txt`.

## 11. What this means for CausalStream (and what remains open)

Confirmed by this inspection:

1. **Causal/OPE path:** CausalStream's IPS, SNIPS, DM, DRos and Switch-DR formulations
   match Open Bandit Pipeline on a fixed fixture; the existing OBD validation evidence
   remains the stronger real-data check. No estimator code change is required by this
   inspection.
2. **Retrieval path:** FAISS stays an optional adapter behind `EmbeddingBackend`; exact
   NumPy remains the default until an ANN change is shown to improve measured
   cost/quality. Vespa, Qdrant, TorchRec and Merlin are not justified for the current
   CPU architecture.
3. **Feature path:** CausalStream's PIT contract (`event_ts <= as_of_ts`, bitemporal
   availability) is the source of truth; Feast is rejected for core. Adopt only boundary
   export if a customer requires it.
4. **Observability path:** OTLP/Trace Context semantics are worth adopting with zero
   runtime dependencies; the Collector stays external and customer-operated. Structured
   JSON logs remain the base.
5. **Security/supply chain and performance:** Trivy (>=0.72.0) and k6 are adopted as
   external tools only. Their actual run outputs, scan findings, SBOM and load
   measurements are separate acceptance evidence and are not claimed in this document.
6. **Accessibility/e2e:** Playwright and axe-core are already adopted dev tools; the
   remaining gap is cross-browser execution (Firefox/WebKit) and manual review of axe
   incomplete items, not tool selection.

Remaining follow-ups (not completed by this inspection):

- Run and attach Trivy fs/vulnerability/secret/misconfiguration scans and a CycloneDX
  SBOM; record any unfixed findings in the defect register and gate CI on agreed
  thresholds.
- Run and record k6 HTTP load/stress tests against a pinned demo workload; publish
  p50/p95/p99, throughput, error rate and host limits without claiming fixed-hardware
  SLO certification.
- If cross-browser browsers can be installed in the environment, run the Playwright
  acceptance/accessibility matrix on Firefox and WebKit and keep manual accessibility
  review separate.
- Optional research follow-ups only: native DML vs EconML on a shared fixture; a VW
  online-bandit baseline as an external process; Evidently-format offline reports; and an
  OpenFeature-shaped flag provider adapter if a customer requires one.

## 12. References

- Machine-readable pins and per-repo details: [`research/references.lock.json`](../research/references.lock.json)
- CausalStream method registry: [`src/causal_stream/method_registry.py`](../src/causal_stream/method_registry.py)
- Existing technology assessment: [`docs/OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`](OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md)
- Existing dependency register: [`docs/INTEGRATION_AND_DEPENDENCY_REGISTER.md`](INTEGRATION_AND_DEPENDENCY_REGISTER.md)
- OPE reference validation: [`docs/CAUSAL_METHODS_VALIDATION.md`](CAUSAL_METHODS_VALIDATION.md)
- Upstream repositories: <https://github.com/RUCAIBox/RecBole>, <https://github.com/recommenders-team/recommenders>, <https://github.com/facebookresearch/faiss>, <https://github.com/meta-pytorch/torchrec>, <https://github.com/NVIDIA-Merlin/Merlin>, <https://github.com/NVIDIA-Merlin/models>, <https://github.com/vespa-engine/vespa>, <https://github.com/qdrant/qdrant>, <https://github.com/st-tech/zr-obp>, <https://github.com/py-why/EconML>, <https://github.com/uber/causalml>, <https://github.com/VowpalWabbit/vowpal_wabbit>, <https://github.com/feast-dev/feast>, <https://github.com/evidentlyai/evidently>, <https://github.com/open-telemetry/opentelemetry-collector>, <https://github.com/open-telemetry/opentelemetry-python>, <https://github.com/aquasecurity/trivy>, <https://github.com/microsoft/playwright>, <https://github.com/dequelabs/axe-core>, <https://github.com/grafana/k6>, <https://github.com/open-feature/spec>
- OSV advisory database: <https://osv.dev>
