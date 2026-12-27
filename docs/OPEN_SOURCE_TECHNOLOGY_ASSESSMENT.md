# Open-Source Technology Assessment (2026-12-24)

Sources were inspected through public repository metadata, README/license files,
PyPI metadata and published papers. Versions and maintenance signals are
snapshot facts as of December 2026; "no advisory found" in the research pass is
not an exhaustive security audit. External projects listed here are **not**
integrated unless the integration-decision column says so.

| Project | Source | License | Maintenance signal | Core scope / dependencies | Decision in this upgrade | Paper / advisory notes |
| --- | --- | --- | --- | --- | --- | --- |
| RecBole 1.2.1 | github.com/RUCAIBox/RecBole | MIT | v1.2.1 Feb 2025; commits quiet since | Unified 94-model recommender framework; torch/pandas/sklearn/ray | Reference only; not installed | CIKM 2021 |
| RecBole 2.0 | github.com/RUCAIBox/RecBole2.0 | MIT | Last commit Nov 2023 (stale) | 8 extension packages (debiasing, GNN, CDR, etc.) | Not integrated | CIKM 2022 |
| RecBole 3.0 | github.com/RUCAIBox/RecBole3.0 | MIT | v0.1.0, active from 2026 | Decoupled config/data/model/trainer; torch>=2.1, Hydra | Not integrated; new API | No dedicated paper found |
| RecBole-GNN | github.com/RUCAIBox/RecBole-GNN | MIT | Last commit Oct 2023 (stale) | GNN recommenders on PyTorch Geometric + RecBole 1.1.1 | Not integrated | RecBole 2.0 GNN component |
| Microsoft Recommenders | github.com/recommenders-team/recommenders | MIT | 1.2.1 Dec 2024; active 2026 | Utilities/notebooks, classical + deep + Spark; numpy<2 and Vowpal Wabbit | Reference only; not installed | WWW 2020 Companion; CVE-2026-95928 medium pickle advisory <=1.2.1, no fix listed |
| SASRec.pytorch | github.com/pmixer/SASRec.pytorch | Apache-2.0 | Last push Oct 2026 | Causal transformer next-item model; torch only | Reference; compact SASRec written locally in csbench | SASRec, ICDM 2018 |
| Meta TorchRec | github.com/meta-pytorch/torchrec | BSD-3-Clause | v1.10.0 Dec 2026; active | Sharded embedding tables, planner, two-tower primitives; torch + FBGEMM | Assessed; not integrated (no GPU) | RecSys 2022 |
| NVIDIA Merlin / Models / recsys-examples | github.com/NVIDIA-Merlin, github.com/NVIDIA/recsys-examples | Apache-2.0 (Merlin, Models); recsys-examples license text conflicts (BSD-3 + proprietary notice vs README Apache-2.0) | Merlin v24.06 (Jun 2024), Models v23.12 (Jan 2024), examples active | GPU feature engineering, HSTU, semantic IDs, dynamic embeddings | Assessed; not integrated (CUDA-only value; license conflict must be resolved first) | IRS 2020 workshop paper for Merlin |
| FAISS | github.com/facebookresearch/faiss | MIT | v1.16.1 2026; active | Flat/IVF/PQ/HNSW ANN indexes, CPU and optional GPU | Integrated optional adapter (`FaissEmbeddingBackend`); benchmarked in this upgrade | The Faiss Library, IEEE Trans. Big Data 2025 |
| Qdrant | github.com/qdrant/qdrant | Apache-2.0 | v1.21.0 Dec 2026; active | Rust filterable HNSW vector database | Assessed, not integrated: external service; 2026 advisories include default-unauthenticated internal gRPC and JWT/file-write issues; no measured benefit over FAISS at current catalog sizes | No official paper found |
| Vespa | github.com/vespa-engine/vespa | Apache-2.0 | v8.796.11 Nov 2026; daily releases | Java/C++ search and ranking cluster with vectors and ML | Assessed, not integrated: cluster operations cost; Sep 2026 moderate local-file-inclusion advisory | No official paper found |
| Open Bandit Pipeline (zr-obp) | github.com/st-tech/zr-obp | Apache-2.0 | PyPI 0.5.7 Apr 2023; repo last commit Jun 2024 (stale); installed here resolves to 0.4.1 | Bandit policies, OPE estimators (IPW/SNIPS/DR/DM), dataset tools | Optional research reference only; estimator agreement measured on OBD validation days | NeurIPS 2021 D&B |
| EconML | github.com/py-why/EconML | MIT (BSD-3 for some sklearn-derived parts) | v0.17.1 Nov 2026; active | CATE: DML, DR-learner, IV, causal forests, policy learning; numpy/scipy/sklearn/lightgbm/shap | Assessed, not integrated; treatment-effect scope only, not OPE of slates | Package technical report (Battocchi et al., 2019) |
| CausalML | github.com/uber/causalml | Apache-2.0 | v0.18.0 Oct 2026; active | Uplift and CATE trees, meta-learners; sklearn/xgboost/lightgbm | Assessed, not integrated | arXiv:2002.11631 (2020) |
| Vowpal Wabbit / estimators | github.com/VowpalWabbit/vowpal_wabbit | BSD-3-Clause | VW 9.11.9 Sep 2026 active; estimators 0.2.2 Jan 2023 stale | Online learning, contextual bandits, OPE estimators | Assessed, not integrated; 2026 advisories require VW >= 9.11.9 | JMLR 2014 |
| Feast | github.com/feast-dev/feast | Apache-2.0 | v0.69.0 Dec 2026; active | Feature registry, offline/online stores, materialization, push server; pandas/pyarrow/dask | Assessed, not integrated: existing PIT store already enforces `event_ts <= as_of_ts`; CVE-2026-18948 critical dill-UDF RCE < 0.67.0 | No canonical paper found |
| karpathy/autoresearch | github.com/karpathy/autoresearch | No LICENSE file; README says MIT (unverified) | Created/last commit Mar 2026 | Agent edits a GPT training script for 5-minute experiments; single GPU | Philosophy adapted in existing real-data gate; no LLM-training code copied | No paper |

## Decision summary

- **Integrated as an optional adapter:** FAISS (`faiss-cpu` 1.16.1) behind
  `FaissEmbeddingBackend`; Open Bandit Pipeline (PyPI `obp` 0.4.1) used only
  by the validation comparison script; LightGBM as an optional research ranker.
  None is added to `pyproject.toml`; see `research/requirements-optional.txt`.
- **Re-implemented compactly instead of importing a framework:** ItemKNN
  (with a corrected cosine variant), BPR-MF, LightGCN, SASRec, GRU4Rec,
  BERT4Rec, EASE^R. This avoids adding RecBole/TorchRec/Merlin as core
  dependencies and keeps every protocol reproducible in-repo.
- **Not integrated:** Qdrant, Vespa, Feast, EconML, CausalML, Vowpal Wabbit,
  TorchRec, Merlin. Each has a stated reason above (operational cost, GPU-only
  value, security advisories, stale packages, or existing capability already
  covers the need).
- **License caution:** `recsys-examples` has conflicting license text and
  `autoresearch` has no LICENSE file despite a README MIT statement; neither
  codebase was copied.

## Measured evidence from this upgrade

The following facts were measured in this environment, not taken from project
documentation:

- **Core dependency surface unchanged:** `pyproject.toml` and `uv.lock` are
  unchanged; optional research packages were installed in the development
  virtual environment only: faiss-cpu 1.16.1,
  lightgbm 4.7.0, scikit-learn 1.10.0,
  scipy 1.18.1, obp 0.4.1.
- **FAISS 1.16.1 serving benchmark** (87,585 x 19 MovieLens genre embeddings,
  100 queries, seed 20261224, `research/experiments/serving-bench-20261224/results.json`):
  vectorised NumPy exact 1.89 ms/query;
  FAISS flat 2.53 ms/query with tie-aware
  recall 1.0000; default HNSW
  0.18 ms with tie-aware recall
  0.1439; default IVF
  0.21 ms with tie-aware recall
  0.9192. FAISS stayed optional and exact NumPy
  remained the default.
- **Open Bandit Pipeline 0.4.1 estimator comparison** (OBD men campaign
  validation days 0-2, 194,057 rows, seed 7,
  `research/experiments/upgrade-causal-reference-validation-20261224/results.json`):
  inline CausalStream formulas matched OBP IPS, SNIPS, DM and DR within
  5.204e-18; runtime `recsys_ranker` functions matched OBP
  IPS, SNIPS, DR and DRos (lambda 10.0) within
  4.668e-05 (DR runtime helper rounds to 4
  decimals; the other three agree to floating point).
- **Feature PIT microbenchmark** (synthetic 200 entities / 2,000 events, in-process
  `PlatformState`, seed 20261224, `research/experiments/feature-bench-20261224/results.json`):
  0.0249 ms p50, 0.0403 ms p95,
  0.0985 ms p99 serving read; 0 future leaks and 0
  latest-event mismatches over 1,000 reads. This measures the existing native
  store, not Feast.
- **Registry snapshot:** 49 entries (see the integration register for counts by
  status and family). FAISS and OBP are the only external research projects
  executed in this upgrade.

## Limitations of this assessment

- Versions, maintenance signals, licenses and advisory notes are snapshot facts
  collected from public metadata and web pages; this is not an exhaustive source
  review, license audit or CVE scan (for example `pip-audit` was not run).
- External projects other than FAISS and Open Bandit Pipeline were not installed
  or executed; their assessment rests on documentation, repository metadata and
  the measured local baselines.
- The FAISS, OBP and feature measurements are single-seed, single-process CPU
  runs on limited workloads; they show behavior on those workloads only and do
  not establish performance or quality superiority over any external project.
- Method-registry statuses and profiles are descriptive metadata; they do not
  replace tests or validation for a specific deployment.

## What this means for claims

Assessing a project is not the same as integrating or validating it. Methods
marked `production_approved` in `src/causal_stream/method_registry.py` are
enabled runtime paths. Optional `integrated_adapter` entries (FAISS, LightGBM
LambdaMART, OBP reference) require optional dependencies or are research-only;
`experimental` entries are research code; `external_reference` entries are
assessments only. Measured validation evidence for adapters appears in the
companion reports.
