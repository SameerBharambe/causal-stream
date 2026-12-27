#!/usr/bin/env python3
"""Generate the ten advanced-upgrade reports from measured validation JSON files.

All numeric tables are read from research/experiments/*/results.json written by
the validation-only upgrade runners. Static context (external project
assessment, architecture, limitations) is authored here from inspected sources.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
EXP = ROOT / "research" / "experiments"
DATE = "2026-12-24"


def _load(name: str) -> dict[str, Any]:
    path = EXP / name / "results.json"
    if not path.exists():
        raise FileNotFoundError(f"missing measured results: {path}")
    return json.loads(path.read_text())


def _f(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _i(value: Any) -> str:
    return f"{int(value):,}" if value is not None else "n/a"


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _slate_positions(entry: dict[str, Any], k: int = 10) -> int:
    return int(entry.get("slate_positions", int(entry.get("users_evaluated", 0)) * k))


def _repetition_rate(entry: dict[str, Any], k: int = 10) -> float:
    if "repetition_rate_all_time" in entry:
        return float(entry["repetition_rate_all_time"])
    return float(entry.get("repetition_violations_all_time", 0)) / max(
        1, _slate_positions(entry, k)
    )


def _write(name: str, text: str) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / name).write_text(text.rstrip() + "\n", encoding="utf-8")
    print(f"wrote docs/{name} ({len(text.splitlines())} lines)")


ML = _load("upgrade-movielens-validation-20261224")
KR = _load("upgrade-kuairec-validation-20261224")
CAUSAL = _load("upgrade-causal-reference-validation-20261224")
SERVING = _load("serving-bench-20261224")
FEATURES = _load("feature-bench-20261224")


def _retrieval_rows(result: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for name, m in result["retrieval"].items():
        speed = m.get("seconds_per_user_scoring", m.get("seconds_per_user"))
        rows.append(
            [
                name,
                _f(m["recall_at_50"]),
                _f(m["recall_at_100"]),
                _f(m["recall_at_500"]),
                _f(m["recall_at_1000"]),
                _f(m["ndcg_at_10"]),
                _f(speed, 3) if speed not in (None, 0.0) else "n/a",
            ]
        )
    return rows


# ---------------------------------------------------------------------------
# 1. Architecture
# ---------------------------------------------------------------------------


def write_architecture() -> None:
    text = f"""# Advanced Recommendation Architecture ({DATE})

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
| Configurable repetition policy | `src/causal_stream/recommendation.py` | `RerankConfig.repetition_policy` in {{`suppress_recent`, `suppress_consumed`, `decay`, `allow`}}, optional window, half-life and penalty. Only consumption events (view/click/cart/conversion/purchase) count; impressions never suppress. Repetition and diversity settings are configured through the recommendation-experience API; the Studio tab displays the policy list read-only. |
| Unified method registry | `src/causal_stream/method_registry.py` | {len(__import__("causal_stream.method_registry", fromlist=["list_methods"]).list_methods())} entries with family, status, task/dataset compatibility, schemas, interfaces, protocol, hardware, latency/memory profile, artifact version, dependencies, license, reproduction status, evidence and limitations. Statuses: production_approved, native, integrated_adapter, experimental, external_reference. |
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
| MovieLens-32M validation, 50 users | NDCG@10 | {_f(ML["full_pipeline"]["prior_engine"]["ndcg_at_10"])} | {_f(ML["full_pipeline"]["upgraded_engine"]["ndcg_at_10"])} |
| MovieLens-32M validation, 50 users | retrieval Recall@50 | {_f(ML["full_pipeline"]["prior_engine"]["retrieval_recall_at_50"])} | {_f(ML["full_pipeline"]["upgraded_engine"]["retrieval_recall_at_50"])} |
| MovieLens-32M validation, 50 users | all-time repetition violations / {_slate_positions(ML["full_pipeline"]["upgraded_engine"])} slots | {ML["full_pipeline"]["prior_engine"]["repetition_violations_all_time"]} | {ML["full_pipeline"]["upgraded_engine"]["repetition_violations_all_time"]} |
| KuaiRec v2 validation, 50 users | NDCG@10 | {_f(KR["full_pipeline"]["prior_engine"]["ndcg_at_10"])} | {_f(KR["full_pipeline"]["upgraded_engine"]["ndcg_at_10"])} |
| KuaiRec v2 validation, 50 users | retrieval Recall@50 | {_f(KR["full_pipeline"]["prior_engine"]["retrieval_recall_at_50"])} | {_f(KR["full_pipeline"]["upgraded_engine"]["retrieval_recall_at_50"])} |
| KuaiRec v2 validation, 50 users | all-time repetition violations / {_slate_positions(KR["full_pipeline"]["upgraded_engine"])} slots | {KR["full_pipeline"]["prior_engine"]["repetition_violations_all_time"]} | {KR["full_pipeline"]["upgraded_engine"]["repetition_violations_all_time"]} |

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
"""
    _write("ADVANCED_RECOMMENDATION_ARCHITECTURE.md", text)


# ---------------------------------------------------------------------------
# 2. Open-source assessment
# ---------------------------------------------------------------------------


def write_oss_assessment() -> None:
    rows = [
        [
            "RecBole 1.2.1",
            "github.com/RUCAIBox/RecBole",
            "MIT",
            "v1.2.1 Feb 2025; commits quiet since",
            "Unified 94-model recommender framework; torch/pandas/sklearn/ray",
            "Reference only; not installed",
            "CIKM 2021",
        ],
        [
            "RecBole 2.0",
            "github.com/RUCAIBox/RecBole2.0",
            "MIT",
            "Last commit Nov 2023 (stale)",
            "8 extension packages (debiasing, GNN, CDR, etc.)",
            "Not integrated",
            "CIKM 2022",
        ],
        [
            "RecBole 3.0",
            "github.com/RUCAIBox/RecBole3.0",
            "MIT",
            "v0.1.0, active from 2026",
            "Decoupled config/data/model/trainer; torch>=2.1, Hydra",
            "Not integrated; new API",
            "No dedicated paper found",
        ],
        [
            "RecBole-GNN",
            "github.com/RUCAIBox/RecBole-GNN",
            "MIT",
            "Last commit Oct 2023 (stale)",
            "GNN recommenders on PyTorch Geometric + RecBole 1.1.1",
            "Not integrated",
            "RecBole 2.0 GNN component",
        ],
        [
            "Microsoft Recommenders",
            "github.com/recommenders-team/recommenders",
            "MIT",
            "1.2.1 Dec 2024; active 2026",
            "Utilities/notebooks, classical + deep + Spark; numpy<2 and Vowpal Wabbit",
            "Reference only; not installed",
            "WWW 2020 Companion; CVE-2026-95928 medium pickle advisory <=1.2.1, no fix listed",
        ],
        [
            "SASRec.pytorch",
            "github.com/pmixer/SASRec.pytorch",
            "Apache-2.0",
            "Last push Oct 2026",
            "Causal transformer next-item model; torch only",
            "Reference; compact SASRec written locally in csbench",
            "SASRec, ICDM 2018",
        ],
        [
            "Meta TorchRec",
            "github.com/meta-pytorch/torchrec",
            "BSD-3-Clause",
            "v1.10.0 Dec 2026; active",
            "Sharded embedding tables, planner, two-tower primitives; torch + FBGEMM",
            "Assessed; not integrated (no GPU)",
            "RecSys 2022",
        ],
        [
            "NVIDIA Merlin / Models / recsys-examples",
            "github.com/NVIDIA-Merlin, github.com/NVIDIA/recsys-examples",
            "Apache-2.0 (Merlin, Models); recsys-examples license text conflicts (BSD-3 + proprietary notice vs README Apache-2.0)",
            "Merlin v24.06 (Jun 2024), Models v23.12 (Jan 2024), examples active",
            "GPU feature engineering, HSTU, semantic IDs, dynamic embeddings",
            "Assessed; not integrated (CUDA-only value; license conflict must be resolved first)",
            "IRS 2020 workshop paper for Merlin",
        ],
        [
            "FAISS",
            "github.com/facebookresearch/faiss",
            "MIT",
            "v1.16.1 2026; active",
            "Flat/IVF/PQ/HNSW ANN indexes, CPU and optional GPU",
            "Integrated optional adapter (`FaissEmbeddingBackend`); benchmarked in this upgrade",
            "The Faiss Library, IEEE Trans. Big Data 2025",
        ],
        [
            "Qdrant",
            "github.com/qdrant/qdrant",
            "Apache-2.0",
            "v1.21.0 Dec 2026; active",
            "Rust filterable HNSW vector database",
            "Assessed, not integrated: external service; 2026 advisories include default-unauthenticated internal gRPC and JWT/file-write issues; no measured benefit over FAISS at current catalog sizes",
            "No official paper found",
        ],
        [
            "Vespa",
            "github.com/vespa-engine/vespa",
            "Apache-2.0",
            "v8.796.11 Nov 2026; daily releases",
            "Java/C++ search and ranking cluster with vectors and ML",
            "Assessed, not integrated: cluster operations cost; Sep 2026 moderate local-file-inclusion advisory",
            "No official paper found",
        ],
        [
            "Open Bandit Pipeline (zr-obp)",
            "github.com/st-tech/zr-obp",
            "Apache-2.0",
            "PyPI 0.5.7 Apr 2023; repo last commit Jun 2024 (stale); installed here resolves to 0.4.1",
            "Bandit policies, OPE estimators (IPW/SNIPS/DR/DM), dataset tools",
            "Optional research reference only; estimator agreement measured on OBD validation days",
            "NeurIPS 2021 D&B",
        ],
        [
            "EconML",
            "github.com/py-why/EconML",
            "MIT (BSD-3 for some sklearn-derived parts)",
            "v0.17.1 Nov 2026; active",
            "CATE: DML, DR-learner, IV, causal forests, policy learning; numpy/scipy/sklearn/lightgbm/shap",
            "Assessed, not integrated; treatment-effect scope only, not OPE of slates",
            "Package technical report (Battocchi et al., 2019)",
        ],
        [
            "CausalML",
            "github.com/uber/causalml",
            "Apache-2.0",
            "v0.18.0 Oct 2026; active",
            "Uplift and CATE trees, meta-learners; sklearn/xgboost/lightgbm",
            "Assessed, not integrated",
            "arXiv:2002.11631 (2020)",
        ],
        [
            "Vowpal Wabbit / estimators",
            "github.com/VowpalWabbit/vowpal_wabbit",
            "BSD-3-Clause",
            "VW 9.11.9 Sep 2026 active; estimators 0.2.2 Jan 2023 stale",
            "Online learning, contextual bandits, OPE estimators",
            "Assessed, not integrated; 2026 advisories require VW >= 9.11.9",
            "JMLR 2014",
        ],
        [
            "Feast",
            "github.com/feast-dev/feast",
            "Apache-2.0",
            "v0.69.0 Dec 2026; active",
            "Feature registry, offline/online stores, materialization, push server; pandas/pyarrow/dask",
            "Assessed, not integrated: existing PIT store already enforces `event_ts <= as_of_ts`; CVE-2026-18948 critical dill-UDF RCE < 0.67.0",
            "No canonical paper found",
        ],
        [
            "karpathy/autoresearch",
            "github.com/karpathy/autoresearch",
            "No LICENSE file; README says MIT (unverified)",
            "Created/last commit Mar 2026",
            "Agent edits a GPT training script for 5-minute experiments; single GPU",
            "Philosophy adapted in existing real-data gate; no LLM-training code copied",
            "No paper",
        ],
    ]
    text = f"""# Open-Source Technology Assessment ({DATE})

Sources were inspected through public repository metadata, README/license files,
PyPI metadata and published papers. Versions and maintenance signals are
snapshot facts as of December 2026; "no advisory found" in the research pass is
not an exhaustive security audit. External projects listed here are **not**
integrated unless the integration-decision column says so.

{_table(["Project", "Source", "License", "Maintenance signal", "Core scope / dependencies", "Decision in this upgrade", "Paper / advisory notes"], rows)}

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
  virtual environment only: faiss-cpu {_pkg_version("faiss-cpu")},
  lightgbm {_pkg_version("lightgbm")}, scikit-learn {_pkg_version("scikit-learn")},
  scipy {_pkg_version("scipy")}, obp {_pkg_version("obp")}.
- **FAISS 1.16.1 serving benchmark** (87,585 x 19 MovieLens genre embeddings,
  100 queries, seed 20261224, `research/experiments/serving-bench-20261224/results.json`):
  vectorised NumPy exact {_f(SERVING["backends"]["exact_numpy"]["latency_ms"]["p50"], 2)} ms/query;
  FAISS flat {_f(SERVING["backends"]["faiss_flat"]["latency_ms"]["p50"], 2)} ms/query with tie-aware
  recall {_f(SERVING["backends"]["faiss_flat"]["tie_aware_recall_at_k"])}; default HNSW
  {_f(SERVING["backends"]["faiss_hnsw"]["latency_ms"]["p50"], 2)} ms with tie-aware recall
  {_f(SERVING["backends"]["faiss_hnsw"]["tie_aware_recall_at_k"])}; default IVF
  {_f(SERVING["backends"]["faiss_ivf"]["latency_ms"]["p50"], 2)} ms with tie-aware recall
  {_f(SERVING["backends"]["faiss_ivf"]["tie_aware_recall_at_k"])}. FAISS stayed optional and exact NumPy
  remained the default.
- **Open Bandit Pipeline 0.4.1 estimator comparison** (OBD men campaign
  validation days 0-2, {_i(CAUSAL["eval_rows"])} rows, seed 7,
  `research/experiments/upgrade-causal-reference-validation-20261224/results.json`):
  inline CausalStream formulas matched OBP IPS, SNIPS, DM and DR within
  {CAUSAL["max_abs_delta_all_methods"]:.3e}; runtime `recsys_ranker` functions matched OBP
  IPS, SNIPS, DR and DRos (lambda 10.0) within
  {CAUSAL["max_abs_delta_runtime_vs_obp"]:.3e} (DR runtime helper rounds to 4
  decimals; the other three agree to floating point).
- **Feature PIT microbenchmark** (synthetic 200 entities / 2,000 events, in-process
  `PlatformState`, seed 20261224, `research/experiments/feature-bench-20261224/results.json`):
  {FEATURES["read_latency"]["p50_ms"]:.4f} ms p50, {FEATURES["read_latency"]["p95_ms"]:.4f} ms p95,
  {FEATURES["read_latency"]["p99_ms"]:.4f} ms p99 serving read; 0 future leaks and 0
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
"""
    _write("OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md", text)


# ---------------------------------------------------------------------------
# 3. Retrieval evaluation
# ---------------------------------------------------------------------------


def _best(result: dict[str, Any], metric: str = "recall_at_100") -> tuple[str, float]:
    name = max(result["retrieval"], key=lambda key: result["retrieval"][key][metric])
    return name, float(result["retrieval"][name][metric])


def _pipeline_table(result: dict[str, Any]) -> str:
    prior = result["full_pipeline"]["prior_engine"]
    new = result["full_pipeline"]["upgraded_engine"]
    rows = [
        ["NDCG@10", _f(prior["ndcg_at_10"]), _f(new["ndcg_at_10"])],
        [
            "Retrieval Recall@50",
            _f(prior["retrieval_recall_at_50"]),
            _f(new["retrieval_recall_at_50"]),
        ],
        [
            "All-time repetition violations",
            _i(prior["repetition_violations_all_time"]),
            _i(new["repetition_violations_all_time"]),
        ],
        [
            f"Fallback users (of {new['users_evaluated']})",
            _i(prior["fallback_users"]),
            _i(new["fallback_users"]),
        ],
        ["Latency p50 ms", _f(prior["latency_ms"]["p50"], 2), _f(new["latency_ms"]["p50"], 2)],
        ["Latency p95 ms", _f(prior["latency_ms"]["p95"], 2), _f(new["latency_ms"]["p95"], 2)],
    ]
    return _table(["Metric", "Prior engine in harness", "Upgraded engine in harness"], rows)


def write_retrieval() -> None:
    ml_best, ml_best_val = _best(ML)
    kr_best, kr_best_val = _best(KR)
    ml_legacy = ML["ranking"]["single_baselines"].get("item_knn_legacy_harness", {})
    ml_cos = ML["ranking"]["single_baselines"].get("item_knn", {})
    text = f"""# Retrieval Engine Evaluation ({DATE})

Validation-only evidence on real datasets with the existing frozen protocols
(same splits, same cohorts, same train-only fitting). One seed (7). No final-test
key was consumed. Full-catalog top-K uses identical eligibility (exclude the
user's training history) for every method.

## MovieLens-32M validation (cohort 600 users, catalog 87,585 items)

Protocol: `{ML["protocol_id"]}`. Retrieval candidates: top-1000 full-catalog.

{_table(["Method", "Recall@50", "Recall@100", "Recall@500", "Recall@1000", "NDCG@10", "sec/user"], _retrieval_rows(ML))}

- Highest Recall@100: `{ml_best}` ({_f(ml_best_val)}). Full-catalog ordering is
  ItemKNN > RRF > popularity > BPR > time-popularity > BERT4Rec > GRU4Rec >
  content. LambdaMART and sequential models are compared on shared candidates
  and in `RANKING_MODEL_COMPARISON.md` and `SEQUENTIAL_RECOMMENDATION_REPORT.md`.
- The prior engine's effective retrieval signal was genre content cosine
  (`content_genre`): Recall@100 {_f(ML["retrieval"]["content_genre"]["recall_at_100"])}
  and NDCG@10 {_f(ML["retrieval"]["content_genre"]["ndcg_at_10"])}. This explains
  the low retrieval recall observed in the frozen full-pipeline artifact.
- ItemKNN is **true cosine KNN** in this table. The frozen research harness
  (`csbench.models.ItemKNN.score_batch`) stored 1/sqrt(D_j) in both H and Xn^T,
  which multiplies every history item by an extra 1/sqrt(D_j). That is not
  cosine similarity. On shared candidates the legacy weighting scores NDCG@10
  {_f(ml_legacy.get("ndcg_at_10"))} vs {_f(ml_cos.get("ndcg_at_10"))} for
  corrected cosine KNN. Frozen artifacts were not modified; the defect is
  disclosed here and the upgrade tables use corrected cosine KNN.

### Full pipeline: prior vs upgraded engine (50 cohort users)

{_pipeline_table(ML)}

Upgraded configuration: BPR-MF (dim 64) item embeddings as catalog embeddings,
versioned retrieval index (`{ML["full_pipeline"]["upgraded_engine"]["retrieval_index_version"]}`,
index build {_f(ML["full_pipeline"]["upgraded_engine"].get("index_build_seconds"), 1)} s,
{_i(ML["full_pipeline"]["upgraded_engine"]["index_health"]["item_item_edges"])} item-item edges,
{_i(ML["full_pipeline"]["upgraded_engine"]["index_health"]["transition_edges"])} transition edges),
sources two_tower/item_item/session/time_aware popularity/cold_start, and
`repetition_policy=suppress_consumed`.

## KuaiRec v2 validation (cohort 600 users, catalog 10,728 items)

Protocol: `{KR["protocol_id"]}`. Fit pairs (cohort users, train band): {_i(KR["fit_pairs"])}.

{_table(["Method", "Recall@50", "Recall@100", "Recall@500", "Recall@1000", "NDCG@10", "sec/user"], _retrieval_rows(KR))}

- Highest Recall@100: `{kr_best}` ({_f(kr_best_val)}).
- Highest Recall@100 is `time_popularity` ({_f(kr_best_val)}), ahead of RRF
  ({_f(KR["retrieval"]["rrf_hybrid"]["recall_at_100"])}) and BPR-MF
  ({_f(KR["retrieval"]["bpr_mf"]["recall_at_100"])}); collaborative models beat
  content categories at Recall@100 but time-aware popularity wins at every
  reported cutoff in this validation run. The upgraded pipeline below still
  improves over the prior engine.
- LightGCN training time: {_f(KR["retrieval"]["lightgcn"].get("train_seconds"), 1)} s (dim 32, 2 layers, 80 steps, CPU); its
  scoring time was not recorded separately (n/a in the table). LightGCN Recall@100
  ({_f(KR["retrieval"]["lightgcn"]["recall_at_100"])}) is below BPR-MF in this compact configuration.
  GRU4Rec training time: {_f(KR["retrieval"]["gru4rec"].get("train_seconds"), 1)} s;
  BERT4Rec training time: {_f(KR["retrieval"]["bert4rec"].get("train_seconds"), 1)} s.

### Full pipeline: prior vs upgraded engine (50 cohort users)

{_pipeline_table(KR)}

Upgraded index: `{KR["full_pipeline"]["upgraded_engine"]["retrieval_index_version"]}`
(build {_f(KR["full_pipeline"]["upgraded_engine"].get("index_build_seconds"), 1)} s).

## Interpretation

- Replacing genre/category content embeddings with collaborative item embeddings
  and adding offline item-item, transition and time-popularity sources raises
  retrieval recall and full-pipeline NDCG on both datasets in this validation run.
- Hybrid RRF is a diagnostic fusion baseline; it helps only when its component
  lists contain complementary recall. The per-dataset tables show whether it
  beats the best single retriever; no universal rule is claimed.
- **Latency cost:** the upgraded pipeline was slower in these 50-user harness
  runs: MovieLens p50 {_f(ML["full_pipeline"]["prior_engine"]["latency_ms"]["p50"], 1)} ms -> {_f(ML["full_pipeline"]["upgraded_engine"]["latency_ms"]["p50"], 1)} ms,
  KuaiRec p50 {_f(KR["full_pipeline"]["prior_engine"]["latency_ms"]["p50"], 1)} ms -> {_f(KR["full_pipeline"]["upgraded_engine"]["latency_ms"]["p50"], 1)} ms. The extra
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
"""
    _write("RETRIEVAL_ENGINE_EVALUATION.md", text)


# ---------------------------------------------------------------------------
# 5. Sequential report
# ---------------------------------------------------------------------------


def write_sequential() -> None:
    def seq_rows(result: dict[str, Any]) -> list[list[str]]:
        rows = []
        for name in ("gru4rec", "bert4rec", "rrf_hybrid"):
            m = result["retrieval"].get(name)
            if not m:
                continue
            rows.append(
                [
                    name,
                    _f(m["recall_at_50"]),
                    _f(m["recall_at_100"]),
                    _f(m["recall_at_500"]),
                    _f(m["ndcg_at_10"]),
                    _f(m.get("train_seconds"), 1) if m.get("train_seconds") is not None else "n/a",
                    _f(m.get("seconds_per_user_scoring", m.get("seconds_per_user")), 3)
                    if m.get("seconds_per_user_scoring", m.get("seconds_per_user")) is not None
                    else "n/a",
                ]
            )
        return rows

    text = f"""# Sequential Recommendation Report ({DATE})

Validation-only comparison of compact sequential reference models on real
timestamped interaction sequences (one seed, 7).

## Implemented research adapters

- **GRU4Rec** (`csbench.advanced_models.GRU4Rec`): item embedding + GRU encoder,
  sampled-softmax next-item training, full-catalog scoring in batches.
- **BERT4Rec** (`csbench.advanced_models.BERT4Rec`): one bidirectional
  transformer block, Cloze-style masked-position training (last position and
  random earlier positions), trailing mask token for next-item inference.
- Existing **SASRec** compact baseline (`csbench.models.SASRecBaseline`) remains
  unchanged; its frozen KuaiRec final artifact reports NDCG@10 0.0810 on shared
  sampled candidates (see `docs/COMPETITIVE_BENCHMARK_REPORT.md`).

All three are compact CPU references, not tuned reproductions of the papers.

## MovieLens-32M validation (600 users, sequences from train band only)

{_table(["Model / fusion", "Recall@50", "Recall@100", "Recall@500", "NDCG@10", "Train s", "Score s/user"], seq_rows(ML))}

- GRU4Rec and BERT4Rec use train-band sequences from all users (up to 200k
  sequences), one epoch of 150 sampled steps, dim 32, maxlen 30, 32 sampled
  negatives. Histories are truncated to the most recent 50 items.

## KuaiRec v2 validation (600 users, sequences from train band only)

{_table(["Model / fusion", "Recall@50", "Recall@100", "Recall@500", "NDCG@10", "Train s", "Score s/user"], seq_rows(KR))}

## Findings and limits

- Compare these full-catalog numbers with popularity and ItemKNN in
  `RETRIEVAL_ENGINE_EVALUATION.md`. **Negative result:** on MovieLens-32M
  validation full-catalog Recall@100 was {_f(ML["retrieval"]["gru4rec"]["recall_at_100"])} for GRU4Rec and
  {_f(ML["retrieval"]["bert4rec"]["recall_at_100"])} for BERT4Rec, far below ItemKNN
  ({_f(ML["retrieval"]["item_knn"]["recall_at_100"])}) and RRF ({_f(ML["retrieval"]["rrf_hybrid"]["recall_at_100"])}); on KuaiRec,
  GRU4Rec ({_f(KR["retrieval"]["gru4rec"]["recall_at_100"])}) and BERT4Rec ({_f(KR["retrieval"]["bert4rec"]["recall_at_100"])}) were below
  time-aware popularity ({_f(KR["retrieval"]["time_popularity"]["recall_at_100"])}). These compact sequential
  adapters are not retained as default retrievers under this evidence. Sequence
  models are useful only where they beat non-sequential retrievers under the
  same eligibility; these tables do not show that here.
- **Not measured:** sequence-length sensitivity, new-session performance,
  user-history-length sensitivity, and MRR/HR at multiple cutoffs for the new
  adapters. These are open gaps, not claimed results.
- Sequential models should not be used where event order or timestamps are
  unreliable. The Amazon Reviews 2023 and Criteo shard experiments rely on
  timestamps/sparse features and were not given sequential models; the
  timestamp quality of each dataset is documented in its dataset manifest.
- Training used sampled negatives and full-catalog top-K evaluation excludes
  training history for all models.
"""
    _write("SEQUENTIAL_RECOMMENDATION_REPORT.md", text)


# ---------------------------------------------------------------------------
# 4. Ranking comparison
# ---------------------------------------------------------------------------


def _ci_text(entry: dict[str, Any]) -> str:
    return (
        f"delta {_f(entry.get('delta'))} "
        f"[{_f(entry.get('ci_low'))}, {_f(entry.get('ci_high'))}], "
        f"p={_f(entry.get('p_value_two_sided'), 4)}"
    )


def write_ranking() -> None:
    ranking = ML["ranking"]
    single_rows = []
    for name, m in ranking["single_baselines"].items():
        single_rows.append(
            [
                name,
                _f(m["ndcg_at_10"]),
                _f(m["hit_rate_at_10"]),
                _f(m["mrr_at_10"]),
                _f(m["recall_at_10"]),
                _f(m["map_at_10"]),
                _f(m["candidate_auc"]),
            ]
        )
    lambda_rows = []
    for name, m in ranking["lambda_rank"].items():
        lambda_rows.append(
            [
                name,
                _f(m["ndcg_at_10"]),
                _f(m["hit_rate_at_10"]),
                _f(m["mrr_at_10"]),
                _f(m["recall_at_10"]),
                _f(m["map_at_10"]),
                _f(m["candidate_auc"]),
            ]
        )
    comparisons_dict = ranking["comparisons"]
    comparisons = [[key, _ci_text(value)] for key, value in ranking["comparisons"].items()]
    importance = ranking["feature_importance_gain"].get("all_features", {})
    top_importance = sorted(importance.items(), key=lambda row: -row[1])[:8]
    imp_text = ", ".join(f"`{name}` {value:.1f}" for name, value in top_importance)
    text = f"""# Ranking Model Comparison ({DATE})

Validation-only comparison on MovieLens-32M shared candidates (all validation
positives + 99 sampled unseen negatives per user; 10 items ranked). Baseline
scores come from train-band artifacts only. `item_knn` is true cosine KNN;
`item_knn_legacy_harness` is the frozen harness weighting (extra 1/sqrt(D_j)).

## Protocol

- Dataset: MovieLens-32M protocol `{ML["protocol_id"]}` (validation band).
- Cohort: {ML["cohort_size"]} users; seed 7.
- Ranker fitting: {ranking["validation_user_split"]["ranker_train_users"]} randomly chosen validation users
  (split seed {ranking["validation_user_split"]["split_seed"]}); evaluation on the disjoint
  {ranking["validation_user_split"]["ranker_eval_users"]} validation users. Validation labels were used to fit
  the ranker, so these are model-development numbers, not final-test numbers.
- Features ({len(ranking["feature_names"])}): {", ".join("`" + name + "`" for name in ranking["feature_names"])}.
- LambdaMART: LightGBM `objective=lambdarank`, 120 trees, lr 0.05, 15 leaves,
  min_child_samples 20, seed 7; no hyperparameter search; ranking scores are
  not calibrated probabilities.

## Single-model baselines (evaluation users)

{_table(["Model", "NDCG@10", "HR@10", "MRR@10", "Recall@10", "MAP@10", "Candidate AUC"], single_rows)}

## LambdaMART and feature-group ablations (evaluation users)

{_table(["Ranker / feature set", "NDCG@10", "HR@10", "MRR@10", "Recall@10", "MAP@10", "Candidate AUC"], lambda_rows)}

Best single baseline: `{ranking["best_single_baseline"]}`. The ablation rows show
whether popularity, collaborative, sequential and content features add value
under this compact protocol. The full feature list includes both ItemKNN
variants; ablations use compact feature groups as recorded in the runner.
**Negative result:** the all-features LambdaMART NDCG@10
({_f(ranking["lambda_rank"]["all_features"]["ndcg_at_10"])}) is slightly below
single-model cosine ItemKNN ({_f(ranking["single_baselines"][ranking["best_single_baseline"]]["ndcg_at_10"])}); the paired
difference ({_ci_text(comparisons_dict["lambda_all_vs_best_single"])}) includes zero. The
ranker does not beat the simple collaborative baseline on this validation
split, and the simple baseline is retained. Feature gain is dominated by
`log_popularity`; the two ItemKNN score columns add smaller gain.

## Paired user-bootstrap comparisons (2,000 resamples)

{_table(["Comparison", "Paired difference [95% CI], two-sided p"], comparisons)}

## Feature importance (gain, all-features model, top 8)

{imp_text}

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
"""
    _write("RANKING_MODEL_COMPARISON.md", text)


# ---------------------------------------------------------------------------
# 6. Slate optimization
# ---------------------------------------------------------------------------


def write_slate() -> None:
    ml_prior = ML["full_pipeline"]["prior_engine"]
    ml_new = ML["full_pipeline"]["upgraded_engine"]
    kr_prior = KR["full_pipeline"]["prior_engine"]
    kr_new = KR["full_pipeline"]["upgraded_engine"]
    rows = [
        [
            "MovieLens-32M validation",
            "prior (suppress_recent)",
            _i(ml_prior["repetition_violations_all_time"]),
            _pct(_repetition_rate(ml_prior)),
            _i(_slate_positions(ml_prior)),
        ],
        [
            "MovieLens-32M validation",
            "upgraded (suppress_consumed)",
            _i(ml_new["repetition_violations_all_time"]),
            _pct(_repetition_rate(ml_new)),
            _i(_slate_positions(ml_new)),
        ],
        [
            "KuaiRec v2 validation",
            "prior (suppress_recent)",
            _i(kr_prior["repetition_violations_all_time"]),
            _pct(_repetition_rate(kr_prior)),
            _i(_slate_positions(kr_prior)),
        ],
        [
            "KuaiRec v2 validation",
            "upgraded (suppress_consumed)",
            _i(kr_new["repetition_violations_all_time"]),
            _pct(_repetition_rate(kr_new)),
            _i(_slate_positions(kr_new)),
        ],
    ]
    text = f"""# Slate Optimization Report ({DATE})

## What changed

- `RerankConfig` now supports an explicit repetition policy:
  - `suppress_recent` (default, backward compatible): suppress the recent
    positive profile window.
  - `suppress_consumed`: suppress every positive consumption event
    (`view`, `click`, `add_to_cart`, `conversion`, `purchase`) within an
    optional `repetition_window_s`. Impressions never suppress.
  - `decay`: never hide a consumed item; subtract
    `repetition_penalty * 2^(-age / repetition_decay_half_life_s)` from its
    score so recent consumption is down-ranked and older items can re-enter.
  - `allow`: no repetition handling.
- Hard constraints (availability, eligibility, price range, blocked
  categories/sellers, sponsor cap, max per category/seller) remain enforced
  before diversity selection. MMR and xQuAD remain configurable diversity modes.
- The API persists the new policy fields in recommendation experiences. Studio's
  Methods & Retrieval tab lists the supported repetition policies read-only; it
  does not provide an editor for repetition or diversity settings (configure
  them through the recommendation-experience API).

## Measured repetition outcomes (validation, 50 users, K=10, seed 7)

{_table(["Dataset / scope", "Policy", "All-time repetition violations", "Rate", "Slate positions"], rows)}

- Both upgraded runs used `repetition_policy=suppress_consumed` with
  `diversity_mode=mmr`, `diversity_lambda=0.15`, and sources
  two_tower/item_item/session/time_aware popularity/cold_start. Repetition was
  zero on these slates; fallback users were {ml_new["fallback_users"]} (MovieLens) and
  {kr_new["fallback_users"]} (KuaiRec).
- **Not blind exclusion:** the runtime does not force one policy. `decay` keeps
  repeat candidates available with a recency penalty (unit-tested with a
  half-life and window), and `allow` exists for products where repeats are the
  desired behavior (for example consumables). Suppression applies only to
  consumption events; impressions are never treated as consumption.
- Unit tests in `tests/test_advanced_platform.py` cover windowed suppression,
  decay ordering and reasons, allow, disabled suppression, impression
  non-suppression, and the fallback when all candidates were consumed.

## Constraint and slate observability

- `RecommendationResult` exposes `constraints_applied`, `source_contributions`
  (generated, retrieved and selected counts per candidate source), `funnel`,
  `retrieval_index_version`, per-item components/contributions/rerank_adjustment,
  and reasons including `diversity_penalty`, `novelty_bonus` and
  `repetition_penalty`. Existing offline evaluation reports diversity, novelty,
  serendipity, catalog coverage, long-tail exposure, popularity bias and
  repetition quality metrics.
- The upgraded engine validation measured repetition, NDCG@10, retrieval recall
  and latency; it did **not** measure per-constraint satisfaction deltas,
  long-term re-exposure, or Pareto tradeoffs between objectives on real data.
  Those remain open evaluations; no diversity/novelty numbers are claimed here.

## Limitations

- All-time repetition is measured against the user's full training history; in
  media domains that is the correct notion of already consumed. For repeatable
  purchases, product-specific windows and decay parameters need online or
  longer-horizon validation.
- Decay is a heuristic exposure control, not a causal model of repeat
  satisfaction or long-term value.
- Slate-level optimization is greedy (MMR/xQuAD), not a global slate optimizer.
- No online experiment was run; all evidence is offline validation.
"""
    _write("SLATE_OPTIMIZATION_REPORT.md", text)


# ---------------------------------------------------------------------------
# 7. Causal methods
# ---------------------------------------------------------------------------


def write_causal() -> None:
    rows = []
    sensitivity = []
    for row in CAUSAL["rows"]:
        if row["clip_min"] in (0.01, 0.05):
            cs, obp, rt = row["causalstream"], row["obp"], row["causalstream_runtime"]
            rows.append(
                [
                    _f(row["clip_min"], 2),
                    row["policy"],
                    _f(cs["ips"], 6),
                    _f(obp["ips"], 6),
                    _f(cs["snips"], 6),
                    _f(obp["snips"], 6),
                    _f(cs["dr"], 6),
                    _f(obp["dr"], 6),
                    _f(cs.get("dr_os", rt["dr_os"]), 6),
                    _f(obp["dr_os"], 6),
                    _f(cs["dm"], 6),
                    _f(row["ess_fraction"], 4),
                    _f(row["max_weight"], 1),
                    _f(abs(rt["dr"] - obp["dr"]) * 1e4, 2),
                ]
            )
        if row["policy"] == "empirical_greedy_eps":
            sensitivity.append(
                [
                    _f(row["clip_min"], 2),
                    _f(row["causalstream"]["ips"], 6),
                    _f(row["causalstream"]["snips"], 6),
                    _f(row["causalstream"]["dr"], 6),
                    _f(
                        row["causalstream"].get("dr_os", row["causalstream_runtime"]["dr_os"]),
                        6,
                    ),
                    _f(row["causalstream"]["dm"], 6),
                    _f(row["ess_fraction"], 4),
                    _f(row["max_weight"], 1),
                    _i(row["support_violations"]),
                ]
            )
    text = f"""# Causal Methods Validation ({DATE})

## Scope and distinction

Recommendation quality, off-policy value estimation (OPE), treatment-effect
estimation and online experimentation are different questions:

- **OPE** estimates the value of a target policy from logged bandit feedback
  with behavior propensities. It requires overlap/positivity and correct
  propensities; it is not a guarantee of online lift.
- **Treatment-effect / uplift methods** (native DML in `causal_dml.py`, and
  external EconML/CausalML) estimate effects of an intervention, not the value
  of a logged recommendation slate. DML, causal forests and uplift learners are
  **not** used as OPE substitutes.
- **Online experiments** remain the reference for causal impact; the platform's
  SRM/CUPED/sequential diagnostics are unchanged.

## Independent reference comparison: Open Bandit Pipeline

- Dataset: Open Bandit Dataset `men` campaign, random log; days 0-2 only
  (same fitting/evaluation rows as the validation dry run of `obd-men-offpolicy-v1`).
  This is validation evidence, not the protected days 3-6 final result.
- Rows: {_i(CAUSAL["eval_rows"])}; observed row-level CTR: {_f(CAUSAL["observed_ctr"], 6)}.
- Reward model: Beta(1,1)-smoothed position-action click rate fit on days 0-2.
- Behavior propensities: random log values; clipped at the listed floor.
- Reference package: PyPI `obp` {CAUSAL["obp_version"]}; estimators **{", ".join(CAUSAL["obp_estimator_classes"])}**.
  DRos used `lambda_={CAUSAL["obp_dr_os_lambda"]}` with single-slot `action_dist`
  (third dimension 1, OBP default position slot 0); each row is evaluated at its
  logged position's policy and Q value.
- CausalStream implementations compared:
  - inline formulas in `research/benchmarks/run_causal_reference.py` for IPS, SNIPS,
    DM and DR (reproducing the frozen OBD runner definitions);
  - runtime functions in `src/causal_stream/recsys_ranker.py`:
    `importance_weighted_policy_value` (IPS), `self_normalized_ips` (SNIPS),
    `doubly_robust_policy_value` (DR; target and logged Q supplied separately; the
    function returns a value rounded to 4 decimals) and
    `shrinkage_doubly_robust` (DRos, shrinkage 10.0). The inline runner calls these
    same runtime functions for the table's `runtime` fields; DM is computed inline
    because there is no standalone runtime DM helper.
- **Agreement (inline formulas vs OBP):** maximum absolute difference across IPS,
  SNIPS, DM and DR over all four clipping floors and both target policies =
  {CAUSAL["max_abs_delta_all_methods"]:.3e} ({CAUSAL["agreement"]}).
- **Agreement (runtime functions vs OBP):** maximum absolute difference across IPS,
  SNIPS, DR and DRos = {CAUSAL["max_abs_delta_runtime_vs_obp"]:.3e}
  ({CAUSAL["runtime_agreement"]}). IPS, SNIPS and DRos match OBP to floating-point
  tolerance; DR differs by up to about 5e-5 because of the runtime 4-decimal
  rounding (the last table column shows the absolute DR runtime difference in
  units of 1e-4).

{_table(["Clip floor", "Target policy", "IPS (CS)", "IPS (OBP)", "SNIPS (CS)", "SNIPS (OBP)", "DR (CS)", "DR (OBP)", "DRos (CS)", "DRos (OBP)", "DM (CS)", "ESS fraction", "Max weight", "abs DR runtime minus OBP x 1e4"], rows)}

For `uniform_random`, the target probability equals the behavior probability
(1/34). At a clipping floor of 0.01 (below 1/34) the weights are 1, so IPS equals
observed CTR (0.005210). At a floor of 0.05 every behavior propensity is clipped
to 0.05, giving equal weights of 0.588: IPS falls to 0.003065 while SNIPS stays
at observed CTR because each weight is the same. DM is independent of clipping
and differs because the reward model's average prediction does not equal the
realized click rate.

## Propensity-clipping sensitivity (empirical greedy policy, days 0-2)

{_table(["Clip floor", "IPS", "SNIPS", "DR", "DRos", "DM", "ESS fraction", "Max weight", "Rows below floor"], sensitivity)}

Low effective sample size (ESS fraction around {_f(next(r["ess_fraction"] for r in CAUSAL["rows"] if r["policy"] == "empirical_greedy_eps"), 3)})
and large weights confirm poor overlap for the greedy target policy. IPS and SNIPS
change with the clipping floor while DM is invariant to clipping, as expected
from their formulas. This is a support problem, not an estimator implementation
bug; the frozen final OBD artifact (days 3-6) reports the same instability and
is not overwritten.

## What was not done

- EconML and CausalML were assessed (see `OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`)
  but not installed or integrated; no treatment-effect comparison against them
  was run. Existing native DML (`causal_dml.py`) retains its unit and refutation
  tests.
- No context-conditional OPE was estimated here; the reward model and behavior
  policy use position/action only.
- Confidence intervals for the validation comparison were not bootstrapped; the
  frozen final OBD report already contains timestamp-cluster bootstrap
  intervals for its estimators.
- Cross-fitting is not applicable to the table-only IPS/SNIPS/DR/DRos/DM
  estimators; it remains a property of the native DML workflow.
- The runtime and OBP comparison covers one real log (OBD men validation days
  0-2), two target policies, four clipping floors and one DRos shrinkage value;
  it is an implementation agreement check, not evidence of estimator accuracy on
  other policies or datasets.
"""
    _write("CAUSAL_METHODS_VALIDATION.md", text)


# ---------------------------------------------------------------------------
# 8. Feature infrastructure
# ---------------------------------------------------------------------------


def write_feature() -> None:
    text = f"""# Feature Infrastructure Assessment ({DATE})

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
- Workload: synthetic {_i(FEATURES["events_written"])} events over
  {_i(FEATURES["n_entities"])} entities (schema `score: float`, `tier: int`,
  `max_age_s=None`, seed {FEATURES["seed"]}), bound with
  `PlatformState.set_feature_contract`, written with `write_features`, and read
  through `query_feature` (serving mode, {_i(FEATURES["n_queries"])} queries)
  using the in-process memory store; no HTTP layer, concurrency or external
  online store.
- Write: {_i(FEATURES["events_written"])} events in {_f(FEATURES["write_ms"], 1)} ms
  ({_i(FEATURES["write_events_per_s"])} events/s).
- Read latency (serving mode): p50 {_f(FEATURES["read_latency_ms"]["p50"], 4)} ms,
  p95 {_f(FEATURES["read_latency_ms"]["p95"], 4)} ms,
  p99 {_f(FEATURES["read_latency_ms"]["p99"], 4)} ms;
  mean {_f(FEATURES["read_latency"]["mean_ms"], 4)} ms.
- Correctness checks on those queries: {_i(FEATURES["correctness"]["status_ok"])} / {_i(FEATURES["n_queries"])}
  returned `status=ok`; future leaks = {FEATURES["correctness"]["future_leaks"]};
  latest-event mismatches = {FEATURES["correctness"]["latest_event_mismatches"]};
  `as_of` training-mode parity = {FEATURES["correctness"]["as_of_mode_parity_checks"] - FEATURES["correctness"]["as_of_mode_parity_mismatches"]}
  / {FEATURES["correctness"]["as_of_mode_parity_checks"]} checks; pre-history query
  returned `status={FEATURES["correctness"]["pre_history_status"]}` with
  `degraded={str(FEATURES["correctness"]["pre_history_degraded"]).lower()}`.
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
"""
    _write("FEATURE_INFRASTRUCTURE_ASSESSMENT.md", text)


# ---------------------------------------------------------------------------
# 9. Serving benchmark
# ---------------------------------------------------------------------------


def write_serving() -> None:
    backend_rows = []
    for name, m in SERVING["backends"].items():
        if "recall_at_k" not in m:
            continue
        backend_rows.append(
            [
                name,
                _f(m.get("build_seconds"), 2),
                _f(m["latency_ms"]["p50"], 2),
                _f(m["latency_ms"]["p95"], 2),
                _f(m["latency_ms"]["p99"], 2),
                _f(m.get("throughput_qps"), 1),
                _f(m.get("recall_at_k")),
                _f(m.get("tie_aware_recall_at_k")),
                _f(m.get("top1_agreement")),
                _f(m.get("tie_aware_top1_agreement")),
            ]
        )
    engine_rows = []
    for name, m in SERVING["engine"].items():
        engine_rows.append(
            [
                name,
                _f(m["recommend_latency_ms"]["p50"], 2),
                _f(m["recommend_latency_ms"]["p95"], 2),
                _f(m["recommend_latency_ms"]["p99"], 2),
                _f(m["retrieval_only_latency_ms"]["p50"], 2),
                _f(m["cold_start_latency_ms"]["p50"], 2),
                _f(m.get("peak_rss_mb"), 0),
            ]
        )
    exact = SERVING["engine"].get("exact_numpy", {})
    funnel = exact.get("funnel", {})
    sources = exact.get("candidate_sources", [])
    ties = SERVING.get("tie_diagnostics", {})
    text = f"""# Recommendation Serving Benchmark ({DATE})

Measured on a real MovieLens-32M catalog metadata slice: {_i(SERVING["catalog_items"])} items with
{SERVING["embedding_dim"]}-dimensional genre embeddings. This is real catalog metadata, not a
trained semantic encoder. Hardware: {SERVING["hardware"]}. One process, sequential calls,
{SERVING["queries"]} queries for vector search (k={SERVING["k"]}), {SERVING.get("engine_calls", 30)} end-to-end calls after warm-up.

## Tie diagnostic (why strict overlap is not enough here)

The binary genre matrix has only {_i(ties.get("unique_embedding_rows"))} unique rows among
{_i(ties.get("catalog_items"))} catalog items. At the exact top-100 cutoff, the mean tie group is
{_f(ties.get("mean_tie_group_at_kth_score"), 1)} items (maximum {_i(ties.get("max_tie_group_at_kth_score"))}): many items have the
same cosine score, so two exact implementations can pick different items at the boundary.
Two metrics are reported:

- **Strict set Recall@100 / Top-1 agreement:** identical item ids to the exact NumPy top-100.
- **Tie-aware Recall@100 / Top-1 agreement:** a returned item counts as relevant when its
  true cosine score is at least the exact kth-highest score minus 1e-5.

## Vector search backends

{_table(["Backend", "Build s", "p50 ms", "p95 ms", "p99 ms", "QPS", "Strict Recall@100", "Tie-aware Recall@100", "Strict Top-1", "Tie-aware Top-1"], backend_rows)}

- `exact_numpy` computes all cosine scores with a NumPy matrix-vector product and selects
  top-k with `argpartition` (the first draft sorted the full catalog in Python and measured
  169.8 ms/query; the vectorised version measures {_f(SERVING["backends"]["exact_numpy"]["latency_ms"]["p50"], 2)} ms/query).
- FAISS `flat` is exact inner product. Its strict overlap is lower only because of tie
  ordering (tie-aware recall {_f(SERVING["backends"].get("faiss_flat", {}).get("tie_aware_recall_at_k"))}); it is not
  faster than the vectorised NumPy backend at this catalog size and 19-d dimension
  ({_f(SERVING["backends"].get("faiss_flat", {}).get("latency_ms", {}).get("p50"), 2)} ms vs {_f(SERVING["backends"]["exact_numpy"]["latency_ms"]["p50"], 2)} ms per query).
- FAISS `hnsw` and `ivf` use default, untuned parameters (`M=16`, `nlist=256`, `nprobe=8`).
  HNSW is fast but has poor tie-aware recall on this duplicate-heavy matrix; IVF is in
  between. These defaults are not suitable for this data without tuning.
- **Operational decision:** exact NumPy remains the default backend. FAISS stays an
  optional adapter for larger/higher-dimensional catalogs where measurements show a gain;
  this benchmark does not show one at 87,585 x 19 on CPU.

## End-to-end recommendation engine

Configuration: two_tower (quota 100) + popularity (50) + cold_start (20),
K=10, top_k_retrieve=100, MMR diversity lambda 0.15, repetition policy `decay`.
Profile built from 40 visible events; catalog {_i(SERVING["catalog_items"])} items.

{_table(["Engine backend", "Recommend p50 ms", "p95 ms", "p99 ms", "Retrieval-only p50 ms", "Cold-start p50 ms", "Peak RSS MB"], engine_rows)}

Funnel (exact engine): {json.dumps(funnel)}.
Candidate contributions (exact engine): {json.dumps(sources)}.

- Both engine paths return the same funnel and candidate source counts; the vector
  search is a small part of end-to-end time. Retrieval-only p50 is
  {_f(exact.get("retrieval_only_latency_ms", {}).get("p50"), 1)} ms (exact) vs
  {_f(SERVING["engine"].get("faiss_hnsw", {}).get("retrieval_only_latency_ms", {}).get("p50"), 1)} ms (HNSW), while end-to-end p50 is
  {_f(exact.get("recommend_latency_ms", {}).get("p50"), 1)} ms vs
  {_f(SERVING["engine"].get("faiss_hnsw", {}).get("recommend_latency_ms", {}).get("p50"), 1)} ms. Per-call Python work over the 87,585-item
  catalog (eligibility filtering, popularity/cold-start candidate materialisation,
  profile building, scoring and re-ranking of 150 candidates) dominates. Optimising that
  path is the next serving task; no claim of low-latency serving is made.

## Failure behavior observed

- Cold-start queries (anonymous, no events) return a popularity fallback slate; their p50
  is listed above and they do not fail.
- The FAISS HNSW engine path returned valid slates with the same funnel shape.
- Zero-vector queries and empty eligibility sets return empty candidate lists in
  `retrieval_backends` unit tests; an unconfigured retrieval index is reported as
  `not configured` with no fabricated latency in the API/Ops endpoints.

## Limitations

- Shared cloud sandbox, CPU-only; latencies are not production SLOs and vary with host
  load. No network, TLS, auth, queueing, or concurrency load was included; QPS is a
  sequential single-process figure. Latency percentiles for vector search are computed
  from per-query batch averages, so p50/p95/p99 coincide.
- Genre embeddings are 19-d metadata features. Learned embeddings (for example BPR 64-d)
  have different kernel/memory behavior and higher-dimensional vectors reduce ties.
- Ranking latency is included in the end-to-end call but not isolated from re-ranking;
  retrieval-only p50 is shown separately.
- No GPU retrieval/training, no feature-lookup latency, no TorchRec/Merlin/Qdrant/Vespa
  benchmark was run.
- Engine initialization/first-call time is excluded from steady-state percentiles; peak
  RSS is a process-lifetime high-water mark for both engine runs together.
"""
    _write("RECOMMENDATION_SERVING_BENCHMARK.md", text)


# ---------------------------------------------------------------------------
# 10. Integration and dependency register
# ---------------------------------------------------------------------------


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def write_register() -> None:
    from causal_stream.method_registry import registry_summary

    summary = registry_summary()
    optional = [
        "faiss-cpu",
        "lightgbm",
        "scikit-learn",
        "scipy",
        "obp",
    ]
    opt_rows = [
        [name, _pkg_version(name), purpose, "optional research extra", "not in pyproject/uv.lock"]
        for name, purpose in zip(
            optional,
            [
                "FAISS embedding backend adapter and serving/retrieval benchmark",
                "LambdaMART ranking baseline adapter",
                "Installed transitively with LightGBM/OBP; used by OBP reference",
                "Installed transitively; sparse utilities in research environment",
                "Open Bandit Pipeline independent OPE reference (validation runner only)",
            ],
            strict=True,
        )
    ]
    status_rows = [[name, str(count)] for name, count in summary["by_status"].items()]
    family_rows = [[name, str(count)] for name, count in summary["by_family"].items()]
    text = f"""# Integration and Dependency Register ({DATE})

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

{_table(["Package", "Installed version", "Why it is needed", "Scope", "Dependency status"], opt_rows)}

Licenses: faiss-cpu MIT; lightgbm MIT; scikit-learn BSD-3-Clause; scipy
BSD-3-Clause; obp Apache-2.0. Specific advisories found for external projects
are documented in `OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`. An exhaustive package
vulnerability scan (for example `pip-audit`) was not run in this upgrade.

## Method registry summary

Total entries: {summary["total"]}.

{_table(["Status", "Entries"], status_rows)}

{_table(["Family", "Entries"], family_rows)}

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
"""
    _write("INTEGRATION_AND_DEPENDENCY_REGISTER.md", text)


def write_experiment_register() -> None:
    import hashlib

    def _sha(name: str) -> str:
        return hashlib.sha256((EXP / name / "results.json").read_bytes()).hexdigest()

    def _best(result: dict[str, Any], metric: str) -> tuple[str, float]:
        key = max(result["retrieval"], key=lambda name: result["retrieval"][name][metric])
        return key, float(result["retrieval"][key][metric])

    ml_best_r100, ml_best_r100_v = _best(ML, "recall_at_100")
    kr_best_r100, kr_best_r100_v = _best(KR, "recall_at_100")
    comp = ML["ranking"]["comparisons"]
    ml_pipe_prior = ML["full_pipeline"]["prior_engine"]
    ml_pipe_new = ML["full_pipeline"]["upgraded_engine"]
    kr_pipe_prior = KR["full_pipeline"]["prior_engine"]
    kr_pipe_new = KR["full_pipeline"]["upgraded_engine"]
    rows = [
        [
            "M1 MovieLens retrieval",
            "Collaborative embeddings plus item-item/transition/time-popularity retrieval recover the near-zero content-genre retrieval recall on MovieLens-32M validation.",
            "content_genre (prior engine embedding); popularity; legacy ItemKNN weighting",
            "Corrected cosine ItemKNN, BPR-MF, LightGCN (not run on ML), GRU4Rec, BERT4Rec, RRF over the same top-1000 full-catalog eligibility",
            f"MovieLens-32M, protocol {ML['protocol_id']}, validation band, cohort 600",
            "csbench.advanced_models + retrieval_backends; seed 7",
            f"{_f(ML['runtime_s'], 1)} s",
            f"Best Recall@100: {ml_best_r100} {_f(ml_best_r100_v)}; content_genre R@100 {_f(ML['retrieval']['content_genre']['recall_at_100'])}; legacy ItemKNN NDCG@10 {_f(ML['ranking']['single_baselines']['item_knn_legacy_harness']['ndcg_at_10'])} vs cosine {_f(ML['ranking']['single_baselines']['item_knn']['ndcg_at_10'])}",
            "Not computed (single seed)",
            "KEEP collaborative/KNN/BPR retrieval as validation evidence; DISCARD legacy KNN weighting as a defect; GRU4Rec/BERT4Rec not kept as default (low full-catalog recall)",
            _sha("upgrade-movielens-validation-20261224"),
        ],
        [
            "M2 MovieLens pipeline",
            "Versioned retrieval index with collaborative embeddings, retrieval-index sources and suppress_consumed removes repetition violations and raises retrieval recall/NDCG.",
            "Prior engine (genre embeddings, suppress_recent)",
            "BPR embeddings, retrieval index, two_tower/item_item/session/time popularity/cold_start, suppress_consumed, MMR",
            f"MovieLens-32M, protocol {ML['protocol_id']}, validation band, 50 pipeline users",
            "RecommendationEngine; seed 7",
            f"{_f(ML['runtime_s'], 1)} s total runner; index build {_f(ML['full_pipeline']['upgraded_engine'].get('index_build_seconds'), 1)} s",
            f"NDCG@10 {_f(ml_pipe_prior['ndcg_at_10'])} -> {_f(ml_pipe_new['ndcg_at_10'])}; Recall@50 {_f(ml_pipe_prior['retrieval_recall_at_50'])} -> {_f(ml_pipe_new['retrieval_recall_at_50'])}; repetition {ml_pipe_prior['repetition_violations_all_time']} -> {ml_pipe_new['repetition_violations_all_time']}",
            "Not computed (single seed, 50 users)",
            "KEEP as validation evidence for the upgraded engine; final-test protocol not consumed",
            _sha("upgrade-movielens-validation-20261224"),
        ],
        [
            "M3 MovieLens ranking",
            "A strong classical learning-to-rank baseline (LambdaMART) plus feature-group ablations shows which signals matter on shared candidates.",
            "Single-model baselines on the same candidates",
            "LightGBM LambdaMART with four feature-group ablations and paired user bootstrap",
            "MovieLens-32M validation, 300 ranker-train / 300 ranker-eval users, 100 candidates/user",
            "LambdaMART (120 trees, lr 0.05, 15 leaves); seed 7",
            f"{_f(ML.get('runtime_s'), 1)} s total runner",
            f"Best single {ML['ranking']['best_single_baseline']}; LambdaMART all-features NDCG@10 {_f(ML['ranking']['lambda_rank']['all_features']['ndcg_at_10'])}; delta vs best single {_f(comp['lambda_all_vs_best_single']['delta'])} [{_f(comp['lambda_all_vs_best_single']['ci_low'])}, {_f(comp['lambda_all_vs_best_single']['ci_high'])}]",
            "Paired user bootstrap 2,000 resamples (see RANKING_MODEL_COMPARISON.md)",
            "KEEP LambdaMART as a serious baseline and ablation tool; not promoted to default scorer",
            _sha("upgrade-movielens-validation-20261224"),
        ],
        [
            "K1 KuaiRec retrieval",
            "Collaborative retrieval beats content categories on the temporal validation band.",
            "content_categories; popularity",
            "ItemKNN, BPR-MF, LightGCN (80 CPU steps), GRU4Rec, BERT4Rec, RRF",
            f"KuaiRec v2, protocol {KR['protocol_id']}, validation band, cohort 600",
            "csbench.advanced_models + retrieval_backends; seed 7",
            f"{_f(KR['runtime_s'], 1)} s",
            f"Best Recall@100: {kr_best_r100} {_f(kr_best_r100_v)}; bpr {_f(KR['retrieval']['bpr_mf']['recall_at_100'])}; lightgcn {_f(KR['retrieval']['lightgcn']['recall_at_100'])}; content {_f(KR['retrieval']['content_categories']['recall_at_100'])}",
            "Not computed (single seed)",
            "KEEP BPR/time-popularity as validation evidence; DISCARD LightGCN with this compact CPU configuration as a negative result (below BPR); do not tune on final test",
            _sha("upgrade-kuairec-validation-20261224"),
        ],
        [
            "K2 KuaiRec pipeline",
            "Same upgraded engine configuration improves the KuaiRec full pipeline and removes repetition violations.",
            "Prior engine (category embeddings, suppress_recent)",
            "BPR embeddings, retrieval index, suppress_consumed, MMR",
            f"KuaiRec v2, protocol {KR['protocol_id']}, validation band, 50 pipeline users",
            "RecommendationEngine; seed 7",
            f"{_f(KR['runtime_s'], 1)} s total runner",
            f"NDCG@10 {_f(kr_pipe_prior['ndcg_at_10'])} -> {_f(kr_pipe_new['ndcg_at_10'])}; Recall@50 {_f(kr_pipe_prior['retrieval_recall_at_50'])} -> {_f(kr_pipe_new['retrieval_recall_at_50'])}; repetition {kr_pipe_prior['repetition_violations_all_time']} -> {kr_pipe_new['repetition_violations_all_time']}",
            "Not computed (single seed, 50 users)",
            "KEEP as validation evidence; final-test protocol not consumed",
            _sha("upgrade-kuairec-validation-20261224"),
        ],
        [
            "C1 OBD estimator reference check",
            "CausalStream inline OPE formulas and runtime recsys_ranker functions (IPS/SNIPS/DR/DRos) match Open Bandit Pipeline on the OBD validation rows.",
            "Open Bandit Pipeline 0.4.1 estimators (IPS, SNIPS, DM, DR, DRos lambda 10)",
            "Inline formulas plus runtime functions importance_weighted_policy_value, self_normalized_ips, doubly_robust_policy_value, shrinkage_doubly_robust across four clipping floors and two target policies",
            "Open Bandit Dataset men campaign, days 0-2 validation rows",
            "OBP 0.4.1; context-free reward model; single-slot DRos position",
            f"{_f(CAUSAL.get('runtime_s'), 1)} s",
            f"Inline max abs delta {CAUSAL['max_abs_delta_all_methods']:.3e}; runtime max abs delta {CAUSAL['max_abs_delta_runtime_vs_obp']:.3e} (DR helper rounds to 4 decimals); rows {_i(CAUSAL['eval_rows'])}; observed CTR {_f(CAUSAL['observed_ctr'], 6)}",
            "Not bootstrapped (equivalence check)",
            "KEEP as implementation-agreement evidence; no estimator change; final days 3-6 artifact unchanged",
            _sha("upgrade-causal-reference-validation-20261224"),
        ],
        [
            "F1 Feature PIT microbenchmark",
            "Point-in-time feature reads through PlatformState leak no future events, return the latest eligible event and have low median latency on a synthetic in-process workload.",
            "No prior feature lookup latency evidence",
            "Contract bind, 2,000-event write, 1,000 serving-mode reads, 20 serving/as_of parity checks and a pre-history query via PlatformState",
            "Synthetic 200-entity / 2,000-event feature log (not a public dataset); seed 20261224",
            "PlatformState + PointInTimeFeatureStore (in-process memory store); seed 20261224",
            f"{_f(FEATURES['runtime_s'], 2)} s",
            f"Read p50 {_f(FEATURES['read_latency_ms']['p50'], 4)} ms, p95 {_f(FEATURES['read_latency_ms']['p95'], 4)} ms, p99 {_f(FEATURES['read_latency_ms']['p99'], 4)} ms; write {_f(FEATURES['write_ms'], 1)} ms for 2,000 events; future leaks {FEATURES['correctness']['future_leaks']}; latest-event mismatches {FEATURES['correctness']['latest_event_mismatches']}; parity mismatches {FEATURES['correctness']['as_of_mode_parity_mismatches']}",
            "Not computed (microbenchmark)",
            "KEEP as synthetic PIT correctness and latency evidence; not a production capacity result",
            _sha("feature-bench-20261224"),
        ],
        [
            "S1 Serving benchmark",
            "Exact NumPy vs FAISS flat/HNSW/IVF retrieval and end-to-end engine latency/recall on the real MovieLens catalog metadata.",
            "Exact NumPy cosine; exact-engine end-to-end",
            "FAISS flat/HNSW/IVF adapters; vectorised exact top-k; engine heap top-quota selection",
            "MovieLens-32M catalog metadata (87,585 items, 19-d genres), 100 queries, 30 engine calls",
            "ExactEmbeddingBackend, FaissEmbeddingBackend; seed 20261224",
            f"{_f(SERVING['runtime_s'], 1)} s",
            f"exact {_f(SERVING['backends']['exact_numpy']['latency_ms']['p50'], 2)} ms/query; flat recall {_f(SERVING['backends']['faiss_flat']['recall_at_k'])} strict / {_f(SERVING['backends']['faiss_flat']['tie_aware_recall_at_k'])} tie-aware; HNSW tie-aware {_f(SERVING['backends']['faiss_hnsw']['tie_aware_recall_at_k'])}; IVF tie-aware {_f(SERVING['backends']['faiss_ivf']['tie_aware_recall_at_k'])}; engine p50 exact {_f(SERVING['engine']['exact_numpy']['recommend_latency_ms']['p50'], 1)} ms vs HNSW {_f(SERVING['engine']['faiss_hnsw']['recommend_latency_ms']['p50'], 1)} ms",
            "Not computed (single-process latency benchmark)",
            "KEEP vectorised exact NumPy as default; KEEP FAISS as optional adapter; DISCARD default HNSW/IVF for this duplicate-heavy 19-d workload; engine Python overhead remains open",
            _sha("serving-bench-20261224"),
        ],
    ]
    text = f"""# Upgrade Validation Experiment Register ({DATE})

This register records the controlled validation experiments run for the advanced
upgrade. All runs are validation-only: they did not call the final-test ledger
writer, did not consume a protected final-test key and did not overwrite the 10
frozen final artifacts. They were run directly with the scripts listed below,
not through `research/autoresearch/real_data_gate.py` (that gate expects the
frozen multi-seed validation artifact schema and appends to
`research/autoresearch/results_real.tsv`); the keep/discard decisions below are
recorded here instead.

{_table(["Experiment", "Hypothesis", "Baseline", "Controlled change", "Dataset / split", "Model / seed", "Runtime", "Measured metrics", "Confidence interval", "Keep / discard decision", "results.json SHA-256"], rows)}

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
"""
    path = EXP / "UPGRADE_VALIDATION_REGISTER.md"
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(text.splitlines())} lines)")


def main() -> int:
    write_architecture()
    write_oss_assessment()
    write_retrieval()
    write_ranking()
    write_sequential()
    write_slate()
    write_causal()
    write_feature()
    write_serving()
    write_register()
    write_experiment_register()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
