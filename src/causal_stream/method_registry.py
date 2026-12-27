"""Unified registry of recommendation, retrieval, ranking, causal and feature methods.

The registry separates native CausalStream code, production-approved methods,
integrated external adapters (optional research dependencies), experimental
implementations and external reference projects that are not integrated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "STATUS_DEFINITIONS",
    "MethodSpec",
    "get_method",
    "list_methods",
    "registry_summary",
]

STATUS_DEFINITIONS: dict[str, str] = {
    "native": "Implemented in this repository and unit-tested; not yet marked production-approved.",
    "production_approved": "Implemented in CausalStream runtime code, covered by tests, and enabled by default configuration.",
    "integrated_adapter": "External library or method called through an optional adapter; not a core dependency.",
    "experimental": "Research-only reference implementation in research/; results are validation or final-test evidence only.",
    "external_reference": "Assessed external project; no code from it is integrated or represented as production-ready.",
}


@dataclass(frozen=True)
class MethodSpec:
    """One registry entry with provenance, interfaces, requirements and evidence."""

    id: str
    name: str
    family: str
    status: str
    task_compatibility: tuple[str, ...]
    dataset_compatibility: tuple[str, ...]
    input_schema: str
    feature_requirements: str
    training_interface: str
    inference_interface: str
    evaluation_protocol: str
    hardware: str
    latency_profile: str
    memory_profile: str
    artifact_version: str
    dependencies: tuple[str, ...]
    license: str
    reproduction_status: str
    evidence: tuple[str, ...] = ()
    limitations: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUS_DEFINITIONS:
            raise ValueError(f"unknown registry status {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, tuple):
                data[key] = list(value)
        return data


_DEFAULT_LATENCY: dict[str, str] = {
    "retrieval": (
        "Per request O(catalog x dim) exact scan or sparse CSR lookup; measured exact NumPy "
        "cosine 1.89 ms/query at 87,585 x 19 on CPU; item-item CSR lookup bounded by seed degree."
    ),
    "vector_search": (
        "Per query: exact NumPy 1.89 ms at 87,585 x 19; FAISS flat 2.53 ms; default HNSW/IVF "
        "0.18-0.21 ms with lower tie-aware recall on the benchmark matrix."
    ),
    "sequential": (
        "Compact CPU adapter; per-request encoder + candidate scoring. No serving latency measured; "
        "validation training took seconds to ~100 s per run."
    ),
    "ranking": (
        "Per request: score top-K candidates; measured offline fit/evaluation only. Serving latency "
        "is not isolated from retrieval/re-ranking in the end-to-end benchmark."
    ),
    "reranking": "Per slate: greedy O(K^2) diversity or O(K log K); CPU cost at K<=100 is unit-scale.",
    "bandit": "Per request: O(d^2) LinUCB or Thompson update; CPU microseconds at d<=64 (analytical).",
    "causal_evaluation": "Offline batch estimator O(n) per evaluation; no per-request serving path.",
    "experiment": "Offline analysis; no per-request serving path.",
    "feature": (
        "Per query: point-in-time feature read; measured p50/p95/p99 in "
        "docs/FEATURE_INFRASTRUCTURE_ASSESSMENT.md on a single-process benchmark."
    ),
    "large_scale_training": "Not measured; external GPU training system (assessment only).",
    "external_model_framework": "Not measured; external project (assessment only).",
    "autonomous_research": "Offline experiment gate; no per-request serving path.",
}

_DEFAULT_MEMORY: dict[str, str] = {
    "retrieval": (
        "O(catalog x dim) embeddings + O(nnz) CSR index; CPU-only; serving benchmark peak RSS ~600 MB "
        "for an 87,585 x 19 catalog."
    ),
    "vector_search": "O(catalog x dim) embeddings plus index; benchmark peak RSS ~600 MB at 87,585 x 19.",
    "sequential": "Compact CPU model; memory not separately measured in the validation runs.",
    "ranking": "LightGBM 120-tree model on 13 features (research-only); memory not separately measured.",
    "reranking": "O(K) slate state; negligible memory at K<=100.",
    "bandit": "O(d^2) covariance per arm/context dimension; small at d<=64.",
    "causal_evaluation": "O(n) row arrays for batch evaluation; depends on log size.",
    "experiment": "O(n) batch arrays; no persistent runtime footprint.",
    "feature": "In-process point-in-time store: O(events) memory; no external feature service.",
    "large_scale_training": "Not measured; external system requirement (assessment only).",
    "external_model_framework": "Not measured; external project (assessment only).",
    "autonomous_research": "O(1) script footprint; no runtime service.",
}


def _m(
    id: str,
    name: str,
    family: str,
    status: str,
    *,
    tasks: str = "ranking,recommendation",
    datasets: str = "any catalog + event schema",
    inputs: str = "item_ids, catalog metadata, user events",
    features: str = "catalog embeddings or item ids; point-in-time event history",
    train: str = "no fitting at serve time; offline fit or closed form",
    infer: str = "synchronous Python API with bounded k",
    protocol: str = "temporal holdout or shared-candidate offline evaluation",
    hardware: str = "CPU",
    latency: str = "not benchmarked",
    memory: str = "not benchmarked",
    artifact: str = "in-memory / none",
    deps: tuple[str, ...] = ("numpy",),
    lic: str = "Proprietary source-available (this repository)",
    repro: str = "unit_tested",
    evidence: tuple[str, ...] = (),
    limits: str = "",
) -> MethodSpec:
    if latency in ("", "not benchmarked"):
        latency = _DEFAULT_LATENCY.get(family, "Not measured; see limitations.")
    if memory in ("", "not benchmarked"):
        memory = _DEFAULT_MEMORY.get(family, "Not measured; see limitations.")
    return MethodSpec(
        id=id,
        name=name,
        family=family,
        status=status,
        task_compatibility=tuple(tasks.split(",")),
        dataset_compatibility=tuple(datasets.split(",")),
        input_schema=inputs,
        feature_requirements=features,
        training_interface=train,
        inference_interface=infer,
        evaluation_protocol=protocol,
        hardware=hardware,
        latency_profile=latency,
        memory_profile=memory,
        artifact_version=artifact,
        dependencies=deps,
        license=lic,
        reproduction_status=repro,
        evidence=evidence,
        limitations=limits,
    )


def _build() -> tuple[MethodSpec, ...]:
    rows = [
        # --- Retrieval and candidate generation ---
        _m(
            "cs.retrieval.two_tower_exact",
            "Two-tower exact cosine retrieval",
            "retrieval",
            "production_approved",
            inputs="user embedding + item embeddings + k",
            features="normalized catalog embeddings; cold-start popularity fallback",
            train="TwoTowerRetriever.fit (sampled softmax with LogQ correction)",
            infer="TwoTowerRetriever.retrieve / ExactNumpyIndex.search",
            repro="unit_tested",
            evidence=("tests/test_retrieval_and_funnel.py",),
            limits="Exact scan is O(catalog x dim) per request.",
        ),
        _m(
            "cs.retrieval.candidate_index",
            "Pluggable CandidateIndex protocol",
            "retrieval",
            "production_approved",
            inputs="user embedding + eligible item ids + quota",
            features="any backend implementing search(); exact numpy or optional FAISS",
            train="backend-specific offline build",
            infer="RecommendationEngine candidate_index.search",
            repro="unit_tested",
            evidence=("src/causal_stream/recommendation.py",),
            limits="Eligibility filtering behavior depends on backend.",
        ),
        _m(
            "cs.retrieval.faiss_adapter",
            "FAISS embedding search adapter",
            "retrieval",
            "integrated_adapter",
            inputs="normalized embeddings, query, eligible ids",
            features="dense float32 embeddings; flat/ivf/hnsw indexes",
            train="FaissEmbeddingBackend index build (optional dependency)",
            infer="FaissEmbeddingBackend.search -> (item_id, score)",
            repro="adapter_unit_tested",
            deps=("numpy", "faiss-cpu (optional)"),
            lic="MIT (FAISS); adapter in this repository",
            evidence=(
                "research/benchmarks/bench_serving.py",
                "docs/RECOMMENDATION_SERVING_BENCHMARK.md",
            ),
            limits=(
                "Not a core dependency; optional install; eligibility filter may fall back to exact scan. "
                "Measured 19-d ML genre benchmark: flat tie-aware recall 1.0 at 2.53 ms/query vs vectorised "
                "NumPy exact 1.89 ms; default HNSW/IVF tie-aware recall 0.144/0.919; no measured gain here."
            ),
        ),
        _m(
            "cs.retrieval.index_artifact",
            "Versioned offline retrieval index artifact",
            "retrieval",
            "production_approved",
            inputs="NPZ artifact: item ids, popularity, CSR item-item and transitions",
            features="built from training-stage interactions only",
            train="retrieval_backends.build_retrieval_index (pure NumPy; runners build from fit rows only)",
            infer="RetrievalIndexArtifact.load + engine retrieval_index",
            artifact="causalstream.retrieval_index.v1",
            repro="unit_tested + validation diagnostics",
            evidence=(
                "tests/test_retrieval_and_funnel.py",
                "research/benchmarks/diagnose_full_pipeline.py",
                "docs/acceptance/advanced-uplift-20261226/REPORT.md",
            ),
            limits=(
                "Read-only; freshness is reported, not auto-refreshed. Builder uses first-order "
                "chronological transitions (window=1) and deterministic top-k rows; not an ANN index."
            ),
        ),
        _m(
            "cs.retrieval.item_item",
            "Item-item cosine KNN candidate source",
            "retrieval",
            "production_approved",
            inputs="recent profile items -> neighbor rows",
            features="CSR item-item cosine weights in retrieval index (or request co-occurrence)",
            train="retrieval_backends.build_retrieval_index (symmetric co-visitation CSR)",
            infer="RecommendationEngine item_item source",
            repro="unit_tested + validation diagnostics",
            evidence=(
                "tests/test_advanced_platform.py",
                "tests/test_retrieval_and_funnel.py",
                "docs/acceptance/advanced-uplift-20261226/REPORT.md",
            ),
            limits=(
                "Neighbor rows are pruned top-M offline (default 50); users whose history items are "
                "indexed to training rows only are covered; users with no indexed seeds get no candidates."
            ),
        ),
        _m(
            "cs.retrieval.diagnostics",
            "Source-level retrieval diagnostics and ablation",
            "retrieval",
            "native",
            inputs="per-user ranked item ids per source + held-out relevant item ids",
            features="candidate ids/scores, timings, eligible catalog, item popularity/categories",
            train="none (evaluation only; callers pass training-only source lists)",
            infer="retrieval_diagnostics.evaluate_retrieval_sources",
            protocol="validation-only temporal cohort; recall@10/50/100/500, cohorts, overlap, bootstrap CIs",
            evidence=(
                "tests/test_retrieval_diagnostics.py",
                "docs/acceptance/ultimate-uplift-20261225/retrieval_ranking_kuairec.json",
                "docs/acceptance/ultimate-uplift-20261225/retrieval_ranking_movielens.json",
            ),
            repro="unit_tested + validation_ablation_20261225",
            limits="Evaluation helper only; metrics describe observed cohorts and are not production SLA evidence.",
        ),
        _m(
            "cs.retrieval.session",
            "Sequential transition candidate source",
            "retrieval",
            "production_approved",
            inputs="session items -> directed transitions",
            features="CSR transition counts in retrieval index",
            train="offline index build",
            infer="RecommendationEngine session source",
            repro="unit_tested",
            limits="First-order transitions only; quality depends on timestamp/session quality.",
        ),
        _m(
            "cs.retrieval.popularity",
            "Popularity and time-aware popularity",
            "retrieval",
            "production_approved",
            inputs="eligible item ids",
            features="counts or exponentially decayed counts from training window",
            train="offline index build",
            infer="RecommendationEngine popularity/cold_start source",
            repro="unit_tested",
            limits="No personalization; cold-start baseline.",
        ),
        _m(
            "cs.retrieval.rrf",
            "Reciprocal-rank fusion combiner",
            "retrieval",
            "production_approved",
            inputs="mapping source -> ranked item ids",
            features="ranked lists from multiple candidate sources",
            train="none (deterministic fusion)",
            infer="reciprocal_rank_fusion",
            repro="unit_tested",
            evidence=("tests/test_advanced_platform.py",),
            limits="Fuses ranks, not calibrated scores; weights are configuration, not learned.",
        ),
        # --- Ranking and multi-objective ---
        _m(
            "cs.ranker.weighted_objective",
            "Weighted multi-objective scorer",
            "ranking",
            "production_approved",
            inputs="candidate items + user profile + objective weights",
            features="content affinity, quality, freshness, popularity, optional task scores",
            infer="RecommendationEngine._score_item / recommend",
            repro="unit_tested",
            evidence=("tests/test_recommendation.py",),
            limits="Linear additive score; not a learned ranker; predicted score is not incremental impact.",
        ),
        _m(
            "cs.ranking.collaborative_candidate_boost",
            "Collaborative candidate-level objective component",
            "ranking",
            "production_approved",
            inputs="deduplicated candidates with collaborative_score + objective weights",
            features="best normalized score across item_item/session/similar_user sources",
            train="none; weight configured in ObjectiveWeights.collaborative (homepage 0.20)",
            infer="RecommendationEngine._score_item / recommend",
            protocol="validation-only diagnosis before/after; locked final tests unchanged",
            repro="unit_tested + validation diagnostics",
            evidence=(
                "tests/test_recommendation.py",
                "docs/acceptance/advanced-uplift-20261226/REPORT.md",
            ),
            limits=(
                "Fixed configured weight, not learned or calibrated. Collaborative signal is dropped "
                "and weights renormalized when a request has no collaborative candidates."
            ),
        ),
        _m(
            "cs.ranking.logistic",
            "Versioned logistic feature ranker",
            "ranking",
            "native",
            inputs="RankingCandidate(source_scores) -> 13-feature matrix",
            features="item popularity/time popularity, collaborative/content source scores, source flags, item degree, history length",
            train="ranking.LogisticRanker.fit (deterministic Newton, L2 regularization)",
            infer="ranking.LogisticRanker.score",
            protocol="identical-candidate temporal validation with paired user-cluster bootstrap",
            artifact="causalstream.ranking_features.v1 JSON parameters",
            deps=("numpy",),
            repro="unit_tested + validation_ranking_20261225",
            evidence=(
                "tests/test_ranking.py",
                "docs/acceptance/ultimate-uplift-20261225/retrieval_ranking_kuairec.json",
                "docs/acceptance/ultimate-uplift-20261225/retrieval_ranking_movielens.json",
            ),
            limits=(
                "Linear in the fixed feature schema; 5-seed KuaiRec validation did not beat ItemKNN or "
                "time-aware popularity on identical homepage candidate pools. Not the default engine scorer."
            ),
        ),
        _m(
            "cs.ranking.lightgbm_lambdarank",
            "Optional LightGBM LambdaRank adapter",
            "ranking",
            "integrated_adapter",
            inputs="RankingCandidate(source_scores) -> grouped 13-feature matrices + relevance grades",
            features="causalstream.ranking_features.v1 (popularity, source scores, flags, degree, history length)",
            train="ranking.LightGBMRanker.fit (grouped lambdarank, deterministic CPU defaults)",
            infer="ranking.LightGBMRanker.score",
            protocol="identical-candidate temporal validation with paired user-cluster bootstrap",
            artifact="causalstream.ranking_features.v1 + LightGBM booster string",
            deps=("numpy", "lightgbm (optional research extra)"),
            lic="MIT (LightGBM); adapter in this repository",
            repro="unit_tested + validation_ranking_20261225",
            evidence=(
                "tests/test_ranking.py",
                "docs/acceptance/ultimate-uplift-20261225/retrieval_ranking_kuairec.json",
                "docs/acceptance/ultimate-uplift-20261225/retrieval_ranking_movielens.json",
            ),
            limits=(
                "Optional dependency; not installed by the base runtime. KuaiRec validation beat logistic by a "
                "small paired delta but did not beat ItemKNN or popularity; not promoted to default scorer."
            ),
        ),
        _m(
            "cs.ranker.two_tower_mmoe",
            "Native PyTorch neural multi-task ranker",
            "ranking",
            "production_approved",
            inputs="dense feature vectors + task labels",
            features="numeric user/item/context features; task-specific heads",
            train="TwoTowerMMoERanker / TwoStageFunnel training helpers",
            infer="TwoStageFunnel / ranker model forward",
            hardware="CPU or GPU (PyTorch)",
            repro="unit_tested",
            evidence=("tests/test_model_parity.py", "docs/MODEL_SERVING_PARITY_REPORT.md"),
            deps=("numpy", "torch (optional full extra)"),
            limits="Not trained on the public real-data cohorts in this upgrade; no superiority claim.",
        ),
        _m(
            "cs.ranker.two_stage_gate",
            "Two-stage ranker with causal promotion gate",
            "ranking",
            "production_approved",
            inputs="logged slate decisions and rewards",
            features="propensities, rewards, estimator outputs, support diagnostics",
            infer="TwoStageCausalRanker",
            protocol="OPE gate checks (support, effect, calibration)",
            repro="unit_tested",
            evidence=("tests/test_ope_science.py",),
            limits="Gate inherits OPE assumptions; promotion requires support evidence.",
        ),
        # --- Re-ranking and slate optimization ---
        _m(
            "cs.rerank.mmr",
            "Maximal Marginal Relevance re-ranking",
            "reranking",
            "production_approved",
            inputs="ranked candidates + diversity lambda",
            features="item embeddings/categories/tags similarity",
            infer="RecommendationEngine.recommend (diversity_mode='mmr')",
            repro="unit_tested",
            evidence=("tests/test_recommendation.py",),
            limits="Greedy O(k * pool) selection; lambda trades relevance for diversity.",
        ),
        _m(
            "cs.rerank.xquad",
            "xQuAD feature-coverage re-ranking",
            "reranking",
            "production_approved",
            inputs="ranked candidates + aspect coverage",
            features="categories/tags as aspects",
            infer="RecommendationEngine.recommend (diversity_mode='xquad')",
            repro="unit_tested",
            evidence=("tests/test_recommendation.py",),
            limits="Aspect coverage only; does not model slate-level externalities.",
        ),
        _m(
            "cs.rerank.constraints",
            "Hard eligibility, price, sponsor and seller constraints",
            "reranking",
            "production_approved",
            inputs="item metadata + HardConstraints",
            features="availability, eligibility, price, seller, categories, sponsored flag",
            infer="RecommendationEngine._passes_hard_constraints",
            repro="unit_tested",
            evidence=("tests/test_recommendation.py",),
            limits="Hard constraints always override learned scores.",
        ),
        _m(
            "cs.rerank.repetition",
            "Configurable repetition policies",
            "reranking",
            "production_approved",
            inputs="positive event history + policy configuration",
            features="event types and timestamps strictly at or before cutoff",
            infer="RerankConfig.repetition_policy (suppress_recent, suppress_consumed, decay, allow)",
            repro="unit_tested",
            evidence=("tests/test_advanced_platform.py",),
            limits="Decay is a heuristic exposure control, not a causal model of repeat satisfaction.",
        ),
        # --- Contextual bandits ---
        _m(
            "cs.bandit.linucb",
            "LinUCB contextual bandit",
            "bandit",
            "production_approved",
            tasks="personalization,exploration",
            inputs="context features + action set",
            features="numeric context vectors",
            infer="LinUCB.select / update",
            protocol="offline replay/OPE; no uncontrolled online exploration",
            repro="unit_tested",
            evidence=("tests/test_ope_and_bandits.py",),
            limits="Linear reward model; alpha exploration parameter must be bounded by policy config.",
        ),
        _m(
            "cs.bandit.thompson",
            "Linear Thompson Sampling bandit",
            "bandit",
            "production_approved",
            tasks="personalization,exploration",
            inputs="context features + action set",
            features="numeric context vectors",
            infer="ThompsonSampling.select / update",
            protocol="offline replay/OPE; seeded deterministic option for tests",
            repro="unit_tested",
            evidence=("tests/test_ope_and_bandits.py",),
            limits="Randomized actions require propensity logging; not an online guarantee.",
        ),
        _m(
            "cs.bandit.logger",
            "Exploration logger with slate propensities",
            "bandit",
            "production_approved",
            tasks="personalization,logging",
            inputs="decision context, candidate set, action, propensity, position, reward",
            infer="OnlineExplorationLogger",
            protocol="audit/OPE input records",
            repro="unit_tested",
            evidence=("tests/test_ope_and_bandits.py",),
            limits="Logging does not create overlap; low propensity overlap makes OPE unstable.",
        ),
        # --- Causal evaluation ---
        _m(
            "cs.ope.estimators",
            "IPS, SNIPS, DR and Direct Method OPE",
            "causal_evaluation",
            "production_approved",
            tasks="offline policy evaluation",
            inputs="logged rewards, behavior propensities, target propensities, DM predictions",
            infer="recsys_ranker / slate_ope OPE functions",
            protocol="logged-bandit OPE with support diagnostics and confidence intervals",
            repro="unit_tested",
            evidence=("tests/test_ope_science.py", "docs/OPE_EVALUATION.md"),
            limits="Requires positivity/overlap and correct propensities; not a substitute for an experiment.",
        ),
        _m(
            "cs.causal.dml",
            "Native double machine learning estimator",
            "causal_evaluation",
            "production_approved",
            tasks="treatment effect estimation",
            inputs="treatment, outcome, covariates, cross-fitting folds",
            infer="causal_dml.py",
            protocol=(
                "cross-fitted residual-on-residual with refutation checks, clustered sandwich "
                "standard error and normal confidence interval"
            ),
            repro="unit_tested",
            evidence=("tests/test_causal_stream.py",),
            limits=(
                "Treatment-effect estimator, NOT an OPE estimator for logged recommendation slates. "
                "Uncertainty is conditional on fitted nuisances and assumes conditional exchangeability; "
                "not validated as real-world causal evidence."
            ),
        ),
        _m(
            "cs.experiment.analysis",
            "SRM, CUPED, sequential and segment analysis",
            "experiment",
            "production_approved",
            tasks="online experiment analysis",
            inputs="experiment assignment + metric events",
            infer="experimentation.py / analyze_experiment API",
            protocol="randomized experiment diagnostics",
            repro="unit_tested",
            evidence=("tests/test_experimentation.py",),
            limits="Diagnostics depend on assignment integrity.",
        ),
        # --- Features ---
        _m(
            "cs.features.pit_store",
            "Point-in-time feature store",
            "feature",
            "production_approved",
            tasks="feature retrieval,training-serving parity",
            inputs="event stream + as_of_ts queries",
            features="event-time ordered state; event_ts <= as_of_ts enforced",
            infer="state.py feature history query / internal API",
            protocol="leakage tests and replay parity",
            repro="unit_tested",
            evidence=("tests/test_canonical_eval.py", "docs/MODEL_SERVING_PARITY_REPORT.md"),
            limits="In-process store; Feast-style external offline/online registry not adopted (see feature assessment).",
        ),
        # --- Research / experimental implementations ---
        _m(
            "research.item_knn",
            "Item-item cosine KNN research baseline",
            "retrieval",
            "experimental",
            train="csbench.models.ItemKNN fit; csbench.advanced_models.item_knn_* (corrected cosine)",
            infer="ItemKNN.score_batch / item_knn_score_batch / item_knn_full_catalog_topk",
            protocol="shared-candidate and full-catalog temporal evaluation",
            deps=("numpy", "torch (CPU)"),
            repro="verified_validation_20261224",
            evidence=(
                "research/experiments/movielens32m-final-20261224/manifest.json",
                "docs/RETRIEVAL_ENGINE_EVALUATION.md",
                "research/experiments/UPGRADE_VALIDATION_REGISTER.md",
            ),
            limits=(
                "Frozen csbench.models.ItemKNN applies extra inverse-degree weighting (not true cosine); "
                "upgrade tables use the corrected cosine helper. Research-only; sparse-dense memory grows "
                "with batch x catalog."
            ),
        ),
        _m(
            "research.bpr_mf",
            "BPR matrix factorization baseline",
            "retrieval",
            "experimental",
            train="csbench.models.BPRMF.fit",
            infer="BPRMF.score_pairs",
            protocol="shared-candidate temporal evaluation",
            hardware="CPU",
            deps=("numpy", "torch (CPU)"),
            repro="verified_final_20261224",
            evidence=("research/experiments/movielens32m-final-20261224/manifest.json",),
            limits="Compact sampled-BPR baseline, not a tuned reproduction.",
        ),
        _m(
            "research.ease_r",
            "EASE^R closed-form autoencoder",
            "retrieval",
            "experimental",
            train="csbench.models.fit_ease_weights",
            infer="dense weight scoring",
            protocol="small-catalog validation/final evaluation",
            deps=("numpy", "torch (CPU)"),
            repro="verified_validation",
            limits="Limited to small catalogs (<= 8000 items) in this harness.",
        ),
        _m(
            "research.sasrec",
            "Compact SASRec sequential baseline",
            "sequential",
            "experimental",
            tasks="next-item recommendation",
            inputs="chronologically ordered item sequences",
            features="item ids with timestamps",
            train="csbench.models.SASRecBaseline.fit",
            infer="SASRecBaseline.score_for_histories",
            protocol="temporal next-item evaluation",
            hardware="CPU",
            deps=("numpy", "torch (CPU)"),
            repro="verified_final_20261224",
            evidence=("research/experiments/kuairec-v2-final-20261224/manifest.json",),
            limits="One transformer block, sampled negatives; reference baseline, not a tuned reproduction.",
        ),
        _m(
            "research.lightgcn",
            "Compact LightGCN graph retriever",
            "retrieval",
            "experimental",
            train="csbench.advanced_models.LightGCN.fit",
            infer="full-catalog dot-product scoring",
            protocol="full-catalog temporal validation",
            hardware="CPU",
            deps=("numpy", "torch (CPU)"),
            repro="verified_validation_20261224",
            evidence=(
                "docs/RETRIEVAL_ENGINE_EVALUATION.md",
                "research/experiments/UPGRADE_VALIDATION_REGISTER.md",
            ),
            limits=(
                "KuaiRec-only validation: dim 32, 2 layers, 80 CPU steps; Recall@100 0.0195 vs BPR 0.0299. "
                "Not trained on MovieLens-32M (CPU budget); tuned reproductions may differ."
            ),
        ),
        _m(
            "research.gru4rec",
            "Compact GRU4Rec sequential baseline",
            "sequential",
            "experimental",
            train="csbench.advanced_models.GRU4Rec.fit",
            infer="next-item candidate scoring",
            protocol="temporal next-item validation",
            hardware="CPU",
            deps=("numpy", "torch (CPU)"),
            repro="verified_validation_20261224",
            evidence=(
                "docs/SEQUENTIAL_RECOMMENDATION_REPORT.md",
                "research/experiments/UPGRADE_VALIDATION_REGISTER.md",
            ),
            limits=(
                "Compact CPU reference, not tuned; MovieLens validation full-catalog Recall@100 0.0077, "
                "far below ItemKNN 0.3248. Sequence-length/new-session sensitivity not measured."
            ),
        ),
        _m(
            "research.bert4rec",
            "Compact BERT4Rec masked sequential baseline",
            "sequential",
            "experimental",
            train="csbench.advanced_models.BERT4Rec.fit",
            infer="masked-target candidate scoring",
            protocol="temporal next-item validation",
            hardware="CPU",
            deps=("numpy", "torch (CPU)"),
            repro="verified_validation_20261224",
            evidence=(
                "docs/SEQUENTIAL_RECOMMENDATION_REPORT.md",
                "research/experiments/UPGRADE_VALIDATION_REGISTER.md",
            ),
            limits=(
                "Compact CPU reference, not tuned; MovieLens validation full-catalog Recall@100 0.0198, "
                "below ItemKNN 0.3248. Sequence-length/new-session sensitivity not measured."
            ),
        ),
        _m(
            "research.lambda_mart",
            "LightGBM LambdaMART learning-to-rank baseline",
            "ranking",
            "integrated_adapter",
            inputs="per-user candidate feature matrix + graded labels",
            features="popularity, time popularity, item stats, affinity, CF scores, sequential score",
            train="csbench.advanced_models.LambdaMART.fit",
            infer="LambdaMART.score",
            hardware="CPU",
            deps=("numpy", "lightgbm (optional research extra)"),
            lic="MIT (LightGBM); adapter in this repository",
            repro="verified_validation_20261224",
            evidence=(
                "docs/RANKING_MODEL_COMPARISON.md",
                "research/experiments/UPGRADE_VALIDATION_REGISTER.md",
            ),
            limits=(
                "Ranker fit on 300 validation users and scored on 300 disjoint validation users; all-features "
                "NDCG@10 0.9282 vs single cosine ItemKNN 0.9325 (paired CI includes zero). Uncalibrated scores; "
                "one seed; not promoted to default scorer."
            ),
        ),
        _m(
            "research.faiss_retrieval",
            "FAISS research retrieval benchmark",
            "retrieval",
            "integrated_adapter",
            inputs="normalized embeddings, query, k",
            features="dense embeddings",
            train="faiss index build offline",
            infer="FaissEmbeddingBackend / FAISS direct",
            deps=("numpy", "faiss-cpu (optional)"),
            lic="MIT (FAISS)",
            repro="verified_validation_20261224",
            evidence=(
                "docs/RECOMMENDATION_SERVING_BENCHMARK.md",
                "research/experiments/serving-bench-20261224/results.json",
            ),
            limits=(
                "On the duplicate-heavy 19-d ML genre matrix, flat matched tie-aware recall but was slower "
                "than vectorised NumPy (2.53 vs 1.89 ms/query); default HNSW/IVF had low tie-aware recall "
                "(0.144/0.919). ANN indexes trade recall for latency and need tuning per catalog."
            ),
        ),
        _m(
            "research.obp_reference",
            "Open Bandit Pipeline estimator reference comparison",
            "causal_evaluation",
            "integrated_adapter",
            tasks="offline policy evaluation",
            inputs="Open Bandit Dataset logs (men campaign)",
            features="propensities and rewards",
            train="reference estimator fit on evaluation split",
            infer="OBP estimator classes compared with runtime recsys_ranker estimators",
            deps=("numpy", "obp (optional research extra)"),
            lic="Apache-2.0 (Open Bandit Pipeline)",
            repro="verified_validation_20261224",
            evidence=(
                "docs/CAUSAL_METHODS_VALIDATION.md",
                "research/experiments/upgrade-causal-reference-validation-20261224/results.json",
            ),
            limits=(
                "Validation-only comparison on Open Bandit Dataset men campaign days 0-2 with a context-free "
                "reward model; DR runtime function rounds to 4 decimals, so agreement is bounded by that "
                "rounding. Not a claim of equivalence for all policies or datasets."
            ),
        ),
        _m(
            "cs.autoresearch.real_data_gate",
            "Real-data autoresearch gate",
            "experiment",
            "experimental",
            tasks="controlled validation experiments",
            inputs="hypothesis, baseline, one change, validation metric, artifact hashes",
            infer="research/autoresearch/real_data_gate.py",
            protocol="validation-only; final-test artifacts refused (exit 3)",
            repro="research_script_only",
            evidence=("research/autoresearch/REAL_DATA_ADAPTER.md",),
            limits=(
                "Research script under research/autoresearch/, not runtime code and not covered by the "
                "advanced platform tests. Human/agent discipline is still required; gate does not run "
                "experiments itself."
            ),
        ),
        # --- External references (assessed, not integrated) ---
        _m(
            "ext.recbole",
            "RecBole (v1.2.1)",
            "external_model_framework",
            "external_reference",
            tasks="general recommendation,sequential,context-aware",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("torch", "pandas", "scikit-learn"),
            lic="MIT",
            evidence=("docs/OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md",),
            limits="Not integrated. Reference for model definitions and protocols. v1.2.1, last commits Feb 2025.",
        ),
        _m(
            "ext.recbole2",
            "RecBole 2.0 extension suite",
            "external_model_framework",
            "external_reference",
            tasks="debiasing,graph,cross-domain",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("torch",),
            lic="MIT",
            limits="Stale extension bundle (last commit Nov 2023); not integrated.",
        ),
        _m(
            "ext.recbole3",
            "RecBole 3.0",
            "external_model_framework",
            "external_reference",
            tasks="general recommendation",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("torch>=2.1", "hydra"),
            lic="MIT",
            limits="New framework (v0.1.0); no dedicated paper; not integrated.",
        ),
        _m(
            "ext.recbole_gnn",
            "RecBole-GNN",
            "external_model_framework",
            "external_reference",
            tasks="graph recommendation,sequential",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("torch", "torch-geometric", "recbole"),
            lic="MIT",
            limits="Stale (Oct 2023); not integrated.",
        ),
        _m(
            "ext.microsoft_recommenders",
            "Microsoft Recommenders",
            "external_model_framework",
            "external_reference",
            tasks="classical,deep,ranking",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("numpy<2", "pandas", "scikit-learn"),
            lic="MIT",
            limits="CVE-2026-95928 medium pickle deserialization advisory (<=1.2.1, no fix listed); not integrated.",
        ),
        _m(
            "ext.sasrec_pytorch",
            "SASRec.pytorch (pmixer)",
            "external_model_framework",
            "external_reference",
            tasks="sequential",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("torch",),
            lic="Apache-2.0",
            limits="Reference implementation only; compact SASRec in csbench was written locally.",
        ),
        _m(
            "ext.torchrec",
            "Meta TorchRec",
            "large_scale_training",
            "external_reference",
            tasks="sharded embeddings,large-scale ranking",
            hardware="GPU/CUDA (FBGEMM)",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("torch", "fbgemm_gpu"),
            lic="BSD-3-Clause",
            limits="No GPU in this environment; assessed only, not integrated.",
        ),
        _m(
            "ext.merlin",
            "NVIDIA Merlin / Models / recsys-examples",
            "large_scale_training",
            "external_reference",
            tasks="GPU feature engineering, HSTU, semantic ids",
            hardware="GPU/CUDA",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            lic="Apache-2.0 (Merlin, Models); recsys-examples license text conflicts (BSD-3 + proprietary notice vs README Apache-2.0)",
            limits="Unverified license conflict on recsys-examples; GPU-only value; not integrated.",
        ),
        _m(
            "ext.qdrant",
            "Qdrant vector database",
            "vector_search",
            "external_reference",
            tasks="ANN search, metadata filtering",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            lic="Apache-2.0",
            limits="External server; 2026 security advisories (default internal gRPC exposure, JWT/file-write issues). No measured benefit over in-process FAISS for this catalog size.",
        ),
        _m(
            "ext.vespa",
            "Vespa search and ranking platform",
            "vector_search",
            "external_reference",
            tasks="hybrid search, large-scale ranking",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            lic="Apache-2.0",
            limits="JVM/C++ cluster service; 2026 moderate local-file-inclusion advisory; operational cost not justified for current scale.",
        ),
        _m(
            "ext.obp",
            "Open Bandit Pipeline (zr-obp)",
            "causal_evaluation",
            "external_reference",
            tasks="offline policy evaluation, bandit simulation",
            train="external/reference",
            infer="external/reference",
            protocol="OBD off-policy evaluation",
            repro="not_integrated",
            deps=("numpy", "pandas", "scikit-learn", "torch"),
            lic="Apache-2.0",
            limits="Version 0.5.7 (Apr 2023) is stale; used only as an optional reference comparison in research.",
        ),
        _m(
            "ext.econml",
            "EconML",
            "causal_evaluation",
            "external_reference",
            tasks="CATE, DML, causal forests, uplift",
            train="external",
            infer="external",
            protocol="treatment-effect estimation",
            repro="not_integrated",
            deps=("numpy", "scipy", "scikit-learn", "lightgbm"),
            lic="MIT",
            limits="Not needed for OPE of logged slates; treatment-effect use only. Not installed in core env.",
        ),
        _m(
            "ext.causalml",
            "CausalML",
            "causal_evaluation",
            "external_reference",
            tasks="uplift, CATE, meta-learners",
            train="external",
            infer="external",
            protocol="treatment-effect estimation",
            repro="not_integrated",
            deps=("scikit-learn", "xgboost", "lightgbm"),
            lic="Apache-2.0",
            limits="Uplift/treatment-effect scope; not installed in core env.",
        ),
        _m(
            "ext.vowpal_wabbit",
            "Vowpal Wabbit and estimators",
            "causal_evaluation",
            "external_reference",
            tasks="online learning, contextual bandits, OPE",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            lic="BSD-3-Clause",
            limits="2026 heap/model advisories; require >=9.11.9; estimators repo stale (Jan 2023). Not integrated.",
        ),
        _m(
            "ext.feast",
            "Feast feature store",
            "feature",
            "external_reference",
            tasks="offline/online feature registry, materialization",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            deps=("pandas", "pyarrow", "fastapi", "dask"),
            lic="Apache-2.0",
            limits="CVE-2026-18948 critical dill-UDF RCE (<0.67.0); Python >=3.11; existing PIT store already enforces event_ts <= as_of_ts. Not integrated.",
        ),
        _m(
            "ext.autoresearch",
            "karpathy/autoresearch",
            "autonomous_research",
            "external_reference",
            tasks="controlled experiment loop",
            train="external",
            infer="external",
            protocol="external",
            repro="not_integrated",
            lic="Repository has no LICENSE file; README states MIT (unverified)",
            limits="LLM pretraining-specific code not applicable; only its hypothesis -> single change -> keep/discard loop inspired the real-data adapter.",
        ),
    ]
    ids = [row.id for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate method registry ids")
    return tuple(rows)


_METHODS: tuple[MethodSpec, ...] = _build()
_BY_ID: dict[str, MethodSpec] = {method.id: method for method in _METHODS}


def list_methods(*, family: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    """Return registry entries as dictionaries with optional filters."""
    if status is not None and status not in STATUS_DEFINITIONS:
        raise ValueError(f"unknown registry status {status!r}")
    return [
        method.to_dict()
        for method in _METHODS
        if (family is None or method.family == family)
        and (status is None or method.status == status)
    ]


def get_method(method_id: str) -> dict[str, Any]:
    """Return one method entry by id."""
    if method_id not in _BY_ID:
        raise KeyError(f"unknown method id {method_id!r}")
    return _BY_ID[method_id].to_dict()


def registry_summary() -> dict[str, Any]:
    """Return counts by family and status plus the status definitions."""
    by_family: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for method in _METHODS:
        by_family[method.family] = by_family.get(method.family, 0) + 1
        by_status[method.status] = by_status.get(method.status, 0) + 1
    return {
        "total": len(_METHODS),
        "by_family": dict(sorted(by_family.items())),
        "by_status": dict(sorted(by_status.items())),
        "status_definitions": dict(STATUS_DEFINITIONS),
    }
