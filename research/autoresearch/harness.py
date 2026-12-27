"""CausalStream recommendation research harness.

Runs a fixed, multi-seed ablation protocol against the synthetic benchmark
dataset and writes an append-only experiment log. It uses only stdlib and
NumPy. No production file is modified by this script.

Usage:
    python research/autoresearch/harness.py --experiment-id exp-001-baseline-ablations
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_stream.recommendation import (  # noqa: E402
    POSITIVE_EVENT_TYPES,
    CandidateSourceConfig,
    HardConstraints,
    ObjectiveWeights,
    RecommendationEngine,
    RerankConfig,
    _coerce_events,
    _visible_events,
    build_experience_config,
    build_user_profile,
    ndcg_at_k_from_truth,
    retrieval_recall_at_k,
)

CONFIG = json.loads((HERE / "configs" / "baseline.json").read_text())
TSV_COLUMNS = [
    "experiment_id",
    "timestamp",
    "git_commit",
    "engine_version",
    "dataset",
    "data_status",
    "seeds",
    "variant",
    "hypothesis",
    "change",
    "baseline_engine_ndcg",
    "cosine_ndcg",
    "popularity_ndcg",
    "ndcg_mean",
    "ndcg_std_across_seeds",
    "delta_vs_baseline",
    "delta_vs_baseline_ci_low",
    "delta_vs_baseline_ci_high",
    "delta_vs_cosine",
    "delta_vs_cosine_ci_low",
    "delta_vs_cosine_ci_high",
    "recall_at_k",
    "pool_recall_at_50",
    "union_recall",
    "union_size_avg",
    "two_tower_recall_at_50",
    "cold_start_ndcg",
    "latency_p50_ms",
    "latency_p95_ms",
    "runtime_s",
    "decision",
    "notes",
]


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        return "unavailable"


def _load_benchmark_module() -> Any:
    path = ROOT / "benchmarks" / "run_recommendation_bench.py"
    spec = importlib.util.spec_from_file_location("causalstream_rec_bench", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load benchmark generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCH = _load_benchmark_module()


def _zero_weights(**overrides: float) -> ObjectiveWeights:
    names = [
        field.name
        for field in dataclasses.fields(ObjectiveWeights)
        if field.name != "custom_weights"
    ]
    values = {name: 0.0 for name in names}
    values.update(overrides)
    return ObjectiveWeights(**values)


class _RelevanceScorerEngine(RecommendationEngine):
    """Diagnostic engine that overrides only the relevance component."""

    mode = "cosine"

    def _score_item(
        self,
        item: Any,
        profile: Any,
        weights: Any,
        affinity_max: float,
    ) -> tuple[float, dict[str, float], dict[str, float], float]:
        base, components, contributions, novelty = super()._score_item(
            item, profile, weights, affinity_max
        )
        if "relevance" not in weights:
            return base, components, contributions, novelty
        affinity_norm = (
            max(0.0, self._affinity_raw(item, profile)) / affinity_max
            if affinity_max > 1e-12
            else 0.0
        )
        if self.mode == "cosine":
            value = 0.0
            if profile.embedding is not None and item.embedding is not None:
                vec = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
                norm = float(np.linalg.norm(vec))
                cosine = float(vec @ profile.embedding / norm) if norm > 1e-12 else 0.0
                value = max(0.0, min(1.0, (cosine + 1.0) / 2.0))
            elif affinity_max > 1e-12:
                value = affinity_norm
        else:
            value = affinity_norm
        new_components = dict(components)
        new_components["relevance"] = float(value)
        new_contributions = {name: float(weights[name] * new_components[name]) for name in weights}
        return (
            float(sum(new_contributions.values())),
            new_components,
            new_contributions,
            float(novelty),
        )


class _AffinityScorerEngine(_RelevanceScorerEngine):
    mode = "affinity"


class _LegacyWeightEngine(RecommendationEngine):
    """Diagnostic engine that keeps the pre-fix fixed weight normalization."""

    def _available_objective_weights(self, weights: Any, items: Any) -> dict[str, float]:
        return dict(weights)


def _base_config(
    *,
    objective: ObjectiveWeights | None = None,
    k: int = 10,
    top_k: int = 50,
    rerank: RerankConfig | None = None,
    candidate_sources: tuple[CandidateSourceConfig, ...] | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "experience_id": "research-homepage",
        "name": "Research homepage",
        "k": k,
        "top_k_retrieve": top_k,
        "hard_constraints": HardConstraints(max_sponsored=0),
    }
    if objective is not None:
        kwargs["objective"] = objective
    if rerank is not None:
        kwargs["rerank"] = rerank
    if candidate_sources is not None:
        kwargs["candidate_sources"] = candidate_sources
    return build_experience_config("homepage_personalization", **kwargs)


def _variants() -> dict[str, dict[str, Any]]:
    rel_only = _zero_weights(relevance=1.0)
    no_rerank = RerankConfig(diversity_lambda=0.0)
    full_pool_sources = (
        CandidateSourceConfig("two_tower", quota=120),
        CandidateSourceConfig("item_item", quota=40),
        CandidateSourceConfig("popularity", quota=40),
        CandidateSourceConfig("cold_start", quota=20),
    )
    return {
        "default_multi_objective": {
            "engine": RecommendationEngine,
            "config": _base_config(),
            "hypothesis": "Reference: published default multi-objective homepage config.",
            "change": "none (baseline)",
            "kind": "reference",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "legacy_weight_dilution": {
            "engine": _LegacyWeightEngine,
            "config": _base_config(),
            "hypothesis": (
                "After the repetition fix, how much does availability-aware weight "
                "normalization contribute? A legacy engine counts missing objectives as zero."
            ),
            "change": "diagnostic subclass: disable availability renormalization.",
            "kind": "diagnostic",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "no_repetition_suppression": {
            "engine": RecommendationEngine,
            "config": _base_config(
                rerank=RerankConfig(diversity_lambda=0.15, suppress_repeated=False)
            ),
            "hypothesis": (
                "Does suppressing already-consumed items help or hurt holdout NDCG@10 "
                "after impressions no longer suppress?"
            ),
            "change": "default objective; suppress_repeated=False.",
            "kind": "diagnostic",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "relevance_only": {
            "engine": RecommendationEngine,
            "config": _base_config(objective=rel_only),
            "hypothesis": (
                "Is the published NDCG@10 gap explained by objective weighting rather than "
                "retrieval or relevance scoring?"
            ),
            "change": "objective = relevance only; rerank and retrieval unchanged.",
            "kind": "diagnostic",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "relevance_no_rerank": {
            "engine": RecommendationEngine,
            "config": _base_config(objective=rel_only, rerank=no_rerank),
            "hypothesis": "Does MMR diversity re-ranking lower holdout NDCG@10?",
            "change": "relevance-only objective plus diversity_lambda=0.",
            "kind": "diagnostic",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "relevance_full_pool": {
            "engine": RecommendationEngine,
            "config": _base_config(
                objective=rel_only, top_k=120, candidate_sources=full_pool_sources
            ),
            "hypothesis": "Does the top-50 ranking-pool cut limit achievable relevance quality?",
            "change": "relevance-only objective, top_k_retrieve=120, two_tower quota=120.",
            "kind": "diagnostic",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "pure_cosine_scorer": {
            "engine": _RelevanceScorerEngine,
            "config": _base_config(objective=rel_only, rerank=no_rerank),
            "hypothesis": (
                "Does the 0.65*cosine + 0.35*category-affinity relevance blend trail pure "
                "cosine scoring under identical candidates and reranking?"
            ),
            "change": "diagnostic subclass: relevance = (cosine + 1) / 2 only.",
            "kind": "diagnostic",
            "seeds": CONFIG["evaluation_seeds"],
        },
        "affinity_only_scorer": {
            "engine": _AffinityScorerEngine,
            "config": _base_config(objective=rel_only, rerank=no_rerank),
            "hypothesis": "How much ranking signal comes from category/tag affinity alone?",
            "change": "diagnostic subclass: relevance = normalized category/tag affinity only.",
            "kind": "diagnostic",
            "seeds": [7, 42, 2024],
        },
    }


def _engine_for(engine_cls: Any, catalog: list[dict[str, Any]], config: Any) -> Any:
    return engine_cls(
        catalog,
        default_config=config,
        model_version=CONFIG["engine_model_version"],
        policy_version_id=CONFIG["policy_version_id"],
        serving_artifact_digest=CONFIG["serving_artifact_digest"],
    )


def _top_cosine_ids(profile: Any, eligible_items: list[Any], k: int) -> list[int]:
    if profile.embedding is None:
        return []
    scored: list[tuple[float, int]] = []
    for item in eligible_items:
        if item.embedding is None:
            continue
        vec = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        cosine = float(vec @ profile.embedding / norm) if norm > 1e-12 else 0.0
        scored.append((cosine, item.item_id))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [item_id for _, item_id in scored[:k]]


def evaluate_variant(
    variant_name: str,
    spec: dict[str, Any],
    *,
    seed: int,
    collect_pool_diagnostics: bool = True,
) -> dict[str, Any]:
    """Evaluate one variant on one seed with a per-user temporal holdout."""
    users = CONFIG["users"]
    items = CONFIG["items"]
    k = CONFIG["k"]
    top_k = CONFIG["top_k_retrieve"]
    catalog, events, as_of_ts = BENCH._synthetic_dataset(
        n_users=users, n_items=items, dim=CONFIG["embedding_dim"], seed=seed
    )
    config = spec["config"]
    engine = _engine_for(spec["engine"], catalog, config)
    started = time.perf_counter()
    coerced = _coerce_events(events)
    visible, _ = _visible_events(coerced, as_of_ts, as_of_ts)
    positive_by_user: dict[str, list[Any]] = defaultdict(list)
    for event in visible:
        if event.event_type in POSITIVE_EVENT_TYPES:
            positive_by_user[event.user_id].append(event)
    eligible_users = sorted(user for user, rows in positive_by_user.items() if len(rows) >= 2)
    selected_users = eligible_users[:users]
    fraction = CONFIG["holdout_fraction"]

    per_user: dict[str, list[float]] = {
        "engine_ndcg": [],
        "cosine_ndcg": [],
        "popularity_ndcg": [],
        "engine_recall": [],
        "pool_recall": [],
        "union_recall": [],
        "two_tower_recall": [],
        "cold_start_ndcg": [],
    }
    union_sizes: list[int] = []
    latencies: list[float] = []
    cold_slate_cache: list[int] | None = None
    truths: list[dict[int, float]] = []

    for user_id in selected_users:
        user_positives = sorted(
            positive_by_user[user_id], key=lambda event: (event.event_ts, event.event_id)
        )
        n_holdout = max(1, int(round(len(user_positives) * fraction)))
        n_holdout = min(n_holdout, len(user_positives) - 1)
        holdout_rows = user_positives[-n_holdout:]
        split_ts = holdout_rows[0].event_ts
        holdout_ids = {event.event_id for event in holdout_rows}
        train_events = [
            event
            for event in visible
            if event.event_ts < split_ts
            and not (event.user_id == user_id and event.event_id in holdout_ids)
        ]
        train_cutoff = split_ts
        train_knowledge = min(as_of_ts, split_ts)
        truth: dict[int, float] = {}
        for event in holdout_rows:
            if event.item_id in engine._catalog:
                truth[event.item_id] = max(truth.get(event.item_id, 0.0), 1.0)
        truths.append(truth)
        relevant_ids = {item_id for item_id, value in truth.items() if value > 0.0}

        rec_started = time.perf_counter()
        result = engine.recommend(
            user_id,
            train_events,
            as_of_ts=train_cutoff,
            knowledge_ts=train_knowledge,
            config=config,
        )
        latencies.append((time.perf_counter() - rec_started) * 1000.0)
        slate_ids = [item.item_id for item in result.items]
        engine_labels = [truth.get(item_id, 0.0) for item_id in slate_ids]
        truth_values = [float(value) for value in truth.values()]
        per_user["engine_ndcg"].append(ndcg_at_k_from_truth(engine_labels, truth_values, k))
        per_user["engine_recall"].append(
            sum(1 for item_id in slate_ids[:k] if item_id in relevant_ids) / len(relevant_ids)
            if relevant_ids
            else 0.0
        )
        per_user["pool_recall"].append(
            retrieval_recall_at_k(list(result.retrieval_pool), relevant_ids, top_k)
        )

        profile = build_user_profile(
            train_events,
            user_id,
            train_cutoff,
            knowledge_ts=train_knowledge,
            catalog=engine._catalog,
            half_life_s=engine.profile_half_life_s,
        )
        constraints = config.hard_constraints
        excluded_ids = set(constraints.exclude_item_ids) | set(profile.excluded_items)
        blocked = set(constraints.blocked_categories) | set(profile.excluded_categories)
        eligible_items = [
            item
            for item in engine._catalog_list
            if engine._passes_hard_constraints(item, constraints, excluded_ids, blocked)
        ]
        pop_slate = [
            item.item_id
            for item in sorted(eligible_items, key=lambda item: (-item.popularity, item.item_id))[
                :k
            ]
        ]
        cosine_slate = _top_cosine_ids(profile, eligible_items, k)
        per_user["popularity_ndcg"].append(
            ndcg_at_k_from_truth(
                [truth.get(item_id, 0.0) for item_id in pop_slate], truth_values, k
            )
        )
        per_user["cosine_ndcg"].append(
            ndcg_at_k_from_truth(
                [truth.get(item_id, 0.0) for item_id in cosine_slate], truth_values, k
            )
        )
        two_tower_ids = _top_cosine_ids(profile, eligible_items, top_k)
        per_user["two_tower_recall"].append(
            retrieval_recall_at_k(two_tower_ids, relevant_ids, top_k)
        )

        if collect_pool_diagnostics:
            generation = engine.generate_candidates(
                user_id,
                train_events,
                as_of_ts=train_cutoff,
                knowledge_ts=train_knowledge,
                config=config,
            )
            union_ids = {candidate.item_id for candidate in generation.candidates}
            union_sizes.append(len(union_ids))
            per_user["union_recall"].append(
                len(union_ids & relevant_ids) / len(relevant_ids) if relevant_ids else 0.0
            )

        if collect_pool_diagnostics:
            if cold_slate_cache is None:
                cold = engine.recommend(
                    "anon-research",
                    [],
                    as_of_ts=train_cutoff,
                    knowledge_ts=train_knowledge,
                    config=config,
                    anonymous=True,
                )
                cold_slate_cache = [item.item_id for item in cold.items]
            per_user["cold_start_ndcg"].append(
                ndcg_at_k_from_truth(
                    [truth.get(item_id, 0.0) for item_id in cold_slate_cache],
                    truth_values,
                    k,
                )
            )

    def _mean(key: str) -> float:
        values = per_user[key]
        return float(sum(values) / len(values)) if values else 0.0

    latency_arr = np.asarray(latencies, dtype=np.float64)
    out = {
        "variant": variant_name,
        "seed": seed,
        "status": "SYNTHETIC",
        "users_evaluated": len(selected_users),
        "ndcg_at_k": _mean("engine_ndcg"),
        "cosine_ndcg_at_k": _mean("cosine_ndcg"),
        "popularity_ndcg_at_k": _mean("popularity_ndcg"),
        "recall_at_k": _mean("engine_recall"),
        "pool_recall_at_50": _mean("pool_recall"),
        "union_recall": _mean("union_recall"),
        "union_size_avg": float(np.mean(union_sizes)) if union_sizes else None,
        "two_tower_recall_at_50": _mean("two_tower_recall"),
        "cold_start_ndcg": _mean("cold_start_ndcg"),
        "latency_p50_ms": float(np.percentile(latency_arr, 50)),
        "latency_p95_ms": float(np.percentile(latency_arr, 95)),
        "runtime_s": float(time.perf_counter() - started),
        "per_user": per_user,
    }
    return out


def _bootstrap_ci(
    diffs: list[float], *, resamples: int, rng: np.random.Generator
) -> tuple[float, float]:
    array = np.asarray(diffs, dtype=np.float64)
    if array.size == 0:
        return (0.0, 0.0)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    means = array[indices].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _weight_sensitivity(seeds: list[int]) -> list[dict[str, Any]]:
    default_others = {
        "ctr": 0.15,
        "conversion": 0.10,
        "purchase": 0.05,
        "revenue": 0.05,
        "engagement": 0.08,
        "retention": 0.02,
        "satisfaction": 0.05,
        "quality": 0.05,
        "uplift": 0.08,
        "freshness": 0.04,
        "popularity": 0.03,
    }
    others_total = sum(default_others.values())
    rows: list[dict[str, Any]] = []
    for weight in [0.10, 0.20, 0.30, 0.50, 0.70, 1.00]:
        scale = (1.0 - weight) / others_total
        overrides = {name: value * scale for name, value in default_others.items()}
        overrides["relevance"] = weight
        spec = {
            "engine": RecommendationEngine,
            "config": _base_config(objective=_zero_weights(**overrides)),
        }
        values: list[float] = []
        cos_values: list[float] = []
        for seed in seeds:
            run = evaluate_variant(
                f"relevance_weight_{weight:.2f}",
                spec,
                seed=seed,
                collect_pool_diagnostics=False,
            )
            values.append(run["ndcg_at_k"])
            cos_values.append(run["cosine_ndcg_at_k"])
        rows.append(
            {
                "relevance_weight": weight,
                "seeds": seeds,
                "ndcg_mean": float(np.mean(values)),
                "ndcg_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "cosine_mean": float(np.mean(cos_values)),
                "per_seed_ndcg": values,
            }
        )
    return rows


def _engine_evaluate_cross_check(
    catalog: list[dict[str, Any]],
    events: list[dict[str, Any]],
    spec: dict[str, Any],
    as_of_ts: float,
) -> float:
    engine = _engine_for(spec["engine"], catalog, spec["config"])
    result = engine.evaluate(
        events,
        as_of_ts=as_of_ts,
        knowledge_ts=as_of_ts,
        k=CONFIG["k"],
        retrieval_k=CONFIG["top_k_retrieve"],
        max_users=CONFIG["users"],
        holdout_fraction=CONFIG["holdout_fraction"],
        evidence_status="SYNTHETIC",
        config=spec["config"],
    )
    return float(result["quality"]["ndcg_at_k"])


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=TSV_COLUMNS, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in TSV_COLUMNS})


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{value:.{digits}f}"


def run(experiment_id: str, *, force: bool) -> dict[str, Any]:
    tsv_path = HERE / "results.tsv"
    existing = _read_tsv(tsv_path)
    if any(row.get("experiment_id") == experiment_id for row in existing) and not force:
        raise SystemExit(
            f"experiment id {experiment_id!r} already exists in results.tsv; use --force or a new id"
        )
    existing = [row for row in existing if row.get("experiment_id") != experiment_id]
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    resamples = CONFIG["bootstrap_resamples"]
    variants = _variants()
    started_all = time.perf_counter()
    runs: dict[str, list[dict[str, Any]]] = {}
    for name, spec in variants.items():
        runs[name] = [evaluate_variant(name, spec, seed=int(seed)) for seed in spec["seeds"]]
        print(
            f"{name}: ndcg={np.mean([r['ndcg_at_k'] for r in runs[name]]):.4f} "
            f"cosine={np.mean([r['cosine_ndcg_at_k'] for r in runs[name]]):.4f}",
            flush=True,
        )

    # Validate that the harness reproduces RecommendationEngine.evaluate on seed 42.
    catalog42, events42, as_of42 = BENCH._synthetic_dataset(
        n_users=CONFIG["users"], n_items=CONFIG["items"], dim=CONFIG["embedding_dim"], seed=42
    )
    cross_checks: dict[str, float] = {}
    for name in ("default_multi_objective", "relevance_only"):
        engine_value = _engine_evaluate_cross_check(catalog42, events42, variants[name], as_of42)
        harness_value = next(r["ndcg_at_k"] for r in runs[name] if r["seed"] == 42)
        cross_checks[name] = abs(engine_value - harness_value)
        if cross_checks[name] > 1e-9:
            raise SystemExit(
                f"harness mismatch for {name}: engine={engine_value} harness={harness_value}"
            )

    baseline_runs = {r["seed"]: r for r in runs["default_multi_objective"]}
    timestamp = datetime.now(timezone.utc).isoformat()
    commit = _git(["rev-parse", "HEAD"])
    new_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, Any]] = []
    for name, spec in variants.items():
        variant_runs = runs[name]
        seeds = [r["seed"] for r in variant_runs]
        ndcg_values = [r["ndcg_at_k"] for r in variant_runs]
        delta_base_per_seed = [
            r["ndcg_at_k"] - baseline_runs[r["seed"]]["ndcg_at_k"] for r in variant_runs
        ]
        delta_cos_per_seed = [r["ndcg_at_k"] - r["cosine_ndcg_at_k"] for r in variant_runs]
        pooled_base_diffs: list[float] = []
        pooled_cos_diffs: list[float] = []
        for run_row in variant_runs:
            base_users = baseline_runs[run_row["seed"]]["per_user"]["engine_ndcg"]
            for value, base_value in zip(
                run_row["per_user"]["engine_ndcg"], base_users, strict=True
            ):
                pooled_base_diffs.append(value - base_value)
            for value, cos_value in zip(
                run_row["per_user"]["engine_ndcg"], run_row["per_user"]["cosine_ndcg"], strict=True
            ):
                pooled_cos_diffs.append(value - cos_value)
        base_low, base_high = _bootstrap_ci(pooled_base_diffs, resamples=resamples, rng=rng)
        cos_low, cos_high = _bootstrap_ci(pooled_cos_diffs, resamples=resamples, rng=rng)
        delta_base = float(np.mean(delta_base_per_seed))
        delta_cos = float(np.mean(delta_cos_per_seed))
        if name == "default_multi_objective":
            decision = "reference"
        elif base_low > 0.0:
            decision = "keep"
        else:
            decision = "discard"
        notes = spec["kind"]
        if cross_checks.get(name) is not None:
            notes += f"; engine.evaluate parity max_abs_diff={cross_checks[name]:.2e}"
        row = {
            "experiment_id": experiment_id,
            "timestamp": timestamp,
            "git_commit": commit,
            "engine_version": CONFIG["engine_model_version"],
            "dataset": CONFIG["dataset"],
            "data_status": CONFIG["dataset_status"],
            "seeds": ",".join(str(seed) for seed in seeds),
            "variant": name,
            "hypothesis": spec["hypothesis"],
            "change": spec["change"],
            "baseline_engine_ndcg": _fmt(
                float(np.mean([baseline_runs[s]["ndcg_at_k"] for s in seeds]))
            ),
            "cosine_ndcg": _fmt(float(np.mean([r["cosine_ndcg_at_k"] for r in variant_runs]))),
            "popularity_ndcg": _fmt(
                float(np.mean([r["popularity_ndcg_at_k"] for r in variant_runs]))
            ),
            "ndcg_mean": _fmt(float(np.mean(ndcg_values))),
            "ndcg_std_across_seeds": _fmt(
                float(np.std(ndcg_values, ddof=1)) if len(ndcg_values) > 1 else 0.0
            ),
            "delta_vs_baseline": _fmt(delta_base),
            "delta_vs_baseline_ci_low": _fmt(base_low),
            "delta_vs_baseline_ci_high": _fmt(base_high),
            "delta_vs_cosine": _fmt(delta_cos),
            "delta_vs_cosine_ci_low": _fmt(cos_low),
            "delta_vs_cosine_ci_high": _fmt(cos_high),
            "recall_at_k": _fmt(float(np.mean([r["recall_at_k"] for r in variant_runs]))),
            "pool_recall_at_50": _fmt(
                float(np.mean([r["pool_recall_at_50"] for r in variant_runs]))
            ),
            "union_recall": _fmt(float(np.mean([r["union_recall"] for r in variant_runs]))),
            "union_size_avg": _fmt(
                float(
                    np.mean(
                        [
                            r["union_size_avg"]
                            for r in variant_runs
                            if r["union_size_avg"] is not None
                        ]
                    )
                )
            ),
            "two_tower_recall_at_50": _fmt(
                float(np.mean([r["two_tower_recall_at_50"] for r in variant_runs]))
            ),
            "cold_start_ndcg": _fmt(float(np.mean([r["cold_start_ndcg"] for r in variant_runs]))),
            "latency_p50_ms": _fmt(float(np.mean([r["latency_p50_ms"] for r in variant_runs])), 3),
            "latency_p95_ms": _fmt(float(np.mean([r["latency_p95_ms"] for r in variant_runs])), 3),
            "runtime_s": _fmt(float(sum(r["runtime_s"] for r in variant_runs)), 2),
            "decision": decision,
            "notes": notes,
        }
        new_rows.append(row)
        summary_rows.append(
            {
                **{k: v for k, v in row.items() if k not in TSV_COLUMNS[:0]},
                "per_seed_ndcg": ndcg_values,
                "per_seed_delta_vs_baseline": delta_base_per_seed,
                "per_seed_delta_vs_cosine": delta_cos_per_seed,
                "seeds": seeds,
            }
        )

    weight_seeds = [7, 42, 2024]
    print("running relevance-weight sensitivity ...", flush=True)
    sensitivity = _weight_sensitivity(weight_seeds)
    total_runtime = time.perf_counter() - started_all

    result_payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "created_at": timestamp,
        "status": "SYNTHETIC",
        "protocol": CONFIG,
        "git_commit": commit,
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "harness_engine_evaluate_max_abs_diff": cross_checks,
        "variants": summary_rows,
        "weight_sensitivity": sensitivity,
        "raw_runs": runs,
        "total_runtime_s": total_runtime,
        "hardware": {
            "logical_cpu_count": __import__("os").cpu_count(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }
    results_dir = HERE / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_path = results_dir / f"run_{experiment_id}.json"
    raw_path.write_text(json.dumps(result_payload, indent=2) + "\n")
    summary = {
        key: value for key, value in result_payload.items() if key not in {"raw_runs", "protocol"}
    }
    summary["protocol"] = CONFIG
    summary["variants"] = [row for row in summary_rows]
    (results_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Keep the TSV lean: drop raw per-user arrays.
    rows_to_write = existing + new_rows
    _write_tsv(tsv_path, rows_to_write)

    lines = [
        "# Accepted and Rejected Experiments",
        "",
        f"Experiment: `{experiment_id}` · commit `{commit}` · status `SYNTHETIC` · "
        f"created {timestamp}",
        "",
        "Protocol: 60 users, 120 items, embedding dim 8, 6 categories, k=10, top_k_retrieve=50, "
        "per-user temporal holdout 0.25. Seeds: 7, 13, 42, 101, 2024 (diagnostic affinity-only: "
        "7, 42, 2024). Paired 95% intervals are bootstrap over evaluated users pooled across seeds "
        f"({resamples} resamples, seed {CONFIG['bootstrap_seed']}).",
        "",
        "| Variant | NDCG@10 | Cosine | Delta vs default | Keep/discard | Why |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for row in summary_rows:
        ci_text = f"[{row['delta_vs_baseline_ci_low']}, {row['delta_vs_baseline_ci_high']}]"
        lines.append(
            f"| `{row['variant']}` | {row['ndcg_mean']} | {row['cosine_ndcg']} | "
            f"{row['delta_vs_baseline']} {ci_text} | {row['decision']} | {row['notes']} |"
        )
    lines += [
        "",
        "## Relevance-weight sensitivity",
        "",
        "Default ratio among the other objectives is preserved as the relevance weight changes.",
        "",
        "| Relevance weight | NDCG@10 mean | Std across seeds | Cosine mean |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in sensitivity:
        lines.append(
            f"| {row['relevance_weight']:.2f} | {row['ndcg_mean']:.4f} | "
            f"{row['ndcg_std']:.4f} | {row['cosine_mean']:.4f} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- All numbers are synthetic. They test implementation behavior and scientific protocol, "
        "not real customer impact.",
        "- `default_multi_objective` is the published benchmark configuration. It is not tuned.",
        "- A `keep` decision means the paired interval versus the default excludes zero. A kept "
        "diagnostic still needs a general product rationale before any production change.",
        "",
    ]
    (results_dir / "accepted_rejected.md").write_text("\n".join(lines))
    print(f"wrote {raw_path.relative_to(ROOT)} and updated results.tsv ({len(rows_to_write)} rows)")
    print(f"total runtime {total_runtime:.1f}s")
    return result_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", default="exp-001-baseline-ablations")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run(args.experiment_id, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
