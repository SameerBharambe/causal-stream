#!/usr/bin/env python3
"""Validation-only decision experiments for the final product upgrade.

Runs on the training and validation temporal bands only. Final-test truth is
never loaded. The runner measures:

* retrieval sources including the product ``long_tail`` source (recall at
  10/20/50/100/500, tail/new-item/short-history cohorts, overlap, pre-quota
  capture, survival and latency);
* strict-prefix validation-trained logistic fusion of a four-source union,
  compared with each source and a fixed-weight normalized fusion on identical
  candidate pools, with user-clustered paired bootstrap intervals;
* adaptive pre-ranking at equal strong-rank budget against fixed-compute
  allocation;
* constrained slate variants (category cap, diversity, long-tail source and
  objective) with relevance cost, diversity, tail exposure and latency.

Usage:
    .venv/bin/python research/benchmarks/run_decision_experiments.py \
        --dataset kuairec --users 150
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

import diagnose_full_pipeline as diag  # noqa: E402
import run_advanced_uplift as adv  # noqa: E402
from csbench import engine_bridge, stats  # noqa: E402

from causal_stream.ranking import (  # noqa: E402
    RANKING_FEATURE_NAMES,
    LogisticRanker,
)
from causal_stream.recommendation import (  # noqa: E402
    CandidateSourceConfig,
    intra_list_diversity,
    long_tail_exposure,
)
from causal_stream.retrieval_diagnostics import (  # noqa: E402
    RetrievalUserDiagnostic,
    bootstrap_mean_ci,
    evaluate_retrieval_sources,
)

DEFAULT_OUT_DIR = ROOT / "docs" / "acceptance" / "final-upgrade-20261225"
K = 10
RECALL_K = 500
K_VALUES = (10, 20, 50, 100, 500)
SEED = 20261225
STRONG_BUDGET = 20
ADAPTIVE_CONFIDENT = 4
TRAINING_PREFIX_QUANTILE = 0.7
FUSION_FEATURE_NAMES = (*RANKING_FEATURE_NAMES, "synergy_long_tail_score", "is_long_tail")
SOURCE_ALIASES = {"popularity": "popularity_time"}
RAW_SOURCES = ("item_item", "popularity", "content", "long_tail", "session")
DISPLAY_SOURCES = ("item_item", "popularity_time", "content", "long_tail", "session")


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # pragma: no cover - evidence helper
        return "unknown"


def _load_data(dataset: str) -> tuple[dict[str, Any], np.ndarray, list[str], list[list[str]]]:
    data = diag._load_movielens() if dataset == "movielens" else diag._load_kuairec()
    content = np.load(data["content_path"], allow_pickle=False)
    matrix = content[data["content_key"]].astype(np.float64)
    primary = [str(x) for x in content["item_primary"].tolist()]
    name_key = "genre_names" if "genre_names" in content.files else "category_names"
    names = [str(x) for x in content[name_key].tolist()]
    tags = [
        [names[j] for j in range(matrix.shape[1]) if matrix[i, j] > 0]
        for i in range(data["n_items"])
    ]
    return data, matrix, primary, tags


def _top_ids(rows: Any, k: int) -> list[int]:
    return [int(item) for item, _score in list(rows)[:k]]


def _weighted_fusion_scores(
    items: list[int],
    source_maps: dict[str, dict[int, float]],
    weights: dict[str, float],
) -> np.ndarray:
    combined = np.zeros(len(items), dtype=np.float64)
    for source, weight in weights.items():
        lookup = source_maps.get(source, {})
        values = np.asarray([float(lookup.get(item, 0.0)) for item in items], dtype=np.float64)
        low = float(values.min()) if values.size else 0.0
        high = float(values.max()) if values.size else 0.0
        span = high - low
        normalised = (values - low) / span if span > 1e-12 else np.zeros_like(values)
        combined += weight * normalised
    return combined


def _fusion_feature_matrix(
    items: list[int],
    source_maps: dict[str, dict[int, float]],
    *,
    history_len: int,
    item_popularity: np.ndarray,
    item_time_popularity: np.ndarray,
    item_degrees: np.ndarray,
) -> np.ndarray:
    base = adv._build_features(
        items,
        source_maps,
        history_len=history_len,
        item_popularity=item_popularity,
        item_time_popularity=item_time_popularity,
        item_degrees=item_degrees,
    )
    tail_lookup = source_maps.get("long_tail", {})
    tail_scores = np.asarray([float(tail_lookup.get(item, 0.0)) for item in items])
    tail_seen = np.asarray([1.0 if item in tail_lookup else 0.0 for item in items])
    return np.column_stack([base, tail_scores, tail_seen])


def _ndcg10(ranked: list[int], truth: set[int]) -> float:
    return adv._rank_metrics(ranked, truth)["ndcg@10"]


def _rank_by_scores(items: list[int], scores: np.ndarray) -> list[int]:
    order = sorted(range(len(items)), key=lambda index: (-float(scores[index]), int(items[index])))
    return [int(items[index]) for index in order]


def _build_dataset_assets(
    data: dict[str, Any],
    matrix: np.ndarray,
    primary: list[str],
    tags: list[list[str]],
) -> tuple[list[dict[str, Any]], Any, Any, Any, float]:
    catalog = engine_bridge.build_real_catalog(
        n_items=data["n_items"],
        train_items=data["fit_items"],
        train_timestamps=data["fit_ts"],
        train_ratings=data["fit_ratings"],
        stage_cutoff=data["global_cutoff"],
        item_embeddings=matrix,
        item_categories=primary,
        item_tags=tags,
        half_life_s=data["half_life_s"],
    )
    started = time.perf_counter()
    index = engine_bridge.build_research_retrieval_index(
        n_items=data["n_items"],
        train_users=data["fit_users"],
        train_items=data["fit_items"],
        train_timestamps=data["fit_ts"],
        stage_cutoff=data["global_cutoff"],
        half_life_s=data["half_life_s"],
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=f"final-upgrade-{data.get('dataset', 'data')}-training-v1",
    )
    index_build_ms = (time.perf_counter() - started) * 1000.0
    engine, config = engine_bridge.make_engine(
        catalog,
        k=K,
        retrieval_k=50,
        profile_half_life_s=data["half_life_s"],
        retrieval_index=index,
    )
    return catalog, index, engine, config, index_build_ms


def _source_configs(quota: int = RECALL_K) -> tuple[CandidateSourceConfig, ...]:
    return (
        CandidateSourceConfig("item_item", quota=quota),
        CandidateSourceConfig("popularity", quota=quota, params={"time_aware": True}),
        CandidateSourceConfig("content", quota=quota),
        CandidateSourceConfig(
            "long_tail",
            quota=quota,
            params={"tail_fraction": 0.5, "exploration_weight": 0.2},
        ),
        CandidateSourceConfig("session", quota=quota),
    )


def _source_metrics_block(
    data: dict[str, Any],
    cohort: list[int],
    events_for: Any,
    engine: Any,
    config: Any,
    n_items: int,
    item_popularity: np.ndarray,
    categories: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    fit_ts = np.asarray(data["fit_ts"], dtype=np.float64)
    fit_items = np.asarray(data["fit_items"], dtype=np.int64)
    train_ts_p80 = float(np.quantile(fit_ts, 0.8))
    first_ts = np.full(n_items, np.inf, dtype=np.float64)
    np.minimum.at(first_ts, fit_items, fit_ts)
    positive_pop = item_popularity[item_popularity > 0.0]
    quartile_edges = (
        np.quantile(positive_pop, [0.25, 0.5, 0.75]) if positive_pop.size else np.zeros(3)
    )
    quartile_names = ("q1_tail_bottom_25pct", "q2_lower_mid", "q3_upper_mid", "q4_head_top_25pct")

    def item_group(item: int) -> str:
        popularity = float(item_popularity[item])
        if popularity <= 0.0:
            return "unseen_in_training"
        if popularity <= quartile_edges[0]:
            return quartile_names[0]
        if popularity <= quartile_edges[1]:
            return quartile_names[1]
        if popularity <= quartile_edges[2]:
            return quartile_names[2]
        return quartile_names[3]

    new_items = {
        int(item)
        for item in range(n_items)
        if np.isfinite(first_ts[item]) and first_ts[item] >= train_ts_p80
    }
    diagnostics: list[RetrievalUserDiagnostic] = []
    timings: dict[str, list[float]] = defaultdict(list)
    raw_hits: dict[str, dict[int, int]] = defaultdict(lambda: {k: 0 for k in K_VALUES})
    quota_loss: dict[str, dict[str, float]] = {}
    unique_retrieved: dict[str, set[int]] = defaultdict(set)
    unique_quartile: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: {name: set() for name in (*quartile_names, "unseen_in_training")}
    )
    unique_new: dict[str, set[int]] = defaultdict(set)
    overlap: dict[tuple[str, str], list[float]] = defaultdict(list)
    cohort_recall: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    short_users: list[int] = []
    short_hits: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    top50_sets: list[dict[str, set[int]]] = []
    raw_source_counts: dict[str, int] = defaultdict(int)
    cold_users = 0

    for u in cohort:
        h_items, h_ts = data["history"][u]
        truth = {int(x) for x in np.asarray(data["truth"][u]).tolist()}
        cutoff = float(data["cutoffs"][u])
        h_ts_f = h_ts.astype(np.float64)
        if len(h_items) == 0:
            cold_users += 1
        events = events_for(u, h_items, h_ts_f)
        generated = engine.generate_candidates(
            f"u{u}",
            events,
            as_of_ts=cutoff,
            knowledge_ts=cutoff,
            config=config,
            raw_capture_limit=RECALL_K,
        )
        diag_scores = dict(generated.source_top_scores)
        pre_quota = dict(generated.source_pre_quota_scores)
        source_lists: dict[str, list[int]] = {}
        source_timings: dict[str, float] = {}
        for raw in RAW_SOURCES:
            source = SOURCE_ALIASES.get(raw, raw)
            source_lists[source] = _top_ids(diag_scores.get(raw, ()), RECALL_K)
            source_timings[source] = float(generated.source_timings_ms.get(raw, 0.0))
            timings[source].append(source_timings[source])
            raw_rows = _top_ids(pre_quota.get(raw, ()), RECALL_K)
            raw_source_counts[raw] += int(len(raw_rows))
            for k_val in K_VALUES:
                raw_hits[source][k_val] += len(set(raw_rows[:k_val]) & truth)
            if source not in quota_loss:
                quota_loss[source] = {
                    "raw_500": 0.0,
                    "post_500": 0.0,
                }
            quota_loss[source]["raw_500"] += float(len(set(raw_rows) & truth))
            quota_loss[source]["post_500"] += float(len(set(source_lists[source]) & truth))
        top50 = {source: set(items[:50]) for source, items in source_lists.items()}
        top50_sets.append(top50)
        for source, items in source_lists.items():
            unique_retrieved[source].update(items)
            unique_new[source].update(set(items) & new_items)
            for item in truth:
                cohort_recall[source][item_group(item)].append(1.0 if item in set(items) else 0.0)
            for item in items:
                unique_quartile[source][item_group(item)].add(item)

        diagnostics.append(
            RetrievalUserDiagnostic(
                user_id=f"u{u}",
                history_len=len(h_items),
                relevant=frozenset(truth),
                sources=source_lists,
                is_cold_start=len(h_items) == 0,
                timings_ms=source_timings,
            )
        )
        if len(h_items) <= 5:
            short_users.append(int(u))
            for source, items in source_lists.items():
                short_hits[source]["recall@50"].append(
                    len(set(items[:50]) & truth) / max(1, len(truth))
                )
                short_hits[source]["recall@500"].append(
                    len(set(items) & truth) / max(1, len(truth))
                )

    report = evaluate_retrieval_sources(
        diagnostics,
        k_values=K_VALUES,
        catalog_size=n_items,
        item_popularity=item_popularity,
        item_categories=categories,
    )

    # Pairwise overlap of top-50 lists.
    for i, left in enumerate(DISPLAY_SOURCES):
        for right in DISPLAY_SOURCES[i + 1 :]:
            values: list[float] = []
            for sets in top50_sets:
                union = sets.get(left, set()) | sets.get(right, set())
                if union:
                    values.append(len(sets.get(left, set()) & sets.get(right, set())) / len(union))
            overlap[(left, right)] = values

    cohort_block: dict[str, Any] = {}
    for source in DISPLAY_SOURCES:
        quartile_rows: dict[str, Any] = {}
        for group in (*quartile_names, "unseen_in_training"):
            values = cohort_recall[source].get(group, [])
            quartile_rows[group] = {
                "truth_items_evaluated": len(values),
                "recall_at_500_micro": (float(np.mean(values)) if values else None),
                "zero_recall_truth_items": int(sum(1 for v in values if v == 0.0)),
                "unique_items_retrieved_at_500": len(unique_quartile[source][group]),
            }
        short_block: dict[str, Any] = {"users": len(short_users), "available": bool(short_users)}
        if short_users:
            short_block["recall_at_50_mean"] = float(np.mean(short_hits[source]["recall@50"]))
            short_block["recall_at_500_mean"] = float(np.mean(short_hits[source]["recall@500"]))
        prequota = {
            f"recall@{k}": float(raw_hits[source][k]) / max(1, int(report["total_relevant_items"]))
            for k in K_VALUES
        }
        post_recall = report["sources"].get(source, {}).get("recall", {})
        prequota["post_quota_recall"] = post_recall
        prequota["quota_loss_at_500"] = float(
            prequota["recall@500"] - float(post_recall.get("500", 0.0))
        )
        prequota["raw_candidates_captured"] = int(
            raw_source_counts.get({v: k for k, v in SOURCE_ALIASES.items()}.get(source, source), 0)
        )
        latency_values = timings.get(source, [0.0])
        cohort_block[source] = {
            "overall_recall_at_500": float(post_recall.get("500", 0.0)),
            "catalog_coverage_at_500": float(len(unique_retrieved[source]) / max(1, n_items)),
            "popularity_quartiles": quartile_rows,
            "new_item_coverage_at_500": (
                float(len(unique_new[source]) / len(new_items)) if new_items else None
            ),
            "new_items_in_training_tail_20pct": len(new_items),
            "short_history_cohort": short_block,
            "pre_quota_capture": prequota,
            "latency_ms_mean": float(np.mean(latency_values)),
            "latency_ms_p95": float(np.quantile(latency_values, 0.95)),
        }
    overlap_block = {
        f"{left}_vs_{right}": {
            "mean_jaccard_top50": float(np.mean(values)) if values else None,
            "users_compared": len(values),
        }
        for (left, right), values in sorted(overlap.items())
    }
    custom = {
        "cohort_size": len(cohort),
        "cold_start_users_in_cohort": cold_users,
        "short_history_threshold": 5,
        "short_history_users": len(short_users),
        "new_item_definition": "first training interaction at or after training-band 80th timestamp percentile",
        "new_item_count": len(new_items),
        "sources": cohort_block,
        "source_overlap_top50": overlap_block,
        "pre_quota_note": "pre_quota_capture uses raw lists before quota/dedup/seen filtering, capped at 500",
    }
    return report, custom


def _survival_and_slate(
    data: dict[str, Any],
    cohort: list[int],
    events_for: Any,
    engine: Any,
    base_config: Any,
    n_items: int,
    max_slate_users: int,
) -> dict[str, Any]:
    base_sources = (
        CandidateSourceConfig("item_item", quota=50),
        CandidateSourceConfig("popularity", quota=30, params={"time_aware": True}),
        CandidateSourceConfig("content", quota=30),
    )
    base = replace(
        base_config,
        name="Final slate baseline",
        candidate_sources=base_sources,
        k=K,
        top_k_retrieve=50,
        fallback_to_popularity=False,
    )
    long_tail_source = CandidateSourceConfig(
        "long_tail", quota=30, params={"tail_fraction": 0.5, "exploration_weight": 0.2}
    )
    variants: dict[str, Any] = {
        "baseline": base,
        "max_per_category_2": replace(
            base,
            name="Slate category cap 2",
            hard_constraints=replace(base.hard_constraints, max_per_category=2),
        ),
        "diversity_lambda_0.5": replace(
            base,
            name="Slate diversity 0.5",
            rerank=replace(base.rerank, diversity_lambda=0.5),
        ),
        "long_tail_source": replace(
            base,
            name="Slate long-tail source",
            candidate_sources=(*base_sources, long_tail_source),
        ),
        "long_tail_objective_0.25": replace(
            base,
            name="Slate long-tail objective",
            objective=replace(base.objective, long_tail=0.25),
        ),
    }

    user_ids: list[int] = []
    per_variant: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name in variants}
    coverage_sets: dict[str, set[int]] = {name: set() for name in variants}
    latencies: dict[str, list[float]] = {name: [] for name in variants}
    survival: dict[str, dict[str, int]] = defaultdict(
        lambda: {"candidate_entries": 0, "in_pool": 0, "selected_to_slate": 0}
    )
    slates_count = 0

    for u in cohort[:max_slate_users]:
        h_items, h_ts = data["history"][u]
        truth = {int(x) for x in np.asarray(data["truth"][u]).tolist()}
        cutoff = float(data["cutoffs"][u])
        events = events_for(u, h_items, h_ts.astype(np.float64))
        seen = {int(x) for x in h_items.tolist()}
        user_ids.append(int(u))
        for name, config in variants.items():
            started = time.perf_counter()
            result = engine.recommend(
                f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            slate = [int(item.item_id) for item in result.items]
            row = adv._rank_metrics(slate, truth)
            metrics_row = per_variant[name]
            metrics_row["ndcg@10"].append(row["ndcg@10"])
            metrics_row["recall@10"].append(row["recall@10"])
            metrics_row["hit_rate@10"].append(row["hit_rate@10"])
            metrics_row["long_tail_exposure"].append(long_tail_exposure(slate, engine._catalog))
            metrics_row["intra_list_diversity"].append(intra_list_diversity(slate, engine._catalog))
            metrics_row["unique_categories"].append(
                float(
                    len({cat for item_id in slate for cat in engine._catalog[item_id].categories})
                )
            )
            metrics_row["repetition_violations"].append(
                float(sum(1 for item in slate if item in seen))
            )
            latencies[name].append(elapsed_ms)
            coverage_sets[name].update(slate)
            if name == "long_tail_source":
                generated = engine.generate_candidates(
                    f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config
                )
                source_by_item = {int(c.item_id): c.source for c in generated.candidates}
                for source, count in generated.source_counts.items():
                    survival[source]["candidate_entries"] += int(count)
                for source in source_by_item.values():
                    survival[source]["in_pool"] += 1
                for item in result.items:
                    source = source_by_item.get(int(item.item_id), "unknown")
                    survival[source]["selected_to_slate"] += 1
                slates_count += 1
        if user_ids and len(user_ids) % 25 == 0:
            print(
                f"[slate {data.get('dataset', 'data')}] {len(user_ids)}/{max_slate_users} users",
                flush=True,
            )

    summary: dict[str, Any] = {}
    for name, rows in per_variant.items():
        block: dict[str, Any] = {
            key: float(np.mean(values)) for key, values in sorted(rows.items())
        }
        block["ndcg_ci"] = bootstrap_mean_ci(rows["ndcg@10"], n_resamples=1000, seed=SEED)
        block["catalog_coverage_over_slates"] = float(len(coverage_sets[name]) / max(1, n_items))
        block["latency_ms_mean"] = float(np.mean(latencies[name]))
        block["latency_ms_p95"] = float(np.quantile(latencies[name], 0.95))
        if name != "baseline":
            block["paired_vs_baseline"] = {
                metric: stats.cluster_bootstrap_paired(
                    [
                        a - b
                        for a, b in zip(rows[metric], per_variant["baseline"][metric], strict=True)
                    ],
                    [str(u) for u in user_ids],
                    n_resamples=2000,
                    seed=SEED,
                )
                for metric in ("ndcg@10", "long_tail_exposure", "intra_list_diversity")
            }
        summary[name] = block
    survival_block = {
        source: {
            **values,
            "survival_to_pool": (
                values["in_pool"] / values["candidate_entries"]
                if values["candidate_entries"]
                else 0.0
            ),
            "survival_to_slate": (
                values["selected_to_slate"] / values["candidate_entries"]
                if values["candidate_entries"]
                else 0.0
            ),
        }
        for source, values in sorted(survival.items())
    }
    return {
        "users": len(user_ids),
        "slate_size": K,
        "variants": summary,
        "candidate_survival_long_tail_source_config": survival_block,
        "note": (
            "All variants ran on identical full training-band assets and validation users; "
            "latency is in-process engine wall time, not a load test."
        ),
    }


def _fusion_and_adaptive(
    data: dict[str, Any],
    dataset: str,
    cohort: list[int],
    matrix: np.ndarray,
    primary: list[str],
    tags: list[list[str]],
    n_items: int,
    events_for: Any,
    engine: Any,
    base_config: Any,
    item_popularity: np.ndarray,
    item_time_popularity: np.ndarray,
    item_degrees: np.ndarray,
    max_training_groups: int,
    max_fusion_users: int | None = None,
) -> dict[str, Any]:
    union_sources = (
        CandidateSourceConfig("item_item", quota=50),
        CandidateSourceConfig("content", quota=50),
        CandidateSourceConfig(
            "long_tail",
            quota=50,
            params={"tail_fraction": 0.5, "exploration_weight": 0.2},
        ),
        CandidateSourceConfig("popularity", quota=50, params={"time_aware": True}),
    )
    union_config = replace(
        base_config,
        name="Learned fusion union",
        candidate_sources=union_sources,
        k=K,
        top_k_retrieve=200,
        fallback_to_popularity=False,
    )
    fit_ts = np.asarray(data["fit_ts"], dtype=np.float64)
    fit_items = np.asarray(data["fit_items"], dtype=np.int64)
    fit_users = np.asarray(data["fit_users"], dtype=np.int64)
    fit_ratings = (
        None if data["fit_ratings"] is None else np.asarray(data["fit_ratings"], dtype=np.float64)
    )
    training_boundary = float(np.quantile(fit_ts, TRAINING_PREFIX_QUANTILE))
    prefix_mask = fit_ts < training_boundary
    prefix_catalog = engine_bridge.build_real_catalog(
        n_items=n_items,
        train_items=fit_items[prefix_mask],
        train_timestamps=fit_ts[prefix_mask],
        train_ratings=None if fit_ratings is None else fit_ratings[prefix_mask],
        stage_cutoff=training_boundary,
        item_embeddings=matrix,
        item_categories=primary,
        item_tags=tags,
        half_life_s=data["half_life_s"],
    )
    prefix_index = engine_bridge.build_research_retrieval_index(
        n_items=n_items,
        train_users=fit_users[prefix_mask],
        train_items=fit_items[prefix_mask],
        train_timestamps=fit_ts[prefix_mask],
        stage_cutoff=training_boundary,
        half_life_s=data["half_life_s"],
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=f"final-fusion-{dataset}-training-prefix-v1",
    )
    prefix_engine, prefix_base = engine_bridge.make_engine(
        prefix_catalog,
        k=K,
        retrieval_k=50,
        profile_half_life_s=data["half_life_s"],
        retrieval_index=prefix_index,
    )
    prefix_config = replace(
        prefix_base,
        name="Learned fusion union",
        candidate_sources=union_sources,
        k=K,
        top_k_retrieve=200,
        fallback_to_popularity=False,
    )
    prefix_popularity = np.asarray(prefix_index.popularity, dtype=np.float64)
    prefix_time_popularity = np.asarray(prefix_index.time_popularity, dtype=np.float64)
    prefix_degrees = np.bincount(fit_items[prefix_mask], minlength=n_items).astype(np.float64)

    train_rows: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    groups_total = 0
    groups_with_label_in_pool = 0
    # Candidate generation on MovieLens' 87,585-item catalog is much slower than
    # KuaiRec; the dataset-specific evaluation cap is declared in run() and
    # reported in the artifact. Training and validation still use only the
    # training/validation bands.
    training_cohort = cohort[:max_training_groups]
    validation_cohort = cohort[: (max_fusion_users or len(cohort))]
    for u in training_cohort:
        h_items, h_ts = data["history"][u]
        h_ts_f = h_ts.astype(np.float64)
        pre_mask = h_ts_f < training_boundary
        post_indices = np.flatnonzero(h_ts_f >= training_boundary)
        if not bool(pre_mask.any()) or post_indices.size == 0:
            continue
        groups_total += 1
        label_item = int(h_items[int(post_indices[0])])
        pseudo_items = h_items[pre_mask]
        pseudo_ts = h_ts_f[pre_mask]
        pseudo_events = engine_bridge.coerce_events(
            user_indices=np.full(len(pseudo_items), u, dtype=np.int64),
            item_indices=pseudo_items,
            timestamps=pseudo_ts,
            prefix=f"fusion-train-{dataset}-{u}",
            event_type="view",
        )
        generated = prefix_engine.generate_candidates(
            f"u{u}",
            pseudo_events,
            as_of_ts=training_boundary,
            knowledge_ts=training_boundary,
            config=prefix_config,
        )
        seen = {int(x) for x in pseudo_items.tolist()}
        items = sorted({int(c.item_id) for c in generated.candidates if int(c.item_id) not in seen})
        if label_item not in items:
            continue
        groups_with_label_in_pool += 1
        source_maps = adv._source_score_maps(dict(generated.source_top_scores))
        train_rows.append(
            _fusion_feature_matrix(
                items,
                source_maps,
                history_len=len(pseudo_items),
                item_popularity=prefix_popularity,
                item_time_popularity=prefix_time_popularity,
                item_degrees=prefix_degrees,
            )
        )
        train_labels.append(np.asarray([1.0 if item == label_item else 0.0 for item in items]))
    print(
        f"[fusion {dataset}] prefix groups with label in pool: "
        f"{groups_with_label_in_pool}/{groups_total} (boundary={training_boundary:.3f})",
        flush=True,
    )
    learned_available = len(train_rows) >= 2
    logistic: LogisticRanker | None = None
    training_note: str | None = None
    if learned_available:
        logistic = LogisticRanker.fit(
            np.vstack(train_rows),
            np.concatenate(train_labels),
            feature_names=FUSION_FEATURE_NAMES,
            l2=1.0,
            model_version=f"fusion-logistic-{dataset}-prefix-v1",
        )
        training_note = (
            "Logistic fusion fit on strict-prefix training groups only; hyperparameters "
            "fixed before validation evaluation (l2=1.0). Validation truth was not used "
            "for tuning; final-test evaluation is not run because final-test artifacts "
            "are frozen."
        )
    else:
        training_note = (
            "Unavailable: fewer than two strict-prefix training groups had the first "
            "post-boundary training item in the union candidate pool."
        )

    fusion_weights = {
        "item_item": 0.4,
        "content": 0.2,
        "long_tail": 0.2,
        "popularity": 0.2,
    }
    method_ndcg: dict[str, list[float]] = defaultdict(list)
    method_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    adaptive_fixed_ndcg: dict[str, list[float]] = defaultdict(list)
    adaptive_ndcg: list[float] = []
    adaptive_fixed_strong_ms: list[float] = []
    adaptive_strong_ms: list[float] = []
    adaptive_fixed_evals: list[float] = []
    cheap_ms_values: list[float] = []
    validation_users: list[int] = []

    for u in validation_cohort:
        h_items, h_ts = data["history"][u]
        truth = {int(x) for x in np.asarray(data["truth"][u]).tolist()}
        cutoff = float(data["cutoffs"][u])
        events = events_for(u, h_items, h_ts.astype(np.float64))
        generated = engine.generate_candidates(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=union_config
        )
        seen = {int(x) for x in h_items.tolist()}
        items = sorted({int(c.item_id) for c in generated.candidates if int(c.item_id) not in seen})
        if not items:
            for name in (
                "item_item",
                "content",
                "long_tail",
                "popularity_time",
                "weighted_fusion",
                "logistic_fusion",
            ):
                method_ndcg[name].append(0.0)
            if logistic is not None:
                adaptive_ndcg.append(0.0)
                for budget in (10, 20, 30):
                    adaptive_fixed_ndcg[str(budget)].append(0.0)
            continue
        validation_users.append(int(u))
        source_maps_raw = adv._source_score_maps(dict(generated.source_top_scores))
        source_maps = {
            SOURCE_ALIASES.get(name, name): lookup for name, lookup in source_maps_raw.items()
        }
        cheap_started = time.perf_counter()
        cheap_scores = _weighted_fusion_scores(items, source_maps, fusion_weights)
        cheap_elapsed_ms = (time.perf_counter() - cheap_started) * 1000.0
        cheap_ms_values.append(cheap_elapsed_ms)
        features = _fusion_feature_matrix(
            items,
            source_maps,
            history_len=len(h_items),
            item_popularity=item_popularity,
            item_time_popularity=item_time_popularity,
            item_degrees=item_degrees,
        )
        score_vectors: dict[str, np.ndarray] = {
            "item_item": np.asarray(
                [source_maps.get("item_item", {}).get(item, 0.0) for item in items]
            ),
            "content": np.asarray(
                [source_maps.get("content", {}).get(item, 0.0) for item in items]
            ),
            "long_tail": np.asarray(
                [source_maps.get("long_tail", {}).get(item, 0.0) for item in items]
            ),
            "popularity_time": np.asarray(
                [source_maps.get("popularity_time", {}).get(item, 0.0) for item in items]
            ),
            "weighted_fusion": cheap_scores,
        }
        if logistic is not None:
            score_vectors["logistic_fusion"] = np.asarray(
                logistic.score(features), dtype=np.float64
            )
        for name, scores in score_vectors.items():
            ranked = _rank_by_scores(items, scores)
            row = adv._rank_metrics(ranked, truth)
            method_ndcg[name].append(row["ndcg@10"])
            for key, value in row.items():
                method_metrics[name][key].append(value)

        if logistic is not None:
            cheap_order = np.argsort(-cheap_scores, kind="stable")
            # Fixed-compute baseline at equal strong-evaluation budget: strong-score
            # the top B candidates by the cheap score for B in {10, 20, 30}.
            for budget in (10, 20, 30):
                rows = cheap_order[: min(budget, len(items))]
                started = time.perf_counter()
                strong = np.asarray(logistic.score(features[rows]), dtype=np.float64)
                elapsed = (time.perf_counter() - started) * 1000.0
                if budget == STRONG_BUDGET:
                    adaptive_fixed_strong_ms.append(elapsed)
                    adaptive_fixed_evals.append(float(len(rows)))
                fixed_order = rows[np.argsort(-strong, kind="stable")].tolist()
                rest = [int(index) for index in cheap_order if int(index) not in set(rows.tolist())]
                ranked_indices = fixed_order + rest
                ranked = [items[index] for index in ranked_indices]
                adaptive_fixed_ndcg[str(budget)].append(_ndcg10(ranked, truth))
            # Adaptive allocation: cheap path for the top confident candidates, strong
            # path for the ambiguous band around the slate boundary (positions 5..24).
            confident = cheap_order[:ADAPTIVE_CONFIDENT].tolist()
            start = ADAPTIVE_CONFIDENT
            end = min(len(items), start + STRONG_BUDGET)
            ambiguous = cheap_order[start:end].tolist()
            started = time.perf_counter()
            strong_ambiguous = (
                np.asarray(logistic.score(features[ambiguous]), dtype=np.float64)
                if ambiguous
                else np.zeros(0, dtype=np.float64)
            )
            elapsed = (time.perf_counter() - started) * 1000.0
            adaptive_strong_ms.append(elapsed)
            ambiguous_sorted = [
                ambiguous[int(index)]
                for index in np.argsort(-strong_ambiguous, kind="stable").tolist()
            ]
            chosen = set(confident) | set(ambiguous)
            rest = [int(index) for index in cheap_order if int(index) not in chosen]
            ranked = [items[index] for index in (confident + ambiguous_sorted + rest)]
            adaptive_ndcg.append(_ndcg10(ranked, truth))
        if validation_users and len(validation_users) % 50 == 0:
            print(
                f"[fusion {dataset}] evaluated {len(validation_users)}/{len(validation_cohort)} users",
                flush=True,
            )

    comparisons: dict[str, Any] = {}
    if learned_available:
        for other in ("item_item", "content", "long_tail", "popularity_time", "weighted_fusion"):
            comparisons[f"logistic_fusion_vs_{other}"] = stats.cluster_bootstrap_paired(
                [
                    a - b
                    for a, b in zip(method_ndcg["logistic_fusion"], method_ndcg[other], strict=True)
                ],
                [str(u) for u in validation_users],
                n_resamples=2000,
                seed=SEED,
            )
    for other in ("content", "long_tail", "popularity_time"):
        comparisons[f"weighted_fusion_vs_{other}"] = stats.cluster_bootstrap_paired(
            [
                a - b
                for a, b in zip(method_ndcg["weighted_fusion"], method_ndcg[other], strict=True)
            ],
            [str(u) for u in validation_users],
            n_resamples=2000,
            seed=SEED,
        )
    comparisons["weighted_fusion_vs_item_item"] = stats.cluster_bootstrap_paired(
        [
            a - b
            for a, b in zip(method_ndcg["weighted_fusion"], method_ndcg["item_item"], strict=True)
        ],
        [str(u) for u in validation_users],
        n_resamples=2000,
        seed=SEED,
    )

    methods_block: dict[str, Any] = {}
    for name, ndcg in method_ndcg.items():
        rows = method_metrics[name]
        methods_block[name] = {
            **{key: float(np.mean(values)) for key, values in sorted(rows.items())},
            "users": len(ndcg),
            "ndcg_ci": bootstrap_mean_ci(ndcg, n_resamples=1000, seed=SEED),
        }
    elif_name = "logistic_fusion" if learned_available else None
    adaptive_block: dict[str, Any] = {
        "available": learned_available,
        "strong_ranker": "logistic_fusion" if learned_available else None,
        "cheap_scorer": "fixed-weight normalized source fusion",
        "strong_budget": STRONG_BUDGET,
        "confident_cheap_candidates": ADAPTIVE_CONFIDENT,
        "fixed_baselines": {
            budget: {
                "mean_ndcg@10": float(np.mean(values)),
                "strong_evaluations_per_user": float(min(int(budget), 200)),
            }
            for budget, values in adaptive_fixed_ndcg.items()
        },
        "note": (
            "Fixed baselines strong-score the top B cheap candidates. Adaptive keeps the "
            "top 4 cheap candidates and strong-scores the next 20 (ambiguous band). "
            "Timing is measured in-process on the submitted subset only."
        ),
    }
    if learned_available:
        adaptive_block.update(
            {
                "adaptive": {
                    "mean_ndcg@10": float(np.mean(adaptive_ndcg)),
                    "ndcg_ci": bootstrap_mean_ci(adaptive_ndcg, n_resamples=1000, seed=SEED),
                    "strong_evaluations_per_user": float(np.mean(adaptive_fixed_evals)),
                    "strong_scoring_ms_mean": float(np.mean(adaptive_strong_ms)),
                    "cheap_scoring_ms_mean": float(np.mean(cheap_ms_values)),
                },
                "fixed_equal_budget": {
                    "mean_ndcg@10": float(np.mean(adaptive_fixed_ndcg[str(STRONG_BUDGET)])),
                    "strong_evaluations_per_user": float(np.mean(adaptive_fixed_evals)),
                    "strong_scoring_ms_mean": float(np.mean(adaptive_fixed_strong_ms)),
                },
                "paired_adaptive_vs_fixed": stats.cluster_bootstrap_paired(
                    [
                        a - b
                        for a, b in zip(
                            adaptive_ndcg,
                            adaptive_fixed_ndcg[str(STRONG_BUDGET)],
                            strict=True,
                        )
                    ],
                    [str(u) for u in validation_users],
                    n_resamples=2000,
                    seed=SEED,
                ),
                "adoption_decision": "evaluate_only",
            }
        )
    else:
        adaptive_block["reason"] = "strong ranker unavailable"
    return {
        "training": {
            "training_boundary_ts": training_boundary,
            "prefix_quantile": TRAINING_PREFIX_QUANTILE,
            "cohort_users_checked": len(training_cohort),
            "validation_users_capped_at": len(validation_cohort),
            "groups_with_pre_and_post_events": groups_total,
            "groups_with_positive_label_in_pool": groups_with_label_in_pool,
            "learned_fusion_available": learned_available,
            "model_version": None if logistic is None else logistic.version,
            "training_rows": 0 if logistic is None else logistic.training_rows,
            "feature_names": list(FUSION_FEATURE_NAMES),
            "note": training_note,
        },
        "union_config": {
            "sources": [source.to_dict() for source in union_sources],
            "top_k_retrieve": 200,
        },
        "validation_users_evaluated": len(validation_users),
        "methods": methods_block,
        "paired_comparisons": comparisons,
        "learned_fusion_rank": elif_name,
        "adaptive_preranking": adaptive_block,
    }


def run(dataset: str, users: int, output_dir: Path, max_training_groups: int) -> dict[str, Any]:
    started = time.time()
    data, matrix, primary, tags = _load_data(dataset)
    data["dataset"] = dataset
    n_items = int(data["n_items"])
    cohort = data["cohort"][:users].tolist()
    print(
        f"[final {dataset}] split loaded in {time.time() - started:.1f}s, "
        f"cohort={len(cohort)} n_items={n_items}",
        flush=True,
    )
    catalog, index, engine, base_config, index_build_ms = _build_dataset_assets(
        data, matrix, primary, tags
    )
    item_popularity = np.asarray(index.popularity, dtype=np.float64)
    item_time_popularity = np.asarray(index.time_popularity, dtype=np.float64)
    item_degrees = np.bincount(
        np.asarray(data["fit_items"], dtype=np.int64), minlength=n_items
    ).astype(np.float64)
    categories = [str(item.get("category", "")) for item in catalog]

    def events_for(u: int, h_items: np.ndarray, h_ts_f: np.ndarray) -> list[Any]:
        return engine_bridge.coerce_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts_f,
            prefix=f"final-{dataset}-{u}",
            event_type="view",
        )

    retrieval_config = replace(
        base_config,
        name="Final retrieval ablation",
        candidate_sources=_source_configs(RECALL_K),
        k=K,
        top_k_retrieve=RECALL_K,
        fallback_to_popularity=False,
    )
    retrieval_report, retrieval_custom = _source_metrics_block(
        data,
        cohort,
        events_for,
        engine,
        retrieval_config,
        n_items,
        item_popularity,
        categories,
    )
    retrieval_report["index_build_ms"] = index_build_ms
    print(f"[final {dataset}] retrieval sources done in {time.time() - started:.1f}s", flush=True)

    max_slate_users = min(len(cohort), 40 if dataset == "movielens" else 120)
    slate_report = _survival_and_slate(
        data, cohort, events_for, engine, base_config, n_items, max_slate_users
    )
    print(f"[final {dataset}] slate ablation done in {time.time() - started:.1f}s", flush=True)
    gc.collect()

    fusion_report = _fusion_and_adaptive(
        data,
        dataset,
        cohort,
        matrix,
        primary,
        tags,
        n_items,
        events_for,
        engine,
        base_config,
        item_popularity,
        item_time_popularity,
        item_degrees,
        max_training_groups,
        max_fusion_users=60 if dataset == "movielens" else None,
    )
    print(f"[final {dataset}] fusion/adaptive done in {time.time() - started:.1f}s", flush=True)

    payload: dict[str, Any] = {
        "schema": "causalstream.final-decision-experiments.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": dataset,
        "git_head": _git_head(),
        "seed": SEED,
        "users_requested": users,
        "cohort_users": len(cohort),
        "n_items": n_items,
        "validation_only": True,
        "final_test_truth_loaded": False,
        "assets": {
            "content_path": str(data["content_path"]),
            "content_key": data["content_key"],
            "stage_cutoff": float(data["global_cutoff"]),
            "half_life_s": float(data["half_life_s"]),
        },
        "retrieval": retrieval_report,
        "retrieval_cohort_diagnostics": retrieval_custom,
        "slate_optimization": slate_report,
        "fusion_and_adaptive": fusion_report,
        "runtime_seconds": round(time.time() - started, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "limitations": [
            "Validation temporal band only; final-test truth is frozen and was not loaded.",
            "Logistic fusion was fit on strict-prefix training groups with fixed "
            "hyperparameters; it was not tuned on validation truth.",
            "Warm-user metrics rely on visible training-stage history; anonymous cold-start "
            "is covered by the product cold_start route, not by these source quotas.",
            "In-process latency excludes network, persistence and load-generator overhead.",
            "Long-tail source and objective trade top-line relevance for tail exposure; "
            "validation results are reported as measured even when negative.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"decision_experiments_{dataset}.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    print(f"[final {dataset}] wrote {output_path}", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["kuairec", "movielens"], required=True)
    parser.add_argument("--users", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-training-groups", type=int, default=None)
    args = parser.parse_args()
    users = args.users if args.users is not None else (150 if args.dataset == "kuairec" else 120)
    max_groups = (
        args.max_training_groups
        if args.max_training_groups is not None
        else (200 if args.dataset == "kuairec" else 150)
    )
    if users < 2:
        raise SystemExit("--users must be >= 2")
    run(args.dataset, users, args.output_dir, max_groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
