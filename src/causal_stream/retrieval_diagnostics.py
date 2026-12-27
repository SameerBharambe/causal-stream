"""Offline diagnostic metrics for multi-source candidate retrieval.

This module evaluates retrieval independently from ranking or reranking so that
coverage losses can be attributed to a specific source and user/item cohort. It
consumes ranked item-id lists already filtered to point-in-time eligibility;
callers remain responsible for enforcing training-only indexes and temporal
cutoffs. No held-out label may be used to construct a candidate list.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "RetrievalUserDiagnostic",
    "bootstrap_mean_ci",
    "evaluate_retrieval_sources",
    "normalized_score_fusion",
    "recall_at_k",
]


@dataclass(frozen=True)
class RetrievalUserDiagnostic:
    """One user's ranked candidates per source plus evaluation-only metadata."""

    user_id: str
    history_len: int
    relevant: frozenset[int]
    sources: Mapping[str, Sequence[int]]
    is_cold_start: bool = False
    timings_ms: Mapping[str, float] = field(default_factory=dict)


def recall_at_k(ranked: Sequence[int], relevant: frozenset[int] | set[int], k: int) -> float:
    """Return micro recall at ``k``; zero when there are no relevant items."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not relevant:
        return 0.0
    hits = len({int(item) for item in ranked[:k]} & {int(item) for item in relevant})
    return float(hits / len(relevant))


def normalized_score_fusion(
    rankings: Mapping[str, Sequence[tuple[int, float]]],
    *,
    weights: Mapping[str, float] | None = None,
    quota: int | None = None,
    exclude: set[int] | frozenset[int] | None = None,
) -> list[tuple[int, float]]:
    """Fuse ranked score lists with per-source min-max normalization.

    Missing sources contribute zero. Duplicate item ids are merged by summing
    weighted normalized scores. Ordering is deterministic: descending score,
    then ascending item id.
    """
    if quota is not None and quota < 1:
        raise ValueError("quota must be >= 1 or None")
    excluded = {int(item) for item in (exclude or set())}
    scores: dict[int, float] = defaultdict(float)
    for source, rows in rankings.items():
        weight = float((weights or {}).get(source, 1.0))
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"fusion weight for {source!r} must be finite and non-negative")
        deduped: dict[int, float] = {}
        for item_id, raw_score in rows:
            item = int(item_id)
            value = float(raw_score)
            if item in excluded or not np.isfinite(value):
                continue
            if item not in deduped or value > deduped[item]:
                deduped[item] = value
        if not deduped or weight == 0.0:
            continue
        values = list(deduped.values())
        low, high = min(values), max(values)
        span = high - low
        for item, value in deduped.items():
            normalized = 1.0 if span <= 1e-12 else (value - low) / span
            scores[item] += weight * normalized
    ordered = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    return ordered if quota is None else ordered[:quota]


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Return a deterministic user-cluster bootstrap CI for the mean."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")
    if n_resamples < 2:
        raise ValueError("n_resamples must be >= 2")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    means = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(array.mean()),
        "low": float(np.quantile(means, alpha)),
        "high": float(np.quantile(means, 1.0 - alpha)),
        "n_resamples": float(n_resamples),
    }


def _ratio_bootstrap_ci(
    hits: Sequence[int],
    totals: Sequence[int],
    *,
    n_resamples: int = 500,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Bootstrap a micro-averaged ratio (sum hits / sum truth) over users."""
    if len(hits) != len(totals) or not hits:
        raise ValueError("hits and totals must be non-empty and the same length")
    if n_resamples < 2:
        raise ValueError("n_resamples must be >= 2")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    hit_values = np.asarray(hits, dtype=np.float64)
    total_values = np.asarray(totals, dtype=np.float64)
    if not np.all(np.isfinite(hit_values)) or not np.all(np.isfinite(total_values)):
        raise ValueError("hits and totals must be finite")
    if np.any(hit_values < 0) or np.any(total_values < 0) or np.any(hit_values > total_values):
        raise ValueError("hits must be between 0 and totals")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(hit_values), size=(int(n_resamples), len(hit_values)))
    sampled_hits = hit_values[indices].sum(axis=1)
    sampled_totals = total_values[indices].sum(axis=1)
    ratios = np.divide(
        sampled_hits,
        sampled_totals,
        out=np.zeros_like(sampled_hits),
        where=sampled_totals > 0,
    )
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(ratios.mean()),
        "low": float(np.quantile(ratios, alpha)),
        "high": float(np.quantile(ratios, 1.0 - alpha)),
        "n_resamples": float(n_resamples),
    }


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _cohort_for_activity(history_len: int, median_len: float) -> str:
    if history_len <= 0:
        return "cold"
    return "light" if history_len <= median_len else "heavy"


def _popularity_cohort(item_popularity: Sequence[float], n_items: int) -> np.ndarray:
    popularity = np.asarray(item_popularity, dtype=np.float64)
    if popularity.shape != (n_items,) or not np.all(np.isfinite(popularity)):
        raise ValueError("item_popularity must be a finite array with one value per catalog item")
    nonzero = popularity[popularity > 0]
    if nonzero.size == 0:
        return np.zeros(n_items, dtype=np.int8)
    cuts = np.quantile(nonzero, [0.25, 0.5, 0.75])
    return np.searchsorted(cuts, popularity, side="right").astype(np.int8)


def evaluate_retrieval_sources(
    records: Sequence[RetrievalUserDiagnostic],
    *,
    k_values: Sequence[int] = (10, 50, 100, 500),
    catalog_size: int,
    item_popularity: Sequence[float] | None = None,
    item_categories: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate source, cohort, coverage and overlap diagnostics for one cohort."""
    if not records:
        raise ValueError("records must contain at least one user diagnostic")
    ks = tuple(sorted({int(k) for k in k_values}))
    if not ks or ks[0] < 1:
        raise ValueError("k_values must contain positive integers")
    if catalog_size < 1:
        raise ValueError("catalog_size must be >= 1")
    source_names: list[str] = []
    for record in records:
        for source in record.sources:
            if source not in source_names:
                source_names.append(source)
    if not source_names:
        raise ValueError("records must contain at least one retrieval source")
    n_items = int(catalog_size)
    for record in records:
        all_items = {int(item) for item in record.relevant}
        for ranked in record.sources.values():
            all_items.update(int(item) for item in ranked)
        if any(item < 0 or item >= n_items for item in all_items):
            raise ValueError("record item ids must be inside the catalog")
    popularity = (
        np.zeros(n_items, dtype=np.float64)
        if item_popularity is None
        else np.asarray(item_popularity, dtype=np.float64)
    )
    pop_cohorts = (
        _popularity_cohort(item_popularity, n_items) if item_popularity is not None else None
    )
    if item_categories is not None and len(item_categories) != n_items:
        raise ValueError("item_categories must have one entry per catalog item")
    activity_counts = [int(record.history_len) for record in records]
    median_len = float(np.median(activity_counts))
    total_relevant = int(sum(len(record.relevant) for record in records))
    positive_pop = popularity[popularity > 0]
    total_pop = float(positive_pop.sum()) if positive_pop.size else 0.0

    source_metrics: dict[str, Any] = {}
    per_user_recall: dict[str, dict[int, list[float]]] = {
        source: {k: [] for k in ks} for source in source_names
    }
    micro_hits: dict[str, dict[int, list[int]]] = {
        source: {k: [] for k in ks} for source in source_names
    }
    micro_totals: dict[str, dict[int, list[int]]] = {
        source: {k: [] for k in ks} for source in source_names
    }
    for source in source_names:
        recall_per_k: dict[str, float] = {}
        user_hits: dict[str, int] = {}
        by_activity: dict[str, dict[int, list[float]]] = {}
        by_popularity: dict[str, dict[int, list[float]]] = {}
        pool_sizes: list[int] = []
        duplication: list[float] = []
        hit_counts = {k: 0 for k in ks}
        truth_complete: dict[int, int] = {k: 0 for k in ks}
        for record in records:
            ranked = [int(item) for item in record.sources.get(source, ())]
            pool_sizes.append(len(ranked))
            if not ranked:
                duplication.append(0.0)
            else:
                duplication.append(1.0 - len(set(ranked)) / len(ranked))
            relevant = {int(item) for item in record.relevant}
            activity = _cohort_for_activity(int(record.history_len), median_len)
            activity_rows = by_activity.setdefault(activity, {k: [] for k in ks})
            for k in ks:
                value = recall_at_k(ranked, relevant, k)
                per_user_recall[source][k].append(value)
                activity_rows[k].append(value)
                hits = {int(item) for item in ranked[:k]} & relevant
                hit_counts[k] += len(hits)
                truth_complete[k] += len(relevant)
                micro_hits[source][k].append(len(hits))
                micro_totals[source][k].append(len(relevant))
                if pop_cohorts is not None:
                    for cohort in range(4):
                        cohort_truth = {
                            item for item in relevant if int(pop_cohorts[item]) == cohort
                        }
                        if cohort_truth:
                            popularity_rows = by_popularity.setdefault(
                                str(cohort), {k: [] for k in ks}
                            )
                            popularity_rows[k].append(
                                recall_at_k(ranked, frozenset(cohort_truth), k)
                            )
            user_hits[record.user_id] = len({int(item) for item in ranked[: max(ks)]} & relevant)
        for k in ks:
            recall_per_k[str(k)] = (
                float(hit_counts[k] / truth_complete[k]) if truth_complete[k] else 0.0
            )
        top_items = [
            int(item) for record in records for item in record.sources.get(source, ())[:50]
        ]
        unique_items = set(top_items)
        coverage = len(unique_items) / float(n_items)
        if total_pop > 0.0 and top_items:
            novelty = float(
                np.mean([-np.log2(max(1e-12, popularity[item] / total_pop)) for item in top_items])
            )
        else:
            novelty = 0.0
        if item_categories is not None and top_items:
            diversity_values: list[float] = []
            for record in records:
                ranked = list(record.sources.get(source, ()))[:50]
                if ranked:
                    cats = {str(item_categories[int(item)]) for item in ranked}
                    diversity_values.append(len(cats) / len(ranked))
            diversity = _mean(diversity_values)
        else:
            diversity = 0.0
        source_metrics[source] = {
            "recall": recall_per_k,
            "mean_pool_size": _mean([float(size) for size in pool_sizes]),
            "catalog_coverage": float(coverage),
            "duplication_rate": _mean(duplication),
            "novelty": novelty,
            "category_diversity": diversity,
            "users_with_any_hit": int(sum(1 for hits in user_hits.values() if hits > 0)),
            "users": len(records),
            "by_activity_cohort": {
                cohort: {str(k): _mean(values[k]) for k in ks}
                for cohort, values in sorted(by_activity.items())
            },
            "by_popularity_cohort": {
                cohort: {str(k): _mean(values[k]) for k in ks}
                for cohort, values in sorted(by_popularity.items())
            },
        }

    # Source overlap on the top-50 lists (Jaccard per user, averaged).
    overlap_k = min(50, max(ks))
    overlap: dict[str, dict[str, float]] = {}
    for i, left in enumerate(source_names):
        for right in source_names[i + 1 :]:
            values: list[float] = []
            for record in records:
                left_items = {int(item) for item in record.sources.get(left, ())[:overlap_k]}
                right_items = {int(item) for item in record.sources.get(right, ())[:overlap_k]}
                union = left_items | right_items
                values.append(len(left_items & right_items) / len(union) if union else 0.0)
            overlap[f"{left}|{right}"] = {"jaccard_at_k": _mean(values)}
            overlap[f"{right}|{left}"] = {"jaccard_at_k": _mean(values)}

    # Unique relevant hits by source inside the top-50 lists of all sources.
    union_k = min(50, max(ks))
    union_hits = 0
    source_hits = {source: 0 for source in source_names}
    exclusive_hits = {source: 0 for source in source_names}
    for record in records:
        relevant = {int(item) for item in record.relevant}
        per_source = {
            source: {int(item) for item in record.sources.get(source, ())[:union_k]} & relevant
            for source in source_names
        }
        union = set().union(*per_source.values()) if per_source else set()
        union_hits += len(union)
        for source, hits in per_source.items():
            source_hits[source] += len(hits)
            others: set[int] = set()
            for other, other_hits in per_source.items():
                if other != source:
                    others |= other_hits
            exclusive_hits[source] += len(hits - others)
    contribution = {}
    for source in source_names:
        contribution[source] = {
            "relevant_hits_at_50": source_hits[source],
            "exclusive_relevant_hits_at_50": exclusive_hits[source],
            "hit_share_at_50": (float(source_hits[source] / union_hits) if union_hits else 0.0),
            "exclusive_hit_share_at_50": (
                float(exclusive_hits[source] / union_hits) if union_hits else 0.0
            ),
        }

    timings: dict[str, dict[str, float]] = {}
    for source in source_names:
        values = [
            float(record.timings_ms[source]) for record in records if source in record.timings_ms
        ]
        if values:
            arr = np.asarray(values, dtype=np.float64)
            timings[source] = {
                "mean_ms": float(arr.mean()),
                "p95_ms": float(np.quantile(arr, 0.95)),
            }

    bootstrap_seeds = (7, 13, 42, 101, 2026)
    confidence: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for source in source_names:
        confidence[source] = {}
        for k in ks:
            confidence[source][str(k)] = {
                f"seed_{seed}": _ratio_bootstrap_ci(
                    micro_hits[source][k],
                    micro_totals[source][k],
                    n_resamples=500,
                    seed=seed,
                )
                for seed in bootstrap_seeds
            }

    return {
        "users": len(records),
        "catalog_size": n_items,
        "total_relevant_items": total_relevant,
        "k_values": list(ks),
        "activity_median_history": median_len,
        "sources": source_metrics,
        "source_overlap": overlap,
        "source_contribution_at_50": contribution,
        "source_timings": timings,
        "bootstrap_seeds": list(bootstrap_seeds),
        "confidence_intervals": confidence,
    }
