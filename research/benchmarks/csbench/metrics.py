"""Ranking, calibration and recommendation-experience metrics for research runs.

Conventions used across the real-data benchmark family:

* Binary relevance: 1.0 for an item in the held-out truth set, otherwise 0.0.
* NDCG@K uses the full ground-truth ideal: every held-out relevant item counts
  toward IDCG, even when it is outside the ranked candidate list. This matches
  ``causal_stream.recommendation.ndcg_at_k_from_truth`` and prevents the
  slate-only IDCG defect found in the older synthetic artifacts.
* Ties are broken by the caller's deterministic ordering; models must sort by
  ``(-score, item_index)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = [
    "auc_score",
    "average_precision_at_k",
    "brier_score",
    "catalog_coverage",
    "expected_calibration_error",
    "hit_rate_at_k",
    "intra_list_diversity",
    "log_loss",
    "long_tail_exposure",
    "mean",
    "mrr_at_k",
    "ndcg_at_k_from_truth",
    "precision_at_k",
    "recall_at_k",
    "spearman_or_popularity_percentile",
]


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def ndcg_at_k_from_truth(
    ranked_labels: Sequence[float],
    all_truth_values: Sequence[float],
    k: int = 10,
) -> float:
    """NDCG@K with IDCG computed from all ground-truth relevant items.

    ``ranked_labels`` contains binary or graded relevance for the ranked slate
    (only the first ``k`` positions are used). ``all_truth_values`` contains the
    relevance of every held-out relevant item, including items that no model
    retrieved. Binary truth is the common case; graded truth is supported.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    slate = [float(v) for v in list(ranked_labels)[:k]]
    truth = [float(v) for v in all_truth_values if float(v) > 0.0]
    if not truth or not any(v > 0.0 for v in slate):
        return 0.0
    dcg = sum(v / math.log2(position + 2.0) for position, v in enumerate(slate) if v > 0.0)
    ideal = sorted(truth, reverse=True)[:k]
    idcg = sum(v / math.log2(position + 2.0) for position, v in enumerate(ideal) if v > 0.0)
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def recall_at_k(relevant_in_slate: int, total_relevant: int, k: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    return float(relevant_in_slate / total_relevant)


def precision_at_k(relevant_in_slate: int, k: int) -> float:
    if k <= 0:
        return 0.0
    return float(relevant_in_slate / k)


def hit_rate_at_k(ranked_labels: Sequence[float], k: int = 10) -> float:
    return 1.0 if any(float(v) > 0.0 for v in list(ranked_labels)[:k]) else 0.0


def mrr_at_k(ranked_labels: Sequence[float], k: int = 10) -> float:
    for position, value in enumerate(list(ranked_labels)[:k], start=1):
        if float(value) > 0.0:
            return 1.0 / position
    return 0.0


def average_precision_at_k(
    ranked_labels: Sequence[float], k: int = 10, total_relevant: int | None = None
) -> float:
    labels = [float(v) for v in list(ranked_labels)[:k]]
    hits = 0
    precision_sum = 0.0
    for position, value in enumerate(labels, start=1):
        if value > 0.0:
            hits += 1
            precision_sum += hits / position
    if total_relevant is None:
        total_relevant = sum(1 for v in labels if v > 0.0)
    if total_relevant <= 0 or hits == 0:
        return 0.0
    return float(precision_sum / total_relevant)


def auc_score(labels: Sequence[float], scores: Sequence[float]) -> float | None:
    """Mann-Whitney AUC with average ranks for ties; None when one class is absent."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s):
        raise ValueError("labels and scores must have the same length")
    positives = int(np.sum(y > 0.0))
    negatives = int(len(y) - positives)
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    position = 0
    while position < len(s):
        end = position + 1
        while end < len(s) and sorted_scores[end] == sorted_scores[position]:
            end += 1
        average_rank = (position + 1 + end) / 2.0
        ranks[order[position:end]] = average_rank
        position = end
    positive_rank_sum = float(np.sum(ranks[y > 0.0]))
    statistic = positive_rank_sum - positives * (positives + 1) / 2.0
    return float(statistic / (positives * negatives))


def log_loss(labels: Sequence[float], probabilities: Sequence[float], eps: float = 1e-12) -> float:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(probabilities, dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    if len(y) == 0:
        return 0.0
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(labels: Sequence[float], probabilities: Sequence[float]) -> float:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(y) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    labels: Sequence[float], probabilities: Sequence[float], n_bins: int = 10
) -> float:
    """Equal-width expected calibration error over [0, 1]."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(probabilities, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(y) == 0 or len(y) != len(p):
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(y))
    error = 0.0
    for index in range(n_bins):
        if index == n_bins - 1:
            mask = (p >= edges[index]) & (p <= edges[index + 1])
        else:
            mask = (p >= edges[index]) & (p < edges[index + 1])
        count = int(np.sum(mask))
        if count == 0:
            continue
        confidence = float(np.mean(p[mask]))
        accuracy = float(np.mean(y[mask]))
        error += (count / total) * abs(confidence - accuracy)
    return float(error)


def catalog_coverage(recommended_unions: set[int], catalog_size: int) -> float:
    if catalog_size <= 0:
        return 0.0
    return float(len(recommended_unions) / catalog_size)


def long_tail_exposure(
    slates: Sequence[Sequence[int]], long_tail_items: set[int]
) -> float:
    """Average fraction of slate positions occupied by long-tail items."""
    if not slates:
        return 0.0
    fractions = [
        sum(1 for item in slate if item in long_tail_items) / max(1, len(slate))
        for slate in slates
    ]
    return float(np.mean(fractions))


def intra_list_diversity(
    slates: Sequence[Sequence[int]], embeddings: dict[int, np.ndarray]
) -> float:
    """Average pairwise cosine distance inside each slate."""
    scores: list[float] = []
    for slate in slates:
        vectors = [embeddings[item] for item in slate if item in embeddings]
        if len(vectors) < 2:
            scores.append(0.0)
            continue
        matrix = np.asarray(vectors, dtype=np.float64)
        norms = np.maximum(1e-12, np.linalg.norm(matrix, axis=1, keepdims=True))
        normalized = matrix / norms
        similarity = normalized @ normalized.T
        upper = similarity[np.triu_indices(len(vectors), k=1)]
        scores.append(float(1.0 - np.mean(upper)))
    return float(np.mean(scores)) if scores else 0.0


def spearman_or_popularity_percentile(
    recommended: Sequence[int], popularity_rank_percentile: dict[int, float]
) -> float:
    """Mean popularity percentile (0 = least popular, 1 = most popular)."""
    values = [popularity_rank_percentile[item] for item in recommended if item in popularity_rank_percentile]
    return float(np.mean(values)) if values else 0.0
