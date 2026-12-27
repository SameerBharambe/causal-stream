"""Clustered, paired and seed-aware statistical resampling for benchmark results.

The canonical synthetic protocol pooled 300 user-seed rows as independent and
ignored seed clustering. The helpers here provide three explicit procedures:

* ``cluster_bootstrap_paired``: paired difference with a cluster bootstrap. Use
  ``clusters=user_ids`` for user-level conclusions, ``clusters=session_ids`` for
  session-grouped data, and ``clusters=day`` for temporal blocks.
* ``temporal_block_bootstrap``: ratio/mean estimate over rows that are grouped
  into ordered temporal blocks (for example one block per day in a log).
* ``hierarchical_seed_bootstrap``: two-level resampling of seeds and then users
  within each selected seed. It is the appropriate uncertainty summary when the
  same protocol is repeated on several seeds or datasets and users are nested
  inside those replicates. With few seeds the between-seed variance is itself
  poorly estimated; callers must report the number of seeds.

All functions are deterministic given a seed, return plain JSON-compatible
dictionaries, and never claim significance from a point estimate alone.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "cluster_bootstrap_paired",
    "hierarchical_seed_bootstrap",
    "holm_bonferroni",
    "temporal_block_bootstrap",
]


def _as_float_vector(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_hashable_ids(clusters: Sequence[Hashable] | None, n: int) -> np.ndarray:
    if clusters is None:
        return np.arange(n, dtype=np.int64)
    raw = list(clusters)
    if len(raw) != n:
        raise ValueError("clusters length must match the number of rows")
    mapping: dict[Hashable, int] = {}
    encoded = np.empty(n, dtype=np.int64)
    for index, value in enumerate(raw):
        if value not in mapping:
            mapping[value] = len(mapping)
        encoded[index] = mapping[value]
    return encoded


def _interval(means: np.ndarray, confidence: float) -> tuple[float, float]:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


def _two_sided_p(means: np.ndarray) -> float:
    # Add-one smoothed bootstrap tail probability. The minimum attainable value
    # is 1/(B+1); never report p=0.
    b = len(means)
    below = (np.sum(means <= 0.0) + 1.0) / (b + 1.0)
    above = (np.sum(means >= 0.0) + 1.0) / (b + 1.0)
    return float(min(1.0, 2.0 * min(below, above)))


def cluster_bootstrap_paired(
    differences: Sequence[float],
    clusters: Sequence[Hashable] | None = None,
    *,
    n_resamples: int = 2000,
    seed: int = 20261224,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Paired mean difference with a cluster bootstrap confidence interval.

    Each cluster contributes its summed difference and row count; clusters are
    resampled with replacement, and the statistic is the ratio of resampled sums
    to resampled counts. This preserves within-cluster correlation. For one row
    per user, pass ``clusters=None`` (every row is its own cluster) or the user
    identifiers.
    """
    diffs = _as_float_vector(differences, "differences")
    if len(diffs) < 2:
        raise ValueError("at least two paired differences are required")
    if n_resamples < 2:
        raise ValueError("n_resamples must be >= 2")
    encoded = _as_hashable_ids(clusters, len(diffs))
    n_clusters = int(encoded.max()) + 1
    cluster_sums = np.bincount(encoded, weights=diffs, minlength=n_clusters)
    cluster_counts = np.bincount(encoded, minlength=n_clusters).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    means = cluster_sums[draws].sum(axis=1) / cluster_counts[draws].sum(axis=1)
    low, high = _interval(means, confidence)
    std = float(np.std(diffs, ddof=1))
    standardized = float(np.mean(diffs) / std) if std > 0 else 0.0
    return {
        "delta": float(np.mean(diffs)),
        "ci_low": low,
        "ci_high": high,
        "confidence": float(confidence),
        "rows": int(len(diffs)),
        "clusters": int(n_clusters),
        "resamples": int(n_resamples),
        "seed": int(seed),
        "p_value_two_sided": _two_sided_p(means),
        "effect_size_cohen_dz": standardized,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


def temporal_block_bootstrap(
    values: Sequence[float],
    blocks: Sequence[Hashable],
    *,
    n_resamples: int = 2000,
    seed: int = 20261224,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Mean estimate with a bootstrap that resamples temporal blocks.

    Rows inside a block (for example a day or a session) are assumed dependent
    and are kept together; blocks are assumed exchangeable for this summary.
    """
    if len(values) != len(blocks):
        raise ValueError("values and blocks must have the same length")
    return cluster_bootstrap_paired(
        values,
        blocks,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def hierarchical_seed_bootstrap(
    values_by_seed: Mapping[int, Sequence[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 20261224,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Two-level bootstrap for repeated seeds with users nested in each seed.

    One draw resamples ``S`` seeds with replacement from the ``S`` observed
    seeds, then resamples users with replacement inside each selected seed, and
    averages all selected user values. This yields an interval that includes
    between-seed variation. Variance components are reported separately.

    Note: with S <= 3 the between-seed variance estimate is fragile. The result
    records the number of seeds and a warning string so reports can disclose it.
    """
    if not values_by_seed:
        raise ValueError("values_by_seed must not be empty")
    if n_resamples < 2:
        raise ValueError("n_resamples must be >= 2")
    seeds = sorted(values_by_seed)
    arrays = [_as_float_vector(values_by_seed[s], f"seed {s}") for s in seeds]
    if any(len(a) == 0 for a in arrays):
        raise ValueError("each seed must contain at least one value")
    rng = np.random.default_rng(seed)
    n_seeds = len(seeds)
    seed_means = np.asarray([float(np.mean(a)) for a in arrays], dtype=np.float64)
    within_vars = np.asarray(
        [float(np.var(a, ddof=1)) if len(a) > 1 else 0.0 for a in arrays],
        dtype=np.float64,
    )
    between_var = float(np.var(seed_means, ddof=1)) if n_seeds > 1 else 0.0
    within_var = float(np.mean(within_vars))
    total_var = between_var + within_var
    icc = float(between_var / total_var) if total_var > 0 else 0.0

    # Pre-generate user bootstrap indices for every seed so that seed selection
    # and user resampling stay vectorized and deterministic.
    seed_draws = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))
    means = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        total = 0.0
        for selected in seed_draws[b]:
            arr = arrays[int(selected)]
            idx = rng.integers(0, len(arr), size=len(arr))
            total += float(np.mean(arr[idx]))
        means[b] = total / n_seeds
    low, high = _interval(means, confidence)
    warning = None
    if n_seeds < 5:
        warning = (
            f"only {n_seeds} seeds; between-seed variance and seed-level inference "
            "are fragile and must be reported as exploratory"
        )
    return {
        "delta": float(np.mean(seed_means)),
        "ci_low": low,
        "ci_high": high,
        "confidence": float(confidence),
        "seeds": int(n_seeds),
        "seed_ids": [int(s) for s in seeds],
        "seed_means": {str(int(s)): float(m) for s, m in zip(seeds, seed_means, strict=True)},
        "users_per_seed_min": int(min(len(a) for a in arrays)),
        "users_per_seed_max": int(max(len(a) for a in arrays)),
        "between_seed_variance": between_var,
        "within_seed_variance_mean": within_var,
        "icc_seed": icc,
        "resamples": int(n_resamples),
        "seed": int(seed),
        "p_value_two_sided": _two_sided_p(means),
        "excludes_zero": bool(low > 0.0 or high < 0.0),
        "warning": warning,
        "unit_of_resampling": "seed, then user within seed (two-level bootstrap)",
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    raw = [float(p) for p in p_values]
    m = len(raw)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: raw[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * raw[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def paired_summary(
    candidate: Mapping[Hashable, float],
    baseline: Mapping[Hashable, float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261224,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Convenience wrapper for aligned per-user metric dictionaries."""
    keys = sorted(set(candidate) & set(baseline))
    if not keys:
        raise ValueError("candidate and baseline share no evaluation units")
    diffs = [float(candidate[k]) - float(baseline[k]) for k in keys]
    return cluster_bootstrap_paired(
        diffs,
        keys,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def group_metric_means(
    rows: Sequence[tuple[Hashable, float]],
) -> dict[Hashable, list[float]]:
    """Group scalar values by a hashable key (useful for temporal blocks)."""
    grouped: dict[Hashable, list[float]] = defaultdict(list)
    for key, value in rows:
        grouped[key].append(float(value))
    return dict(grouped)
