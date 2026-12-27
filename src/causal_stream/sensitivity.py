"""Sensitivity and sanity diagnostics for off-policy and causal estimates.

The helpers in this module are diagnostic screens. They quantify how much a
weighted estimate depends on importance weights, clipping and weight
perturbations, and they provide deterministic placebo and random-policy checks.
They do not identify causal effects and do not replace a randomized experiment or
a defended identification strategy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "confounding_sensitivity_bounds",
    "placebo_treatment_check",
    "propensity_clipping_sweep",
    "random_policy_check",
    "weight_diagnostics",
]


def _as_vector(name: str, values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate a non-empty, finite 1-D numeric vector."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 1-D vector") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D vector")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_scalar(name: str, value: float) -> float:
    """Validate a finite numeric scalar (rejecting booleans and strings)."""
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _as_weights(name: str, weights: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate a non-empty, finite, non-negative 1-D importance-weight vector."""
    array = _as_vector(name, weights)
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def _weight_stats(weights: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return sum, ESS, ESS fraction, max share and top-5 share for weights."""
    n = int(weights.size)
    total = float(np.sum(weights))
    if total <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    squared = float(np.sum(weights * weights))
    ess = float((total * total) / squared) if squared > 0.0 else 0.0
    ordered = np.sort(weights)[::-1]
    top_5 = float(np.sum(ordered[:5]))
    return (
        total,
        ess,
        ess / n,
        float(ordered[0] / total),
        float(top_5 / total),
    )


def weight_diagnostics(
    weights: Sequence[float] | np.ndarray,
    *,
    support_floor: float = 0.05,
) -> dict[str, Any]:
    """Summarize importance-weight magnitude, concentration and overlap.

    ``weights`` are treated as non-negative importance weights. ``overlap_fraction``
    is the fraction of entries with raw weight at least ``support_floor``; it is a
    threshold-count diagnostic for weights, not a propensity-overlap fraction.
    ``ess`` is Kish's effective sample size ``(sum w)^2 / sum(w^2)`` and
    ``ess_fraction`` is ``ess / n``. All-zero weights return zero diagnostics.
    """
    floor = _as_scalar("support_floor", support_floor)
    if floor < 0.0:
        raise ValueError("support_floor must be finite and non-negative")
    array = _as_weights("weights", weights)
    total, ess, ess_fraction, max_share, top_5_share = _weight_stats(array)
    return {
        "n": int(array.size),
        "sum_weight": round(total, 6),
        "ess": round(ess, 6),
        "ess_fraction": round(ess_fraction, 6),
        "max_weight_share": round(max_share, 6),
        "top_5_weight_share": round(top_5_share, 6),
        "overlap_fraction": round(float(np.mean(array >= floor)), 6),
        "support_floor": floor,
    }


def propensity_clipping_sweep(
    weights: Sequence[float] | np.ndarray,
    rewards: Sequence[float] | np.ndarray,
    *,
    caps: Sequence[float | None] = (5.0, 10.0, 20.0, 50.0, None),
) -> list[dict[str, Any]]:
    """Evaluate IPS and SNIPS under absolute importance-weight caps.

    For each cap, weights are clipped to ``[0, cap]`` (``None`` means no cap).
    The output records the cap, IPS estimate ``mean(w * y)``, self-normalized
    SNIPS estimate ``sum(w * y) / sum(w)`` (0 when all clipped weights are zero),
    Kish ESS, ESS fraction, maximum weight share and the fraction of raw rows
    clipped. This is a finite-sample sensitivity sweep, not a confidence set.
    """
    weight_array = _as_weights("weights", weights)
    reward_array = _as_vector("rewards", rewards)
    if weight_array.shape != reward_array.shape:
        raise ValueError("weights and rewards must have the same shape")
    if isinstance(caps, (str, bytes)):
        raise ValueError("caps must be a sequence of positive numbers or None")
    try:
        cap_values = list(caps)
    except TypeError as exc:
        raise ValueError("caps must be a sequence of positive numbers or None") from exc
    if not cap_values:
        raise ValueError("caps must contain at least one entry")

    output: list[dict[str, Any]] = []
    for cap in cap_values:
        if cap is None:
            clipped = weight_array.copy()
            cap_out: float | None = None
            clipped_fraction = 0.0
        else:
            cap_value = _as_scalar("cap", cap)
            if cap_value <= 0.0:
                raise ValueError("each cap must be a finite positive number or None")
            clipped = np.minimum(weight_array, cap_value)
            cap_out = cap_value
            clipped_fraction = float(np.mean(weight_array > cap_value))
        total, ess, ess_fraction, max_share, _top_5 = _weight_stats(clipped)
        ips = float(np.mean(clipped * reward_array))
        snips = float(np.sum(clipped * reward_array) / total) if total > 0.0 else 0.0
        output.append(
            {
                "cap": cap_out,
                "ips": round(ips, 6),
                "snips": round(snips, 6),
                "ess": round(ess, 6),
                "ess_fraction": round(ess_fraction, 6),
                "max_weight_share": round(max_share, 6),
                "clipped_fraction": round(clipped_fraction, 6),
            }
        )
    return output


def confounding_sensitivity_bounds(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    gamma: float,
) -> dict[str, Any]:
    """Compute weight-perturbation bounds for a weighted mean.

    Each weight is allowed to vary independently in ``[w_i, gamma * w_i]`` for
    ``gamma >= 1``. The exact minimum and maximum of the weighted mean over this
    box are computed by checking every sorted prefix split: the minimum scales
    the smallest ``values`` by ``gamma`` and the maximum scales the largest
    values by ``gamma``. At ``gamma == 1`` all three values equal the observed
    weighted mean. This is a nonparametric weight-perturbation sensitivity bound,
    not a causal identification result or a confidence interval.
    """
    g = _as_scalar("gamma", gamma)
    if g < 1.0:
        raise ValueError("gamma must be finite and at least 1")
    value_array = _as_vector("values", values)
    weight_array = _as_weights("weights", weights)
    if value_array.shape != weight_array.shape:
        raise ValueError("values and weights must have the same shape")
    total = float(np.sum(weight_array))
    if total <= 0.0:
        raise ValueError("weights must sum to a positive value")
    estimate = float(np.sum(weight_array * value_array) / total)

    order = np.argsort(value_array, kind="stable")
    sorted_values = value_array[order]
    sorted_weights = weight_array[order]
    prefix_weight = np.concatenate(([0.0], np.cumsum(sorted_weights)))
    prefix_value = np.concatenate(([0.0], np.cumsum(sorted_weights * sorted_values)))
    total_value = float(prefix_value[-1])

    lower = estimate
    upper = estimate
    for split in range(len(sorted_values) + 1):
        low_weight = float(prefix_weight[split])
        low_value = float(prefix_value[split])
        high_weight = total - low_weight
        high_value = total_value - low_value
        below = (g * low_value + high_value) / (g * low_weight + high_weight)
        above = (low_value + g * high_value) / (low_weight + g * high_weight)
        lower = min(lower, float(below))
        upper = max(upper, float(above))

    return {
        "estimate": round(estimate, 6),
        "lower": round(lower, 6),
        "upper": round(upper, 6),
        "gamma": g,
        "half_width": round((upper - lower) / 2.0, 6),
        "note": (
            "Nonparametric weight-perturbation bound over w_i in [w_i, gamma*w_i]; "
            "not a causal identification result or confidence interval."
        ),
    }


def _weighted_arm_difference(
    treatment: np.ndarray, outcomes: np.ndarray, weights: np.ndarray
) -> float | None:
    """Return weighted treated-minus-control mean, or None for an empty weighted arm."""
    treated_w = float(np.sum(weights * treatment))
    control_w = float(np.sum(weights * (1.0 - treatment)))
    if treated_w <= 0.0 or control_w <= 0.0:
        return None
    treated_mean = float(np.sum(weights * treatment * outcomes) / treated_w)
    control_mean = float(np.sum(weights * (1.0 - treatment) * outcomes) / control_w)
    return treated_mean - control_mean


def placebo_treatment_check(
    treatment: Sequence[int] | Sequence[float] | np.ndarray,
    outcomes: Sequence[float] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    permutations: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run a deterministic permutation placebo check for a binary treatment.

    The observed statistic is the weighted treated-minus-control mean difference.
    Treatment labels are permuted ``permutations`` times with a seeded generator,
    and the two-sided permutation p-value uses ``+1`` smoothing. ``placebo_passed``
    means ``p_value > alpha`` (no significant placebo effect detected). A pass is
    not proof of unconfoundedness.
    """
    treatment_array = _as_vector("treatment", treatment)
    outcome_array = _as_vector("outcomes", outcomes)
    if treatment_array.shape != outcome_array.shape:
        raise ValueError("treatment and outcomes must have the same shape")
    if not np.all((treatment_array == 0.0) | (treatment_array == 1.0)):
        raise ValueError("treatment must contain only binary 0/1 values")
    if np.all(treatment_array == 0.0) or np.all(treatment_array == 1.0):
        raise ValueError("treatment must contain both treated and control rows")
    weight_array = (
        np.ones(treatment_array.size, dtype=np.float64)
        if weights is None
        else _as_weights("weights", weights)
    )
    if weight_array.shape != treatment_array.shape:
        raise ValueError("weights must have the same shape as treatment")
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 1:
        raise ValueError("permutations must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(alpha, bool):
        raise ValueError("alpha must be finite in (0, 1)")
    try:
        alpha_check = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be finite in (0, 1)") from exc
    if not np.isfinite(alpha_check) or not 0.0 < alpha_check < 1.0:
        raise ValueError("alpha must be finite in (0, 1)")

    observed = _weighted_arm_difference(treatment_array, outcome_array, weight_array)
    if observed is None:
        raise ValueError("both treatment arms must have positive total weight")

    rng = np.random.default_rng(seed)
    permuted: list[float] = []
    for _ in range(permutations):
        permutation = rng.permutation(treatment_array.size)
        statistic = _weighted_arm_difference(
            treatment_array[permutation], outcome_array, weight_array
        )
        if statistic is not None:
            permuted.append(float(statistic))
    if permuted:
        perm_array = np.asarray(permuted, dtype=np.float64)
        perm_mean = float(np.mean(perm_array))
        perm_std = float(np.std(perm_array))
        extreme = int(np.sum(np.abs(perm_array) >= abs(observed) - 1e-12))
        p_value = (1.0 + extreme) / (1.0 + len(permuted))
    else:
        perm_mean = 0.0
        perm_std = 0.0
        p_value = 1.0

    alpha_value = float(alpha)
    return {
        "observed_difference": round(observed, 6),
        "permuted_mean": round(perm_mean, 6),
        "permuted_std": round(perm_std, 6),
        "p_value": round(p_value, 6),
        "placebo_passed": bool(p_value > alpha_value),
        "alpha": alpha_value,
        "n_permutations": int(permutations),
    }


def random_policy_check(
    target_value: float,
    random_value: float,
    *,
    target_ci: tuple[float, float] | Sequence[float] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Sanity-check a target policy value against a random-policy baseline.

    ``passed`` requires ``target_value > random_value`` and, when a caller-supplied
    interval ``target_ci`` is provided, its lower bound must be strictly above
    ``random_value``. The interval is not recomputed here. This is a heuristic
    sanity check, not an identification result or a substitute for a randomized
    comparison.
    """
    target = _as_scalar("target_value", target_value)
    baseline = _as_scalar("random_value", random_value)
    alpha_check = _as_scalar("alpha", alpha)
    if not 0.0 < alpha_check < 1.0:
        raise ValueError("alpha must be finite in (0, 1)")
    ci_lower: float | None = None
    ci_upper: float | None = None
    ci_excludes_random: bool | None = None
    if target_ci is not None:
        if isinstance(target_ci, (str, bytes)):
            raise ValueError("target_ci must have exactly two entries")
        try:
            ci_values = list(target_ci)
        except TypeError as exc:
            raise ValueError("target_ci must have exactly two entries") from exc
        if len(ci_values) != 2:
            raise ValueError("target_ci must have exactly two entries")
        lower = _as_vector("target_ci", ci_values)
        ci_lower = float(lower[0])
        ci_upper = float(lower[1])
        if ci_lower > ci_upper:
            raise ValueError("target_ci lower bound must not exceed upper bound")
        ci_excludes_random = bool(ci_lower > float(random_value))

    beats_random = bool(target > baseline)
    passed = bool(beats_random and (ci_excludes_random is not False))
    result: dict[str, Any] = {
        "target_value": round(target, 6),
        "random_value": round(baseline, 6),
        "delta": round(target - baseline, 6),
        "target_beats_random": beats_random,
        "ci_excludes_random": ci_excludes_random,
        "passed": passed,
        "alpha": alpha_check,
        "note": (
            "Heuristic comparison against a random-policy baseline only; "
            "the caller-supplied interval is not recomputed and this is not identification."
        ),
    }
    if ci_lower is not None and ci_upper is not None:
        result["target_ci"] = [round(ci_lower, 6), round(ci_upper, 6)]
    return result
