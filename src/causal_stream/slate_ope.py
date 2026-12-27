"""Slate-level off-policy estimators for ordered rankings with logged propensities.

This module implements the three slate estimators requested by the gap analysis:

* **IIPS** (Independent Inverse Propensity Scoring; Li et al., KDD 2018 and
  McInerney et al., KDD 2020): assumes slot rewards are independent of other
  positions given the position/action, and weights each slot reward by the ratio of
  target to behavior item-position marginal propensities.
* **RIPS** (Reward Interaction Inverse Propensity Scoring; McInerney et al., KDD
  2020): assumes a cascade interaction model and weights each slot reward by the
  ratio of target to behavior cumulative prefix propensities.
* **Cascade-DR** (Kiyohara et al., WSDM 2022; reference implementation in Open
  Bandit Pipeline): adds a direct-method control variate to the cascade prefix
  weighting. The caller supplies ``q_hat_observed`` (the model prediction for the
  logged action at each slot) and ``expected_q_hat_target`` (the expected model
  prediction under the target action distribution at that position).

The formulas follow the estimator definitions in Open Bandit Pipeline's
``obp/ope/estimators_slate.py`` and the cited papers. The implementation here is
independent and uses plain NumPy arrays. These estimators are only as valid as the
supplied behavior/target propensities and the assumed click/reward model. They do
not fit a reward model, infer propensities, or manufacture missing inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["evaluate_slate_ope"]


def _validate_slates(slates: Sequence[Sequence[int]]) -> tuple[np.ndarray, int, int]:
    """Validate a rectangular slate list and return it as an integer matrix."""
    try:
        raw_rows = list(slates)
    except TypeError as exc:
        raise ValueError("slates must be a sequence of action sequences") from exc
    if not raw_rows:
        raise ValueError("slate OPE requires at least one logged slate")
    rows: list[list[int]] = []
    length: int | None = None
    for row_idx, raw_row in enumerate(raw_rows):
        if isinstance(raw_row, (str, bytes)) or not isinstance(raw_row, Sequence):
            raise ValueError(f"slate {row_idx} must be a sequence of integer action ids")
        row = list(raw_row)
        if not row:
            raise ValueError(f"slate {row_idx} must contain at least one action")
        if length is None:
            length = len(row)
        elif len(row) != length:
            raise ValueError("all logged slates must have the same length")
        actions: list[int] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError("slate action ids must be integers")
            actions.append(int(value))
        rows.append(actions)
    assert length is not None
    return np.asarray(rows, dtype=np.int64), len(rows), length


def _validate_matrix(
    name: str,
    value: Sequence[Sequence[float]] | np.ndarray | None,
    shape: tuple[int, int],
    *,
    probability: bool = False,
) -> np.ndarray | None:
    """Validate an optional finite matrix and optionally its probability bounds."""
    if value is None:
        return None
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric matrix") from exc
    if matrix.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    if probability and (np.any(matrix <= 0.0) or np.any(matrix > 1.0 + 1e-12)):
        raise ValueError(f"{name} must contain propensities in (0, 1]")
    return matrix


def _clip_weights(
    weights: np.ndarray, clip_min: float, clip_max: float | None
) -> tuple[np.ndarray, bool]:
    """Apply optional weight clipping and report whether any entry changed."""
    upper = np.inf if clip_max is None else clip_max
    clipped = np.clip(weights, clip_min, upper)
    changed = bool(np.any(clipped != weights))
    return clipped, changed


def _ess(weights: np.ndarray) -> float:
    """Return Kish effective sample size for importance weights; zero if degenerate."""
    flat = np.asarray(weights, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return 0.0
    denominator = float(np.sum(flat * flat))
    if denominator <= 0.0 or not np.isfinite(denominator):
        return 0.0
    total = float(np.sum(flat))
    return float((total * total) / denominator)


def _top_contributions(slate_contributions: np.ndarray, limit: int = 5) -> list[dict[str, Any]]:
    """Return the largest absolute per-slate contributions with absolute shares."""
    contributions = np.asarray(slate_contributions, dtype=np.float64).reshape(-1)
    total_abs = float(np.sum(np.abs(contributions)))
    order = sorted(range(len(contributions)), key=lambda i: (-abs(contributions[i]), i))
    rows: list[dict[str, Any]] = []
    for idx in order[:limit]:
        value = float(contributions[idx])
        share = abs(value) / total_abs if total_abs > 0.0 else 0.0
        rows.append(
            {
                "slate_index": int(idx),
                "contribution": round(value, 8),
                "abs_share": round(float(share), 8),
            }
        )
    return rows


def evaluate_slate_ope(
    slates: Sequence[Sequence[int]],
    rewards: Sequence[Sequence[float]],
    *,
    pscore_item_position: Sequence[Sequence[float]] | np.ndarray | None = None,
    target_pscore_item_position: Sequence[Sequence[float]] | np.ndarray | None = None,
    pscore_cascade: Sequence[Sequence[float]] | np.ndarray | None = None,
    target_pscore_cascade: Sequence[Sequence[float]] | np.ndarray | None = None,
    q_hat_observed: Sequence[Sequence[float]] | np.ndarray | None = None,
    expected_q_hat_target: Sequence[Sequence[float]] | np.ndarray | None = None,
    clip_min: float = 0.0,
    clip_max: float | None = None,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
    overlap_floor: float = 0.05,
    ess_fraction_min: float = 0.1,
    strict_overlap: bool = False,
) -> dict[str, Any]:
    """Evaluate slate-level IIPS, RIPS and Cascade-DR with paired slate bootstrap.

    Shapes are ``n_slates x slate_length``. Every estimator runs only when its complete
    input set is supplied:

    * ``iips`` requires both ``pscore_item_position`` and
      ``target_pscore_item_position`` (marginal behavior/target propensities for the
      logged item at each position). It assumes slot rewards are independent of other
      slots given the item and position.
    * ``rips`` requires both ``pscore_cascade`` and ``target_pscore_cascade``
      (cumulative prefix propensities for the logged prefix). It assumes a cascade
      reward-interaction model.
    * ``cascade_dr`` requires the cascade arrays plus ``q_hat_observed`` and
      ``expected_q_hat_target``. It uses the shifted prefix ratio and a caller-supplied
      direct-method control variate.

    ``q_hat_observed[i, l]`` is the reward model prediction for the logged action at
    slot ``l``; ``expected_q_hat_target[i, l]`` is the model prediction averaged over
    the target action distribution at slot ``l`` given the logged prefix. Supplying
    both is required for Cascade-DR; missing pairs fail closed instead of being
    replaced with zeros.

    Importance weights may be bounded with ``clip_min`` (default 0, no lower shift)
    and ``clip_max`` (default ``None``, no upper bound). Any clipping changes the
    estimand and is flagged in ``warnings`` and per-estimator ``weights_clipped``.

    Bootstrap resamples whole slates so within-slate dependence is preserved and uses
    the same resampled slates for every estimator (paired draws). Confidence intervals
    are percentile intervals. ESS is Kish's effective sample size computed on the
    flattened clipped weight matrix: ``(sum w)^2 / sum(w^2)``; ``ess_fraction`` divides
    it by the number of logged slots. These diagnostics and intervals are conditional
    on the supplied propensities and click/reward model and are not proof of unbiased
    real-world policy value.

    ``overlap_floor`` and ``ess_fraction_min`` control overlap/ESS warnings. An
    estimator with ``ess_fraction < ess_fraction_min`` or a behavior propensity matrix
    with no logged entry at/above ``overlap_floor`` gives ``overlap_diagnostics.status
    == "fail"``; ``strict_overlap=True`` turns that status into a :class:`ValueError`.
    """
    slates_array, n_slates, slate_length = _validate_slates(slates)
    del slates_array  # validated for shape/type; formulas only need the reward matrix
    shape = (n_slates, slate_length)
    rewards_array = _validate_matrix("rewards", rewards, shape)
    if rewards_array is None:  # pragma: no cover - defensive; rewards is required
        raise ValueError("rewards is required")

    item_behavior = _validate_matrix(
        "pscore_item_position", pscore_item_position, shape, probability=True
    )
    item_target = _validate_matrix(
        "target_pscore_item_position", target_pscore_item_position, shape, probability=True
    )
    cascade_behavior = _validate_matrix("pscore_cascade", pscore_cascade, shape, probability=True)
    cascade_target = _validate_matrix(
        "target_pscore_cascade", target_pscore_cascade, shape, probability=True
    )
    q_observed = _validate_matrix("q_hat_observed", q_hat_observed, shape)
    q_expected = _validate_matrix("expected_q_hat_target", expected_q_hat_target, shape)

    if (item_behavior is None) != (item_target is None):
        raise ValueError("iips requires both pscore_item_position and target_pscore_item_position")
    if (cascade_behavior is None) != (cascade_target is None):
        raise ValueError(
            "rips and cascade_dr require both pscore_cascade and target_pscore_cascade"
        )
    if (q_observed is None) != (q_expected is None):
        raise ValueError("cascade_dr requires both q_hat_observed and expected_q_hat_target")
    if q_observed is not None and cascade_behavior is None:
        raise ValueError("cascade_dr requires pscore_cascade and target_pscore_cascade")
    if item_behavior is None and cascade_behavior is None:
        raise ValueError(
            "no slate estimator inputs supplied; provide item-position and/or cascade propensities"
        )

    if not np.isfinite(clip_min) or clip_min < 0.0:
        raise ValueError("clip_min must be finite and non-negative")
    if clip_max is not None and (not np.isfinite(clip_max) or clip_max <= 0.0):
        raise ValueError("clip_max must be finite and positive when provided")
    if clip_max is not None and clip_min > clip_max:
        raise ValueError("clip_min must be <= clip_max")
    if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer >= 2")
    if not np.isfinite(confidence) or not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be finite in (0, 1)")
    if not np.isfinite(overlap_floor) or not 0.0 < float(overlap_floor) <= 1.0:
        raise ValueError("overlap_floor must be finite in (0, 1]")
    if not np.isfinite(ess_fraction_min) or not 0.0 <= float(ess_fraction_min) <= 1.0:
        raise ValueError("ess_fraction_min must be finite in [0, 1]")

    estimator_weights: dict[str, np.ndarray] = {}
    raw_weights: dict[str, np.ndarray] = {}
    contributions: dict[str, np.ndarray] = {}

    if item_behavior is not None and item_target is not None:
        raw_iips = item_target / item_behavior
        if not np.all(np.isfinite(raw_iips)):
            raise ValueError("iips importance weights must be finite")
        iips_w, iips_clipped = _clip_weights(raw_iips, float(clip_min), clip_max)
        raw_weights["iips"] = raw_iips
        estimator_weights["iips"] = iips_w
        with np.errstate(over="ignore", invalid="ignore"):
            contributions["iips"] = np.sum(iips_w * rewards_array, axis=1)
        clipped_flags = {"iips": iips_clipped}
    else:
        clipped_flags = {}

    if cascade_behavior is not None and cascade_target is not None:
        raw_cascade = cascade_target / cascade_behavior
        if not np.all(np.isfinite(raw_cascade)):
            raise ValueError("cascade importance weights must be finite")
        cascade_w, cascade_clipped = _clip_weights(raw_cascade, float(clip_min), clip_max)
        raw_weights["rips"] = raw_cascade
        estimator_weights["rips"] = cascade_w
        with np.errstate(over="ignore", invalid="ignore"):
            contributions["rips"] = np.sum(cascade_w * rewards_array, axis=1)
        clipped_flags["rips"] = cascade_clipped
        if q_observed is not None and q_expected is not None:
            shifted = np.roll(cascade_w, 1, axis=1)
            shifted[:, 0] = 1.0
            estimator_weights["cascade_dr"] = cascade_w
            raw_weights["cascade_dr"] = raw_cascade
            with np.errstate(over="ignore", invalid="ignore"):
                contributions["cascade_dr"] = np.sum(
                    cascade_w * (rewards_array - q_observed) + shifted * q_expected, axis=1
                )
            clipped_flags["cascade_dr"] = cascade_clipped

    available = [name for name in ("iips", "rips", "cascade_dr") if name in contributions]
    for name in available:
        if not np.all(np.isfinite(contributions[name])):
            raise ValueError(
                f"{name} slate contributions are not finite; rewards or weights overflowed"
            )
    contribution_matrix = np.column_stack([contributions[name] for name in available])
    point_values = contribution_matrix.mean(axis=0)

    rng = np.random.default_rng(int(seed))
    boot_values = np.empty((int(n_bootstrap), len(available)), dtype=np.float64)
    for boot_idx in range(int(n_bootstrap)):
        sampled = rng.integers(0, n_slates, size=n_slates)
        boot_values[boot_idx] = contribution_matrix[sampled].mean(axis=0)
    alpha = (1.0 - float(confidence)) / 2.0
    lower = np.quantile(boot_values, alpha, axis=0)
    upper = np.quantile(boot_values, 1.0 - alpha, axis=0)
    if int(n_bootstrap) > 1:
        stds = boot_values.std(axis=0, ddof=1)
    else:  # pragma: no cover - validated n_bootstrap >= 2
        stds = np.zeros(len(available), dtype=np.float64)
    if not all(
        np.all(np.isfinite(values)) for values in (point_values, boot_values, lower, upper, stds)
    ):
        raise ValueError("slate OPE outputs are not finite; inputs overflowed")

    total_slots = float(n_slates * slate_length)
    estimators: dict[str, dict[str, Any]] = {}
    for pos, name in enumerate(available):
        weights = estimator_weights[name]
        ess = _ess(weights)
        raw_max = float(np.max(raw_weights[name]))
        max_weight = float(np.max(weights))
        if name == "cascade_dr":
            # Cascade-DR uses a first-slot control weight fixed to 1.0.
            max_weight = max(max_weight, 1.0)
        estimators[name] = {
            "value": float(point_values[pos]),
            "std": float(stds[pos]),
            "ci_lower": float(lower[pos]),
            "ci_upper": float(upper[pos]),
            "ess": float(ess),
            "ess_fraction": float(ess / total_slots) if total_slots > 0.0 else 0.0,
            "max_weight": max_weight,
            "max_weight_raw": raw_max,
            "weights_clipped": bool(clipped_flags[name]),
            "top_slate_contributions": _top_contributions(contributions[name]),
        }

    warnings: list[str] = []
    if n_slates < 30:
        warnings.append("fewer than 30 logged slates; bootstrap intervals may be unstable")
    if int(n_bootstrap) < 100:
        warnings.append("fewer than 100 bootstrap resamples; intervals may be unstable")
    if any(info["weights_clipped"] for info in estimators.values()):
        warnings.append(
            "importance weights were clipped; this changes the estimand and can bias estimates"
        )
    if any(info["max_weight"] > 100.0 for info in estimators.values()):
        warnings.append(
            "large importance weights detected; estimates may have high variance under weak overlap"
        )

    # Overlap and effective-sample-size diagnostics. Low ESS or behavior
    # propensities below the overlap floor make the corresponding estimate fragile;
    # strict_overlap fails closed instead of returning a point estimate.
    behavior_matrices = [m for m in (item_behavior, cascade_behavior) if m is not None]
    behavior_all = (
        np.concatenate([m.reshape(-1) for m in behavior_matrices])
        if behavior_matrices
        else np.zeros(0, dtype=np.float64)
    )
    estimator_ess = {name: float(estimators[name]["ess_fraction"]) for name in available}
    low_ess_estimators = [
        name for name, fraction in estimator_ess.items() if fraction < float(ess_fraction_min)
    ]
    overlap_fraction = (
        float(np.mean(behavior_all >= float(overlap_floor))) if behavior_all.size else 0.0
    )
    violation_fraction = (
        float(np.mean(behavior_all < float(overlap_floor))) if behavior_all.size else 0.0
    )
    fail_reasons: list[str] = []
    overlap_warnings: list[str] = []
    if low_ess_estimators:
        message = (
            "low effective sample size: "
            + ", ".join(f"{name}={estimator_ess[name]:.3f}" for name in low_ess_estimators)
            + f" below ess_fraction_min={float(ess_fraction_min):.3f}"
        )
        overlap_warnings.append(message)
        warnings.append(message)
        fail_reasons.append(message)
    if violation_fraction > 0.0:
        message = (
            f"{violation_fraction:.1%} of behavior propensities are below "
            f"overlap_floor={float(overlap_floor)} (weak overlap)"
        )
        overlap_warnings.append(message)
        warnings.append(message)
    if behavior_all.size and overlap_fraction <= 0.0:
        message = (
            f"no behavior propensity is at or above overlap_floor={float(overlap_floor)}; "
            "target-policy support is absent"
        )
        overlap_warnings.append(message)
        warnings.append(message)
        fail_reasons.append(message)
    overlap_status = "fail" if fail_reasons else ("warning" if overlap_warnings else "ok")
    overlap_diagnostics: dict[str, Any] = {
        "overlap_floor": float(overlap_floor),
        "ess_fraction_min": float(ess_fraction_min),
        "behavior_propensity_min": (
            round(float(np.min(behavior_all)), 10) if behavior_all.size else None
        ),
        "behavior_propensity_max": (
            round(float(np.max(behavior_all)), 10) if behavior_all.size else None
        ),
        "floor_violation_fraction": round(violation_fraction, 6),
        "overlap_fraction": round(overlap_fraction, 6),
        "estimator_ess_fractions": {name: round(value, 6) for name, value in estimator_ess.items()},
        "low_ess_estimators": low_ess_estimators,
        "status": overlap_status,
        "fail_reasons": fail_reasons,
        "warnings": overlap_warnings,
    }
    if strict_overlap and fail_reasons:
        raise ValueError("slate OPE overlap check failed: " + "; ".join(fail_reasons))
    assumptions = [
        "propensities are known and strictly positive for every logged slate action",
        "iips assumes slot rewards are independent of other slots given item and position",
        "rips and cascade_dr assume cumulative prefix propensities and a cascade reward model",
        "cascade_dr control variate uses caller-supplied observed and target-expected Q values",
        "percentile bootstrap intervals are conditional on the supplied propensities and model",
    ]

    return {
        "estimator_type": "slate",
        "slate_count": int(n_slates),
        "slate_length": int(slate_length),
        "available_estimators": available,
        "estimators": estimators,
        "n_bootstrap": int(n_bootstrap),
        "confidence": float(confidence),
        "seed": int(seed),
        "clip_min": float(clip_min),
        "clip_max": clip_max,
        "assumptions": assumptions,
        "warnings": warnings,
        "overlap_diagnostics": overlap_diagnostics,
    }
