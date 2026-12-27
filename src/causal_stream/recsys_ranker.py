"""Two-Stage RecSys + Causal Policy Ranker with NDCG@K, ECE Calibration & hardened OPE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RankedItem:
    """One ranked item with DCN score components and causal uplift."""

    item_id: int
    retrieval_score: float
    ctr_pred: float
    uplift_score: float
    combined_score: float


class TwoStageCausalRanker:
    """Stage-1 ANN Vector Retrieval -> Stage-2 Multi-Task CTR + Uplift Ranker -> MMR Re-ranker."""

    def __init__(self, item_embeddings: np.ndarray, ctr_weights: np.ndarray | None = None) -> None:
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        self.item_embs = item_embeddings / np.maximum(1e-8, norms)
        dim = item_embeddings.shape[1]
        self.ctr_weights = ctr_weights if ctr_weights is not None else np.linspace(0.2, 0.8, dim)

    def rank(
        self,
        user_emb: np.ndarray,
        item_uplifts: np.ndarray,
        top_k_retrieve: int = 50,
        top_n_final: int = 10,
        uplift_lambda: float = 0.35,
        mmr_diversity: float = 0.15,
    ) -> list[RankedItem]:
        """Two-stage retrieve and causal rerank with uplift weighting and MMR diversity."""
        u = user_emb / max(1e-8, float(np.linalg.norm(user_emb)))
        sims = self.item_embs @ u
        cand_idx = np.argsort(-sims)[:top_k_retrieve]

        logits = (self.item_embs[cand_idx] * u) @ self.ctr_weights
        ctrs = 1.0 / (1.0 + np.exp(-logits))
        uplifts = item_uplifts[cand_idx]
        base_scores = (1.0 - uplift_lambda) * ctrs + uplift_lambda * uplifts

        # Stage-3 Maximal Marginal Relevance (MMR) diversity re-ranking.
        selected: list[int] = []
        remaining = list(range(len(cand_idx)))
        while remaining and len(selected) < top_n_final:
            best_pos = remaining[0]
            best_val = -1e9
            for pos in remaining:
                div_pen = 0.0
                if selected:
                    sel_embs = self.item_embs[cand_idx[selected]]
                    div_pen = float(np.max(sel_embs @ self.item_embs[cand_idx[pos]]))
                mmr_val = float(base_scores[pos]) - mmr_diversity * div_pen
                if mmr_val > best_val:
                    best_val = mmr_val
                    best_pos = pos
            selected.append(best_pos)
            remaining.remove(best_pos)

        return [
            RankedItem(
                item_id=int(cand_idx[p]),
                retrieval_score=round(float(sims[cand_idx[p]]), 4),
                ctr_pred=round(float(ctrs[p]), 4),
                uplift_score=round(float(uplifts[p]), 4),
                combined_score=round(float(base_scores[p]), 4),
            )
            for p in selected
        ]

    def rank_candidates(
        self,
        user_emb: np.ndarray,
        candidate_ids: Sequence[int],
        item_uplifts: np.ndarray,
        top_n_final: int = 10,
        uplift_lambda: float = 0.35,
        mmr_diversity: float = 0.15,
    ) -> list[RankedItem]:
        """Stage-2 rerank over an explicit candidate list (for example Stage-1 top-100)."""
        u = user_emb / max(1e-8, float(np.linalg.norm(user_emb)))
        cand_idx = np.asarray([int(c) for c in candidate_ids], dtype=np.int64)
        if len(cand_idx) == 0:
            return []
        sims = self.item_embs[cand_idx] @ u
        logits = (self.item_embs[cand_idx] * u) @ self.ctr_weights
        ctrs = 1.0 / (1.0 + np.exp(-logits))
        uplifts = item_uplifts[cand_idx]
        base_scores = (1.0 - uplift_lambda) * ctrs + uplift_lambda * uplifts

        selected: list[int] = []
        remaining = list(range(len(cand_idx)))
        while remaining and len(selected) < top_n_final:
            best_pos = remaining[0]
            best_val = -1e9
            for pos in remaining:
                div_pen = 0.0
                if selected:
                    sel_embs = self.item_embs[cand_idx[selected]]
                    div_pen = float(np.max(sel_embs @ self.item_embs[cand_idx[pos]]))
                mmr_val = float(base_scores[pos]) - mmr_diversity * div_pen
                if mmr_val > best_val:
                    best_val = mmr_val
                    best_pos = pos
            selected.append(best_pos)
            remaining.remove(best_pos)
        return [
            RankedItem(
                item_id=int(cand_idx[p]),
                retrieval_score=round(float(sims[p]), 4),
                ctr_pred=round(float(ctrs[p]), 4),
                uplift_score=round(float(uplifts[p]), 4),
                combined_score=round(float(base_scores[p]), 4),
            )
            for p in selected
        ]


def ndcg_at_k(relevances: Sequence[float] | np.ndarray, k: int = 10) -> float:
    """Return NDCG@k for graded relevances in ranked order."""
    all_rel = np.asarray(relevances, dtype=float)
    if len(all_rel) == 0:
        return 0.0
    rel = all_rel[:k]
    discounts = np.log2(np.arange(2, len(rel) + 2))
    dcg = float(np.sum(rel / discounts))
    ideal = np.sort(all_rel)[::-1][: len(rel)]
    idcg = float(np.sum(ideal / discounts))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def expected_calibration_error(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int] | Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Return expected calibration error over equal-width probability bins."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(y[mask])) - float(np.mean(p[mask]))
            )
    return round(ece, 4)


# ---------------------------------------------------------------------------
# Legacy point estimators (kept backward-compatible)
# ---------------------------------------------------------------------------


def inverse_propensity_score(
    rewards: Sequence[float], propensities: Sequence[float], clip_min: float = 0.05
) -> float:
    """Return clipped inverse propensity score policy value."""
    r = np.asarray(rewards, dtype=float)
    p = np.clip(np.asarray(propensities, dtype=float), clip_min, 1.0)
    return round(float(np.mean(r / p)), 4)


def doubly_robust_policy_value(
    rewards: Sequence[float],
    propensities: Sequence[float],
    predicted_rewards: Sequence[float],
    action_match: Sequence[float] | None = None,
    clip_min: float = 0.05,
    *,
    logged_predicted_rewards: Sequence[float] | None = None,
    target_predicted_rewards: Sequence[float] | None = None,
) -> float:
    """DR-OPE: target direct value plus clipped IPS residual.

    Accepts the legacy single ``predicted_rewards`` vector or explicit
    ``target_predicted_rewards`` (q_hat(x, pi_e)) and ``logged_predicted_rewards``
    (q_hat(x, a)) for the standard DR input contract.
    """
    r = np.asarray(rewards, dtype=float).reshape(-1)
    n = len(r)
    legacy_hat = np.asarray(predicted_rewards, dtype=float).reshape(-1)
    target_hat = (
        legacy_hat
        if target_predicted_rewards is None
        else _validate_ope_vector("target_predicted_rewards", target_predicted_rewards, n)
    )
    if logged_predicted_rewards is not None:
        logged_hat = _validate_ope_vector("logged_predicted_rewards", logged_predicted_rewards, n)
    elif target_predicted_rewards is not None:
        logged_hat = legacy_hat
    else:
        logged_hat = target_hat
    p = np.clip(np.asarray(propensities, dtype=float), clip_min, 1.0)
    indicator = (
        np.ones_like(r, dtype=float)
        if action_match is None
        else np.asarray(action_match, dtype=float)
    )
    dr = target_hat + (indicator / p) * (r - logged_hat)
    value = float(np.mean(dr))
    if not np.isfinite(value):
        raise ValueError("DR estimate is not finite; rewards or weights overflowed")
    return round(value, 4)


# ---------------------------------------------------------------------------
# Hardened OPE: SNIPS, DRos, ESS, bootstrap CIs, cluster aggregation & gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EstimatorReport:
    """Off-policy estimate with standard error and effective sample size."""

    value: float
    std: float
    ci_lower: float
    ci_upper: float
    ess: float

    def as_dict(self) -> dict[str, float]:
        """Serialize the estimator value, standard error and effective sample size."""
        return {
            "value": round(self.value, 6),
            "std": round(self.std, 6),
            "ci_lower": round(self.ci_lower, 6),
            "ci_upper": round(self.ci_upper, 6),
            "ess": round(self.ess, 4),
        }


@dataclass(frozen=True)
class PairedComparison:
    """Paired candidate-minus-baseline bootstrap difference on the same logged rows."""

    estimator: str
    difference: float
    std: float
    ci_lower: float
    ci_upper: float
    baseline_value: float
    paired: bool
    source: str

    def as_dict(self) -> dict[str, Any]:
        """Serialize the paired difference and its confidence interval."""
        return {
            "estimator": self.estimator,
            "difference": round(self.difference, 6),
            "std": round(self.std, 6),
            "ci_lower": round(self.ci_lower, 6),
            "ci_upper": round(self.ci_upper, 6),
            "baseline_value": round(self.baseline_value, 6),
            "paired": self.paired,
            "source": self.source,
        }


@dataclass(frozen=True)
class SupportDiagnostics:
    """Overlap, importance-weight and propensity diagnostics for an OPE run."""

    support_floor: float
    action_coverage: float
    mean_action_match: float
    overlap_fraction: float
    support_violations: int
    support_violation_fraction: float
    propensity_min: float
    propensity_q05: float
    propensity_q50: float
    propensity_q95: float
    propensity_max: float
    max_weight_raw: float
    max_weight_clipped: float
    weight_q50: float
    weight_q95: float
    weight_q99: float

    def as_dict(self) -> dict[str, Any]:
        """Serialize support diagnostics for reports and audit records."""
        return {
            "support_floor": self.support_floor,
            "action_coverage": round(self.action_coverage, 6),
            "mean_action_match": round(self.mean_action_match, 6),
            "overlap_fraction": round(self.overlap_fraction, 6),
            "support_violations": self.support_violations,
            "support_violation_fraction": round(self.support_violation_fraction, 6),
            "propensity_min": round(self.propensity_min, 6),
            "propensity_q05": round(self.propensity_q05, 6),
            "propensity_q50": round(self.propensity_q50, 6),
            "propensity_q95": round(self.propensity_q95, 6),
            "propensity_max": round(self.propensity_max, 6),
            "max_weight_raw": round(self.max_weight_raw, 6),
            "max_weight_clipped": round(self.max_weight_clipped, 6),
            "weight_q50": round(self.weight_q50, 6),
            "weight_q95": round(self.weight_q95, 6),
            "weight_q99": round(self.weight_q99, 6),
        }


@dataclass(frozen=True)
class SensitivityReport:
    """Estimator sensitivity to clipping, shrinkage and the direct-method baseline."""

    direct_method: float
    clipping: list[dict[str, float]]
    shrinkage: list[dict[str, float]]

    def as_dict(self) -> dict[str, Any]:
        """Serialize clipping and shrinkage sensitivity grids."""
        return {
            "direct_method": round(self.direct_method, 6),
            "clipping": self.clipping,
            "shrinkage": self.shrinkage,
        }


@dataclass(frozen=True)
class OPEResult:
    """Complete OPE report: estimators, paired differences, support diagnostics and checks."""

    n: int
    n_clusters: int | None
    estimators: dict[str, EstimatorReport]
    ess: float
    network_interference_warning: bool
    off_diagonal_weight: float
    cluster_aggregation_applied: bool
    n_bootstrap: int
    confidence: float
    seed: int
    paired: dict[str, PairedComparison]
    support: SupportDiagnostics
    sensitivity: SensitivityReport
    n_comparisons: int
    baseline_source: str
    ess_fraction: float
    switch_threshold: float
    influence: dict[str, list[dict[str, Any]]]
    segments: list[dict[str, Any]]
    input_contract: str = "legacy_single_model"
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Serialize the full OPE report for API responses."""
        return {
            "n": self.n,
            "n_clusters": self.n_clusters,
            "estimators": {name: est.as_dict() for name, est in self.estimators.items()},
            "paired": {name: diff.as_dict() for name, diff in self.paired.items()},
            "support": self.support.as_dict(),
            "sensitivity": self.sensitivity.as_dict(),
            "influence": self.influence,
            "segments": self.segments,
            "ess": round(self.ess, 4),
            "ess_fraction": round(self.ess_fraction, 6),
            "switch_threshold": self.switch_threshold,
            "network_interference_warning": self.network_interference_warning,
            "off_diagonal_weight": round(self.off_diagonal_weight, 6),
            "cluster_aggregation_applied": self.cluster_aggregation_applied,
            "n_bootstrap": self.n_bootstrap,
            "confidence": self.confidence,
            "n_comparisons": self.n_comparisons,
            "baseline_source": self.baseline_source,
            "seed": self.seed,
            "input_contract": self.input_contract,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class GateCheck:
    """One pass/fail promotion-gate check with its observed value and threshold."""

    name: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        """Serialize one promotion gate check."""
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class PromotionGateResult:
    """Aggregate promotion-gate verdict and its individual checks."""

    passed: bool
    checks: list[GateCheck]
    failed_checks: list[str]

    def as_dict(self) -> dict[str, Any]:
        """Serialize the aggregate gate verdict and checks."""
        return {
            "passed": self.passed,
            "checks": [c.as_dict() for c in self.checks],
            "failed_checks": list(self.failed_checks),
        }


@dataclass(frozen=True)
class CausalRefutations:
    """Placebo, random-common-cause and subset refutation outcomes."""

    placebo_passed: bool
    rcc_passed: bool
    subset_passed: bool

    @property
    def all_passed(self) -> bool:
        """Return whether all three causal refutations passed."""
        return self.placebo_passed and self.rcc_passed and self.subset_passed


def _validate_ope_inputs(
    rewards: Sequence[float],
    propensities: Sequence[float],
    predicted_rewards: Sequence[float] | None,
    action_match: Sequence[float] | None,
    clip_min: float,
    clip_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    p_raw = np.asarray(propensities, dtype=np.float64).reshape(-1)
    n = len(r)
    if n == 0:
        raise ValueError("OPE requires at least one logged sample")
    if p_raw.shape != (n,):
        raise ValueError("rewards and propensities must have equal length")
    if not np.all(np.isfinite(r)):
        raise ValueError("rewards must be finite")
    if not np.all(np.isfinite(p_raw)) or np.any(p_raw <= 0.0) or np.any(p_raw > 1.0 + 1e-12):
        raise ValueError("propensities must be finite and in (0, 1]")
    if not 0.0 < clip_min <= clip_max <= 1.0:
        raise ValueError("Require 0 < clip_min <= clip_max <= 1")
    if predicted_rewards is None:
        r_hat = np.zeros(n, dtype=np.float64)
    else:
        r_hat = np.asarray(predicted_rewards, dtype=np.float64).reshape(-1)
        if r_hat.shape != (n,) or not np.all(np.isfinite(r_hat)):
            raise ValueError("predicted_rewards must be finite and match rewards length")
    if action_match is None:
        indicator = np.ones(n, dtype=np.float64)
    else:
        indicator = np.asarray(action_match, dtype=np.float64).reshape(-1)
        if indicator.shape != (n,) or not np.all(np.isfinite(indicator)):
            raise ValueError("action_match must be finite and match rewards length")
        if np.any(indicator < 0.0) or np.any(indicator > 1.0):
            raise ValueError("action_match must be in [0, 1]")
    p_clipped = np.clip(p_raw, clip_min, clip_max)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        weights = indicator / p_clipped
    if not np.all(np.isfinite(weights)):
        raise ValueError("importance weights are not finite; raise clip_min")
    return r, p_clipped, r_hat, indicator, weights, p_raw


def _validate_ope_vector(name: str, values: Sequence[float], n: int) -> np.ndarray:
    """Validate one optional OPE prediction vector against the row count."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite and match rewards length")
    return arr


def self_normalized_ips(
    rewards: Sequence[float],
    propensities: Sequence[float],
    action_match: Sequence[float] | None = None,
    clip_min: float = 0.05,
    clip_max: float = 1.0,
) -> float:
    """Return self-normalized IPS (SNIPS) policy value with clipped propensities."""
    r, _, _, _, weights, _ = _validate_ope_inputs(
        rewards, propensities, None, action_match, clip_min, clip_max
    )
    denom = float(np.sum(weights))
    if denom <= 1e-15:
        return 0.0
    numerator = float(np.sum(weights * r))
    if not np.isfinite(numerator) or not np.isfinite(denom):
        raise ValueError("SNIPS estimate is not finite; rewards or weights overflowed")
    return float(numerator / denom)


def importance_weighted_policy_value(
    rewards: Sequence[float],
    propensities: Sequence[float],
    action_match: Sequence[float] | None = None,
    *,
    clip_min: float = 0.05,
    clip_max: float = 1.0,
) -> float:
    """Return clipped IPS policy value with optional target-action probabilities.

    ``action_match`` is the target policy probability of the logged action
    ``pi_e(a_i | x_i)``. When omitted, the logged action is treated as selected
    with probability 1 (legacy inverse propensity weighting).
    """
    r, _, _, _, weights, _ = _validate_ope_inputs(
        rewards, propensities, None, action_match, clip_min, clip_max
    )
    value = float(np.mean(weights * r))
    if not np.isfinite(value):
        raise ValueError("IPS estimate is not finite; rewards or weights overflowed")
    return value


def shrinkage_doubly_robust(
    rewards: Sequence[float],
    propensities: Sequence[float],
    predicted_rewards: Sequence[float],
    action_match: Sequence[float] | None = None,
    clip_min: float = 0.05,
    clip_max: float = 1.0,
    shrinkage: float = 10.0,
    *,
    logged_predicted_rewards: Sequence[float] | None = None,
    target_predicted_rewards: Sequence[float] | None = None,
) -> float:
    """DRos (Su et al., 2020): DM target value plus shrunken persistent residual.

    The Su et al. (2020) and Open Bandit Pipeline DRos definition is
    ``mean(q_hat(x_i, pi_e) + w_o * (r_i - q_hat(x_i, a_i)))`` with
    ``w_o = lambda * w / (w^2 + lambda)``. Thus it needs two predictions:
    the target-policy direct value ``q_hat(x_i, pi_e)`` and the logged-action
    prediction ``q_hat(x_i, a_i)``. ``predicted_rewards`` is kept for backwards
    compatibility as the single legacy vector; explicit ``target_predicted_rewards``
    and/or ``logged_predicted_rewards`` select the two-model contract.
    """
    if shrinkage < 0.0 or not np.isfinite(shrinkage):
        raise ValueError("shrinkage must be finite and non-negative")
    r, _, legacy_hat, _, weights, _ = _validate_ope_inputs(
        rewards, propensities, predicted_rewards, action_match, clip_min, clip_max
    )
    n = len(r)
    target_hat = (
        legacy_hat
        if target_predicted_rewards is None
        else _validate_ope_vector("target_predicted_rewards", target_predicted_rewards, n)
    )
    if logged_predicted_rewards is not None:
        logged_hat = _validate_ope_vector("logged_predicted_rewards", logged_predicted_rewards, n)
    elif target_predicted_rewards is not None:
        # Legacy predicted_rewards can still supply logged-action Q when the caller
        # adds the explicit target-policy direct value.
        logged_hat = legacy_hat
    else:
        logged_hat = target_hat
    w_o = _shrink_weights(weights, shrinkage)
    value = float(np.mean(target_hat + w_o * (r - logged_hat)))
    if not np.isfinite(value):
        raise ValueError("DRos estimate is not finite; rewards or weights overflowed")
    return value


def _shrink_weights(weights: np.ndarray, shrinkage: float) -> np.ndarray:
    if shrinkage == 0.0:
        return np.zeros_like(weights)
    if not np.isfinite(shrinkage):
        return weights
    with np.errstate(over="ignore", invalid="ignore"):
        shrunken = (shrinkage / (weights * weights + shrinkage)) * weights
    if not np.all(np.isfinite(shrunken)):  # pragma: no cover - defensive
        raise ValueError("DRos shrunken weights are not finite")
    return shrunken


def effective_sample_size(
    rewards: Sequence[float],
    propensities: Sequence[float],
    action_match: Sequence[float] | None = None,
    clip_min: float = 0.05,
    clip_max: float = 1.0,
) -> float:
    """Kish effective sample size of clipped importance weights: (sum w)^2 / sum(w^2)."""
    _, _, _, _, weights, _ = _validate_ope_inputs(
        rewards, propensities, None, action_match, clip_min, clip_max
    )
    with np.errstate(over="ignore", invalid="ignore"):
        denom = float(np.sum(weights * weights))
    if denom <= 1e-15 or not np.isfinite(denom):
        return 0.0
    return float((np.sum(weights) ** 2) / denom)


def _switch_weights(weights: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(weights <= threshold, weights, 0.0)


def _weighted_estimates(
    r: np.ndarray,
    r_hat: np.ndarray,
    logged_r_hat: np.ndarray,
    weights: np.ndarray,
    row_weights: np.ndarray,
    shrinkage: float,
    switch_threshold: float = 10.0,
) -> dict[str, float]:
    """Compute item estimators with separate target-direct and logged-action Q vectors."""
    total_row_weight = float(row_weights.sum())
    if total_row_weight <= 1e-15:
        return {"ips": 0.0, "snips": 0.0, "dr": 0.0, "dros": 0.0, "switch": 0.0}
    rw = row_weights / total_row_weight
    w = weights
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        residual = r - logged_r_hat
        ips = float(np.sum(rw * w * r))
        denom_snips = float(np.sum(rw * w))
        snips = float(np.sum(rw * w * r) / denom_snips) if denom_snips > 1e-15 else 0.0
        dr = float(np.sum(rw * (r_hat + w * residual)))
        w_o = _shrink_weights(w, shrinkage)
        dros = float(np.sum(rw * (r_hat + w_o * residual)))
        w_s = _switch_weights(w, switch_threshold)
        switch = float(np.sum(rw * (r_hat + w_s * residual)))
    return {"ips": ips, "snips": snips, "dr": dr, "dros": dros, "switch": switch}


def evaluate_ope(
    rewards: Sequence[float],
    propensities: Sequence[float],
    predicted_rewards: Sequence[float],
    action_match: Sequence[float] | None = None,
    *,
    baseline_predicted_rewards: Sequence[float] | None = None,
    baseline_action_match: Sequence[float] | None = None,
    baseline_value: float | None = None,
    clusters: Sequence[Any] | None = None,
    spillover_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
    clip_min: float = 0.05,
    clip_max: float = 1.0,
    shrinkage: float = 10.0,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
    support_floor: float = 0.01,
    n_comparisons: int = 1,
    switch_threshold: float = 10.0,
    segments: Sequence[Any] | None = None,
    min_segment_size: int = 30,
    max_segments: int = 50,
    target_predicted_rewards: Sequence[float] | None = None,
    logged_predicted_rewards: Sequence[float] | None = None,
    baseline_target_predicted_rewards: Sequence[float] | None = None,
    baseline_logged_predicted_rewards: Sequence[float] | None = None,
    strict_overlap: bool = False,
    min_ess_fraction: float = 0.1,
) -> OPEResult:
    """Evaluate IPS/SNIPS/DR/DRos/Switch-DR with paired baseline comparison.

    The Su et al. (2020) and Open Bandit Pipeline doubly robust estimators use two
    predictions: the target-policy direct value ``q_hat(x_i, pi_e)`` as the direct term
    and the logged-action prediction ``q_hat(x_i, a_i)`` in the residual. Supply both
    with ``target_predicted_rewards`` and ``logged_predicted_rewards`` (and the matching
    baseline fields for paired comparisons). For backwards compatibility, a single
    ``predicted_rewards`` vector is still accepted as a legacy contract, but DRos and
    Switch-DR use non-mean-one weights and can be biased under that fallback; results
    report ``input_contract`` and ``warnings`` so that fallback is never silent.

    When a spillover matrix ``W`` has non-zero off-diagonal weight, SUTVA may be violated.
    Passing ``clusters`` switches to cluster-level aggregation and cluster bootstrap so
    neighboring units are resampled together and each cluster gets equal weight.

    Supplying ``baseline_action_match`` with baseline predictions computes the baseline
    estimators on the same logged rows and reuses the same bootstrap weights for a paired
    candidate-minus-baseline difference. ``n_comparisons`` applies a conservative
    Bonferroni adjustment to the confidence quantiles. ``baseline_value`` alone creates a
    scalar-shifted comparison for compatibility, but the promotion gate rejects it unless
    ``require_paired_baseline=False`` is set explicitly for a legacy caller.
    """
    if not np.isfinite(support_floor) or not 0.0 < support_floor <= 1.0:
        raise ValueError("support_floor must be finite and in (0, 1]")
    if n_comparisons < 1:
        raise ValueError("n_comparisons must be >= 1")
    if not np.isfinite(switch_threshold) or switch_threshold < 0.0:
        raise ValueError("switch_threshold must be finite and non-negative")
    if min_segment_size < 1:
        raise ValueError("min_segment_size must be >= 1")
    if not np.isfinite(min_ess_fraction) or not 0.0 <= float(min_ess_fraction) <= 1.0:
        raise ValueError("min_ess_fraction must be finite and in [0, 1]")
    if not 1 <= max_segments <= 200:
        raise ValueError("max_segments must be in [1, 200]")
    r, p_clipped, legacy_hat, indicator, weights, p_raw = _validate_ope_inputs(
        rewards, propensities, predicted_rewards, action_match, clip_min, clip_max
    )
    n = len(r)
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be >= 2")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if shrinkage < 0.0 or not np.isfinite(shrinkage):
        raise ValueError("shrinkage must be finite and non-negative")
    if baseline_value is not None and not np.isfinite(baseline_value):
        raise ValueError("baseline_value must be finite")

    if target_predicted_rewards is not None:
        target_hat = _validate_ope_vector("target_predicted_rewards", target_predicted_rewards, n)
    else:
        target_hat = legacy_hat
    if logged_predicted_rewards is not None:
        logged_hat = _validate_ope_vector("logged_predicted_rewards", logged_predicted_rewards, n)
    elif target_predicted_rewards is not None:
        # The legacy vector can supply logged-action Q when target direct value is explicit.
        logged_hat = legacy_hat
    else:
        logged_hat = target_hat
    candidate_two_model = (
        target_predicted_rewards is not None or logged_predicted_rewards is not None
    )

    baseline_supplied = any(
        value is not None
        for value in (
            baseline_predicted_rewards,
            baseline_target_predicted_rewards,
            baseline_logged_predicted_rewards,
            baseline_action_match,
        )
    )
    baseline_r_hat: np.ndarray | None = None
    baseline_logged_hat: np.ndarray | None = None
    baseline_weights: np.ndarray | None = None
    baseline_two_model = False
    if baseline_supplied:
        if baseline_action_match is None:
            raise ValueError("baseline_action_match must be provided with baseline predictions")
        base_indicator = np.asarray(baseline_action_match, dtype=np.float64).reshape(-1)
        if base_indicator.shape != (n,):
            raise ValueError("baseline_action_match must match rewards length")
        if not np.all(np.isfinite(base_indicator)) or np.any(base_indicator < 0.0):
            raise ValueError("baseline_action_match must be finite and in [0, 1]")
        if np.any(base_indicator > 1.0):
            raise ValueError("baseline_action_match must be finite and in [0, 1]")
        legacy_base_hat = (
            None
            if baseline_predicted_rewards is None
            else _validate_ope_vector("baseline_predicted_rewards", baseline_predicted_rewards, n)
        )
        if baseline_target_predicted_rewards is not None:
            baseline_r_hat = _validate_ope_vector(
                "baseline_target_predicted_rewards", baseline_target_predicted_rewards, n
            )
        elif legacy_base_hat is not None:
            baseline_r_hat = legacy_base_hat
        else:
            raise ValueError(
                "baseline_action_match requires baseline_predicted_rewards or "
                "baseline_target_predicted_rewards"
            )
        if baseline_logged_predicted_rewards is not None:
            baseline_logged_hat = _validate_ope_vector(
                "baseline_logged_predicted_rewards", baseline_logged_predicted_rewards, n
            )
        elif baseline_target_predicted_rewards is not None:
            if legacy_base_hat is None:
                raise ValueError(
                    "baseline_target_predicted_rewards requires baseline_predicted_rewards "
                    "or baseline_logged_predicted_rewards for the residual"
                )
            baseline_logged_hat = legacy_base_hat
        else:
            baseline_logged_hat = baseline_r_hat
        baseline_two_model = (
            baseline_target_predicted_rewards is not None
            or baseline_logged_predicted_rewards is not None
        )
        baseline_weights = base_indicator / p_clipped

    warnings: list[str] = []
    if not candidate_two_model:
        warnings.append(
            "predicted_rewards is a single legacy vector reused as both the target direct "
            "value and the logged-action residual; DRos and Switch-DR can be biased because "
            "their weights do not have conditional mean one. Supply target_predicted_rewards "
            "and logged_predicted_rewards for the two-model contract."
        )
    if baseline_supplied and not baseline_two_model:
        warnings.append(
            "baseline_predicted_rewards is a single legacy vector reused as both the "
            "baseline target direct value and the baseline logged-action residual; paired "
            "DRos/Switch-DR differences can be biased. Supply "
            "baseline_target_predicted_rewards and baseline_logged_predicted_rewards."
        )
    if candidate_two_model and (not baseline_supplied or baseline_two_model):
        input_contract = "two_model"
    elif not candidate_two_model and (not baseline_supplied or not baseline_two_model):
        input_contract = "legacy_single_model"
    else:
        input_contract = "mixed"

    off_diag_weight = 0.0
    if spillover_matrix is not None:
        w_mat = np.asarray(spillover_matrix, dtype=np.float64)
        if w_mat.ndim != 2 or w_mat.shape[0] != w_mat.shape[1]:
            raise ValueError("spillover_matrix must be square")
        if not np.all(np.isfinite(w_mat)) or np.any(w_mat < 0.0):
            raise ValueError("spillover_matrix must be finite and non-negative")
        off = w_mat.copy()
        np.fill_diagonal(off, 0.0)
        off_diag_weight = float(np.sum(np.abs(off)))
    interference_warning = off_diag_weight > 1e-9

    cluster_values: np.ndarray | None = None
    cluster_sizes: np.ndarray | None = None
    n_clusters: int | None = None
    if clusters is not None:
        raw_clusters = list(clusters)
        if len(raw_clusters) != n:
            raise ValueError("clusters must match the number of samples")
        unique: dict[Any, int] = {}
        encoded = np.empty(n, dtype=np.int64)
        for i, c in enumerate(raw_clusters):
            if c not in unique:
                unique[c] = len(unique)
            encoded[i] = unique[c]
        n_clusters = len(unique)
        cluster_values = encoded
        cluster_sizes = np.bincount(encoded, minlength=n_clusters).astype(np.float64)
    cluster_applied = bool(cluster_values is not None and n_clusters is not None and n_clusters > 1)

    if cluster_applied and cluster_values is not None and cluster_sizes is not None and n_clusters:
        # Cluster-level aggregation: every cluster has equal weight and rows are weighted by
        # 1 / cluster_size, matching the cluster bootstrap below.
        point_row_weights = 1.0 / (n_clusters * cluster_sizes[cluster_values])
    else:
        point_row_weights = np.full(n, 1.0 / n, dtype=np.float64)
    point = _weighted_estimates(
        r, target_hat, logged_hat, weights, point_row_weights, shrinkage, switch_threshold
    )
    if not all(np.isfinite(value) for value in point.values()):
        raise ValueError("OPE point estimates are not finite; rewards or weights overflowed")
    baseline_point: dict[str, float] | None = None
    if (
        baseline_r_hat is not None
        and baseline_logged_hat is not None
        and baseline_weights is not None
    ):
        baseline_point = _weighted_estimates(
            r,
            baseline_r_hat,
            baseline_logged_hat,
            baseline_weights,
            point_row_weights,
            shrinkage,
            switch_threshold,
        )
        if not all(np.isfinite(value) for value in baseline_point.values()):
            raise ValueError("baseline OPE point estimates are not finite; inputs overflowed")
    ess = effective_sample_size(
        rewards, propensities, action_match, clip_min=clip_min, clip_max=clip_max
    )
    ess_fraction = ess / float(n)

    p_quantiles = np.quantile(p_raw, [0.05, 0.5, 0.95])
    w_quantiles = np.quantile(weights, [0.5, 0.95, 0.99])
    raw_weights = indicator / p_raw
    if not np.all(np.isfinite(raw_weights)):
        raise ValueError("raw importance weights are not finite; propensities are too small")
    violations = int(np.sum((indicator > 0.0) & (p_raw < support_floor)))
    support = SupportDiagnostics(
        support_floor=float(support_floor),
        action_coverage=float(np.mean(indicator > 0.0)),
        mean_action_match=float(np.mean(indicator)),
        overlap_fraction=float(np.mean(indicator * (p_raw >= support_floor))),
        support_violations=violations,
        support_violation_fraction=float(violations / n),
        propensity_min=float(np.min(p_raw)),
        propensity_q05=float(p_quantiles[0]),
        propensity_q50=float(p_quantiles[1]),
        propensity_q95=float(p_quantiles[2]),
        propensity_max=float(np.max(p_raw)),
        max_weight_raw=float(np.max(raw_weights)),
        max_weight_clipped=float(np.max(weights)),
        weight_q50=float(w_quantiles[0]),
        weight_q95=float(w_quantiles[1]),
        weight_q99=float(w_quantiles[2]),
    )

    clipped_fraction = float(np.mean((indicator > 0.0) & ((p_raw < clip_min) | (p_raw > clip_max))))
    if clipped_fraction > 0.0:
        warnings.append(
            f"importance weights were clipped for {clipped_fraction:.1%} of rows; "
            "this changes the estimand"
        )
    if ess_fraction < min_ess_fraction:
        warnings.append(
            f"low effective sample size: ESS fraction {ess_fraction:.3f} is below "
            f"{min_ess_fraction:.3f}"
        )
    if violations > 0:
        warnings.append(
            f"{violations} rows have propensity below support_floor={support_floor} (weak overlap)"
        )
    if strict_overlap:
        if violations > 0:
            raise ValueError(
                "inadequate overlap under strict policy: "
                f"{violations} rows have propensity below support_floor={support_floor}"
            )
        if ess_fraction < min_ess_fraction:
            raise ValueError(
                "low effective sample size under strict policy: "
                f"ESS fraction {ess_fraction:.3f} is below {min_ess_fraction:.3f}"
            )
    baseline_source = (
        "paired_data"
        if baseline_point is not None
        else "caller_scalar"
        if baseline_value is not None
        else "none"
    )
    rng = np.random.default_rng(seed)
    names = ("ips", "snips", "dr", "dros", "switch")
    boot: dict[str, list[float]] = {name: [] for name in names}
    boot_baseline: dict[str, list[float]] = {name: [] for name in names}
    boot_diff: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(n_bootstrap):
        if (
            cluster_applied
            and cluster_values is not None
            and cluster_sizes is not None
            and n_clusters
        ):
            sampled_clusters = rng.integers(0, n_clusters, size=n_clusters)
            counts = np.bincount(sampled_clusters, minlength=n_clusters).astype(np.float64)
            row_w = counts[cluster_values] / (n_clusters * cluster_sizes[cluster_values])
        else:
            sampled_rows = rng.integers(0, n, size=n)
            row_w = np.bincount(sampled_rows, minlength=n).astype(np.float64) / n
        estimates = _weighted_estimates(
            r, target_hat, logged_hat, weights, row_w, shrinkage, switch_threshold
        )
        if not all(np.isfinite(value) for value in estimates.values()):
            raise ValueError("bootstrap OPE estimates are not finite; inputs overflowed")
        for name, value in estimates.items():
            boot[name].append(value)
        if (
            baseline_r_hat is not None
            and baseline_logged_hat is not None
            and baseline_weights is not None
        ):
            base_estimates = _weighted_estimates(
                r,
                baseline_r_hat,
                baseline_logged_hat,
                baseline_weights,
                row_w,
                shrinkage,
                switch_threshold,
            )
            if not all(np.isfinite(value) for value in base_estimates.values()):
                raise ValueError(
                    "baseline bootstrap OPE estimates are not finite; inputs overflowed"
                )
            for name in names:
                boot_baseline[name].append(base_estimates[name])
                boot_diff[name].append(estimates[name] - base_estimates[name])
        elif baseline_value is not None:
            for name in names:
                boot_diff[name].append(estimates[name] - float(baseline_value))

    alpha = (1.0 - confidence) / float(n_comparisons)
    estimators: dict[str, EstimatorReport] = {}
    for name in names:
        samples = np.asarray(boot[name], dtype=np.float64)
        estimators[name] = EstimatorReport(
            value=float(point[name]),
            std=float(np.std(samples, ddof=1)),
            ci_lower=float(np.quantile(samples, alpha / 2.0)),
            ci_upper=float(np.quantile(samples, 1.0 - alpha / 2.0)),
            ess=ess,
        )

    paired: dict[str, PairedComparison] = {}
    if baseline_point is not None:
        for name in names:
            diff_samples = np.asarray(boot_diff[name], dtype=np.float64)
            paired[name] = PairedComparison(
                estimator=name,
                difference=float(point[name] - baseline_point[name]),
                std=float(np.std(diff_samples, ddof=1)),
                ci_lower=float(np.quantile(diff_samples, alpha / 2.0)),
                ci_upper=float(np.quantile(diff_samples, 1.0 - alpha / 2.0)),
                baseline_value=float(baseline_point[name]),
                paired=True,
                source="paired_data",
            )
    elif baseline_value is not None:
        for name in names:
            diff_samples = np.asarray(boot_diff[name], dtype=np.float64)
            paired[name] = PairedComparison(
                estimator=name,
                difference=float(point[name] - float(baseline_value)),
                std=float(np.std(diff_samples, ddof=1)),
                ci_lower=float(np.quantile(diff_samples, alpha / 2.0)),
                ci_upper=float(np.quantile(diff_samples, 1.0 - alpha / 2.0)),
                baseline_value=float(baseline_value),
                paired=False,
                source="caller_scalar",
            )

    clip_grid = sorted({0.01, 0.05, 0.1, 0.25, float(clip_min)})
    clipping: list[dict[str, float]] = []
    for clip in clip_grid:
        if clip > clip_max:
            continue
        clipped = np.clip(p_raw, clip, clip_max)
        grid_weights = indicator / clipped
        grid_est = _weighted_estimates(
            r, target_hat, logged_hat, grid_weights, point_row_weights, shrinkage, switch_threshold
        )
        w_sq = float(np.sum(grid_weights * grid_weights))
        grid_ess = float((np.sum(grid_weights) ** 2) / w_sq) if w_sq > 1e-15 else 0.0
        clipping.append(
            {
                "clip_min": round(clip, 6),
                "dr": round(grid_est["dr"], 6),
                "dros": round(grid_est["dros"], 6),
                "switch": round(grid_est["switch"], 6),
                "ess": round(grid_ess, 4),
            }
        )
    shrinkage_grid = sorted({0.0, 1.0, 10.0, 100.0, float(shrinkage)})
    shrinkage_rows: list[dict[str, float]] = []
    for shrink in shrinkage_grid:
        grid_est = _weighted_estimates(
            r, target_hat, logged_hat, weights, point_row_weights, shrink, switch_threshold
        )
        shrinkage_rows.append({"shrinkage": round(shrink, 6), "dros": round(grid_est["dros"], 6)})
    sensitivity = SensitivityReport(
        direct_method=float(np.sum(point_row_weights * target_hat)),
        clipping=clipping,
        shrinkage=shrinkage_rows,
    )

    def _top_influence(contributions: np.ndarray, limit: int = 5) -> list[dict[str, Any]]:
        abs_contrib = np.abs(contributions)
        total_abs = float(abs_contrib.sum())
        if total_abs <= 1e-15:
            return []
        order = np.argsort(-abs_contrib)[:limit]
        return [
            {
                "index": int(idx),
                "contribution": round(float(contributions[idx]), 6),
                "abs_share": round(float(abs_contrib[idx] / total_abs), 6),
            }
            for idx in order
            if abs_contrib[idx] > 1e-15
        ]

    residual = r - logged_hat
    dr_contrib = point_row_weights * (target_hat + weights * residual)
    w_o = _shrink_weights(weights, shrinkage)
    dros_contrib = point_row_weights * (target_hat + w_o * residual)
    w_s = _switch_weights(weights, switch_threshold)
    switch_contrib = point_row_weights * (target_hat + w_s * residual)
    snips_denom = float(np.sum(point_row_weights * weights))
    snips_contrib = (
        point_row_weights * weights * r / snips_denom
        if snips_denom > 1e-15
        else np.zeros(n, dtype=np.float64)
    )
    influence = {
        "ips": _top_influence(point_row_weights * weights * r),
        "snips": _top_influence(snips_contrib),
        "dr": _top_influence(dr_contrib),
        "dros": _top_influence(dros_contrib),
        "switch": _top_influence(switch_contrib),
    }

    segment_rows: list[dict[str, Any]] = []
    if segments is not None:
        labels = [str(s) for s in segments]
        if len(labels) != n:
            raise ValueError("segments must contain exactly one label per row")
        if any(not label or len(label) > 128 for label in labels):
            raise ValueError("segment labels must be 1-128 characters")
        unique_labels = list(dict.fromkeys(labels))
        if len(unique_labels) > max_segments:
            raise ValueError(f"segments must contain at most {max_segments} unique labels")
        label_arr = np.asarray(labels, dtype=object)
        for label in unique_labels:
            mask = label_arr == label
            seg_n = int(np.sum(mask))
            seg_r = r[mask]
            seg_target_hat = target_hat[mask]
            seg_logged_hat = logged_hat[mask]
            seg_indicator = indicator[mask]
            seg_p_raw = p_raw[mask]
            seg_weights = seg_indicator / np.clip(seg_p_raw, clip_min, clip_max)
            seg_row_weights = point_row_weights[mask]
            seg_est = _weighted_estimates(
                seg_r,
                seg_target_hat,
                seg_logged_hat,
                seg_weights,
                seg_row_weights,
                shrinkage,
                switch_threshold,
            )
            seg_base: dict[str, float] | None = None
            if (
                baseline_r_hat is not None
                and baseline_logged_hat is not None
                and baseline_weights is not None
            ):
                seg_base = _weighted_estimates(
                    seg_r,
                    baseline_r_hat[mask],
                    baseline_logged_hat[mask],
                    baseline_weights[mask],
                    seg_row_weights,
                    shrinkage,
                    switch_threshold,
                )
            w_sq = float(np.sum(seg_weights * seg_weights))
            seg_ess = float((np.sum(seg_weights) ** 2) / w_sq) if w_sq > 1e-15 else 0.0
            seg_violations = int(np.sum((seg_indicator > 0.0) & (seg_p_raw < support_floor)))
            segment_rows.append(
                {
                    "segment": label,
                    "n": seg_n,
                    "eligible_for_gate": seg_n >= min_segment_size,
                    "ips": round(seg_est["ips"], 6),
                    "snips": round(seg_est["snips"], 6),
                    "dr": round(seg_est["dr"], 6),
                    "dros": round(seg_est["dros"], 6),
                    "switch": round(seg_est["switch"], 6),
                    "baseline_dros": None if seg_base is None else round(seg_base["dros"], 6),
                    "paired_dros_difference": None
                    if seg_base is None
                    else round(seg_est["dros"] - seg_base["dros"], 6),
                    "ess": round(seg_ess, 4),
                    "ess_fraction": round(seg_ess / seg_n, 6),
                    "overlap_fraction": round(
                        float(np.mean(seg_indicator * (seg_p_raw >= support_floor))), 6
                    ),
                    "action_coverage": round(float(np.mean(seg_indicator > 0.0)), 6),
                    "support_violations": seg_violations,
                }
            )

    return OPEResult(
        n=n,
        n_clusters=n_clusters,
        estimators=estimators,
        ess=ess,
        network_interference_warning=interference_warning,
        off_diagonal_weight=off_diag_weight,
        cluster_aggregation_applied=cluster_applied,
        n_bootstrap=int(n_bootstrap),
        confidence=float(confidence),
        seed=int(seed),
        paired=paired,
        support=support,
        sensitivity=sensitivity,
        n_comparisons=int(n_comparisons),
        baseline_source=baseline_source,
        ess_fraction=ess_fraction,
        switch_threshold=float(switch_threshold),
        influence=influence,
        segments=segment_rows,
        input_contract=input_contract,
        warnings=tuple(warnings),
    )


def _coerce_refutations(
    refutations: CausalRefutations | Mapping[str, Any] | None,
) -> CausalRefutations:
    if refutations is None:
        return CausalRefutations(False, False, False)
    if isinstance(refutations, CausalRefutations):
        return refutations
    if isinstance(refutations, Mapping):
        passed = refutations.get("refutation_passed")
        if passed is not None and not any(
            k in refutations for k in ("placebo_passed", "rcc_passed", "subset_passed")
        ):
            flag = bool(passed)
            return CausalRefutations(flag, flag, flag)
        return CausalRefutations(
            bool(refutations.get("placebo_passed", False)),
            bool(refutations.get("rcc_passed", False)),
            bool(refutations.get("subset_passed", False)),
        )
    raise TypeError("refutations must be CausalRefutations, a mapping, or None")


def evaluate_promotion_gate(
    ope: OPEResult,
    *,
    baseline_value: float | None = None,
    refutations: CausalRefutations | Mapping[str, Any] | None = None,
    ece: float | None = None,
    ece_threshold: float = 0.15,
    min_ess: float = 100.0,
    min_ci_gain: float = 0.0,
    min_practical_gain: float | None = None,
    max_support_violation_fraction: float = 0.01,
    max_weight_threshold: float = 100.0,
    min_overlap_fraction: float = 0.5,
    min_action_coverage: float = 0.05,
    require_paired_baseline: bool = True,
    require_clusters_for_spillover: bool = True,
    min_ess_fraction: float = 0.0,
    max_segment_regression: float | None = None,
) -> PromotionGateResult:
    """Fail-closed policy promotion gate.

    All checks must pass:
      * ESS >= min_ess and ESS/n >= min_ess_fraction (computed on raw clipped IPS
        weights); these are configurable diagnostic thresholds, not universal
        statistical guarantees;
      * for paired runs, both paired DR and paired DRos lower confidence bounds exceed
        the predeclared ``min_practical_gain``; scalar-only baselines fail closed;
      * overlap/support checks pass: support violations stay below the configured
        fraction, target overlap fraction is at least ``min_overlap_fraction``, action
        coverage is at least ``min_action_coverage``, and clipped weights stay bounded;
      * Placebo, RCC and Subset causal refutations all pass;
      * calibration ECE is provided and <= threshold;
      * spillover warning is absent or cluster aggregation was applied;
      * when ``max_segment_regression`` is set, every supplied segment must have
        at least ``min_segment_size`` rows (set in ``evaluate_ope``) and a paired
        DRos difference >= -max_segment_regression; missing, undersized or
        unevaluable segments fail closed.
    """
    checks: list[GateCheck] = []
    if not np.isfinite(min_ess) or min_ess <= 0.0:
        raise ValueError("min_ess must be positive")
    if not np.isfinite(min_ess_fraction) or not 0.0 <= min_ess_fraction <= 1.0:
        raise ValueError("min_ess_fraction must be in [0, 1]")
    if max_segment_regression is not None and (
        not np.isfinite(max_segment_regression) or max_segment_regression < 0.0
    ):
        raise ValueError("max_segment_regression must be finite and non-negative")
    if not np.isfinite(ece_threshold) or not 0.0 <= ece_threshold <= 1.0:
        raise ValueError("ece_threshold must be in [0, 1]")
    gain = float(min_ci_gain if min_practical_gain is None else min_practical_gain)
    if min_ci_gain < 0.0 or not np.isfinite(min_ci_gain):
        raise ValueError("min_ci_gain must be finite and non-negative")
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("min_practical_gain must be finite and non-negative")
    if (
        not np.isfinite(max_support_violation_fraction)
        or not 0.0 <= max_support_violation_fraction <= 1.0
    ):
        raise ValueError("max_support_violation_fraction must be in [0, 1]")
    if not np.isfinite(max_weight_threshold) or max_weight_threshold <= 0.0:
        raise ValueError("max_weight_threshold must be finite and positive")
    if not np.isfinite(min_overlap_fraction) or not 0.0 <= min_overlap_fraction <= 1.0:
        raise ValueError("min_overlap_fraction must be in [0, 1]")
    if not np.isfinite(min_action_coverage) or not 0.0 <= min_action_coverage <= 1.0:
        raise ValueError("min_action_coverage must be in [0, 1]")

    checks.append(
        GateCheck(
            "ess",
            bool(ope.ess >= min_ess and ope.ess_fraction >= min_ess_fraction),
            f"ESS={ope.ess:.2f} requires >= {min_ess:.2f} and ESS/n="
            f"{ope.ess_fraction:.4f} requires >= {min_ess_fraction:.4f} "
            "(configurable diagnostics)",
        )
    )

    if require_paired_baseline:
        paired_ok = all(name in ope.paired and ope.paired[name].paired for name in ("dr", "dros"))
        checks.append(
            GateCheck(
                "paired_baseline",
                paired_ok,
                "Paired baseline_action_match and baseline_predicted_rewards are required; "
                f"baseline_source={ope.baseline_source}",
            )
        )
        if paired_ok:
            dr_diff = ope.paired["dr"]
            dros_diff = ope.paired["dros"]
            checks.append(
                GateCheck(
                    "paired_ci_lower_above_threshold",
                    bool(dr_diff.ci_lower > gain and dros_diff.ci_lower > gain),
                    f"Paired DR lower CI={dr_diff.ci_lower:.6f}, paired DRos lower CI="
                    f"{dros_diff.ci_lower:.6f}; need both > {gain:.6f}",
                )
            )
        else:
            checks.append(
                GateCheck(
                    "paired_ci_lower_above_threshold",
                    False,
                    "Paired baseline data is required for a candidate-vs-baseline comparison",
                )
            )
    else:
        dr_ci = float(ope.estimators["dr"].ci_lower)
        dros_ci = float(ope.estimators["dros"].ci_lower)
        if baseline_value is None or not np.isfinite(baseline_value):
            checks.append(
                GateCheck(
                    "ci_lower_above_baseline",
                    False,
                    "baseline_value is required and must be finite",
                )
            )
        else:
            threshold = float(baseline_value) + gain
            checks.append(
                GateCheck(
                    "ci_lower_above_baseline",
                    bool(dr_ci > threshold and dros_ci > threshold),
                    f"DR lower CI={dr_ci:.6f}, DRos lower CI={dros_ci:.6f}; need both > "
                    f"{threshold:.6f}",
                )
            )

    support = ope.support
    support_ok = (
        support.support_violation_fraction <= max_support_violation_fraction
        and support.overlap_fraction >= min_overlap_fraction
        and support.action_coverage >= min_action_coverage
        and support.action_coverage > 0.0
    )
    checks.append(
        GateCheck(
            "overlap_support",
            support_ok,
            f"support violations={support.support_violations} ({support.support_violation_fraction:.4f} "
            f"<= {max_support_violation_fraction:.4f}); overlap fraction="
            f"{support.overlap_fraction:.4f} (>= {min_overlap_fraction:.4f}); "
            f"action coverage={support.action_coverage:.4f} (>= {min_action_coverage:.4f})",
        )
    )
    weight_ok = support.max_weight_clipped <= max_weight_threshold
    checks.append(
        GateCheck(
            "max_weight",
            weight_ok,
            f"max clipped weight={support.max_weight_clipped:.4f} requires <= "
            f"{max_weight_threshold:.4f}; raw max={support.max_weight_raw:.4f}",
        )
    )

    ref = _coerce_refutations(refutations)
    checks.append(
        GateCheck("placebo_refutation", bool(ref.placebo_passed), "Placebo treatment gate")
    )
    checks.append(GateCheck("rcc_refutation", bool(ref.rcc_passed), "Random common cause gate"))
    checks.append(
        GateCheck("subset_refutation", bool(ref.subset_passed), "80% subset stability gate")
    )

    if ece is None or not np.isfinite(ece):
        checks.append(
            GateCheck(
                "calibration_ece",
                False,
                "ECE was not provided; fail-closed policy blocks promotion",
            )
        )
    else:
        checks.append(
            GateCheck(
                "calibration_ece",
                bool(ece <= ece_threshold),
                f"ECE={ece:.4f} requires <= {ece_threshold:.4f}",
            )
        )

    if ope.network_interference_warning:
        interference_ok = bool(ope.cluster_aggregation_applied)
        if not require_clusters_for_spillover:
            interference_ok = True
        checks.append(
            GateCheck(
                "spillover_handled",
                interference_ok,
                "Spillover matrix W has non-zero off-diagonal weight; cluster-level aggregation "
                + ("was applied" if ope.cluster_aggregation_applied else "is required"),
            )
        )

    if max_segment_regression is not None:

        def _segment_diff(segment: Mapping[str, Any]) -> float:
            diff = segment.get("paired_dros_difference")
            if isinstance(diff, (int, float)) and np.isfinite(float(diff)):
                return float(diff)
            return float("-inf")

        if not ope.segments:
            segment_detail = "No segment diagnostics supplied; fail-closed"
            segment_ok = False
        else:
            undersized = [s for s in ope.segments if not s.get("eligible_for_gate")]
            failing_segments = [
                s
                for s in ope.segments
                if s.get("eligible_for_gate") and _segment_diff(s) < -float(max_segment_regression)
            ]
            passing_count = len(ope.segments) - len(undersized) - len(failing_segments)
            segment_ok = not undersized and not failing_segments
            segment_detail = (
                f"{passing_count}/{len(ope.segments)} supplied segments meet the minimum size "
                f"and paired DRos difference >= {-float(max_segment_regression):.6f}"
            )
            if undersized:
                labels = [s.get("segment") for s in undersized[:5]]
                segment_detail += f"; undersized segments fail closed: {labels}"
            if failing_segments:
                worst = min(failing_segments, key=_segment_diff)
                segment_detail += (
                    f"; worst segment {worst.get('segment')!r}="
                    f"{worst.get('paired_dros_difference')}"
                )
        checks.append(GateCheck("segment_safety", segment_ok, segment_detail))

    failed = [c.name for c in checks if not c.passed]
    return PromotionGateResult(passed=len(failed) == 0, checks=checks, failed_checks=failed)
