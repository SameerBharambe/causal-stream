"""Double Machine Learning (DML) CATE Uplift Estimator, Spatial Spillover & Refutations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np


def robustness_value_from_partial_r2(partial_r2: float, *, q: float = 1.0) -> float:
    """Return the Cinelli-Hazlett style robustness value for reducing an effect by ``q``.

    Under the equal-partial-R2 sensitivity model, an unobserved confounder that
    explains a fraction ``R`` of the residual variance of both treatment and outcome
    (given observed covariates) changes the linear estimate by a factor governed by
    ``R^2 / (1 - R) = q^2 * R_yz / (1 - R_yz)``, where ``R_yz`` is the partial R2 of
    treatment with outcome. Solving for ``R`` gives
    ``0.5 * (sqrt(F^4 + 4 F^2) - F^2)`` with ``F^2 = q^2 * R_yz / (1 - R_yz)``.

    ``q=1`` is the minimum equal partial R2 needed to explain the estimate away
    (reduce its absolute value to zero); ``q=0.5`` is the value needed to reduce it
    by 50%. This is a linear-model sensitivity screen, not proof of unconfoundedness.
    """
    if not np.isfinite(partial_r2) or not 0.0 <= partial_r2 < 1.0:
        raise ValueError("partial_r2 must be finite in [0, 1)")
    if not np.isfinite(q) or not 0.0 < q <= 1.0:
        raise ValueError("q must be finite in (0, 1]")
    f2 = (q * q) * float(partial_r2) / max(1e-15, 1.0 - float(partial_r2))
    return float(0.5 * (np.sqrt(f2 * f2 + 4.0 * f2) - f2))


def e_value_for_standardized_effect(standardized_effect: float) -> float:
    """Approximate E-value for a continuous standardized mean difference.

    Uses the VanderWeele & Ding (2017) / Chinn (2000) approximate risk-ratio
    conversion ``RR ~= exp(0.91 * d)`` for a standardized effect ``d`` and the
    E-value formula ``E = RR + sqrt(RR * (RR - 1))``. It is a heuristic for a
    continuous outcome, not an exact E-value; the primary sensitivity output is
    the partial-R2 robustness value above.
    """
    if not np.isfinite(standardized_effect):
        raise ValueError("standardized_effect must be finite")
    d = abs(float(standardized_effect))
    if d <= 1e-15:
        return 1.0
    rr = float(np.exp(0.91 * d))
    return float(rr + np.sqrt(max(0.0, rr * (rr - 1.0))))


def _ridge_fit_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, l2: float = 1.0
) -> np.ndarray:
    x_tr = np.hstack([x_train, np.ones((x_train.shape[0], 1))])
    x_ev = np.hstack([x_eval, np.ones((x_eval.shape[0], 1))])
    eye = np.eye(x_tr.shape[1]) * l2
    eye[-1, -1] = 0.0
    w = np.linalg.solve(x_tr.T @ x_tr + eye, x_tr.T @ y_train)
    return x_ev @ w


@dataclass(frozen=True)
class CausalEstimate:
    """Double ML average treatment effect, uncertainty and refutation diagnostics.

    The standard error and confidence interval use the orthogonalized scalar DML
    influence function (optionally clustered). They are conditional on the fitted
    nuisances and do not prove unconfoundedness or real-world causal validity.
    """

    ate: float
    cate: np.ndarray
    placebo_ate: float
    random_common_cause_ate: float
    subset_ate: float
    refutation_passed: bool
    ate_se: float = 0.0
    ate_ci_low: float = 0.0
    ate_ci_high: float = 0.0
    n_clusters: int = 0
    sensitivity: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Serialize the estimate, uncertainty, refutations and sensitivity analysis."""
        return {
            "ate": self.ate,
            "ate_se": self.ate_se,
            "ate_ci_low": self.ate_ci_low,
            "ate_ci_high": self.ate_ci_high,
            "n_clusters": self.n_clusters,
            "cate": [round(float(value), 6) for value in self.cate.tolist()],
            "refutations": {
                "placebo_ate": self.placebo_ate,
                "random_common_cause_ate": self.random_common_cause_ate,
                "subset_ate": self.subset_ate,
                "refutation_passed": self.refutation_passed,
            },
            "sensitivity": dict(self.sensitivity),
        }


def estimate_dml_cate(
    features: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    spillover_treatment: np.ndarray | None = None,
    n_folds: int = 4,
    seed: int = 42,
    cluster_ids: Sequence[Any] | np.ndarray | None = None,
    confidence: float = 0.95,
) -> CausalEstimate:
    """Estimate orthogonalized ATE and linear CATE(X) via cross-fitted DML.

    ``cluster_ids`` enables a clustered sandwich standard error for the scalar
    ATE; without it rows are treated as independent clusters. This is a
    conditional uncertainty estimate, not evidence that treatment is unconfounded.
    """
    x = np.asarray(features, dtype=float)
    if spillover_treatment is not None:
        x = np.column_stack([x, np.asarray(spillover_treatment, dtype=float)])
    t = np.asarray(treatment, dtype=float)
    y = np.asarray(outcome, dtype=float)
    n = len(y)
    if x.ndim != 2 or t.ndim != 1 or y.ndim != 1 or len(x) != n or len(t) != n or n < 4:
        raise ValueError("features, treatment and outcome must share at least 4 rows")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("features, treatment and outcome must be finite")
    if not np.isfinite(confidence) or not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be finite in (0, 1)")
    if isinstance(cluster_ids, (str, bytes)):
        raise ValueError("cluster_ids must be a sequence of cluster labels")
    clusters: np.ndarray | None = None
    if cluster_ids is not None:
        raw_clusters = np.asarray(cluster_ids, dtype=object)
        if raw_clusters.ndim != 1 or len(raw_clusters) != n:
            raise ValueError("cluster_ids must have one entry per row")
        _, clusters = np.unique(raw_clusters.astype(str), return_inverse=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    y_res = np.zeros(n, dtype=float)
    t_res = np.zeros(n, dtype=float)

    folds = np.array_split(perm, n_folds)
    for idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        y_hat = _ridge_fit_predict(x[mask], y[mask], x[idx], l2=1.0)
        t_hat = _ridge_fit_predict(x[mask], t[mask], x[idx], l2=1.0)
        y_res[idx] = y[idx] - y_hat
        t_res[idx] = t[idx] - t_hat

    # Heterogeneous effect model: y_res ~ t_res * (theta_0 + theta_1^T X_norm)
    x_norm = (x - x.mean(axis=0)) / np.maximum(1e-6, x.std(axis=0))
    design = np.column_stack([t_res, x_norm * t_res[:, None]])
    eye = np.eye(design.shape[1]) * 1e-2
    theta = np.linalg.solve(design.T @ design + eye, design.T @ y_res)

    cate = theta[0] + x_norm @ theta[1:]
    ate = float(np.mean(cate))

    # Orthogonalized scalar-score influence function for the partially linear ATE.
    t_ss = float(np.dot(t_res, t_res))
    y_ss = float(np.dot(y_res, y_res))
    theta_plr = float(np.dot(t_res, y_res) / max(1e-12, t_ss))
    psi = t_res * (y_res - theta_plr * t_res) / max(1e-12, t_ss)
    if clusters is None:
        cluster_count = n
        psi_sq_sum = float(np.dot(psi, psi))
        small_sample = float(n / max(1, n - 1))
    else:
        cluster_count = int(clusters.max()) + 1
        sums = np.bincount(clusters, weights=psi, minlength=cluster_count)
        psi_sq_sum = float(np.dot(sums, sums))
        small_sample = float(cluster_count / (cluster_count - 1)) if cluster_count > 1 else 1.0
    # psi already divides by sum(t_res^2), so sum(psi) equals theta_hat minus theta;
    # the variance of that sum is sum(psi^2), or sum over clusters of (sum psi)^2.
    variance = small_sample * psi_sq_sum
    ate_se = float(np.sqrt(max(0.0, variance)))
    critical = NormalDist().inv_cdf(0.5 + float(confidence) / 2.0)
    ate_ci_low = ate - critical * ate_se
    ate_ci_high = ate + critical * ate_se

    # Sensitivity analysis for unobserved confounding (linear-model screen):
    # partial R2 of treatment with outcome on the orthogonalized residuals, the
    # equal-partial-R2 robustness value (Cinelli-Hazlett form) and an approximate
    # E-value for the standardized effect. These assume a linear, unconfounded-in-
    # observed-covariates DGP and are diagnostic only; clustering affects the SE/CI
    # but not the residual partial R2 used by the robustness value.
    if y_ss > 1e-15:
        partial_r2 = float(min(0.999999, max(0.0, (theta_plr * theta_plr * t_ss) / y_ss)))
    else:
        partial_r2 = 0.0
    residual_sd = float(np.std(y_res - theta_plr * t_res, ddof=1)) if n > 1 else 0.0
    standardized_effect = float(ate / residual_sd) if residual_sd > 1e-12 else 0.0
    robustness_q100 = robustness_value_from_partial_r2(partial_r2, q=1.0)
    robustness_q50 = robustness_value_from_partial_r2(partial_r2, q=0.5)
    e_value_approx = e_value_for_standardized_effect(standardized_effect)
    clustered_t = float(ate / ate_se) if ate_se > 1e-12 else None
    sensitivity: dict[str, Any] = {
        "assumptions": [
            "linear outcome and treatment nuisance models after observed covariates",
            "an unobserved confounder affects treatment and outcome with equal partial R2",
            "robustness value is a screen, not a proof of unconfoundedness",
            "clustered SE changes the t statistic/CI but not the residual partial R2",
        ],
        "theta_partial_linear": round(theta_plr, 6),
        "ate_reported": round(ate, 4),
        "residual_outcome_sd": round(residual_sd, 6),
        "standardized_effect": round(standardized_effect, 6),
        "partial_r2_treatment_outcome": round(partial_r2, 6),
        "robustness_value_q100": round(robustness_q100, 6),
        "robustness_value_q50": round(robustness_q50, 6),
        "robustness_value_definition": (
            "minimum equal partial R2 of an unobserved confounder with treatment and "
            "outcome (given observed covariates) to reduce the absolute estimate by "
            "q*100% (q100 explains it away; q50 halves it)"
        ),
        "e_value_approximate_continuous": round(e_value_approx, 6),
        "e_value_note": (
            "approximate E-value from the standardized effect via RR ~= exp(0.91*d); "
            "heuristic for continuous outcomes, not an exact risk-ratio E-value"
        ),
        "clustered_t_stat": None if clustered_t is None else round(clustered_t, 6),
    }

    # Refutation 1: Placebo treatment (shuffled T should yield ~0 ATE).
    t_placebo = rng.permutation(t)
    placebo_res = t_placebo - _ridge_fit_predict(x, t_placebo, x, l2=1.0)
    placebo_ate = float(np.dot(placebo_res, y_res) / max(1e-9, np.dot(placebo_res, placebo_res)))

    # Refutation 2: Adding an irrelevant random common cause should barely change ATE.
    x_aug = np.column_stack([x, rng.normal(0.0, 1.0, size=n)])
    y_res_aug = y - _ridge_fit_predict(x_aug, y, x_aug, l2=1.0)
    t_res_aug = t - _ridge_fit_predict(x_aug, t, x_aug, l2=1.0)
    rcc_ate = float(np.dot(t_res_aug, y_res_aug) / max(1e-9, np.dot(t_res_aug, t_res_aug)))

    # Refutation 3: 80% random subset stability.
    sub_idx = rng.choice(n, size=int(0.8 * n), replace=False)
    sub_ate = float(
        np.dot(t_res[sub_idx], y_res[sub_idx]) / max(1e-9, np.dot(t_res[sub_idx], t_res[sub_idx]))
    )

    refuted_ok = (
        abs(placebo_ate) < max(0.15, 0.25 * abs(ate))
        and abs(rcc_ate - ate) < max(0.15, 0.25 * abs(ate))
        and abs(sub_ate - ate) < max(0.20, 0.35 * abs(ate))
    )
    sensitivity["refutation_passed"] = bool(refuted_ok)

    return CausalEstimate(
        ate=round(ate, 4),
        cate=cate,
        placebo_ate=round(placebo_ate, 4),
        random_common_cause_ate=round(rcc_ate, 4),
        subset_ate=round(sub_ate, 4),
        refutation_passed=refuted_ok,
        ate_se=round(ate_se, 6),
        ate_ci_low=round(ate_ci_low, 4),
        ate_ci_high=round(ate_ci_high, 4),
        n_clusters=cluster_count,
        sensitivity=sensitivity,
    )


def uplift_auuc(treatment: np.ndarray, outcome: np.ndarray, predicted_cate: np.ndarray) -> float:
    """Computes normalized Area Under the Uplift Curve (AUUC / Qini-style area)."""
    order = np.argsort(-predicted_cate)
    t_sorted = treatment[order]
    y_sorted = outcome[order]

    cum_t = np.cumsum(t_sorted)
    cum_c = np.cumsum(1.0 - t_sorted)
    cum_y_t = np.cumsum(y_sorted * t_sorted)
    cum_y_c = np.cumsum(y_sorted * (1.0 - t_sorted))

    rate_t = np.divide(cum_y_t, np.maximum(1.0, cum_t))
    rate_c = np.divide(cum_y_c, np.maximum(1.0, cum_c))
    uplift_curve = (rate_t - rate_c) * (np.arange(1, len(y_sorted) + 1) / len(y_sorted))
    return round(float(np.mean(uplift_curve)), 4)


def qini_curve(
    treatment: np.ndarray, outcome: np.ndarray, predicted_cate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return cumulative population fractions and the Qini curve (incremental conversions)."""
    t = np.asarray(treatment, dtype=float).reshape(-1)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    p = np.asarray(predicted_cate, dtype=float).reshape(-1)
    if len(t) == 0 or t.shape != y.shape or y.shape != p.shape:
        raise ValueError("treatment, outcome and predicted_cate must have equal non-zero length")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("Qini inputs must be finite")
    order = np.argsort(-p, kind="stable")
    t_sorted = t[order]
    y_sorted = y[order]
    cum_t = np.cumsum(t_sorted)
    cum_c = np.cumsum(1.0 - t_sorted)
    cum_y_t = np.cumsum(y_sorted * t_sorted)
    cum_y_c = np.cumsum(y_sorted * (1.0 - t_sorted))
    treated_rate = np.divide(cum_y_t, np.maximum(1.0, cum_t))
    control_rate = np.divide(cum_y_c, np.maximum(1.0, cum_c))
    # Scale control outcomes to the number of treated users at each prefix.
    qini = cum_y_t - cum_y_c * np.divide(cum_t, np.maximum(1.0, cum_c))
    _ = treated_rate, control_rate
    fractions = np.arange(1, len(t_sorted) + 1, dtype=float) / len(t_sorted)
    return fractions, qini


def qini_coefficient(
    treatment: np.ndarray, outcome: np.ndarray, predicted_cate: np.ndarray
) -> float:
    """Normalized area between the model Qini curve and the random-targeting diagonal."""
    fractions, qini = qini_curve(treatment, outcome, predicted_cate)
    if len(fractions) < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        area = float(np.trapezoid(qini, fractions))
    else:  # pragma: no cover - numpy < 2 fallback
        area = float(np.trapz(qini, fractions))  # type: ignore[attr-defined]
    random_area = 0.5 * float(qini[-1])
    denom = max(abs(random_area), 1e-9)
    return round((area - random_area) / denom, 4)
