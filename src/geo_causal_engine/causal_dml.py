"""Double Machine Learning (DML) CATE Uplift Estimator, Spatial Spillover & Refutations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


def _ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, l2: float = 1.0) -> np.ndarray:
    x_tr = np.hstack([x_train, np.ones((x_train.shape[0], 1))])
    x_ev = np.hstack([x_eval, np.ones((x_eval.shape[0], 1))])
    eye = np.eye(x_tr.shape[1]) * l2
    eye[-1, -1] = 0.0
    w = np.linalg.solve(x_tr.T @ x_tr + eye, x_tr.T @ y_train)
    return x_ev @ w


@dataclass(frozen=True)
class CausalEstimate:
    ate: float
    cate: np.ndarray
    placebo_ate: float
    random_common_cause_ate: float
    subset_ate: float
    refutation_passed: bool


def estimate_dml_cate(
    features: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    spillover_treatment: np.ndarray | None = None,
    n_folds: int = 4,
    seed: int = 42,
) -> CausalEstimate:
    """Estimates orthogonalized ATE & linear heterogeneous CATE(X) via cross-fitted DML."""
    x = np.asarray(features, dtype=float)
    if spillover_treatment is not None:
        x = np.column_stack([x, np.asarray(spillover_treatment, dtype=float)])
    t = np.asarray(treatment, dtype=float)
    y = np.asarray(outcome, dtype=float)
    n = len(y)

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
        np.dot(t_res[sub_idx], y_res[sub_idx])
        / max(1e-9, np.dot(t_res[sub_idx], t_res[sub_idx]))
    )

    refuted_ok = (
        abs(placebo_ate) < max(0.15, 0.25 * abs(ate))
        and abs(rcc_ate - ate) < max(0.15, 0.25 * abs(ate))
        and abs(sub_ate - ate) < max(0.20, 0.35 * abs(ate))
    )

    return CausalEstimate(
        ate=round(ate, 4),
        cate=cate,
        placebo_ate=round(placebo_ate, 4),
        random_common_cause_ate=round(rcc_ate, 4),
        subset_ate=round(sub_ate, 4),
        refutation_passed=refuted_ok,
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
