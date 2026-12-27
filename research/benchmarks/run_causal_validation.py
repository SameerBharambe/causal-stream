#!/usr/bin/env python3
"""Synthetic causal calibration and OPE cross-check evidence.

All evidence in this script is controlled synthetic or mathematical-fixture
evidence. It validates estimator implementation behavior (bias, SE scaling,
clustered coverage, overlap/ESS diagnostics and agreement with Open Bandit
Pipeline) and is not real-world causal proof.

Usage:
    .venv/bin/python research/benchmarks/run_causal_validation.py
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from causal_stream.bandits import (  # noqa: E402
    binary_calibration_diagnostics,
    propensity_overlap_diagnostics,
    validate_action_distribution,
)
from causal_stream.causal_dml import (  # noqa: E402
    estimate_dml_cate,
    qini_coefficient,
    uplift_auuc,
)
from causal_stream.recsys_ranker import evaluate_ope  # noqa: E402
from causal_stream.slate_ope import evaluate_slate_ope  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "acceptance" / "release-readiness-20261225" / "causal_validation.json"
SEEDS = (7, 13, 42, 101, 2026)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _run_dml_scenario(
    name: str,
    *,
    reps: int,
    n: int,
    n_clusters: int,
    true_ate: float,
    heterogeneity: float,
    nonlinear: bool,
    seed: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for rep in range(reps):
        rng = np.random.default_rng(seed + rep * 997)
        clusters = np.repeat(np.arange(n_clusters), n // n_clusters)
        cluster_effect = rng.normal(0.0, 1.0, size=n_clusters)[clusters]
        treatment_cluster = rng.normal(0.0, 1.0, size=n_clusters)[clusters]
        x = rng.normal(size=(n, 3))
        if nonlinear:
            t = 0.8 * np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.8 * treatment_cluster
            t += rng.normal(0.0, 0.4, size=n)
            cate_true = true_ate + heterogeneity * x[:, 0]
            y = (
                cate_true * t
                + 0.9 * np.sin(x[:, 0]) * x[:, 2]
                + 0.6 * x[:, 1] ** 2
                + 0.8 * cluster_effect
                + rng.normal(0.0, 0.5, size=n)
            )
            true_cate_values = cate_true
            cate_corr = None
        else:
            t = 0.6 * x[:, 0] - 0.4 * x[:, 1] + 0.8 * treatment_cluster
            t += rng.normal(0.0, 0.4, size=n)
            cate_true = true_ate + heterogeneity * x[:, 0]
            y = (
                cate_true * t
                + 0.8 * x[:, 0]
                + 0.5 * x[:, 1]
                + 0.8 * cluster_effect
                + rng.normal(0.0, 0.5, size=n)
            )
            true_cate_values = cate_true
            cate_corr = None
        true_ate_rep = float(np.mean(true_cate_values))
        naive = estimate_dml_cate(x, t, y, n_folds=4, seed=500 + rep)
        clustered = estimate_dml_cate(x, t, y, n_folds=4, seed=500 + rep, cluster_ids=clusters)
        if heterogeneity != 0.0 and cate_corr is None:
            cate_corr = float(np.corrcoef(clustered.cate, true_cate_values)[0, 1])
        rows.append(
            {
                "true_ate_rep": true_ate_rep,
                "ate_naive": naive.ate,
                "se_naive": naive.ate_se,
                "cover_naive": naive.ate_ci_low <= true_ate_rep <= naive.ate_ci_high,
                "ate_clustered": clustered.ate,
                "se_clustered": clustered.ate_se,
                "cover_clustered": clustered.ate_ci_low <= true_ate_rep <= clustered.ate_ci_high,
                "placebo_ate": clustered.placebo_ate,
                "rcc_ate": clustered.random_common_cause_ate,
                "subset_ate": clustered.subset_ate,
                "refutation_passed": clustered.refutation_passed,
                "n_clusters": clustered.n_clusters,
                "cate_corr": cate_corr,
                "sensitivity": dict(clustered.sensitivity),
                "partial_r2_treatment_outcome": float(
                    clustered.sensitivity.get("partial_r2_treatment_outcome", 0.0)
                ),
                "robustness_value_q100": float(
                    clustered.sensitivity.get("robustness_value_q100", 0.0)
                ),
                "robustness_value_q50": float(
                    clustered.sensitivity.get("robustness_value_q50", 0.0)
                ),
                "e_value_approximate_continuous": float(
                    clustered.sensitivity.get("e_value_approximate_continuous", 0.0)
                ),
                "clustered_t_stat": clustered.sensitivity.get("clustered_t_stat"),
            }
        )
    ates = [row["ate_clustered"] for row in rows]
    naive_ates = [row["ate_naive"] for row in rows]
    errors = [row["ate_clustered"] - row["true_ate_rep"] for row in rows]
    naive_errors = [row["ate_naive"] - row["true_ate_rep"] for row in rows]
    empirical_sd = float(np.std(errors, ddof=1))
    mean_se = float(np.mean([row["se_clustered"] for row in rows]))
    naive_mean_se = float(np.mean([row["se_naive"] for row in rows]))
    corr_values = [row["cate_corr"] for row in rows if row["cate_corr"] is not None]
    rv100_values = [row["robustness_value_q100"] for row in rows]
    rv50_values = [row["robustness_value_q50"] for row in rows]
    partial_r2_values = [row["partial_r2_treatment_outcome"] for row in rows]
    e_values = [row["e_value_approximate_continuous"] for row in rows]
    clustered_t_values = [
        abs(float(row["clustered_t_stat"])) for row in rows if row["clustered_t_stat"] is not None
    ]
    return {
        "name": name,
        "reps": reps,
        "rows_per_rep": n,
        "clusters": n_clusters,
        "heterogeneity_slope": heterogeneity,
        "nonlinear_confounding": nonlinear,
        "true_ate": true_ate,
        "clustered": {
            "mean": float(np.mean(ates)),
            "bias": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(np.square(errors)))),
            "true_value": float(true_ate),
            "empirical_sd": empirical_sd,
            "mean_se": mean_se,
            "se_to_empirical_sd_ratio": (
                float(mean_se / empirical_sd) if empirical_sd > 0 else None
            ),
            "ci_coverage": float(np.mean([row["cover_clustered"] for row in rows])),
            "refutation_pass_rate": float(np.mean([row["refutation_passed"] for row in rows])),
            "mean_abs_placebo": float(np.mean([abs(row["placebo_ate"]) for row in rows])),
            "mean_abs_rcc_delta": float(
                np.mean([abs(row["rcc_ate"] - row["ate_clustered"]) for row in rows])
            ),
            "mean_abs_subset_delta": float(
                np.mean([abs(row["subset_ate"] - row["ate_clustered"]) for row in rows])
            ),
        },
        "sensitivity": {
            "mean_partial_r2_treatment_outcome": float(np.mean(partial_r2_values)),
            "mean_robustness_value_q100": float(np.mean(rv100_values)),
            "min_robustness_value_q100": float(np.min(rv100_values)),
            "max_robustness_value_q100": float(np.max(rv100_values)),
            "mean_robustness_value_q50": float(np.mean(rv50_values)),
            "mean_e_value_approximate_continuous": float(np.mean(e_values)),
            "mean_abs_clustered_t_stat": (
                float(np.mean(clustered_t_values)) if clustered_t_values else None
            ),
            "assumptions": rows[0]["sensitivity"].get("assumptions", []) if rows else [],
        },
        "naive_independent_rows": {
            "mean": float(np.mean(naive_ates)),
            "bias": float(np.mean(naive_errors)),
            "rmse": float(np.sqrt(np.mean(np.square(naive_errors)))),
            "true_value": float(true_ate),
            "empirical_sd": float(np.std(naive_errors, ddof=1)),
            "mean_se": naive_mean_se,
            "ci_coverage": float(np.mean([row["cover_naive"] for row in rows])),
        },
        "cate_pearson_vs_true": (
            {
                "mean": float(np.mean(corr_values)),
                "min": float(np.min(corr_values)),
                "max": float(np.max(corr_values)),
            }
            if corr_values
            else None
        ),
    }


def _generate_logged_bandit(
    seed: int,
    *,
    n_rows: int = 1000,
    misspec_sigma: float = 0.05,
    temperature: float = 1.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_actions = 5
    context = rng.normal(size=(n_rows, 2))
    action_effects = np.array([-0.35, 0.1, 0.55, 0.9, 0.2])
    context_weights = np.array(
        [[0.45, -0.2], [-0.15, 0.35], [0.2, 0.25], [-0.3, 0.4], [0.1, -0.35]]
    )
    behavior_logits = (context @ context_weights.T * 0.6 + action_effects * 0.4) * temperature
    behavior_probs = _softmax(behavior_logits)
    actions = np.asarray(
        [rng.choice(n_actions, p=behavior_probs[i]) for i in range(n_rows)], dtype=np.int64
    )
    propensities = behavior_probs[np.arange(n_rows), actions]
    true_logits = (
        context @ np.array([[0.6, -0.3], [-0.2, 0.5], [0.3, 0.4], [0.55, 0.45], [0.15, -0.25]]).T
        + action_effects
    )
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    rewards = rng.binomial(1, true_probs[np.arange(n_rows), actions]).astype(np.float64)
    preference = np.array([0.0, 0.2, 0.6, 0.9, 0.1])
    target_logits = (
        context @ np.array([[0.3, 0.1], [-0.1, 0.25], [0.15, 0.2], [0.2, 0.35], [-0.2, 0.1]]).T
        + preference
    )
    target_probs = _softmax(target_logits)
    q_hat = np.clip(true_probs + rng.normal(0.0, misspec_sigma, size=true_probs.shape), 0.02, 0.98)
    return {
        "context": context,
        "actions": actions,
        "propensities": propensities,
        "rewards": rewards,
        "target_probs": target_probs,
        "target_action_prob": target_probs[np.arange(n_rows), actions],
        "behavior_probs": behavior_probs,
        "true_probs": true_probs,
        "q_hat": q_hat,
        "target_hat": np.sum(target_probs * q_hat, axis=1),
        "logged_hat": q_hat[np.arange(n_rows), actions],
        "true_policy_value": float(np.mean(np.sum(target_probs * true_probs, axis=1))),
    }


def _obp_reference(
    fixture: dict[str, np.ndarray],
    *,
    clip_min: float = 0.05,
    shrinkage: float = 10.0,
    switch_tau: float = 10.0,
) -> dict[str, float]:
    from obp.ope import (
        DirectMethod,
        DoublyRobust,
        DoublyRobustWithShrinkage,
        InverseProbabilityWeighting,
        SelfNormalizedInverseProbabilityWeighting,
        SwitchDoublyRobust,
    )

    rewards = fixture["rewards"]
    actions = fixture["actions"]
    pscore = np.clip(fixture["propensities"], clip_min, 1.0)
    target_probs = fixture["target_probs"]
    q_hat = fixture["q_hat"]
    action_dist = target_probs[:, :, None]
    estimated_rewards = q_hat[:, :, None]

    def scalar(value: Any) -> float:
        return float(np.asarray(value).ravel()[0])

    return {
        "ips": scalar(
            InverseProbabilityWeighting().estimate_policy_value(
                rewards, actions, pscore, action_dist
            )
        ),
        "snips": scalar(
            SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(
                rewards, actions, pscore, action_dist
            )
        ),
        "dm": scalar(DirectMethod().estimate_policy_value(action_dist, estimated_rewards)),
        "dr": scalar(
            DoublyRobust().estimate_policy_value(
                rewards, actions, pscore, action_dist, estimated_rewards
            )
        ),
        "dros": scalar(
            DoublyRobustWithShrinkage(lambda_=shrinkage).estimate_policy_value(
                rewards, actions, pscore, action_dist, estimated_rewards
            )
        ),
        "switch": scalar(
            SwitchDoublyRobust(tau=switch_tau).estimate_policy_value(
                rewards, actions, pscore, action_dist, estimated_rewards
            )
        ),
    }


def _run_ope_scenario(
    *,
    misspec_sigma: float,
    temperature: float,
    seeds: tuple[int, ...],
    clip_min: float = 0.05,
    support_floor: float = 0.01,
    background_rows: int = 1000,
) -> dict[str, Any]:
    estimator_names = ("ips", "snips", "dr", "dros", "switch")
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        fixture = _generate_logged_bandit(
            seed, n_rows=background_rows, misspec_sigma=misspec_sigma, temperature=temperature
        )
        result = evaluate_ope(
            fixture["rewards"],
            fixture["propensities"],
            fixture["logged_hat"],
            fixture["target_action_prob"],
            target_predicted_rewards=fixture["target_hat"],
            logged_predicted_rewards=fixture["logged_hat"],
            clip_min=clip_min,
            clip_max=1.0,
            shrinkage=10.0,
            switch_threshold=10.0,
            support_floor=support_floor,
            n_bootstrap=50,
            seed=seed + 11,
        )
        obp = _obp_reference(fixture, clip_min=clip_min)
        cs = {name: float(report.value) for name, report in result.estimators.items()}
        cs["dm"] = float(np.mean(fixture["target_hat"]))
        deltas = {name: abs(cs[name] - obp[name]) for name in obp}
        calibration = binary_calibration_diagnostics(
            np.clip(fixture["logged_hat"], 0.0, 1.0), fixture["rewards"], n_bins=10
        )
        overlap_diag = propensity_overlap_diagnostics(
            fixture["propensities"],
            indicator=fixture["target_action_prob"],
            clip_min=clip_min,
            clip_max=1.0,
            overlap_floor=support_floor,
            ess_fraction_min=0.1,
            max_weight_threshold=100.0,
        )
        merged_warnings = list(result.warnings)
        for warning in overlap_diag["warnings"]:
            if warning not in merged_warnings:
                merged_warnings.append(warning)
        row: dict[str, Any] = {
            "seed": seed,
            "true_value": fixture["true_policy_value"],
            "obp": obp,
            "causalstream": cs,
            "max_abs_delta_vs_obp": float(max(deltas.values())),
            "ess": float(result.ess),
            "ess_fraction": float(result.ess_fraction),
            "warnings": merged_warnings,
            "estimator_contract_warnings": list(result.warnings),
            "overlap_diagnostics": overlap_diag,
            "reward_model_calibration": calibration,
            "support": result.support.as_dict(),
            "estimators": {name: report.as_dict() for name, report in result.estimators.items()},
            "sensitivity": result.sensitivity.as_dict(),
            "input_contract": result.input_contract,
        }
        rows.append(row)
    summary: dict[str, Any] = {
        "misspecification_sigma": misspec_sigma,
        "behavior_temperature": temperature,
        "clip_min": clip_min,
        "support_floor": support_floor,
        "seeds": list(seeds),
        "rows_per_seed": background_rows,
        "estimators": {},
        "max_abs_delta_vs_obp": float(max(row["max_abs_delta_vs_obp"] for row in rows)),
        "obp_comparison_note": (
            "OBP reference receives the same behavior-propensity clipping "
            "(clip_min, upper 1.0) as CausalStream, so deltas compare the same estimand."
        ),
        "mean_ess_fraction": float(np.mean([row["ess_fraction"] for row in rows])),
        "min_ess_fraction": float(np.min([row["ess_fraction"] for row in rows])),
        "support_violation_fraction_mean": float(
            np.mean([row["support"]["support_violation_fraction"] for row in rows])
        ),
        "warning_scenarios": int(sum(1 for row in rows if row["warnings"])),
        "max_weight_raw_mean": float(np.mean([row["support"]["max_weight_raw"] for row in rows])),
        "max_weight_clipped_mean": float(
            np.mean([row["support"]["max_weight_clipped"] for row in rows])
        ),
        "dm_bias": float(np.mean([row["causalstream"]["dm"] - row["true_value"] for row in rows])),
        "dm_rmse": float(
            np.sqrt(np.mean([(row["causalstream"]["dm"] - row["true_value"]) ** 2 for row in rows]))
        ),
        "reward_model_calibration": {
            "brier_mean": float(
                np.mean([row["reward_model_calibration"]["brier"] for row in rows])
            ),
            "log_loss_mean": float(
                np.mean([row["reward_model_calibration"]["log_loss"] for row in rows])
            ),
            "ece_mean": float(np.mean([row["reward_model_calibration"]["ece"] for row in rows])),
            "mce_mean": float(np.mean([row["reward_model_calibration"]["mce"] for row in rows])),
        },
        "overlap_diagnostics": {
            "status_counts": {
                status: int(
                    sum(1 for row in rows if row["overlap_diagnostics"]["status"] == status)
                )
                for status in ("ok", "warning", "fail")
            },
            "clipped_fraction_mean": float(
                np.mean([row["overlap_diagnostics"]["clipped_fraction"] for row in rows])
            ),
            "floor_violation_fraction_mean": float(
                np.mean([row["overlap_diagnostics"]["floor_violation_fraction"] for row in rows])
            ),
            "overlap_fraction_mean": float(
                np.mean([row["overlap_diagnostics"]["overlap_fraction"] for row in rows])
            ),
        },
    }
    for name in estimator_names:
        values = [row["causalstream"][name] for row in rows]
        true_values = [row["true_value"] for row in rows]
        biases = [value - true for value, true in zip(values, true_values, strict=True)]
        coverage = [
            row["estimators"][name]["ci_lower"]
            <= row["true_value"]
            <= row["estimators"][name]["ci_upper"]
            for row in rows
        ]
        summary["estimators"][name] = {
            "mean": float(np.mean(values)),
            "bias": float(np.mean(biases)),
            "rmse": float(np.sqrt(np.mean(np.square(biases)))),
            "ci_coverage": float(np.mean(coverage)),
            "mean_std": float(np.mean([row["estimators"][name]["std"] for row in rows])),
            "obp_max_abs_delta": float(
                max(abs(row["causalstream"][name] - row["obp"][name]) for row in rows)
            ),
        }
    return summary


def _run_uplift_synthetic(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = 5000
    x = rng.normal(size=(n, 2))
    propensity = np.clip(1.0 / (1.0 + np.exp(-(0.4 * x[:, 0] - 0.3 * x[:, 1]))), 0.1, 0.9)
    treatment = (rng.random(n) < propensity).astype(np.int64)
    true_uplift = 0.12 + 0.18 * x[:, 0]
    base_score = 0.2 + 0.08 * x[:, 1]
    outcome = (rng.random(n) < np.clip(base_score + true_uplift * treatment, 0.01, 0.99)).astype(
        np.int64
    )
    predicted = true_uplift + rng.normal(0.0, 0.05, size=n)
    random_predicted = rng.normal(size=n)
    return {
        "seed": seed,
        "rows": n,
        "true_ate": float(np.mean(true_uplift)),
        "auuc_oracle_cate": float(uplift_auuc(treatment, outcome, true_uplift)),
        "auuc_noisy_oracle_cate": float(uplift_auuc(treatment, outcome, predicted)),
        "auuc_random_scores": float(uplift_auuc(treatment, outcome, random_predicted)),
        "qini_oracle_cate": float(qini_coefficient(treatment, outcome, true_uplift)),
        "qini_noisy_oracle_cate": float(qini_coefficient(treatment, outcome, predicted)),
        "qini_random_scores": float(qini_coefficient(treatment, outcome, random_predicted)),
    }


def _run_contextual_ope_fixture() -> dict[str, Any]:
    """Exact finite-population contextual OPE fixture with analytic policy value.

    Two contexts (equiprobable), two actions, context-dependent behavior and target
    policies and rational reward probabilities. The replicated population matches
    the joint distribution exactly, so every estimator has an exact expectation
    that can be checked against an independent closed-form implementation.
    """
    behavior = {(0, 0): 0.20, (0, 1): 0.80, (1, 0): 0.70, (1, 1): 0.30}
    target = {(0, 0): 0.80, (0, 1): 0.20, (1, 0): 0.30, (1, 1): 0.70}
    true_q = {(0, 0): 0.90, (0, 1): 0.10, (1, 0): 0.20, (1, 1): 0.80}
    reward_rows: list[float] = []
    propensity_rows: list[float] = []
    match_rows: list[float] = []
    target_hat_rows: list[float] = []
    logged_hat_rows: list[float] = []
    for context in (0, 1):
        target_by_action = [target[(context, 0)], target[(context, 1)]]
        target_direct = sum(target_by_action[a] * true_q[(context, a)] for a in (0, 1))
        for action in (0, 1):
            n_cells = int(round(10000 * 0.5 * behavior[(context, action)]))
            ones = int(round(n_cells * true_q[(context, action)]))
            reward_rows.extend([1.0] * ones)
            reward_rows.extend([0.0] * (n_cells - ones))
            propensity_rows.extend([behavior[(context, action)]] * n_cells)
            match_rows.extend([target[(context, action)]] * n_cells)
            target_hat_rows.extend([target_direct] * n_cells)
            logged_hat_rows.extend([true_q[(context, action)]] * n_cells)
    rewards = np.asarray(reward_rows, dtype=np.float64)
    propensities = np.asarray(propensity_rows, dtype=np.float64)
    action_match = np.asarray(match_rows, dtype=np.float64)
    target_hat = np.asarray(target_hat_rows, dtype=np.float64)
    logged_hat = np.asarray(logged_hat_rows, dtype=np.float64)
    target_policy_rows = [[target[(c, 0)], target[(c, 1)]] for c in (0, 1)]
    validated_distribution = validate_action_distribution(target_policy_rows)
    true_value = float(
        sum(0.5 * sum(target[(c, a)] * true_q[(c, a)] for a in (0, 1)) for c in (0, 1))
    )
    weights = action_match / propensities
    closed_form = {
        "true_target_policy_value": true_value,
        "ips": float(np.mean(weights * rewards)),
        "snips": float(np.sum(weights * rewards) / np.sum(weights)),
        "dm": float(np.mean(target_hat)),
        "dr": float(np.mean(target_hat + weights * (rewards - logged_hat))),
        "switch": float(
            np.mean(target_hat + np.where(weights <= 100.0, weights, 0.0) * (rewards - logged_hat))
        ),
        "dros": float(
            np.mean(target_hat + (10.0 * weights / (weights**2 + 10.0)) * (rewards - logged_hat))
        ),
    }
    result = evaluate_ope(
        rewards,
        propensities,
        logged_hat,
        action_match,
        target_predicted_rewards=target_hat,
        logged_predicted_rewards=logged_hat,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=100.0,
        support_floor=0.05,
        n_bootstrap=50,
        seed=17,
        min_segment_size=10,
    )
    estimates = {name: float(report.value) for name, report in result.estimators.items()}
    deltas = {
        name: abs(estimates[name] - closed_form[name])
        for name in ("ips", "snips", "dr", "switch", "dros")
    }
    deltas["dm"] = abs(float(np.mean(target_hat)) - closed_form["dm"])
    return {
        "rows": int(len(rewards)),
        "contexts": 2,
        "actions": 2,
        "target_distribution_validated": bool(np.allclose(validated_distribution.sum(axis=1), 1.0)),
        "closed_form": {key: round(value, 10) for key, value in closed_form.items()},
        "causalstream": {key: round(value, 10) for key, value in estimates.items()},
        "max_abs_delta": float(max(deltas.values())),
        "deltas": {key: float(value) for key, value in deltas.items()},
        "matches_closed_form": bool(max(deltas.values()) < 1e-9),
        "support": result.support.as_dict(),
        "warnings": list(result.warnings),
    }


def _obp_slate_reference(
    slates: list[list[int]],
    rewards: list[list[float]],
    behavior_item: np.ndarray,
    target_item: np.ndarray,
    behavior_cascade: np.ndarray,
    target_cascade: np.ndarray,
) -> dict[str, Any]:
    """Compare IIPS/RIPS with Open Bandit Pipeline's slate estimators if installed."""
    try:
        from obp.ope import SlateIndependentIPS, SlateRewardInteractionIPS
    except Exception as exc:  # pragma: no cover - optional dependency path
        return {"error": f"obp slate import failed: {exc}"}
    n_slates = len(slates)
    length = len(slates[0])
    slate_id = np.repeat(np.arange(n_slates, dtype=np.int64), length)
    position = np.tile(np.arange(length, dtype=np.int64), n_slates)
    reward_flat = np.asarray(rewards, dtype=np.float64).reshape(-1)
    try:
        iips = SlateIndependentIPS(len_list=length).estimate_policy_value(
            slate_id=slate_id,
            reward=reward_flat,
            position=position,
            pscore_item_position=behavior_item.reshape(-1),
            evaluation_policy_pscore_item_position=target_item.reshape(-1),
        )
        rips = SlateRewardInteractionIPS(len_list=length).estimate_policy_value(
            slate_id=slate_id,
            reward=reward_flat,
            position=position,
            pscore_cascade=behavior_cascade.reshape(-1),
            evaluation_policy_pscore_cascade=target_cascade.reshape(-1),
        )
        return {
            "iips": float(np.asarray(iips).ravel()[0]),
            "rips": float(np.asarray(rips).ravel()[0]),
        }
    except Exception as exc:  # pragma: no cover - optional dependency path
        return {"error": str(exc)}


def _run_slate_ope_fixture() -> dict[str, Any]:
    """Closed-form and OBP cross-check for slate IIPS, RIPS and Cascade-DR."""
    slates = [[0, 1], [1, 0], [0, 2], [2, 1]]
    rewards = [[1.0, 0.5], [0.2, 1.0], [0.8, 0.0], [0.4, 0.6]]
    behavior_item = np.asarray([[0.5, 0.4], [0.5, 0.6], [0.3, 0.5], [0.4, 0.7]])
    target_item = np.asarray([[1.0, 0.8], [1.0, 0.9], [0.9, 1.0], [0.8, 1.0]])
    # Cascade prefix probabilities must be non-increasing within each slate (OBP check).
    behavior_cascade = np.asarray([[0.5, 0.25], [0.5, 0.2], [0.4, 0.16], [0.4, 0.12]])
    target_cascade = np.asarray([[1.0, 0.8], [0.9, 0.72], [0.8, 0.6], [1.0, 0.7]])
    q_observed = np.asarray([[0.2, 0.1], [0.1, 0.3], [0.3, 0.0], [0.1, 0.2]])
    q_expected = np.asarray([[0.6, 0.3], [0.5, 0.4], [0.4, 0.2], [0.3, 0.4]])
    reward_array = np.asarray(rewards, dtype=np.float64)
    iips_weights = target_item / behavior_item
    cascade_weights = target_cascade / behavior_cascade
    shifted = np.roll(cascade_weights, 1, axis=1)
    shifted[:, 0] = 1.0
    closed_form = {
        "iips": float(np.mean(np.sum(iips_weights * reward_array, axis=1))),
        "rips": float(np.mean(np.sum(cascade_weights * reward_array, axis=1))),
        "cascade_dr": float(
            np.mean(
                np.sum(
                    cascade_weights * (reward_array - q_observed) + shifted * q_expected,
                    axis=1,
                )
            )
        ),
    }
    result = evaluate_slate_ope(
        slates,
        rewards,
        pscore_item_position=behavior_item,
        target_pscore_item_position=target_item,
        pscore_cascade=behavior_cascade,
        target_pscore_cascade=target_cascade,
        q_hat_observed=q_observed,
        expected_q_hat_target=q_expected,
        n_bootstrap=50,
        seed=19,
        overlap_floor=0.05,
        ess_fraction_min=0.1,
    )
    estimates = {name: float(result["estimators"][name]["value"]) for name in closed_form}
    deltas = {name: abs(estimates[name] - closed_form[name]) for name in closed_form}
    obp_reference = _obp_slate_reference(
        slates, rewards, behavior_item, target_item, behavior_cascade, target_cascade
    )
    obp_delta: float | None = None
    if "iips" in obp_reference and "rips" in obp_reference:
        obp_delta = max(
            abs(estimates["iips"] - obp_reference["iips"]),
            abs(estimates["rips"] - obp_reference["rips"]),
        )
    return {
        "slates": len(slates),
        "slate_length": len(slates[0]),
        "closed_form": {key: round(value, 10) for key, value in closed_form.items()},
        "causalstream": {key: round(value, 10) for key, value in estimates.items()},
        "max_abs_delta_vs_closed_form": float(max(deltas.values())),
        "matches_closed_form": bool(max(deltas.values()) < 1e-9),
        "obp_reference": obp_reference,
        "obp_max_abs_delta": None if obp_delta is None else float(obp_delta),
        "overlap_diagnostics": result["overlap_diagnostics"],
        "warnings": result["warnings"],
    }


def _run_input_validation_checks() -> dict[str, Any]:
    """Verify invalid inputs and unsupported overlap fail closed."""
    cases: dict[str, Any] = {}

    def _check(name: str, fn: Any) -> None:
        try:
            fn()
        except ValueError as exc:
            cases[name] = {"rejected": True, "error_type": type(exc).__name__, "message": str(exc)}
        else:
            cases[name] = {"rejected": False}

    _check(
        "scalar_zero_propensity",
        lambda: evaluate_ope([1.0, 0.0], [0.0, 0.5], [0.5, 0.5]),
    )
    _check(
        "scalar_nan_propensity",
        lambda: evaluate_ope([1.0, 0.0], [float("nan"), 0.5], [0.5, 0.5]),
    )
    _check(
        "scalar_propensity_above_one",
        lambda: evaluate_ope([1.0, 0.0], [1.2, 0.5], [0.5, 0.5]),
    )
    _check(
        "action_distribution_row_sum_mismatch", lambda: validate_action_distribution([[0.5, 0.4]])
    )
    _check("action_distribution_negative", lambda: validate_action_distribution([[1.2, -0.2]]))
    _check("action_distribution_zero_support", lambda: validate_action_distribution([[0.0, 0.0]]))
    _check(
        "slate_negative_propensity",
        lambda: evaluate_slate_ope(
            [[0]],
            [[1.0]],
            pscore_item_position=[[-0.1]],
            target_pscore_item_position=[[1.0]],
            n_bootstrap=5,
        ),
    )
    _check(
        "slate_strict_overlap_fail_closed",
        lambda: evaluate_slate_ope(
            [[0]],
            [[1.0]],
            pscore_item_position=[[0.001]],
            target_pscore_item_position=[[1.0]],
            n_bootstrap=5,
            overlap_floor=0.05,
            strict_overlap=True,
        ),
    )
    _check(
        "propensity_overlap_strict_low_ess",
        lambda: propensity_overlap_diagnostics(
            [1.0, 0.001, 0.001],
            indicator=[0.0, 0.0, 1.0],
            clip_min=0.001,
            ess_fraction_min=0.2,
            strict=True,
        ),
    )
    return cases


def run(out: Path) -> dict[str, Any]:
    started = time.time()
    dml_scenarios = [
        _run_dml_scenario(
            "linear_confounded_clustered",
            reps=60,
            n=600,
            n_clusters=60,
            true_ate=0.5,
            heterogeneity=0.0,
            nonlinear=False,
            seed=20261225,
        ),
        _run_dml_scenario(
            "linear_heterogeneous",
            reps=40,
            n=600,
            n_clusters=60,
            true_ate=0.2,
            heterogeneity=0.5,
            nonlinear=False,
            seed=20261325,
        ),
        _run_dml_scenario(
            "misspecified_nonlinear_confounding",
            reps=30,
            n=600,
            n_clusters=60,
            true_ate=0.5,
            heterogeneity=0.0,
            nonlinear=True,
            seed=20261425,
        ),
    ]
    ope_scenarios = {
        "well_specified": _run_ope_scenario(misspec_sigma=0.0, temperature=1.0, seeds=SEEDS),
        "moderate_misspecification": _run_ope_scenario(
            misspec_sigma=0.05, temperature=1.0, seeds=SEEDS
        ),
        "severe_misspecification": _run_ope_scenario(
            misspec_sigma=0.2, temperature=1.0, seeds=SEEDS
        ),
        "poor_overlap": _run_ope_scenario(
            misspec_sigma=0.05,
            temperature=8.0,
            seeds=SEEDS,
            clip_min=0.01,
            support_floor=0.05,
        ),
    }
    try:
        from run_ope_fixture_reference import _obp_reference as old_reference
        from run_ope_fixture_reference import build_fixture

        fixture = build_fixture()
        fixture_result = evaluate_ope(
            fixture["rewards"],
            fixture["propensities"],
            fixture["logged_hat"],
            fixture["target_action_prob"],
            target_predicted_rewards=fixture["target_hat"],
            logged_predicted_rewards=fixture["logged_hat"],
            clip_min=0.05,
            clip_max=1.0,
            shrinkage=10.0,
            switch_threshold=10.0,
            n_bootstrap=50,
            seed=11,
        )
        cs_fixture = {
            name: float(report.value) for name, report in fixture_result.estimators.items()
        }
        cs_fixture["dm"] = float(np.mean(fixture["target_hat"]))
        ref_fixture = old_reference(fixture)
        fixture_agreement = {
            "max_abs_delta": float(
                max(abs(cs_fixture[name] - ref_fixture[name]) for name in ref_fixture)
            ),
            "values": cs_fixture,
            "reference": ref_fixture,
        }
    except Exception as exc:  # pragma: no cover - optional dependency path
        fixture_agreement = {"error": str(exc)}
    obp_version: str | None
    try:
        obp_version = metadata.version("obp")
    except metadata.PackageNotFoundError:  # pragma: no cover
        obp_version = None
    contextual_fixture = _run_contextual_ope_fixture()
    slate_fixture = _run_slate_ope_fixture()
    validation_checks = _run_input_validation_checks()
    evidence_levels = {
        "mathematical_unit_test_agreement": {
            "established_in_this_artifact": True,
            "scope": (
                "Closed-form exact-population fixtures for contextual OPE (IPS/SNIPS/DM/DR/"
                "DRos/Switch), slate OPE (IIPS/RIPS/Cascade-DR), OBP formula cross-checks "
                "and fail-closed input validation checks."
            ),
            "claims": [
                "estimator arithmetic matches independent closed-form definitions",
                "invalid propensities and unsupported overlap fail closed when requested",
            ],
            "does_not_claim": [
                "real-world policy value",
                "unconfoundedness or positivity in real data",
            ],
        },
        "synthetic_estimator_calibration": {
            "established_in_this_artifact": True,
            "scope": (
                "Monte Carlo synthetic DML/OPE/uplift experiments with known ground truth "
                "covering bias, clustered SE coverage, overlap degradation, sensitivity "
                "screens and calibration diagnostics."
            ),
            "claims": [
                "DML clustered SE coverage and refutation behavior on synthetic DGPs",
                "OPE bias/coverage behavior under controlled misspecification and poor overlap",
            ],
            "does_not_claim": ["calibration on real logged traffic"],
        },
        "retrospective_real_logged_data": {
            "established_in_this_artifact": False,
            "scope": "Not rerun in this runner; no real logged-bandit dataset is loaded here.",
            "note": (
                "Prior frozen Open Bandit validation/final artifacts are separate evidence "
                "and were not modified or re-evaluated by this runner."
            ),
        },
        "prospective_randomized_experiment": {
            "established_in_this_artifact": False,
            "scope": "No randomized online experiment was run.",
            "note": "No prospective policy lift or production causal claim is made.",
        },
    }
    payload: dict[str, Any] = {
        "status": "SYNTHETIC_CALIBRATION_AND_MATHEMATICAL_FIXTURE_ONLY",
        "not_real_world_causal_evidence": True,
        "evidence_levels": evidence_levels,
        "seed_family": list(SEEDS),
        "dml": {
            "scenarios": dml_scenarios,
            "notes": [
                "Clustered SE resamples cluster-level influence sums; compare SE/empirical SD ratio and CI coverage.",
                "Nonlinear misspecification is included to expose bias, not to claim robustness.",
                "Refutations are diagnostic screens, not proof of unconfoundedness.",
                "Sensitivity reports the equal-partial-R2 robustness value to explain away (q100) "
                "or halve (q50) the linear estimate and an approximate continuous-outcome E-value; "
                "these are linear-model screens, not causal proof.",
            ],
        },
        "uplift_synthetic": _run_uplift_synthetic(20261225),
        "ope": {
            "obp_version": obp_version,
            "scenarios": ope_scenarios,
            "fixture_agreement": fixture_agreement,
            "contextual_closed_form_fixture": contextual_fixture,
            "slate_closed_form_fixture": slate_fixture,
            "input_validation_checks": validation_checks,
            "notes": [
                "Rewards are Bernoulli draws from a known synthetic policy-value model; true policy value is known.",
                "Confidence intervals are bootstrap intervals; coverage is reported only as synthetic calibration.",
                "Open Bandit Pipeline agreement checks the estimator formulas; it does not validate real-world assumptions.",
                "Overlap/ESS warnings are computed with causal_stream.bandits.propensity_overlap_diagnostics; "
                "the product evaluate_ope result emits support diagnostics but not these warnings.",
                "Calibration diagnostics (Brier/log loss/ECE/MCE) are computed for the logged-action reward model q_hat vs rewards.",
            ],
        },
        "runtime_seconds": round(time.time() - started, 3),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        "runtime_seconds": payload["runtime_seconds"],
        "dml": [
            {
                "name": item["name"],
                "clustered": item["clustered"],
                "naive_coverage": item["naive_independent_rows"]["ci_coverage"],
                "cate_corr": item["cate_pearson_vs_true"],
                "sensitivity": {
                    "partial_r2_treatment_outcome": item["sensitivity"][
                        "mean_partial_r2_treatment_outcome"
                    ],
                    "robustness_value_q100": item["sensitivity"]["mean_robustness_value_q100"],
                    "robustness_value_q50": item["sensitivity"]["mean_robustness_value_q50"],
                    "e_value_approximate_continuous": item["sensitivity"][
                        "mean_e_value_approximate_continuous"
                    ],
                },
            }
            for item in dml_scenarios
        ],
        "ope": {
            name: {
                "mean_ess_fraction": scenario["mean_ess_fraction"],
                "min_ess_fraction": scenario["min_ess_fraction"],
                "max_abs_delta_vs_obp": scenario["max_abs_delta_vs_obp"],
                "support_violation_fraction_mean": scenario["support_violation_fraction_mean"],
                "warning_scenarios": scenario["warning_scenarios"],
                "dm_bias": scenario["dm_bias"],
                "dr_bias": scenario["estimators"]["dr"]["bias"],
                "dr_coverage": scenario["estimators"]["dr"]["ci_coverage"],
                "reward_model_calibration": scenario["reward_model_calibration"],
                "overlap_diagnostics": scenario["overlap_diagnostics"],
            }
            for name, scenario in ope_scenarios.items()
        },
        "fixture_agreement_max_delta": fixture_agreement.get("max_abs_delta"),
        "contextual_fixture_max_delta": contextual_fixture["max_abs_delta"],
        "slate_fixture_max_delta_vs_closed_form": slate_fixture["max_abs_delta_vs_closed_form"],
        "slate_fixture_obp_max_abs_delta": slate_fixture["obp_max_abs_delta"],
        "validation_checks_rejected": {
            name: row["rejected"] for name, row in validation_checks.items()
        },
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
