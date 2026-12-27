"""Known-ground-truth validation for item-level and slate OPE estimators.

This script is a reproducible Monte Carlo study, not proof of production accuracy.
It simulates logged bandit data with known target-policy values and reports bias,
variance, RMSE, empirical confidence-interval coverage, mean interval width and ESS.

Part A exercises the existing item-level estimators in
``causal_stream.recsys_ranker.evaluate_ope`` (IPS, SNIPS, DR, DRos, Switch-DR), plus
paired DR/DRos differences against the behavior policy. Part B exercises slate-level
IIPS, RIPS and Cascade-DR from ``causal_stream.slate_ope`` on sequential
Plackett-Luce logging with a position-based click model. Oracle-Q and misspecified-Q
Cascade-DR cases are labelled explicitly; no reward model is fitted here.

Usage:
    python benchmarks/run_ope_validation.py
    python benchmarks/run_ope_validation.py --replications 100 --samples 1000 \
        --slates 200 --n-bootstrap 200 --seed 7 --json-out /tmp/ope_validation.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_stream.recsys_ranker import evaluate_ope  # noqa: E402
from causal_stream.slate_ope import evaluate_slate_ope  # noqa: E402

ITEM_ESTIMATORS = ("ips", "snips", "dr", "dros", "switch")


def _git_value(args: list[str]) -> str | None:
    """Return git output best-effort for the manifest, or None outside a checkout."""
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001 - manifest provenance is best-effort
        return None


def _false() -> bool:
    dirty = _git_value(["status", "--porcelain"])
    return bool(dirty)


def _manifest(
    *,
    argv: list[str],
    seed: int,
    replications: int,
    samples: int,
    slates: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """Build a machine-readable provenance manifest for one validation run."""
    command = " ".join(["benchmarks/run_ope_validation.py", *argv])
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_value(["rev-parse", "HEAD"]) or "unavailable",
        "git_dirty": _false(),
        "command": command,
        "status": "SYNTHETIC",
        "seed": int(seed),
        "replications": int(replications),
        "samples": int(samples),
        "slates": int(slates),
        "n_bootstrap": int(n_bootstrap),
        "packages": {"numpy": np.__version__, "python": platform.python_version()},
        "platform": platform.platform(),
        "limitations": [
            "Monte Carlo simulation with known propensities and known target value; "
            "not evidence of performance on real logged data.",
            "Part A uses a tabular contextual bandit with synthetic Bernoulli rewards and "
            "the two-model OPE contract: target_predicted_rewards supplies the target-policy "
            "direct value q_hat(x, pi_e) and logged_predicted_rewards supplies the "
            "logged-action prediction q_hat(x, a). Oracle and misspecified Q models are "
            "fixed by the simulator, not fitted.",
            "Part B uses sequential Plackett-Luce behavior/target policies and a "
            "position-based independent-click model; oracle-Q and misspecified-Q "
            "Cascade-DR are clearly labelled variants.",
            "Percentile bootstrap coverage is conditional on the supplied propensities "
            "and model; coverage Monte Carlo standard error is reported.",
            "Small default replication counts are smoke-test sized in CI; use larger "
            "replication counts for stable conclusions.",
        ],
    }


def _summarize(
    estimates: list[float],
    lowers: list[float],
    uppers: list[float],
    true_value: float,
    *,
    mean_ess: float | None = None,
) -> dict[str, Any]:
    """Summarize estimator replicates against a known true value."""
    values = np.asarray(estimates, dtype=np.float64)
    lower = np.asarray(lowers, dtype=np.float64)
    upper = np.asarray(uppers, dtype=np.float64)
    reps = int(len(values))
    if reps == 0:  # pragma: no cover - validated by callers
        raise ValueError("at least one replicate is required")
    covered = (lower <= true_value + 1e-12) & (true_value <= upper + 1e-12)
    coverage = float(np.mean(covered))
    coverage_se = float(np.sqrt(coverage * (1.0 - coverage) / reps))
    mean_estimate = float(np.mean(values))
    estimate_sd = float(np.std(values, ddof=1)) if reps > 1 else 0.0
    result: dict[str, Any] = {
        "true_value": round(float(true_value), 8),
        "mean_estimate": round(mean_estimate, 8),
        "bias": round(mean_estimate - float(true_value), 8),
        "bias_mc_se": round(float(estimate_sd / np.sqrt(reps)), 8),
        "variance": round(estimate_sd**2, 8),
        "rmse": round(float(np.sqrt(np.mean((values - float(true_value)) ** 2))), 8),
        "ci_coverage": round(coverage, 6),
        "coverage_mc_se": round(coverage_se, 6),
        "mean_ci_width": round(float(np.mean(upper - lower)), 8),
        "replications": reps,
    }
    if mean_ess is not None:
        result["mean_ess"] = round(float(mean_ess), 4)
    return result


# ---------------------------------------------------------------------------
# Part A: item-level estimators
# ---------------------------------------------------------------------------

ITEM_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "moderate_overlap_oracle_q",
        "description": "Three contexts x four actions, overlapping policies, oracle target direct value.",
        "behavior": (
            (0.40, 0.30, 0.20, 0.10),
            (0.10, 0.20, 0.30, 0.40),
            (0.25, 0.25, 0.25, 0.25),
        ),
        "target": (
            (0.10, 0.20, 0.30, 0.40),
            (0.40, 0.30, 0.20, 0.10),
            (0.10, 0.10, 0.30, 0.50),
        ),
        "q_model": "oracle",
    },
    {
        "name": "weak_overlap_oracle_q",
        "description": "Three contexts x four actions, weak target support under behavior, oracle direct value.",
        "behavior": (
            (0.76, 0.15, 0.06, 0.03),
            (0.03, 0.06, 0.15, 0.76),
            (0.05, 0.05, 0.10, 0.80),
        ),
        "target": (
            (0.05, 0.15, 0.30, 0.50),
            (0.40, 0.30, 0.20, 0.10),
            (0.15, 0.35, 0.35, 0.15),
        ),
        "q_model": "oracle",
    },
    {
        "name": "moderate_overlap_misspecified_q",
        "description": "Moderate overlap with a deliberately misspecified constant 0.85 direct and logged-action Q model.",
        "behavior": (
            (0.40, 0.30, 0.20, 0.10),
            (0.10, 0.20, 0.30, 0.40),
            (0.25, 0.25, 0.25, 0.25),
        ),
        "target": (
            (0.10, 0.20, 0.30, 0.40),
            (0.40, 0.30, 0.20, 0.10),
            (0.10, 0.10, 0.30, 0.50),
        ),
        "q_model": "misspecified_constant_0.85",
    },
    {
        "name": "very_weak_overlap_oracle_q",
        "description": "Extreme behavior skew with small propensities; oracle target direct value and oracle logged-action Q.",
        "behavior": (
            (0.90, 0.06, 0.03, 0.01),
            (0.01, 0.04, 0.05, 0.90),
            (0.02, 0.03, 0.10, 0.85),
        ),
        "target": (
            (0.10, 0.20, 0.30, 0.40),
            (0.40, 0.30, 0.20, 0.10),
            (0.10, 0.10, 0.30, 0.50),
        ),
        "q_model": "oracle",
    },
    {
        "name": "limited_support_oracle_q",
        "description": "Behavior puts zero probability on some actions while target covers all actions; oracle Q shows direct-method dependence when overlap is absent.",
        "behavior": (
            (0.50, 0.50, 0.00, 0.00),
            (0.00, 0.00, 0.50, 0.50),
            (0.50, 0.00, 0.50, 0.00),
        ),
        "target": (
            (0.10, 0.20, 0.30, 0.40),
            (0.40, 0.30, 0.20, 0.10),
            (0.10, 0.10, 0.30, 0.50),
        ),
        "q_model": "oracle",
    },
)
CONTEXT_PROBABILITIES = np.asarray([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
# Rows are contexts, columns are actions; each entry is P(reward=1 | context, action).
ACTION_REWARD_MEANS = np.asarray(
    [
        [0.15, 0.35, 0.55, 0.75],
        [0.70, 0.50, 0.30, 0.10],
        [0.30, 0.65, 0.20, 0.80],
    ],
    dtype=np.float64,
)


def _policy_value(policy: np.ndarray, reward_means: np.ndarray, context_probs: np.ndarray) -> float:
    """Return exact expected reward for a context-dependent tabular policy."""
    return float(np.sum(context_probs * np.sum(policy * reward_means, axis=1)))


def validate_item_estimators(
    *,
    replications: int,
    samples: int,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run known-ground-truth simulations for item-level OPE estimators."""
    scenarios: list[dict[str, Any]] = []
    n_contexts, n_actions = ACTION_REWARD_MEANS.shape
    for scenario_idx, scenario in enumerate(ITEM_SCENARIOS):
        behavior = np.asarray(scenario["behavior"], dtype=np.float64)
        target = np.asarray(scenario["target"], dtype=np.float64)
        target_by_context = np.sum(target * ACTION_REWARD_MEANS, axis=1)
        baseline_by_context = np.sum(behavior * ACTION_REWARD_MEANS, axis=1)
        true_target = _policy_value(target, ACTION_REWARD_MEANS, CONTEXT_PROBABILITIES)
        true_baseline = _policy_value(behavior, ACTION_REWARD_MEANS, CONTEXT_PROBABILITIES)
        true_diff = true_target - true_baseline

        values: dict[str, list[float]] = {name: [] for name in ITEM_ESTIMATORS}
        lowers: dict[str, list[float]] = {name: [] for name in ITEM_ESTIMATORS}
        uppers: dict[str, list[float]] = {name: [] for name in ITEM_ESTIMATORS}
        ess_values: list[float] = []
        paired_names = ITEM_ESTIMATORS
        pair_values: dict[str, list[float]] = {name: [] for name in paired_names}
        pair_lowers: dict[str, list[float]] = {name: [] for name in paired_names}
        pair_uppers: dict[str, list[float]] = {name: [] for name in paired_names}
        scenario_seed = int(seed) + 1000 * (scenario_idx + 1)

        for rep in range(int(replications)):
            rng_contexts = np.random.default_rng(scenario_seed + rep * 3 + 1)
            rng_actions = np.random.default_rng(scenario_seed + rep * 3 + 2)
            rng_rewards = np.random.default_rng(scenario_seed + rep * 3 + 3)
            contexts = rng_contexts.choice(n_contexts, size=int(samples), p=CONTEXT_PROBABILITIES)
            actions = np.asarray(
                [rng_actions.choice(n_actions, p=behavior[context]) for context in contexts],
                dtype=np.int64,
            )
            rewards = (
                rng_rewards.random(int(samples)) < ACTION_REWARD_MEANS[contexts, actions]
            ).astype(np.float64)
            propensities = behavior[contexts, actions]
            action_match = target[contexts, actions]
            # Two-model contract required by DRos/Switch-DR:
            #   target_predicted_rewards = q_hat(x_i, pi_e) = sum_a pi_e(a|x_i) q_hat(x_i,a)
            #   logged_predicted_rewards = q_hat(x_i, a_i) for the logged action.
            if scenario["q_model"] == "oracle":
                target_predicted = target_by_context[contexts]
                baseline_target_predicted = baseline_by_context[contexts]
                logged_predicted = ACTION_REWARD_MEANS[contexts, actions]
            else:
                target_predicted = np.full(int(samples), 0.85, dtype=np.float64)
                baseline_target_predicted = np.full(int(samples), 0.85, dtype=np.float64)
                logged_predicted = np.full(int(samples), 0.85, dtype=np.float64)
            # Baseline policy is the behavior policy; its exact value is known.
            baseline_action_match = behavior[contexts, actions]
            ope = evaluate_ope(
                rewards,
                propensities,
                target_predicted,
                action_match,
                target_predicted_rewards=target_predicted,
                logged_predicted_rewards=logged_predicted,
                baseline_predicted_rewards=baseline_target_predicted,
                baseline_target_predicted_rewards=baseline_target_predicted,
                baseline_logged_predicted_rewards=logged_predicted,
                baseline_action_match=baseline_action_match,
                clip_min=0.01,
                clip_max=1.0,
                shrinkage=10.0,
                switch_threshold=10.0,
                n_bootstrap=int(n_bootstrap),
                confidence=0.95,
                seed=int(seed) + rep,
                support_floor=0.01,
            )
            ess_values.append(float(ope.ess))
            for name in ITEM_ESTIMATORS:
                est = ope.estimators[name]
                values[name].append(float(est.value))
                lowers[name].append(float(est.ci_lower))
                uppers[name].append(float(est.ci_upper))
            for name in paired_names:
                paired = ope.paired[name]
                pair_values[name].append(float(paired.difference))
                pair_lowers[name].append(float(paired.ci_lower))
                pair_uppers[name].append(float(paired.ci_upper))

        estimators = {
            name: _summarize(
                values[name],
                lowers[name],
                uppers[name],
                true_target,
                mean_ess=float(np.mean(ess_values)),
            )
            for name in ITEM_ESTIMATORS
        }
        paired_differences = {
            name: _summarize(
                pair_values[name],
                pair_lowers[name],
                pair_uppers[name],
                true_diff,
            )
            for name in paired_names
        }
        scenarios.append(
            {
                "part": "item_level",
                "name": scenario["name"],
                "description": scenario["description"],
                "q_model": scenario["q_model"],
                "context_probabilities": [float(v) for v in CONTEXT_PROBABILITIES],
                "behavior_policy": [[float(v) for v in row] for row in behavior],
                "target_policy": [[float(v) for v in row] for row in target],
                "reward_means": [[float(v) for v in row] for row in ACTION_REWARD_MEANS],
                "true_target_value": round(true_target, 8),
                "true_behavior_value": round(true_baseline, 8),
                "true_paired_difference": round(true_diff, 8),
                "estimators": estimators,
                "paired_differences": paired_differences,
                "q_contract": "two_model",
                "notes": (
                    "Each replicate samples a context, an action from the behavior policy, and "
                    "a Bernoulli reward with the listed context-action mean. "
                    "target_predicted_rewards is the exact target-policy direct prediction "
                    "V_e(x)=sum_a pi_e(a|x) q_hat(x,a); logged_predicted_rewards is "
                    "q_hat(x,a_i) for the logged action (oracle mean reward, or a constant "
                    "0.85 for misspecified Q). action_match carries pi_e(a|x), and the baseline "
                    "is the behavior policy with pi_b(a|x), so weights are pi_e/pi_b and 1."
                ),
            }
        )
    return scenarios


# ---------------------------------------------------------------------------
# Part B: slate-level estimators
# ---------------------------------------------------------------------------

SLATE_VALUES = np.asarray([0.25, 0.40, 0.55, 0.70, 0.85], dtype=np.float64)
SLATE_EXAMINATION = np.asarray([1.0, 0.70, 0.45], dtype=np.float64)
SLATE_LENGTH = 3
SLATE_ACTIONS = len(SLATE_VALUES)
TARGET_SLATE_WEIGHTS = np.ones(SLATE_ACTIONS, dtype=np.float64)

SLATE_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "slate_moderate_oracle_q",
        "description": "Sequential Plackett-Luce logging with a position-based click model and oracle Q.",
        "behavior_weights": (6.0, 4.0, 3.0, 2.0, 1.0),
        "q_model": "oracle",
    },
    {
        "name": "slate_moderate_misspecified_q",
        "description": "Same moderate-overlap data with a scaled (0.4x) misspecified Q model.",
        "behavior_weights": (6.0, 4.0, 3.0, 2.0, 1.0),
        "q_model": "misspecified_scale_0.4",
    },
    {
        "name": "slate_weak_overlap_oracle_q",
        "description": "Behavior heavily favors the first action; target is uniform over remaining actions.",
        "behavior_weights": (30.0, 4.0, 3.0, 2.0, 1.0),
        "q_model": "oracle",
    },
    {
        "name": "slate_very_weak_overlap_oracle_q",
        "description": "Extreme behavior skew toward the first action with oracle Q; stresses RIPS/Cascade-DR prefix weights.",
        "behavior_weights": (80.0, 4.0, 2.0, 1.0, 1.0),
        "q_model": "oracle",
    },
)


def _pl_probability(weights: np.ndarray, remaining: Sequence[int], action: int) -> float:
    """Return the next-action probability for one Plackett-Luce step."""
    total = float(sum(float(weights[a]) for a in remaining))
    return float(weights[action]) / total if total > 0.0 else 0.0


def _sequence_probability(weights: np.ndarray, sequence: Sequence[int]) -> float:
    """Return the probability of an ordered slate under sequential sampling without replacement."""
    remaining = [a for a in range(len(weights))]
    probability = 1.0
    for action in sequence:
        if action not in remaining:
            return 0.0
        probability *= _pl_probability(weights, remaining, action)
        remaining.remove(action)
    return probability


def _item_position_marginals(weights: np.ndarray, actions: int, length: int) -> np.ndarray:
    """Enumerate exact per-position marginal action probabilities for a sequential policy."""
    marginals = np.zeros((length, actions), dtype=np.float64)
    for pos in range(length):
        for prefix in itertools.permutations(range(actions), pos):
            prefix_prob = _sequence_probability(weights, prefix)
            remaining = [a for a in range(actions) if a not in prefix]
            for action in remaining:
                marginals[pos, action] += prefix_prob * _pl_probability(weights, remaining, action)
    return marginals


def _target_slate_value(weights: np.ndarray) -> float:
    """Enumerate the exact target policy value under the position-based click model."""
    value = 0.0
    for sequence in itertools.permutations(range(SLATE_ACTIONS), SLATE_LENGTH):
        probability = _sequence_probability(weights, sequence)
        reward = sum(
            float(SLATE_EXAMINATION[pos] * SLATE_VALUES[action])
            for pos, action in enumerate(sequence)
        )
        value += probability * reward
    return float(value)


def validate_slate_estimators(
    *,
    replications: int,
    slates: int,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run known-ground-truth simulations for slate-level OPE estimators."""
    target_marginals = _item_position_marginals(TARGET_SLATE_WEIGHTS, SLATE_ACTIONS, SLATE_LENGTH)
    target_value = _target_slate_value(TARGET_SLATE_WEIGHTS)
    scenarios: list[dict[str, Any]] = []
    for scenario_idx, scenario in enumerate(SLATE_SCENARIOS):
        behavior_weights = np.asarray(scenario["behavior_weights"], dtype=np.float64)
        behavior_marginals = _item_position_marginals(behavior_weights, SLATE_ACTIONS, SLATE_LENGTH)
        estimates: dict[str, list[float]] = {}
        lowers: dict[str, list[float]] = {}
        uppers: dict[str, list[float]] = {}
        ess_values: dict[str, list[float]] = {}
        scenario_seed = int(seed) + 10_000 * (scenario_idx + 1)

        for rep in range(int(replications)):
            rng = np.random.default_rng(scenario_seed + rep)
            logged_slates: list[list[int]] = []
            behavior_item = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            target_item = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            behavior_cascade = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            target_cascade = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            rewards = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            q_observed = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            q_expected_target = np.zeros((int(slates), SLATE_LENGTH), dtype=np.float64)
            for slate_idx in range(int(slates)):
                remaining = list(range(SLATE_ACTIONS))
                slate: list[int] = []
                b_prefix = 1.0
                t_prefix = 1.0
                for pos in range(SLATE_LENGTH):
                    b_probs = np.asarray(
                        [_pl_probability(behavior_weights, remaining, a) for a in remaining],
                        dtype=np.float64,
                    )
                    choice_index = int(rng.choice(len(remaining), p=b_probs / b_probs.sum()))
                    action = remaining.pop(choice_index)
                    slate.append(action)
                    b_cond = _pl_probability(
                        behavior_weights, remaining=[*remaining, action], action=action
                    )
                    t_cond = _pl_probability(
                        TARGET_SLATE_WEIGHTS, remaining=[*remaining, action], action=action
                    )
                    b_prefix *= b_cond
                    t_prefix *= t_cond
                    behavior_item[slate_idx, pos] = behavior_marginals[pos, action]
                    target_item[slate_idx, pos] = target_marginals[pos, action]
                    behavior_cascade[slate_idx, pos] = b_prefix
                    target_cascade[slate_idx, pos] = t_prefix
                    click_prob = float(SLATE_EXAMINATION[pos] * SLATE_VALUES[action])
                    rewards[slate_idx, pos] = float(rng.random() < click_prob)
                    observed_q = click_prob
                    remaining_before_action = [*remaining, action]
                    expected_q = sum(
                        _pl_probability(TARGET_SLATE_WEIGHTS, remaining_before_action, a)
                        * float(SLATE_EXAMINATION[pos] * SLATE_VALUES[a])
                        for a in remaining_before_action
                    )
                    q_observed[slate_idx, pos] = observed_q
                    q_expected_target[slate_idx, pos] = expected_q
                logged_slates.append(slate)
            if scenario["q_model"] == "misspecified_scale_0.4":
                q_observed = 0.4 * q_observed
                q_expected_target = 0.4 * q_expected_target

            result = evaluate_slate_ope(
                logged_slates,
                rewards,
                pscore_item_position=behavior_item,
                target_pscore_item_position=target_item,
                pscore_cascade=behavior_cascade,
                target_pscore_cascade=target_cascade,
                q_hat_observed=q_observed,
                expected_q_hat_target=q_expected_target,
                n_bootstrap=int(n_bootstrap),
                confidence=0.95,
                seed=int(seed) + rep,
            )
            for name, est in result["estimators"].items():
                estimates.setdefault(name, []).append(float(est["value"]))
                lowers.setdefault(name, []).append(float(est["ci_lower"]))
                uppers.setdefault(name, []).append(float(est["ci_upper"]))
                ess_values.setdefault(name, []).append(float(est["ess"]))

        estimator_names = [name for name in ("iips", "rips", "cascade_dr") if name in estimates]
        estimators = {
            name: _summarize(
                estimates[name],
                lowers[name],
                uppers[name],
                target_value,
                mean_ess=float(np.mean(ess_values[name])),
            )
            for name in estimator_names
        }
        scenarios.append(
            {
                "part": "slate_level",
                "name": scenario["name"],
                "description": scenario["description"],
                "q_model": scenario["q_model"],
                "behavior_plackett_luce_weights": [float(v) for v in behavior_weights],
                "target_plackett_luce_weights": [float(v) for v in TARGET_SLATE_WEIGHTS],
                "slate_length": SLATE_LENGTH,
                "slate_examination": [float(v) for v in SLATE_EXAMINATION],
                "slate_values": [float(v) for v in SLATE_VALUES],
                "true_target_value": round(target_value, 8),
                "estimators": estimators,
                "notes": (
                    "Behavior slates are sampled sequentially without replacement from a "
                    "Plackett-Luce policy; the target policy is uniform over remaining actions. "
                    "Click rewards at each position are independent Bernoulli draws with "
                    "probability examination * value. IIPS uses enumerated per-position marginal "
                    "propensities; RIPS and Cascade-DR use cumulative prefix propensities. The "
                    "misspecified-Q case scales both Q inputs by 0.4; no Q model is fitted."
                ),
            }
        )
    return scenarios


def run_validation(
    *,
    replications: int = 30,
    samples: int = 300,
    slates: int = 80,
    n_bootstrap: int = 60,
    seed: int = 42,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Run both validation parts and return a JSON-serializable report."""
    if replications < 1:
        raise ValueError("replications must be >= 1")
    if samples < 10:
        raise ValueError("samples must be >= 10")
    if slates < 10:
        raise ValueError("slates must be >= 10")
    if n_bootstrap < 2 or n_bootstrap > 5000:
        raise ValueError("n_bootstrap must be in [2, 5000]")
    command_args = list(argv) if argv is not None else []
    item_scenarios = validate_item_estimators(
        replications=int(replications),
        samples=int(samples),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
    )
    slate_scenarios = validate_slate_estimators(
        replications=int(replications),
        slates=int(slates),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
    )
    return {
        "schema_version": 1,
        "status": "SYNTHETIC",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": _manifest(
            argv=command_args,
            seed=int(seed),
            replications=int(replications),
            samples=int(samples),
            slates=int(slates),
            n_bootstrap=int(n_bootstrap),
        ),
        "config": {
            "seed": int(seed),
            "replications": int(replications),
            "samples": int(samples),
            "slates": int(slates),
            "n_bootstrap": int(n_bootstrap),
            "confidence": 0.95,
        },
        "scenarios": item_scenarios + slate_scenarios,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run validation and print/save the JSON report."""
    parser = argparse.ArgumentParser(
        description="Known-ground-truth Monte Carlo validation for item-level and slate OPE."
    )
    parser.add_argument("--replications", type=int, default=30)
    parser.add_argument(
        "--samples", type=int, default=300, help="logged rows per item-level replicate"
    )
    parser.add_argument("--slates", type=int, default=80, help="logged slates per slate replicate")
    parser.add_argument("--n-bootstrap", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args(argv)
    if args.replications < 1:
        parser.error("--replications must be >= 1")
    if args.samples < 10:
        parser.error("--samples must be >= 10")
    if args.slates < 10:
        parser.error("--slates must be >= 10")
    if not 2 <= args.n_bootstrap <= 5000:
        parser.error("--n-bootstrap must be in [2, 5000]")
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    report = run_validation(
        replications=args.replications,
        samples=args.samples,
        slates=args.slates,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        argv=effective_argv,
    )
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
