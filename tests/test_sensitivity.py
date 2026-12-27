from __future__ import annotations

import numpy as np
import pytest

from causal_stream.sensitivity import (
    confounding_sensitivity_bounds,
    placebo_treatment_check,
    propensity_clipping_sweep,
    random_policy_check,
    weight_diagnostics,
)


def test_weight_diagnostics_basic_and_edge_cases() -> None:
    result = weight_diagnostics([1.0, 1.0, 2.0], support_floor=1.5)
    assert result["n"] == 3
    assert result["sum_weight"] == 4.0
    assert result["ess"] == pytest.approx(16.0 / 6.0, abs=1e-6)
    assert result["ess_fraction"] == pytest.approx(16.0 / 18.0, abs=1e-6)
    assert result["max_weight_share"] == 0.5
    assert result["top_5_weight_share"] == 1.0
    assert result["overlap_fraction"] == pytest.approx(1.0 / 3.0, abs=1e-6)

    one_hot = weight_diagnostics([0.0, 0.0, 5.0])
    assert one_hot["ess"] == 1.0
    assert one_hot["ess_fraction"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert one_hot["max_weight_share"] == 1.0
    assert one_hot["overlap_fraction"] == pytest.approx(1.0 / 3.0, abs=1e-6)

    zeros = weight_diagnostics([0.0, 0.0])
    assert zeros["sum_weight"] == 0.0
    assert zeros["ess"] == 0.0
    assert zeros["ess_fraction"] == 0.0
    assert zeros["max_weight_share"] == 0.0
    assert zeros["top_5_weight_share"] == 0.0
    assert zeros["overlap_fraction"] == 0.0

    with pytest.raises(ValueError, match="not be empty"):
        weight_diagnostics([])
    with pytest.raises(ValueError, match="1-D"):
        weight_diagnostics([[1.0, 2.0]])
    with pytest.raises(ValueError, match="non-negative"):
        weight_diagnostics([1.0, -0.1])
    with pytest.raises(ValueError, match="finite"):
        weight_diagnostics([1.0, np.nan])
    with pytest.raises(ValueError, match="finite"):
        weight_diagnostics([1.0, np.inf])
    with pytest.raises(ValueError, match="support_floor"):
        weight_diagnostics([1.0], support_floor=-0.1)
    with pytest.raises(ValueError, match="support_floor"):
        weight_diagnostics([1.0], support_floor=np.nan)
    with pytest.raises(ValueError, match="support_floor"):
        weight_diagnostics([1.0], support_floor=True)


def test_propensity_clipping_sweep_matches_unclipped_and_invariants() -> None:
    weights = [1.0, 2.0, 20.0, 100.0]
    rewards = [1.0, 0.0, 1.0, 0.0]
    sweep = propensity_clipping_sweep(weights, rewards, caps=(5.0, 10.0, 20.0, 50.0, None))

    by_cap = {row["cap"]: row for row in sweep}
    assert list(by_cap) == [5.0, 10.0, 20.0, 50.0, None]
    unclipped = by_cap[None]
    assert unclipped["ips"] == pytest.approx(float(np.mean(np.array(weights) * rewards)), abs=1e-6)
    assert unclipped["snips"] == pytest.approx(21.0 / 123.0, abs=1e-6)
    assert unclipped["clipped_fraction"] == 0.0
    assert unclipped["max_weight_share"] == pytest.approx(100.0 / 123.0, abs=1e-6)

    clipped = by_cap[5.0]
    assert clipped["ips"] == pytest.approx(1.5, abs=1e-6)
    assert clipped["snips"] == pytest.approx(6.0 / 13.0, abs=1e-6)
    assert clipped["clipped_fraction"] == 0.5
    assert clipped["max_weight_share"] == pytest.approx(5.0 / 13.0, abs=1e-6)
    assert by_cap[20.0]["clipped_fraction"] == 0.25
    assert by_cap[50.0]["clipped_fraction"] == 0.25

    # Raising the cap cannot lower the maximum weight share or raise clipped fraction.
    ordered = [by_cap[cap] for cap in (5.0, 10.0, 20.0, 50.0, None)]
    shares = [row["max_weight_share"] for row in ordered]
    assert shares == sorted(shares)
    clipped_fractions = [row["clipped_fraction"] for row in ordered]
    assert clipped_fractions == sorted(clipped_fractions, reverse=True)

    all_zero = propensity_clipping_sweep([0.0, 0.0], [1.0, 2.0], caps=(5.0, None))
    assert all(row["snips"] == 0.0 and np.isfinite(row["ips"]) for row in all_zero)
    assert all(row["ess"] == 0.0 for row in all_zero)

    default_sweep = propensity_clipping_sweep(weights, rewards)
    assert [row["cap"] for row in default_sweep] == [5.0, 10.0, 20.0, 50.0, None]


def test_propensity_clipping_sweep_validation_and_exact_identity() -> None:
    weights = np.array([1.0, 2.0, 3.0])
    rewards = np.array([2.0, -1.0, 4.0])
    # With a cap above the largest weight, clipping is a no-op.
    row = propensity_clipping_sweep(weights, rewards, caps=(100.0,))[0]
    assert row["clipped_fraction"] == 0.0
    assert row["ips"] == pytest.approx(float(np.mean(weights * rewards)), abs=1e-6)
    assert row["snips"] == pytest.approx(
        float(np.sum(weights * rewards) / np.sum(weights)), abs=1e-6
    )

    with pytest.raises(ValueError, match="same shape"):
        propensity_clipping_sweep([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        propensity_clipping_sweep([1.0, -1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        propensity_clipping_sweep([1.0, 2.0], [1.0, np.inf])
    with pytest.raises(ValueError, match="not be empty"):
        propensity_clipping_sweep([], [])
    with pytest.raises(ValueError, match="caps must contain"):
        propensity_clipping_sweep([1.0], [1.0], caps=[])
    with pytest.raises(ValueError, match="cap"):
        propensity_clipping_sweep([1.0], [1.0], caps=(0.0,))
    with pytest.raises(ValueError, match="cap"):
        propensity_clipping_sweep([1.0], [1.0], caps=(np.nan,))
    with pytest.raises(ValueError, match="cap"):
        propensity_clipping_sweep([1.0], [1.0], caps=(True,))
    with pytest.raises(ValueError, match="caps"):
        propensity_clipping_sweep([1.0], [1.0], caps="5")


def test_confounding_sensitivity_bounds_exact_and_monotone() -> None:
    values = [0.0, 10.0]
    weights = [1.0, 1.0]
    unit = confounding_sensitivity_bounds(values, weights, gamma=1.0)
    assert unit["estimate"] == unit["lower"] == unit["upper"] == 5.0
    assert unit["half_width"] == 0.0
    assert "not a causal identification" in unit["note"]

    gamma_two = confounding_sensitivity_bounds(values, weights, gamma=2.0)
    assert gamma_two["estimate"] == 5.0
    assert gamma_two["lower"] == pytest.approx(10.0 / 3.0, abs=1e-6)
    assert gamma_two["upper"] == pytest.approx(20.0 / 3.0, abs=1e-6)
    assert gamma_two["half_width"] == pytest.approx(5.0 / 3.0, abs=1e-6)
    assert gamma_two["lower"] <= gamma_two["estimate"] <= gamma_two["upper"]

    bounds = [
        confounding_sensitivity_bounds(values, weights, gamma=g) for g in (1.0, 2.0, 5.0, 10.0)
    ]
    lowers = [row["lower"] for row in bounds]
    uppers = [row["upper"] for row in bounds]
    assert lowers == sorted(lowers, reverse=True)
    assert uppers == sorted(uppers)
    assert all(row["lower"] <= row["estimate"] <= row["upper"] for row in bounds)

    constant = confounding_sensitivity_bounds([3.0, 3.0, 3.0], [1.0, 5.0, 2.0], gamma=10.0)
    assert constant["lower"] == constant["upper"] == constant["estimate"] == 3.0
    assert constant["half_width"] == 0.0

    # Zero-weight entries contribute nothing, and unsorted input gives the same bounds.
    sparse = confounding_sensitivity_bounds([20.0, 0.0, 10.0], [1.0, 0.0, 1.0], gamma=2.0)
    unsorted = confounding_sensitivity_bounds([0.0, 10.0, 20.0], [0.0, 1.0, 1.0], gamma=2.0)
    assert sparse["lower"] == unsorted["lower"] == pytest.approx(40.0 / 3.0, abs=1e-6)
    assert sparse["upper"] == unsorted["upper"] == pytest.approx(50.0 / 3.0, abs=1e-6)

    with pytest.raises(ValueError, match="gamma"):
        confounding_sensitivity_bounds(values, weights, gamma=0.5)
    with pytest.raises(ValueError, match="gamma"):
        confounding_sensitivity_bounds(values, weights, gamma=np.nan)
    with pytest.raises(ValueError, match="gamma"):
        confounding_sensitivity_bounds(values, weights, gamma=np.inf)
    with pytest.raises(ValueError, match="gamma"):
        confounding_sensitivity_bounds(values, weights, gamma=True)
    with pytest.raises(ValueError, match="same shape"):
        confounding_sensitivity_bounds([1.0, 2.0], [1.0], gamma=2.0)
    with pytest.raises(ValueError, match="positive value"):
        confounding_sensitivity_bounds([1.0, 2.0], [0.0, 0.0], gamma=2.0)
    with pytest.raises(ValueError, match="non-negative"):
        confounding_sensitivity_bounds([1.0, 2.0], [1.0, -1.0], gamma=2.0)
    with pytest.raises(ValueError, match="not be empty"):
        confounding_sensitivity_bounds([], [], gamma=2.0)


def test_placebo_treatment_check_seeded_no_effect_and_determinism() -> None:
    rng = np.random.default_rng(7)
    treatment = rng.integers(0, 2, size=40)
    outcomes = rng.normal(size=40)
    first = placebo_treatment_check(treatment, outcomes, permutations=200, seed=42)
    second = placebo_treatment_check(treatment, outcomes, permutations=200, seed=42)
    assert first == second
    assert first["n_permutations"] == 200
    assert first["alpha"] == 0.05
    assert first["placebo_passed"] is True
    assert first["p_value"] > 0.05
    assert np.isfinite(first["observed_difference"])
    assert np.isfinite(first["permuted_mean"])
    assert np.isfinite(first["permuted_std"])

    weighted = placebo_treatment_check(
        treatment, outcomes, weights=np.ones(40), permutations=50, seed=42
    )
    unweighted = placebo_treatment_check(treatment, outcomes, permutations=50, seed=42)
    assert weighted == unweighted


def test_placebo_treatment_check_detects_strong_effect() -> None:
    rng = np.random.default_rng(11)
    treatment = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1])
    outcomes = 10.0 * treatment + rng.normal(scale=0.1, size=treatment.size)
    result = placebo_treatment_check(treatment, outcomes, permutations=200, seed=3, alpha=0.05)
    assert result["observed_difference"] > 9.0
    assert result["placebo_passed"] is False
    assert result["p_value"] <= 0.05

    with pytest.raises(ValueError, match="binary"):
        placebo_treatment_check([0.0, 2.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="both treated and control"):
        placebo_treatment_check([1.0, 1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="same shape"):
        placebo_treatment_check([0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        placebo_treatment_check([0.0, 1.0], [1.0, np.nan])
    with pytest.raises(ValueError, match="non-negative"):
        placebo_treatment_check([0.0, 1.0], [1.0, 2.0], weights=[1.0, -1.0])
    with pytest.raises(ValueError, match="positive total weight"):
        placebo_treatment_check([0.0, 1.0], [1.0, 2.0], weights=[1.0, 0.0])
    with pytest.raises(ValueError, match="positive integer"):
        placebo_treatment_check([0.0, 1.0], [1.0, 2.0], permutations=0)
    with pytest.raises(ValueError, match="positive integer"):
        placebo_treatment_check([0.0, 1.0], [1.0, 2.0], permutations=True)
    with pytest.raises(ValueError, match="seed"):
        placebo_treatment_check([0.0, 1.0], [1.0, 2.0], seed=np.int64(1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        placebo_treatment_check([0.0, 1.0], [1.0, 2.0], alpha=1.0)


def test_random_policy_check_pass_fail_and_ci_boundaries() -> None:
    passed = random_policy_check(0.2, 0.1, target_ci=(0.15, 0.25))
    assert passed["delta"] == pytest.approx(0.1)
    assert passed["target_beats_random"] is True
    assert passed["ci_excludes_random"] is True
    assert passed["passed"] is True
    assert "not identification" in passed["note"]
    assert passed["target_ci"] == [0.15, 0.25]

    no_ci = random_policy_check(0.2, 0.1)
    assert no_ci["ci_excludes_random"] is None
    assert no_ci["passed"] is True
    assert "target_ci" not in no_ci

    lower_target = random_policy_check(0.05, 0.1)
    assert lower_target["target_beats_random"] is False
    assert lower_target["passed"] is False

    ci_includes = random_policy_check(0.2, 0.1, target_ci=(0.08, 0.25))
    assert ci_includes["ci_excludes_random"] is False
    assert ci_includes["passed"] is False

    boundary = random_policy_check(0.2, 0.1, target_ci=(0.1, 0.25))
    assert boundary["ci_excludes_random"] is False
    assert boundary["passed"] is False

    equal = random_policy_check(0.1, 0.1)
    assert equal["target_beats_random"] is False
    assert equal["passed"] is False

    with pytest.raises(ValueError, match="target_value"):
        random_policy_check(np.nan, 0.1)
    with pytest.raises(ValueError, match="random_value"):
        random_policy_check(0.2, np.inf)
    with pytest.raises(ValueError, match="target_value"):
        random_policy_check("0.2", 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        random_policy_check(0.2, 0.1, alpha=0.0)
    with pytest.raises(ValueError, match="exactly two"):
        random_policy_check(0.2, 0.1, target_ci=(0.1,))
    with pytest.raises(ValueError, match="exactly two"):
        random_policy_check(0.2, 0.1, target_ci="bad")
    with pytest.raises(ValueError, match="lower bound"):
        random_policy_check(0.2, 0.1, target_ci=(0.3, 0.2))
    with pytest.raises(ValueError, match="finite"):
        random_policy_check(0.2, 0.1, target_ci=(0.1, np.nan))
