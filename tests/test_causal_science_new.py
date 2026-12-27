"""Focused tests for DML sensitivity, propensity diagnostics and OPE fixtures."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from causal_stream.bandits import (
    binary_calibration_diagnostics,
    propensity_calibration_diagnostics,
    propensity_overlap_diagnostics,
    validate_action_distribution,
    validate_propensities,
)
from causal_stream.causal_dml import (
    e_value_for_standardized_effect,
    estimate_dml_cate,
    robustness_value_from_partial_r2,
)
from causal_stream.recsys_ranker import evaluate_ope
from causal_stream.slate_ope import evaluate_slate_ope


def _exact_contextual_population() -> dict[str, np.ndarray | float]:
    behavior = {(0, 0): 0.20, (0, 1): 0.80, (1, 0): 0.70, (1, 1): 0.30}
    target = {(0, 0): 0.80, (0, 1): 0.20, (1, 0): 0.30, (1, 1): 0.70}
    true_q = {(0, 0): 0.90, (0, 1): 0.10, (1, 0): 0.20, (1, 1): 0.80}
    rewards: list[float] = []
    props: list[float] = []
    matches: list[float] = []
    target_hat: list[float] = []
    logged_hat: list[float] = []
    for context in (0, 1):
        target_direct = sum(target[(context, a)] * true_q[(context, a)] for a in (0, 1))
        for action in (0, 1):
            cells = int(round(10000 * 0.5 * behavior[(context, action)]))
            ones = int(round(cells * true_q[(context, action)]))
            rewards.extend([1.0] * ones + [0.0] * (cells - ones))
            props.extend([behavior[(context, action)]] * cells)
            matches.extend([target[(context, action)]] * cells)
            target_hat.extend([target_direct] * cells)
            logged_hat.extend([true_q[(context, action)]] * cells)
    true_value = float(
        sum(0.5 * sum(target[(c, a)] * true_q[(c, a)] for a in (0, 1)) for c in (0, 1))
    )
    return {
        "rewards": np.asarray(rewards, dtype=np.float64),
        "propensities": np.asarray(props, dtype=np.float64),
        "action_match": np.asarray(matches, dtype=np.float64),
        "target_hat": np.asarray(target_hat, dtype=np.float64),
        "logged_hat": np.asarray(logged_hat, dtype=np.float64),
        "true_value": true_value,
    }


def test_robustness_value_and_e_value_closed_form() -> None:
    # partial_r2 = 1/3 => F^2 = 1/2 => RV = 0.5 * (sqrt(0.25 + 2) - 0.5) = 0.5.
    assert robustness_value_from_partial_r2(1.0 / 3.0, q=1.0) == pytest.approx(0.5)
    rv_half = robustness_value_from_partial_r2(1.0 / 3.0, q=0.5)
    assert 0.0 < rv_half < 0.5
    assert robustness_value_from_partial_r2(0.0) == 0.0
    with pytest.raises(ValueError):
        robustness_value_from_partial_r2(1.0)
    with pytest.raises(ValueError):
        robustness_value_from_partial_r2(0.2, q=0.0)
    assert e_value_for_standardized_effect(0.0) == 1.0
    assert e_value_for_standardized_effect(0.5) == pytest.approx(
        e_value_for_standardized_effect(-0.5)
    )
    rr = math.exp(0.91 * 0.5)
    assert e_value_for_standardized_effect(0.5) == pytest.approx(rr + math.sqrt(rr * (rr - 1.0)))


def test_dml_estimate_exposes_sensitivity_and_serializes() -> None:
    rng = np.random.default_rng(7)
    n = 500
    x = rng.normal(size=(n, 3))
    clusters = np.repeat(np.arange(50), n // 50)
    treatment = 0.8 * x[:, 0] - 0.4 * x[:, 1] + rng.normal(0.0, 0.4, size=n)
    outcome = 0.9 * treatment + 0.7 * x[:, 0] + rng.normal(0.0, 0.5, size=n)
    estimate = estimate_dml_cate(x, treatment, outcome, n_folds=4, seed=11, cluster_ids=clusters)
    sensitivity = estimate.sensitivity
    assert sensitivity["assumptions"]
    assert 0.0 < sensitivity["partial_r2_treatment_outcome"] < 1.0
    assert 0.0 < sensitivity["robustness_value_q50"] < sensitivity["robustness_value_q100"]
    assert sensitivity["e_value_approximate_continuous"] > 1.0
    assert sensitivity["clustered_t_stat"] is not None
    payload = estimate.as_dict()
    assert payload["ate"] == estimate.ate
    assert len(payload["cate"]) == n
    assert payload["refutations"]["refutation_passed"] is estimate.refutation_passed
    encoded = json.dumps(payload, sort_keys=True)
    assert "robustness_value_q100" in encoded

    # A near-null effect should have a smaller robustness value than a strong one.
    weak_outcome = 0.02 * treatment + rng.normal(0.0, 1.0, size=n)
    weak = estimate_dml_cate(x, treatment, weak_outcome, n_folds=4, seed=11)
    assert weak.sensitivity["robustness_value_q100"] < sensitivity["robustness_value_q100"]


def test_propensity_validation_and_overlap_diagnostics() -> None:
    props = validate_propensities([0.5, 0.25])
    np.testing.assert_allclose(props, [0.5, 0.25])
    for invalid in ([], [float("nan"), 0.5], [0.0, 0.5], [-0.1], [1.2]):
        with pytest.raises(ValueError):
            validate_propensities(invalid)
    with pytest.raises(ValueError):
        validate_propensities([[0.5, 0.5], [float("inf"), 0.5]])

    ok = propensity_overlap_diagnostics([0.5, 0.5], indicator=[1.0, 1.0])
    assert ok["status"] == "ok"
    assert ok["ess_fraction"] == pytest.approx(1.0)
    assert ok["max_weight_clipped"] == pytest.approx(2.0)
    assert ok["clipped_fraction"] == 0.0

    clipped = propensity_overlap_diagnostics(
        [0.001, 0.5], indicator=[1.0, 1.0], clip_min=0.01, overlap_floor=0.05
    )
    assert clipped["clipped_fraction"] == pytest.approx(0.5)
    assert clipped["max_weight_raw"] == pytest.approx(1000.0)
    assert clipped["max_weight_clipped"] == pytest.approx(100.0)
    assert any("clipped" in warning for warning in clipped["warnings"])
    assert any("overlap_floor" in warning for warning in clipped["warnings"])
    assert clipped["status"] == "warning"

    # One very large weight among zero-indicator rows gives low ESS fraction.
    low_ess = propensity_overlap_diagnostics(
        [0.01] + [0.5] * 9,
        indicator=[1.0] + [0.0] * 9,
        clip_min=0.01,
        overlap_floor=0.005,
        ess_fraction_min=0.2,
    )
    assert low_ess["ess"] == pytest.approx(1.0)
    assert low_ess["ess_fraction"] == pytest.approx(0.1)
    assert low_ess["status"] == "fail"
    assert any("low effective sample size" in warning for warning in low_ess["warnings"])
    with pytest.raises(ValueError, match="overlap check failed"):
        propensity_overlap_diagnostics(
            [0.01] + [0.5] * 9,
            indicator=[1.0] + [0.0] * 9,
            clip_min=0.01,
            overlap_floor=0.005,
            ess_fraction_min=0.2,
            strict=True,
        )
    # No active row at/above the overlap floor also fails closed under strict.
    with pytest.raises(ValueError, match="overlap"):
        propensity_overlap_diagnostics(
            [0.001, 0.002], indicator=[1.0, 1.0], overlap_floor=0.05, strict=True
        )
    with pytest.raises(ValueError):
        propensity_overlap_diagnostics([0.5, 0.5], indicator=[1.0])
    with pytest.raises(ValueError):
        propensity_overlap_diagnostics([0.5, 0.5], indicator=[1.0, 1.5])


def test_binary_calibration_and_combined_propensity_diagnostics() -> None:
    calibration = binary_calibration_diagnostics([0.2, 0.8], [0, 1], n_bins=1)
    assert calibration["brier"] == pytest.approx(0.04)
    assert calibration["log_loss"] == pytest.approx(-math.log(0.8), abs=1e-6)
    assert calibration["ece"] == pytest.approx(0.0)
    assert calibration["mce"] == pytest.approx(0.0)
    assert calibration["n"] == 2
    two_bin = binary_calibration_diagnostics([0.2, 0.8], [0, 1], n_bins=2)
    assert two_bin["ece"] == pytest.approx(0.2)
    assert two_bin["mce"] == pytest.approx(0.2)

    biased = binary_calibration_diagnostics([0.1, 0.9], [0.0, 0.0], n_bins=2)
    assert biased["ece"] == pytest.approx(0.5)
    assert biased["mce"] == pytest.approx(0.9)
    with pytest.raises(ValueError):
        binary_calibration_diagnostics([0.5], [0.5])
    with pytest.raises(ValueError):
        binary_calibration_diagnostics([1.2], [1.0])
    with pytest.raises(ValueError):
        binary_calibration_diagnostics([0.5, 0.5], [1.0])
    with pytest.raises(ValueError):
        binary_calibration_diagnostics([], [])

    combined = propensity_calibration_diagnostics(
        [0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 1.0, 0.0], strict=True
    )
    assert combined["status"] == "ok"
    assert combined["calibration"]["brier"] == pytest.approx(0.25)
    assert combined["overlap"]["ess_fraction"] == pytest.approx(0.5)


def test_action_distribution_validation() -> None:
    valid = validate_action_distribution([[0.2, 0.8], [0.5, 0.5]])
    np.testing.assert_allclose(valid.sum(axis=1), 1.0)
    for invalid in (
        [[0.5, 0.4]],
        [[1.2, -0.2]],
        [[0.0, 0.0]],
        [[0.5, float("nan")]],
        [],
        [0.5, 0.5],
    ):
        with pytest.raises(ValueError):
            validate_action_distribution(invalid)


def test_contextual_ope_matches_closed_form_exact_population() -> None:
    fixture = _exact_contextual_population()
    rewards = fixture["rewards"]
    props = fixture["propensities"]
    matches = fixture["action_match"]
    target_hat = fixture["target_hat"]
    logged_hat = fixture["logged_hat"]
    assert isinstance(rewards, np.ndarray) and isinstance(props, np.ndarray)
    assert isinstance(matches, np.ndarray)
    assert isinstance(target_hat, np.ndarray) and isinstance(logged_hat, np.ndarray)
    true_value = float(fixture["true_value"])
    weights = matches / props
    result = evaluate_ope(
        rewards,
        props,
        logged_hat,
        matches,
        target_predicted_rewards=target_hat,
        logged_predicted_rewards=logged_hat,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=100.0,
        support_floor=0.05,
        n_bootstrap=10,
        seed=3,
    )
    assert result.estimators["ips"].value == pytest.approx(true_value, abs=1e-12)
    assert result.estimators["snips"].value == pytest.approx(true_value, abs=1e-12)
    assert result.estimators["dr"].value == pytest.approx(true_value, abs=1e-12)
    assert result.estimators["switch"].value == pytest.approx(true_value, abs=1e-12)
    expected_dros = float(
        np.mean(target_hat + (10.0 * weights / (weights**2 + 10.0)) * (rewards - logged_hat))
    )
    assert result.estimators["dros"].value == pytest.approx(expected_dros, abs=1e-12)
    assert any("legacy" in warning for warning in result.warnings) is False
    for invalid_props in ([0.0, 0.5], [float("nan"), 0.5], [1.5, 0.5]):
        with pytest.raises(ValueError):
            evaluate_ope([1.0, 0.0], invalid_props, [0.5, 0.5])


def _slate_fixture() -> dict[str, object]:
    return {
        "slates": [[0, 1], [1, 0], [0, 2], [2, 1]],
        "rewards": [[1.0, 0.5], [0.2, 1.0], [0.8, 0.0], [0.4, 0.6]],
        "behavior_item": np.asarray([[0.5, 0.4], [0.5, 0.6], [0.3, 0.5], [0.4, 0.7]]),
        "target_item": np.asarray([[1.0, 0.8], [1.0, 0.9], [0.9, 1.0], [0.8, 1.0]]),
        "behavior_cascade": np.asarray([[0.5, 0.25], [0.5, 0.2], [0.4, 0.16], [0.4, 0.12]]),
        "target_cascade": np.asarray([[1.0, 0.8], [0.9, 0.72], [0.8, 0.6], [1.0, 0.7]]),
        "q_observed": np.asarray([[0.2, 0.1], [0.1, 0.3], [0.3, 0.0], [0.1, 0.2]]),
        "q_expected": np.asarray([[0.6, 0.3], [0.5, 0.4], [0.4, 0.2], [0.3, 0.4]]),
    }


def test_slate_ope_matches_closed_form_and_flags_overlap() -> None:
    fixture = _slate_fixture()
    rewards = np.asarray(fixture["rewards"], dtype=np.float64)
    behavior_item = fixture["behavior_item"]
    target_item = fixture["target_item"]
    behavior_cascade = fixture["behavior_cascade"]
    target_cascade = fixture["target_cascade"]
    assert isinstance(behavior_item, np.ndarray) and isinstance(target_item, np.ndarray)
    assert isinstance(behavior_cascade, np.ndarray) and isinstance(target_cascade, np.ndarray)
    result = evaluate_slate_ope(
        fixture["slates"],  # type: ignore[arg-type]
        fixture["rewards"],  # type: ignore[arg-type]
        pscore_item_position=behavior_item,
        target_pscore_item_position=target_item,
        pscore_cascade=behavior_cascade,
        target_pscore_cascade=target_cascade,
        q_hat_observed=fixture["q_observed"],  # type: ignore[arg-type]
        expected_q_hat_target=fixture["q_expected"],  # type: ignore[arg-type]
        n_bootstrap=25,
        seed=19,
        overlap_floor=0.05,
        ess_fraction_min=0.1,
    )
    iips_weights = target_item / behavior_item
    cascade_weights = target_cascade / behavior_cascade
    shifted = np.roll(cascade_weights, 1, axis=1)
    shifted[:, 0] = 1.0
    q_obs = np.asarray(fixture["q_observed"], dtype=np.float64)
    q_exp = np.asarray(fixture["q_expected"], dtype=np.float64)
    assert result["estimators"]["iips"]["value"] == pytest.approx(
        float(np.mean(np.sum(iips_weights * rewards, axis=1))), abs=1e-12
    )
    assert result["estimators"]["rips"]["value"] == pytest.approx(
        float(np.mean(np.sum(cascade_weights * rewards, axis=1))), abs=1e-12
    )
    assert result["estimators"]["cascade_dr"]["value"] == pytest.approx(
        float(np.mean(np.sum(cascade_weights * (rewards - q_obs) + shifted * q_exp, axis=1))),
        abs=1e-12,
    )
    assert result["overlap_diagnostics"]["status"] == "ok"
    assert result["overlap_diagnostics"]["behavior_propensity_min"] == pytest.approx(0.12)

    # All propensities below the overlap floor: fail-closed when strict.
    with pytest.raises(ValueError, match="overlap"):
        evaluate_slate_ope(
            [[0]],
            [[1.0]],
            pscore_item_position=[[0.001]],
            target_pscore_item_position=[[1.0]],
            n_bootstrap=5,
            overlap_floor=0.05,
            strict_overlap=True,
        )
    warned = evaluate_slate_ope(
        [[0]],
        [[1.0]],
        pscore_item_position=[[0.001]],
        target_pscore_item_position=[[1.0]],
        n_bootstrap=5,
        overlap_floor=0.05,
    )
    assert warned["overlap_diagnostics"]["status"] == "fail"
    assert any("overlap_floor" in warning for warning in warned["warnings"])

    # Low ESS fraction: warn normally and raise under strict_overlap.
    low_ess_kwargs = {
        "slates": [[0, 1], [1, 0]],
        "rewards": [[1.0, 1.0], [1.0, 1.0]],
        "pscore_item_position": [[0.5, 0.1], [0.5, 0.5]],
        "target_pscore_item_position": [[0.5, 1.0], [0.5, 0.5]],
        "n_bootstrap": 5,
        "ess_fraction_min": 0.9,
    }
    low = evaluate_slate_ope(**low_ess_kwargs)
    assert low["overlap_diagnostics"]["status"] == "fail"
    assert low["overlap_diagnostics"]["low_ess_estimators"] == ["iips"]
    assert any("low effective sample size" in warning for warning in low["warnings"])
    with pytest.raises(ValueError, match="low effective sample size"):
        evaluate_slate_ope(**{**low_ess_kwargs, "strict_overlap": True})


def test_evaluate_ope_strict_overlap_rejects_weak_overlap_and_low_ess() -> None:
    base = {
        "rewards": [1.0] * 10,
        "predicted_rewards": [0.5] * 10,
        "n_bootstrap": 10,
        "support_floor": 0.05,
        "clip_min": 0.01,
        "clip_max": 1.0,
    }
    weak = evaluate_ope(
        propensities=[0.001] + [0.5] * 9,
        action_match=[1.0] + [0.0] * 9,
        **base,
    )
    assert weak.support.support_violations == 1
    assert any("support_floor" in warning for warning in weak.warnings)
    with pytest.raises(ValueError, match="inadequate overlap"):
        evaluate_ope(
            propensities=[0.001] + [0.5] * 9,
            action_match=[1.0] + [0.0] * 9,
            strict_overlap=True,
            min_ess_fraction=0.1,
            **base,
        )
    low_ess = evaluate_ope(
        propensities=[0.001] + [0.5] * 19,
        action_match=[1.0] * 20,
        rewards=[1.0] * 20,
        predicted_rewards=[0.5] * 20,
        n_bootstrap=10,
        support_floor=0.0005,
        clip_min=0.01,
        clip_max=1.0,
    )
    assert low_ess.ess_fraction < 0.1
    assert low_ess.support.support_violations == 0
    with pytest.raises(ValueError, match="low effective sample size"):
        evaluate_ope(
            propensities=[0.001] + [0.5] * 19,
            action_match=[1.0] * 20,
            rewards=[1.0] * 20,
            predicted_rewards=[0.5] * 20,
            n_bootstrap=10,
            support_floor=0.0005,
            clip_min=0.01,
            clip_max=1.0,
            strict_overlap=True,
            min_ess_fraction=0.1,
        )
