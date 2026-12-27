"""Internal-consistency tests for the OPE reference fixture (no optional OBP import)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from causal_stream.recsys_ranker import evaluate_ope

_FIXTURE_SCRIPT = (
    Path(__file__).resolve().parents[1] / "research" / "benchmarks" / "run_ope_fixture_reference.py"
)


def _load_fixture_module() -> Any:
    spec = importlib.util.spec_from_file_location("ope_reference_fixture", _FIXTURE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evaluate(fixture: dict[str, np.ndarray]) -> Any:
    module = _load_fixture_module()
    return module.evaluate_ope(
        fixture["rewards"],
        fixture["propensities"],
        fixture["logged_hat"],
        fixture["target_action_prob"],
        target_predicted_rewards=fixture["target_hat"],
        logged_predicted_rewards=fixture["logged_hat"],
        clip_min=module.CLIP_MIN,
        clip_max=1.0,
        shrinkage=module.SHRINKAGE,
        switch_threshold=module.SWITCH_THRESHOLD,
        n_bootstrap=30,
        seed=11,
    )


def test_fixture_is_deterministic_and_valid() -> None:
    module = _load_fixture_module()
    first = module.build_fixture()
    second = module.build_fixture()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["rewards"].shape == (module.N_ROWS,)
    assert first["propensities"].shape == (module.N_ROWS,)
    assert np.all(first["propensities"] >= module.CLIP_MIN)
    assert np.all(first["propensities"] <= 1.0)
    np.testing.assert_allclose(first["target_probs"].sum(axis=1), 1.0)
    assert np.all(first["target_action_prob"] >= 0.0) and np.all(first["target_action_prob"] <= 1.0)


def test_evaluator_matches_closed_form_definitions() -> None:
    module = _load_fixture_module()
    fixture = module.build_fixture()
    result = _evaluate(fixture)
    r = fixture["rewards"]
    p = fixture["propensities"]
    pi = fixture["target_action_prob"]
    weights = pi / p
    residual = r - fixture["logged_hat"]
    expected_ips = float(np.mean(weights * r))
    expected_snips = float(np.sum(weights * r) / np.sum(weights))
    expected_dr = float(np.mean(fixture["target_hat"] + weights * residual))
    # Su et al. DRos weight: lambda / (w^2 + lambda) * w (same as OBP).
    dros_weight = weights * module.SHRINKAGE / (weights**2 + module.SHRINKAGE)
    expected_dros = float(np.mean(fixture["target_hat"] + dros_weight * residual))
    switch_weight = np.where(weights <= module.SWITCH_THRESHOLD, weights, 0.0)
    expected_switch = float(np.mean(fixture["target_hat"] + switch_weight * residual))

    estimates = {name: report.value for name, report in result.estimators.items()}
    assert estimates["ips"] == pytest.approx(expected_ips, abs=1e-12)
    assert estimates["snips"] == pytest.approx(expected_snips, abs=1e-12)
    assert estimates["dr"] == pytest.approx(expected_dr, abs=1e-12)
    assert estimates["dros"] == pytest.approx(expected_dros, abs=1e-12)
    assert estimates["switch"] == pytest.approx(expected_switch, abs=1e-12)
    assert estimates["switch"] <= estimates["dr"] + 1e-12  # weights above tau=10 are zeroed
    assert 0.0 < result.ess_fraction <= 1.0
    assert result.input_contract == "two_model"


def test_report_includes_support_diagnostics_and_warns_on_legacy_contract() -> None:
    module = _load_fixture_module()
    fixture = module.build_fixture()
    result = _evaluate(fixture)
    support = result.support.as_dict()
    assert support["support_floor"] > 0.0
    assert support["propensity_min"] >= module.CLIP_MIN
    assert support["max_weight_clipped"] >= 1.0
    legacy = evaluate_ope(
        fixture["rewards"],
        fixture["propensities"],
        fixture["logged_hat"],
        fixture["target_action_prob"],
        clip_min=module.CLIP_MIN,
        n_bootstrap=20,
        seed=3,
    )
    assert legacy.input_contract == "legacy_single_model"
    assert any("legacy" in warning.lower() for warning in legacy.warnings)
