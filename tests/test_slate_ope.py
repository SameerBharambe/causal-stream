from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from causal_stream.slate_ope import evaluate_slate_ope

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_SCRIPT = ROOT / "benchmarks" / "run_ope_validation.py"


def test_overflowing_contributions_fail_closed() -> None:
    with pytest.raises(ValueError, match="not finite|overflow"):
        evaluate_slate_ope(
            [[0, 1]],
            [[1e308, 1e308]],
            pscore_item_position=[[0.5, 0.5]],
            target_pscore_item_position=[[1.0, 1.0]],
            n_bootstrap=10,
        )
    with pytest.raises(ValueError, match="not finite|overflow"):
        evaluate_slate_ope(
            [[0, 1]],
            [[1e300, 1e300]],
            pscore_item_position=[[1e-300, 1e-300]],
            target_pscore_item_position=[[1.0, 1.0]],
            n_bootstrap=10,
        )


def test_iips_exact_value_ess_and_bootstrap() -> None:
    result = evaluate_slate_ope(
        [[0, 1], [1, 0]],
        [[1.0, 0.0], [0.0, 1.0]],
        pscore_item_position=[[0.5, 0.5], [0.5, 0.5]],
        target_pscore_item_position=[[1.0, 1.0], [1.0, 1.0]],
        n_bootstrap=25,
        seed=11,
    )
    assert result["available_estimators"] == ["iips"]
    iips = result["estimators"]["iips"]
    assert iips["value"] == pytest.approx(2.0)
    assert iips["ci_lower"] == pytest.approx(2.0)
    assert iips["ci_upper"] == pytest.approx(2.0)
    assert iips["std"] == pytest.approx(0.0)
    # Weights are all 2: ESS = (4*2)^2 / (4*4) = 4, slots = 4.
    assert iips["ess"] == pytest.approx(4.0)
    assert iips["ess_fraction"] == pytest.approx(1.0)
    assert iips["max_weight"] == pytest.approx(2.0)
    assert iips["max_weight_raw"] == pytest.approx(2.0)
    assert iips["weights_clipped"] is False
    assert [row["slate_index"] for row in iips["top_slate_contributions"]] == [0, 1]
    assert sum(row["abs_share"] for row in iips["top_slate_contributions"]) == pytest.approx(1.0)


def test_rips_exact_value_and_ess() -> None:
    result = evaluate_slate_ope(
        [[0, 1]],
        [[1.0, 0.5]],
        pscore_cascade=[[0.5, 0.25]],
        target_pscore_cascade=[[1.0, 1.0]],
        n_bootstrap=10,
        seed=3,
    )
    assert result["available_estimators"] == ["rips"]
    rips = result["estimators"]["rips"]
    # Weights: [1/0.5, 1/0.25] = [2, 4]; contribution = 2*1 + 4*0.5 = 4.
    assert rips["value"] == pytest.approx(4.0)
    assert rips["ess"] == pytest.approx((2.0 + 4.0) ** 2 / (4.0 + 16.0))
    assert rips["ess_fraction"] == pytest.approx(1.8 / 2.0)
    assert rips["max_weight"] == pytest.approx(4.0)


def test_cascade_dr_exact_value_and_shifted_prefix_weights() -> None:
    single = evaluate_slate_ope(
        [[0, 1]],
        [[1.2, -0.4]],
        pscore_cascade=[[0.5, 0.25]],
        target_pscore_cascade=[[1.0, 1.0]],
        q_hat_observed=[[0.2, 0.1]],
        expected_q_hat_target=[[0.6, 0.3]],
        n_bootstrap=10,
        seed=5,
    )
    cascade = single["estimators"]["cascade_dr"]
    # iw = [2, 4]; shifted prefix weights = [1, 2].
    # slot 0: 2*(1.2-0.2) + 1*0.6 = 2.6
    # slot 1: 4*(-0.4-0.1) + 2*0.3 = -1.4; slate total = 1.2
    assert cascade["value"] == pytest.approx(1.2)
    assert cascade["max_weight"] == pytest.approx(4.0)
    assert cascade["ess"] == pytest.approx(1.8)

    # Two slates verify the shifted prefix weight resets to 1 at each slate boundary.
    two = evaluate_slate_ope(
        [[0, 1], [0, 1]],
        [[0.0, 0.0], [0.0, 0.0]],
        pscore_cascade=[[0.5, 0.25], [1.0 / 3.0, 0.2]],
        target_pscore_cascade=[[1.0, 1.0], [1.0, 1.0]],
        q_hat_observed=[[0.0, 0.0], [0.0, 0.0]],
        expected_q_hat_target=[[1.0, 1.0], [1.0, 1.0]],
        n_bootstrap=10,
        seed=5,
    )
    # Weights per slate: [2,4] and [3,5]. Each slate contributes 1 + first weight.
    assert two["estimators"]["cascade_dr"]["value"] == pytest.approx((3.0 + 4.0) / 2.0)


def test_estimator_availability_from_partial_inputs() -> None:
    slates = [[0, 1], [1, 0]]
    rewards = [[1.0, 0.0], [0.0, 1.0]]
    item = [[0.5, 0.5], [0.5, 0.5]]
    cascade = [[0.5, 0.25], [0.5, 0.25]]
    q_obs = [[0.2, 0.1], [0.2, 0.1]]
    q_exp = [[0.3, 0.2], [0.3, 0.2]]

    iips_only = evaluate_slate_ope(
        slates,
        rewards,
        pscore_item_position=item,
        target_pscore_item_position=item,
        n_bootstrap=10,
    )
    assert iips_only["available_estimators"] == ["iips"]

    rips_only = evaluate_slate_ope(
        slates,
        rewards,
        pscore_cascade=cascade,
        target_pscore_cascade=cascade,
        n_bootstrap=10,
    )
    assert rips_only["available_estimators"] == ["rips"]

    cascade_only = evaluate_slate_ope(
        slates,
        rewards,
        pscore_cascade=cascade,
        target_pscore_cascade=cascade,
        q_hat_observed=q_obs,
        expected_q_hat_target=q_exp,
        n_bootstrap=10,
    )
    assert cascade_only["available_estimators"] == ["rips", "cascade_dr"]

    all_inputs = evaluate_slate_ope(
        slates,
        rewards,
        pscore_item_position=item,
        target_pscore_item_position=item,
        pscore_cascade=cascade,
        target_pscore_cascade=cascade,
        q_hat_observed=q_obs,
        expected_q_hat_target=q_exp,
        n_bootstrap=10,
    )
    assert all_inputs["available_estimators"] == ["iips", "rips", "cascade_dr"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"pscore_item_position": [[0.5, 0.5]]},
        {"pscore_cascade": [[0.5, 0.25]]},
        {"q_hat_observed": [[0.2, 0.1]], "expected_q_hat_target": [[0.3, 0.2]]},
        {
            "pscore_cascade": [[0.5, 0.25]],
            "target_pscore_cascade": [[0.8, 0.4]],
            "q_hat_observed": [[0.2, 0.1]],
        },
        {
            "pscore_item_position": [[0.5, 0.5]],
            "target_pscore_item_position": [[0.5, 0.5]],
            "pscore_cascade": [[0.5, 0.25]],
            "target_pscore_cascade": [[0.8, 0.4]],
            "q_hat_observed": [[0.2, 0.1]],
            "expected_q_hat_target": [[0.3, 0.2]],
            "clip_max": 0.5,
            "clip_min": 1.0,
        },
    ],
)
def test_incomplete_or_invalid_inputs_fail_closed(kwargs) -> None:
    with pytest.raises(ValueError):
        evaluate_slate_ope([[0, 1]], [[1.0, 0.0]], n_bootstrap=10, **kwargs)


@pytest.mark.parametrize(
    "slates,rewards",
    [
        ([], []),
        ([[0, 1], [1]], [[1.0, 0.0], [0.0, 1.0]]),
        ([[]], [[]]),
        ([[True, 1]], [[1.0, 0.0]]),
        ([[0.5, 1]], [[1.0, 0.0]]),
        ([[0, 1]], [[1.0]]),
        ([[0, 1]], [[1.0], [2.0]]),
        ([[0, 1]], [[1.0, float("nan")]]),
        ([[0, 1]], [[1.0, float("inf")]]),
    ],
)
def test_slate_and_reward_validation(slates, rewards) -> None:
    with pytest.raises(ValueError):
        evaluate_slate_ope(
            slates,
            rewards,
            pscore_cascade=[[0.5, 0.25]] * max(1, len(slates)),
            target_pscore_cascade=[[0.5, 0.25]] * max(1, len(slates)),
            n_bootstrap=10,
        )


@pytest.mark.parametrize(
    "matrix,changed",
    [
        ([[0.0, 0.5], [0.5, 0.5]], "behavior"),
        ([[1.1, 0.5], [0.5, 0.5]], "behavior"),
        ([[0.5, 0.5], [0.5, float("nan")]], "behavior"),
        ([[0.5, 0.5], [0.5, 0.5]], "target_shape"),
        ([[0.0, 0.5], [0.5, 0.5]], "target"),
        ([[0.5, 0.5], [0.5, 0.5]], "q_shape"),
        ([[0.5, float("nan")], [0.5, 0.5]], "q_nan"),
    ],
)
def test_propensity_and_q_validation(matrix, changed) -> None:
    slates = [[0, 1], [1, 0]]
    rewards = [[1.0, 0.0], [0.0, 1.0]]
    kwargs: dict[str, object] = {
        "pscore_item_position": [[0.5, 0.5], [0.5, 0.5]],
        "target_pscore_item_position": [[0.5, 0.5], [0.5, 0.5]],
    }
    if changed == "behavior":
        kwargs["pscore_item_position"] = matrix
    elif changed == "target":
        kwargs["target_pscore_item_position"] = matrix
    elif changed == "target_shape":
        kwargs["target_pscore_item_position"] = [[0.5, 0.5]]
    elif changed == "q_shape":
        kwargs["q_hat_observed"] = [[0.2, 0.1]]
        kwargs["expected_q_hat_target"] = [[0.2, 0.1]]
    elif changed == "q_nan":
        kwargs["q_hat_observed"] = matrix
        kwargs["expected_q_hat_target"] = [[0.2, 0.1], [0.2, 0.1]]
    with pytest.raises(ValueError):
        evaluate_slate_ope(slates, rewards, n_bootstrap=10, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_bootstrap": 1},
        {"n_bootstrap": True},
        {"confidence": 0.0},
        {"confidence": 1.0},
        {"confidence": float("nan")},
        {"clip_min": -0.1},
        {"clip_min": float("nan")},
        {"clip_max": 0.0},
        {"clip_max": float("inf")},
        {"clip_min": 2.0, "clip_max": 1.0},
    ],
)
def test_scalar_parameter_validation(kwargs) -> None:
    with pytest.raises(ValueError):
        evaluate_slate_ope(
            [[0, 1]],
            [[1.0, 0.0]],
            pscore_cascade=[[0.5, 0.25]],
            target_pscore_cascade=[[0.5, 0.25]],
            **kwargs,
        )


def test_deterministic_seeded_bootstrap_and_paired_draws() -> None:
    rng = np.random.default_rng(7)
    slates = [[int(a), int(b)] for a, b in rng.integers(0, 4, size=(24, 2))]
    rewards = rng.integers(0, 2, size=(24, 2)).astype(float)
    behavior = rng.uniform(0.2, 0.8, size=(24, 2))
    target = rng.uniform(0.2, 0.8, size=(24, 2))
    q_obs = rng.uniform(0.0, 1.0, size=(24, 2))
    q_exp = rng.uniform(0.0, 1.0, size=(24, 2))
    kwargs = {
        "pscore_item_position": behavior,
        "target_pscore_item_position": target,
        "pscore_cascade": np.cumprod(behavior, axis=1),
        "target_pscore_cascade": np.cumprod(target, axis=1),
        "q_hat_observed": q_obs,
        "expected_q_hat_target": q_exp,
        "n_bootstrap": 40,
        "confidence": 0.9,
        "seed": 19,
    }
    first = evaluate_slate_ope(slates, rewards, **kwargs)
    second = evaluate_slate_ope(slates, rewards, **kwargs)
    assert first == second
    assert first["confidence"] == pytest.approx(0.9)
    for name in ("iips", "rips", "cascade_dr"):
        est = first["estimators"][name]
        assert np.isfinite(est["value"])
        assert est["ci_lower"] <= est["value"] <= est["ci_upper"]
        assert est["std"] >= 0.0
        assert est["ess"] > 0.0
        assert 0.0 < est["ess_fraction"] <= 1.0
        assert est["ci_upper"] - est["ci_lower"] >= 0.0
    # Same seed pairs bootstrap draws: changing only q inputs must not change IIPS/RIPS.
    changed_q = evaluate_slate_ope(
        slates,
        rewards,
        **{**kwargs, "q_hat_observed": q_obs * 2.0, "expected_q_hat_target": q_exp * 0.5},
    )
    assert changed_q["estimators"]["iips"] == first["estimators"]["iips"]
    assert changed_q["estimators"]["rips"] == first["estimators"]["rips"]
    assert changed_q["estimators"]["cascade_dr"]["value"] != pytest.approx(
        first["estimators"]["cascade_dr"]["value"]
    )


def test_weight_clipping_changes_estimand_and_is_flagged() -> None:
    result = evaluate_slate_ope(
        [[0], [0], [0], [0]],
        [[1.0], [1.0], [1.0], [1.0]],
        pscore_item_position=[[0.1], [0.1], [0.1], [0.1]],
        target_pscore_item_position=[[1.0], [1.0], [1.0], [1.0]],
        clip_max=5.0,
        n_bootstrap=20,
        seed=4,
    )
    iips = result["estimators"]["iips"]
    assert iips["value"] == pytest.approx(5.0)
    assert iips["max_weight_raw"] == pytest.approx(10.0)
    assert iips["max_weight"] == pytest.approx(5.0)
    assert iips["weights_clipped"] is True
    assert any("clipped" in warning for warning in result["warnings"])
    unclipped = evaluate_slate_ope(
        [[0], [0], [0], [0]],
        [[1.0], [1.0], [1.0], [1.0]],
        pscore_item_position=[[0.1], [0.1], [0.1], [0.1]],
        target_pscore_item_position=[[1.0], [1.0], [1.0], [1.0]],
        n_bootstrap=20,
        seed=4,
    )
    assert unclipped["estimators"]["iips"]["value"] == pytest.approx(10.0)
    assert unclipped["estimators"]["iips"]["weights_clipped"] is False


def test_signed_slate_contributions_cancel_safely() -> None:
    result = evaluate_slate_ope(
        [[0], [0]],
        [[1.0], [-1.0]],
        pscore_item_position=[[0.5], [0.5]],
        target_pscore_item_position=[[1.0], [1.0]],
        n_bootstrap=20,
        seed=2,
    )
    iips = result["estimators"]["iips"]
    assert iips["value"] == pytest.approx(0.0)
    assert iips["ci_lower"] <= 0.0 <= iips["ci_upper"]
    assert iips["ci_lower"] == pytest.approx(-iips["ci_upper"])
    top = iips["top_slate_contributions"]
    assert len(top) == 2
    assert {row["slate_index"] for row in top} == {0, 1}
    assert sum(row["contribution"] for row in top) == pytest.approx(0.0)
    assert all(row["abs_share"] == pytest.approx(0.5) for row in top)


def test_degenerate_zero_rewards_and_few_slate_warning() -> None:
    result = evaluate_slate_ope(
        [[0, 1], [1, 0]],
        [[0.0, 0.0], [0.0, 0.0]],
        pscore_item_position=[[0.5, 0.5], [0.5, 0.5]],
        target_pscore_item_position=[[0.5, 0.5], [0.5, 0.5]],
        pscore_cascade=[[0.5, 0.25], [0.5, 0.25]],
        target_pscore_cascade=[[0.5, 0.25], [0.5, 0.25]],
        q_hat_observed=[[0.0, 0.0], [0.0, 0.0]],
        expected_q_hat_target=[[0.0, 0.0], [0.0, 0.0]],
        n_bootstrap=10,
    )
    for name in ("iips", "rips", "cascade_dr"):
        est = result["estimators"][name]
        assert est["value"] == pytest.approx(0.0)
        assert est["ci_lower"] == pytest.approx(0.0)
        assert est["ci_upper"] == pytest.approx(0.0)
        assert est["std"] == pytest.approx(0.0)
    assert any("fewer than 30" in warning for warning in result["warnings"])
    assert any("bootstrap resamples" in warning for warning in result["warnings"])


def test_validation_cli_smoke(tmp_path) -> None:
    out_path = tmp_path / "ope_validation.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(VALIDATION_SCRIPT),
            "--replications",
            "3",
            "--samples",
            "120",
            "--slates",
            "24",
            "--n-bootstrap",
            "20",
            "--seed",
            "5",
            "--json-out",
            str(out_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert report == saved
    assert report["schema_version"] == 1
    assert report["status"] == "SYNTHETIC"
    assert report["manifest"]["status"] == "SYNTHETIC"
    assert report["manifest"]["schema_version"] == 1
    assert report["manifest"]["replications"] == 3
    assert report["manifest"]["n_bootstrap"] == 20
    assert "git_commit" in report["manifest"] and isinstance(report["manifest"]["git_dirty"], bool)
    assert "run_ope_validation.py" in report["manifest"]["command"]
    assert report["manifest"]["packages"]["numpy"] == np.__version__
    assert len(report["manifest"]["limitations"]) >= 4
    scenarios = {scenario["name"]: scenario for scenario in report["scenarios"]}
    assert set(scenarios) == {
        "moderate_overlap_oracle_q",
        "weak_overlap_oracle_q",
        "moderate_overlap_misspecified_q",
        "very_weak_overlap_oracle_q",
        "limited_support_oracle_q",
        "slate_moderate_oracle_q",
        "slate_moderate_misspecified_q",
        "slate_weak_overlap_oracle_q",
        "slate_very_weak_overlap_oracle_q",
    }
    item = scenarios["moderate_overlap_oracle_q"]
    assert set(item["estimators"]) == {"ips", "snips", "dr", "dros", "switch"}
    assert set(item["paired_differences"]) == {"ips", "snips", "dr", "dros", "switch"}
    assert item["q_contract"] == "two_model"
    for metrics in [*item["estimators"].values(), *item["paired_differences"].values()]:
        assert metrics["replications"] == 3
        for key in (
            "true_value",
            "mean_estimate",
            "bias",
            "variance",
            "rmse",
            "ci_coverage",
            "coverage_mc_se",
            "mean_ci_width",
        ):
            assert np.isfinite(metrics[key]), key
        assert 0.0 <= metrics["ci_coverage"] <= 1.0
        assert metrics["mean_ci_width"] >= 0.0
        assert metrics["rmse"] >= 0.0
    slate = scenarios["slate_moderate_oracle_q"]
    assert set(slate["estimators"]) == {"iips", "rips", "cascade_dr"}
    assert slate["slate_length"] == 3
    assert slate["estimators"]["iips"]["mean_ess"] > 0.0
    misspecified = scenarios["slate_moderate_misspecified_q"]
    assert misspecified["q_model"] == "misspecified_scale_0.4"
    # JSON must contain no NaN or Infinity tokens.
    json.dumps(report, allow_nan=False)


def test_validation_cli_rejects_invalid_arguments() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(VALIDATION_SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--replications" in help_proc.stdout and "--n-bootstrap" in help_proc.stdout
    proc = subprocess.run(
        [sys.executable, str(VALIDATION_SCRIPT), "--replications", "0"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 2
    assert "replications" in proc.stderr
    proc = subprocess.run(
        [sys.executable, str(VALIDATION_SCRIPT), "--n-bootstrap", "1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 2
    assert "n-bootstrap" in proc.stderr
