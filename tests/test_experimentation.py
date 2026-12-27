"""Tests for deterministic experimentation, SRM, CUPED, sequential and design helpers."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from causal_stream import experimentation as exp

# ---------------------------------------------------------------------------
# Deterministic assignment and switchback
# ---------------------------------------------------------------------------


def test_assign_arm_is_reproducible_weighted_and_domain_separated() -> None:
    arms = {"control": 0.7, "treatment": 0.3}
    first = [exp.assign_arm(f"user-{i}", "exp-1", arms, salt="s") for i in range(5000)]
    second = [exp.assign_arm(f"user-{i}", "exp-1", arms, salt="s") for i in range(5000)]
    assert first == second
    share_treatment = first.count("treatment") / len(first)
    assert 0.27 <= share_treatment <= 0.33
    assert exp.assign_arm("user-1", "exp-1", arms, salt="other") in arms
    assert exp.assign_arm("user-1", "exp-2", arms, salt="s") in arms
    assert exp.assign_cluster("cluster-1", "exp-1", arms, salt="s") in arms
    # Equal-weight sequence form.
    assert exp.assign_arm("user-1", "exp-1", ["a", "b", "c"]) in {"a", "b", "c"}


def test_assign_arm_validation_and_normalization() -> None:
    weights = exp._normalize_weights({"a": 2, "b": 2})
    assert weights == {"a": 0.5, "b": 0.5}
    assert exp._normalize_weights(weights={"x": 1, "y": 3}) == {
        "x": 0.25,
        "y": 0.75,
    }
    assert exp._normalize_weights(None, weights=[1, 1, 2]) == {
        "arm_0": 0.25,
        "arm_1": 0.25,
        "arm_2": 0.5,
    }
    for arms in [
        {},
        {"a": 0, "b": 0},
        {"a": -1, "b": 2},
        {"a": float("nan")},
        ["a", "a"],
        ["a", ""],
    ]:
        with pytest.raises(ValueError):
            exp._normalize_weights(arms)
    with pytest.raises(ValueError):
        exp.assign_arm("", "exp", ["a", "b"])
    with pytest.raises(ValueError):
        exp.assign_arm("u", "", ["a", "b"])
    with pytest.raises(ValueError):
        exp._normalize_weights(["a", "b", "c"], weights=[1, 2])


def test_assignment_diagnostics_and_unknown_arm() -> None:
    assignments = {f"u{i}": "a" if i < 700 else "b" for i in range(1000)}
    diag = exp.assignment_diagnostics(assignments, {"a": 0.6, "b": 0.4}, alpha=0.001)
    assert diag.total == 1000
    assert diag.arms[0].assigned == 700
    assert diag.max_abs_deviation == pytest.approx(0.1)
    assert diag.srm.srm_detected is True
    equal = exp.assignment_diagnostics(["a", "b"] * 50)
    assert equal.max_abs_deviation == 0.0
    assert equal.srm.status == "ok"
    with pytest.raises(ValueError):
        exp.assignment_diagnostics(["a", "c"], ["a", "b"])
    with pytest.raises(ValueError):
        exp.assignment_diagnostics([], ["a", "b"])


def test_switchback_schedule_balance_boundaries_and_weighting() -> None:
    schedule = exp.switchback_schedule(
        "exp-sw", ["a", "b"], block_size_s=60.0, n_blocks=6, salt="seed", start_ts=100.0
    )
    assert schedule.arm_counts == {"a": 3, "b": 3}
    assert schedule.balance_max_abs_deviation == 0.0
    assert len(schedule.blocks) == 6
    assert schedule.arm_at(100.0) == schedule.blocks[0].arm
    assert schedule.arm_at(159.99) == schedule.blocks[0].arm
    assert schedule.arm_at(160.0) == schedule.blocks[1].arm
    assert schedule.arm_at(459.9) == schedule.blocks[5].arm
    with pytest.raises(ValueError):
        schedule.arm_at(99.9)
    with pytest.raises(ValueError):
        schedule.arm_at(460.0)
    other = exp.switchback_schedule(
        "exp-sw", ["a", "b"], block_size_s=60.0, n_blocks=6, salt="different"
    )
    assert isinstance(other.blocks[0].arm, str)
    weighted = exp.switchback_schedule(
        "exp-w", {"a": 0.75, "b": 0.25}, block_size_s=10.0, n_blocks=400
    )
    assert 0.25 <= weighted.arm_counts["b"] / 400 <= 0.35
    assert weighted.balance_max_abs_deviation < 0.05
    for kwargs in [
        {"experiment_id": "", "block_size_s": 1.0, "n_blocks": 1},
        {"experiment_id": "e", "block_size_s": 0.0, "n_blocks": 1},
        {"experiment_id": "e", "block_size_s": float("inf"), "n_blocks": 1},
        {"experiment_id": "e", "block_size_s": 1.0, "n_blocks": 0},
        {"experiment_id": "e", "block_size_s": 1.0, "n_blocks": 1.5},
        {"experiment_id": "e", "block_size_s": 1.0, "n_blocks": 100_001},
    ]:
        with pytest.raises(ValueError):
            exp.switchback_schedule(arms=["a", "b"], **kwargs)
    with pytest.raises(ValueError):
        exp.switchback_schedule("e", ["a", "b"], 1.0, 1, start_ts=float("nan"))


# ---------------------------------------------------------------------------
# SRM, chi-square and binomial helpers
# ---------------------------------------------------------------------------


def test_chi_square_survival_known_values_and_validation() -> None:
    assert exp.chi_square_survival(3.841458820694124, 1) == pytest.approx(0.05, abs=1e-10)
    assert exp.chi_square_survival(5.991464547107979, 2) == pytest.approx(0.05, abs=1e-10)
    assert exp.chi_square_survival(7.814727903251179, 3) == pytest.approx(0.05, abs=1e-9)
    assert exp.chi_square_survival(0.0, 4) == 1.0
    assert exp.chi_square_survival(100.0, 3) < 1e-15
    for args in [(-1.0, 1), (float("nan"), 1), (1.0, 0), (1.0, 1.5)]:
        with pytest.raises(ValueError):
            exp.chi_square_survival(*args)


def test_regularized_gamma_and_beta_edges() -> None:
    assert exp.regularized_gamma_q(1.0, 0.0) == 1.0
    assert exp.regularized_gamma_q(1.0, 1.0) == pytest.approx(math.exp(-1.0), rel=1e-12)
    with pytest.raises(ValueError):
        exp.regularized_gamma_q(0.0, 1.0)
    with pytest.raises(ValueError):
        exp.regularized_gamma_q(1.0, -1.0)
    assert exp.regularized_incomplete_beta(0.0, 2.0, 3.0) == 0.0
    assert exp.regularized_incomplete_beta(1.0, 2.0, 3.0) == 1.0
    assert exp.regularized_incomplete_beta(0.5, 1.0, 1.0) == pytest.approx(0.5)
    # I_0.5(2, 2) = 0.5; I_0.3(2, 3) = 6x^2 - 8x^3 + 3x^4 = 0.3483.
    assert exp.regularized_incomplete_beta(0.3, 2.0, 3.0) == pytest.approx(0.3483, abs=1e-5)
    with pytest.raises(ValueError):
        exp.regularized_incomplete_beta(1.2, 1.0, 1.0)
    with pytest.raises(ValueError):
        exp.regularized_incomplete_beta(0.5, 0.0, 1.0)


def test_srm_diagnostic_balanced_skewed_multiarm_and_underpowered() -> None:
    balanced = exp.srm_diagnostic({"a": 500, "b": 500})
    assert balanced.status == "ok"
    assert balanced.srm_detected is False
    assert balanced.chi_square == pytest.approx(0.0)
    assert balanced.p_value == pytest.approx(1.0)
    skewed = exp.srm_diagnostic({"a": 600, "b": 400}, alpha=0.001)
    assert skewed.srm_detected is True
    assert skewed.status == "srm_detected"
    assert skewed.p_value is not None and skewed.p_value < 1e-8
    assert skewed.arms[0].relative_difference == pytest.approx(0.2)
    assert skewed.arms[1].relative_difference == pytest.approx(-0.2)
    multi = exp.srm_diagnostic([1000, 1000, 100], alpha=0.001)
    assert multi.degrees_of_freedom == 2
    assert multi.srm_detected is True
    small = exp.srm_diagnostic({"a": 4, "b": 2}, min_expected_count=5.0)
    assert small.underpowered is True
    assert small.status == "underpowered"
    assert small.p_value is None and small.chi_square is None and small.srm_detected is False
    weighted = exp.srm_diagnostic({"a": 750, "b": 250}, {"a": 0.75, "b": 0.25})
    assert weighted.status == "ok"
    assert weighted.arms[0].expected == pytest.approx(750.0)


def test_srm_validation_errors() -> None:
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 10})
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 0, "b": 0})
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": -1, "b": 10})
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 1.5, "b": 10})
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": True, "b": 10})
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 10, "b": 10}, {"a": 1.0, "c": 1.0})
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 10, "b": 10}, [1.0])
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 10, "b": 10}, alpha=0.0)
    with pytest.raises(ValueError):
        exp.srm_diagnostic({"a": 10, "b": 10}, min_expected_count=-1.0)


def test_binomial_srm_and_two_sided_p_value() -> None:
    assert exp.binomial_two_sided_p_value(5, 10, 0.5) == pytest.approx(1.0)
    assert exp.binomial_two_sided_p_value(9, 10, 0.5) == pytest.approx(22.0 / 1024.0)
    assert exp.binomial_two_sided_p_value(10, 10, 0.5) == pytest.approx(2.0 / 1024.0)
    assert exp.binomial_two_sided_p_value(0, 10, 0.2) == pytest.approx(2.0 * 0.2**10)
    balanced = exp.binomial_srm_test(500, 500)
    assert balanced.status == "ok"
    assert balanced.p_value > 0.99
    skewed = exp.binomial_srm_test(600, 400)
    assert skewed.srm_detected is True
    assert skewed.p_value < 1e-9
    small = exp.binomial_srm_test(2, 1)
    assert small.underpowered is True
    assert small.status == "underpowered"
    assert small.srm_detected is False and small.p_value == 0.0
    for args in [(-1, 5), (0, 0), (1.5, 5), (True, 5)]:
        with pytest.raises(ValueError):
            exp.binomial_srm_test(*args)
    with pytest.raises(ValueError):
        exp.binomial_srm_test(5, 5, expected_ratio=0.0)
    with pytest.raises(ValueError):
        exp.binomial_srm_test(5, 5, alpha=1.0)
    with pytest.raises(ValueError):
        exp.binomial_two_sided_p_value(1, 0, 0.5)
    with pytest.raises(ValueError):
        exp.binomial_two_sided_p_value(-1, 5, 0.5)
    with pytest.raises(ValueError):
        exp.binomial_two_sided_p_value(1, 5, 1.0)


def test_aa_validation_is_deterministic_and_passes_under_null() -> None:
    first = exp.aa_validation("aa-exp", {"a": 0.5, "b": 0.5}, 300, n_replicates=30, seed=7)
    second = exp.aa_validation("aa-exp", {"a": 0.5, "b": 0.5}, 300, n_replicates=30, seed=7)
    assert first == second
    assert first.passed is True
    assert first.underpowered_replicates == 0
    assert first.srm_false_positive_rate <= 0.25
    assert first.outcome_false_positive_rate <= 0.25
    assert first.mean_max_balance_error < 0.1
    assert first.monte_carlo_margin > 0.0
    three = exp.aa_validation(
        "aa-3", {"a": 0.5, "b": 0.3, "c": 0.2}, 400, n_replicates=12, seed=3, alpha=0.05
    )
    assert three.arms == ["a", "b", "c"]
    assert 0.0 <= three.srm_false_positive_rate <= 1.0
    for kwargs in [
        {"n_units": 1},
        {"n_units": 100, "n_replicates": 0},
        {"n_units": 100, "alpha": 0.0},
        {"n_units": 100, "outcome_probability": 1.0},
        {"n_units": 100, "n_replicates": 5001},
        {"n_units": 1_000_001, "n_replicates": 1},
    ]:
        with pytest.raises(ValueError):
            exp.aa_validation("e", ["a", "b"], **kwargs)
    with pytest.raises(ValueError):
        exp.aa_validation("e", ["a"], 100)
    with pytest.raises(ValueError):
        exp.aa_validation("", ["a", "b"], 100)


# ---------------------------------------------------------------------------
# CUPED
# ---------------------------------------------------------------------------


def test_cuped_adjust_removes_linear_covariate_and_reports_variance() -> None:
    pre = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    outcomes = [10.0 + 2.0 * x for x in pre]
    result = exp.cuped_adjust(outcomes, pre)
    assert result.theta == pytest.approx(2.0)
    assert result.raw_mean == pytest.approx(17.0)
    assert result.adjusted_mean == pytest.approx(17.0)
    assert result.variance_reduction == pytest.approx(1.0)
    assert result.adjusted_variance == pytest.approx(0.0, abs=1e-9)
    assert result.correlation == pytest.approx(1.0)
    assert result.adjusted_outcomes == pytest.approx([17.0] * 6, abs=1e-9)
    assert result.n == 6
    fixed = exp.cuped_adjust(outcomes, pre, theta=1.0)
    assert fixed.theta == 1.0
    assert fixed.adjusted_variance > 0.0


def test_cuped_adjust_partial_correlation_and_validation() -> None:
    rng = np.random.default_rng(5)
    pre = rng.normal(10.0, 3.0, 200)
    outcomes = 5.0 + 0.8 * pre + rng.normal(0.0, 2.0, 200)
    result = exp.cuped_adjust(outcomes, pre)
    assert result.variance_reduction > 0.3
    assert result.adjusted_mean == pytest.approx(result.raw_mean, abs=1e-9)
    assert result.adjusted_variance < result.raw_variance
    for values, covariate in [
        ([1.0], [1.0]),
        ([1.0, 2.0], [1.0]),
        ([1.0, float("nan")], [1.0, 2.0]),
        ([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]),
    ]:
        with pytest.raises(ValueError):
            exp.cuped_adjust(values, covariate)
    with pytest.raises(ValueError):
        exp.cuped_adjust([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], theta=float("inf"))


def test_cuped_effect_reduces_variance_and_preserves_effect() -> None:
    rng = np.random.default_rng(11)
    pre_t = rng.normal(0.0, 1.0, 150)
    pre_c = rng.normal(0.0, 1.0, 150)
    y_t = 2.0 + 1.5 * pre_t + rng.normal(0.0, 0.5, 150)
    y_c = 1.0 + 1.5 * pre_c + rng.normal(0.0, 0.5, 150)
    effect = exp.cuped_effect(y_t, y_c, pre_t, pre_c)
    assert effect.theta == pytest.approx(1.5, abs=0.15)
    assert effect.difference == pytest.approx(1.0, abs=0.2)
    assert effect.interval.lower < effect.difference < effect.interval.upper
    assert effect.interval.p_value < 0.001
    assert effect.variance_reduction_treatment > 0.7
    assert effect.variance_reduction_control > 0.7
    assert "pre-treatment" in effect.caveat
    with pytest.raises(ValueError):
        exp.cuped_effect([1.0], [1.0, 2.0], [1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        exp.cuped_effect([1.0, 2.0], [1.0, 2.0], [1.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# Welch intervals, Student-t, Holm and segment regression
# ---------------------------------------------------------------------------


def test_student_t_and_normal_helpers() -> None:
    assert exp.normal_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-12)
    assert exp.normal_sf(1.959963984540054) == pytest.approx(0.025, abs=1e-12)
    assert exp.normal_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-10)
    assert exp.normal_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert exp.normal_ppf(0.0) == -math.inf
    assert exp.normal_ppf(1.0) == math.inf
    with pytest.raises(ValueError):
        exp.normal_ppf(1.1)
    assert exp.student_t_critical(10, 0.05) == pytest.approx(2.22813885, abs=1e-5)
    assert exp.student_t_critical(1, 0.05) == pytest.approx(12.7062047, abs=1e-5)
    assert exp.student_t_critical(10, 0.05, two_sided=False) == pytest.approx(1.812461, abs=1e-5)
    assert exp.student_t_two_sided_p_value(2.22813885, 10) == pytest.approx(0.05, abs=1e-6)
    assert exp.student_t_two_sided_p_value(0.0, 10) == 1.0
    assert exp.student_t_two_sided_p_value(math.inf, 10) == 0.0
    with pytest.raises(ValueError):
        exp.student_t_critical(0.0, 0.05)
    with pytest.raises(ValueError):
        exp.student_t_critical(10, 1.0)
    with pytest.raises(ValueError):
        exp.student_t_two_sided_p_value(1.0, 0.0)


def test_welch_and_normal_confidence_intervals() -> None:
    treatment = [10.0, 11.0, 12.0, 13.0, 14.0]
    control = [8.0, 9.0, 10.0, 11.0, 12.0]
    welch = exp.welch_confidence_interval(treatment, control)
    assert welch.estimate == pytest.approx(2.0)
    assert welch.method == "welch"
    assert welch.degrees_of_freedom == pytest.approx(8.0)
    assert welch.standard_error == pytest.approx(1.0)
    assert welch.lower == pytest.approx(2.0 - 2.306004 * 1.0, abs=1e-4)
    assert welch.upper == pytest.approx(2.0 + 2.306004 * 1.0, abs=1e-4)
    assert welch.p_value == pytest.approx(0.080516, abs=1e-4)
    assert welch.finite_sample_caveat
    normal = exp.welch_confidence_interval(treatment, control, method="normal")
    assert normal.method == "normal"
    assert normal.degrees_of_freedom is None
    assert normal.lower == pytest.approx(2.0 - 1.959964, abs=1e-4)
    assert normal.finite_sample_caveat
    large_t = list(np.linspace(10.0, 11.0, 40))
    large_c = list(np.linspace(8.0, 9.0, 40))
    large = exp.welch_confidence_interval(large_t, large_c)
    assert large.finite_sample_caveat == ""
    assert large.p_value < 1e-10
    same = exp.welch_confidence_interval([1.0, 1.0], [1.0, 1.0])
    assert same.standard_error == 0.0 and same.p_value == 1.0 and same.lower == 0.0
    shifted = exp.welch_confidence_interval([2.0, 2.0], [1.0, 1.0])
    assert shifted.p_value == 0.0 and shifted.estimate == 1.0
    with pytest.raises(ValueError):
        exp.welch_confidence_interval([1.0], [1.0], method="bootstrap")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        exp.welch_confidence_interval([1.0], [1.0], alpha=1.0)
    with pytest.raises(ValueError):
        exp.welch_confidence_interval([], [1.0])


def test_holm_bonferroni_adjustment_and_validation() -> None:
    result = exp.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.2}, alpha=0.05)
    assert [entry.name for entry in result.entries] == ["a", "c", "b", "d"]
    assert [entry.adjusted_p_value for entry in result.entries] == pytest.approx(
        [0.04, 0.09, 0.09, 0.2]
    )
    assert result.rejected == ["a"]
    assert [entry.rank for entry in result.entries] == [1, 2, 3, 4]
    assert all(entry.adjusted_p_value >= entry.p_value for entry in result.entries)
    assert exp.holm_bonferroni({}).rejected == []
    sequence = exp.holm_bonferroni([0.01, 0.02], names=["x", "y"])
    assert sequence.rejected == ["x", "y"]
    plain = exp.holm_bonferroni([0.02, 0.5])
    assert [entry.name for entry in plain.entries] == ["hypothesis_0", "hypothesis_1"]
    with pytest.raises(ValueError):
        exp.holm_bonferroni([0.1, 1.2])
    with pytest.raises(ValueError):
        exp.holm_bonferroni([0.1, -0.1])
    with pytest.raises(ValueError):
        exp.holm_bonferroni([0.1, 0.2], names=["x"])
    with pytest.raises(ValueError):
        exp.holm_bonferroni({"a": 0.1, "b": 0.2}, alpha=0.0)


def test_segment_regression_detects_regression_and_fails_closed() -> None:
    control_good = [0.5, 0.52, 0.48, 0.51, 0.49] * 12
    treatment_good = [0.51, 0.53, 0.49, 0.52, 0.50] * 12
    treatment_bad = [0.1, 0.11, 0.09, 0.12, 0.08] * 12
    segments = [
        exp.SegmentInput("good", treatment_good, control_good),
        exp.SegmentInput("bad", treatment_bad, control_good),
    ]
    result = exp.segment_regression_analysis(
        segments, alpha=0.05, min_segment_size=30, max_segment_regression=0.1
    )
    by_name = {segment.name: segment for segment in result.segments}
    assert by_name["good"].status == "ok"
    assert by_name["bad"].status == "regressed"
    assert by_name["bad"].estimate == pytest.approx(-0.4, abs=0.02)
    assert by_name["bad"].point_regression is True
    assert result.gate_passed is False
    assert result.failed_segments == ["bad"]
    assert "observational" in result.caveat
    # Mapping input and all-good gate.
    mapping = {
        "good": (treatment_good, control_good),
        "also_good": exp.SegmentInput("also_good", treatment_good, control_good),
    }
    passed = exp.segment_regression_analysis(
        mapping, alpha=0.05, min_segment_size=30, max_segment_regression=0.1
    )
    assert passed.gate_passed is True
    assert passed.failed_segments == []
    # No threshold: reports status but does not flag regression.
    no_threshold = exp.segment_regression_analysis(segments, min_segment_size=30)
    assert no_threshold.gate_passed is True
    assert {segment.status for segment in no_threshold.segments} == {"ok"}


def test_segment_insufficient_data_and_significance_option() -> None:
    small = [exp.SegmentInput("tiny", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])]
    insufficient = exp.segment_regression_analysis(
        small, min_segment_size=30, max_segment_regression=0.1
    )
    assert insufficient.segments[0].status == "insufficient_data"
    assert insufficient.gate_passed is False
    assert insufficient.failed_segments == ["tiny"]
    no_gate = exp.segment_regression_analysis(small, min_segment_size=30)
    assert no_gate.gate_passed is False
    noisy_t = [4.9, -4.1, 4.9, -4.1] * 10
    noisy_c = [0.6, 0.4, 0.6, 0.4] * 10
    mild = [exp.SegmentInput("mild", noisy_t, noisy_c)]
    strict = exp.segment_regression_analysis(
        mild, min_segment_size=10, max_segment_regression=0.05, require_significance=True
    )
    assert strict.segments[0].point_regression is True
    assert strict.segments[0].status == "ok"
    assert strict.gate_passed is True
    lenient = exp.segment_regression_analysis(
        mild, min_segment_size=10, max_segment_regression=0.05, require_significance=False
    )
    assert lenient.segments[0].status == "regressed"
    assert lenient.gate_passed is False
    for kwargs in [
        {"min_segment_size": 1},
        {"alpha": 0.0},
        {"max_segment_regression": -1.0},
        {"correction": "bonferroni"},
    ]:
        with pytest.raises(ValueError):
            exp.segment_regression_analysis(mild, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        exp.segment_regression_analysis([])
    with pytest.raises(ValueError):
        exp.segment_regression_analysis(
            [exp.SegmentInput("a", [1, 2], [1, 2]), exp.SegmentInput("a", [1, 2], [1, 2])]
        )
    with pytest.raises(ValueError):
        exp.segment_regression_analysis({"key": exp.SegmentInput("other", [1, 2], [1, 2])})


# ---------------------------------------------------------------------------
# Sequential monitoring
# ---------------------------------------------------------------------------


def test_alpha_spending_boundaries_and_schedule() -> None:
    obf_end = exp.alpha_spending_boundary(0.05, 1.0, method="obrien_fleming")
    assert obf_end.cumulative_alpha_spent == pytest.approx(0.05)
    assert obf_end.z_boundary == pytest.approx(1.95996398454)
    assert obf_end.incremental_alpha_spent == pytest.approx(0.05)
    obf_half = exp.alpha_spending_boundary(
        0.05, 0.5, method="obrien_fleming", previous_spent=obf_end.cumulative_alpha_spent * 0.1
    )
    expected_half = 2.0 * exp.normal_sf(exp.normal_ppf(1.0 - 0.05 / 2.0) / math.sqrt(0.5))
    assert obf_half.cumulative_alpha_spent == pytest.approx(expected_half)
    assert obf_half.cumulative_alpha_spent < 0.05
    pocock_end = exp.alpha_spending_boundary(0.05, 1.0, method="pocock")
    assert pocock_end.cumulative_alpha_spent == pytest.approx(0.05)
    pocock_early = exp.alpha_spending_boundary(0.05, 0.2, method="pocock")
    obf_early = exp.alpha_spending_boundary(0.05, 0.2, method="obrien_fleming")
    assert pocock_early.cumulative_alpha_spent > obf_early.cumulative_alpha_spent
    assert obf_early.incremental_alpha_spent > 0.0
    schedule = exp.alpha_spending_schedule(0.05, [0.25, 0.5, 1.0], method="obrien_fleming")
    cumulatives = [point.cumulative_alpha_spent for point in schedule]
    assert cumulatives == sorted(cumulatives)
    assert cumulatives[-1] == pytest.approx(0.05)
    assert sum(point.incremental_alpha_spent for point in schedule) == pytest.approx(0.05)
    boundaries = [point.z_boundary for point in schedule]
    assert boundaries == sorted(boundaries, reverse=True)
    repeated = exp.alpha_spending_schedule(0.05, [0.5, 0.5, 1.0], method="pocock")
    assert repeated[1].incremental_alpha_spent == pytest.approx(0.0)
    with pytest.raises(ValueError):
        exp.alpha_spending_boundary(0.05, 0.0)
    with pytest.raises(ValueError):
        exp.alpha_spending_boundary(0.05, 1.1)
    with pytest.raises(ValueError):
        exp.alpha_spending_boundary(0.0, 0.5)
    with pytest.raises(ValueError):
        exp.alpha_spending_boundary(0.05, 0.5, method="haybittle_peto")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        exp.alpha_spending_boundary(0.05, 0.5, previous_spent=0.06)
    with pytest.raises(ValueError):
        exp.alpha_spending_schedule(0.05, [])
    with pytest.raises(ValueError):
        exp.alpha_spending_schedule(0.05, [0.5, 0.25])
    with pytest.raises(ValueError):
        exp.alpha_spending_schedule(0.05, [1.1])


def test_empirical_bernstein_cs_path_coverage_and_detection() -> None:
    path = exp.empirical_bernstein_path([0.0, 1.0, 1.0, 0.0], alpha=0.05)
    assert len(path) == 4
    assert path[0].n == 1 and path[0].lower == 0.0 and path[0].upper == 1.0
    for point in path:
        assert 0.0 <= point.lower <= point.mean <= point.upper <= 1.0
    final = exp.empirical_bernstein_cs([0.0, 1.0, 1.0, 0.0], alpha=0.05)
    assert final.n == 4
    assert final.lower <= final.mean <= final.upper
    assert final.alpha_used_at_n == pytest.approx(0.05 / 20.0)
    assert final.method == "empirical_bernstein_union_bound"
    assert "Bounded-outcome" in final.caveat
    scaled = exp.empirical_bernstein_cs(
        [10.0, 20.0, 15.0, 25.0], alpha=0.05, value_min=0.0, value_max=100.0
    )
    assert scaled.lower <= scaled.mean <= scaled.upper
    assert scaled.value_max == 100.0
    # Time-uniform coverage and null false-positive control in repeated simulation.
    rng = np.random.default_rng(42)
    covered = 0
    false_positive = 0
    reps = 80
    for _ in range(reps):
        null_arm = rng.binomial(1, 0.5, 120).astype(float)
        null_arm_2 = rng.binomial(1, 0.5, 120).astype(float)
        cs = exp.empirical_bernstein_cs(null_arm, alpha=0.05)
        if cs.lower <= 0.5 <= cs.upper:
            covered += 1
        diff = exp.sequential_difference(null_arm, null_arm_2, alpha=0.05)
        if diff.lower > 0.0 or diff.upper < 0.0:
            false_positive += 1
    assert covered / reps >= 0.95
    assert false_positive / reps <= 0.05
    strong_t = rng.binomial(1, 0.7, 4000).astype(float)
    strong_c = rng.binomial(1, 0.3, 4000).astype(float)
    detected = exp.sequential_difference(strong_t, strong_c, alpha=0.05, threshold=0.05)
    assert detected.estimate == pytest.approx(0.4, abs=0.04)
    assert detected.lower > 0.05
    assert detected.upper > detected.lower
    assert detected.decision == "stop_better"
    assert detected.threshold_met is True
    worse = exp.sequential_difference(strong_c, strong_t, alpha=0.05)
    assert worse.decision == "stop_worse"
    with pytest.raises(ValueError):
        exp.empirical_bernstein_cs([])
    with pytest.raises(ValueError):
        exp.empirical_bernstein_path([])
    with pytest.raises(ValueError):
        exp.empirical_bernstein_cs([1.5, 0.0])
    with pytest.raises(ValueError):
        exp.empirical_bernstein_cs([0.5, 0.5], alpha=0.0)
    with pytest.raises(ValueError):
        exp.empirical_bernstein_cs([0.5, 0.5], value_min=1.0, value_max=1.0)
    with pytest.raises(ValueError):
        exp.sequential_difference([0.5], [0.5], alpha=1.0)
    with pytest.raises(ValueError):
        exp.sequential_difference([0.5], [0.5], threshold=float("nan"))


def test_msprt_two_arm_and_sequential_analysis() -> None:
    null = exp.msprt_two_arm(50, 100, 50, 100)
    assert null.reject is False
    assert null.direction == "inconclusive"
    assert null.log_bayes_factor < 0.0
    assert null.threshold == pytest.approx(20.0)
    better = exp.msprt_two_arm(90, 100, 60, 100)
    assert better.reject is True
    assert better.direction == "treatment_better"
    assert better.bayes_factor > better.threshold
    worse = exp.msprt_two_arm(60, 100, 90, 100)
    assert worse.reject is True and worse.direction == "treatment_worse"
    assert "control rate" in better.caveat
    for args in [
        (-1, 10, 5, 10),
        (11, 10, 5, 10),
        (5, 0, 5, 10),
        (5, 10, 5, 0),
    ]:
        with pytest.raises(ValueError):
            exp.msprt_two_arm(*args)
    with pytest.raises(ValueError):
        exp.msprt_two_arm(5, 10, 5, 10, alpha=0.0)
    with pytest.raises(ValueError):
        exp.msprt_two_arm(5, 10, 5, 10, prior_tau=0.0)
    with pytest.raises(ValueError):
        exp.msprt_two_arm(5, 10, 5, 10, n_grid=5)
    with pytest.raises(ValueError):
        exp.msprt_two_arm(5, 10, 5, 10, n_grid=502)

    t = np.array([1.0] * 30 + [0.0] * 10)
    c = np.array([1.0] * 10 + [0.0] * 30)
    bern = exp.sequential_analysis(t, c, alpha=0.05, information_fraction=0.5)
    assert bern.method == "empirical_bernstein"
    assert bern.alpha_spent is not None and bern.alpha_remaining is not None
    assert bern.alpha_spent + bern.alpha_remaining == pytest.approx(0.05)
    assert bern.alpha_spent == pytest.approx(
        exp.alpha_spending_boundary(0.05, 0.5).cumulative_alpha_spent
    )
    no_info = exp.sequential_analysis(t, c, alpha=0.05)
    assert no_info.alpha_spent is not None
    assert 0.0 < no_info.alpha_spent < 0.05
    assert no_info.alpha_spent + no_info.alpha_remaining == pytest.approx(0.05)
    ms = exp.sequential_analysis(t, c, method="msprt", alpha=0.05, information_fraction=0.25)
    assert ms.method == "msprt"
    assert ms.lower is None and ms.upper is None
    assert ms.decision == "stop_better"
    assert ms.threshold_met is True
    assert "msprt" in ms.details
    ms_continue = exp.sequential_analysis(
        np.array([1.0, 0.0] * 20), np.array([0.0, 1.0] * 20), method="msprt"
    )
    assert ms_continue.decision == "continue"
    assert ms_continue.alpha_spent is None and ms_continue.alpha_remaining is None
    with pytest.raises(ValueError):
        exp.sequential_analysis([0.5, 0.2], [0.4, 0.1], method="msprt")
    with pytest.raises(ValueError):
        exp.sequential_analysis(t, c, method="bootstrap")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Design, power, MDE and workflow
# ---------------------------------------------------------------------------


def test_sample_size_power_mde_and_design() -> None:
    sample = exp.proportion_sample_size(0.10, 0.02, alpha=0.05, power=0.8)
    assert sample.per_arm == 3841
    assert sample.total == 7682
    assert sample.mde_relative == pytest.approx(0.2)
    assert sample.method == "normal_approximation"
    assert exp.proportion_power(0.10, 0.12, sample.per_arm) == pytest.approx(0.8, abs=0.01)
    reduced = exp.proportion_sample_size(0.10, 0.02, variance_reduction=0.25)
    assert reduced.per_arm > sample.per_arm
    assert reduced.per_arm == pytest.approx(5122, abs=1)
    one_sided = exp.proportion_sample_size(0.10, 0.02, two_sided=False)
    assert one_sided.per_arm < sample.per_arm
    mde = exp.minimum_detectable_effect(sample.per_arm, 0.10)
    assert mde.mde_absolute == pytest.approx(0.02, abs=0.0005)
    assert mde.achieved_power == pytest.approx(0.8, abs=0.01)
    larger = exp.minimum_detectable_effect(10_000, 0.10)
    assert larger.mde_absolute < mde.mde_absolute
    assert exp.proportion_power(0.1, 0.1, 1000) == pytest.approx(0.025, abs=1e-6)
    design = exp.experiment_design(
        "homepage-lift",
        {"control": 0.5, "treatment": 0.5},
        0.10,
        0.02,
        available_units=20_000,
    )
    assert design.ready is True
    assert design.mde_at_available is not None
    assert design.mde_at_available.mde_absolute < 0.02
    assert design.available_units == 20_000
    too_small = exp.experiment_design(
        "small", ["control", "treatment"], 0.10, 0.02, available_units=100
    )
    assert too_small.ready is False
    assert too_small.mde_at_available is not None
    no_units = exp.experiment_design("none", ["a", "b"], 0.10, 0.02)
    assert no_units.ready is True and no_units.mde_at_available is None
    for kwargs in [
        {"baseline_rate": 0.0, "mde_absolute": 0.02},
        {"baseline_rate": 1.0, "mde_absolute": 0.02},
        {"baseline_rate": 0.1, "mde_absolute": 0.0},
        {"baseline_rate": 0.1, "mde_absolute": 0.95},
        {"baseline_rate": 0.1, "mde_absolute": 0.02, "power": 0.4},
        {"baseline_rate": 0.1, "mde_absolute": 0.02, "variance_reduction": 1.0},
        {"baseline_rate": 0.1, "mde_absolute": 0.02, "alpha": 0.0},
    ]:
        with pytest.raises(ValueError):
            exp.proportion_sample_size(**kwargs)
    with pytest.raises(ValueError):
        exp.minimum_detectable_effect(1, 0.1)
    with pytest.raises(ValueError):
        exp.minimum_detectable_effect(2, 0.1, power=0.999)
    with pytest.raises(ValueError):
        exp.experiment_design("", ["a", "b"], 0.1, 0.02)
    with pytest.raises(ValueError):
        exp.experiment_design("x", ["a", "b"], 0.1, 0.02, available_units=1)


def test_experiment_validation_workflow_and_serialization() -> None:
    design = exp.experiment_design(
        "workflow-exp",
        {"a": 0.5, "b": 0.5},
        0.10,
        0.02,
        available_units=100,
    )
    assert design.ready is False
    pending = exp.experiment_validation_workflow(design)
    assert pending.ready is False
    assert "power" in pending.blocking_steps
    statuses = {step.name: step.status for step in pending.steps}
    assert statuses["assignment"] == "pass"
    assert statuses["srm"] == "pending"
    assert statuses["aa_validation"] == "pending"
    assert statuses["power"] == "fail"
    aa = exp.aa_validation("workflow-exp", ["a", "b"], 300, n_replicates=20, seed=9)
    ready_design = exp.experiment_design(
        "workflow-exp",
        {"a": 0.5, "b": 0.5},
        0.10,
        0.02,
        available_units=20_000,
    )
    ready = exp.experiment_validation_workflow(
        ready_design,
        observed_counts={"a": 500, "b": 500},
        aa_result=aa,
        guardrails_configured=True,
        sequential_monitoring=True,
    )
    assert ready.ready is True
    assert ready.blocking_steps == []
    statuses = {step.name: step.status for step in ready.steps}
    assert statuses["srm"] == "pass"
    assert statuses["aa_validation"] == "pass"
    assert statuses["power"] == "pass"
    assert statuses["guardrails"] == "pass"
    assert statuses["sequential_monitoring"] == "pass"
    skewed = exp.experiment_validation_workflow(
        ready_design, observed_counts={"a": 650, "b": 350}, aa_result=aa
    )
    assert skewed.ready is False
    assert "srm" in skewed.blocking_steps
    assert {step.name: step.status for step in skewed.steps}["srm"] == "fail"
    warnings = exp.experiment_validation_workflow(
        ready_design,
        observed_counts={"a": 4, "b": 4},
        aa_result=aa,
        guardrails_configured=False,
        sequential_monitoring=False,
    )
    status_map = {step.name: step.status for step in warnings.steps}
    assert status_map["srm"] == "pending"
    assert status_map["guardrails"] == "warning"
    assert status_map["sequential_monitoring"] == "warning"
    bad_step = exp.experiment_validation_workflow(
        ready_design,
        observed_counts={"a": 500, "c": 500},
        aa_result=aa,
    )
    assert {step.name: step.status for step in bad_step.steps}["srm"] == "fail"
    assert bad_step.ready is False
    failed_aa = dataclasses.replace(aa, passed=False)
    failed = exp.experiment_validation_workflow(ready_design, aa_result=failed_aa)
    assert failed.ready is False
    assert "aa_validation" in failed.blocking_steps
    payload = exp.result_to_dict(ready)
    encoded = json.dumps(payload)
    assert "steps" in encoded
    seq = exp.result_to_dict(exp.sequential_difference([0.0, 1.0], [0.5, 0.5], alpha=0.1))
    json.dumps(seq)
    assert exp.result_to_dict(exp.holm_bonferroni({"a": 0.1}))["entries"][0]["name"] == "a"
    with pytest.raises(TypeError):
        exp.result_to_dict({"not": "a dataclass"})
