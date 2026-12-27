from __future__ import annotations

import numpy as np
import pytest

from causal_stream.bandits import (
    LinUCB,
    OnlineExplorationLogger,
    SlateDecision,
    ThompsonSampling,
)
from causal_stream.causal_dml import qini_coefficient, uplift_auuc
from causal_stream.recsys_ranker import (
    CausalRefutations,
    doubly_robust_policy_value,
    effective_sample_size,
    evaluate_ope,
    evaluate_promotion_gate,
    self_normalized_ips,
    shrinkage_doubly_robust,
)


def _passing_arrays(n: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rewards = np.tile(np.asarray([1.0, 1.0, 0.0, 1.0]), n // 4)
    props = np.full(n, 0.5)
    pred = np.full(n, 0.7)
    match = np.ones(n)
    return rewards, props, pred, match


def _baseline_args(n: int = 200) -> dict[str, np.ndarray]:
    return {
        "baseline_predicted_rewards": np.full(n, 0.3),
        "baseline_action_match": np.full(n, 0.2),
    }


def _passing_ope(n: int = 200, *, n_bootstrap: int = 80):
    rewards, props, pred, match = _passing_arrays(n)
    return evaluate_ope(
        rewards,
        props,
        pred,
        match,
        n_bootstrap=n_bootstrap,
        seed=7,
        **_baseline_args(n),
    )


def test_snips_dros_and_ess_math() -> None:
    rewards = [1.0, 0.0, 1.0]
    props = [0.5, 0.5, 0.5]
    pred = [0.8, 0.1, 0.9]
    expected_snips = (1.0 / 0.5 + 0.0 + 1.0 / 0.5) / (2.0 + 2.0 + 2.0)
    assert self_normalized_ips(rewards, props) == pytest.approx(expected_snips)
    assert self_normalized_ips([0.0, 0.0], [0.5, 0.5]) == 0.0

    # lambda = 0 shrinks all importance weights to zero -> pure direct method.
    assert shrinkage_doubly_robust(rewards, props, pred, shrinkage=0.0) == pytest.approx(
        float(np.mean(pred))
    )
    # Huge lambda approaches standard DR.
    huge = shrinkage_doubly_robust(rewards, props, pred, shrinkage=1e12)
    standard = doubly_robust_policy_value(rewards, props, pred)
    assert huge == pytest.approx(standard, abs=1e-3)
    # Finite lambda shrinks each clipped weight: w=2, lambda=10 -> w_o=10/14*2.
    direct = float(np.mean(np.asarray(pred) + (10.0 / 14.0) * 2.0 * (np.asarray(rewards) - pred)))
    assert shrinkage_doubly_robust(rewards, props, pred, shrinkage=10.0) == pytest.approx(direct)
    with pytest.raises(ValueError):
        shrinkage_doubly_robust(rewards, props, pred, shrinkage=-1.0)

    # Equal weights (p=1) -> ESS = n. p=0.5 -> w=2 -> ESS still n.
    assert effective_sample_size([1.0, 0.0, 1.0], [1.0, 1.0, 1.0]) == pytest.approx(3.0)
    assert effective_sample_size([1.0, 0.0, 1.0], [0.5, 0.5, 0.5]) == pytest.approx(3.0)
    # action_match=0 gives two zero weights: ESS=(2+2)^2/(4+4)=2.
    ess = effective_sample_size([1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0])
    assert ess == pytest.approx(2.0)


def test_evaluate_ope_reports_all_estimators_with_bootstrap_cis() -> None:
    ope = _passing_ope()
    assert set(ope.estimators) == {"ips", "snips", "dr", "dros", "switch"}
    for name, est in ope.estimators.items():
        assert np.isfinite(est.value), name
        assert est.ci_lower <= est.value + 1e-9
        assert est.ci_upper >= est.value - 1e-9
        assert est.std >= 0.0
        assert est.ess == pytest.approx(ope.ess)
    assert ope.ess == pytest.approx(200.0)
    assert ope.network_interference_warning is False
    assert ope.cluster_aggregation_applied is False
    # Deterministic seed gives identical CIs.
    ope_again = _passing_ope()
    assert ope.as_dict() == ope_again.as_dict()
    # SNIPS vs IPS differ when propensities vary.
    varied = evaluate_ope(
        [1.0, 1.0, 0.0, 1.0],
        [0.2, 0.8, 0.8, 0.2],
        [0.8, 0.8, 0.2, 0.1],
        n_bootstrap=30,
        seed=3,
    )
    assert varied.estimators["snips"].value != varied.estimators["ips"].value


@pytest.mark.parametrize(
    "rewards,props,pred,match",
    [
        ([1.0, 0.0], [0.0, 0.5], [0.5, 0.5], None),
        ([1.0, 0.0], [1.1, 0.5], [0.5, 0.5], None),
        ([1.0, 0.0], [0.5], [0.5, 0.5], None),
        ([1.0, 0.0], [0.5, 0.5], [0.5, 0.5], [0.5, 1.5]),
        ([1.0, float("nan")], [0.5, 0.5], [0.5, 0.5], None),
    ],
)
def test_evaluate_ope_rejects_invalid_inputs(rewards, props, pred, match) -> None:
    with pytest.raises(ValueError):
        evaluate_ope(rewards, props, pred, match, n_bootstrap=10)


def test_spillover_warning_and_cluster_level_aggregation() -> None:
    rewards, props, pred, match = _passing_arrays()
    w_matrix = np.ones((200, 200))
    np.fill_diagonal(w_matrix, 0.0)
    without_clusters = evaluate_ope(
        rewards,
        props,
        pred,
        match,
        spillover_matrix=w_matrix,
        n_bootstrap=30,
        seed=5,
        **_baseline_args(),
    )
    assert without_clusters.network_interference_warning is True
    assert without_clusters.cluster_aggregation_applied is False
    assert without_clusters.off_diagonal_weight > 0.0

    clusters = [i % 20 for i in range(200)]
    with_clusters = evaluate_ope(
        rewards,
        props,
        pred,
        match,
        clusters=clusters,
        spillover_matrix=w_matrix,
        n_bootstrap=30,
        seed=5,
        **_baseline_args(),
    )
    assert with_clusters.network_interference_warning is True
    assert with_clusters.cluster_aggregation_applied is True
    assert with_clusters.n_clusters == 20
    assert with_clusters.estimators["dr"].ci_lower <= with_clusters.estimators["dr"].ci_upper

    identity = np.eye(200)
    no_interference = evaluate_ope(
        rewards, props, pred, match, spillover_matrix=identity, n_bootstrap=20, seed=5
    )
    assert no_interference.network_interference_warning is False
    assert no_interference.off_diagonal_weight == 0.0

    good_refs = CausalRefutations(True, True, True)
    blocked = evaluate_promotion_gate(
        without_clusters,
        baseline_value=0.3,
        refutations=good_refs,
        ece=0.05,
        min_ess=100.0,
    )
    assert blocked.passed is False
    assert "spillover_handled" in blocked.failed_checks
    allowed = evaluate_promotion_gate(
        with_clusters,
        baseline_value=0.3,
        refutations=good_refs,
        ece=0.05,
        min_ess=100.0,
    )
    assert allowed.passed is True
    assert "spillover_handled" not in allowed.failed_checks


def test_promotion_gate_passes_only_when_all_checks_pass() -> None:
    ope = _passing_ope()
    gate = evaluate_promotion_gate(
        ope,
        baseline_value=0.5,
        refutations=CausalRefutations(True, True, True),
        ece=0.05,
        ece_threshold=0.15,
        min_ess=100.0,
    )
    assert gate.passed is True
    assert gate.failed_checks == []
    names = {c.name for c in gate.checks}
    assert {
        "ess",
        "paired_baseline",
        "paired_ci_lower_above_threshold",
        "overlap_support",
        "max_weight",
        "placebo_refutation",
        "rcc_refutation",
        "subset_refutation",
        "calibration_ece",
    }.issubset(names)


def test_promotion_gate_fails_closed_for_ess_ci_ece_and_refutations() -> None:
    ope = _passing_ope()
    good_refs = {"placebo_passed": True, "rcc_passed": True, "subset_passed": True}

    small = _passing_ope(n=48, n_bootstrap=30)
    ess_fail = evaluate_promotion_gate(
        small, baseline_value=0.3, refutations=good_refs, ece=0.05, min_ess=100.0
    )
    assert ess_fail.passed is False and "ess" in ess_fail.failed_checks

    ci_fail = evaluate_promotion_gate(
        ope,
        refutations=good_refs,
        ece=0.05,
        min_ess=100.0,
        min_practical_gain=5.0,
    )
    assert ci_fail.passed is False
    assert "paired_ci_lower_above_threshold" in ci_fail.failed_checks

    legacy = evaluate_ope(*_passing_arrays(), n_bootstrap=30, seed=7)
    missing_baseline = evaluate_promotion_gate(
        legacy, baseline_value=None, refutations=good_refs, ece=0.05
    )
    assert "paired_baseline" in missing_baseline.failed_checks
    assert "paired_ci_lower_above_threshold" in missing_baseline.failed_checks
    scalar_only = evaluate_promotion_gate(
        legacy, baseline_value=0.3, refutations=good_refs, ece=0.05
    )
    assert scalar_only.passed is False and "paired_baseline" in scalar_only.failed_checks
    legacy_allowed = evaluate_promotion_gate(
        legacy,
        baseline_value=0.3,
        refutations=good_refs,
        ece=0.05,
        require_paired_baseline=False,
    )
    assert legacy_allowed.passed is True

    missing_ece = evaluate_promotion_gate(ope, baseline_value=0.3, refutations=good_refs, ece=None)
    assert "calibration_ece" in missing_ece.failed_checks
    high_ece = evaluate_promotion_gate(
        ope, baseline_value=0.3, refutations=good_refs, ece=0.4, ece_threshold=0.15
    )
    assert "calibration_ece" in high_ece.failed_checks

    partial_refs = evaluate_promotion_gate(
        ope,
        baseline_value=0.3,
        refutations={"placebo_passed": True, "rcc_passed": True, "subset_passed": False},
        ece=0.05,
    )
    assert partial_refs.passed is False
    assert partial_refs.failed_checks == ["subset_refutation"]

    no_refs = evaluate_promotion_gate(ope, baseline_value=0.3, refutations=None, ece=0.05)
    assert {
        "placebo_refutation",
        "rcc_refutation",
        "subset_refutation",
    }.issubset(no_refs.failed_checks)


def test_contextual_linucb_returns_positive_bounded_propensities() -> None:
    bandit = LinUCB(arm_ids=[10, 20, 30, 40], context_dim=3, alpha=0.4, p_min=0.05, seed=11)
    ctx = np.asarray([0.2, -0.4, 0.7])
    decision = bandit.select_slate(ctx, k=3)
    assert isinstance(decision, SlateDecision)
    assert decision.policy == "linucb"
    assert len(decision.slate) == 3 and len(set(decision.slate)) == 3
    assert len(decision.propensities) == 3
    props = np.asarray(decision.propensities)
    assert np.all(np.isfinite(props))
    assert np.all(props > 0.0) and np.all(props <= 1.0)
    assert np.all(props >= 0.05 - 1e-12)
    assert set(decision.slate).issubset({10, 20, 30, 40})

    before = bandit._scores(ctx)[0]
    for _ in range(5):
        bandit.update(10, ctx, reward=1.0)
    after = bandit._scores(ctx)[0]
    assert after > before

    limited = bandit.select_slate(ctx, k=2, available_arms=[20, 40])
    assert set(limited.slate) == {20, 40}
    assert bandit.select_slate(ctx, k=0).slate == []
    with pytest.raises(ValueError):
        bandit.select_slate([1.0, 2.0], k=1)
    with pytest.raises(ValueError):
        bandit.update(999, ctx, 1.0)
    with pytest.raises(ValueError):
        LinUCB([1], 2, p_min=0.0)


def test_thompson_sampling_propensity_positivity_and_seed_reproducibility() -> None:
    a = ThompsonSampling([1, 2, 3, 4], context_dim=4, p_min=0.03, seed=9)
    b = ThompsonSampling([1, 2, 3, 4], context_dim=4, p_min=0.03, seed=9)
    ctx = np.asarray([1.0, 0.0, -1.0, 0.5])
    da = a.select_slate(ctx, k=4)
    db = b.select_slate(ctx, k=4)
    assert da == db
    assert len(da.slate) == 4 and len(set(da.slate)) == 4
    props = np.asarray(da.propensities)
    assert np.all(np.isfinite(props)) and np.all(props >= 0.03 - 1e-12)
    assert np.all(props <= 1.0)
    a.update(da.slate[0], ctx, reward=-0.25)
    da2 = a.select_slate(ctx, k=2)
    assert all(p >= 0.03 - 1e-12 for p in da2.propensities)
    with pytest.raises(ValueError):
        ThompsonSampling([1, 2], 2, noise_variance=0.0)


def test_high_p_min_falls_back_to_feasible_uniform_floor() -> None:
    bandit = LinUCB([1, 2], context_dim=1, p_min=0.8, temperature=0.05, seed=1)
    # Two arms and a floor of 0.8 cannot both sum to 1, so the feasible floor is 1/N = 0.5.
    # The first conditional pick is 0.5; the second pick among the single remaining arm is 1.0.
    decision = bandit.select_slate([0.0], k=2)
    assert sorted(decision.propensities) == pytest.approx([0.5, 1.0])
    assert all(p >= 0.5 for p in decision.propensities)
    assert bandit.select_slate([0.0], k=1).propensities == pytest.approx([0.5])


def test_online_exploration_logger_saves_exact_propensities_and_rewards() -> None:
    logger = OnlineExplorationLogger(max_records=2)
    bandit = LinUCB([5, 6, 7], context_dim=2, p_min=0.04, seed=3)
    ctx = np.asarray([0.3, -0.2])
    decision = bandit.select_slate(ctx, k=2)
    rec = logger.log_decision(
        "d1",
        "acme",
        ctx,
        decision,
        p_min=0.04,
        metadata={
            "variant": "candidate",
            "logging_policy": "linucb:candidate_v1",
            "logging_policy_version": 2,
            "eligible_candidates": [5, 6, 7],
            "feature_contract_hash": "abc123",
            "model_version": "numpy_v1",
        },
    )
    assert rec.propensities == decision.propensities
    assert rec.joint_propensity == pytest.approx(float(np.prod(decision.propensities)))
    assert rec.eligible_candidates == [5, 6, 7]
    assert rec.feature_contract_hash == "abc123" and rec.model_version == "numpy_v1"
    logger.log_reward("d1", decision.slate[0], 1.0, timestamp=1234.5)
    rows = logger.export_rows("acme")
    assert len(rows) == 1
    assert rows[0]["item_id"] == decision.slate[0]
    assert rows[0]["propensity"] == pytest.approx(rec.joint_propensity)
    assert rows[0]["position_propensity"] == decision.propensities[0]
    assert rows[0]["joint_propensity"] == pytest.approx(rec.joint_propensity)
    assert rows[0]["slate_reward_complete"] is False
    assert rows[0]["ope_eligible"] is False
    assert rows[0]["position"] == 0
    assert rows[0]["logging_policy"] == "linucb:candidate_v1"
    assert rows[0]["logging_policy_version"] == 2
    assert rows[0]["eligible_candidate_count"] == 3
    assert rows[0]["feature_contract_hash"] == "abc123"
    assert rows[0]["reward"] == 1.0
    assert rows[0]["reward_timestamp"] == 1234.5
    assert logger.export_rows("other") == []

    with pytest.raises(ValueError):
        logger.log_decision("d1", "acme", ctx, decision, p_min=0.04)
    with pytest.raises(ValueError):
        logger.log_reward("d1", 999, 1.0)
    with pytest.raises(KeyError):
        logger.log_reward("missing", 5, 1.0)
    bad = SlateDecision(slate=[5], propensities=[0.01], scores=[0.0], policy="linucb")
    with pytest.raises(ValueError):
        logger.log_decision("d2", "acme", ctx, bad, p_min=0.04)
    with pytest.raises(ValueError):
        logger.log_decision(
            "d3",
            "acme",
            ctx,
            SlateDecision(slate=[5], propensities=[1.2], scores=[0.0], policy="linucb"),
        )
    # Bounded capacity drops oldest records but reports the drop count.
    logger.log_decision("d4", "acme", ctx, decision)
    logger.log_decision("d5", "acme", ctx, decision)
    assert len(logger) == 2
    assert logger.dropped == 1


def test_ope_paired_difference_support_diagnostics_and_sensitivity() -> None:
    ope = _passing_ope(n=200, n_bootstrap=120)
    assert ope.baseline_source == "paired_data"
    assert set(ope.paired) == {"ips", "snips", "dr", "dros", "switch"}
    dros = ope.paired["dros"]
    assert dros.paired is True and dros.source == "paired_data"
    assert dros.difference > 0.0
    assert dros.ci_lower <= dros.difference <= dros.ci_upper
    assert dros.baseline_value < ope.estimators["dros"].value

    support = ope.support
    assert support.propensity_min == pytest.approx(0.5)
    assert support.action_coverage == pytest.approx(1.0)
    assert support.mean_action_match == pytest.approx(1.0)
    assert support.overlap_fraction == pytest.approx(1.0)
    assert support.support_violations == 0
    assert support.max_weight_raw == pytest.approx(2.0)
    assert support.max_weight_clipped == pytest.approx(2.0)
    assert support.weight_q50 == pytest.approx(2.0)
    assert support.propensity_q50 == pytest.approx(0.5)

    assert ope.sensitivity.direct_method == pytest.approx(0.7)
    assert {row["clip_min"] for row in ope.sensitivity.clipping} >= {0.01, 0.05, 0.1, 0.25}
    zero_shrink = next(row for row in ope.sensitivity.shrinkage if row["shrinkage"] == 0.0)
    assert zero_shrink["dros"] == pytest.approx(ope.sensitivity.direct_method)
    # More comparisons use a stricter Bonferroni confidence interval.
    wider = evaluate_ope(
        *_passing_arrays(),
        n_bootstrap=120,
        seed=7,
        n_comparisons=2,
        **_baseline_args(),
    )
    base_width = ope.estimators["dros"].ci_upper - ope.estimators["dros"].ci_lower
    wide_width = wider.estimators["dros"].ci_upper - wider.estimators["dros"].ci_lower
    assert wide_width >= base_width

    report = ope.as_dict()
    assert report["paired"]["dros"]["paired"] is True
    assert report["support"]["max_weight_raw"] == 2.0
    assert report["sensitivity"]["direct_method"] == 0.7
    assert report["n_comparisons"] == 1
    assert report["baseline_source"] == "paired_data"


def test_promotion_gate_blocks_insufficient_overlap_and_action_coverage() -> None:
    rewards, props, pred, _ = _passing_arrays(100)
    low_match = np.full(100, 0.1)
    ope = evaluate_ope(
        rewards,
        props,
        pred,
        low_match,
        n_bootstrap=30,
        seed=2,
        **_baseline_args(100),
    )
    assert ope.support.overlap_fraction == pytest.approx(0.1)
    assert ope.support.mean_action_match == pytest.approx(0.1)
    assert ope.support.action_coverage == pytest.approx(1.0)
    assert ope.support.support_violations == 0
    refs = CausalRefutations(True, True, True)
    blocked = evaluate_promotion_gate(ope, refutations=refs, ece=0.05)
    assert blocked.passed is False
    assert "overlap_support" in blocked.failed_checks
    relaxed = evaluate_promotion_gate(
        ope, refutations=refs, ece=0.05, min_overlap_fraction=0.09, min_ess=90.0
    )
    assert relaxed.passed is True

    zero_match = evaluate_ope(
        rewards,
        props,
        pred,
        np.zeros(100),
        n_bootstrap=30,
        seed=2,
        **_baseline_args(100),
    )
    assert zero_match.support.action_coverage == 0.0
    assert zero_match.support.overlap_fraction == 0.0
    zero_gate = evaluate_promotion_gate(
        zero_match,
        refutations=refs,
        ece=0.05,
        min_overlap_fraction=0.0,
        min_action_coverage=0.0,
    )
    assert "overlap_support" in zero_gate.failed_checks


def test_promotion_gate_blocks_low_overlap_and_excessive_weights() -> None:
    rewards, props, pred, match = _passing_arrays(100)
    props = props.copy()
    props[:10] = 0.001
    ope = evaluate_ope(
        rewards,
        props,
        pred,
        match,
        n_bootstrap=30,
        seed=2,
        **_baseline_args(100),
    )
    refs = CausalRefutations(True, True, True)
    gate = evaluate_promotion_gate(ope, refutations=refs, ece=0.05)
    assert gate.passed is False
    assert "overlap_support" in gate.failed_checks
    weight_gate = evaluate_promotion_gate(ope, refutations=refs, ece=0.05, max_weight_threshold=1.5)
    assert "max_weight" in weight_gate.failed_checks
    assert ope.support.support_violations == 10


def test_qini_and_auuc_reward_informative_uplift_predictions() -> None:
    rng = np.random.default_rng(21)
    n = 2500
    x = rng.normal(size=n)
    prop = 1.0 / (1.0 + np.exp(-0.4 * x))
    treatment = rng.binomial(1, prop).astype(float)
    true_cate = 1.0 + 1.5 * (x > 0)
    outcome = 0.5 * x + true_cate * treatment + rng.normal(0.0, 0.4, size=n)
    informative_qini = qini_coefficient(treatment, outcome, true_cate)
    shuffled_qini = qini_coefficient(treatment, outcome, rng.permutation(true_cate))
    assert informative_qini > 0.1
    assert informative_qini > shuffled_qini
    assert uplift_auuc(treatment, outcome, true_cate) > uplift_auuc(
        treatment, outcome, rng.permutation(true_cate)
    )
    with pytest.raises(ValueError):
        qini_coefficient(np.asarray([1.0]), np.asarray([1.0, 2.0]), np.asarray([0.5, 0.5]))


def test_switch_dr_ess_fraction_influence_and_segment_safety_gate() -> None:
    ope = _passing_ope(n=200, n_bootstrap=80)
    assert ope.ess_fraction == pytest.approx(1.0)
    assert ope.switch_threshold == 10.0
    # Weight is 2.0: threshold 0 switches every row to the direct method.
    assert ope.estimators["switch"].value == pytest.approx(ope.estimators["dr"].value)
    low = evaluate_ope(
        *_passing_arrays(), n_bootstrap=20, seed=7, switch_threshold=0.0, **_baseline_args()
    )
    assert low.estimators["switch"].value == pytest.approx(low.sensitivity.direct_method)
    assert set(low.influence) == {"ips", "snips", "dr", "dros", "switch"}
    assert all(
        row["switch"] == pytest.approx(round(low.sensitivity.direct_method, 6))
        for row in low.sensitivity.clipping
    )

    dros_inf = ope.influence["dros"]
    assert 1 <= len(dros_inf) <= 5
    shares = [row["abs_share"] for row in dros_inf]
    assert shares == sorted(shares, reverse=True)
    assert sum(shares) <= 1.0 + 1e-6
    assert all(0 <= row["index"] < 200 for row in dros_inf)
    assert ope.segments == []

    labels = ["new" if i % 2 == 0 else "returning" for i in range(200)]
    segmented = evaluate_ope(
        *_passing_arrays(),
        n_bootstrap=60,
        seed=7,
        segments=labels,
        min_segment_size=50,
        **_baseline_args(),
    )
    assert [row["segment"] for row in segmented.segments] == ["new", "returning"]
    for row in segmented.segments:
        assert row["n"] == 100 and row["eligible_for_gate"] is True
        assert row["paired_dros_difference"] > 0.0
        assert row["ess_fraction"] == pytest.approx(1.0)
    refs = CausalRefutations(True, True, True)
    gate = evaluate_promotion_gate(
        segmented, refutations=refs, ece=0.05, max_segment_regression=0.0
    )
    assert gate.passed is True
    no_segments = evaluate_promotion_gate(
        ope, refutations=refs, ece=0.05, max_segment_regression=0.01
    )
    assert "segment_safety" in no_segments.failed_checks

    rewards, props, pred, match = _passing_arrays(200)
    baseline_rhat = np.where(np.arange(200) < 100, 1.0, 0.3)
    bad = evaluate_ope(
        rewards,
        props,
        pred,
        match,
        baseline_predicted_rewards=baseline_rhat,
        baseline_action_match=np.full(200, 0.2),
        n_bootstrap=30,
        seed=7,
        segments=["bad" if i < 100 else "good" for i in range(200)],
    )
    bad_gate = evaluate_promotion_gate(bad, refutations=refs, ece=0.05, max_segment_regression=0.01)
    assert "segment_safety" in bad_gate.failed_checks

    undersized = evaluate_ope(
        rewards,
        props,
        pred,
        match,
        baseline_predicted_rewards=np.full(200, 0.3),
        baseline_action_match=np.full(200, 0.2),
        n_bootstrap=30,
        seed=7,
        segments=["tiny"] * 5 + ["safe"] * 195,
        min_segment_size=30,
    )
    assert undersized.segments[0]["eligible_for_gate"] is False
    undersized_gate = evaluate_promotion_gate(
        undersized, refutations=refs, ece=0.05, max_segment_regression=0.5
    )
    assert "segment_safety" in undersized_gate.failed_checks
    segment_check = next(
        check for check in undersized_gate.checks if check.name == "segment_safety"
    )
    assert "undersized" in segment_check.detail

    partial = evaluate_ope(
        rewards,
        props,
        pred,
        np.tile([1.0, 0.0], 100),
        n_bootstrap=30,
        seed=7,
        **_baseline_args(200),
    )
    assert 0.0 < partial.ess_fraction < 1.0
    strict = evaluate_promotion_gate(
        partial,
        refutations=refs,
        ece=0.05,
        min_ess=50.0,
        min_ess_fraction=partial.ess_fraction - 1e-6,
        min_overlap_fraction=0.4,
    )
    assert "ess" not in strict.failed_checks
    too_strict = evaluate_promotion_gate(
        partial,
        refutations=refs,
        ece=0.05,
        min_ess=50.0,
        min_ess_fraction=min(1.0, partial.ess_fraction + 0.1),
        min_overlap_fraction=0.4,
    )
    assert "ess" in too_strict.failed_checks

    with pytest.raises(ValueError):
        evaluate_ope(*_passing_arrays(), n_bootstrap=10, switch_threshold=-1.0)
    with pytest.raises(ValueError):
        evaluate_ope(*_passing_arrays(), n_bootstrap=10, segments=["a"], min_segment_size=1)
    with pytest.raises(ValueError):
        evaluate_ope(*_passing_arrays(), n_bootstrap=10, segments=[""] * 200)
    with pytest.raises(ValueError):
        evaluate_ope(
            *_passing_arrays(),
            n_bootstrap=10,
            segments=[str(i) for i in range(200)],
            max_segments=1,
        )
    with pytest.raises(ValueError):
        evaluate_promotion_gate(ope, refutations=refs, ece=0.05, min_ess_fraction=1.5)
    with pytest.raises(ValueError):
        evaluate_promotion_gate(ope, refutations=refs, ece=0.05, max_segment_regression=-0.1)
