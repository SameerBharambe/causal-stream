from __future__ import annotations

import itertools

import numpy as np
import pytest

from causal_stream.recsys_ranker import (
    doubly_robust_policy_value,
    evaluate_ope,
    shrinkage_doubly_robust,
)
from causal_stream.slate_ope import evaluate_slate_ope


def _exact_item_population(
    *,
    qhat: np.ndarray,
    target_probs: np.ndarray,
    behavior_probs: np.ndarray,
    true_q: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float
]:
    """Return an exact replicated population for a two-context, two-action bandit.

    Contexts are equiprobable, behavior probabilities are 3/4 and 1/4 per context, and
    true_q values are 0, 1/2 or 1 so every joint (context, action, reward) probability is
    an exact multiple of 1/32. Empirically averaging any estimator on this population gives
    its exact expectation, without Monte Carlo error.
    """
    rows_c: list[int] = []
    rows_a: list[int] = []
    rows_r: list[float] = []
    for context in range(2):
        # 16 replicated rows per context => context probability 1/2 overall.
        action0_copies = 6  # behavior probability 3/4
        action1_copies = 2  # behavior probability 1/4
        for action, copies in ((0, action0_copies), (1, action1_copies)):
            outcome_replicas = 2  # handles true_q values 0, 1/2 and 1 exactly
            ones = int(round(float(true_q[context, action]) * outcome_replicas))
            zeros = outcome_replicas - ones
            for reward, count in ((1.0, ones), (0.0, zeros)):
                for _ in range(copies * count):
                    rows_c.append(context)
                    rows_a.append(action)
                    rows_r.append(reward)
    contexts = np.asarray(rows_c, dtype=np.int64)
    actions = np.asarray(rows_a, dtype=np.int64)
    rewards = np.asarray(rows_r, dtype=np.float64)
    propensities = behavior_probs[contexts, actions]
    action_match = target_probs[contexts, actions]
    target_direct = np.sum(target_probs * qhat, axis=1)[contexts]
    logged_q = qhat[contexts, actions]
    true_target = float(np.mean(np.sum(target_probs * true_q, axis=1)[contexts]))
    return (
        rewards,
        propensities,
        action_match,
        target_direct,
        logged_q,
        contexts,
        actions,
        true_target,
    )


def _reference_dros(
    rewards: np.ndarray,
    weights: np.ndarray,
    target_direct: np.ndarray,
    logged_q: np.ndarray,
    shrinkage: float,
) -> float:
    w_o = shrinkage * weights / (weights**2 + shrinkage)
    return float(np.mean(target_direct + w_o * (rewards - logged_q)))


def _reference_switch(
    rewards: np.ndarray,
    weights: np.ndarray,
    target_direct: np.ndarray,
    logged_q: np.ndarray,
    threshold: float,
) -> float:
    w_s = np.where(weights <= threshold, weights, 0.0)
    return float(np.mean(target_direct + w_s * (rewards - logged_q)))


def test_two_model_dros_is_exact_under_oracle_q_and_exposes_legacy_bias() -> None:
    true_q = np.asarray([[1.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    behavior_probs = np.full((2, 2), 0.5, dtype=np.float64)
    behavior_probs[:, 0] = 0.75
    behavior_probs[:, 1] = 0.25
    target_probs = np.full((2, 2), 0.5, dtype=np.float64)
    target_probs[:, 0] = 0.25
    target_probs[:, 1] = 0.75
    (
        rewards,
        propensities,
        action_match,
        target_direct,
        logged_q,
        _contexts,
        _actions,
        true_target,
    ) = _exact_item_population(
        qhat=true_q,
        target_probs=target_probs,
        behavior_probs=behavior_probs,
        true_q=true_q,
    )
    assert true_target == pytest.approx(0.375)
    weights = action_match / propensities
    ope = evaluate_ope(
        rewards,
        propensities,
        target_direct,
        action_match,
        target_predicted_rewards=target_direct,
        logged_predicted_rewards=logged_q,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=10.0,
        n_bootstrap=30,
        seed=7,
    )
    assert ope.input_contract == "two_model"
    assert ope.warnings == ()
    assert ope.estimators["ips"].value == pytest.approx(true_target)
    assert ope.estimators["snips"].value == pytest.approx(true_target)
    assert ope.estimators["dr"].value == pytest.approx(true_target)
    assert ope.estimators["dros"].value == pytest.approx(true_target)
    assert ope.estimators["switch"].value == pytest.approx(true_target)
    assert ope.estimators["dros"].value == pytest.approx(
        _reference_dros(rewards, weights, target_direct, logged_q, 10.0)
    )
    assert ope.sensitivity.direct_method == pytest.approx(true_target)
    # Passing only target_predicted_rewards lets the legacy vector supply logged-action Q.
    target_only = evaluate_ope(
        rewards,
        propensities,
        logged_q,
        action_match,
        target_predicted_rewards=target_direct,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=10.0,
        n_bootstrap=30,
        seed=7,
    )
    assert target_only.input_contract == "two_model"
    assert target_only.estimators["dros"].value == pytest.approx(true_target)

    # Legacy single-vector mode is kept, but it is explicitly flagged and biased when the
    # single vector is a target direct value (E[w_o] != 1).
    legacy = evaluate_ope(
        rewards,
        propensities,
        target_direct,
        action_match,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=10.0,
        n_bootstrap=30,
        seed=7,
    )
    assert legacy.input_contract == "legacy_single_model"
    assert any("legacy" in warning for warning in legacy.warnings)
    assert legacy.as_dict()["input_contract"] == "legacy_single_model"
    legacy_expected = _reference_dros(rewards, weights, target_direct, target_direct, 10.0)
    assert legacy.estimators["dros"].value == pytest.approx(legacy_expected)
    assert abs(legacy.estimators["dros"].value - true_target) > 0.01


def test_two_model_dr_is_doubly_robust_while_shrinkage_weights_need_oracle_q() -> None:
    true_q = np.asarray([[1.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    misspecified_q = np.asarray([[0.9, 0.9], [0.9, 0.9]], dtype=np.float64)
    behavior_probs = np.full((2, 2), 0.5, dtype=np.float64)
    behavior_probs[:, 0] = 0.75
    behavior_probs[:, 1] = 0.25
    target_probs = np.full((2, 2), 0.5, dtype=np.float64)
    target_probs[:, 0] = 0.25
    target_probs[:, 1] = 0.75
    (
        rewards,
        propensities,
        action_match,
        target_direct,
        logged_q,
        _contexts,
        _actions,
        true_target,
    ) = _exact_item_population(
        qhat=misspecified_q,
        target_probs=target_probs,
        behavior_probs=behavior_probs,
        true_q=true_q,
    )
    weights = action_match / propensities
    ope = evaluate_ope(
        rewards,
        propensities,
        target_direct,
        action_match,
        target_predicted_rewards=target_direct,
        logged_predicted_rewards=logged_q,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=0.5,
        n_bootstrap=30,
        seed=3,
    )
    # DR is unbiased for any coherent q_hat model (weights sum to one in expectation).
    assert ope.estimators["dr"].value == pytest.approx(true_target)
    assert ope.estimators["dr"].value == pytest.approx(
        float(np.mean(target_direct + weights * (rewards - logged_q)))
    )
    # DRos and Switch-DR use non-mean-one weights, so misspecified Q can bias them.
    assert ope.estimators["dros"].value == pytest.approx(
        _reference_dros(rewards, weights, target_direct, logged_q, 10.0)
    )
    assert abs(ope.estimators["dros"].value - true_target) > 0.001
    assert ope.estimators["switch"].value == pytest.approx(
        _reference_switch(rewards, weights, target_direct, logged_q, 0.5)
    )
    assert abs(ope.estimators["switch"].value - true_target) > 0.001


def test_paired_two_model_baseline_is_bound_to_baseline_q() -> None:
    true_q = np.asarray([[1.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    behavior_probs = np.full((2, 2), 0.5, dtype=np.float64)
    behavior_probs[:, 0] = 0.75
    behavior_probs[:, 1] = 0.25
    target_probs = np.full((2, 2), 0.5, dtype=np.float64)
    target_probs[:, 0] = 0.25
    target_probs[:, 1] = 0.75
    (
        rewards,
        propensities,
        action_match,
        target_direct,
        logged_q,
        contexts,
        actions,
        true_target,
    ) = _exact_item_population(
        qhat=true_q,
        target_probs=target_probs,
        behavior_probs=behavior_probs,
        true_q=true_q,
    )
    baseline_target_direct = np.sum(behavior_probs * true_q, axis=1)[contexts]
    baseline_action_match = behavior_probs[contexts, actions]
    true_baseline = float(np.mean(baseline_target_direct))
    assert true_baseline == pytest.approx(0.625)
    ope = evaluate_ope(
        rewards,
        propensities,
        target_direct,
        action_match,
        target_predicted_rewards=target_direct,
        logged_predicted_rewards=logged_q,
        baseline_predicted_rewards=baseline_target_direct,
        baseline_target_predicted_rewards=baseline_target_direct,
        baseline_logged_predicted_rewards=logged_q,
        baseline_action_match=baseline_action_match,
        clip_min=0.01,
        clip_max=1.0,
        shrinkage=10.0,
        switch_threshold=10.0,
        n_bootstrap=30,
        seed=5,
    )
    assert ope.input_contract == "two_model"
    assert ope.baseline_source == "paired_data"
    assert ope.estimators["dros"].value == pytest.approx(true_target)
    paired = ope.paired["dros"]
    assert paired.paired is True
    assert paired.baseline_value == pytest.approx(true_baseline)
    assert paired.difference == pytest.approx(true_target - true_baseline)


def test_item_ope_rejects_invalid_two_model_vectors_and_flags_mixed_contract() -> None:
    rewards = np.asarray([1.0, 0.0, 1.0, 0.0])
    props = np.asarray([0.25, 0.25, 0.75, 0.75])
    match = np.asarray([0.25, 0.25, 0.75, 0.75])
    legacy = np.asarray([0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="logged_predicted_rewards"):
        evaluate_ope(
            rewards,
            props,
            legacy,
            match,
            logged_predicted_rewards=[0.1, 0.2],
            n_bootstrap=10,
        )
    with pytest.raises(ValueError, match="target_predicted_rewards"):
        evaluate_ope(
            rewards,
            props,
            legacy,
            match,
            target_predicted_rewards=[0.1, float("nan"), 0.2, 0.3],
            n_bootstrap=10,
        )
    with pytest.raises(ValueError, match="baseline_logged_predicted_rewards"):
        evaluate_ope(
            rewards,
            props,
            legacy,
            match,
            baseline_action_match=match,
            baseline_target_predicted_rewards=legacy,
            n_bootstrap=10,
        )
    mixed = evaluate_ope(
        rewards,
        props,
        legacy,
        match,
        logged_predicted_rewards=legacy,
        baseline_action_match=match,
        baseline_predicted_rewards=legacy,
        n_bootstrap=10,
    )
    assert mixed.input_contract == "mixed"
    assert any("baseline_predicted_rewards" in warning for warning in mixed.warnings)


def test_item_ope_rejects_overflowing_inputs_and_weights() -> None:
    with pytest.raises(ValueError, match="not finite|overflow"):
        evaluate_ope(
            [1e308],
            [0.5],
            [0.0],
            [1.0],
            clip_min=0.05,
            clip_max=1.0,
            n_bootstrap=10,
        )
    with pytest.raises(ValueError, match="not finite|overflow"):
        evaluate_ope(
            [1.0],
            [1e-310],
            [0.5],
            [1.0],
            clip_min=1e-310,
            clip_max=1.0,
            n_bootstrap=10,
        )


def test_standalone_dr_and_dros_use_explicit_two_model_inputs() -> None:
    rewards = [1.0, 0.0, 1.0, 1.0]
    propensities = [0.5, 0.5, 0.25, 0.25]
    target_direct = [0.7, 0.7, 0.6, 0.6]
    action_match = [0.5, 0.5, 0.25, 0.25]
    logged_q = [0.9, 0.2, 0.7, 0.4]
    weights = np.asarray(action_match) / np.asarray(propensities)
    expected_dr = float(
        np.mean(np.asarray(target_direct) + weights * (np.asarray(rewards) - logged_q))
    )
    expected_dros = _reference_dros(
        np.asarray(rewards),
        weights,
        np.asarray(target_direct),
        np.asarray(logged_q),
        10.0,
    )
    assert doubly_robust_policy_value(
        rewards,
        propensities,
        target_direct,
        action_match,
        logged_predicted_rewards=logged_q,
    ) == pytest.approx(round(expected_dr, 4))
    assert shrinkage_doubly_robust(
        rewards,
        propensities,
        target_direct,
        action_match,
        shrinkage=10.0,
        logged_predicted_rewards=logged_q,
    ) == pytest.approx(expected_dros)
    # Explicit target override lets the legacy vector carry logged-action Q.
    assert shrinkage_doubly_robust(
        rewards,
        propensities,
        logged_q,
        action_match,
        shrinkage=10.0,
        target_predicted_rewards=target_direct,
    ) == pytest.approx(expected_dros)


# ---------------------------------------------------------------------------
# Independent slate reference implementation and exact enumeration
# ---------------------------------------------------------------------------


def _independent_slate_values(
    rewards: np.ndarray,
    behavior_item: np.ndarray,
    target_item: np.ndarray,
    behavior_cascade: np.ndarray,
    target_cascade: np.ndarray,
    q_obs: np.ndarray,
    q_exp: np.ndarray,
) -> dict[str, float]:
    """Loop-based independent implementation of OBP's slate estimators."""
    n, length = rewards.shape
    iips = 0.0
    rips = 0.0
    cascade_dr = 0.0
    for i in range(n):
        iips_slate = 0.0
        rips_slate = 0.0
        dr_slate = 0.0
        for pos in range(length):
            w = target_item[i, pos] / behavior_item[i, pos]
            iips_slate += w * rewards[i, pos]
            prefix_w = target_cascade[i, pos] / behavior_cascade[i, pos]
            rips_slate += prefix_w * rewards[i, pos]
            previous_w = (
                1.0 if pos == 0 else target_cascade[i, pos - 1] / behavior_cascade[i, pos - 1]
            )
            dr_slate += prefix_w * (rewards[i, pos] - q_obs[i, pos]) + previous_w * q_exp[i, pos]
        iips += iips_slate
        rips += rips_slate
        cascade_dr += dr_slate
    return {
        "iips": iips / n,
        "rips": rips / n,
        "cascade_dr": cascade_dr / n,
    }


def test_slate_estimators_match_independent_loop_reference_with_clipping() -> None:
    rng = np.random.default_rng(17)
    n, length = 6, 3
    slates = [list(range(length)) for _ in range(n)]
    rewards = rng.integers(0, 2, size=(n, length)).astype(float)
    behavior_item = rng.uniform(0.05, 0.9, size=(n, length))
    target_item = rng.uniform(0.05, 0.9, size=(n, length))
    behavior_cascade = np.cumprod(rng.uniform(0.1, 0.8, size=(n, length)), axis=1)
    target_cascade = np.cumprod(rng.uniform(0.1, 0.8, size=(n, length)), axis=1)
    q_obs = rng.uniform(0.0, 1.0, size=(n, length))
    q_exp = rng.uniform(0.0, 1.0, size=(n, length))
    result = evaluate_slate_ope(
        slates,
        rewards,
        pscore_item_position=behavior_item,
        target_pscore_item_position=target_item,
        pscore_cascade=behavior_cascade,
        target_pscore_cascade=target_cascade,
        q_hat_observed=q_obs,
        expected_q_hat_target=q_exp,
        n_bootstrap=40,
        seed=9,
    )
    expected = _independent_slate_values(
        rewards,
        behavior_item,
        target_item,
        behavior_cascade,
        target_cascade,
        q_obs,
        q_exp,
    )
    for name, value in expected.items():
        assert result["estimators"][name]["value"] == pytest.approx(value, abs=1e-12)

    clipped = evaluate_slate_ope(
        slates,
        rewards,
        pscore_item_position=behavior_item,
        target_pscore_item_position=target_item,
        pscore_cascade=behavior_cascade,
        target_pscore_cascade=target_cascade,
        q_hat_observed=q_obs,
        expected_q_hat_target=q_exp,
        clip_min=0.0,
        clip_max=1.5,
        n_bootstrap=40,
        seed=9,
    )
    c_iips = []
    c_rips = []
    c_dr = []
    for i in range(n):
        iw_iips = np.clip(target_item[i] / behavior_item[i], 0.0, 1.5)
        iw_rips = np.clip(target_cascade[i] / behavior_cascade[i], 0.0, 1.5)
        prev = np.concatenate(([1.0], iw_rips[:-1]))
        c_iips.append(np.sum(iw_iips * rewards[i]))
        c_rips.append(np.sum(iw_rips * rewards[i]))
        c_dr.append(np.sum(iw_rips * (rewards[i] - q_obs[i]) + prev * q_exp[i]))
    assert clipped["estimators"]["iips"]["value"] == pytest.approx(np.mean(c_iips))
    assert clipped["estimators"]["rips"]["value"] == pytest.approx(np.mean(c_rips))
    assert clipped["estimators"]["cascade_dr"]["value"] == pytest.approx(np.mean(c_dr))
    assert any("clipped" in warning for warning in clipped["warnings"])


def _pl_slate_probability(weights: np.ndarray, slate: tuple[int, ...]) -> float:
    remaining = list(range(len(weights)))
    probability = 1.0
    for action in slate:
        total = sum(float(weights[a]) for a in remaining)
        probability *= float(weights[action]) / total
        remaining.remove(action)
    return probability


def _slot_reward(prefix: tuple[int, ...]) -> float:
    """Reward mean with a cross-slot interaction on the second position."""
    if len(prefix) == 1:
        return 0.2 + 0.3 * prefix[0]
    first, second = prefix
    return 0.4 + 0.1 * first + 0.2 * second


def test_slate_exact_enumeration_checks_assumptions_and_unbiasedness() -> None:
    actions = range(3)
    behavior_weights = np.ones(3, dtype=float)
    target_weights = np.asarray([2.0, 1.0, 1.0], dtype=float)
    slates = list(itertools.permutations(actions, 2))

    behavior_marginals = np.zeros((2, 3), dtype=float)
    target_marginals = np.zeros((2, 3), dtype=float)
    target_value = 0.0
    for slate in slates:
        pb = _pl_slate_probability(behavior_weights, slate)
        pt = _pl_slate_probability(target_weights, slate)
        target_value += pt * (_slot_reward(slate[:1]) + _slot_reward(slate[:2]))
        for pos, action in enumerate(slate):
            behavior_marginals[pos, action] += pb
            target_marginals[pos, action] += pt

    def cascade_prob(weights: np.ndarray, prefix: tuple[int, ...]) -> float:
        remaining = list(range(3))
        probability = 1.0
        for action in prefix:
            total = sum(float(weights[a]) for a in remaining)
            probability *= float(weights[action]) / total
            remaining.remove(action)
        return probability

    # Replicate each of the six slates twice: empirical slate distribution matches the
    # uniform behavior policy exactly (probability 1/6 each).
    population_slates: list[list[int]] = []
    rewards_rows: list[list[float]] = []
    behavior_item_rows: list[list[float]] = []
    target_item_rows: list[list[float]] = []
    behavior_cascade_rows: list[list[float]] = []
    target_cascade_rows: list[list[float]] = []
    q_obs_rows: list[list[float]] = []
    q_exp_rows: list[list[float]] = []
    for slate in slates:
        r_values = [_slot_reward(slate[:1]), _slot_reward(slate[:2])]
        b_cascade = [cascade_prob(behavior_weights, slate[: pos + 1]) for pos in range(2)]
        t_cascade = [cascade_prob(target_weights, slate[: pos + 1]) for pos in range(2)]
        b_item = [behavior_marginals[pos, slate[pos]] for pos in range(2)]
        t_item = [target_marginals[pos, slate[pos]] for pos in range(2)]
        q_exp: list[float] = []
        for pos in range(2):
            prefix = slate[:pos]
            remaining_before = [a for a in actions if a not in prefix]
            total_target_weight = sum(float(target_weights[a]) for a in remaining_before)
            q_exp.append(
                sum(
                    (target_weights[a] / total_target_weight) * _slot_reward(prefix + (a,))
                    for a in remaining_before
                )
            )
        for _ in range(2):
            population_slates.append(list(slate))
            rewards_rows.append(r_values)
            behavior_item_rows.append(b_item)
            target_item_rows.append(t_item)
            behavior_cascade_rows.append(b_cascade)
            target_cascade_rows.append(t_cascade)
            q_obs_rows.append(r_values)
            q_exp_rows.append(q_exp)

    result = evaluate_slate_ope(
        population_slates,
        np.asarray(rewards_rows),
        pscore_item_position=np.asarray(behavior_item_rows),
        target_pscore_item_position=np.asarray(target_item_rows),
        pscore_cascade=np.asarray(behavior_cascade_rows),
        target_pscore_cascade=np.asarray(target_cascade_rows),
        q_hat_observed=np.asarray(q_obs_rows),
        expected_q_hat_target=np.asarray(q_exp_rows),
        n_bootstrap=25,
        seed=11,
    )
    # IIPS assumes independent slot rewards; the interaction term creates finite bias.
    assert abs(result["estimators"]["iips"]["value"] - target_value) > 0.01
    # RIPS and Cascade-DR use prefix propensities and remain exact under interaction.
    assert result["estimators"]["rips"]["value"] == pytest.approx(target_value, abs=1e-12)
    assert result["estimators"]["cascade_dr"]["value"] == pytest.approx(target_value, abs=1e-12)
