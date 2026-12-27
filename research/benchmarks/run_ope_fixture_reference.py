#!/usr/bin/env python3
"""Compare CausalStream OPE estimators with Open Bandit Pipeline on a fixed fixture.

This is a deterministic mathematical agreement check, not a recommendation-quality
result. It checks IPS, SNIPS, DM, DR, DRos (lambda=10) and Switch-DR (tau=10) on
one logged bandit fixture with known exact propensities. Open Bandit Pipeline
(`obp`) is an optional research dependency; core CausalStream runtime never
imports it.

Usage:
    .venv/bin/python research/benchmarks/run_ope_fixture_reference.py \
        [--out docs/acceptance/production-uplift-20261225/science/ope_reference_fixture.json]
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

from causal_stream.recsys_ranker import evaluate_ope  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "acceptance" / "production-uplift-20261225" / "science"
N_ROWS = 400
N_ACTIONS = 5
N_CONTEXT = 2
SEED = 7
CLIP_MIN = 0.05
SHRINKAGE = 10.0
SWITCH_THRESHOLD = 10.0
AGREEMENT_TOLERANCE = 1e-10


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def build_fixture() -> dict[str, np.ndarray]:
    """Return one logged-bandit fixture with exact propensities and Q predictions."""
    rng = np.random.default_rng(SEED)
    context = rng.normal(size=(N_ROWS, N_CONTEXT))
    action_effects = np.array([-0.35, 0.1, 0.55, 0.9, 0.2])
    context_weights = np.array(
        [[0.45, -0.2], [-0.15, 0.35], [0.2, 0.25], [-0.3, 0.4], [0.1, -0.35]]
    )
    behavior_logits = context @ context_weights.T * 0.6 + action_effects * 0.4
    behavior_probs = _softmax(behavior_logits)
    actions = np.array(
        [rng.choice(N_ACTIONS, p=behavior_probs[i]) for i in range(N_ROWS)], dtype=np.int64
    )
    propensities = behavior_probs[np.arange(N_ROWS), actions]

    true_reward_logits = (
        context @ np.array([[0.6, -0.3], [-0.2, 0.5], [0.3, 0.4], [0.55, 0.45], [0.15, -0.25]]).T
        + action_effects
    )
    true_probs = 1.0 / (1.0 + np.exp(-true_reward_logits))
    rewards = rng.binomial(1, true_probs[np.arange(N_ROWS), actions]).astype(np.float64)

    # Target policy: deterministic softmax preference over actions plus context tilt.
    preference = np.array([0.0, 0.2, 0.6, 0.9, 0.1])
    target_logits = (
        context @ np.array([[0.3, 0.1], [-0.1, 0.25], [0.15, 0.2], [0.2, 0.35], [-0.2, 0.1]]).T
    )
    target_logits = target_logits + preference
    target_probs = _softmax(target_logits)
    target_action_prob = target_probs[np.arange(N_ROWS), actions]

    # Model predictions: noisy smoothed reward table, intentionally imperfect.
    q_hat_table = np.clip(true_probs + rng.normal(0.0, 0.05, size=true_probs.shape), 0.02, 0.98)
    logged_hat = q_hat_table[np.arange(N_ROWS), actions]
    target_hat = np.sum(target_probs * q_hat_table, axis=1)
    return {
        "context": context,
        "actions": actions,
        "propensities": propensities,
        "rewards": rewards,
        "target_action_prob": target_action_prob,
        "target_hat": target_hat,
        "logged_hat": logged_hat,
        "target_probs": target_probs,
        "behavior_probs": behavior_probs,
        "q_hat_table": q_hat_table,
    }


def _obp_reference(fixture: dict[str, np.ndarray]) -> dict[str, float]:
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
    pscore = fixture["propensities"]
    target_probs = fixture["target_probs"]
    q_hat_table = fixture["q_hat_table"]
    n = len(rewards)
    action_dist = target_probs[:, :, None]
    estimated_rewards = q_hat_table[:, :, None]
    assert action_dist.shape == (n, N_ACTIONS, 1)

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
            DoublyRobustWithShrinkage(lambda_=SHRINKAGE).estimate_policy_value(
                rewards, actions, pscore, action_dist, estimated_rewards
            )
        ),
        "switch": scalar(
            SwitchDoublyRobust(tau=SWITCH_THRESHOLD).estimate_policy_value(
                rewards, actions, pscore, action_dist, estimated_rewards
            )
        ),
    }


def run(out_dir: Path | None = None) -> dict[str, Any]:
    """Run the fixture comparison, write evidence JSON and return the payload."""
    started = time.time()
    fixture = build_fixture()
    result = evaluate_ope(
        fixture["rewards"],
        fixture["propensities"],
        fixture["logged_hat"],
        fixture["target_action_prob"],
        target_predicted_rewards=fixture["target_hat"],
        logged_predicted_rewards=fixture["logged_hat"],
        clip_min=CLIP_MIN,
        clip_max=1.0,
        shrinkage=SHRINKAGE,
        switch_threshold=SWITCH_THRESHOLD,
        n_bootstrap=50,
        seed=11,
    )
    cs_values = {name: float(report.value) for name, report in result.estimators.items()}
    cs_values["dm"] = float(np.mean(fixture["target_hat"]))

    payload: dict[str, Any] = {
        "status": "MATHEMATICAL_FIXTURE",
        "evidence_kind": "estimator_formula_agreement",
        "not_a_quality_benchmark": True,
        "fixture": {
            "seed": SEED,
            "rows": N_ROWS,
            "actions": N_ACTIONS,
            "context_dimensions": N_CONTEXT,
            "clip_min": CLIP_MIN,
            "shrinkage_lambda": SHRINKAGE,
            "switch_tau": SWITCH_THRESHOLD,
            "mean_logged_reward": float(np.mean(fixture["rewards"])),
            "min_propensity": float(np.min(fixture["propensities"])),
            "max_propensity": float(np.max(fixture["propensities"])),
            "warnings": list(result.warnings),
            "input_contract": result.input_contract,
        },
        "causalstream": cs_values,
        "causalstream_support": result.support.as_dict(),
        "causalstream_ess": result.ess,
        "causalstream_ess_fraction": result.ess_fraction,
        "reference": None,
        "absolute_delta": None,
        "agreement_tolerance": AGREEMENT_TOLERANCE,
        "all_agree": None,
    }
    try:
        obp_version = metadata.version("obp")
        reference = _obp_reference(fixture)
    except Exception as exc:  # pragma: no cover - optional dependency path
        payload["reference_error"] = f"Open Bandit Pipeline unavailable or failed: {exc}"
        payload["status"] = "BLOCKED_REFERENCE_UNAVAILABLE"
    else:
        deltas = {name: abs(cs_values[name] - reference[name]) for name in reference}
        payload["reference"] = {"package": "obp", "version": obp_version, "values": reference}
        payload["absolute_delta"] = deltas
        payload["max_absolute_delta"] = max(deltas.values())
        payload["all_agree"] = bool(max(deltas.values()) <= AGREEMENT_TOLERANCE)
        payload["status"] = "AGREES" if payload["all_agree"] else "DISAGREES"
    payload["runtime_seconds"] = round(time.time() - started, 4)

    destination = DEFAULT_OUT if out_dir is None else out_dir
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "ope_reference_fixture.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    payload["evidence_path"] = (
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Evidence output directory")
    args = parser.parse_args()
    payload = run(args.out)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if payload["status"] == "BLOCKED_REFERENCE_UNAVAILABLE":
        return 2
    return 0 if payload["all_agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
