#!/usr/bin/env python3
"""Compare CausalStream OPE formulas with Open Bandit Pipeline on OBD (men) validation days.

Diagnostic dry run on days 0-2 (same rows as the existing validation protocol).
No final-test key is consumed. OBP is an optional research reference.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

import run_open_bandit as ob  # noqa: E402

from causal_stream.recsys_ranker import (  # noqa: E402
    doubly_robust_policy_value,
    importance_weighted_policy_value,
    self_normalized_ips,
    shrinkage_doubly_robust,
)

OUT = ROOT / "research" / "experiments" / "upgrade-causal-reference-validation-20261224"
CLIPS = (0.01, 0.02, 0.05, 0.1)


def main() -> int:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import importlib.metadata as metadata

        from obp.ope import (
            DirectMethod,
            DoublyRobust,
            DoublyRobustWithShrinkage,
            InverseProbabilityWeighting,
            SelfNormalizedInverseProbabilityWeighting,
        )

        obp_version = metadata.version("obp")
    except Exception as exc:  # pragma: no cover - optional dependency
        print(
            json.dumps({"status": "BLOCKED", "reason": f"Open Bandit Pipeline unavailable: {exc}"})
        )
        return 2

    random = np.load(ob.RANDOM_PATH)
    ts = random["timestamp"].astype(np.int64)
    position = random["position"].astype(np.int64)
    item = random["item_id"].astype(np.int64)
    click = random["click"].astype(np.float64)
    propensity = random["propensity_score"].astype(np.float64)
    day_origin = int(ts.min()) // 86400 * 86400
    days = ob._prepare_day_relative(ts, day_origin)
    train_mask = np.isin(days, list(ob.TRAIN_DAYS))
    eval_mask = train_mask.copy()  # validation dry run: fit and evaluate on days 0-2
    best_action, policy_table = ob._fit_target_policy(position, item, click, train_mask)
    q_table = np.asarray(policy_table["smoothed_click_rate"], dtype=np.float64)
    position_idx = position[eval_mask] - 1
    actions = item[eval_mask]
    rewards = click[eval_mask]
    prop = propensity[eval_mask]
    n = len(actions)
    n_actions = ob.N_ACTIONS
    q_rows = q_table[position_idx]
    estimated_rewards = q_rows[:, :, None]

    def action_dist(policy: str) -> np.ndarray:
        dist = np.zeros((n, n_actions, 1), dtype=np.float64)
        if policy == "uniform_random":
            dist[:, :, 0] = 1.0 / n_actions
        else:
            dist[:, :, 0] = ob.EPSILON / n_actions
            best = best_action[position_idx]
            dist[np.arange(n), best, 0] += 1.0 - ob.EPSILON
        return dist

    rows: list[dict[str, Any]] = []
    max_abs_delta = 0.0
    max_abs_delta_runtime = 0.0
    dr_os_lambda = 10.0
    for clip in CLIPS:
        p = np.clip(prop, clip, 1.0)
        for policy in ("uniform_random", "empirical_greedy_eps"):
            dist = action_dist(policy)
            pi_logged = dist[np.arange(n), actions, 0]
            weights = pi_logged / p
            cs_dm = float(np.mean((dist[:, :, 0] * q_rows).sum(axis=1)))
            cs_dr = float(
                np.mean(
                    (dist[:, :, 0] * q_rows).sum(axis=1)
                    + weights * (rewards - q_rows[np.arange(n), actions])
                )
            )
            cs = {
                "ips": float(np.mean(weights * rewards)),
                "snips": float(np.sum(weights * rewards) / max(1e-15, np.sum(weights))),
                "dm": cs_dm,
                "dr": cs_dr,
            }
            target_hat = (dist[:, :, 0] * q_rows).sum(axis=1)
            logged_hat = q_rows[np.arange(n), actions]
            runtime = {
                "ips": importance_weighted_policy_value(
                    rewards, prop, pi_logged, clip_min=clip, clip_max=1.0
                ),
                "snips": self_normalized_ips(rewards, prop, pi_logged, clip_min=clip, clip_max=1.0),
                "dm": cs_dm,
                "dr": doubly_robust_policy_value(
                    rewards,
                    prop,
                    logged_hat,
                    action_match=pi_logged,
                    clip_min=clip,
                    logged_predicted_rewards=logged_hat,
                    target_predicted_rewards=target_hat,
                ),
                "dr_os": shrinkage_doubly_robust(
                    rewards,
                    prop,
                    logged_hat,
                    pi_logged,
                    clip_min=clip,
                    clip_max=1.0,
                    shrinkage=dr_os_lambda,
                    logged_predicted_rewards=logged_hat,
                    target_predicted_rewards=target_hat,
                ),
            }
            obp_values = {
                "ips": float(
                    np.asarray(
                        InverseProbabilityWeighting().estimate_policy_value(
                            rewards, actions, p, dist
                        )
                    ).ravel()[0]
                ),
                "snips": float(
                    np.asarray(
                        SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(
                            rewards, actions, p, dist
                        )
                    ).ravel()[0]
                ),
                "dm": float(
                    np.asarray(
                        DirectMethod().estimate_policy_value(dist, estimated_rewards)
                    ).ravel()[0]
                ),
                "dr": float(
                    np.asarray(
                        DoublyRobust().estimate_policy_value(
                            rewards, actions, p, dist, estimated_rewards
                        )
                    ).ravel()[0]
                ),
                "dr_os": float(
                    np.asarray(
                        DoublyRobustWithShrinkage(lambda_=dr_os_lambda).estimate_policy_value(
                            rewards,
                            actions,
                            p,
                            dist,
                            estimated_rewards,
                        )
                    ).ravel()[0]
                ),
            }
            deltas = {key: cs[key] - obp_values[key] for key in cs}
            runtime_deltas = {key: runtime[key] - obp_values[key] for key in runtime}
            max_abs_delta = max(max_abs_delta, *(abs(v) for v in deltas.values()))
            max_abs_delta_runtime = max(
                max_abs_delta_runtime, *(abs(v) for v in runtime_deltas.values())
            )
            rows.append(
                {
                    "clip_min": clip,
                    "policy": policy,
                    "causalstream": cs,
                    "causalstream_runtime": runtime,
                    "obp": obp_values,
                    "delta_cs_minus_obp": deltas,
                    "delta_runtime_minus_obp": runtime_deltas,
                    "support_violations": int(np.sum(prop < clip)),
                    "ess_fraction": float(np.sum(weights) ** 2 / (n * np.sum(weights**2))),
                    "max_weight": float(np.max(weights)),
                }
            )

    results = {
        "status": "REAL_DATA_VALIDATION_ONLY",
        "dataset_id": ob.DATASET_ID,
        "protocol_id": ob.PROTOCOL_ID + "+obp-reference-validation",
        "obp_version": obp_version,
        "obp_estimator_classes": [
            "InverseProbabilityWeighting",
            "SelfNormalizedInverseProbabilityWeighting",
            "DirectMethod",
            "DoublyRobust",
            "DoublyRobustWithShrinkage",
        ],
        "obp_dr_os_lambda": dr_os_lambda,
        "obp_dr_os_position": (
            "Single-slot evaluation (action_dist third dimension 1; OBP default position slot 0); "
            "each logged row is evaluated at its own logged position's policy and Q value."
        ),
        "runtime_functions": {
            "ips": "causal_stream.recsys_ranker.importance_weighted_policy_value",
            "snips": "causal_stream.recsys_ranker.self_normalized_ips",
            "dm": "inline mean target-policy direct value (no standalone runtime helper)",
            "dr": "causal_stream.recsys_ranker.doubly_robust_policy_value (returns 4-decimal rounded value)",
            "dr_os": "causal_stream.recsys_ranker.shrinkage_doubly_robust",
        },
        "eval_rows": int(n),
        "eval_days": list(ob.TRAIN_DAYS),
        "observed_ctr": float(rewards.mean()),
        "behavior_propensity_unique": sorted(float(x) for x in np.unique(propensity)),
        "reward_model": "Beta(1,1)-smoothed position-action click rate fit on days 0-2 (no context)",
        "max_abs_delta_all_methods": float(max_abs_delta),
        "agreement": "identical formulas to floating-point tolerance"
        if max_abs_delta < 1e-9
        else "MISMATCH",
        "max_abs_delta_runtime_vs_obp": float(max_abs_delta_runtime),
        "runtime_agreement": (
            "runtime estimators agree with OBP within 5e-5; the DR runtime helper rounds to 4 decimals"
            if max_abs_delta_runtime < 5e-5
            else "MISMATCH"
        ),
        "rows": rows,
        "distinction": (
            "These estimators evaluate a target policy from logged bandit feedback (OPE). "
            "They are not treatment-effect estimators; DML and causal forests are not substituted here."
        ),
        "runtime_s": round(time.time() - started, 1),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(
        json.dumps(
            {
                "obp_version": obp_version,
                "eval_rows": results["eval_rows"],
                "observed_ctr": round(results["observed_ctr"], 6),
                "max_abs_delta_all_methods": results["max_abs_delta_all_methods"],
                "agreement": results["agreement"],
                "max_abs_delta_runtime_vs_obp": results["max_abs_delta_runtime_vs_obp"],
                "runtime_agreement": results["runtime_agreement"],
                "sample": rows[2],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
