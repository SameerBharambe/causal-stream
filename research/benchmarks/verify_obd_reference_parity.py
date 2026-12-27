#!/usr/bin/env python3
"""Verify CausalStream OBD estimators against Open Bandit Pipeline (``sb-obp``).

This is a verification artifact, not a new experiment: it imports the frozen
protocol helpers from ``run_open_bandit.py`` (days 0-2 fit, days 3-6
evaluation, random/men behavior log), computes the same per-position OPE
estimates with CausalStream's row formulas and with ``obp.ope`` estimators
(IPS, SNIPS, DM, DR, DRos lambda=10, Switch-DR tau=10), and reports the
maximum absolute difference plus ESS/overlap diagnostics. It does not reserve
a final-test key or modify any frozen artifact.

``sb-obp==0.5.10`` is an optional research dependency (it pins numpy<2 in its
package metadata, so it lives in ``research/requirements-benchmark-extra.txt``
and not in ``uv.lock``). If it is missing, or the OBD cache is absent, the
script exits with code 2 and a clear message.

Usage:
    .venv/bin/python research/benchmarks/verify_obd_reference_parity.py \
        --out docs/acceptance/competitive-uplift-20261226/obd_reference_parity.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

import run_open_bandit as obd  # noqa: E402

DEFAULT_OUT = (
    ROOT / "docs" / "acceptance" / "competitive-uplift-20261226" / "obd_reference_parity.json"
)
TOLERANCE = 1e-12
POLICIES = ("uniform_random", "empirical_greedy_eps")
ESTIMATOR_ORDER = ("ips", "snips", "dm", "dr", "dros", "switch")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_eval_rows() -> dict[str, Any]:
    """Return the frozen protocol's days 3-6 evaluation arrays (read-only)."""
    if not obd.RANDOM_PATH.exists():
        raise FileNotFoundError(f"missing OBD cache: {obd.RANDOM_PATH}")
    data = np.load(obd.RANDOM_PATH)
    ts = data["timestamp"].astype(np.int64)
    position = data["position"].astype(np.int64)  # 1..3
    item = data["item_id"].astype(np.int64)
    click = data["click"].astype(np.float64)
    propensity = data["propensity_score"].astype(np.float64)
    day_origin = int(ts.min()) // 86400 * 86400
    days = ((ts - day_origin) // 86400).astype(np.int64)
    train_mask = np.isin(days, list(obd.TRAIN_DAYS))
    eval_mask = np.isin(days, list(obd.EVAL_DAYS))
    best_action, fit = obd._fit_target_policy(position, item, click, train_mask)
    q_hat_table = np.asarray(fit["smoothed_click_rate"], dtype=np.float64)
    position_eval = position[eval_mask]
    position_idx = position_eval - 1
    timestamps_eval = ts[eval_mask]
    return {
        "rows_total": int(len(ts)),
        "eval_rows": int(eval_mask.sum()),
        "eval_impressions": int(len(np.unique(timestamps_eval))),
        "clicks_eval": int(click[eval_mask].sum()),
        "observed_ctr_eval": float(click[eval_mask].mean()),
        "position_idx": position_idx,
        "actions": item[eval_mask],
        "rewards": click[eval_mask],
        "propensity": propensity[eval_mask],
        "best_action": best_action,
        "q_hat_table": q_hat_table,
    }


def _target_table(
    policy: str, best_action: np.ndarray, q_hat_table: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-position target probabilities [3, 34] and target Q values [3]."""
    probs_table = np.zeros((3, obd.N_ACTIONS), dtype=np.float64)
    q_target_table = np.zeros((3, obd.N_ACTIONS), dtype=np.float64)
    for p in range(3):
        if policy == "uniform_random":
            probs = np.full(obd.N_ACTIONS, 1.0 / obd.N_ACTIONS)
        elif policy == "empirical_greedy_eps":
            probs = np.full(obd.N_ACTIONS, obd.EPSILON / obd.N_ACTIONS)
            probs[int(best_action[p])] += 1.0 - obd.EPSILON
        else:  # pragma: no cover - guarded by POLICIES
            raise ValueError(f"unknown policy {policy}")
        probs_table[p] = probs
        q_target_table[p] = probs * q_hat_table[p]
    return probs_table, q_target_table.sum(axis=1)


def _causalstream_summary(
    rows: dict[str, Any], target_prob: np.ndarray, weights: np.ndarray, q_target_rows: np.ndarray
) -> dict[str, Any]:
    position_idx = rows["position_idx"]
    q_logged = rows["q_hat_table"][position_idx, rows["actions"]]
    stats_by_pos: list[dict[str, np.ndarray]] = []
    n_rows: list[int] = []
    for p in range(3):
        mask = position_idx == p
        n_rows.append(int(mask.sum()))
        stats_by_pos.append(
            obd._estimator_row_stats(
                rows["rewards"][mask], weights[mask], q_logged[mask], q_target_rows[mask]
            )
        )
    summary = obd._summarize_stats(stats_by_pos, n_rows)
    # Record target probabilities alongside weights for an explicit overlap check.
    for p in range(3):
        mask = position_idx == p
        entry = summary["per_position"][f"position_{p + 1}"]
        entry["mean_target_prob"] = float(np.mean(target_prob[mask]))
        entry["behavior_propensity_min"] = float(np.min(rows["propensity"][mask]))
        entry["behavior_propensity_max"] = float(np.max(rows["propensity"][mask]))
    ess_fractions = [summary["per_position"][f"position_{p + 1}"]["ess_fraction"] for p in range(3)]
    summary["ess_fraction_macro"] = float(np.mean(ess_fractions))
    summary["ess_fraction_min"] = float(np.min(ess_fractions))
    summary["max_weight"] = float(
        max(summary["per_position"][f"position_{p + 1}"]["max_weight"] for p in range(3))
    )
    summary["fraction_weight_gt_switch_threshold"] = float(np.mean(weights > obd.SWITCH_THRESHOLD))
    return summary


def _obp_summary(
    rows: dict[str, Any],
    probs_table: np.ndarray,
    q_hat_table: np.ndarray,
    p_clipped: np.ndarray,
) -> dict[str, Any]:
    from obp.ope import (
        DirectMethod,
        DoublyRobust,
        DoublyRobustWithShrinkage,
        InverseProbabilityWeighting,
        OffPolicyEvaluation,
        SelfNormalizedInverseProbabilityWeighting,
        SwitchDoublyRobust,
    )

    class_to_key = {
        "InverseProbabilityWeighting": "ipw",
        "SelfNormalizedInverseProbabilityWeighting": "snipw",
        "DirectMethod": "dm",
        "DoublyRobust": "dr",
        "DoublyRobustWithShrinkage": "dr-os",
        "SwitchDoublyRobust": "switch-dr",
    }
    obp_to_canonical = {
        "ipw": "ips",
        "snipw": "snips",
        "dm": "dm",
        "dr": "dr",
        "dr-os": "dros",
        "switch-dr": "switch",
    }
    position_idx = rows["position_idx"]
    per_position: dict[str, Any] = {}
    for p in range(3):
        mask = position_idx == p
        n_p = int(mask.sum())
        actions_p = rows["actions"][mask]
        rewards_p = rows["rewards"][mask]
        bandit_feedback = {
            "n_rounds": n_p,
            "n_actions": obd.N_ACTIONS,
            "action": actions_p,
            "reward": rewards_p,
            "pscore": p_clipped[mask],
            "position": np.zeros(n_p, dtype=np.int64),
            # Context-free reward model: a single constant context column.
            "context": np.zeros((n_p, 1), dtype=np.float64),
        }
        action_dist = np.broadcast_to(
            probs_table[p][None, :, None], (n_p, obd.N_ACTIONS, 1)
        ).astype(np.float64)
        reg_model = np.broadcast_to(q_hat_table[p][None, :, None], (n_p, obd.N_ACTIONS, 1)).astype(
            np.float64
        )
        estimators = [
            InverseProbabilityWeighting(),
            SelfNormalizedInverseProbabilityWeighting(),
            DirectMethod(),
            DoublyRobust(),
            DoublyRobustWithShrinkage(lambda_=obd.SHRINKAGE),
            # sb-obp names the switching threshold ``lambda_`` (tau in older releases).
            SwitchDoublyRobust(lambda_=obd.SWITCH_THRESHOLD),
        ]
        evaluation = OffPolicyEvaluation(bandit_feedback=bandit_feedback, ope_estimators=estimators)
        estimates = evaluation.estimate_policy_values(
            action_dist=action_dist, estimated_rewards_by_reg_model=reg_model
        )
        by_key: dict[str, float] = {}
        for estimator in estimators:
            class_name = type(estimator).__name__
            obp_key = class_to_key[class_name]
            if obp_key not in estimates:
                raise KeyError(
                    f"obp result missing {obp_key} for {class_name}: {sorted(estimates)}"
                )
            by_key[obp_to_canonical[obp_key]] = float(np.asarray(estimates[obp_key]).reshape(-1)[0])
        per_position[f"position_{p + 1}"] = {"rows": n_p, "estimates": by_key}
    macro = {
        key: float(np.mean([per_position[f"position_{p + 1}"]["estimates"][key] for p in range(3)]))
        for key in ESTIMATOR_ORDER
    }
    return {"per_position": per_position, "macro_average": macro}


def _obp_version() -> str | None:
    import obp

    value = getattr(obp, "__version__", None)
    return str(value) if value is not None else None


def run_parity() -> dict[str, Any]:
    """Run the full OBD parity check and return the JSON-serialisable artifact."""
    rows = load_eval_rows()
    p_clipped = np.clip(rows["propensity"], obd.CLIP_MIN, 1.0)
    position_idx = rows["position_idx"]
    policies: dict[str, Any] = {}
    max_abs_delta = 0.0
    max_abs_delta_per_estimator = {key: 0.0 for key in ESTIMATOR_ORDER}
    parity_pass = True
    for policy in POLICIES:
        target_prob = obd._target_prob(policy, position_idx, rows["actions"], rows["best_action"])
        weights = target_prob / p_clipped
        probs_table, q_target = _target_table(policy, rows["best_action"], rows["q_hat_table"])
        q_target_rows = q_target[position_idx]
        ours = _causalstream_summary(rows, target_prob, weights, q_target_rows)
        reference = _obp_summary(rows, probs_table, rows["q_hat_table"], p_clipped)
        comparison: dict[str, Any] = {}
        for key in ESTIMATOR_ORDER:
            ours_macro = float(ours["macro_average"][key])
            obp_macro = float(reference["macro_average"][key])
            delta = abs(ours_macro - obp_macro)
            per_position_delta = {
                f"position_{p + 1}": float(
                    abs(
                        ours["per_position"][f"position_{p + 1}"]["estimates"][key]
                        - reference["per_position"][f"position_{p + 1}"]["estimates"][key]
                    )
                )
                for p in range(3)
            }
            max_abs_delta = max(max_abs_delta, delta, *per_position_delta.values())
            max_abs_delta_per_estimator[key] = max(
                max_abs_delta_per_estimator[key], delta, *per_position_delta.values()
            )
            if max(delta, *per_position_delta.values()) > TOLERANCE:
                parity_pass = False
            comparison[key] = {
                "causalstream": ours_macro,
                "obp": obp_macro,
                "abs_delta": delta,
                "per_position_abs_delta": per_position_delta,
            }
        ours_clean = {
            "per_position": ours["per_position"],
            "macro_average": ours["macro_average"],
            "ess_fraction_macro": ours["ess_fraction_macro"],
            "ess_fraction_min": ours["ess_fraction_min"],
            "max_weight": ours["max_weight"],
            "fraction_weight_gt_switch_threshold": ours["fraction_weight_gt_switch_threshold"],
        }
        policies[policy] = {
            "comparison": comparison,
            "causalstream": ours_clean,
            "obp_macro_average": reference["macro_average"],
            "obp_per_position": reference["per_position"],
            "support_violations_below_clip": int(np.sum(rows["propensity"] < obd.CLIP_MIN)),
        }
    artifact: dict[str, Any] = {
        "verification": "obd_reference_parity",
        "protocol": obd.PROTOCOL_ID,
        "note": (
            "Read-only verification on the frozen protocol's evaluation window (days 3-6). "
            "It does not reserve a final-test key, does not write a ledger entry and adds no "
            "new performance claim; the frozen final artifact remains untouched."
        ),
        "command": (
            ".venv/bin/python research/benchmarks/verify_obd_reference_parity.py "
            "--out docs/acceptance/competitive-uplift-20261226/obd_reference_parity.json"
        ),
        "dataset": {
            "behavior_policy": "random/men",
            "behavior_file": str(obd.RANDOM_PATH.relative_to(ROOT)),
            "behavior_sha256": _sha256_file(obd.RANDOM_PATH),
            "rows_total": rows["rows_total"],
            "eval_rows": rows["eval_rows"],
            "eval_impressions": rows["eval_impressions"],
            "clicks_eval": rows["clicks_eval"],
            "observed_ctr_eval": rows["observed_ctr_eval"],
            "train_days": list(obd.TRAIN_DAYS),
            "eval_days": list(obd.EVAL_DAYS),
            "n_actions": obd.N_ACTIONS,
        },
        "estimators": list(ESTIMATOR_ORDER),
        "settings": {
            "clip_min": obd.CLIP_MIN,
            "shrinkage_lambda": obd.SHRINKAGE,
            "switch_tau": obd.SWITCH_THRESHOLD,
            "epsilon": obd.EPSILON,
            "reward_model": "Beta(1,1)-smoothed position-action click rate fit on days 0-2",
            "position_wise": "per-position OPE, macro average over the three positions",
        },
        "versions": {
            "sb_obp": metadata.version("sb-obp"),
            "obp_module_version": _obp_version(),
            "numpy": np.__version__,
        },
        "code_sha256": {
            "research/benchmarks/run_open_bandit.py": _sha256_file(
                ROOT / "research" / "benchmarks" / "run_open_bandit.py"
            ),
            "research/benchmarks/verify_obd_reference_parity.py": _sha256_file(Path(__file__)),
        },
        "policies": policies,
        "tolerance": TOLERANCE,
        "max_abs_delta": float(max_abs_delta),
        "max_abs_delta_per_estimator": max_abs_delta_per_estimator,
        "parity_pass": bool(parity_pass),
    }
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        import obp  # noqa: F401
    except ImportError:
        print(
            "BLOCKED: sb-obp is not installed; install research/requirements-benchmark-extra.txt",
            file=sys.stderr,
        )
        return 2
    try:
        artifact = run_parity()
    except FileNotFoundError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {args.out} parity_pass={artifact['parity_pass']} "
        f"max_abs_delta={artifact['max_abs_delta']:.3e}"
    )
    for policy, entry in artifact["policies"].items():
        print(f"[{policy}]")
        for key in ESTIMATOR_ORDER:
            row = entry["comparison"][key]
            print(
                f"  {key:6s} causalstream={row['causalstream']:.6f} "
                f"obp={row['obp']:.6f} abs_delta={row['abs_delta']:.3e}"
            )
        print(
            f"  ESS fraction macro={entry['causalstream']['ess_fraction_macro']:.4f} "
            f"min={entry['causalstream']['ess_fraction_min']:.4f} "
            f"max_weight={entry['causalstream']['max_weight']:.3f}"
        )
    return 0 if artifact["parity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
