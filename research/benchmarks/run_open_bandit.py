#!/usr/bin/env python3
"""Real-data OPE benchmark: ZOZOTOWN Open Bandit Dataset (men campaign).

Protocol ``obd-men-offpolicy-v1``
--------------------------------
* Data: ``random/men`` behavior log for 7 days (452,949 rows, 129,920
  impressions, 2,321 clicks) with behavior propensities equal to 1/34 for every
  action at each of 3 positions (34 actions per position). ``bts/men`` (4,077,727
  rows, 27,495 clicks) is used only for a descriptive on-policy reference CTR,
  not as ground truth for our target policies.
* Temporal split: days 0-2 fit the reward model and the empirical target
  policy; days 3-6 are the evaluation window (protected by the ledger).
* Reward model: position-action smoothed click rate from days 0-2 (no context).
  Q(x, a) = Q(position, item) and Q(x, pi_e) = sum_a pi_e(a|position) Q(pos, a).
* Target policies with fully known stochastic propensities:
  1. ``uniform_random``: pi_e(a|pos) = 1/34, a real-data self-check because
     its OPE value equals the observed on-policy mean reward.
  2. ``empirical_greedy_eps``: per position choose the action with the best
     Beta(1,1)-smoothed click rate from days 0-2; pi_e = 0.8 * 1[best] + 0.2/34.
     No unbiased on-policy ground truth exists for this new policy; results are
     OPE estimates with overlap/ESS diagnostics, not causal claims about
     production ZOZOTOWN policies.
* Estimators: IPS, SNIPS, DR, DRos (lambda=10), Switch-DR (threshold 10), DM.
  Propensity clipping: 0.01 lower bound, no upper clipping (reported).
* Uncertainty: cluster bootstrap over impressions (timestamp), resampling whole
  impressions so rows in the same impression stay together; 400 resamples.
  Day-block sensitivity: resample the 4 evaluation days (very coarse, reported).
* Identification caveat: OPE is valid only under the logged behavior policy's
  positivity and unconfoundedness assumptions for these synthetic-style target
  policies. This is not an A/B test and says nothing about production policies.

Usage:
    .venv/bin/python research/benchmarks/run_open_bandit.py --stage validation
    .venv/bin/python research/benchmarks/run_open_bandit.py --stage final
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench import lock, metrics, stats  # noqa: E402
from csbench.experiment import reserve_final_test, write_experiment_artifact  # noqa: E402

DATASET_ID = "open-bandit-dataset-men-v1"
PROTOCOL_ID = "obd-men-offpolicy-v1"
FAMILY = "off_policy_evaluation"
RANDOM_PATH = ROOT / "research" / "cache" / "processed" / "obd_random_men.npz"
BTS_PATH = ROOT / "research" / "cache" / "processed" / "obd_bts_men.npz"
META_PATH = ROOT / "research" / "cache" / "processed" / "open_bandit_meta.json"
CODE_PATHS = [
    "research/benchmarks/run_open_bandit.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
    "src/causal_stream/recsys_ranker.py",
]
N_ACTIONS = 34
EPSILON = 0.2
SHRINKAGE = 10.0
SWITCH_THRESHOLD = 10.0
CLIP_MIN = 0.01
N_BOOTSTRAP = 400
BOOTSTRAP_SEED = 20261224
TRAIN_DAYS = (0, 1, 2)
EVAL_DAYS = (3, 4, 5, 6)


def _fit_target_policy(
    position: np.ndarray, item: np.ndarray, click: np.ndarray, train_mask: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return per-position greedy action and smoothed click-rate table [3, 34]."""
    table = np.zeros((3, N_ACTIONS), dtype=np.float64)
    counts = np.zeros((3, N_ACTIONS), dtype=np.float64)
    best_action = np.zeros(3, dtype=np.int64)
    for p in range(3):
        mask = train_mask & (position == p + 1)
        c = np.bincount(item[mask], weights=click[mask], minlength=N_ACTIONS)
        n = np.bincount(item[mask], minlength=N_ACTIONS).astype(np.float64)
        rates = (c + 1.0) / (n + 2.0)
        table[p] = rates
        counts[p] = n
        best_action[p] = int(np.argmax(rates))
    return best_action, {"smoothed_click_rate": table.tolist(), "train_counts": counts.tolist()}


def _target_prob(policy: str, position_idx: np.ndarray, actions: np.ndarray, best: np.ndarray) -> np.ndarray:
    if policy == "uniform_random":
        return np.full(len(actions), 1.0 / N_ACTIONS, dtype=np.float64)
    if policy == "empirical_greedy_eps":
        best_for_row = best[position_idx]
        base = np.where(actions == best_for_row, 1.0 - EPSILON, 0.0) + EPSILON / N_ACTIONS
        return base.astype(np.float64)
    raise ValueError(f"unknown policy {policy}")


def _estimator_row_stats(
    rewards: np.ndarray,
    weights: np.ndarray,
    q_logged: np.ndarray,
    q_target: np.ndarray,
) -> dict[str, np.ndarray]:
    residual = rewards - q_logged
    shrunk = (SHRINKAGE / (weights * weights + SHRINKAGE)) * weights
    switched = np.where(weights <= SWITCH_THRESHOLD, weights, 0.0)
    return {
        "ips_num": weights * rewards,
        "snips_num": weights * rewards,
        "snips_den": weights,
        "dr": q_target + weights * residual,
        "dros": q_target + shrunk * residual,
        "switch": q_target + switched * residual,
        "dm": q_target,
    }


def _summarize_stats(stats_by_pos: list[dict[str, np.ndarray]], n_rows: list[int]) -> dict[str, Any]:
    """Point estimates per position and macro average."""
    per_position: dict[str, Any] = {}
    macro_keys = ["ips", "snips", "dr", "dros", "switch", "dm"]
    totals = {key: 0.0 for key in macro_keys}
    for p, stat in enumerate(stats_by_pos):
        ips = float(np.mean(stat["ips_num"]))
        snips = float(np.sum(stat["snips_num"]) / max(1e-15, float(np.sum(stat["snips_den"]))))
        dr = float(np.mean(stat["dr"]))
        dros = float(np.mean(stat["dros"]))
        switch = float(np.mean(stat["switch"]))
        dm = float(np.mean(stat["dm"]))
        values = {"ips": ips, "snips": snips, "dr": dr, "dros": dros, "switch": switch, "dm": dm}
        for key, value in values.items():
            totals[key] += value / 3.0
        weights = stat["snips_den"]
        ess = float((np.sum(weights) ** 2) / max(1e-15, float(np.sum(weights * weights))))
        per_position[f"position_{p + 1}"] = {
            "rows": n_rows[p],
            "estimates": values,
            "ess": ess,
            "ess_fraction": ess / max(1, n_rows[p]),
            "max_weight": float(np.max(weights)) if len(weights) else 0.0,
            "min_weight": float(np.min(weights)) if len(weights) else 0.0,
            "fraction_weight_gt_switch_threshold": float(np.mean(weights > SWITCH_THRESHOLD)) if len(weights) else 0.0,
        }
    return {"per_position": per_position, "macro_average": totals}


def _impression_aggregate(
    cluster_idx: np.ndarray, n_clusters: int, values: np.ndarray
) -> np.ndarray:
    return np.bincount(cluster_idx, weights=values, minlength=n_clusters).astype(np.float64)


def _cluster_bootstrap(
    per_pos: list[dict[str, np.ndarray]],
    n_clusters: int,
    n_rows_by_pos: list[int],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Cluster bootstrap over impressions with joint resampling across positions."""
    rng = np.random.default_rng(seed)
    keys = ["ips_num", "snips_num", "snips_den", "dr", "dros", "switch", "dm"]
    values: dict[str, np.ndarray] = {
        key: np.zeros(n_resamples, dtype=np.float64) for key in ["ips", "snips", "dr", "dros", "switch", "dm"]
    }
    chunk = 100
    for start in range(0, n_resamples, chunk):
        stop = min(n_resamples, start + chunk)
        size = stop - start
        idx = rng.integers(0, n_clusters, size=(size, n_clusters))
        # Per position sums over resampled impressions.
        agg: dict[str, list[np.ndarray]] = {key: [] for key in keys}
        rows_drawn: list[np.ndarray] = []
        for p in range(3):
            for key in keys:
                arr = per_pos[p][key]
                # arr[idx] has shape (size, n_clusters) where arr_k has per-impression counts/values
                agg[key].append(arr[idx].sum(axis=1))
            counts = per_pos[p]["row_count"]
            rows_drawn.append(counts[idx].sum(axis=1))
        for key in keys:
            stacked = np.stack(agg[key], axis=0)  # (3, size)
            if key in ("ips_num",):
                values["ips"][start:stop] = (stacked / np.maximum(1.0, np.stack(rows_drawn, axis=0))).mean(axis=0)
            elif key in ("snips_num", "snips_den"):
                continue
            else:
                values[key][start:stop] = (stacked / np.maximum(1.0, np.stack(rows_drawn, axis=0))).mean(axis=0)
        snips_num = np.stack(agg["snips_num"], axis=0) / np.maximum(1.0, np.stack(rows_drawn, axis=0))
        snips_den = np.stack(agg["snips_den"], axis=0) / np.maximum(1.0, np.stack(rows_drawn, axis=0))
        # snips is a ratio: sum over positions of sums / sum over positions of weight sums.
        values["snips"][start:stop] = snips_num.sum(axis=0) / np.maximum(1e-15, snips_den.sum(axis=0))
    out: dict[str, Any] = {}
    for key, arr in values.items():
        low, high = np.percentile(arr, [2.5, 97.5])
        out[key] = {
            "ci_low": float(low),
            "ci_high": float(high),
            "bootstrap_mean": float(np.mean(arr)),
            "seed": seed,
            "resamples": n_resamples,
            "unit": "impression (timestamp) cluster bootstrap, joint across positions, macro average",
        }
    return out


def _prepare_day_relative(ts: np.ndarray, origin: int) -> np.ndarray:
    return ((ts - origin) // 86400).astype(np.int64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    args = parser.parse_args()
    started = time.time()
    random = np.load(RANDOM_PATH)
    bts = np.load(BTS_PATH)
    meta = json.loads(META_PATH.read_text())

    ts = random["timestamp"].astype(np.int64)
    position = random["position"].astype(np.int64)  # 1..3
    item = random["item_id"].astype(np.int64)
    click = random["click"].astype(np.float64)
    propensity = random["propensity_score"].astype(np.float64)
    day_origin = int(ts.min()) // 86400 * 86400
    days = _prepare_day_relative(ts, day_origin)
    if args.stage == "validation":
        # Diagnostic dry run: evaluate on the fitting window itself; not a
        # protected result and not included in final claims.
        train_mask = np.isin(days, list(TRAIN_DAYS))
        eval_mask = train_mask.copy()
        eval_days = list(TRAIN_DAYS)
    else:
        train_mask = np.isin(days, list(TRAIN_DAYS))
        eval_mask = np.isin(days, list(EVAL_DAYS))
        eval_days = list(EVAL_DAYS)

    best_action, policy_table = _fit_target_policy(position, item, click, train_mask)
    position_idx = position[eval_mask] - 1
    actions_eval = item[eval_mask]
    rewards_eval = click[eval_mask]
    prop_eval = propensity[eval_mask]
    timestamps_eval = ts[eval_mask]
    days_eval = days[eval_mask]
    impression_ids = np.unique(timestamps_eval)
    cluster_idx = np.searchsorted(impression_ids, timestamps_eval)
    n_clusters = len(impression_ids)

    # Reward model Q(position, action) from days 0-2 only.
    q_table, q_fit = _fit_target_policy(position, item, click, train_mask)
    # Use Beta-smoothed click-rate table from _fit_target_policy second return.
    q_hat_table = np.asarray(q_fit["smoothed_click_rate"], dtype=np.float64)
    # Note: best_action and q_hat_table come from the same smoothed rates.
    q_logged = q_hat_table[position_idx, actions_eval]
    train_clicks_per_pos = [
        int(click[train_mask & (position == p + 1)].sum()) for p in range(3)
    ]
    train_rows_per_pos = [
        int(np.sum(train_mask & (position == p + 1))) for p in range(3)
    ]

    # Descriptive on-policy reference CTR from the separate BTS log (not ground truth).
    bts_ts = bts["timestamp"].astype(np.int64)
    bts_days = _prepare_day_relative(bts_ts, day_origin)
    bts_eval_mask = np.isin(bts_days, eval_days) if args.stage == "final" else np.isin(bts_days, list(TRAIN_DAYS))
    bts_ctr_by_pos = []
    bts_rows_by_pos = []
    for p in range(3):
        m = bts_eval_mask & (bts["position"].astype(np.int64) == p + 1)
        rows = int(m.sum())
        clicks = int(bts["click"][m].sum())
        bts_ctr_by_pos.append(clicks / rows if rows else 0.0)
        bts_rows_by_pos.append(rows)

    results: dict[str, Any] = {
        "data": {
            "behavior_policy": "random/men",
            "rows_total": int(len(ts)),
            "eval_rows": int(eval_mask.sum()),
            "eval_days": eval_days,
            "eval_impressions": int(n_clusters),
            "behavior_propensity_unique": sorted(float(v) for v in np.unique(propensity)),
            "clicks_eval": int(rewards_eval.sum()),
            "observed_ctr_eval": float(rewards_eval.mean()),
            "actions_per_position": N_ACTIONS,
            "train_days": list(TRAIN_DAYS),
            "reward_model": "Beta(1,1)-smoothed position-action click rate fit on days 0-2 (no context)",
            "reward_model_train_rows": train_rows_per_pos,
            "reward_model_train_clicks": train_clicks_per_pos,
            "support_floor": CLIP_MIN,
            "support_violations": int(np.sum(prop_eval < CLIP_MIN)),
            "bts_on_policy_reference": {
                "policy": "bts/men",
                "eval_days": eval_days,
                "rows_by_position": bts_rows_by_pos,
                "ctr_by_position": bts_ctr_by_pos,
                "macro_ctr": float(np.mean(bts_ctr_by_pos)),
                "note": "Descriptive on-policy CTR of the separate BTS log; not ground truth for the target policies below.",
            },
        },
        "target_policies": {
            "uniform_random": "pi_e(a|pos) = 1/34 for all actions and positions",
            "empirical_greedy_eps": {
                "epsilon": EPSILON,
                "best_action_by_position": {f"position_{p + 1}": int(best_action[p]) for p in range(3)},
                "smoothed_click_rate_table": policy_table["smoothed_click_rate"],
            },
        },
        "policies": {},
        "split_sha256": "",
    }

    # The split payload uses training-only quantities, so the final-test key
    # can be reserved BEFORE any off-policy evaluation runs.
    split_payload = {
        "protocol": PROTOCOL_ID,
        "train_days": list(TRAIN_DAYS),
        "eval_days": list(EVAL_DAYS) if args.stage == "final" else list(TRAIN_DAYS),
        "target_policies": results["target_policies"],
        "best_action_by_position": [int(x) for x in best_action.tolist()],
    }
    split_sha = lock.canonical_sha256(split_payload)
    results["split_sha256"] = split_sha

    random_sha = lock.sha256_file(RANDOM_PATH)
    bts_sha = lock.sha256_file(BTS_PATH)
    dataset_sha = lock.canonical_sha256(
        {"random_men_sha256": random_sha, "bts_men_sha256": bts_sha}
    )
    key = lock.EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=dataset_sha,
        protocol_id=PROTOCOL_ID,
        split_sha256=split_sha,
        benchmark_family=FAMILY,
    )
    experiment_id = f"open-bandit-men-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "campaign": "men",
            "behavior_file": str(RANDOM_PATH.relative_to(ROOT)),
            "behavior_sha256": random_sha,
            "target_reference_file": str(BTS_PATH.relative_to(ROOT)),
            "target_reference_sha256": bts_sha,
            "license": "Open Bandit Dataset (ZOZOTOWN): CC BY 4.0 per paper; cite Saito et al. 2020",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "train_days": list(TRAIN_DAYS),
            "eval_days": list(EVAL_DAYS),
            "target_policies": ["uniform_random", "empirical_greedy_eps"],
            "estimators": ["IPS", "SNIPS", "DR", "DRos", "Switch-DR", "DM"],
            "clip_min": CLIP_MIN,
            "shrinkage": SHRINKAGE,
            "switch_threshold": SWITCH_THRESHOLD,
            "bootstrap": {"n_resamples": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED, "cluster": "impression timestamp"},
        },
        split={"sha256": split_sha, "train_days": list(TRAIN_DAYS), "eval_days": list(EVAL_DAYS)},
        config={
            "epsilon": EPSILON,
            "n_actions": N_ACTIONS,
            "reward_model": "Beta(1,1) smoothed position-action click rate",
            "stage": args.stage,
        },
        seeds=[BOOTSTRAP_SEED],
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={"run": f".venv/bin/python research/benchmarks/run_open_bandit.py --stage {args.stage}"},
        notes=[
            "Validation stage is a dry run on the fitting window and does not consume the final-test lock.",
            "Final test is consumed once through research/manifests/final_test_ledger.json.",
        ],
    )
    reservation = (
        reserve_final_test(root=ROOT, experiment_id=experiment_id, key=key, manifest=manifest)
        if args.stage == "final"
        else None
    )

    for policy in ("uniform_random", "empirical_greedy_eps"):
        target_prob = _target_prob(policy, position_idx, actions_eval, best_action)
        # Clip behavior propensities at CLIP_MIN (no upper clipping).
        p_clipped = np.clip(prop_eval, CLIP_MIN, 1.0)
        weights = target_prob / p_clipped
        q_target_table = np.zeros((3, N_ACTIONS), dtype=np.float64)
        for p in range(3):
            if policy == "uniform_random":
                probs = np.full(N_ACTIONS, 1.0 / N_ACTIONS)
            else:
                probs = np.full(N_ACTIONS, EPSILON / N_ACTIONS)
                probs[int(best_action[p])] += 1.0 - EPSILON
            q_target_table[p] = probs * q_hat_table[p]
        q_target = q_target_table[:, :].sum(axis=1)  # sum over actions per position
        q_target_rows = q_target[position_idx]
        stats_by_pos: list[dict[str, np.ndarray]] = []
        n_rows: list[int] = []
        per_pos_impression: list[dict[str, np.ndarray]] = []
        for p in range(3):
            m = position_idx == p
            n_rows.append(int(m.sum()))
            row_stats = _estimator_row_stats(
                rewards_eval[m], weights[m], q_logged[m], q_target_rows[m]
            )
            stats_by_pos.append(row_stats)
            cidx = cluster_idx[m]
            per_pos_impression.append(
                {
                    **{
                        key: _impression_aggregate(cidx, n_clusters, value)
                        for key, value in row_stats.items()
                    },
                    "row_count": np.bincount(cidx, minlength=n_clusters).astype(np.float64),
                }
            )
        summary = _summarize_stats(stats_by_pos, n_rows)
        boot = _cluster_bootstrap(
            per_pos_impression, n_clusters, n_rows, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
        )
        # Per-position point + CI are reported; macro CI uses the joint bootstrap.
        day_block_ci: dict[str, Any] = {}
        for key in ("ips", "snips", "dr", "dros", "switch", "dm"):
            day_values = []
            for d in eval_days:
                dm = days_eval == d
                if not np.any(dm):
                    continue
                vals = []
                for p in range(3):
                    sel = dm & (position_idx == p)
                    if not np.any(sel):
                        continue
                    st = _estimator_row_stats(
                        rewards_eval[sel], weights[sel], q_logged[sel], q_target_rows[sel]
                    )
                    if key == "ips":
                        vals.append(float(np.mean(st["ips_num"])))
                    elif key == "snips":
                        vals.append(float(np.sum(st["snips_num"]) / max(1e-15, np.sum(st["snips_den"]))))
                    else:
                        vals.append(float(np.mean(st[key])))
                day_values.append(float(np.mean(vals)))
            if day_values:
                day_block_ci[key] = {
                    "per_day_macro": day_values,
                    "min": float(min(day_values)),
                    "max": float(max(day_values)),
                    "days": len(day_values),
                }
        # Overlap diagnostics.
        for p_name, entry in summary["per_position"].items():
            p = int(p_name.split("_")[1]) - 1
            m = position_idx == p
            entry["support_violations"] = int(np.sum(prop_eval[m] < CLIP_MIN))
            entry["target_probability_min"] = float(np.min(target_prob[m]))
            entry["target_probability_max"] = float(np.max(target_prob[m]))
            entry["behavior_probability_min"] = float(np.min(prop_eval[m]))
            entry["behavior_probability_max"] = float(np.max(prop_eval[m]))
        results["policies"][policy] = {
            "point_estimates": summary,
            "cluster_bootstrap_95ci_macro": boot,
            "day_block_sensitivity": day_block_ci,
            "ess_fraction_macro": float(np.mean([e["ess_fraction"] for e in summary["per_position"].values()])),
            "max_weight_macro": float(np.max([e["max_weight"] for e in summary["per_position"].values()])),
        }
        # Real-data self-check for the uniform target policy.
        if policy == "uniform_random":
            on_policy_macro = float(
                np.mean(
                    [
                        float(np.mean(rewards_eval[position_idx == p]))
                        for p in range(3)
                    ]
                )
            )
            results["policies"][policy]["on_policy_macro_ctr"] = on_policy_macro
            results["policies"][policy]["estimate_minus_on_policy"] = {
                key: float(summary["macro_average"][key] - on_policy_macro)
                for key in ("ips", "snips", "dr", "dros", "switch")
            }

    artifact_result = {
        "status": "REAL_DATA",
        "dataset_id": DATASET_ID,
        "protocol_id": PROTOCOL_ID,
        "benchmark_family": FAMILY,
        "dataset_files": {
            "random_men": str(RANDOM_PATH.relative_to(ROOT)),
            "random_men_sha256": random_sha,
            "bts_men": str(BTS_PATH.relative_to(ROOT)),
            "bts_men_sha256": bts_sha,
        },
        "dataset_sha256": dataset_sha,
        "seeds": [BOOTSTRAP_SEED],
        "results": results,
        "limitations": [
            "Target policies are research policies with known stochastic propensities; they are not claims about production ZOZOTOWN policies.",
            "The reward model is a context-free position-action smoothed click rate; contextual DR/DRos was not evaluated.",
            "Only the men campaign is used; results do not generalize to the all or women campaigns.",
            "The BTS on-policy CTR is descriptive and is not ground truth for the empirical target policy.",
            "Impression-cluster and day-block intervals rely on exchangeability of clusters; 4 evaluation days are a very coarse temporal check.",
            "OPE validity requires positivity and unconfoundedness for the behavior log; diagnostics are reported but cannot prove those assumptions.",
            "Open Bandit Dataset terms (CC BY 4.0 per the paper; cite Saito et al. 2020) apply.",
        ],
        "runtime_s": round(time.time() - started, 1),
    }
    artifact = write_experiment_artifact(
        root=ROOT,
        experiment_id=experiment_id,
        manifest=manifest,
        result=artifact_result,
        final_test=args.stage == "final",
        key=key,
        reservation=reservation,
    )
    print(json.dumps(artifact, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
