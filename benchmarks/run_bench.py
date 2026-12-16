"""End-to-end GeoCausalEngine benchmark: H3 spillover, PIT leakage ablation, conformal forecast, DML & PyTorch DCN-MMoE."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geo_causal_engine.causal_dml import estimate_dml_cate, uplift_auuc
from geo_causal_engine.forecasting import split_conformal_interval, walk_forward_evaluate
from geo_causal_engine.lakehouse import PointInTimeFeatureStore
from geo_causal_engine.recsys_ranker import (
    TwoStageCausalRanker,
    doubly_robust_policy_value,
    inverse_propensity_score,
    ndcg_at_k,
)
from geo_causal_engine.spatial_grid import build_spillover_matrix, hex_neighbors, latlon_to_hex


def _run_pit_leakage_ablation(rng: np.random.Generator) -> tuple[float, float]:
    """Compares out-of-time generalization when training uses PIT features vs naive future-leaked lookups."""
    store = PointInTimeFeatureStore()
    timestamps = np.arange(1, 201, dtype=float)
    true_demand = 40.0 + 0.3 * timestamps + rng.normal(0.0, 2.0, size=len(timestamps))
    for ts, val in zip(timestamps, true_demand, strict=True):
        store.write("hex_city", float(ts), {"observed_demand": float(val)})

    # Leakage-free training pairs: at query ts, only past lag <= ts - 1 is visible; online leaky lookup reads ts=200.
    pit_feats = np.array(
        [
            store.get_as_of("hex_city", float(ts) - 1.0)["observed_demand"]
            for ts in timestamps[50:150]
        ]
    )
    leaky_online_val = store.get_online("hex_city")["observed_demand"]
    leaky_feats = np.full_like(pit_feats, leaky_online_val)
    targets = true_demand[50:150]

    slope_pit, intercept_pit = np.polyfit(pit_feats, targets, 1)
    test_pit = np.array(
        [store.get_as_of("hex_city", float(ts) - 1.0)["observed_demand"] for ts in timestamps[150:]]
    )
    test_targets = true_demand[150:]
    pit_test_rmse = float(
        np.sqrt(np.mean(((slope_pit * test_pit + intercept_pit) - test_targets) ** 2))
    )

    leaky_pred = float(np.mean(leaky_feats))
    leaky_test_rmse = float(np.sqrt(np.mean((leaky_pred - test_targets) ** 2)))
    return round(pit_test_rmse, 4), round(leaky_test_rmse, 4)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Geospatial H3 / hex spillover
    center = latlon_to_hex(34.0224, -118.2851, resolution=8)
    cells = [center] + hex_neighbors(center, k=1)
    _, w_mat = build_spillover_matrix(cells, k_ring=1)

    # 2. Point-in-Time vs Leaky Feature Store ablation
    pit_rmse, leaky_rmse = _run_pit_leakage_ablation(rng)

    # 3. Walk-forward forecasting + Split Conformal Empirical Coverage
    t = np.arange(90, dtype=float)
    demand = (
        100.0 + 0.5 * t + 14.0 * np.sin(2.0 * np.pi * t / 7.0) + rng.normal(0, 1.5, size=len(t))
    )
    wf = walk_forward_evaluate(demand, min_train=35, horizon=7, step=7)

    calib_preds = rng.normal(100.0, 5.0, size=100)
    calib_actuals = calib_preds + rng.normal(0.0, 2.0, size=100)
    test_preds = rng.normal(100.0, 5.0, size=100)
    test_actuals = test_preds + rng.normal(0.0, 2.0, size=100)
    lo, hi, q_hat = split_conformal_interval(calib_preds, calib_actuals, test_preds, alpha=0.10)
    conformal_cov = float(np.mean((test_actuals >= lo) & (test_actuals <= hi)))

    # 4. Causal DML + refutation tests
    n = 1000
    x = rng.normal(0.0, 1.0, size=(n, 4))
    treat = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.6 * x[:, 0]))).astype(float)
    spill = rng.uniform(0.0, 0.5, size=n)
    y = (
        2.0 * x[:, 0]
        - x[:, 1]
        + 0.8 * spill
        + (2.2 + 1.1 * x[:, 0]) * treat
        + rng.normal(0, 0.4, size=n)
    )
    causal = estimate_dml_cate(x, treat, y, spillover_treatment=spill)
    auuc = uplift_auuc(treat, y, causal.cate)

    # 5. Two-stage retrieval latency over 10k items + DR-OPE
    item_embs = rng.normal(0.0, 1.0, size=(10000, 32))
    item_uplifts = rng.uniform(0.0, 1.0, size=10000)
    true_relevances = np.clip(item_embs @ np.ones(32) * 0.1 + item_uplifts, 0.0, None)
    ranker = TwoStageCausalRanker(item_embs)
    u = np.ones(32) / np.sqrt(32)

    lat_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        ranked = ranker.rank(u, item_uplifts, top_k_retrieve=100, top_n_final=10)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    ranked_ids = [r.item_id for r in ranked]
    ranked_set = set(ranked_ids)
    full_order_rels = [float(true_relevances[i]) for i in ranked_ids] + [
        float(true_relevances[i]) for i in range(len(true_relevances)) if i not in ranked_set
    ]
    retrieval_ndcg = ndcg_at_k(full_order_rels, k=10)
    dr_ope = doubly_robust_policy_value(
        rewards=[1.0, 0.0, 1.0, 0.5],
        propensities=[0.4, 0.5, 0.25, 0.5],
        predicted_rewards=[0.85, 0.12, 0.90, 0.45],
    )

    # 6. Zipfian heavy-tail logging propensity ablation: IPS variance vs Doubly-Robust OPE variance
    zipf_ranks = np.arange(1, 501, dtype=float)
    props = np.clip(0.8 / (zipf_ranks**0.55), 0.03, 0.90)
    true_mu = 1.2 + 0.4 * np.cos(zipf_ranks * 0.1)
    pred_mu = true_mu + rng.normal(0.0, 0.15, size=len(zipf_ranks))
    ips_vals, dr_vals = [], []
    for _ in range(30):
        obs = rng.binomial(1, props).astype(float) * (
            true_mu + rng.normal(0.0, 0.6, size=len(zipf_ranks))
        )
        selected_p = np.where(obs > 0, props, 1.0)
        ips_vals.append(inverse_propensity_score(obs.tolist(), selected_p.tolist(), clip_min=0.03))
        dr_vals.append(
            doubly_robust_policy_value(
                obs.tolist(), selected_p.tolist(), pred_mu.tolist(), clip_min=0.03
            )
        )
    ips_std = float(np.std(ips_vals))
    dr_std = float(np.std(dr_vals))

    print("=== GeoCausalEngine Benchmark Report ===")
    print(f"Spatial Graphon/Hex W   : shape={w_mat.shape} | row_sum={w_mat[0].sum():.2f}")
    print(f"PIT vs Leaky Join RMSE  : PIT_TestRMSE={pit_rmse} vs NaiveLeaky_TestRMSE={leaky_rmse}")
    print(
        f"Walk-Forward Forecast   : SM_RMSE={wf.sm_rmse} (MAPE={wf.sm_mape}) | TSFM_RMSE={wf.tsfm_rmse} (MAPE={wf.tsfm_mape}) | folds={wf.folds}"
    )
    print(f"Split Conformal (90%)   : q_hat={q_hat:.4f} | EmpiricalCoverage={conformal_cov:.2f}")
    print(
        f"Causal DML & Refutation : ATE={causal.ate} (true=2.2) | Placebo={causal.placebo_ate} | RCC={causal.random_common_cause_ate} | RefutedOK={causal.refutation_passed} | AUUC={auuc}"
    )
    print(
        f"Two-Stage Retrieval 10K : P50={np.percentile(lat_ms, 50):.2f}ms | P99={np.percentile(lat_ms, 99):.2f}ms | FullPool_NDCG@10={retrieval_ndcg} | DR_OPE={dr_ope:.4f}"
    )
    print(f"Zipfian OPE Std (30run) : Raw_IPS_Std={ips_std:.4f} vs DoublyRobust_Std={dr_std:.4f}")

    try:
        from geo_causal_engine.neural_ranker import train_and_evaluate_mmoe

        runs = [train_and_evaluate_mmoe(epochs=35, seed=s) for s in (7, 21, 42)]
        mmoe = runs[-1]
        ndcg_mean = float(np.mean([r.ndcg_10 for r in runs]))
        ndcg_std = float(np.std([r.ndcg_10 for r in runs]))
        ece_mean = float(np.mean([r.ece for r in runs]))
        print(
            f"PyTorch DCN-MMoE Ranker : NDCG@10={mmoe.ndcg_10} (3-seed {ndcg_mean:.4f}+/-{ndcg_std:.4f}, Cos {mmoe.baseline_cosine_ndcg_10}) | ECE {mmoe.ece_uncalibrated} -> {mmoe.ece} (mean {ece_mean:.4f}) | AUUC={mmoe.auuc}"
        )
    except ImportError:
        print("PyTorch DCN-MMoE Ranker : skipped (torch not installed)")


if __name__ == "__main__":
    main()
