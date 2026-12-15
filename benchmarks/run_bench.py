"""End-to-end GeoCausalEngine benchmark: H3 spillover, walk-forward forecast, DML & RecSys."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geo_causal_engine.causal_dml import estimate_dml_cate, uplift_auuc
from geo_causal_engine.forecasting import walk_forward_evaluate
from geo_causal_engine.recsys_ranker import (
    TwoStageCausalRanker,
    expected_calibration_error,
    inverse_propensity_score,
    ndcg_at_k,
)
from geo_causal_engine.spatial_grid import build_spillover_matrix, hex_neighbors, latlon_to_hex


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Geospatial H3 / hex spillover
    center = latlon_to_hex(34.0224, -118.2851, resolution=8)
    cells = [center] + hex_neighbors(center, k=1)
    _, w_mat = build_spillover_matrix(cells, k_ring=1)

    # 2. Walk-forward forecasting comparison
    t = np.arange(90, dtype=float)
    demand = (
        100.0 + 0.5 * t + 14.0 * np.sin(2.0 * np.pi * t / 7.0) + rng.normal(0, 1.5, size=len(t))
    )
    wf = walk_forward_evaluate(demand, min_train=35, horizon=7, step=7)

    # 3. Causal DML + refutation tests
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

    # 4. Two-stage RecSys latency & ranking metrics over 10k items
    item_embs = rng.normal(0.0, 1.0, size=(10000, 32))
    item_uplifts = rng.uniform(0.0, 1.0, size=10000)
    ranker = TwoStageCausalRanker(item_embs)
    u = rng.normal(0.0, 1.0, size=32)

    lat_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        ranked = ranker.rank(u, item_uplifts, top_k_retrieve=100, top_n_final=10)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    ndcg = ndcg_at_k([r.combined_score for r in ranked], k=10)
    ece = expected_calibration_error([0.85, 0.78, 0.22, 0.12], [1, 1, 0, 0])
    ips = inverse_propensity_score([1.0, 0.0, 1.0, 1.0], [0.4, 0.5, 0.25, 0.5])

    print("=== GeoCausalEngine Benchmark Report ===")
    print(f"Spatial Graphon/Hex W   : shape={w_mat.shape} | row_sum={w_mat[0].sum():.2f}")
    print(
        f"Walk-Forward Forecast   : SM_RMSE={wf.sm_rmse} (MAPE={wf.sm_mape}) | TSFM_RMSE={wf.tsfm_rmse} (MAPE={wf.tsfm_mape}) | folds={wf.folds}"
    )
    print(
        f"Causal DML & Refutation : ATE={causal.ate} (true=2.2) | Placebo={causal.placebo_ate} | RCC={causal.random_common_cause_ate} | RefutedOK={causal.refutation_passed} | AUUC={auuc}"
    )
    print(
        f"Two-Stage RecSys (10K)  : P50={np.percentile(lat_ms, 50):.2f}ms | P99={np.percentile(lat_ms, 99):.2f}ms | NDCG@10={ndcg} | ECE={ece} | IPS={ips}"
    )


if __name__ == "__main__":
    main()
