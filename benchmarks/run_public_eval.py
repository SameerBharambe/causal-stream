"""Public NYC TLC Yellow Taxi spatiotemporal evaluation for CausalStream."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_stream.forecasting import split_conformal_interval, walk_forward_evaluate
from causal_stream.lakehouse import PointInTimeFeatureStore
from causal_stream.native_ring import NativeEvent, NativeSpscQueueBridge
from causal_stream.recsys_ranker import expected_calibration_error, ndcg_at_k

NYC_TLC_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"


def run_nyc_taxi_eval(max_rows: int = 30000) -> dict[str, object]:
    """Runs Point-in-Time leakage check, conformal forecast, MMoE ranking & C++20 ingestion on NYC TLC."""
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from causal_stream.neural_ranker import TwoTowerMMoERanker

    df = pd.read_parquet(
        NYC_TLC_URL,
        columns=[
            "tpep_pickup_datetime",
            "PULocationID",
            "DOLocationID",
            "trip_distance",
            "passenger_count",
            "fare_amount",
            "tip_amount",
            "total_amount",
        ],
    )
    df = df.dropna().copy()
    df = df[
        (df["tpep_pickup_datetime"] >= "2024-01-01")
        & (df["tpep_pickup_datetime"] < "2024-01-05")
        & (df["fare_amount"] > 2.0)
        & (df["fare_amount"] < 150.0)
        & (df["trip_distance"] > 0.1)
    ]
    df = df.sort_values("tpep_pickup_datetime").iloc[:max_rows].reset_index(drop=True)

    # 1. C++20 / Native Queue Ingestion over real NYC trip records
    bridge = NativeSpscQueueBridge()
    ingested = 0
    for row in df.iloc[:2000].itertuples(index=False):
        ts_ns = int(row.tpep_pickup_datetime.value)
        ev = NativeEvent(
            cell_id=int(row.PULocationID),
            timestamp_ns=ts_ns,
            signal_score=float(row.trip_distance),
            uplift_weight=float(row.tip_amount),
        )
        if bridge.try_push(ev):
            bridge.try_pop()
            ingested += 1
    bridge.close()

    # 2. Point-in-Time vs Naive Future-Leaked Join on chronological hourly zone fare series
    df["hour_idx"] = (
        (df["tpep_pickup_datetime"] - df["tpep_pickup_datetime"].iloc[0]).dt.total_seconds() // 900
    ).astype(int)
    bucket = (
        df.groupby("hour_idx", as_index=False)
        .agg(mean_fare=("fare_amount", "mean"), trips=("fare_amount", "count"))
        .sort_values("hour_idx")
    )
    fares = bucket["mean_fare"].to_numpy(dtype=np.float64)
    times = bucket["hour_idx"].to_numpy(dtype=np.float64)

    store = PointInTimeFeatureStore()
    for t, f_val in zip(times, fares, strict=True):
        store.write("nyc_global", float(t), {"mean_fare": float(f_val)})

    split = max(10, int(0.7 * len(fares)))
    pit_train_x = np.array(
        [store.get_as_of("nyc_global", float(times[i - 1]))["mean_fare"] for i in range(1, split)]
    )
    pit_train_y = fares[1:split]
    slope, intercept = np.polyfit(pit_train_x, pit_train_y, 1)

    pit_test_x = np.array(
        [
            store.get_as_of("nyc_global", float(times[i - 1]))["mean_fare"]
            for i in range(split, len(fares))
        ]
    )
    test_y = fares[split:]
    pit_rmse = round(float(np.sqrt(np.mean(((slope * pit_test_x + intercept) - test_y) ** 2))), 4)

    # Naive leaky baseline ignores temporal ordering and predicts from the final online state snapshot.
    leaky_val = store.get_online("nyc_global")["mean_fare"]
    leaky_rmse = round(float(np.sqrt(np.mean((leaky_val - test_y) ** 2))), 4)

    # 3. Walk-Forward Forecasting + Split Conformal Coverage on chronological trip buckets
    wf = walk_forward_evaluate(fares, min_train=max(12, len(fares) // 2), horizon=4, step=2)
    mid = len(fares) // 2
    calib_preds = fares[mid - 1 : -2]
    calib_true = fares[mid:-1]
    if len(calib_preds) > 8:
        test_n = max(4, len(calib_preds) // 3)
        lo, hi, q_hat = split_conformal_interval(
            calib_preds[:-test_n],
            calib_true[:-test_n],
            calib_preds[-test_n:],
            alpha=0.10,
        )
        cov = round(float(np.mean((calib_true[-test_n:] >= lo) & (calib_true[-test_n:] <= hi))), 4)
    else:
        q_hat, cov = 0.0, 1.0

    # 4. PyTorch DCNv2-MMoE + Guo Temperature Scaling on real NYC high-tip ranking
    torch.manual_seed(42)
    feats = np.stack(
        [
            df["trip_distance"].to_numpy(dtype=np.float32) / 10.0,
            df["fare_amount"].to_numpy(dtype=np.float32) / 30.0,
            df["passenger_count"].to_numpy(dtype=np.float32) / 4.0,
            df["PULocationID"].to_numpy(dtype=np.float32) / 265.0,
            df["DOLocationID"].to_numpy(dtype=np.float32) / 265.0,
            np.sin(
                df["tpep_pickup_datetime"].dt.hour.to_numpy(dtype=np.float32) / 24.0 * 2 * np.pi
            ),
        ],
        axis=1,
    )
    # Pad to 16-dim dual features cleanly to exercise TwoTowerMMoERanker without modifying src/
    pad = np.zeros((len(feats), 10), dtype=np.float32)
    x_full = np.concatenate([feats, pad], axis=1)
    y_tip = (df["tip_amount"].to_numpy(dtype=np.float32) > 2.5).astype(np.float32)

    n_train = int(0.7 * len(x_full))
    n_val = int(0.85 * len(x_full))
    u_tr = torch.from_numpy(x_full[:n_train])
    u_va = torch.from_numpy(x_full[n_train:n_val])
    u_te = torch.from_numpy(x_full[n_val:])
    y_tr = torch.from_numpy(y_tip[:n_train])
    y_va = torch.from_numpy(y_tip[n_train:n_val])
    y_te = y_tip[n_val:]

    model = TwoTowerMMoERanker(feat_dim=16, emb_dim=16, n_experts=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(18):
        perm = torch.randperm(n_train)
        for s in range(0, min(n_train, 8192), 512):
            idx = perm[s : s + 512]
            ctr_l, up_l, _ = model(u_tr[idx], u_tr[idx])
            loss = F.binary_cross_entropy_with_logits(ctr_l, y_tr[idx]) + 0.1 * F.mse_loss(
                up_l, y_tr[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        va_logits, _, _ = model(u_va, u_va)
        te_logits, _, _ = model(u_te, u_te)
    raw_probs = torch.sigmoid(te_logits).numpy()
    ece_before = round(expected_calibration_error(raw_probs.tolist(), y_te.tolist()), 4)

    log_t = nn.Parameter(torch.zeros(1))
    opt_t = torch.optim.LBFGS([log_t], lr=0.2, max_iter=30)

    def _closure() -> torch.Tensor:
        opt_t.zero_grad()
        loss_t = F.binary_cross_entropy_with_logits(va_logits / torch.exp(log_t), y_va)
        loss_t.backward()
        return loss_t

    opt_t.step(_closure)
    with torch.no_grad():
        cal_probs = torch.sigmoid(te_logits / torch.exp(log_t)).numpy()
    ece_after = round(expected_calibration_error(cal_probs.tolist(), y_te.tolist()), 4)

    # Compare NDCG@10 on held-out slice vs fare-only heuristic baseline
    order_mmoe = np.argsort(-cal_probs)
    order_base = np.argsort(-df["fare_amount"].to_numpy()[n_val:])
    ndcg_mmoe = round(ndcg_at_k(y_te[order_mmoe].tolist(), k=10), 4)
    ndcg_base = round(ndcg_at_k(y_te[order_base].tolist(), k=10), 4)

    return {
        "dataset": "NYC TLC Yellow Taxi 2024-01",
        "rows_evaluated": int(len(df)),
        "time_buckets": int(len(fares)),
        "ingested_events": ingested,
        "pit_next_bucket_rmse": pit_rmse,
        "leaky_future_rmse": leaky_rmse,
        "walk_forward_sm_rmse": wf.sm_rmse,
        "conformal_q_hat": round(float(q_hat), 4),
        "conformal_coverage_90pct": cov,
        "mmoe_ndcg_10": ndcg_mmoe,
        "fare_baseline_ndcg_10": ndcg_base,
        "ece_before": ece_before,
        "ece_after_temp_scaling": ece_after,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rows", type=int, default=30000)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    res = run_nyc_taxi_eval(max_rows=args.max_rows)
    print(json.dumps(res, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
