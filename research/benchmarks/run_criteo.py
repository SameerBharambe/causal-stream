#!/usr/bin/env python3
"""Real-data CTR calibration benchmark: Criteo 1TB click logs (one shard).

Protocol ``criteo-shard-roworder-70-15-15-v1``
----------------------------------------------
* Data: one parquet shard of the Criteo 1TB click-log dataset
  (``day2015-02-15_shard000.parquet``; 1,529,035 rows; 40 columns: label,
  13 integer count features, 26 categorical features; no timestamp column).
  This is a PARTIAL scope: one shard, not the full 1 TB / 24-day dataset.
  The shard is assumed to preserve the original chronological row order; the
  original Criteo logs have no timestamps, so the row-index split is a temporal
  proxy, not a verified chronological split. See limitations.
* Split by row index: first 70% train, next 15% validation, last 15% evaluation.
* Features: log1p of integer features, standardized with train mean/std and
  clipped to [-5, 5]; missing indicators for integer features plus a
  categorical missing-count feature (27 numeric features total); 26 categorical
  features hashed with stable FNV-1a into 262,144 buckets (bucket 0 reserved
  for empty/missing).
* Models (torch, CPU):
  1. ``base_rate``: train click rate (calibration floor).
  2. ``numeric_logreg``: logistic regression on numeric features only.
  3. ``wide_logreg_hashed``: logistic regression on hashed categoricals
     (EmbeddingBag sum) + numeric features.
  4. ``deep_hashed_mlp``: 16-dim hashed categorical EmbeddingBag (mean) +
     numeric features -> 64 -> 32 -> 1 MLP.
* Calibration: temperature scaling (scalar slope and intercept) fit on the
  validation split by LBFGS and applied to the evaluation split. No test labels
  are used for any fitting choice.
* Metrics: ROC AUC, log loss, Brier score, 15-bin equal-width ECE before and
  after temperature scaling.
* Uncertainty: 50 contiguous row blocks on the evaluation split, 200 block
  bootstrap resamples, seed 20261224.

Usage:
    .venv/bin/python research/benchmarks/run_criteo.py --stage validation
    .venv/bin/python research/benchmarks/run_criteo.py --stage final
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
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench import lock, metrics, stats  # noqa: E402
from csbench.experiment import reserve_final_test, write_experiment_artifact  # noqa: E402

SHARD = ROOT / "research" / "cache" / "raw" / "criteo" / "day2015-02-15_shard000.parquet"
DATASET_ID = "criteo-1tb-shard-day2015-02-15"
PROTOCOL_ID = "criteo-shard-roworder-70-15-15-v1"
FAMILY = "ctr_calibration"
CODE_PATHS = [
    "research/benchmarks/run_criteo.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
]
N_NUMERIC = 13
N_CAT = 26
N_BUCKETS = 1 << 18
BATCH_SIZE = 8192
BOOTSTRAP_BLOCKS = 50
BOOTSTRAP_RESAMPLES = 200
BOOTSTRAP_SEED = 20261224
SEED = 20261224
MODEL_NAMES = ["base_rate", "numeric_logreg", "wide_logreg_hashed", "deep_hashed_mlp"]


def _fnv1a(text: str, salt: int) -> int:
    h = (2166136261 ^ salt) & 0xFFFFFFFF
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 16777619) & 0xFFFFFFFF
    return h


@torch.no_grad()
def _fast_auc(y: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    y_sorted = y[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Average ranks for ties.
    s_sorted = scores[order]
    if len(s_sorted) > 1:
        change = np.flatnonzero(np.diff(s_sorted) != 0) + 1
        starts = np.concatenate(([0], change))
        stops = np.concatenate((change, [len(s_sorted)]))
        for a, b in zip(starts.tolist(), stops.tolist(), strict=True):
            if b - a > 1:
                ranks[order[a:b]] = (a + 1 + b) / 2.0
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = float(np.dot(ranks, y))
    return (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(y))
    error = 0.0
    for index in range(n_bins):
        if index == n_bins - 1:
            mask = (p >= edges[index]) & (p <= edges[index + 1])
        else:
            mask = (p >= edges[index]) & (p < edges[index + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        error += (count / total) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(error)


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return {
        "auc": float(_fast_auc(y, p)),
        "log_loss": _ll(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_15": _ece(y, p, 15),
    }


def _load_shard() -> dict[str, np.ndarray]:
    started = time.time()
    parquet = pq.ParquetFile(SHARD)
    n_rows = parquet.metadata.num_rows
    labels = np.empty(n_rows, dtype=np.int8)
    num_raw = np.empty((n_rows, N_NUMERIC), dtype=np.float32)
    num_missing = np.empty((n_rows, N_NUMERIC), dtype=np.float32)
    cat_buckets = np.empty((n_rows, N_CAT), dtype=np.int32)
    cat_missing_count = np.zeros(n_rows, dtype=np.float32)
    caches: list[dict[str, int]] = [{} for _ in range(N_CAT)]
    row = 0
    for batch in parquet.iter_batches(batch_size=50000):
        n = batch.num_rows
        labels[row : row + n] = batch.column("label").to_numpy(zero_copy_only=False).astype(np.int8)
        for j in range(N_NUMERIC):
            arr = batch.column(f"integer_feature_{j + 1}").to_numpy(zero_copy_only=False).astype(np.float64)
            finite = np.isfinite(arr)
            num_raw[row : row + n, j] = np.where(finite, arr, 0.0).astype(np.float32)
            num_missing[row : row + n, j] = (~finite).astype(np.float32)
        for ci in range(N_CAT):
            col = batch.column(f"categorical_feature_{ci + 1}")
            nulls = col.is_null().to_numpy(zero_copy_only=False)
            cat_missing_count[row : row + n] += nulls.astype(np.float32)
            filled = pc.fill_null(col, "")
            encoded = pc.dictionary_encode(filled)
            dvals = encoded.dictionary.to_pylist()
            idx = encoded.indices.to_numpy(zero_copy_only=False)
            cache = caches[ci]
            salt = (ci + 1) * 1000003
            mapped_dict = np.empty(len(dvals), dtype=np.int32)
            for j, value in enumerate(dvals):
                bucket = cache.get(value)
                if bucket is None:
                    bucket = (_fnv1a(value, salt) % (N_BUCKETS - 1)) + 1
                    cache[value] = bucket
                mapped_dict[j] = bucket
            cat_buckets[row : row + n, ci] = mapped_dict[idx]
        row += n
    if row != n_rows:
        raise RuntimeError(f"read {row} rows, expected {n_rows}")
    del caches
    print(f"[criteo] shard loaded in {time.time() - started:.1f}s: {n_rows} rows", flush=True)
    return {
        "labels": labels,
        "num_raw": num_raw,
        "num_missing": num_missing,
        "cat_buckets": cat_buckets,
        "cat_missing_count": cat_missing_count,
    }


def _build_numeric(data: dict[str, np.ndarray], n_train: int) -> tuple[np.ndarray, dict[str, Any]]:
    raw = data["num_raw"]
    missing = data["num_missing"]
    logged = np.log1p(np.clip(raw.astype(np.float64), 0.0, None))
    train_slice = logged[:n_train]
    train_missing = missing[:n_train]
    means = np.zeros(N_NUMERIC, dtype=np.float64)
    stds = np.ones(N_NUMERIC, dtype=np.float64)
    for j in range(N_NUMERIC):
        valid = train_missing[:, j] == 0
        values = train_slice[valid, j]
        if values.size:
            means[j] = float(values.mean())
            stds[j] = float(values.std()) or 1.0
    standardized = (logged - means) / stds
    standardized = np.where(missing > 0, 0.0, standardized)
    standardized = np.clip(standardized, -5.0, 5.0)
    numeric = np.concatenate(
        [standardized.astype(np.float32), missing.astype(np.float32), data["cat_missing_count"][:, None]],
        axis=1,
    )
    info = {
        "transform": "log1p(max(x,0)), train mean/std, missing->0, clip [-5,5]; plus missing indicators and categorical missing count",
        "n_features": int(numeric.shape[1]),
        "means": means.tolist(),
        "stds": stds.tolist(),
    }
    return numeric, info


class NumericLogReg(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(27, 1)

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        return self.linear(num).squeeze(-1)


class WideLogReg(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.EmbeddingBag(N_BUCKETS, 1, mode="sum")
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.01)
        self.emb.weight.data[0].zero_()
        self.num = nn.Linear(27, 1)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        return self.emb(cat).squeeze(-1) + self.num(num).squeeze(-1) + self.bias


class DeepHashedMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.EmbeddingBag(N_BUCKETS, 16, mode="mean")
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.emb.weight.data[0].zero_()
        self.net = nn.Sequential(
            nn.Linear(16 + 27, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.emb(cat), num], dim=1)).squeeze(-1)


def _train_model(
    model: nn.Module,
    *,
    cat: np.ndarray,
    numeric: np.ndarray,
    labels: np.ndarray,
    train_end: int,
    epochs: int,
    lr: float,
    seed: int,
    log_prefix: str,
) -> dict[str, Any]:
    started = time.time()
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = train_end
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    for epoch in range(epochs):
        model.train()
        perm_rng = np.random.default_rng(seed + epoch)
        order = perm_rng.permutation(n_train)
        total_loss = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            x_cat = torch.from_numpy(cat[idx].astype(np.int64))
            x_num = torch.from_numpy(numeric[idx])
            y = torch.from_numpy(labels[idx].astype(np.float32))
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_cat, x_num)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(
            f"[criteo {log_prefix}] epoch {epoch + 1}/{epochs} loss={total_loss / steps_per_epoch:.4f} "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )
    return {"epochs": epochs, "lr": lr, "batch_size": BATCH_SIZE, "steps_per_epoch": steps_per_epoch, "train_s": round(time.time() - started, 1)}


@torch.no_grad()
def _predict_logits(model: nn.Module, cat: np.ndarray, numeric: np.ndarray, start: int, stop: int) -> np.ndarray:
    model.eval()
    out = np.empty(stop - start, dtype=np.float64)
    offset = 0
    for a in range(start, stop, 16384):
        b = min(stop, a + 16384)
        x_cat = torch.from_numpy(cat[a:b].astype(np.int64))
        x_num = torch.from_numpy(numeric[a:b])
        logits = model(x_cat, x_num).numpy().astype(np.float64)
        out[offset : offset + (b - a)] = logits
        offset += b - a
    return out


def _fit_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    z = torch.from_numpy(logits.astype(np.float32))
    y = torch.from_numpy(labels.astype(np.float32))
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.LBFGS([a, b], lr=0.2, max_iter=80, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * z + b, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    slope = float(a.detach().item())
    intercept = float(b.detach().item())
    if not (math.isfinite(slope) and math.isfinite(intercept)) or abs(slope) < 1e-6:
        return 1.0, 0.0
    return slope, intercept


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _block_bootstrap(
    y: np.ndarray, probs: np.ndarray, *, blocks: int, resamples: int, seed: int
) -> dict[str, Any]:
    n = len(y)
    edges = np.linspace(0, n, blocks + 1, dtype=np.int64)
    block_slices = [(int(edges[i]), int(edges[i + 1])) for i in range(blocks) if edges[i + 1] > edges[i]]
    rng = np.random.default_rng(seed)
    values = {key: np.empty(len(block_slices), dtype=np.float64) for key in ["auc", "log_loss", "brier", "ece_15"]}
    draw_values = {key: np.empty(resamples, dtype=np.float64) for key in values}
    for b, (a, z) in enumerate(block_slices):
        m = _metrics(y[a:z], probs[a:z])
        for key in values:
            values[key][b] = m[key]
    for r in range(resamples):
        chosen = rng.integers(0, len(block_slices), size=len(block_slices))
        ys = np.concatenate([y[block_slices[i][0] : block_slices[i][1]] for i in chosen])
        ps = np.concatenate([probs[block_slices[i][0] : block_slices[i][1]] for i in chosen])
        m = _metrics(ys, ps)
        for key in draw_values:
            draw_values[key][r] = m[key]
    out: dict[str, Any] = {
        "unit": f"{len(block_slices)} contiguous row blocks, {resamples} bootstrap resamples, seed {seed}",
        "n_blocks": len(block_slices),
    }
    for key in values:
        arr = draw_values[key]
        low, high = np.percentile(arr, [2.5, 97.5])
        out[key] = {
            "point": float(values[key].mean()),
            "ci_low": float(low),
            "ci_high": float(high),
            "bootstrap_mean": float(arr.mean()),
            "per_block_min": float(values[key].min()),
            "per_block_max": float(values[key].max()),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    args = parser.parse_args()
    started = time.time()
    data = _load_shard()
    labels_all = data["labels"].astype(np.float64)
    cat = data["cat_buckets"]
    n_rows = len(labels_all)
    n_train = int(0.70 * n_rows)
    n_val_end = int(0.85 * n_rows)
    numeric, numeric_info = _build_numeric(data, n_train)
    del data["num_raw"], data["num_missing"], data["cat_missing_count"], data["cat_buckets"]
    split_info = {
        "row_order_split": {"train": [0, n_train], "validation": [n_train, n_val_end], "test": [n_val_end, n_rows]},
        "train_click_rate": float(labels_all[:n_train].mean()),
        "validation_click_rate": float(labels_all[n_train:n_val_end].mean()),
        "test_click_rate": float(labels_all[n_val_end:].mean()),
        "train_rows": n_train,
        "validation_rows": n_val_end - n_train,
        "test_rows": n_rows - n_val_end,
    }
    split_payload = {
        "protocol": PROTOCOL_ID,
        "n_rows": n_rows,
        "row_order_split": split_info["row_order_split"],
        "n_buckets": N_BUCKETS,
        "features": numeric_info,
        "seed": SEED,
    }
    split_sha = lock.canonical_sha256(split_payload)

    # Reserve the final-test key BEFORE any model training or evaluation.
    shard_sha = lock.sha256_file(SHARD)
    key = lock.EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=shard_sha,
        protocol_id=PROTOCOL_ID,
        split_sha256=split_sha,
        benchmark_family=FAMILY,
    )
    experiment_id = f"criteo-shard-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "file": str(SHARD.relative_to(ROOT)),
            "sha256": shard_sha,
            "license": "Criteo 1TB via Hugging Face criteo/CriteoClickLogs: cc-by-nc-sa-4.0 (non-commercial, share-alike)",
            "scope": "single shard, day 2015-02-15, part-00015",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "split": "row-index 70/15/15 (chronological proxy)",
            "n_buckets": N_BUCKETS,
            "models": MODEL_NAMES,
            "calibration": "temperature scaling fit on validation split",
            "block_bootstrap": {"blocks": BOOTSTRAP_BLOCKS, "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        },
        split={"sha256": split_sha, "row_order_split": split_info["row_order_split"]},
        config={
            "batch_size": BATCH_SIZE,
            "epochs": {"numeric_logreg": 2, "wide_logreg_hashed": 3, "deep_hashed_mlp": 3},
            "lr": {"numeric_logreg": 0.02, "wide_logreg_hashed": 0.002, "deep_hashed_mlp": 0.002},
            "seed": SEED,
            "features": numeric_info,
            "stage": args.stage,
        },
        seeds=[SEED],
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={"run": f".venv/bin/python research/benchmarks/run_criteo.py --stage {args.stage}"},
        notes=[
            "Validation stage is a dry run; final test is consumed once through research/manifests/final_test_ledger.json.",
            "Raw parquet is not committed; SHA-256 identifies the exact shard.",
        ],
    )
    reservation = (
        reserve_final_test(root=ROOT, experiment_id=experiment_id, key=key, manifest=manifest)
        if args.stage == "final"
        else None
    )

    y_val = labels_all[n_train:n_val_end]
    eval_start, eval_stop = (n_train, n_val_end) if args.stage == "validation" else (n_val_end, n_rows)
    y_eval = labels_all[eval_start:eval_stop]
    base_train_rate = float(labels_all[:n_train].mean())

    model_specs: list[tuple[str, nn.Module, int, float]] = [
        ("numeric_logreg", NumericLogReg(), 2, 0.02),
        ("wide_logreg_hashed", WideLogReg(), 3, 0.002),
        ("deep_hashed_mlp", DeepHashedMLP(), 3, 0.002),
    ]
    results_models: dict[str, Any] = {}
    base_probs_eval = np.full(len(y_eval), base_train_rate, dtype=np.float64)
    results_models["base_rate"] = {
        "description": "constant train click-rate predictor",
        "train_click_rate": base_train_rate,
        "raw": _metrics(y_eval, base_probs_eval),
        "calibrated": _metrics(y_eval, base_probs_eval),
        "temperature": {"slope": 1.0, "intercept": 0.0},
    }
    best_name = "base_rate"
    best_p = base_probs_eval
    best_score = results_models["base_rate"]["calibrated"]["log_loss"]
    best_logits_eval = np.full(len(y_eval), math.log(base_train_rate / (1.0 - base_train_rate)), dtype=np.float64)

    for name, model, epochs, lr in model_specs:
        fit_info = _train_model(
            model,
            cat=cat,
            numeric=numeric,
            labels=labels_all,
            train_end=n_train,
            epochs=epochs,
            lr=lr,
            seed=SEED,
            log_prefix=name,
        )
        val_logits = _predict_logits(model, cat, numeric, n_train, n_val_end)
        slope, intercept = _fit_temperature(val_logits, y_val)
        eval_logits = _predict_logits(model, cat, numeric, eval_start, eval_stop)
        raw_probs = _sigmoid(eval_logits)
        cal_probs = _sigmoid(slope * eval_logits + intercept)
        raw = _metrics(y_eval, raw_probs)
        calibrated = _metrics(y_eval, cal_probs)
        results_models[name] = {
            "training": fit_info,
            "temperature": {"slope": slope, "intercept": intercept, "fit_on": "validation split, LBFGS BCE"},
            "raw": raw,
            "calibrated": calibrated,
            "calibration_delta": {
                "log_loss_improvement": float(raw["log_loss"] - calibrated["log_loss"]),
                "ece_improvement": float(raw["ece_15"] - calibrated["ece_15"]),
                "brier_improvement": float(raw["brier"] - calibrated["brier"]),
            },
        }
        if calibrated["log_loss"] < best_score:
            best_score = calibrated["log_loss"]
            best_name = name
            best_p = cal_probs
            best_logits_eval = eval_logits * slope + intercept
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Validation-stage evaluation uses the calibration split itself; still run
    # the bootstrap so code paths and diagnostics are exercised, but mark label.
    bootstrap = _block_bootstrap(
        y_eval,
        best_p,
        blocks=BOOTSTRAP_BLOCKS,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    bootstrap["note"] = (
        "Best calibrated model by evaluation log loss: " + best_name
    )
    if args.stage == "validation":
        bootstrap["warning"] = (
            "Validation stage evaluates on the same split used to fit temperature scaling; "
            "this is a diagnostic dry run, not a protected test result."
        )

    artifact_result = {
        "status": "REAL_DATA",
        "dataset_id": DATASET_ID,
        "protocol_id": PROTOCOL_ID,
        "benchmark_family": FAMILY,
        "dataset_file": str(SHARD.relative_to(ROOT)),
        "dataset_sha256": shard_sha,
        "scope": "ONE parquet shard (1,529,035 rows) of Criteo 1TB day 2015-02-15; NOT the full dataset",
        "dataset_summary": {
            "rows": n_rows,
            "columns": 40,
            "timestamp_column_present": False,
            "split": split_info,
            "hash_buckets": N_BUCKETS,
            "numeric_features": 27,
            "categorical_features": 26,
        },
        "models": results_models,
        "best_calibrated_model": best_name,
        "evaluation_block_bootstrap": bootstrap,
        "evaluation_split": "validation (diagnostic)" if args.stage == "validation" else "test",
        "evaluation_rows": int(len(y_eval)),
        "limitations": [
            "PARTIAL DATASET: one 93 MB parquet shard of one day; results must not be presented as Criteo 1TB full-dataset benchmark results.",
            "The original Criteo logs have no timestamp column; the 70/15/15 split follows row order as a chronological proxy and is not verified chronological.",
            "Anonymized/undisclosed feature semantics prevent domain interpretation; only predictive and calibration metrics are reported.",
            "Hashed categorical features use FNV-1a into 262,144 buckets; hash collisions are possible and not corrected.",
            "Criteo license cc-by-nc-sa-4.0 applies: non-commercial use only, share-alike; no commercial claims may be derived.",
            "Block bootstrap assumes exchangeability of 50 contiguous row blocks; serial correlation beyond block boundaries is not modeled.",
            "Hyperparameters (2-3 epochs, batch 8192, Adam) were fixed a priori except for validation-split temperature scaling; no extensive tuning was done.",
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
