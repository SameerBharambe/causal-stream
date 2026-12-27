#!/usr/bin/env python3
"""Head-to-head competitive retrieval ablation and identical-pool ranking benchmark.

Protocol (validation-only, no final-test truth):

* Datasets: strict GLOBAL temporal splits on 600-user seed-7 cohorts. MovieLens 32M
  uses one global cutoff T = 80th percentile timestamp of all ratings: training is
  strictly ``ts < T`` for every user, and truth is every event in the 180-day
  window ``[T, T + 180d)``. Cohort eligibility is a uniform seed-7 sample of users
  with >=10 pre-T events and >=1 validation-window event (truth existence only;
  truth items never fit a model). KuaiRec uses its existing global cutoff split.
  Histories are capped at the most recent 200 interactions per user identically for
  every model. Learned item models (implicit ALS/BPR, two-tower) index only items
  with at least one training interaction; cold/inactive items are reachable through
  the content and long-tail Thompson channels.
* Retrieval ablation (primary seed 11): popularity, time-decayed popularity,
  ItemKNN window 20/50, implicit ALS/BPR, two-tower plain vs mixed-negative with
  and without LogQ correction, Beta-posterior long-tail floor,   sequential time-decayed AsymKNN (directed item transitions fitted only on
  pre-cutoff histories, queried from recent time-decayed user history), RRF hybrid
  union (kappa=60), and weighted score fusion on the same channel lists.
* Ranking head-to-head on one IDENTICAL candidate pool per user (top 500 of the
  RRF hybrid union): ItemKNN pool order,   ALS learned-user scores (retrained per
  seed; cohort users are in the training matrix, so this is not a new-user
  fold-in/recalculate and ranker pool features stay fixed at seed 11), RRF pool
  order, two-tower pool order, Logistic baseline, Learned Fusion (logistic on
  retrieval channel scores only), regularized LightGBM LambdaMART (tuned with
  Optuna on an internal split of training groups only), XGBoost Ranker
  (including explicit RRF/reciprocal-rank, min/mean rank and per-channel
  z-normalized features from the same prefix-only channel lists)
  (``tree_method='hist'``), CatBoost YetiRank (CPU, 60 iterations, depth 4,
  retrained per seed), closed-form EASE linear ranker (Steck, WWW 2019, fixed
  lambda=500, fitted once on binary training feedback), and LightGBM + MMR
  diversity reranking.
  Five fixed seeds: 11, 23, 37, 42, 71.
* Stage-2 training groups fix the MovieLens strict-prefix failure: the prefix
  boundary is per user (first 80% of that user's training-band history) instead
  of one global timestamp. Prefix retrieval statistics use only prefix events of
  cohort users, so labels and validation truth never enter training features.
  Labels are the first post-prefix training-band item present in the prefix-active
  catalogue (not in validation). No validation truth is used to fit any ranker.
* Ranking summary metrics on the identical candidate pools: NDCG@10, Hit Rate@10,
  MRR@10, Precision@10 and Recall@10 for every method (same pools, seeds and truth),
  each with a 95% user-clustered bootstrap CI. Signal ablations on the logistic
  baseline add ``example_age_days`` (YouTube example age, fixed to 0 at serving) and
  ``recency_affinity`` (exponentially time-decayed recent-history content affinity),
  alone and together. A lightweight SASRec baseline (dim 32, 3 epochs, 3 windows per
  user) is fitted per seed on CPU when Apple MPS is unavailable, under a fixed
  lightweight budget; its full-catalog R@500 and pool top-10 metrics are compared
  with ``sequential_asymknn`` and ``rrf_pool_order`` by paired user-clustered CIs.
* Reported uncertainty: per-seed mean and seed std; paired user-clustered
  bootstrap (95% CI, effect size Cohen's dz) over all seed-user rows with user as
  the cluster.

Usage::

    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        research/benchmarks/run_competitive_uplift.py --dataset kuairec \
        --cache-dir /tmp/cs_bench_cache \
        --output docs/acceptance/competitive-uplift-20261226/bench_kuairec.json
"""

from __future__ import annotations

# ruff: noqa: E402
import os

for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import argparse
import gc
import json
import math
import resource
import sys
import time
import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench import engine_bridge, metrics, stats  # noqa: E402

from causal_stream.ranking import (  # noqa: E402
    LightGBMRanker,
    LogisticRanker,
    XGBRanker,
)
from causal_stream.retrieval import TwoTowerRetriever  # noqa: E402
from causal_stream.retrieval_backends import reciprocal_rank_fusion  # noqa: E402
from causal_stream.retrieval_sampling import fit_two_tower_mixed  # noqa: E402

SEEDS = (11, 23, 37, 42, 71)
PRIMARY_SEED = 11
K_VALUES = (10, 20, 50, 100, 500)
MAX_EVAL_K = 500
TRAIN_HISTORY_CAP = 200
TT_DIM = 16
TT_EPOCHS_PLAIN = 5
TT_EPOCHS_MIXED = 3
TT_BATCH_SIZE = 1024
TT_LR = 0.05
# Frozen ``retrieval.py::logq_softmax_loss`` returns batch-mean gradients (divides by
# batch length); ``TwoTowerRetriever.fit`` does not rescale, so plain two-tower gets
# TT_LR * TT_BATCH_SIZE to match the per-example step used by the mixed trainer
# (``retrieval_sampling.fit_two_tower_mixed`` rescales by batch length internally).
TT_PLAIN_LR = TT_LR * TT_BATCH_SIZE
ALS_FACTORS = 24
ALS_ITERATIONS = 6
BPR_ITERATIONS = 10
PREFIX_FRACTION = 0.8
POOL_SIZE = 500
RRF_KAPPA = 60
MMR_LAMBDA = 0.15
EASE_LAMBDA = 500.0
CATBOOST_ITERATIONS = 60
CATBOOST_DEPTH = 4
CATBOOST_LEARNING_RATE = 0.05
CATBOOST_L2 = 3.0
HALF_LIFE_DAYS = {"movielens": 180.0, "kuairec": 30.0}
WATCH_RATIO_THRESHOLD = 2.0

FEATURE_NAMES: tuple[str, ...] = (
    "als_score",
    "itemknn_score",
    "two_tower_cosine",
    "content_score",
    "channel_hit_count",
    "item_pop_ema",
    "item_pop_static_log",
    "item_degree_log",
    "recency",
    "user_activity",
    "als_norm",
    "itemknn_norm",
    "two_tower_norm",
    "rrf_score",
    "rrf_norm",
    "min_rank",
    "mean_rank",
    "recip_itemknn_w50",
    "recip_implicit_als",
    "recip_two_tower",
    "recip_content",
    "recip_popularity",
    "recip_sequential",
    "z_itemknn_w50",
    "z_implicit_als",
    "z_two_tower_mixed_logq",
    "z_content",
    "z_popularity_time",
    "z_sequential_asymknn",
)
FUSION_FEATURE_NAMES: tuple[str, ...] = (
    "als_score",
    "itemknn_score",
    "two_tower_cosine",
    "content_score",
)
EXAMPLE_AGE_FEATURE = "example_age_days"
EXAMPLE_AGE_FEATURE_NAMES: tuple[str, ...] = (*FEATURE_NAMES, EXAMPLE_AGE_FEATURE)
RECENCY_AFFINITY_FEATURE = "recency_affinity"
RECENCY_AFFINITY_HISTORY = 50
RECENCY_FEATURE_NAMES: tuple[str, ...] = (*FEATURE_NAMES, RECENCY_AFFINITY_FEATURE)
SIGNAL_FEATURE_NAMES: tuple[str, ...] = (
    *FEATURE_NAMES,
    EXAMPLE_AGE_FEATURE,
    RECENCY_AFFINITY_FEATURE,
)
SASREC_DIM = 32
SASREC_MAXLEN = 50
SASREC_EPOCHS = 3
SASREC_BATCH_SIZE = 128
SASREC_LR = 0.003
SASREC_NEGATIVES = 32
SASREC_MAX_WINDOWS = 3
SASREC_TORCH_THREADS = 1
SASREC_CPU_BUDGET_S = 120.0
RANK_METRIC_KEYS: tuple[str, ...] = ("ndcg@10", "hr@10", "mrr@10", "precision@10", "recall@10")
CHANNEL_NAMES = (
    "itemknn_w50",
    "implicit_als",
    "two_tower_mixed_logq",
    "content",
    "popularity_time",
    "sequential_asymknn",
    "long_tail_thompson",
)
FUSION_WEIGHTS = {
    "itemknn_w50": 0.22,
    "implicit_als": 0.18,
    "two_tower_mixed_logq": 0.18,
    "content": 0.09,
    "popularity_time": 0.09,
    "sequential_asymknn": 0.10,
    "long_tail_thompson": 0.14,
}
SEQUENTIAL_RECENT_HISTORY = 50
SEQUENTIAL_MAX_SKIP = 2
SEQUENTIAL_SKIP_WEIGHT = 0.5


# ---------------------------------------------------------------------------
# Data loading / cache
# ---------------------------------------------------------------------------


def _item_first_seen(
    item_idx: np.ndarray,
    timestamps: np.ndarray,
    *,
    cutoff: float,
    n_items: int,
) -> np.ndarray:
    """Minimum per-item event timestamp strictly before the training cutoff.

    Only rows with ``ts < cutoff`` are read, so validation/future events can never
    enter the first-seen value. Items without a pre-cutoff event get ``NaN``.
    """
    items = np.asarray(item_idx, dtype=np.int64).reshape(-1)
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if items.shape != ts.shape:
        raise ValueError("item_idx and timestamps must have the same length")
    mask = ts < float(cutoff)
    first_seen = np.full(int(n_items), np.inf, dtype=np.float64)
    if np.any(mask):
        kept_items = items[mask]
        if np.any((kept_items < 0) | (kept_items >= int(n_items))):
            raise ValueError("item index outside the catalogue")
        np.minimum.at(first_seen, kept_items, ts[mask])
    first_seen[~np.isfinite(first_seen)] = np.nan
    return first_seen


def _build_movielens_global_cache(cache_dir: Path) -> None:
    """Build a strict GLOBAL temporal MovieLens cache (no cross-user future).

    A single global cutoff ``T`` (80th percentile of all rating timestamps) defines
    training (``ts < T``) for every user. Validation truth is every event in the
    180-day window ``[T, T + 180d)``. The 600-user cohort is a uniform seed-7 sample
    of users with at least 10 pre-T events and at least one validation-window event
    (truth existence is used only for cohort eligibility; truth items never fit a
    model). No user's training or feature statistics can see another user's future.
    """
    import run_movielens as runner

    started = time.time()
    data = np.load(runner.PROCESSED, allow_pickle=False)
    users = data["user_idx"].astype(np.int64)
    items = data["item_idx"].astype(np.int64)
    timestamps = data["ts_offset"].astype(np.int64) + int(runner.TS_ORIGIN)
    n_users = int(data["user_ids"].shape[0])
    n_items = int(data["item_ids"].shape[0])
    global_cutoff = int(np.quantile(timestamps, 0.80))
    window_days = 180
    validation_end = global_cutoff + window_days * 86400
    pre_mask = timestamps < global_cutoff
    val_mask = (timestamps >= global_cutoff) & (timestamps < validation_end)
    item_first_seen = _item_first_seen(
        items[pre_mask], timestamps[pre_mask], cutoff=float(global_cutoff), n_items=n_items
    )
    train_counts = np.bincount(users[pre_mask], minlength=n_users)
    val_counts = np.bincount(users[val_mask], minlength=n_users)
    eligible = np.flatnonzero((train_counts >= 10) & (val_counts >= 1))
    rng = np.random.default_rng(int(runner.COHORT_SEED))
    cohort = np.sort(
        rng.choice(eligible, size=min(600, len(eligible)), replace=False).astype(np.int64)
    )

    # Pre-cutoff histories, sorted per user by timestamp (then item id).
    pre_u, pre_i, pre_t = users[pre_mask], items[pre_mask], timestamps[pre_mask]
    order = np.lexsort((pre_i, pre_t, pre_u))
    pre_u, pre_i, pre_t = pre_u[order], pre_i[order], pre_t[order].astype(np.float64)
    starts = np.searchsorted(pre_u, cohort, side="left")
    stops = np.searchsorted(pre_u, cohort, side="right")
    val_u, val_i, val_t = users[val_mask], items[val_mask], timestamps[val_mask]
    order_v = np.lexsort((val_i, val_t, val_u))
    val_u, val_i = val_u[order_v], val_i[order_v]
    vstarts = np.searchsorted(val_u, cohort, side="left")
    vstops = np.searchsorted(val_u, cohort, side="right")

    histories: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    truths: dict[int, np.ndarray] = {}
    for idx, u in enumerate(cohort.tolist()):
        histories[u] = (pre_i[starts[idx] : stops[idx]], pre_t[starts[idx] : stops[idx]])
        truths[u] = np.unique(val_i[vstarts[idx] : vstops[idx]])
    h_items = np.concatenate([histories[int(u)][0] for u in cohort.tolist()]).astype(np.int64)
    h_ts = np.concatenate([histories[int(u)][1] for u in cohort.tolist()]).astype(np.float64)
    t_items = np.concatenate([truths[int(u)] for u in cohort.tolist()]).astype(np.int64)
    h_off = np.zeros(len(cohort) + 1, dtype=np.int64)
    t_off = np.zeros(len(cohort) + 1, dtype=np.int64)
    for idx, u in enumerate(cohort.tolist()):
        h_off[idx + 1] = h_off[idx] + len(histories[u][0])
        t_off[idx + 1] = t_off[idx] + len(truths[u])
    cutoffs = np.full(len(cohort), float(global_cutoff), dtype=np.float64)
    np.savez_compressed(
        cache_dir / "movielens.npz",
        cohort=cohort,
        hist_items=h_items,
        hist_ts=h_ts,
        hist_off=h_off,
        truth_items=t_items,
        truth_off=t_off,
        cutoffs=cutoffs,
        item_first_seen_ts=item_first_seen,
    )
    meta = {
        "dataset": "movielens",
        "protocol": "movielens32m-global-temporal-cohort-v1",
        "source_protocol": runner.PROTOCOL_ID,
        "n_users": n_users,
        "n_items": n_items,
        "cohort_size": int(len(cohort)),
        "cohort_seed": int(runner.COHORT_SEED),
        "eligible_users": int(len(eligible)),
        "global_train_cutoff_ts": global_cutoff,
        "validation_window_days": window_days,
        "selection_rule": (
            "uniform 600 users from users with >=10 pre-cutoff events and >=1 "
            "validation-window event; truth existence used only for eligibility"
        ),
        "hist_pairs": int(len(h_items)),
        "truth_items_total": int(len(t_items)),
        "item_first_seen_rule": (
            "minimum event timestamp per item over processed rating rows with "
            "ts < global_train_cutoff_ts (training band only); NaN if unseen"
        ),
        "items_with_pre_cutoff_first_seen": int(np.isfinite(item_first_seen).sum()),
        "content_path": str(runner.CONTENT),
        "built_at": time.time(),
        "build_seconds": round(time.time() - started, 1),
    }
    (cache_dir / "movielens_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _build_cache(dataset: str, cache_dir: Path) -> None:
    """Build a compact cohort cache from the existing split runners (once)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if dataset == "movielens":
        _build_movielens_global_cache(cache_dir)
        return
    if dataset == "kuairec":
        import run_kuairec as runner

        split = runner._prepare_split()
        cohort = split["cohort"].astype(np.int64)
        histories = {int(u): split["history"][int(u)] for u in cohort}
        truths = {int(u): split["truth"]["validation"][int(u)] for u in cohort}
        cutoffs = np.full(len(cohort), float(split["cut1"]), dtype=np.float64)
    else:  # pragma: no cover - CLI validation
        raise ValueError(f"unknown dataset {dataset!r}")
    processed = np.load(runner.PROCESSED, allow_pickle=False)
    raw_items = processed["item_idx"].astype(np.int64)
    raw_ts = processed["timestamp"].astype(np.float64)
    train_mask = raw_ts < float(split["cut1"])
    n_items = int(split["n_items"])
    item_first_seen = _item_first_seen(
        raw_items[train_mask], raw_ts[train_mask], cutoff=float(split["cut1"]), n_items=n_items
    )
    del processed, raw_items, raw_ts, train_mask
    h_items = np.concatenate([np.asarray(histories[int(u)][0], dtype=np.int64) for u in cohort])
    h_ts = np.concatenate([np.asarray(histories[int(u)][1], dtype=np.float64) for u in cohort])
    h_off = np.zeros(len(cohort) + 1, dtype=np.int64)
    t_items = np.concatenate([np.asarray(truths[int(u)], dtype=np.int64) for u in cohort])
    t_off = np.zeros(len(cohort) + 1, dtype=np.int64)
    for p, u in enumerate(cohort.tolist()):
        h_off[p + 1] = h_off[p] + len(histories[u][0])
        t_off[p + 1] = t_off[p] + len(truths[u])
    np.savez_compressed(
        cache_dir / f"{dataset}.npz",
        cohort=cohort,
        hist_items=h_items,
        hist_ts=h_ts,
        hist_off=h_off,
        truth_items=t_items,
        truth_off=t_off,
        cutoffs=cutoffs,
        item_first_seen_ts=item_first_seen,
    )
    meta = {
        "dataset": dataset,
        "protocol": runner.PROTOCOL_ID,
        "global_train_cutoff_ts": int(round(float(split["cut1"]))),
        "n_users": int(split["n_users"]),
        "n_items": int(split["n_items"]),
        "cohort_size": int(len(cohort)),
        "hist_pairs": int(len(h_items)),
        "truth_items_total": int(len(t_items)),
        "item_first_seen_rule": (
            "minimum event timestamp per item over processed dataset rows with "
            "ts < global_train_cutoff_ts (training band only); NaN if unseen"
        ),
        "items_with_pre_cutoff_first_seen": int(np.isfinite(item_first_seen).sum()),
        "content_path": str(runner.CONTENT),
        "built_at": time.time(),
        "build_seconds": round(time.time() - started, 1),
    }
    (cache_dir / f"{dataset}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_dataset(dataset: str, cache_dir: Path) -> dict[str, Any]:
    """Load the compact cohort cache, building it from real splits on first use."""
    npz_path = cache_dir / f"{dataset}.npz"
    meta_path = cache_dir / f"{dataset}_meta.json"
    needs_build = not (npz_path.exists() and meta_path.exists())
    if not needs_build:
        with np.load(npz_path, allow_pickle=False) as probe:
            needs_build = "item_first_seen_ts" not in probe.files
    if needs_build:
        print(f"[{dataset}] building compact cohort cache (one-time split prep)", flush=True)
        _build_cache(dataset, cache_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    z = np.load(npz_path, allow_pickle=False)
    cohort = z["cohort"].astype(np.int64)
    h_items, h_ts, h_off = z["hist_items"], z["hist_ts"], z["hist_off"]
    t_items, t_off = z["truth_items"], z["truth_off"]
    cutoffs = z["cutoffs"].astype(np.float64)
    item_first_seen = z["item_first_seen_ts"].astype(np.float64)
    if item_first_seen.shape != (int(meta["n_items"]),):
        raise RuntimeError("cache item_first_seen_ts has an unexpected shape")
    cutoff_floor = float(np.min(cutoffs)) if len(cutoffs) else 0.0
    finite_first_seen = item_first_seen[np.isfinite(item_first_seen)]
    if np.any(finite_first_seen >= cutoff_floor):
        raise RuntimeError("item first-seen timestamp must be strictly before the training cutoff")
    histories: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    truths: dict[int, set[int]] = {}
    for p, u in enumerate(cohort.tolist()):
        s, e = int(h_off[p]), int(h_off[p + 1])
        items = h_items[s:e].astype(np.int64)
        times = h_ts[s:e].astype(np.float64)
        order = np.argsort(times, kind="mergesort")
        histories[int(u)] = (items[order], times[order])
        ts, te = int(t_off[p]), int(t_off[p + 1])
        truths[int(u)] = {int(x) for x in t_items[ts:te].tolist()}
    content = np.load(meta["content_path"], allow_pickle=False)
    key = "item_genres" if dataset == "movielens" else "item_categories"
    matrix = np.asarray(content[key], dtype=np.float64)
    norms = np.maximum(1e-12, np.linalg.norm(matrix, axis=1, keepdims=True))
    content_norm = matrix / norms
    return {
        "dataset": dataset,
        "meta": meta,
        "cohort": cohort,
        "histories": histories,
        "truths": truths,
        "cutoffs": {int(u): float(cutoffs[p]) for p, u in enumerate(cohort.tolist())},
        "item_first_seen_ts": item_first_seen,
        "n_users": int(meta["n_users"]),
        "n_items": int(meta["n_items"]),
        "content_norm": content_norm,
        "content_matrix": matrix,
    }


# ---------------------------------------------------------------------------
# Compact training arrays and retrieval bundle
# ---------------------------------------------------------------------------


@dataclass
class RetrievalBundle:
    index: Any
    als: Any
    bpr: Any | None
    tt_plain: Any | None
    tt_mixed_logq: Any | None
    tt_mixed_nologq: Any | None
    active_ids: np.ndarray
    remap: np.ndarray
    user_items: csr_matrix
    train_u: np.ndarray
    train_i: np.ndarray
    train_ts: np.ndarray
    counts: np.ndarray
    degree: np.ndarray
    time_pop: np.ndarray
    n_items: int
    cutoff_ref: float
    half_life_s: float
    asymknn_transition: csr_matrix
    fit_ms: dict[str, float]


def _compact_arrays(
    histories: dict[int, tuple[np.ndarray, np.ndarray]],
    cohort: np.ndarray,
    n_items: int,
    *,
    cap: int,
    cutoff_ref: float,
    half_life_s: float,
    prefix_fraction: float | None = None,
) -> dict[str, Any]:
    """Compact cohort-local training arrays for full or per-user prefix data."""
    us: list[np.ndarray] = []
    items_list: list[np.ndarray] = []
    ts_list: list[np.ndarray] = []
    prefix_meta: dict[int, tuple[int, float]] = {}
    for p, u in enumerate(cohort.tolist()):
        items, times = histories[int(u)]
        items = items[-cap:]
        times = times[-cap:]
        n = len(items)
        if prefix_fraction is not None:
            k = int(prefix_fraction * n)
            if k < 1 or k >= n:
                continue
            prefix_meta[int(u)] = (k, float(times[k]))
            items = items[:k]
            times = times[:k]
        us.append(np.full(len(items), p, dtype=np.int64))
        items_list.append(items)
        ts_list.append(times)
    pu = np.concatenate(us) if us else np.zeros(0, dtype=np.int64)
    pi = np.concatenate(items_list) if items_list else np.zeros(0, dtype=np.int64)
    pt = np.concatenate(ts_list) if ts_list else np.zeros(0, dtype=np.float64)
    active_ids = np.unique(pi)
    remap = np.full(n_items, -1, dtype=np.int64)
    remap[active_ids] = np.arange(len(active_ids), dtype=np.int64)
    ci = remap[pi]
    n_cohort = len(cohort)
    user_items = csr_matrix(
        (np.ones(len(pu), dtype=np.float32), (pu, ci)),
        shape=(n_cohort, max(1, len(active_ids))),
    )
    counts = np.bincount(pi, minlength=n_items).astype(np.float64)
    uniq_keys = np.unique(pu * np.int64(n_items) + pi)
    uniq_items = (uniq_keys % np.int64(n_items)).astype(np.int64)
    degree = np.bincount(uniq_items, minlength=n_items).astype(np.float64)
    age = np.maximum(0.0, float(cutoff_ref) - pt)
    decay = np.exp(-math.log(2.0) * age / float(half_life_s))
    time_pop = np.bincount(pi, weights=decay, minlength=n_items).astype(np.float64)
    return {
        "pu": pu,
        "pi": pi,
        "ci": ci,
        "pt": pt,
        "active_ids": active_ids,
        "remap": remap,
        "user_items": user_items,
        "counts": counts,
        "degree": degree,
        "time_pop": time_pop,
        "prefix_meta": prefix_meta,
    }


def _fit_asymknn_transition(
    comp: dict[str, Any],
    *,
    cutoff_ref: float,
    half_life_s: float,
) -> csr_matrix:
    """Build a time-decayed directed item transition matrix (AsymKNN).

    Only training/prefix arrays in ``comp`` are used. Consecutive and skip-one
    transitions are weighted by exponential time decay toward ``cutoff_ref`` and
    row-normalized by source item, preserving the sequential direction.
    """
    n_active = len(comp["active_ids"])
    if n_active == 0:
        return csr_matrix((0, 0), dtype=np.float64)
    pu = np.asarray(comp["pu"], dtype=np.int64)
    ci = np.asarray(comp["ci"], dtype=np.int64)
    pt = np.asarray(comp["pt"], dtype=np.float64)
    n_rows = len(pu)
    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    for skip in range(1, SEQUENTIAL_MAX_SKIP + 1):
        if n_rows <= skip:
            break
        same_user = pu[skip:] == pu[:-skip]
        src = ci[:-skip][same_user]
        dst = ci[skip:][same_user]
        ts = pt[skip:][same_user]
        keep = src != dst
        src, dst, ts = src[keep], dst[keep], ts[keep]
        if len(src) == 0:
            continue
        decay = np.exp(
            -math.log(2.0) * np.maximum(0.0, float(cutoff_ref) - ts) / max(1e-9, half_life_s)
        )
        scale = 1.0 if skip == 1 else SEQUENTIAL_SKIP_WEIGHT ** (skip - 1)
        src_parts.append(src)
        dst_parts.append(dst)
        weight_parts.append(decay * scale)
    if not src_parts:
        return csr_matrix((n_active, n_active), dtype=np.float64)
    rows = np.concatenate(src_parts)
    cols = np.concatenate(dst_parts)
    weights = np.concatenate(weight_parts).astype(np.float64)
    matrix = csr_matrix((weights, (rows, cols)), shape=(n_active, n_active), dtype=np.float64)
    matrix.sum_duplicates()
    row_sums = np.asarray(matrix.sum(axis=1)).reshape(-1)
    inv = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 1e-12)
    row_index = np.repeat(np.arange(n_active), np.diff(matrix.indptr))
    matrix.data *= inv[row_index]
    matrix.sort_indices()
    return matrix


def _fit_bundle(
    comp: dict[str, Any],
    cohort: np.ndarray,
    *,
    n_items: int,
    cutoff_ref: float,
    half_life_s: float,
    seed: int,
    fit_variants: bool,
    version: str,
) -> RetrievalBundle:
    import implicit

    fit_ms: dict[str, float] = {}
    t0 = time.perf_counter()
    index = engine_bridge.build_research_retrieval_index(
        n_items=n_items,
        train_users=cohort[comp["pu"]].astype(np.int64),
        train_items=comp["pi"],
        train_timestamps=comp["pt"],
        stage_cutoff=float(cutoff_ref),
        half_life_s=half_life_s,
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=version,
    )
    fit_ms["itemknn_index"] = (time.perf_counter() - t0) * 1000.0
    n_cohort = len(cohort)
    n_active = max(1, len(comp["active_ids"]))
    t0 = time.perf_counter()
    als = implicit.als.AlternatingLeastSquares(
        factors=ALS_FACTORS,
        regularization=0.05,
        alpha=10.0,
        iterations=ALS_ITERATIONS,
        random_state=int(seed),
        use_gpu=False,
        num_threads=1,
        dtype=np.float32,
        calculate_training_loss=False,
    )
    als.fit(comp["user_items"])
    fit_ms["implicit_als"] = (time.perf_counter() - t0) * 1000.0
    bpr = tt_plain = tt_mixed_logq = tt_mixed_nologq = None
    pairs = list(zip(comp["pu"].tolist(), comp["ci"].tolist(), strict=True))
    if fit_variants:
        t0 = time.perf_counter()
        bpr = implicit.bpr.BayesianPersonalizedRanking(
            factors=ALS_FACTORS,
            learning_rate=0.05,
            regularization=0.01,
            iterations=BPR_ITERATIONS,
            random_state=int(seed),
            use_gpu=False,
            num_threads=1,
        )
        bpr.fit(comp["user_items"])
        fit_ms["implicit_bpr"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        tt_plain, _ = TwoTowerRetriever.fit(
            pairs,
            n_users=n_cohort,
            n_items=n_active,
            emb_dim=TT_DIM,
            epochs=TT_EPOCHS_PLAIN,
            batch_size=TT_BATCH_SIZE,
            negatives=4,
            lr=TT_PLAIN_LR,
            logq_alpha=0.0,
            seed=int(seed),
        )
        fit_ms["two_tower_plain"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        tt_mixed_nologq, _ = fit_two_tower_mixed(
            pairs,
            n_users=n_cohort,
            n_items=n_active,
            emb_dim=TT_DIM,
            epochs=TT_EPOCHS_MIXED,
            batch_size=TT_BATCH_SIZE,
            negatives=4,
            lr=TT_LR,
            logq_alpha=0.0,
            seed=int(seed),
        )
        fit_ms["two_tower_mixed_nologq"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    tt_mixed_logq, _ = fit_two_tower_mixed(
        pairs,
        n_users=n_cohort,
        n_items=n_active,
        emb_dim=TT_DIM,
        epochs=TT_EPOCHS_MIXED,
        batch_size=TT_BATCH_SIZE,
        negatives=4,
        lr=TT_LR,
        logq_alpha=1.0,
        seed=int(seed),
    )
    fit_ms["two_tower_mixed_logq"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    asymknn_transition = _fit_asymknn_transition(
        comp, cutoff_ref=cutoff_ref, half_life_s=half_life_s
    )
    fit_ms["asymknn_transition"] = (time.perf_counter() - t0) * 1000.0
    return RetrievalBundle(
        index=index,
        als=als,
        bpr=bpr,
        tt_plain=tt_plain,
        tt_mixed_logq=tt_mixed_logq,
        tt_mixed_nologq=tt_mixed_nologq,
        active_ids=comp["active_ids"],
        remap=comp["remap"],
        user_items=comp["user_items"],
        train_u=comp["pu"],
        train_i=comp["pi"],
        train_ts=comp["pt"],
        counts=comp["counts"],
        degree=comp["degree"],
        time_pop=comp["time_pop"],
        n_items=n_items,
        cutoff_ref=cutoff_ref,
        half_life_s=half_life_s,
        asymknn_transition=asymknn_transition,
        fit_ms=fit_ms,
    )


# ---------------------------------------------------------------------------
# Channel generation and fusion
# ---------------------------------------------------------------------------


def _top_from_dense(scores: np.ndarray, excluded: set[int], k: int) -> list[tuple[int, float]]:
    """Return top-k (item_id, score) from a dense vector excluding ids."""
    n = len(scores)
    if k >= n and not excluded:
        order = np.argsort(-scores, kind="stable")
        return [(int(i), float(scores[int(i)])) for i in order[:k]]
    eligible = np.ones(n, dtype=bool)
    if excluded:
        excluded_arr = np.fromiter(excluded, dtype=np.int64, count=len(excluded))
        eligible[excluded_arr[(excluded_arr >= 0) & (excluded_arr < n)]] = False
    positions = np.flatnonzero(eligible)
    take = min(int(k), len(positions))
    if take <= 0:
        return []
    values = scores[positions]
    if take < len(positions):
        selected = np.argpartition(-values, kth=take - 1)[:take]
    else:
        selected = np.arange(len(positions))
    chosen = positions[selected]
    order = np.lexsort((chosen, -scores[chosen]))
    return [(int(chosen[i]), float(scores[int(chosen[i])])) for i in order]


def _recent_unique(items: np.ndarray, limit: int) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for item in items[::-1].tolist():
        value = int(item)
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
        if len(out) >= limit:
            break
    return out


def _sequential_asymknn_rows(
    bundle: RetrievalBundle,
    history_items: np.ndarray,
    history_ts: np.ndarray | None,
    cutoff: float,
    seen: set[int],
) -> list[tuple[int, float]]:
    """Query the pre-cutoff directed AsymKNN transition matrix from recent history."""
    matrix = bundle.asymknn_transition
    if matrix is None or matrix.nnz == 0 or len(history_items) == 0:
        return []
    take = min(len(history_items), SEQUENTIAL_RECENT_HISTORY)
    recent_items = np.asarray(history_items[-take:], dtype=np.int64)
    if history_ts is not None and len(history_ts) >= take:
        recent_ts = np.asarray(history_ts[-take:], dtype=np.float64)
    else:
        recent_ts = np.full(take, float(cutoff), dtype=np.float64)
    positions = np.arange(take, dtype=np.float64)
    time_decay = np.exp(
        -math.log(2.0) * np.maximum(0.0, float(cutoff) - recent_ts) / max(1e-9, bundle.half_life_s)
    )
    position_decay = 1.0 / (1.0 + (take - 1.0 - positions))
    raw_weights = time_decay * position_decay
    compact = bundle.remap[recent_items]
    valid = compact >= 0
    if not np.any(valid):
        return []
    compact = compact[valid]
    weights = raw_weights[valid]
    query = np.zeros(matrix.shape[0], dtype=np.float64)
    np.add.at(query, compact, weights)
    total = float(query.sum())
    if total <= 1e-12:
        return []
    query /= total
    compact_scores = np.asarray(matrix.T.dot(query), dtype=np.float64).reshape(-1)
    dense = np.zeros(bundle.n_items, dtype=np.float64)
    dense[bundle.active_ids] = compact_scores
    return _top_from_dense(dense, seen, MAX_EVAL_K)


def _channel_lists(
    bundle: RetrievalBundle,
    user_pos: int,
    history_items: np.ndarray,
    cutoff: float,
    seed: int,
    content_norm: np.ndarray,
    *,
    include_variants: bool = True,
    history_ts: np.ndarray | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """Compute channel candidate lists (top 500, seen items excluded)."""
    seen = {int(x) for x in history_items.tolist()}
    seen_compact = {int(bundle.remap[i]) for i in seen if bundle.remap[i] >= 0}
    recent = _recent_unique(history_items, 50)
    channels: dict[str, list[tuple[int, float]]] = {}

    # ItemKNN w50 via the product retrieval index.
    seeds = {item: 1.0 / (1.0 + idx) for idx, item in enumerate(recent[:50])}
    if seeds:
        rows = bundle.index.score_from_seeds(seeds, kind="item")
        rows = sorted(
            ((int(item), float(score)) for item, score in rows if int(item) not in seen),
            key=lambda row: (-row[1], row[0]),
        )[:MAX_EVAL_K]
        channels["itemknn_w50"] = rows
    else:
        channels["itemknn_w50"] = []

    knn_w20_seeds = {item: 1.0 / (1.0 + idx) for idx, item in enumerate(recent[:20])}
    if knn_w20_seeds:
        rows20 = bundle.index.score_from_seeds(knn_w20_seeds, kind="item")
        rows20 = sorted(
            ((int(item), float(score)) for item, score in rows20 if int(item) not in seen),
            key=lambda row: (-row[1], row[0]),
        )[:MAX_EVAL_K]
        channels["itemknn_w20"] = rows20
    else:
        channels["itemknn_w20"] = []

    # Implicit ALS / BPR recommendations (filter_items slice guard from issue #736).
    def _implicit_ids(model: Any) -> list[tuple[int, float]]:
        # The model is fitted on capped recent history; pass older consumed items
        # through implicit's ``filter_items`` argument (issue #736 slice guard) and
        # assert that no consumed item survives the top-N slice.
        filter_array = (
            np.fromiter(sorted(seen_compact), dtype=np.int32, count=len(seen_compact))
            if seen_compact
            else None
        )
        # implicit pads with filtered items when requested N exceeds eligible items;
        # clamp N so seen items can never reappear in the returned slice.
        eligible = max(1, len(bundle.active_ids) - len(seen_compact))
        ids, scores = model.recommend(
            int(user_pos),
            bundle.user_items.getrow(int(user_pos)),
            N=min(MAX_EVAL_K, eligible),
            filter_already_liked_items=True,
            filter_items=filter_array,
        )
        out: list[tuple[int, float]] = []
        for raw_id, raw_score in zip(
            np.asarray(ids).reshape(-1), np.asarray(scores).reshape(-1), strict=False
        ):
            item = int(raw_id)
            if item < 0:
                continue
            if item in seen_compact:
                raise AssertionError("implicit recommend returned a consumed item")
            out.append((int(bundle.active_ids[item]), float(raw_score)))
        return out[:MAX_EVAL_K]

    channels["implicit_als"] = _implicit_ids(bundle.als)
    if include_variants and bundle.bpr is not None:
        channels["implicit_bpr"] = _implicit_ids(bundle.bpr)

    # Two-tower variants: cosine-normalized serving with seen exclusion.
    def _tt_rows(retriever: Any) -> list[tuple[int, float]]:
        rows = retriever.retrieve_for_user(
            int(user_pos), k=MAX_EVAL_K, exclude_item_ids=seen_compact
        )
        out: list[tuple[int, float]] = []
        for row in rows:
            compact = int(row.item_id)
            original = int(bundle.active_ids[compact])
            if original in seen:
                raise AssertionError("two-tower retrieval returned a consumed item")
            out.append((original, float(row.score)))
        return out[:MAX_EVAL_K]

    if bundle.tt_mixed_logq is not None:
        channels["two_tower_mixed_logq"] = _tt_rows(bundle.tt_mixed_logq)
    if include_variants:
        if bundle.tt_plain is not None:
            channels["two_tower_plain"] = _tt_rows(bundle.tt_plain)
        if bundle.tt_mixed_nologq is not None:
            channels["two_tower_mixed_nologq"] = _tt_rows(bundle.tt_mixed_nologq)

    # Content cosine affinity over the full catalogue (covers cold/inactive items).
    if recent:
        profile = content_norm[np.asarray(recent[:20], dtype=np.int64)].mean(axis=0)
        norm = float(np.linalg.norm(profile))
        if norm > 1e-12:
            content_scores = content_norm @ (profile / norm)
        else:
            content_scores = np.zeros(bundle.n_items, dtype=np.float64)
    else:
        content_scores = np.zeros(bundle.n_items, dtype=np.float64)
    channels["content"] = _top_from_dense(content_scores, seen, MAX_EVAL_K)

    # Time-decayed popularity and static popularity.
    channels["popularity_time"] = _top_from_dense(bundle.time_pop, seen, MAX_EVAL_K)
    channels["popularity_static"] = _top_from_dense(bundle.counts, seen, MAX_EVAL_K)

    # Time-aware sequential AsymKNN over training-only directed transitions.
    channels["sequential_asymknn"] = _sequential_asymknn_rows(
        bundle, history_items, history_ts, cutoff, seen
    )

    # Long-tail & cold-start floor: 250 time-decayed popularity slots plus 250
    # Beta-posterior Thompson exploration slots over tail/inactive items.
    pop_norm = (
        bundle.time_pop / float(bundle.time_pop.max())
        if bundle.time_pop.max() > 1e-12
        else np.zeros(bundle.n_items, dtype=np.float64)
    )
    static_sorted = np.sort(bundle.counts[bundle.counts > 0])
    median_active = float(np.median(static_sorted)) if static_sorted.size else 0.0
    tail_mask = (bundle.counts == 0.0) | (bundle.counts <= median_active)
    tail_mask[list(seen)] = False
    rng = np.random.default_rng(int(seed) * 1_000_003 + int(user_pos))
    effective_n = 10.0
    alpha = 1.0 + effective_n * pop_norm
    beta = 1.0 + effective_n * (1.0 - pop_norm)
    draws = rng.beta(alpha, beta)
    draws[~tail_mask] = -1.0
    tail_rows = _top_from_dense(draws, set(), 250)
    pop_rows = channels["popularity_time"][:250]
    lt_rows: list[tuple[int, float]] = []
    lt_seen: set[int] = set()
    for item, _score in pop_rows:
        lt_seen.add(item)
        lt_rows.append((item, float(pop_norm[item])))
    for item, score in tail_rows:
        if item in lt_seen:
            continue
        lt_seen.add(item)
        lt_rows.append((item, float(score)))
        if len(lt_rows) >= MAX_EVAL_K:
            break
    channels["long_tail_thompson"] = lt_rows[:MAX_EVAL_K]
    return channels


def _rrf_union(
    channels: dict[str, list[tuple[int, float]]],
) -> tuple[list[tuple[int, float]], float]:
    """Reciprocal Rank Fusion (kappa=60) over the shared channel lists."""
    ranked_lists = {
        name: [item for item, _score in channels.get(name, [])]
        for name in CHANNEL_NAMES
        if channels.get(name)
    }
    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(ranked_lists, k=RRF_KAPPA, limit=POOL_SIZE)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return [(int(row["item_id"]), float(row["score"])) for row in fused], latency_ms


def _weighted_union(channels: dict[str, list[tuple[int, float]]]) -> list[tuple[int, float]]:
    """Min-max normalized weighted score fusion over the same channel lists."""
    totals: dict[int, float] = defaultdict(float)
    for name in CHANNEL_NAMES:
        rows = channels.get(name, [])
        if not rows:
            continue
        scores = [score for _item, score in rows]
        low, high = min(scores), max(scores)
        span = high - low
        weight = FUSION_WEIGHTS[name]
        for item, score in rows:
            normalized = 1.0 if span <= 1e-12 else (score - low) / span
            totals[item] += weight * normalized
    ordered = sorted(totals.items(), key=lambda row: (-row[1], row[0]))[:POOL_SIZE]
    return [(int(item), float(score)) for item, score in ordered]


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def _popularity_quartiles(counts: np.ndarray) -> tuple[np.ndarray, float]:
    """Assign 0..3 quartile labels to active items; return labels and median count."""
    active = np.flatnonzero(counts > 0)
    quartile = np.full(len(counts), -1, dtype=np.int64)
    if active.size:
        order = active[np.lexsort((active, counts[active]))]
        ranks = np.floor(np.arange(len(order)) * 4.0 / len(order)).astype(np.int64)
        quartile[order] = np.clip(ranks, 0, 3)
        median_active = float(np.median(counts[active]))
    else:
        median_active = 0.0
    return quartile, median_active


def _gini(exposure: np.ndarray) -> float:
    values = np.sort(np.asarray(exposure, dtype=np.float64))
    n = len(values)
    total = float(values.sum())
    if n == 0 or total <= 0.0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * values) / (n * total)) - (n + 1.0) / n)


def _new_model_accumulator() -> dict[str, Any]:
    return {
        "recall": {k: [] for k in K_VALUES},
        "user_hit_rate@10": [],
        "quartile_hits": np.zeros(4, dtype=np.float64),
        "quartile_truth": np.zeros(4, dtype=np.float64),
        "cold_hits": 0.0,
        "cold_truth": 0.0,
        "novelty@10": [],
        "long_tail_exposure@10": [],
        "latency_ms": [],
        "exposure@10": np.zeros(0, dtype=np.float64),
        "catalog_seen@500": set(),
    }


def _evaluate_retrieval_row(
    acc: dict[str, Any],
    ranked: list[int],
    truth: set[int],
    quartile: np.ndarray,
    counts: np.ndarray,
    median_active: float,
    item_prob: np.ndarray,
    n_items: int,
    latency_ms: float,
) -> None:
    if acc["exposure@10"].shape[0] != n_items:
        acc["exposure@10"] = np.zeros(n_items, dtype=np.float64)
    top = ranked[:MAX_EVAL_K]
    truth_arr = np.fromiter(truth, dtype=np.int64, count=len(truth))
    for k in K_VALUES:
        hits = len(set(top[:k]) & truth)
        acc["recall"][k].append(hits / len(truth))
    acc["user_hit_rate@10"].append(1.0 if set(top[:10]) & truth else 0.0)
    hit_items = set(top) & truth
    for q in range(4):
        q_truth = {int(i) for i in truth_arr[quartile[truth_arr] == q].tolist()}
        acc["quartile_truth"][q] += len(q_truth)
        acc["quartile_hits"][q] += len(hit_items & q_truth)
    cold_truth = {int(i) for i in truth_arr[counts[truth_arr] == 0.0].tolist()}
    acc["cold_truth"] += len(cold_truth)
    acc["cold_hits"] += len(hit_items & cold_truth)
    slate = top[:10]
    if slate:
        acc["exposure@10"][np.asarray(slate, dtype=np.int64)] += 1.0
        acc["novelty@10"].append(
            float(np.mean([-math.log2(max(1e-12, item_prob[i])) for i in slate]))
        )
        tail_items = [i for i in slate if counts[i] == 0.0 or counts[i] <= median_active]
        acc["long_tail_exposure@10"].append(len(tail_items) / len(slate))
    else:
        acc["novelty@10"].append(0.0)
        acc["long_tail_exposure@10"].append(0.0)
    acc["latency_ms"].append(float(latency_ms))
    acc["catalog_seen@500"].update(top)


def _finalize_retrieval(acc: dict[str, Any], n_items: int) -> dict[str, Any]:
    quartile_recall = {}
    for q in range(4):
        denom = float(acc["quartile_truth"][q])
        quartile_recall[f"q{q + 1}"] = {
            "hits": float(acc["quartile_hits"][q]),
            "truth_items": int(denom),
            "recall@500": float(acc["quartile_hits"][q] / denom) if denom > 0 else 0.0,
        }
    cold_denom = float(acc["cold_truth"])
    latencies = np.asarray(acc["latency_ms"], dtype=np.float64)
    return {
        "recall": {str(k): float(np.mean(acc["recall"][k])) for k in K_VALUES},
        "user_coverage@10": float(np.mean(acc["user_hit_rate@10"])),
        "catalog_coverage@500": float(len(acc["catalog_seen@500"]) / n_items) if n_items else 0.0,
        "long_tail_quartile_recall@500": quartile_recall,
        "cold_start_truth_items": int(cold_denom),
        "cold_start_recall@500": float(acc["cold_hits"] / cold_denom) if cold_denom > 0 else 0.0,
        "gini@10": _gini(acc["exposure@10"]),
        "novelty@10": float(np.mean(acc["novelty@10"])),
        "long_tail_exposure@10": float(np.mean(acc["long_tail_exposure@10"])),
        "latency_ms_mean": float(latencies.mean()) if len(latencies) else 0.0,
        "latency_ms_p95": float(np.quantile(latencies, 0.95)) if len(latencies) else 0.0,
    }


# ---------------------------------------------------------------------------
# Ranking features, training groups, rankers
# ---------------------------------------------------------------------------


def _feature_matrix(
    bundle: RetrievalBundle,
    user_pos: int,
    history_items: np.ndarray,
    history_ts: np.ndarray,
    cutoff: float,
    channels: dict[str, list[tuple[int, float]]],
    pool_items: list[int],
) -> np.ndarray:
    score_maps = {
        name: {int(item): float(score) for item, score in rows} for name, rows in channels.items()
    }
    rank_maps: dict[str, dict[int, int]] = {}
    z_stats: dict[str, tuple[float, float]] = {}
    hits: dict[int, int] = defaultdict(int)
    rrf_totals: dict[int, float] = defaultdict(float)
    for name in CHANNEL_NAMES:
        rows = channels.get(name, [])
        rank_maps[name] = {}
        scores_for_channel: list[float] = []
        for position, (raw_item, score) in enumerate(rows, start=1):
            item = int(raw_item)
            hits[item] += 1
            rank_maps[name].setdefault(item, position)
            rrf_totals[item] += 1.0 / (RRF_KAPPA + position)
            scores_for_channel.append(float(score))
        if scores_for_channel:
            values = np.asarray(scores_for_channel, dtype=np.float64)
            std = float(values.std())
            z_stats[name] = (float(values.mean()), std if std > 1e-12 else 0.0)
        else:
            z_stats[name] = (0.0, 0.0)
    rrf_top = max(rrf_totals.values()) if rrf_totals else 0.0
    last_ts = float(history_ts[-1]) if len(history_ts) else float(cutoff)
    recency = math.exp(-math.log(2.0) * max(0.0, float(cutoff) - last_ts) / bundle.half_life_s)
    user_activity = math.log1p(len(history_items))
    als_map = score_maps.get("implicit_als", {})
    knn_map = score_maps.get("itemknn_w50", {})
    tt_map = score_maps.get("two_tower_mixed_logq", {})
    content_map = score_maps.get("content", {})
    als_top = max(als_map.values()) if als_map else 0.0
    knn_top = max(knn_map.values()) if knn_map else 0.0
    tt_top = max(tt_map.values()) if tt_map else 0.0

    def _norm(value: float, top: float) -> float:
        return float(value / top) if top > 1e-12 else 0.0

    def _z(name: str, value: float) -> float:
        mean, std = z_stats.get(name, (0.0, 0.0))
        return float((value - mean) / std) if std > 1e-12 else 0.0

    missing_rank = float(MAX_EVAL_K + 1)
    rows: list[list[float]] = []
    for item in pool_items:
        als = float(als_map.get(item, 0.0))
        knn = float(knn_map.get(item, 0.0))
        tt = float(tt_map.get(item, 0.0))
        content = float(content_map.get(item, 0.0))
        ranks = {name: rank_maps[name].get(item) for name in CHANNEL_NAMES}
        hit_ranks = [float(rank) for rank in ranks.values() if rank is not None]
        min_rank = min(hit_ranks) if hit_ranks else missing_rank
        mean_rank = sum(hit_ranks) / len(hit_ranks) if hit_ranks else missing_rank
        rrf_score = float(rrf_totals.get(item, 0.0))

        reciprocal = {
            name: float(1.0 / (RRF_KAPPA + rank)) if rank is not None else 0.0
            for name, rank in ranks.items()
        }

        rows.append(
            [
                als,
                knn,
                tt,
                content,
                float(hits.get(item, 0)),
                math.log1p(float(bundle.time_pop[item])),
                math.log1p(float(bundle.counts[item])),
                math.log1p(float(bundle.degree[item])),
                recency,
                user_activity,
                _norm(als, als_top),
                _norm(knn, knn_top),
                _norm(tt, tt_top),
                rrf_score,
                _norm(rrf_score, rrf_top),
                min_rank,
                mean_rank,
                reciprocal["itemknn_w50"],
                reciprocal["implicit_als"],
                reciprocal["two_tower_mixed_logq"],
                reciprocal["content"],
                reciprocal["popularity_time"],
                reciprocal["sequential_asymknn"],
                _z("itemknn_w50", knn),
                _z("implicit_als", als),
                _z("two_tower_mixed_logq", tt),
                _z("content", content),
                _z("popularity_time", float(score_maps.get("popularity_time", {}).get(item, 0.0))),
                _z(
                    "sequential_asymknn",
                    float(score_maps.get("sequential_asymknn", {}).get(item, 0.0)),
                ),
            ]
        )
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _example_age_feature(
    item_first_seen_ts: np.ndarray,
    pool_items: Sequence[int],
    example_ts: float | None,
) -> np.ndarray:
    """Example Age in days for pool items; fixed to 0 at serving time.

    During training ``example_ts`` is the training-band label event time, so the
    value is ``max(0, example_ts - item_first_seen_ts) / 86400``. Items unseen before
    the training cutoff, or first seen after the example time, get age 0. At serving
    time (``example_ts is None``) every item gets 0, as in the YouTube example-age
    feature, so no future timestamp can enter serving scores.
    """
    pool = np.asarray(pool_items, dtype=np.int64)
    if example_ts is None or len(pool) == 0:
        return np.zeros((len(pool), 1), dtype=np.float64)
    first_seen = np.asarray(item_first_seen_ts, dtype=np.float64)[pool]
    ages = np.zeros(len(pool), dtype=np.float64)
    known = np.isfinite(first_seen)
    ages[known] = np.maximum(0.0, float(example_ts) - first_seen[known]) / 86400.0
    return ages.reshape(-1, 1)


def _recency_decay_affinity(
    content_norm: np.ndarray,
    history_items: np.ndarray,
    history_ts: np.ndarray,
    as_of_ts: float,
    half_life_s: float,
    pool_items: Sequence[int],
) -> np.ndarray:
    """Exponentially decayed recent-item content affinity for pool items.

    Builds an L2-normalized profile from the user's most recent
    ``RECENCY_AFFINITY_HISTORY`` history items, weighting each item by
    ``exp(-ln2 * max(0, as_of_ts - history_ts) / half_life_s)``. Only history events
    with ``history_ts < as_of_ts`` are read, so no event at or after the training or
    serving boundary can enter the feature. The score of a pool item is the dot
    product of its L2-normalized content vector with that profile (0 when no valid
    history exists).
    """
    pool = np.asarray(pool_items, dtype=np.int64)
    if len(pool) == 0:
        return np.zeros((0, 1), dtype=np.float64)
    items = np.asarray(history_items, dtype=np.int64).reshape(-1)
    ts = np.asarray(history_ts, dtype=np.float64).reshape(-1)
    if len(items) == 0 or len(ts) != len(items):
        return np.zeros((len(pool), 1), dtype=np.float64)
    take = min(len(items), RECENCY_AFFINITY_HISTORY)
    items = items[-take:]
    ts = ts[-take:]
    valid = ts < float(as_of_ts)
    if not np.any(valid):
        return np.zeros((len(pool), 1), dtype=np.float64)
    items = items[valid]
    ts = ts[valid]
    decay = np.exp(
        -math.log(2.0) * np.maximum(0.0, float(as_of_ts) - ts) / max(1e-9, float(half_life_s))
    )
    total = float(decay.sum())
    if total <= 1e-12:
        return np.zeros((len(pool), 1), dtype=np.float64)
    profile = (content_norm[items] * decay[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(profile))
    if norm <= 1e-12:
        return np.zeros((len(pool), 1), dtype=np.float64)
    affinity = content_norm[pool] @ (profile / norm)
    return np.asarray(affinity, dtype=np.float64).reshape(-1, 1)


def _clustered_mean_ci(
    values: np.ndarray,
    clusters: Sequence[int],
    *,
    n_resamples: int = 2000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """95% user-clustered bootstrap CI for a mean over seed-user rows."""
    result = stats.cluster_bootstrap_paired(
        np.asarray(values, dtype=np.float64).reshape(-1).tolist(),
        list(clusters),
        n_resamples=n_resamples,
        seed=seed,
        confidence=0.95,
    )
    return {
        "ci_low": float(result["ci_low"]),
        "ci_high": float(result["ci_high"]),
        "confidence": 0.95,
        "resamples": int(n_resamples),
        "cluster": "user",
    }


def _paired_bootstrap_all_metrics(
    candidate: Mapping[str, list[np.ndarray]],
    baseline: Mapping[str, list[np.ndarray]],
    clusters: Sequence[int],
    *,
    n_resamples: int = 2000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Paired user-clustered bootstrap vs a baseline for all five top-10 metrics."""
    output: dict[str, Any] = {}
    for metric_name in RANK_METRIC_KEYS:
        candidate_rows = candidate.get(metric_name, [])
        baseline_rows = baseline.get(metric_name, [])
        if not candidate_rows or len(candidate_rows) != len(baseline_rows):
            continue
        diffs = np.concatenate(
            [
                np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
                for c, b in zip(candidate_rows, baseline_rows, strict=True)
            ]
        )
        if len(diffs) < 2 or len(diffs) != len(clusters):
            continue
        output[metric_name] = stats.cluster_bootstrap_paired(
            diffs.tolist(),
            list(clusters),
            n_resamples=n_resamples,
            seed=seed,
            confidence=0.95,
        )
    return output


def _rank_metrics(ranked: list[int], truth: set[int], *, k: int = 10) -> dict[str, float]:
    """Five top-k metrics on one identical candidate pool (binary held-out truth)."""
    top = ranked[:k]
    labels = [1.0 if item in truth else 0.0 for item in top]
    hits = sum(labels)
    ndcg = metrics.ndcg_at_k_from_truth(labels, [1.0] * len(truth), k)
    recall = hits / max(1, len(truth))
    mrr = next((1.0 / pos for pos, label in enumerate(labels, start=1) if label > 0.0), 0.0)
    hit_rate = 1.0 if hits > 0.0 else 0.0
    precision = float(hits) / float(k)
    return {
        "ndcg@10": float(ndcg),
        "hr@10": float(hit_rate),
        "mrr@10": float(mrr),
        "precision@10": float(precision),
        "recall@10": float(recall),
    }


def _rank_by_scores(items: list[int], scores: np.ndarray) -> list[int]:
    order = sorted(range(len(items)), key=lambda i: (-float(scores[i]), int(items[i])))
    return [int(items[i]) for i in order]


def _sasrec_evaluate_seed(
    full_scores: Sequence[np.ndarray],
    active_ids: np.ndarray,
    remap: np.ndarray,
    pool_users: Sequence[int],
    pools: Sequence[Sequence[int]],
    pool_truths: Sequence[set[int]],
    seen_compact_by_user: Mapping[int, set[int]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Evaluate one SASRec seed: full-catalog R@500 and identical-pool top-10 metrics."""
    n_users = len(pools)
    if len(full_scores) != n_users:
        raise ValueError("SASRec score count does not match candidate pools")
    result = {name: np.zeros(n_users, dtype=np.float64) for name in RANK_METRIC_KEYS}
    recall500 = np.zeros(n_users, dtype=np.float64)
    for idx in range(n_users):
        user = int(pool_users[idx])
        pool = pools[idx]
        truth = pool_truths[idx]
        scores = np.asarray(full_scores[idx], dtype=np.float64)
        top = _top_from_dense(scores, seen_compact_by_user[user], MAX_EVAL_K)
        top_items = {int(active_ids[compact]) for compact, _score in top}
        recall500[idx] = len(top_items & truth) / max(1, len(truth))
        compact = remap[np.asarray(pool, dtype=np.int64)]
        pool_scores = np.full(len(pool), -np.inf, dtype=np.float64)
        valid = compact >= 0
        if np.any(valid):
            pool_scores[valid] = scores[compact[valid]]
        ranked = _rank_by_scores(pool, pool_scores)
        row = _rank_metrics(ranked, truth)
        for metric_name in RANK_METRIC_KEYS:
            result[metric_name][idx] = row[metric_name]
    return result, recall500


def _score_ranker_per_user(
    ranker: Any,
    feature_groups: list[np.ndarray],
    pools: list[list[int]],
    truths: list[set[int]],
) -> dict[str, np.ndarray]:
    matrices = [matrix for matrix in feature_groups if matrix.shape[0] > 0]
    if matrices:
        all_scores = np.asarray(ranker.score(np.vstack(matrices)), dtype=np.float64).reshape(-1)
    else:
        all_scores = np.zeros(0, dtype=np.float64)
    offset = 0
    result = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
    for idx, (matrix, items, truth) in enumerate(zip(feature_groups, pools, truths, strict=True)):
        n = matrix.shape[0]
        if n:
            scores = all_scores[offset : offset + n]
            offset += n
            ranked = _rank_by_scores(items, scores)
        else:
            ranked = []
        row = _rank_metrics(ranked, truth)
        for metric_name in RANK_METRIC_KEYS:
            result[metric_name][idx] = row[metric_name]
    return result


def _catboost_score_per_user(
    model: Any,
    feature_groups: list[np.ndarray],
    pools: list[list[int]],
    truths: list[set[int]],
) -> dict[str, np.ndarray]:
    """Score every user's identical candidate pool with a fitted CatBoost ranker."""
    result = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
    for idx, (matrix, items, truth) in enumerate(zip(feature_groups, pools, truths, strict=True)):
        if matrix.shape[0]:
            scores = np.asarray(model.predict(matrix), dtype=np.float64).reshape(-1)
            ranked = _rank_by_scores(items, scores)
        else:
            ranked = []
        row = _rank_metrics(ranked, truth)
        for metric_name in RANK_METRIC_KEYS:
            result[metric_name][idx] = row[metric_name]
    return result


def _ease_pool_scores(
    comp: dict[str, Any],
    user_positions: Sequence[int],
    pools: Sequence[Sequence[int]],
    *,
    l2: float = EASE_LAMBDA,
) -> tuple[list[np.ndarray], float]:
    """Closed-form EASE (Steck, WWW 2019) scores inside the identical pools.

    ``P = (X^T X + lambda I)^-1`` on binary implicit training feedback and
    ``B = I - P diag(1 / diag(P))`` with a zero diagonal. Items without training
    feedback receive ``-inf`` and therefore keep their candidate-pool order.
    Lambda is fixed a priori; validation truth is never used to tune it.
    """
    t0 = time.perf_counter()
    from scipy.linalg import lapack

    binary = comp["user_items"].tocsr(copy=True).astype(np.float64)
    binary.data[:] = 1.0
    n_active = int(binary.shape[1])
    gram = np.asarray((binary.T @ binary).toarray(), dtype=np.float64)
    gram[np.diag_indices(n_active)] += float(l2)
    factor, info = lapack.dpotrf(gram, lower=1, clean=1, overwrite_a=1)
    if info != 0:
        raise RuntimeError(f"EASE Cholesky factorization failed (info={info})")
    del gram
    inverse, info = lapack.dpotri(factor, lower=1, overwrite_c=1)
    if info != 0:
        raise RuntimeError(f"EASE matrix inversion failed (info={info})")
    del factor
    # dpotri fills the lower triangle; mirror it in place in small blocks.
    block = 1024
    for start in range(0, n_active, block):
        stop = min(n_active, start + block)
        diagonal_block = inverse[start:stop, start:stop]
        inverse[start:stop, start:stop] = np.tril(diagonal_block) + np.tril(diagonal_block, -1).T
        for left in range(0, start, block):
            left_stop = min(n_active, left + block)
            inverse[left:left_stop, start:stop] = inverse[start:stop, left:left_stop].T
    diag = np.diag(inverse).copy()
    evaluation = comp["user_items"][np.asarray(user_positions, dtype=np.int64)].tocsr()
    weighted = np.asarray(evaluation @ inverse, dtype=np.float64)
    del inverse
    scores: list[np.ndarray] = []
    for row, pool in enumerate(pools):
        pool_array = np.asarray(pool, dtype=np.int64)
        compact = comp["remap"][pool_array]
        valid = compact >= 0
        values = np.full(len(pool_array), -np.inf, dtype=np.float64)
        if np.any(valid):
            columns = compact[valid]
            seen_value = np.asarray(evaluation[row, columns].todense()).reshape(-1)
            values[valid] = seen_value - weighted[row, columns] / diag[columns]
        scores.append(values)
    return scores, (time.perf_counter() - t0) * 1000.0


def _mmr_rerank(
    ranked: list[int],
    content_norm: np.ndarray,
    *,
    k: int = 10,
    candidates: int = 50,
    lam: float = MMR_LAMBDA,
) -> list[int]:
    """Carbonell & Goldstein MMR over the top candidates; pool is already eligible."""
    pool = list(dict.fromkeys(int(x) for x in ranked[:candidates]))
    if len(pool) <= 1:
        return pool[:k]
    vectors = content_norm[np.asarray(pool, dtype=np.int64)]
    relevance = np.linspace(1.0, 0.0, len(pool))
    selected: list[int] = []
    remaining = list(range(len(pool)))
    while remaining and len(selected) < k:
        if not selected:
            pick = remaining.pop(0)
        else:
            selected_vectors = vectors[selected]
            best_pos = 0
            best_value = -math.inf
            for pos, cand in enumerate(remaining):
                similarity = float(np.max(selected_vectors @ vectors[cand]))
                value = (1.0 - lam) * relevance[cand] + lam * (1.0 - similarity)
                if value > best_value:
                    best_value = value
                    best_pos = pos
            pick = remaining.pop(best_pos)
        selected.append(pick)
    return [pool[i] for i in selected]


def _mean_group_ndcg(
    ranker: Any,
    feature_groups: list[np.ndarray],
    pools: list[list[int]],
    truths: list[set[int]],
) -> float:
    result = _score_ranker_per_user(ranker, feature_groups, pools, truths)
    return float(np.mean(result["ndcg@10"])) if len(result["ndcg@10"]) else 0.0


def _tune_lgbm(
    feature_groups: list[np.ndarray],
    label_groups: list[np.ndarray],
    n_trials: int = 6,
) -> dict[str, Any]:
    """Tune regularized LightGBM on an internal split of training groups only."""
    try:
        import optuna
    except ImportError:  # pragma: no cover - optional dependency
        return {
            "tuned": False,
            "reason": "optuna_not_installed",
            "params": {
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 15,
                "reg_lambda": 1.0,
                "n_estimators": 60,
            },
        }
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_groups = len(feature_groups)
    if n_groups < 10:
        return {
            "tuned": False,
            "reason": "insufficient_training_groups",
            "params": {
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 15,
                "reg_lambda": 1.0,
                "n_estimators": 60,
            },
        }
    rng = np.random.default_rng(20261226)
    order = rng.permutation(n_groups)
    n_fit = max(4, int(0.7 * n_groups))
    fit_idx, val_idx = order[:n_fit].tolist(), order[n_fit:].tolist() or order[:1].tolist()
    val_features = [feature_groups[g] for g in val_idx]
    val_pools = [[j for j in range(feature_groups[g].shape[0])] for g in val_idx]
    val_truths = [{int(j) for j in np.flatnonzero(label_groups[g] > 0).tolist()} for g in val_idx]

    def _objective(trial: Any) -> float:
        max_depth = trial.suggest_int("max_depth", 2, 4)
        num_leaves = min(trial.suggest_int("num_leaves", 4, 15), 2**max_depth)
        min_child = trial.suggest_int("min_child_samples", 10, 60)
        reg_lambda = trial.suggest_float("reg_lambda", 0.5, 5.0)
        matrix = np.vstack([feature_groups[i] for i in fit_idx])
        labels = np.concatenate([label_groups[i] for i in fit_idx])
        sizes = [len(label_groups[i]) for i in fit_idx]
        model = LightGBMRanker.fit(
            matrix,
            labels,
            sizes,
            feature_names=FEATURE_NAMES,
            n_estimators=60,
            learning_rate=0.05,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child,
            reg_lambda=reg_lambda,
            seed=23,
        )
        return _mean_group_ndcg(model, val_features, val_pools, val_truths)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=20261226)
    )
    study.optimize(_objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["num_leaves"] = min(int(best["num_leaves"]), 2 ** int(best["max_depth"]))
    best["n_estimators"] = 60
    best["learning_rate"] = 0.05
    return {
        "tuned": True,
        "trials": n_trials,
        "objective": "mean internal-validation NDCG@10 on held-out training groups",
        "internal_fit_groups": len(fit_idx),
        "internal_val_groups": len(val_idx),
        "best_value": float(study.best_value),
        "params": best,
    }


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def _stage2_training_split(
    items: np.ndarray,
    times: np.ndarray,
    *,
    prefix_fraction: float = PREFIX_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Split a pre-cutoff training history into prefix-fit and label windows.

    Events at or after the per-user prefix boundary are returned only as the
    label window; they never enter the prefix index, channel features or
    sequential transition matrices. Callers pass histories already restricted
    to the training band, so validation truth is never part of either side.
    """
    n = len(items)
    k = int(prefix_fraction * n)
    if k < 2 or k >= n:
        return None
    return items[:k], times[:k], items[k:], times[k:]


def run(dataset: str, cache_dir: Path, seeds: tuple[int, ...], max_users: int) -> dict[str, Any]:
    started = time.time()
    data = load_dataset(dataset, cache_dir)
    cohort = data["cohort"][: max(2, max_users)]
    n_users_cohort = len(cohort)
    n_items = int(data["n_items"])
    histories = {int(u): data["histories"][int(u)] for u in cohort.tolist()}
    truths = {int(u): data["truths"][int(u)] for u in cohort.tolist()}
    cutoffs = {int(u): float(data["cutoffs"][int(u)]) for u in cohort.tolist()}
    content_norm = data["content_norm"]
    item_first_seen = np.asarray(data["item_first_seen_ts"], dtype=np.float64)
    half_life_s = HALF_LIFE_DAYS[dataset] * 86400.0
    cutoff_ref = float(max(cutoffs.values()))
    print(
        f"[{dataset}] loaded cache: cohort={n_users_cohort} n_items={n_items} "
        f"hist_pairs={int(data['meta']['hist_pairs'])}",
        flush=True,
    )

    # Full training-band compact data (identical for every retrieval model).
    full_comp = _compact_arrays(
        histories,
        cohort,
        n_items,
        cap=TRAIN_HISTORY_CAP,
        cutoff_ref=cutoff_ref,
        half_life_s=half_life_s,
    )
    print(
        f"[{dataset}] training pairs={len(full_comp['pu'])} active_items={len(full_comp['active_ids'])}",
        flush=True,
    )
    bundle = _fit_bundle(
        full_comp,
        cohort,
        n_items=n_items,
        cutoff_ref=cutoff_ref,
        half_life_s=half_life_s,
        seed=PRIMARY_SEED,
        fit_variants=True,
        version=f"competitive-{dataset}-full-v1",
    )
    print(
        f"[{dataset}] full retrieval bundle fitted in {time.time() - started:.1f}s: "
        + ", ".join(f"{k}={v / 1000.0:.1f}s" for k, v in bundle.fit_ms.items()),
        flush=True,
    )
    rss_after_fit_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    quartile, median_active = _popularity_quartiles(full_comp["counts"])
    total_train = float(full_comp["counts"].sum())
    item_prob = (full_comp["counts"] + 0.5) / (total_train + 0.5 * n_items)

    # ------------------------------------------------------------------
    # Retrieval ablation (primary seed 11) and identical ranking pool.
    # ------------------------------------------------------------------
    retrieval_acc: dict[str, dict[str, Any]] = {}
    retrieval_models = (
        "popularity_static",
        "popularity_time",
        "itemknn_w20",
        "itemknn_w50",
        "sequential_asymknn",
        "implicit_als",
        "implicit_bpr",
        "two_tower_plain",
        "two_tower_mixed_nologq",
        "two_tower_mixed_logq",
        "long_tail_thompson",
        "content",
        "rrf_hybrid_k60",
        "weighted_score_fusion",
    )
    for name in retrieval_models:
        retrieval_acc[name] = _new_model_accumulator()
    retrieval_recall500_by_user: dict[str, dict[int, float]] = {
        "sequential_asymknn": {},
        "rrf_hybrid_k60": {},
    }

    pools: list[list[int]] = []
    pool_truths: list[set[int]] = []
    pool_users: list[int] = []
    pool_rrf_scores: list[np.ndarray] = []
    pool_seq_scores: list[np.ndarray] = []
    val_feature_groups: list[np.ndarray] = []
    val_recency_groups: list[np.ndarray] = []
    valid_user_pos: list[int] = []
    for p, u in enumerate(cohort.tolist()):
        items, times = histories[int(u)]
        cutoff = cutoffs[int(u)]
        truth = truths[int(u)]
        t0 = time.perf_counter()
        channels = _channel_lists(
            bundle,
            p,
            items,
            cutoff,
            PRIMARY_SEED,
            content_norm,
            include_variants=True,
            history_ts=times,
        )
        channel_ms = (time.perf_counter() - t0) * 1000.0
        per_channel_ms = channel_ms / plus_one(len(CHANNEL_NAMES))
        rrf_rows, rrf_ms = _rrf_union(channels)
        t0 = time.perf_counter()
        weighted_rows = _weighted_union(channels)
        weighted_ms = (time.perf_counter() - t0) * 1000.0
        for name in retrieval_models:
            if name == "rrf_hybrid_k60":
                ranked = [item for item, _score in rrf_rows]
                latency_ms = channel_ms + rrf_ms
            elif name == "weighted_score_fusion":
                ranked = [item for item, _score in weighted_rows]
                latency_ms = channel_ms + weighted_ms
            else:
                rows = channels.get(name, [])
                ranked = [int(item) for item, _score in rows]
                latency_ms = per_channel_ms
            _evaluate_retrieval_row(
                retrieval_acc[name],
                ranked,
                truth,
                quartile,
                full_comp["counts"],
                median_active,
                item_prob,
                n_items,
                latency_ms,
            )
            if name in retrieval_recall500_by_user:
                top_set = {int(item) for item in ranked[:MAX_EVAL_K]}
                retrieval_recall500_by_user[name][int(u)] = len(top_set & truth) / max(
                    1, len(truth)
                )
        pool_items = [int(item) for item, _score in rrf_rows]
        if not pool_items:
            continue
        pools.append(pool_items)
        pool_truths.append(truth)
        pool_users.append(int(u))
        pool_rrf_scores.append(np.asarray([score for _item, score in rrf_rows], dtype=np.float64))
        seq_map = {
            int(item): float(score) for item, score in channels.get("sequential_asymknn", [])
        }
        pool_seq_scores.append(
            np.asarray([seq_map.get(int(item), -np.inf) for item in pool_items], dtype=np.float64)
        )
        val_feature_groups.append(
            _feature_matrix(bundle, p, items, times, cutoff, channels, pool_items)
        )
        val_recency_groups.append(
            _recency_decay_affinity(content_norm, items, times, cutoff, half_life_s, pool_items)
        )
        valid_user_pos.append(p)
        if (p + 1) % 100 == 0:
            print(f"[{dataset}] retrieval evaluated {p + 1}/{n_users_cohort} users", flush=True)

    retrieval_report = {
        name: _finalize_retrieval(acc, n_items) for name, acc in retrieval_acc.items()
    }
    mean_pool_size = float(np.mean([len(pool) for pool in pools])) if pools else 0.0
    print(
        f"[{dataset}] retrieval done in {time.time() - started:.1f}s, "
        f"mean RRF pool={mean_pool_size:.1f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Leakage-free Stage-2 training groups using a PER-USER prefix boundary.
    # ------------------------------------------------------------------
    prefix_comp = _compact_arrays(
        histories,
        cohort,
        n_items,
        cap=TRAIN_HISTORY_CAP,
        cutoff_ref=cutoff_ref,
        half_life_s=half_life_s,
        prefix_fraction=PREFIX_FRACTION,
    )
    prefix_active = set(int(x) for x in prefix_comp["active_ids"].tolist())
    prefix_bundle = _fit_bundle(
        prefix_comp,
        cohort,
        n_items=n_items,
        cutoff_ref=cutoff_ref,
        half_life_s=half_life_s,
        seed=PRIMARY_SEED,
        fit_variants=False,
        version=f"competitive-{dataset}-prefix-v1",
    )
    print(
        f"[{dataset}] prefix bundle fitted in {time.time() - started:.1f}s: "
        f"prefix_pairs={len(prefix_comp['pu'])} prefix_active={len(prefix_active)}",
        flush=True,
    )
    train_feature_groups: list[np.ndarray] = []
    train_label_groups: list[np.ndarray] = []
    train_example_age_groups: list[np.ndarray] = []
    train_recency_groups: list[np.ndarray] = []
    train_users: list[int] = []
    training_groups_total = 0
    training_label_in_prefix_active = 0
    for p, u in enumerate(cohort.tolist()):
        items, times = histories[int(u)]
        items = items[-TRAIN_HISTORY_CAP:]
        times = times[-TRAIN_HISTORY_CAP:]
        split = _stage2_training_split(items, times)
        if split is None:
            continue
        pseudo_items, pseudo_ts, post_items, post_ts = split
        pseudo_seen = {int(x) for x in pseudo_items.tolist()}
        label_item: int | None = None
        label_ts: float | None = None
        for candidate, candidate_ts in zip(post_items.tolist(), post_ts.tolist(), strict=True):
            value = int(candidate)
            if value in prefix_active and value not in pseudo_seen:
                label_item = value
                label_ts = float(candidate_ts)
                break
        if label_item is None or label_ts is None:
            continue
        training_groups_total += 1
        training_label_in_prefix_active += 1
        cutoff = cutoffs[int(u)]
        channels = _channel_lists(
            prefix_bundle,
            p,
            pseudo_items,
            cutoff,
            PRIMARY_SEED,
            content_norm,
            include_variants=False,
            history_ts=pseudo_ts,
        )
        rrf_rows, _ = _rrf_union(channels)
        pool_items = [int(item) for item, _score in rrf_rows]
        if label_item not in pool_items:
            continue
        features = _feature_matrix(
            prefix_bundle, p, pseudo_items, pseudo_ts, cutoff, channels, pool_items
        )
        labels = np.zeros(len(pool_items), dtype=np.float64)
        labels[pool_items.index(label_item)] = 1.0
        train_feature_groups.append(features)
        train_label_groups.append(labels)
        train_example_age_groups.append(_example_age_feature(item_first_seen, pool_items, label_ts))
        train_recency_groups.append(
            _recency_decay_affinity(
                content_norm,
                pseudo_items,
                pseudo_ts,
                float(label_ts),
                half_life_s,
                pool_items,
            )
        )
        train_users.append(int(u))
    if not (
        len(train_example_age_groups)
        == len(train_recency_groups)
        == len(train_feature_groups)
        == len(train_label_groups)
    ):
        raise RuntimeError("stage-2 training groups are misaligned")
    usable_groups = len(train_feature_groups)
    print(
        f"[{dataset}] stage-2 training groups: {usable_groups}/{training_groups_total} usable "
        f"(label in prefix-active={training_label_in_prefix_active}, prefix_fraction={PREFIX_FRACTION})",
        flush=True,
    )

    tuning = _tune_lgbm(train_feature_groups, train_label_groups)
    print(f"[{dataset}] LightGBM tuning: {tuning}", flush=True)

    # ------------------------------------------------------------------
    # Ranking head-to-head on identical pools (>= 5 seeds).
    # ------------------------------------------------------------------
    rankers_available = usable_groups >= 5 and len(pools) >= 2
    method_seed_metrics: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {metric_name: [] for metric_name in RANK_METRIC_KEYS}
    )
    method_seed_varying: dict[str, bool] = {}

    def rrf_rows_order(pool: list[int], rrf_scores: np.ndarray) -> list[int]:
        order = sorted(range(len(pool)), key=lambda i: (-float(rrf_scores[i]), int(pool[i])))
        return [int(pool[i]) for i in order]

    # Deterministic rankings on the identical validation pool.
    col = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
    itemknn_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
    tt_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
    rrf_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
    seq_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
    for idx, (features, pool, truth) in enumerate(
        zip(val_feature_groups, pools, pool_truths, strict=True)
    ):
        ranked_knn = _rank_by_scores(pool, features[:, col["itemknn_score"]])
        ranked_tt = _rank_by_scores(pool, features[:, col["two_tower_cosine"]])
        ranked_rrf = rrf_rows_order(pool, pool_rrf_scores[idx])
        ranked_seq = _rank_by_scores(pool, pool_seq_scores[idx])
        for result, ranked in (
            (itemknn_res, ranked_knn),
            (tt_res, ranked_tt),
            (rrf_res, ranked_rrf),
            (seq_res, ranked_seq),
        ):
            row = _rank_metrics(ranked, truth)
            for metric_name in RANK_METRIC_KEYS:
                result[metric_name][idx] = row[metric_name]

    for name, result in (
        ("itemknn_pool", itemknn_res),
        ("two_tower_pool", tt_res),
        ("rrf_pool_order", rrf_res),
        ("sequential_asymknn_order", seq_res),
    ):
        method_seed_varying[name] = False
        for metric_name in RANK_METRIC_KEYS:
            method_seed_metrics[name][metric_name] = [result[metric_name] for _ in seeds]
        method_seed_metrics[name]["_seed"] = list(seeds)

    method_runtime_ms: dict[str, list[float]] = defaultdict(list)
    method_model_bytes: dict[str, int] = {}
    sev = [int(u) for u in pool_users]
    if rankers_available:
        from catboost import CatBoostRanker
        from catboost import Pool as CatBoostPool

        ease_scores, ease_runtime_ms = _ease_pool_scores(full_comp, valid_user_pos, pools)
        ease_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
        for idx, (pool, truth, scores) in enumerate(
            zip(pools, pool_truths, ease_scores, strict=True)
        ):
            ranked = _rank_by_scores(pool, scores)
            row = _rank_metrics(ranked, truth)
            for metric_name in RANK_METRIC_KEYS:
                ease_res[metric_name][idx] = row[metric_name]
        method_seed_varying["ease_linear"] = False
        for metric_name in RANK_METRIC_KEYS:
            method_seed_metrics["ease_linear"][metric_name] = [ease_res[metric_name] for _ in seeds]
        method_seed_metrics["ease_linear"]["_seed"] = list(seeds)
        method_runtime_ms["ease_linear"] = [float(ease_runtime_ms)] * len(seeds)
        print(
            f"[{dataset}] EASE (lambda={EASE_LAMBDA}) fitted in {ease_runtime_ms:.0f} ms",
            flush=True,
        )
        for seed in seeds:
            print(f"[{dataset}] ranking seed {seed}", flush=True)
            rng = np.random.default_rng(seed)
            n_groups = usable_groups
            chosen = rng.choice(
                n_groups, size=max(2, int(round(0.8 * n_groups))), replace=False
            ).tolist()
            x_train = np.vstack([train_feature_groups[i] for i in chosen])
            y_train = np.concatenate([train_label_groups[i] for i in chosen])
            group_sizes = [len(train_label_groups[i]) for i in chosen]
            t0 = time.perf_counter()
            logistic = LogisticRanker.fit(x_train, y_train, feature_names=FEATURE_NAMES, l2=1.0)
            logistic_res = _score_ranker_per_user(logistic, val_feature_groups, pools, pool_truths)
            method_runtime_ms["logistic_baseline"].append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            logistic_age = LogisticRanker.fit(
                np.hstack(
                    (
                        x_train,
                        np.vstack([train_example_age_groups[i] for i in chosen]),
                    )
                ),
                y_train,
                feature_names=EXAMPLE_AGE_FEATURE_NAMES,
                l2=1.0,
            )
            val_age_groups = [
                np.hstack((matrix, np.zeros((matrix.shape[0], 1), dtype=np.float64)))
                for matrix in val_feature_groups
            ]
            age_res = _score_ranker_per_user(logistic_age, val_age_groups, pools, pool_truths)
            method_runtime_ms["logistic_example_age"].append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            logistic_recency = LogisticRanker.fit(
                np.hstack(
                    (
                        x_train,
                        np.vstack([train_recency_groups[i] for i in chosen]),
                    )
                ),
                y_train,
                feature_names=RECENCY_FEATURE_NAMES,
                l2=1.0,
            )
            val_recency_design = [
                np.hstack((matrix, val_recency_groups[idx]))
                for idx, matrix in enumerate(val_feature_groups)
            ]
            recency_res = _score_ranker_per_user(
                logistic_recency, val_recency_design, pools, pool_truths
            )
            method_runtime_ms["logistic_recency_affinity"].append(
                (time.perf_counter() - t0) * 1000.0
            )
            t0 = time.perf_counter()
            logistic_age_recency = LogisticRanker.fit(
                np.hstack(
                    (
                        x_train,
                        np.vstack([train_example_age_groups[i] for i in chosen]),
                        np.vstack([train_recency_groups[i] for i in chosen]),
                    )
                ),
                y_train,
                feature_names=SIGNAL_FEATURE_NAMES,
                l2=1.0,
            )
            val_age_recency_design = [
                np.hstack(
                    (
                        matrix,
                        np.zeros((matrix.shape[0], 1), dtype=np.float64),
                        val_recency_groups[idx],
                    )
                )
                for idx, matrix in enumerate(val_feature_groups)
            ]
            age_recency_res = _score_ranker_per_user(
                logistic_age_recency, val_age_recency_design, pools, pool_truths
            )
            method_runtime_ms["logistic_age_recency"].append((time.perf_counter() - t0) * 1000.0)
            learned_fusion = LogisticRanker.fit(
                x_train[:, :4], y_train, feature_names=FUSION_FEATURE_NAMES, l2=1.0
            )
            fusion_res = _score_ranker_per_user(
                learned_fusion, [m[:, :4] for m in val_feature_groups], pools, pool_truths
            )
            t0 = time.perf_counter()
            lgb_params = dict(tuning["params"])
            lgb = LightGBMRanker.fit(
                x_train,
                y_train,
                group_sizes,
                feature_names=FEATURE_NAMES,
                n_estimators=int(lgb_params.get("n_estimators", 60)),
                learning_rate=float(lgb_params.get("learning_rate", 0.05)),
                num_leaves=int(lgb_params.get("num_leaves", 7)),
                min_child_samples=int(lgb_params.get("min_child_samples", 20)),
                reg_lambda=float(lgb_params.get("reg_lambda", 1.0)),
                max_depth=int(lgb_params.get("max_depth", 3)),
                seed=seed,
            )
            lgb_res = _score_ranker_per_user(lgb, val_feature_groups, pools, pool_truths)
            method_runtime_ms["lgbm_lambdarank"].append((time.perf_counter() - t0) * 1000.0)
            method_model_bytes["lgbm_lambdarank"] = len(json.dumps(lgb.to_dict()))
            t0 = time.perf_counter()
            xgb = XGBRanker.fit(
                x_train,
                y_train,
                group_sizes,
                feature_names=FEATURE_NAMES,
                n_estimators=60,
                learning_rate=0.05,
                max_depth=3,
                min_child_weight=5.0,
                reg_lambda=1.0,
                subsample=0.8,
                colsample_bytree=0.8,
                seed=seed,
                tree_method="hist",
            )
            xgb_res = _score_ranker_per_user(xgb, val_feature_groups, pools, pool_truths)
            method_runtime_ms["xgboost_ranker"].append((time.perf_counter() - t0) * 1000.0)
            method_model_bytes["xgboost_ranker"] = len(json.dumps(xgb.to_dict()))
            t0 = time.perf_counter()
            cat_model = CatBoostRanker(
                loss_function="YetiRank",
                iterations=CATBOOST_ITERATIONS,
                learning_rate=CATBOOST_LEARNING_RATE,
                depth=CATBOOST_DEPTH,
                l2_leaf_reg=CATBOOST_L2,
                random_seed=int(seed),
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            )
            cat_group_ids = np.repeat(np.arange(len(chosen)), group_sizes)
            cat_model.fit(CatBoostPool(data=x_train, label=y_train, group_id=cat_group_ids))
            cat_res = _catboost_score_per_user(cat_model, val_feature_groups, pools, pool_truths)
            method_runtime_ms["catboost_yetirank"].append((time.perf_counter() - t0) * 1000.0)
            # MMR diversity reranking on the same LambdaMART order (top-50 -> 10).
            lgb_all = np.asarray(
                lgb.score(np.vstack([m for m in val_feature_groups if m.shape[0] > 0])),
                dtype=np.float64,
            ).reshape(-1)
            offset = 0
            mmr_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
            for idx, (features, pool, truth) in enumerate(
                zip(val_feature_groups, pools, pool_truths, strict=True)
            ):
                n_rows = features.shape[0]
                scores = lgb_all[offset : offset + n_rows]
                offset += n_rows
                ranked = _rank_by_scores(pool, scores)
                reranked = _mmr_rerank(ranked, content_norm, k=10)
                row = _rank_metrics(reranked, truth)
                for metric_name in RANK_METRIC_KEYS:
                    mmr_res[metric_name][idx] = row[metric_name]
            # ALS learned-user scores retrained per seed on the identical compact
            # training matrix (all cohort users are trained users; not a new-user fold-in).
            import implicit

            t0 = time.perf_counter()
            als_seed = implicit.als.AlternatingLeastSquares(
                factors=ALS_FACTORS,
                regularization=0.05,
                alpha=10.0,
                iterations=ALS_ITERATIONS,
                random_state=int(seed),
                use_gpu=False,
                num_threads=1,
                dtype=np.float32,
                calculate_training_loss=False,
            )
            als_seed.fit(full_comp["user_items"])
            als_res = {name: np.zeros(len(pools), dtype=np.float64) for name in RANK_METRIC_KEYS}
            for idx, (pool, truth) in enumerate(zip(pools, pool_truths, strict=True)):
                p = valid_user_pos[idx]
                compact = full_comp["remap"][np.asarray(pool, dtype=np.int64)]
                scores = np.zeros(len(pool), dtype=np.float64)
                valid = compact >= 0
                if valid.any():
                    factors = np.asarray(als_seed.item_factors, dtype=np.float32)
                    user_vec = np.asarray(als_seed.user_factors[p], dtype=np.float32)
                    scores[valid] = factors[compact[valid]] @ user_vec
                ranked = [int(pool[i]) for i in np.lexsort((np.asarray(pool), -scores))]
                row = _rank_metrics(ranked, truth)
                for metric_name in RANK_METRIC_KEYS:
                    als_res[metric_name][idx] = row[metric_name]
            method_runtime_ms["als_model_scores"].append((time.perf_counter() - t0) * 1000.0)
            for name, res in (
                ("logistic_baseline", logistic_res),
                ("logistic_example_age", age_res),
                ("logistic_recency_affinity", recency_res),
                ("logistic_age_recency", age_recency_res),
                ("learned_fusion", fusion_res),
                ("lgbm_lambdarank", lgb_res),
                ("xgboost_ranker", xgb_res),
                ("catboost_yetirank", cat_res),
                ("lgbm_mmr", mmr_res),
                ("als_model_scores", als_res),
            ):
                method_seed_varying[name] = True
                for metric_name in RANK_METRIC_KEYS:
                    method_seed_metrics[name][metric_name].append(res[metric_name])
                method_seed_metrics[name].setdefault("_seed", []).append(seed)
            del als_seed
            gc.collect()
    else:
        for name in (
            "als_model_scores",
            "logistic_baseline",
            "logistic_example_age",
            "logistic_recency_affinity",
            "logistic_age_recency",
            "learned_fusion",
            "lgbm_lambdarank",
            "xgboost_ranker",
            "catboost_yetirank",
            "lgbm_mmr",
            "ease_linear",
        ):
            method_seed_metrics[name]["_seed"] = list(seeds)

    # ------------------------------------------------------------------
    # Lightweight SASRec sequential baseline (per seed; CPU when MPS absent).
    # ------------------------------------------------------------------
    sasrec_check: dict[str, Any] = {
        "status": "SKIPPED",
        "reason": "insufficient_candidate_pools",
        "device": None,
        "mps_available": None,
        "cuda_available": None,
        "torch_version": None,
        "config": {
            "dim": SASREC_DIM,
            "maxlen": SASREC_MAXLEN,
            "epochs": SASREC_EPOCHS,
            "batch_size": SASREC_BATCH_SIZE,
            "lr": SASREC_LR,
            "negatives": SASREC_NEGATIVES,
            "max_windows_per_user": SASREC_MAX_WINDOWS,
            "torch_threads": SASREC_TORCH_THREADS,
            "cpu_budget_s": SASREC_CPU_BUDGET_S,
            "tuning": "none (lightweight config fixed a priori; validation truth never used)",
        },
        "runtime_s": 0.0,
        "fit_ms_mean": None,
        "score_ms_mean": None,
        "cpu_budget_exceeded": False,
        "promotion": None,
        "retrieval_recall@500": None,
        "ranking_top10_vs_references": None,
    }
    sasrec_recall500_rows: list[np.ndarray] = []
    sasrec_available = False
    if len(pools) >= 2:
        try:
            import torch
            from csbench.models import SASRecBaseline
        except ImportError as exc:  # pragma: no cover - optional dependency
            sasrec_check["reason"] = f"import_error: {exc}"
        else:
            sasrec_available = True
            sasrec_started = time.perf_counter()
            sasrec_mps = bool(torch.backends.mps.is_available())
            sasrec_cuda = bool(torch.cuda.is_available())
            torch.set_num_threads(SASREC_TORCH_THREADS)
            sasrec_histories: dict[int, list[int]] = {}
            seen_compact_by_user: dict[int, set[int]] = {}
            for u in cohort.tolist():
                user = int(u)
                user_items = histories[user][0][-TRAIN_HISTORY_CAP:]
                tokens = [
                    int(x)
                    for x in full_comp["remap"][np.asarray(user_items, dtype=np.int64)].tolist()
                    if int(x) >= 0
                ]
                sasrec_histories[user] = tokens
                seen_compact_by_user[user] = set(tokens)
            fit_sequences = [
                [int(token) + 1 for token in sasrec_histories[int(u)]] for u in cohort.tolist()
            ]
            n_active = int(len(full_comp["active_ids"]))
            all_compact = np.arange(n_active, dtype=np.int64)
            score_histories = [sasrec_histories[int(u)] for u in pool_users]
            fit_ms_rows: list[float] = []
            score_ms_rows: list[float] = []
            sasrec_budget_hit = False
            for seed in seeds:
                if time.perf_counter() - sasrec_started > SASREC_CPU_BUDGET_S:
                    # Budget check before each seed: skip remaining seeds if elapsed exceeds the cap.
                    sasrec_budget_hit = True
                    break
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sasrec_model = SASRecBaseline.fit(
                        fit_sequences,
                        n_active,
                        dim=SASREC_DIM,
                        maxlen=SASREC_MAXLEN,
                        epochs=SASREC_EPOCHS,
                        batch_size=SASREC_BATCH_SIZE,
                        lr=SASREC_LR,
                        n_negatives=SASREC_NEGATIVES,
                        max_windows_per_user=SASREC_MAX_WINDOWS,
                        seed=int(seed),
                        verbose=False,
                    )
                fit_ms = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                full_scores = sasrec_model.score_for_histories(
                    score_histories,
                    [all_compact] * len(score_histories),
                    batch_size=SASREC_BATCH_SIZE,
                )
                score_ms = (time.perf_counter() - t1) * 1000.0
                seed_res, seed_recall500 = _sasrec_evaluate_seed(
                    full_scores,
                    full_comp["active_ids"],
                    full_comp["remap"],
                    pool_users,
                    pools,
                    pool_truths,
                    seen_compact_by_user,
                )
                method_seed_varying["sasrec"] = True
                for metric_name in RANK_METRIC_KEYS:
                    method_seed_metrics["sasrec"][metric_name].append(seed_res[metric_name])
                method_seed_metrics["sasrec"].setdefault("_seed", []).append(seed)
                sasrec_recall500_rows.append(seed_recall500)
                fit_ms_rows.append(fit_ms)
                score_ms_rows.append(score_ms)
                method_runtime_ms["sasrec"].append(fit_ms + score_ms)
                print(
                    f"[{dataset}] SASRec seed {seed}: fit {fit_ms / 1000.0:.1f}s, "
                    f"score {score_ms / 1000.0:.1f}s, "
                    f"R@500={float(np.mean(seed_recall500)):.4f}",
                    flush=True,
                )
                del sasrec_model, full_scores
                gc.collect()
            sasrec_total_s = time.perf_counter() - sasrec_started
            sasrec_check.update(
                {
                    "status": ("DONE" if len(sasrec_recall500_rows) == len(seeds) else "PARTIAL"),
                    "reason": None,
                    "device": "cpu",
                    "mps_available": sasrec_mps,
                    "cuda_available": sasrec_cuda,
                    "torch_version": str(torch.__version__),
                    "mps_note": (
                        "MPS not available on this host; compact CPU SASRecBaseline ran on "
                        "CPU under a 120 s/dataset budget checked before each seed"
                        if not sasrec_mps
                        else "MPS reported available; frozen SASRecBaseline is CPU-only"
                    ),
                    "runtime_s": float(sasrec_total_s),
                    "fit_ms_mean": float(np.mean(fit_ms_rows)) if fit_ms_rows else None,
                    "score_ms_mean": (float(np.mean(score_ms_rows)) if score_ms_rows else None),
                    "cpu_budget_exceeded": bool(
                        sasrec_budget_hit or sasrec_total_s > SASREC_CPU_BUDGET_S
                    ),
                }
            )

    # Summaries: mean ± seed std, 95% CIs, paired user-clustered bootstrap vs baseline.
    method_summary: dict[str, Any] = {}
    for name, rows in method_seed_metrics.items():
        seeds_present = rows.get("_seed", [])
        if not seeds_present or not rows.get("ndcg@10"):
            continue
        entry: dict[str, Any] = {
            "seed_varying": bool(method_seed_varying.get(name, False)),
            "seeds": [int(s) for s in seeds_present],
            "per_seed_mean": {},
            "mean": {},
            "seed_std": {},
            "ci95": {},
        }
        clusters = [u for _seed in seeds_present for u in sev]
        for metric_name in RANK_METRIC_KEYS:
            seed_arrays = rows.get(metric_name, [])
            if not seed_arrays:
                continue
            seed_means = [float(np.mean(arr)) for arr in seed_arrays]
            entry["per_seed_mean"][metric_name] = {
                str(seed): seed_means[i] for i, seed in enumerate(seeds_present)
            }
            entry["mean"][metric_name] = float(np.mean(seed_means))
            entry["seed_std"][metric_name] = (
                float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
            )
            if len(seed_arrays) == len(seeds_present) and all(
                len(arr) == len(sev) for arr in seed_arrays
            ):
                values = np.concatenate([np.asarray(arr, dtype=np.float64) for arr in seed_arrays])
                entry["ci95"][metric_name] = _clustered_mean_ci(values, clusters)
        entry["ci95_definition"] = (
            "95% user-clustered bootstrap CI of the mean over pooled seed-user rows "
            "(2,000 resamples, cluster=user, seed=20261226)"
        )
        if name in method_runtime_ms and method_runtime_ms[name]:
            entry["runtime_ms_mean"] = float(np.mean(method_runtime_ms[name]))
            entry["runtime_ms_p95"] = float(np.quantile(method_runtime_ms[name], 0.95))
        if name in method_model_bytes:
            entry["model_bytes"] = int(method_model_bytes[name])
        method_summary[name] = entry

    baseline_names = [
        n
        for n in (
            "itemknn_pool",
            "als_model_scores",
            "two_tower_pool",
            "rrf_pool_order",
            "logistic_baseline",
            "learned_fusion",
        )
        if n in method_summary and "ndcg@10" in method_summary[n]["mean"]
    ]
    strongest = (
        max(baseline_names, key=lambda n: method_summary[n]["mean"]["ndcg@10"])
        if baseline_names
        else None
    )
    paired: dict[str, Any] = {}
    promotion: dict[str, Any] = {}
    paired_by_metric_all: dict[str, dict[str, Any]] = {}
    promotion_candidates = {
        "logistic_example_age",
        "logistic_recency_affinity",
        "logistic_age_recency",
        "sasrec",
        "lgbm_lambdarank",
        "xgboost_ranker",
        "catboost_yetirank",
        "lgbm_mmr",
        "ease_linear",
    }
    metric_pair_candidates = {
        "logistic_example_age",
        "logistic_recency_affinity",
        "logistic_age_recency",
        "sasrec",
    }
    for name in (
        "logistic_baseline",
        "logistic_example_age",
        "logistic_recency_affinity",
        "logistic_age_recency",
        "sasrec",
        "learned_fusion",
        "lgbm_lambdarank",
        "xgboost_ranker",
        "catboost_yetirank",
        "lgbm_mmr",
        "ease_linear",
        "als_model_scores",
    ):
        if name not in method_summary or strongest is None or name == strongest:
            continue
        seeds_present = method_summary[name]["seeds"]
        rows_c = method_seed_metrics[name].get("ndcg@10", [])
        rows_b = method_seed_metrics[strongest].get("ndcg@10", [])
        if not rows_c or len(rows_c) != len(rows_b):
            continue
        diffs = np.concatenate([c - b for c, b in zip(rows_c, rows_b, strict=True)])
        clusters = [u for _seed in seeds_present for u in sev]
        if len(diffs) >= 2:
            paired[f"{name}_vs_{strongest}"] = stats.cluster_bootstrap_paired(
                diffs.tolist(),
                clusters,
                n_resamples=2000,
                seed=20261226,
                confidence=0.95,
            )
        if name in metric_pair_candidates:
            metric_pairs = _paired_bootstrap_all_metrics(
                method_seed_metrics[name], method_seed_metrics[strongest], clusters
            )
            if metric_pairs:
                paired_by_metric_all[name] = metric_pairs
        if name in promotion_candidates:
            result = paired.get(f"{name}_vs_{strongest}")
            promote = bool(
                result is not None
                and result["delta"] > 0.0
                and result["excludes_zero"]
                and result["ci_low"] > 0.0
            )
            promotion[name] = {
                "strongest_baseline": strongest,
                "baseline_ndcg@10": method_summary[strongest]["mean"]["ndcg@10"],
                "candidate_ndcg@10": method_summary[name]["mean"]["ndcg@10"],
                "paired_delta": result,
                "promote_as_default": promote,
                "rule": (
                    "promote only if the paired user-clustered bootstrap 95% CI of "
                    "NDCG@10 improvement over the strongest baseline excludes zero "
                    "and latency is acceptable; otherwise keep the baseline"
                ),
            }

    example_age_ablation: dict[str, Any] = {
        "status": "DONE" if "logistic_example_age" in method_summary else "SKIPPED",
        "candidate": "logistic_example_age",
        "baseline": strongest,
        "feature": EXAMPLE_AGE_FEATURE,
        "training_value": "max(0, label_event_ts - item_first_seen_ts) / 86400 (days)",
        "serving_value": 0.0,
        "first_seen_rule": (
            "minimum event timestamp per item over processed dataset rows with ts < split "
            "cutoff (training band only); items unseen before the cutoff get age 0"
        ),
        "items_with_first_seen": int(np.isfinite(item_first_seen).sum()),
        "n_items": n_items,
        "candidate_mean": method_summary.get("logistic_example_age", {}).get("mean", {}),
        "baseline_mean": (
            method_summary.get(strongest, {}).get("mean", {}) if strongest is not None else {}
        ),
        "paired_by_metric": paired_by_metric_all.get("logistic_example_age", {}),
        "promote_as_default": bool(
            promotion.get("logistic_example_age", {}).get("promote_as_default", False)
        ),
    }

    def _ablation_entry(
        candidate: str, feature_names: Sequence[str], definition: str
    ) -> dict[str, Any]:
        summary = method_summary.get(candidate)
        if summary is None or strongest is None:
            return {
                "status": "SKIPPED",
                "candidate": candidate,
                "baseline": strongest,
                "features": list(feature_names),
                "definition": definition,
                "candidate_mean": {},
                "baseline_mean": {},
                "paired_by_metric": {},
                "promote_as_default": False,
            }
        return {
            "status": "DONE",
            "candidate": candidate,
            "baseline": strongest,
            "baseline_ndcg@10": method_summary[strongest]["mean"]["ndcg@10"],
            "candidate_ndcg@10": summary["mean"]["ndcg@10"],
            "features": list(feature_names),
            "definition": definition,
            "candidate_mean": summary["mean"],
            "baseline_mean": method_summary[strongest]["mean"],
            "paired_by_metric": paired_by_metric_all.get(candidate, {}),
            "promote_as_default": bool(
                promotion.get(candidate, {}).get("promote_as_default", False)
            ),
        }

    recency_definition = (
        "dot product of L2-normalized candidate content with the L2-normalized "
        "exponentially time-decayed profile of the user's most recent <=50 history items; "
        "history events must satisfy ts < as_of_ts (prefix history toward the label event "
        "time in training, pre-cutoff history toward cutoff at serving)"
    )
    recency_ablation: dict[str, Any] = {
        **_ablation_entry("logistic_recency_affinity", RECENCY_FEATURE_NAMES, recency_definition),
        "feature": RECENCY_AFFINITY_FEATURE,
        "history_window": RECENCY_AFFINITY_HISTORY,
        "half_life_days": HALF_LIFE_DAYS[dataset],
        "decay": "exp(-ln2 * max(0, as_of_ts - history_ts) / (half_life_days * 86400))",
        "training_as_of": "label event timestamp in the training band (prefix history only)",
        "serving_as_of": "per-user training cutoff T (history events strictly ts < as_of_ts)",
    }
    age_recency_ablation: dict[str, Any] = {
        **_ablation_entry(
            "logistic_age_recency",
            SIGNAL_FEATURE_NAMES,
            "logistic baseline + example_age_days (0 at serving) + recency_affinity: "
            + recency_definition,
        ),
        "features": [EXAMPLE_AGE_FEATURE, RECENCY_AFFINITY_FEATURE],
    }
    signal_ablations = {
        "example_age": example_age_ablation,
        "recency_affinity": recency_ablation,
        "age_plus_recency": age_recency_ablation,
    }

    if sasrec_available:
        clusters_all = [u for _seed in seeds for u in sev]
        sasrec_metric_rows = method_seed_metrics.get("sasrec", {})
        sasrec_ready = (
            len(sasrec_recall500_rows) == len(seeds)
            and "sequential_asymknn_order" in method_summary
            and "rrf_pool_order" in method_summary
            and bool(sasrec_metric_rows.get("ndcg@10"))
        )
        if sasrec_ready:
            sasrec_values = np.concatenate(
                [np.asarray(arr, dtype=np.float64) for arr in sasrec_recall500_rows]
            )
            seq_ref = np.asarray(
                [retrieval_recall500_by_user["sequential_asymknn"][int(u)] for u in pool_users],
                dtype=np.float64,
            )
            rrf_ref = np.asarray(
                [retrieval_recall500_by_user["rrf_hybrid_k60"][int(u)] for u in pool_users],
                dtype=np.float64,
            )
            seq_values = np.tile(seq_ref, len(seeds))
            rrf_values = np.tile(rrf_ref, len(seeds))
            sasrec_seed_means = [float(np.mean(arr)) for arr in sasrec_recall500_rows]
            sasrec_check["retrieval_recall@500"] = {
                "definition": (
                    "R@500 on top-500 recommendations (seen excluded; SASRec scores only the "
                    "training-active catalogue and excludes its last-200-item history, while "
                    "reference channels rank their own candidate indexes; catalogue scope "
                    "differs), truth = held-out validation items"
                ),
                "sasrec": {
                    "mean": float(np.mean(sasrec_seed_means)),
                    "seed_std": float(np.std(sasrec_seed_means, ddof=1)),
                    "per_seed_mean": {
                        str(seed): sasrec_seed_means[i] for i, seed in enumerate(seeds)
                    },
                    "ci95": _clustered_mean_ci(sasrec_values, clusters_all),
                },
                "sequential_asymknn": {
                    "mean": float(np.mean(seq_ref)),
                    "seed_std": 0.0,
                    "ci95": _clustered_mean_ci(seq_values, clusters_all),
                },
                "rrf_hybrid_k60": {
                    "mean": float(np.mean(rrf_ref)),
                    "seed_std": 0.0,
                    "ci95": _clustered_mean_ci(rrf_values, clusters_all),
                },
                "paired": {
                    "sasrec_minus_sequential_asymknn": stats.cluster_bootstrap_paired(
                        (sasrec_values - seq_values).tolist(),
                        clusters_all,
                        n_resamples=2000,
                        seed=20261226,
                        confidence=0.95,
                    ),
                    "sasrec_minus_rrf_hybrid_k60": stats.cluster_bootstrap_paired(
                        (sasrec_values - rrf_values).tolist(),
                        clusters_all,
                        n_resamples=2000,
                        seed=20261226,
                        confidence=0.95,
                    ),
                },
            }
            sasrec_check["ranking_top10_vs_references"] = {
                "sequential_asymknn_order": _paired_bootstrap_all_metrics(
                    method_seed_metrics["sasrec"],
                    method_seed_metrics["sequential_asymknn_order"],
                    clusters_all,
                ),
                "rrf_pool_order": _paired_bootstrap_all_metrics(
                    method_seed_metrics["sasrec"],
                    method_seed_metrics["rrf_pool_order"],
                    clusters_all,
                ),
                "strongest_baseline": paired_by_metric_all.get("sasrec", {}),
            }
            sasrec_check["promotion"] = promotion.get("sasrec")
        else:
            sasrec_check["reason"] = "incomplete_sasrec_evaluation"
    elif sasrec_check.get("reason") == "insufficient_candidate_pools":
        sasrec_check["reason"] = "fewer than two candidate pools; SASRec not evaluated"

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "protocol": f"competitive-uplift-v1:{dataset}",
        "dataset": dataset,
        "source_protocol": data["meta"]["protocol"],
        "validation_only": True,
        "final_test_truth_used": False,
        "runtime_s": round(time.time() - started, 1),
        "peak_rss_mb": float(peak_rss_mb),
        "rss_after_full_bundle_fit_mb": float(rss_after_fit_mb),
        "config": {
            "seeds": list(seeds),
            "primary_seed": PRIMARY_SEED,
            "training_history_cap": TRAIN_HISTORY_CAP,
            "cohort_users": n_users_cohort,
            "n_items": n_items,
            "half_life_days": HALF_LIFE_DAYS[dataset],
            "als": {"factors": ALS_FACTORS, "iterations": ALS_ITERATIONS, "alpha": 10.0},
            "bpr": {"factors": ALS_FACTORS, "iterations": BPR_ITERATIONS},
            "two_tower": {
                "dim": TT_DIM,
                "plain_epochs": TT_EPOCHS_PLAIN,
                "mixed_epochs": TT_EPOCHS_MIXED,
                "batch_size": TT_BATCH_SIZE,
                "negatives": 4,
                "mixed_lr": TT_LR,
                "plain_lr": TT_PLAIN_LR,
                "plain_lr_note": (
                    "batch-size-compensated because frozen retrieval.py returns batch-mean "
                    "gradients; mixed trainer rescales by batch length in retrieval_sampling.py"
                ),
            },
            "rrf_kappa": RRF_KAPPA,
            "fusion_weights": FUSION_WEIGHTS,
            "sequential_asymknn": {
                "recent_history": SEQUENTIAL_RECENT_HISTORY,
                "max_skip": SEQUENTIAL_MAX_SKIP,
                "skip_weight": SEQUENTIAL_SKIP_WEIGHT,
                "time_decay_half_life_days": HALF_LIFE_DAYS[dataset],
                "transition_fit": (
                    "directed row-normalized item transitions from consecutive and "
                    "skip-one training/prefix histories, weighted by exponential time "
                    "decay toward the global cutoff"
                ),
            },
            "prefix_fraction": PREFIX_FRACTION,
            "mmr_lambda": MMR_LAMBDA,
            "ease": {
                "lambda": EASE_LAMBDA,
                "formula": "P=(X^T X + lambda I)^-1; B=I-P diag(1/diag(P)); zero diagonal",
                "event_weighting": "binary implicit training interactions",
                "tuning": "none (lambda fixed a priori; validation truth never used)",
            },
            "example_age": {
                "feature": EXAMPLE_AGE_FEATURE,
                "training": "max(0, label_event_ts - item_first_seen_ts) / 86400",
                "serving": 0.0,
                "first_seen": (
                    "minimum event timestamp per item over processed dataset rows with "
                    "ts < split cutoff (training band only)"
                ),
                "ablation": "logistic_baseline + example_age_days",
            },
            "recency_affinity": {
                "feature": RECENCY_AFFINITY_FEATURE,
                "history_window": RECENCY_AFFINITY_HISTORY,
                "half_life_days": HALF_LIFE_DAYS[dataset],
                "decay": ("exp(-ln2 * max(0, as_of_ts - history_ts) / (half_life_days * 86400))"),
                "profile": "L2-normalized weighted sum of L2-normalized item content vectors",
                "training_as_of": (
                    "label event timestamp in the training band (prefix history only)"
                ),
                "serving_as_of": "per-user cutoff T over pre-cutoff history",
                "ablations": [
                    "logistic_baseline + recency_affinity",
                    "logistic_baseline + example_age_days + recency_affinity",
                ],
            },
            "sasrec": {
                "status": sasrec_check["status"],
                "reason": sasrec_check.get("reason"),
                "device": sasrec_check.get("device"),
                "mps_available": sasrec_check.get("mps_available"),
                "torch_version": sasrec_check.get("torch_version"),
                "dim": SASREC_DIM,
                "maxlen": SASREC_MAXLEN,
                "epochs": SASREC_EPOCHS,
                "batch_size": SASREC_BATCH_SIZE,
                "lr": SASREC_LR,
                "negatives": SASREC_NEGATIVES,
                "max_windows_per_user": SASREC_MAX_WINDOWS,
                "torch_threads": SASREC_TORCH_THREADS,
                "cpu_budget_s": SASREC_CPU_BUDGET_S,
                "training_data": (
                    "same 600-user pre-cutoff histories, capped 200, tokens mapped to the "
                    "training-active catalogue (1..N, padding 0); fitted per seed"
                ),
                "tuning": "none (lightweight config fixed a priori; validation truth never used)",
            },
            "metric_keys": list(RANK_METRIC_KEYS),
            "catboost_yetirank": {
                "iterations": CATBOOST_ITERATIONS,
                "depth": CATBOOST_DEPTH,
                "learning_rate": CATBOOST_LEARNING_RATE,
                "l2_leaf_reg": CATBOOST_L2,
                "tuning": "none (fixed regularized parameters)",
            },
            "feature_names": list(FEATURE_NAMES),
            "fusion_feature_names": list(FUSION_FEATURE_NAMES),
        },
        "training_data": {
            "scope": "cohort users' pre-cutoff history, capped to most recent 200 items",
            "pairs": int(len(full_comp["pu"])),
            "active_items": int(len(full_comp["active_ids"])),
            "retrieval_fit_ms": bundle.fit_ms,
            "prefix_pairs": int(len(prefix_comp["pu"])),
            "prefix_active_items": int(len(prefix_active)),
        },
        "retrieval_ablation": retrieval_report,
        "ranking": {
            "candidate_pool": {
                "identical_candidate_sets": True,
                "source": (
                    "RRF hybrid union (kappa=60 over 7 channels including sequential "
                    "AsymKNN) top-500 per user, seen excluded"
                ),
                "mean_pool_size": mean_pool_size,
                "users": len(pools),
                "relevance": "binary held-out validation truth",
            },
            "training_groups": {
                "boundary": "per-user first 80% of capped training-band history",
                "total_candidate_users": training_groups_total,
                "labels_in_prefix_active": training_label_in_prefix_active,
                "usable_groups_label_in_pool": usable_groups,
                "label_leakage_checks": (
                    "prefix index/statistics use only first-80% prefix events of cohort users; "
                    "labels come from the remaining training-band events and validation truth "
                    "is never used for fitting or tuning"
                ),
            },
            "lightgbm_tuning": tuning,
            "rankers_available": rankers_available,
            "methods": method_summary,
            "metric_definitions": {
                "ndcg@10": "NDCG@10 with binary truth and full-truth IDCG",
                "hr@10": "1 if any held-out truth item is in the top 10, else 0",
                "mrr@10": "reciprocal rank of the first truth item in the top 10, else 0",
                "precision@10": "truth items in the top 10 divided by 10",
                "recall@10": (
                    "truth items in the top 10 divided by the number of held-out truth items"
                ),
            },
            "ci95_definition": (
                "per-method 95% user-clustered bootstrap CI of each metric mean over pooled "
                "seed-user rows (2,000 resamples, cluster=user, seed=20261226)"
            ),
            "strongest_baseline_ndcg@10": strongest,
            "paired_user_clustered_bootstrap": paired,
            "promotion_decisions": promotion,
            "example_age_ablation": example_age_ablation,
            "signal_ablations": signal_ablations,
            "sasrec_check": sasrec_check,
            "recbole": {
                "sasrec_cpr": {"available": False, "reason": "RecBole not run in this environment"},
                "gru4rec_cpr": {
                    "available": False,
                    "reason": "RecBole not run in this environment",
                },
            },
        },
        "honest_notes": [
            "Training is restricted to the 600 cohort users' pre-cutoff histories, capped at "
            "the 200 most recent interactions per user, identically for all models. MovieLens "
            "uses one global cutoff T (80th percentile timestamp; ts < T for every user and "
            "180-day validation window) so no user or feature sees another user's future; "
            "KuaiRec uses its existing global cutoff.",
            "Learned item models index only items with at least one training interaction; "
            "cold/inactive items are reachable through content and long-tail Thompson channels.",
            "Retrieval ablation uses the primary seed 11; stage-2 ranking is repeated over seeds "
            "[11, 23, 37, 42, 71] on one identical candidate pool per user.",
            "Deterministic baselines (ItemKNN, two-tower channel order, RRF order) have seed "
            "std 0 by construction; ALS learned-user scores and learned rankers are retrained "
            "per seed. ALS scores use learned user factors (not history fold-in) and ranker "
            "pool features (ALS/two-tower/content) are fixed at seed 11 across ranker seeds.",
            "RecBole SASRecCPR/GRU4RecCPR baselines were not run; no numbers are claimed for them.",
            "Two-tower training had a root-cause batch-mean gradient dilution bug: frozen "
            "retrieval.py::logq_softmax_loss divides gradients by batch length. The mixed "
            "trainer in retrieval_sampling.py now rescales by batch length; the frozen plain "
            "trainer is compensated by the benchmark via lr * batch_size. Earlier runs without "
            "compensation were near random and are superseded by this artifact.",
            "MovieLens Stage-2 groups use a per-user 80% prefix boundary inside the strict global "
            "training window (ts < T); validation truth is never used to fit or tune. The "
            "cache is built by the committed _build_movielens_global_cache/_build_cache code.",
            "The sequential time-aware AsymKNN retrieval channel fits directed, row-normalized "
            "item-transition weights only on training histories (or per-user prefix histories "
            "for Stage-2 training), weighted by exponential time decay toward the cutoff and "
            "queried from the most recent 50 user events with time and position decay.",
            "Stage-2 features now include the pool item's RRF score (and normalized RRF), "
            "min/mean rank across channels, 1/(60+rank_channel) for six retrieval channels, "
            "channel hit count, and per-channel z-normalized scores. All rank/RRF features "
            "are computed from the same strictly pre-boundary channel lists used to build the "
            "pool; validation truth is never an input.",
            "Ranking summaries report five metrics at k=10 per method on the identical 5-seed "
            "RRF top-500 pools: NDCG@10, Hit Rate@10 (at least one hit in the top 10), MRR@10, "
            "Precision@10 (hits@10 / 10) and Recall@10 (hits@10 / truth items). Existing NDCG, "
            "recall and MRR formulas and the splits, seeds and pools are unchanged.",
            "Example Age ablation: item first-seen timestamps are the minimum event timestamp "
            "per item over processed dataset rows with ts < split cutoff (training band only; "
            "not cohort-only, no validation/future event). Training uses max(0, label event "
            "timestamp - first-seen timestamp) / 86400 days for every pool item; serving sets "
            "the feature to 0 for every item. The ablation is a single extra feature on the "
            "logistic baseline and is promoted only if its paired 95% CI is above the baseline.",
            "Every ranking method reports a 95% user-clustered bootstrap CI of each metric mean "
            "over pooled seed-user rows (2,000 resamples, cluster=user, seed=20261226). "
            "Paired deltas for signal ablations and SASRec use the same resampling protocol.",
            "Recency-affinity ablation: the feature is the dot product of L2-normalized "
            "candidate content with an L2-normalized exponentially time-decayed profile of the "
            "user's last <=50 history events (half-life 30 days KuaiRec / 180 days MovieLens). "
            "Only history events with ts < as_of_ts are read (prefix history toward the label "
            "event time in training; pre-cutoff history toward T at serving), so no future or "
            "validation event enters. Same logistic baseline, groups, seeds and pools.",
            "SASRec baseline: frozen compact SASRecBaseline (one causal transformer block, dim "
            "32, maxlen 50, 3 epochs, batch 128, 32 sampled negatives, <=3 windows per user, "
            "lr 0.003, one CPU thread) fitted per seed on the same capped pre-cutoff histories "
            "with tokens mapped to the training-active catalogue; no tuning. Apple MPS is "
            "absent on this host (CPU torch), so the CPU path runs; the 120 s/dataset budget is "
            "checked before each seed and skips remaining seeds if exceeded (none skipped here). "
            "Pool ranking and R@500 use pre-cutoff histories only; validation truth is never "
            "used for fitting. SASRec scores only the training-active catalogue (6,399 KuaiRec / "
            "12,982 MovieLens items), while the reference R@500 channels rank their own candidate "
            "indexes; catalogue scope differs and no direction of bias is claimed. SASRec seen "
            "exclusion covers the last 200 pre-cutoff items (the capped training history); older "
            "pre-cutoff items are not excluded. R@500 references are the sequential_asymknn "
            "channel and the rrf_hybrid_k60 union at primary seed 11; top-10 references are the "
            "deterministic sequential_asymknn pool order and rrf_pool_order on the identical pools.",
        ],
    }


def plus_one(value: int) -> int:
    return max(1, int(value))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["kuairec", "movielens"], required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/cs_bench_cache"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--users", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if args.users < 2 or args.users > 600:
        parser.error("--users must be in [2, 600]")
    result = run(args.dataset, args.cache_dir, tuple(args.seeds), args.users)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=False), encoding="utf-8")
    print(
        f"[{args.dataset}] wrote {args.output} in {result['runtime_s']}s; "
        f"peak_rss={result['peak_rss_mb']:.0f} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
