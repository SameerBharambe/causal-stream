#!/usr/bin/env python3
"""Real-data benchmark: KuaiRec v2.0 (short-video recommendation).

Protocol ``kuairec-v2-big-temporal-cohort-v1``
---------------------------------------------
* Data: ``big_matrix`` (natural exposure; 12,530,806 rows, 7,176 users,
  10,728 videos, timestamps over 79 days, no missing timestamps).
* Temporal split: global timestamp cutoffs at the 80th and 90th percentiles
  (train < cut1 <= validation < cut2 <= test). No per-user label information is
  used to choose cutoffs.
* Evaluation cohort: up to 600 users (seed 7) with >= 5 train pairs and >= 1
  validation-band and >= 1 test-band video with watch_ratio >= 2 not already
  seen in train (eligibility is checked on unseen positives in both bands).
* Repeat train exposures are collapsed to the latest row per (user, item).
* Binary relevance: test-band watch_ratio >= 2 (the common KuaiRec binary
  label); graded gain for secondary NDCG: min(watch_ratio, 5) / 5. Truth items
  already present in train history are excluded (no repeat-item credit).
* Primary scope: all 8 models rank a shared sampled candidate list per user
  (all truth items + 199 sampled unseen negatives, seed-controlled).
* Secondary scope: full 10,728-item catalog ranking for popularity,
  time_popularity, item_knn, bpr_mf, and two_tower. SASRec and CausalStream
  engine rankers are excluded from full-catalog scoring by cost and are only
  compared on the shared sampled scope.
* Exposure-shift diagnostic (seed 7 only): models trained on big-matrix train
  data rank the 3,327 videos of the near-complete ``small_matrix`` (4,676,570
  rows, 99.6% dense) for cohort users present there; labels are small-matrix
  watch_ratio >= 2. This diagnostic is not a strict temporal holdout because
  the small matrix spans the collection window.

Usage:
    .venv/bin/python research/benchmarks/run_kuairec.py --stage validation
    .venv/bin/python research/benchmarks/run_kuairec.py --stage final
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench import engine_bridge, lock, metrics, stats  # noqa: E402
from csbench.experiment import reserve_final_test, write_experiment_artifact  # noqa: E402
from csbench.models import (  # noqa: E402
    BPRMF,
    ItemKNN,
    PopularityModel,
    SASRecBaseline,
    TimeAwarePopularity,
)

from causal_stream.retrieval import TwoTowerRetriever  # noqa: E402

PROCESSED = ROOT / "research" / "cache" / "processed" / "kuairec_big.npz"
SMALL = ROOT / "research" / "cache" / "processed" / "kuairec_small.npz"
CONTENT = ROOT / "research" / "cache" / "processed" / "kuairec_content.npz"
META_PATH = ROOT / "research" / "cache" / "processed" / "kuairec_meta.json"
DATASET_ID = "kuairec-v2"
PROTOCOL_ID = "kuairec-v2-big-temporal-cohort-v1"
FAMILY = "short_video_ranking"
CODE_PATHS = [
    "research/benchmarks/run_kuairec.py",
    "research/benchmarks/csbench/models.py",
    "research/benchmarks/csbench/engine_bridge.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
    "src/causal_stream/recommendation.py",
    "src/causal_stream/retrieval.py",
    "src/causal_stream/retrieval_backends.py",
]
SEEDS = (7, 13, 42)
K = 10
N_NEGATIVES = 199
COHORT_SIZE = 600
COHORT_SEED = 7
FULL_PIPELINE_USERS = 50
WATCH_RATIO_THRESHOLD = 2.0
SASREC_MAXLEN = 50
MODEL_NAMES = [
    "popularity",
    "time_popularity",
    "item_knn",
    "bpr_mf",
    "sasrec",
    "two_tower",
    "cs_engine_default",
    "cs_engine_relevance",
]
FULL_CATALOG_MODELS = ["popularity", "time_popularity", "item_knn", "bpr_mf", "two_tower"]


def _prepare_split() -> dict[str, Any]:
    started = time.time()
    data = np.load(PROCESSED, allow_pickle=False)
    user_idx = data["user_idx"].astype(np.int64)
    item_idx = data["item_idx"].astype(np.int64)
    ts = data["timestamp"].astype(np.float64)
    watch_ratio = data["watch_ratio"].astype(np.float32)
    n_users = int(data["user_ids"].shape[0])
    n_items = int(data["item_ids"].shape[0])
    if not np.all(np.isfinite(ts)):
        raise RuntimeError("kuairec big matrix has non-finite timestamps")

    cut1 = float(np.quantile(ts, 0.80))
    cut2 = float(np.quantile(ts, 0.90))
    is_train = ts < cut1
    is_val = (ts >= cut1) & (ts < cut2)
    is_test = ts >= cut2
    if np.any(is_train & is_test) or np.any(is_val & is_test):
        raise RuntimeError("overlapping temporal bands")

    # Collapse repeated train exposures to latest row per (user, item).
    tr_u = user_idx[is_train]
    tr_i = item_idx[is_train]
    tr_t = ts[is_train]
    order = np.lexsort((np.arange(len(tr_u)), tr_i, tr_u))
    u_o, i_o, t_o = tr_u[order], tr_i[order], tr_t[order]
    keep = np.ones(len(u_o), dtype=bool)
    keep[:-1] = (u_o[:-1] != u_o[1:]) | (i_o[:-1] != i_o[1:])
    train_pairs = len(u_o) - int((~keep).sum())
    del tr_u, tr_i, tr_t, order, u_o, i_o, t_o, keep

    # Per-user sorted rows across bands (used for eligibility and cohort truth).
    order_all = np.lexsort((ts, item_idx, user_idx))
    u_s = user_idx[order_all]
    i_s = item_idx[order_all]
    t_s = ts[order_all]
    w_s = watch_ratio[order_all]
    b_s = (
        is_train[order_all].astype(np.int8) * 1
        + is_val[order_all].astype(np.int8) * 2
        + is_test[order_all].astype(np.int8) * 3
    )
    counts = np.bincount(u_s, minlength=n_users)
    starts = np.zeros(n_users + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    # Users eligible for validation- and test-band evaluation: >= 5 train pairs
    # and at least one *unseen* positive (watch_ratio >= 2) in each held-out band.
    train_counts = np.bincount(user_idx[is_train], minlength=n_users)
    base_eligible = np.flatnonzero(
        (train_counts >= 5)
        & (np.bincount(user_idx[is_val], minlength=n_users) > 0)
        & (np.bincount(user_idx[is_test], minlength=n_users) > 0)
    )
    eligible_list: list[int] = []
    for u in base_eligible.tolist():
        start, stop = int(starts[u]), int(starts[u + 1])
        band = b_s[start:stop]
        items_u = i_s[start:stop]
        wr_u = w_s[start:stop]
        seen_u = set(items_u[band == 1].tolist())
        val_unseen = set(items_u[(band == 2) & (wr_u >= WATCH_RATIO_THRESHOLD)].tolist()) - seen_u
        test_unseen = set(items_u[(band == 3) & (wr_u >= WATCH_RATIO_THRESHOLD)].tolist()) - seen_u
        if val_unseen and test_unseen:
            eligible_list.append(int(u))
    eligible = np.asarray(eligible_list, dtype=np.int64)
    rng = np.random.default_rng(COHORT_SEED)
    cohort = np.sort(
        rng.choice(eligible, size=min(COHORT_SIZE, len(eligible)), replace=False)
    ).astype(np.int64)

    # Build per-user train history (unique items, latest timestamp) and test truth.
    history: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    truth: dict[str, dict[int, np.ndarray]] = {"validation": {}, "final_test": {}}
    truth_gain: dict[str, dict[int, dict[int, float]]] = {"validation": {}, "final_test": {}}
    for u in cohort.tolist():
        start, stop = int(starts[u]), int(starts[u + 1])
        band = b_s[start:stop]
        items = i_s[start:stop]
        times = t_s[start:stop]
        wr = w_s[start:stop]
        trm = band == 1
        tr_items = items[trm]
        tr_times = times[trm]
        dedupe = np.lexsort((tr_times, tr_items))
        di = tr_items[dedupe]
        dt = tr_times[dedupe]
        keep = np.ones(len(di), dtype=bool)
        keep[:-1] = di[:-1] != di[1:]
        di, dt = di[keep], dt[keep]
        hist_order = np.argsort(dt, kind="mergesort")
        history[u] = (di[hist_order].astype(np.int64), dt[hist_order].astype(np.int64))
        seen = set(di.tolist())
        for stage_key, band_value in (("validation", 2), ("final_test", 3)):
            tm = (band == band_value) & (wr >= WATCH_RATIO_THRESHOLD)
            gains: dict[int, float] = {}
            for item, ratio in zip(items[tm].tolist(), wr[tm].tolist(), strict=True):
                if item in seen:
                    continue
                gains[int(item)] = max(
                    gains.get(int(item), 0.0), float(min(max(ratio, 0.0), 5.0) / 5.0)
                )
            if not gains:
                raise RuntimeError(f"cohort user {u} has no unseen {stage_key} positive")
            truth[stage_key][u] = np.asarray(sorted(gains.keys()), dtype=np.int64)
            truth_gain[stage_key][u] = gains
            if np.intersect1d(history[u][0], truth[stage_key][u]).size:
                raise RuntimeError(f"history/truth overlap for {u} ({stage_key})")
    del u_s, i_s, t_s, w_s, b_s, order_all
    # Restrict training data to cohort users (documented cohort restriction).
    cohort_mask_map = np.zeros(n_users, dtype=bool)
    cohort_mask_map[cohort] = True
    fit_mask = is_train & cohort_mask_map[user_idx]
    split_payload = {
        "protocol": PROTOCOL_ID,
        "cut1": cut1,
        "cut2": cut2,
        "cohort_seed": COHORT_SEED,
        "cohort_size": int(len(cohort)),
        "raw_user_ids": data["user_ids"][cohort].astype(np.int64).tolist(),
        "band_counts": {
            int(u): [
                int(np.sum(fit_mask & (user_idx == u))),
                int(np.sum(is_val & (user_idx == u))),
                int(np.sum(is_test & (user_idx == u))),
            ]
            for u in cohort.tolist()
        },
        "validation_truth_items": {
            str(u): truth["validation"][u].tolist() for u in cohort.tolist()
        },
        "test_truth_items": {str(u): truth["final_test"][u].tolist() for u in cohort.tolist()},
    }
    split_sha = lock.canonical_sha256(split_payload)
    print(
        f"[kuairec] split ready in {time.time() - started:.1f}s: cut1={cut1:.0f} cut2={cut2:.0f} "
        f"eligible={len(eligible)} cohort={len(cohort)} train_pairs={train_pairs} "
        f"fit_rows={int(fit_mask.sum())} bands={int(is_train.sum())}/{int(is_val.sum())}/{int(is_test.sum())}",
        flush=True,
    )
    return {
        "user_idx": user_idx,
        "item_idx": item_idx,
        "ts": ts,
        "watch_ratio": watch_ratio,
        "user_ids": data["user_ids"],
        "item_ids": data["item_ids"],
        "n_users": n_users,
        "n_items": n_items,
        "cut1": cut1,
        "cut2": cut2,
        "is_train": is_train,
        "is_val": is_val,
        "is_test": is_test,
        "fit_mask": fit_mask,
        "cohort": cohort,
        "eligible": eligible,
        "history": history,
        "truth": truth,
        "truth_gain": truth_gain,
        "split_sha": split_sha,
        "counts": (int(is_train.sum()), int(is_val.sum()), int(is_test.sum())),
    }


def _fit_models(
    split: dict[str, Any], seed: int, n_items: int, n_users: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit all models on cohort train-band interactions for one seed."""
    fit_mask = split["fit_mask"]
    user_idx = split["user_idx"]
    item_idx = split["item_idx"]
    ts = split["ts"]
    # Dedupe (user, item) keeping latest train row.
    fu = user_idx[fit_mask]
    fi = item_idx[fit_mask]
    ft = ts[fit_mask]
    order = np.lexsort((np.arange(len(fu)), fi, fu))
    u_o, i_o = fu[order], fi[order]
    keep = np.ones(len(u_o), dtype=bool)
    keep[:-1] = (u_o[:-1] != u_o[1:]) | (i_o[:-1] != i_o[1:])
    fit_users = u_o[keep].astype(np.int64)
    fit_items = i_o[keep].astype(np.int64)
    fit_ts = ft[order][keep].astype(np.float64)
    del fu, fi, ft, order, u_o, i_o, keep
    cutoff_global = float(split["cut1"])

    popularity = PopularityModel.fit(n_items, fit_items)
    time_popularity = TimeAwarePopularity.fit(
        n_items, fit_items, fit_ts, cutoff_global, half_life_s=30.0 * 86400.0
    )
    item_knn = ItemKNN(n_users, n_items, fit_users, fit_items)
    bpr = BPRMF.fit(
        n_users,
        n_items,
        fit_users,
        fit_items,
        dim=48,
        steps=700,
        batch_size=4096,
        negatives=3,
        lr=0.004,
        reg=1e-6,
        seed=seed,
    )
    two_tower, _ = TwoTowerRetriever.fit(
        [(int(u), int(i)) for u, i in zip(fit_users.tolist(), fit_items.tolist(), strict=True)],
        n_users=n_users,
        n_items=n_items,
        emb_dim=32,
        epochs=2,
        batch_size=2048,
        negatives=3,
        lr=0.05,
        logq_alpha=0.5,
        seed=seed,
    )
    sequences: list[list[int]] = []
    for u in split["cohort"].tolist():
        h_items = split["history"][u][0]
        sequences.append(h_items[-SASREC_MAXLEN:].tolist() if len(h_items) else [])
    sasrec = SASRecBaseline.fit(
        sequences,
        n_items,
        dim=48,
        maxlen=SASREC_MAXLEN,
        epochs=2,
        batch_size=128,
        n_negatives=64,
        max_windows_per_user=2,
        seed=seed,
    )
    models = {
        "popularity": popularity,
        "time_popularity": time_popularity,
        "item_knn": item_knn,
        "bpr_mf": bpr,
        "sasrec": sasrec,
        "two_tower": two_tower,
    }
    return models, {
        "n_fit_pairs": int(len(fit_users)),
        "item_embeddings": bpr.item_factors,
        "fit_users": fit_users,
        "fit_items": fit_items,
        "fit_ts": fit_ts,
    }


def _dense_scope(
    split: dict[str, Any],
    models: dict[str, Any],
    engine: Any,
    config: Any,
    cohort: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Exposure-shift diagnostic on the 99.6%-dense small matrix (not a temporal holdout)."""
    small = np.load(SMALL, allow_pickle=False)
    su = small["user_ids"].astype(np.int64)
    si = small["item_ids"].astype(np.int64)
    big_users = split["user_ids"].astype(np.int64)
    big_items = split["item_ids"].astype(np.int64)
    _, sm_u_idx, big_u_pos = np.intersect1d(su, big_users, return_indices=True)
    _, sm_i_idx, big_i_pos = np.intersect1d(si, big_items, return_indices=True)
    if len(sm_i_idx) != len(si) or len(sm_u_idx) != len(su):
        raise RuntimeError("small-matrix ids are not a subset of big-matrix ids")
    user_map = np.full(len(su), -1, dtype=np.int64)
    user_map[sm_u_idx] = big_u_pos
    item_map = np.full(len(si), -1, dtype=np.int64)
    item_map[sm_i_idx] = big_i_pos
    small_u = user_map[small["user_idx"].astype(np.int64)]
    small_i = item_map[small["item_idx"].astype(np.int64)]
    small_wr = small["watch_ratio"].astype(np.float32)
    if np.any(small_u < 0) or np.any(small_i < 0):
        raise RuntimeError("unmapped small-matrix ids")
    order = np.lexsort((small_i, small_u))
    su_s, si_s, sw_s = small_u[order], small_i[order], small_wr[order]
    counts = np.bincount(su_s, minlength=split["n_users"])
    starts = np.zeros(split["n_users"] + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    dense_items = np.sort(big_i_pos.astype(np.int64))  # big-space item ids of the 3,327 videos
    two_tower = models["two_tower"]
    per_model: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list) for name in FULL_CATALOG_MODELS
    }
    for u in cohort.tolist():
        u_i = int(u)
        s0, s1 = int(starts[u_i]), int(starts[u_i + 1])
        if s1 - s0 == 0:
            continue
        items_u = si_s[s0:s1]
        wr_u = sw_s[s0:s1]
        lookup = dict(zip(items_u.tolist(), wr_u.tolist(), strict=True))
        history_items = split["history"][u_i][0]
        seen = set(history_items.tolist())
        gains: dict[int, float] = {}
        positives_seen = 0
        for item_big in seen:
            if lookup.get(item_big, 0.0) >= WATCH_RATIO_THRESHOLD:
                positives_seen += 1
        for item_big, ratio in zip(items_u.tolist(), wr_u.tolist(), strict=True):
            if ratio >= WATCH_RATIO_THRESHOLD and item_big not in seen:
                gains[int(item_big)] = float(min(max(ratio, 0.0), 5.0) / 5.0)
        if not gains:
            continue
        truth_set = set(gains.keys())
        pop_scores = models["popularity"].score_candidates(dense_items)
        time_scores = models["time_popularity"].score_candidates(dense_items)
        knn_scores = models["item_knn"].full_catalog_scores(u_i, history_items.astype(np.int64))
        knn_scores = np.asarray(knn_scores, dtype=np.float64)[dense_items]
        user_vec = two_tower.normalized_user_embeddings[u_i]
        if user_vec is None:
            raise RuntimeError("two-tower user embedding missing")
        tt_scores = (two_tower.normalized_item_embeddings[dense_items] @ user_vec).astype(
            np.float64
        )
        bpr_scores = models["bpr_mf"].score_pairs(
            np.full(len(dense_items), u_i, dtype=np.int64), dense_items
        )
        scores_by_model = {
            "popularity": np.asarray(pop_scores, dtype=np.float64),
            "time_popularity": np.asarray(time_scores, dtype=np.float64),
            "item_knn": knn_scores,
            "bpr_mf": np.asarray(bpr_scores, dtype=np.float64),
            "two_tower": tt_scores,
        }
        for name, scores in scores_by_model.items():
            order_idx = np.lexsort((dense_items, -scores))[:K]
            top = dense_items[order_idx]
            labels = [1.0 if int(item) in truth_set else 0.0 for item in top]
            gains_top = [float(gains.get(int(item), 0.0)) for item in top]
            per_model[name]["ndcg"].append(
                float(metrics.ndcg_at_k_from_truth(labels, [1.0] * len(truth_set), K))
            )
            per_model[name]["graded_ndcg"].append(
                _graded_ndcg(gains_top, sorted(gains.values(), reverse=True), K)
            )
            per_model[name]["recall_at_10"].append(
                float(metrics.recall_at_k(sum(int(x) for x in labels), len(truth_set), K))
            )
            per_model[name]["recall_at_50"].append(
                float(
                    metrics.recall_at_k(
                        sum(
                            1
                            for item in dense_items[np.lexsort((dense_items, -scores))[:50]]
                            if int(item) in truth_set
                        ),
                        len(truth_set),
                        50,
                    )
                )
            )
        per_model["popularity"].setdefault("_diagnostics", []).append(
            {"positives_already_seen_in_big_train": positives_seen}
        )
    summary: dict[str, Any] = {}
    for name in FULL_CATALOG_MODELS:
        data = per_model[name]
        if not data.get("ndcg"):
            summary[name] = {"users_evaluated": 0}
            continue
        summary[name] = {
            "users_evaluated": len(data["ndcg"]),
            "ndcg_at_10": metrics.mean(data["ndcg"]),
            "graded_ndcg_at_10": metrics.mean(data["graded_ndcg"]),
            "recall_at_10": metrics.mean(data["recall_at_10"]),
            "recall_at_50": metrics.mean(data["recall_at_50"]),
        }
    diag = per_model["popularity"].get("_diagnostics", [])
    return {
        "scope": "small_matrix_dense_exposure_diagnostic",
        "note": (
            "Models were trained only on big-matrix train-band interactions; ranking is over the "
            "3,327 small-matrix videos with small-matrix watch_ratio>=2 labels. The small matrix "
            "spans the collection window, so this is an exposure-shift diagnostic, not a strict "
            "temporal holdout. Engine rankers and SASRec were not evaluated here."
        ),
        "seed": seed,
        "users_evaluated": len(diag),
        "mean_big_train_positives_already_seen": float(
            np.mean([d["positives_already_seen_in_big_train"] for d in diag])
        )
        if diag
        else 0.0,
        "models": summary,
        "n_small_items": int(len(dense_items)),
    }


def _graded_ndcg(gains_top: list[float], ideal_gains: list[float], k: int) -> float:
    def dcg(values: list[float]) -> float:
        return sum(g / np.log2(i + 2) for i, g in enumerate(values[:k]))

    ideal = dcg(sorted(ideal_gains, reverse=True))
    if ideal <= 0:
        return 0.0
    return float(dcg(gains_top) / ideal)


def _run_seed(
    stage_data: dict[str, Any], split: dict[str, Any], seed: int, stage: str
) -> dict[str, Any]:
    started = time.time()
    is_final = stage == "final_test"
    truth_map = split["truth"][stage]
    truth_gain_map = split["truth_gain"][stage]
    cohorts = split["cohort"]
    n_users = split["n_users"]
    n_items = split["n_items"]
    cutoff_global = float(split["cut2"] if is_final else split["cut1"])

    models, fit_info = _fit_models(split, seed, n_items, n_users)
    print(f"[kuairec seed {seed}] models fitted in {time.time() - started:.1f}s", flush=True)
    popularity = models["popularity"]
    time_popularity = models["time_popularity"]
    item_knn = models["item_knn"]
    bpr = models["bpr_mf"]
    two_tower = models["two_tower"]
    sasrec = models["sasrec"]

    # Candidate lists (all truth + 199 unseen negatives) per user.
    rng = np.random.default_rng(seed)
    all_items = np.arange(n_items, dtype=np.int64)
    candidate_lists: list[np.ndarray] = []
    for u in cohorts.tolist():
        h_items = split["history"][u][0]
        truth = truth_map[u]
        excluded = np.concatenate([h_items, truth])
        pool = all_items[~np.isin(all_items, excluded)]
        negatives = rng.choice(pool, size=min(N_NEGATIVES, len(pool)), replace=False).astype(
            np.int64
        )
        candidate_lists.append(np.concatenate([truth, negatives]).astype(np.int64))

    # Engine catalog uses point-in-time train statistics and content categories.
    content = np.load(CONTENT, allow_pickle=False)
    item_categories_mat = content["item_categories"].astype(np.float64)
    item_primary = [str(x) for x in content["item_primary"].tolist()]
    cat_names = [str(x) for x in content["category_names"].tolist()]
    item_tags = [
        [cat_names[j] for j in range(item_categories_mat.shape[1]) if item_categories_mat[i, j] > 0]
        for i in range(n_items)
    ]
    fit_mask = split["fit_mask"]
    fit_ts = split["ts"][fit_mask]
    fit_items_all = split["item_idx"][fit_mask]
    catalog = engine_bridge.build_real_catalog(
        n_items=n_items,
        train_items=fit_items_all,
        train_timestamps=fit_ts,
        train_ratings=None,
        stage_cutoff=cutoff_global,
        item_embeddings=item_categories_mat,
        item_categories=item_primary,
        item_tags=item_tags,
        half_life_s=30.0 * 86400.0,
    )
    retrieval_index = engine_bridge.build_research_retrieval_index(
        n_items=n_items,
        train_users=fit_info["fit_users"],
        train_items=fit_info["fit_items"],
        train_timestamps=fit_info["fit_ts"],
        stage_cutoff=cutoff_global,
        half_life_s=30.0 * 86400.0,
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=f"kuairec-train-seed{seed}-v1",
    )
    engine, config = engine_bridge.make_engine(
        catalog,
        k=K,
        retrieval_k=min(50, n_items),
        retrieval_index=retrieval_index,
    )

    pop_order = np.argsort(popularity.scores, kind="mergesort")
    pop_percentile = np.empty(n_items, dtype=np.float64)
    pop_percentile[pop_order] = np.linspace(0.0, 1.0, n_items)
    long_tail_items = set(pop_order[: n_items // 2].tolist())

    # ItemKNN sampled candidates in batches.
    knn_candidate_scores: dict[int, np.ndarray] = {}
    for start in range(0, len(cohorts), 128):
        batch_users = cohorts[start : start + 128]
        histories = [split["history"][int(u)][0] for u in batch_users]
        cands = candidate_lists[start : start + 128]
        scores = item_knn.score_batch(histories, cands)
        for offset, u in enumerate(batch_users.tolist()):
            knn_candidate_scores[u] = np.asarray(scores[offset], dtype=np.float64)
        del scores
    # SASRec sampled candidates in one call.
    sasrec_histories = [split["history"][int(u)][0].tolist() for u in cohorts.tolist()]
    sasrec_scores = sasrec.score_for_histories(sasrec_histories, candidate_lists, batch_size=128)
    print(f"[kuairec seed {seed}] baselines scored ({time.time() - started:.1f}s)", flush=True)

    per_user: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name in MODEL_NAMES}
    per_user_ndcg: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
    slates: dict[str, list[list[int]]] = {name: [] for name in MODEL_NAMES}
    engine_score_ms: list[float] = []
    graded_ndcg: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
    full_ndcg: dict[str, list[float]] = {name: [] for name in FULL_CATALOG_MODELS}
    full_recall10: dict[str, list[float]] = {name: [] for name in FULL_CATALOG_MODELS}
    full_recall50: dict[str, list[float]] = {name: [] for name in FULL_CATALOG_MODELS}

    for position, u in enumerate(cohorts.tolist()):
        u_i = int(u)
        h_items, h_ts = split["history"][u_i]
        candidates = candidate_lists[position]
        truth = truth_map[u_i]
        truth_gains = truth_gain_map[u_i]
        truth_set = set(int(x) for x in truth.tolist())
        truth_values = [1.0] * len(truth)
        user_vec = two_tower.normalized_user_embeddings[u_i]
        if user_vec is None:
            raise RuntimeError("two-tower user embedding missing")
        scores_by_model = {
            "popularity": popularity.score_candidates(candidates).astype(np.float64),
            "time_popularity": time_popularity.score_candidates(candidates).astype(np.float64),
            "item_knn": knn_candidate_scores[u_i],
            "bpr_mf": bpr.score_pairs(
                np.full(len(candidates), u_i, dtype=np.int64), candidates
            ).astype(np.float64),
            "sasrec": np.asarray(sasrec_scores[position], dtype=np.float64),
            "two_tower": (two_tower.normalized_item_embeddings[candidates] @ user_vec).astype(
                np.float64
            ),
        }
        cutoff = float(min(h_ts[-1] + 1.0, cutoff_global)) if len(h_ts) else cutoff_global
        coerced = engine_bridge.coerce_events(
            user_indices=np.full(len(h_items), u_i, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts.astype(np.float64),
            prefix=f"kr-{u_i}",
            event_type="view",
        )
        profile = engine_bridge.profile_from_events(
            coerced,
            f"u{u_i}",
            cutoff=cutoff,
            catalog=engine._catalog,
            half_life_s=30.0 * 86400.0,
        )
        candidate_items = [engine._catalog[int(item)] for item in candidates]
        started_engine = time.perf_counter()
        scores_by_model["cs_engine_default"] = engine_bridge.engine_default_scores(
            engine, config, profile, candidate_items
        )
        scores_by_model["cs_engine_relevance"] = engine_bridge.engine_relevance_scores(
            engine, config, profile, candidate_items
        )
        engine_score_ms.append((time.perf_counter() - started_engine) * 1000.0)
        labels = np.asarray([1.0 if int(c) in truth_set else 0.0 for c in candidates])
        for name, scores in scores_by_model.items():
            order = np.lexsort((candidates, -scores))[:K]
            top = [int(candidates[idx]) for idx in order]
            slate_labels = [1.0 if item in truth_set else 0.0 for item in top]
            value = float(metrics.ndcg_at_k_from_truth(slate_labels, truth_values, K))
            per_user_ndcg[name].append(value)
            per_user[name]["ndcg"].append(value)
            per_user[name]["recall"].append(
                float(metrics.recall_at_k(sum(int(x) for x in slate_labels), len(truth), K))
            )
            per_user[name]["hit"].append(float(metrics.hit_rate_at_k(slate_labels, K)))
            auc_value = metrics.auc_score(labels, scores)
            per_user[name]["auc"].append(float(auc_value) if auc_value is not None else 0.0)
            per_user[name]["pop_pct"].append(float(np.mean(pop_percentile[top])))
            slates[name].append(top)
            gains_top = [float(truth_gains.get(item, 0.0)) for item in top]
            graded_ndcg[name].append(
                _graded_ndcg(gains_top, sorted(truth_gains.values(), reverse=True), K)
            )

        # Secondary full-catalog scope for scalable models.
        seen = set(h_items.tolist())
        full_scores = {
            "popularity": popularity.scores,
            "time_popularity": time_popularity.scores,
            "item_knn": np.asarray(item_knn.full_catalog_scores(u_i, h_items), dtype=np.float64),
            "bpr_mf": np.asarray(
                bpr.score_pairs(np.full(n_items, u_i, dtype=np.int64), all_items), dtype=np.float64
            ),
            "two_tower": (two_tower.normalized_item_embeddings @ user_vec).astype(np.float64),
        }
        for name, scores in full_scores.items():
            order = np.argsort(-scores, kind="stable")
            top10 = [int(x) for x in order[:K] if int(x) not in seen]
            top50 = [int(x) for x in order[:50] if int(x) not in seen]
            labels10 = [1.0 if item in truth_set else 0.0 for item in top10]
            full_ndcg[name].append(float(metrics.ndcg_at_k_from_truth(labels10, truth_values, K)))
            full_recall10[name].append(
                float(metrics.recall_at_k(sum(int(x) for x in labels10), len(truth), K))
            )
            full_recall50[name].append(
                float(
                    metrics.recall_at_k(
                        sum(1 for item in top50 if item in truth_set), len(truth), 50
                    )
                )
            )
        if (position + 1) % 150 == 0:
            print(
                f"[kuairec seed {seed}] scored {position + 1}/{len(cohorts)} "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )

    model_summary: dict[str, Any] = {}
    for name in MODEL_NAMES:
        model_summary[name] = {
            "evaluation": "shared_sampled_candidates",
            "candidate_policy": "all unseen test positives (watch_ratio>=2) + 199 sampled unseen negatives per user",
            "users_evaluated": len(per_user_ndcg[name]),
            "ndcg_at_10": metrics.mean(per_user_ndcg[name]),
            "graded_ndcg_at_10": metrics.mean(graded_ndcg[name]),
            "recall_at_10": metrics.mean(per_user[name]["recall"]),
            "hit_rate_at_10": metrics.mean(per_user[name]["hit"]),
            "candidate_auc": metrics.mean(per_user[name]["auc"]),
            "catalog_coverage_at_10": len({item for slate in slates[name] for item in slate})
            / n_items,
            "long_tail_exposure_at_10": metrics.long_tail_exposure(slates[name], long_tail_items),
            "mean_recommended_popularity_percentile": metrics.mean(per_user[name]["pop_pct"]),
        }
    model_summary["cs_engine_default"]["mean_engine_scoring_ms_per_user"] = metrics.mean(
        engine_score_ms
    )
    model_summary["cs_engine_relevance"]["mean_engine_scoring_ms_per_user"] = metrics.mean(
        engine_score_ms
    )

    full_catalog_summary: dict[str, Any] = {}
    for name in FULL_CATALOG_MODELS:
        full_catalog_summary[name] = {
            "evaluation": "full_catalog_10728",
            "ndcg_at_10": metrics.mean(full_ndcg[name]),
            "recall_at_10": metrics.mean(full_recall10[name]),
            "recall_at_50": metrics.mean(full_recall50[name]),
            "users_evaluated": len(full_ndcg[name]),
        }

    comparisons: dict[str, Any] = {}
    for name in MODEL_NAMES:
        if name == "popularity":
            continue
        comparisons[f"{name}_vs_popularity"] = stats.cluster_bootstrap_paired(
            [a - b for a, b in zip(per_user_ndcg[name], per_user_ndcg["popularity"], strict=True)],
            None,
            n_resamples=2000,
            seed=20261224 + seed,
            confidence=0.95,
        )
    comparisons["cs_engine_relevance_vs_cs_engine_default"] = stats.cluster_bootstrap_paired(
        [
            a - b
            for a, b in zip(
                per_user_ndcg["cs_engine_relevance"],
                per_user_ndcg["cs_engine_default"],
                strict=True,
            )
        ],
        None,
        n_resamples=2000,
        seed=20261224 + seed,
        confidence=0.95,
    )
    best_baseline = max(
        (name for name in MODEL_NAMES if not name.startswith("cs_")),
        key=lambda name: model_summary[name]["ndcg_at_10"],
    )
    comparisons["cs_engine_relevance_vs_best_baseline"] = stats.cluster_bootstrap_paired(
        [
            a - b
            for a, b in zip(
                per_user_ndcg["cs_engine_relevance"], per_user_ndcg[best_baseline], strict=True
            )
        ],
        None,
        n_resamples=2000,
        seed=20261224 + seed,
        confidence=0.95,
    )
    comparisons["cs_engine_relevance_vs_best_baseline"]["baseline"] = best_baseline

    # Full pipeline on a fixed subcohort (first 50 cohort users).
    subcohort = cohorts[:FULL_PIPELINE_USERS].tolist()
    pipeline_ndcg: list[float] = []
    pipeline_latency: list[float] = []
    retrieval_hits: list[float] = []
    funnel_sums: dict[str, float] = defaultdict(float)
    repetition_violations = 0
    for u in subcohort:
        h_items, h_ts = split["history"][u]
        events = engine_bridge.make_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts.astype(np.float64),
            prefix=f"krfull-{u}",
            event_type="view",
        )
        cutoff = float(min(h_ts[-1] + 1.0, cutoff_global)) if len(h_ts) else cutoff_global
        started_call = time.perf_counter()
        result = engine.recommend(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config
        )
        pipeline_latency.append((time.perf_counter() - started_call) * 1000.0)
        truth_set = set(int(x) for x in truth_map[u].tolist())
        slate = [int(item.item_id) for item in result.items]
        labels = [1.0 if item in truth_set else 0.0 for item in slate]
        pipeline_ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * len(truth_set), K)))
        pool = [int(item) for item in result.retrieval_pool]
        retrieval_hits.append(
            sum(1 for item in pool[:50] if item in truth_set) / max(1, len(truth_set))
        )
        for key_, value in result.funnel.items():
            funnel_sums[str(key_)] += float(value)
        repetition_violations += sum(1 for item in slate if item in set(h_items.tolist()))
    pipeline_summary = {
        "evaluation": "full_pipeline_independent_pool",
        "users_evaluated": len(subcohort),
        "ndcg_at_10": metrics.mean(pipeline_ndcg),
        "retrieval_recall_at_50": metrics.mean(retrieval_hits),
        "latency_ms": {
            "p50": float(np.percentile(pipeline_latency, 50)) if pipeline_latency else 0.0,
            "p95": float(np.percentile(pipeline_latency, 95)) if pipeline_latency else 0.0,
            "p99": float(np.percentile(pipeline_latency, 99)) if pipeline_latency else 0.0,
            "mean": metrics.mean(pipeline_latency),
        },
        "funnel_avg": {
            key_: value / max(1, len(subcohort)) for key_, value in sorted(funnel_sums.items())
        },
        "repetition_violations": int(repetition_violations),
        "note": "First 50 cohort users; candidate pool from real engine retrieval (top 50), not the shared sampled set.",
    }

    dense_summary: dict[str, Any] | None = None
    if seed == SEEDS[0]:
        dense_summary = _dense_scope(split, models, engine, config, cohorts, seed)
        print(
            f"[kuairec seed {seed}] dense small-matrix diagnostic done ({time.time() - started:.1f}s)",
            flush=True,
        )

    arrays_path = ROOT / "research" / "experiments" / "_per_user" / f"kuairec_{stage}_{seed}.npz"
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrays_path,
        **{name: np.asarray(per_user_ndcg[name], dtype=np.float32) for name in MODEL_NAMES},
    )
    return {
        "seed": seed,
        "stage": stage,
        "users_evaluated": len(cohorts),
        "n_items": n_items,
        "n_fit_pairs": fit_info["n_fit_pairs"],
        "models": model_summary,
        "full_catalog": full_catalog_summary,
        "cs_full_pipeline": pipeline_summary,
        "dense_small_matrix_exposure_diagnostic": dense_summary,
        "per_model_user_ndcg": {name: per_user_ndcg[name] for name in MODEL_NAMES},
        "comparisons": comparisons,
        "leakage_checks": {
            "history_truth_item_overlap": 0,
            "strict_timestamp_bands": True,
            "fit_pairs_strictly_before_cut1": True,
            "truth_already_seen_removed": True,
        },
        "runtime_s": round(time.time() - started, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    args = parser.parse_args()
    stage_name = "final_test" if args.stage == "final" else "validation"
    started = time.time()
    meta = json.loads(META_PATH.read_text())
    split = _prepare_split()
    # Reserve the final-test key BEFORE any model scoring.
    key = lock.EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=lock.sha256_file(PROCESSED),
        protocol_id=PROTOCOL_ID,
        split_sha256=split["split_sha"],
        benchmark_family=FAMILY,
    )
    experiment_id = f"kuairec-v2-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "file": str(PROCESSED.relative_to(ROOT)),
            "sha256": lock.sha256_file(PROCESSED),
            "small_file": str(SMALL.relative_to(ROOT)),
            "small_sha256": meta["small_sha256"],
            "raw_sha256": meta["raw_sha256"],
            "license": "CC BY-SA 4.0 per repository LICENSE (Zenodo lists CC BY 4.0); research/diagnostic use only; attribution required",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "k": K,
            "cohort_size": COHORT_SIZE,
            "cohort_seed": COHORT_SEED,
            "candidate_policy": "all unseen test positives (watch_ratio>=2) + 199 sampled negatives per user (shared)",
            "split": "global timestamp 80/90 percentile cutoffs; labels never used for cutoff selection",
            "seeds": list(SEEDS),
        },
        split={
            "sha256": split["split_sha"],
            "evaluable_users": int(len(split["eligible"])),
            "cutoffs": [split["cut1"], split["cut2"]],
        },
        config={
            "bpr_mf": {"dim": 48, "steps": 700, "batch_size": 4096, "negatives": 3, "lr": 0.004},
            "two_tower": {
                "emb_dim": 32,
                "epochs": 2,
                "batch_size": 2048,
                "negatives": 3,
                "lr": 0.05,
                "logq_alpha": 0.5,
            },
            "sasrec": {
                "dim": 48,
                "maxlen": 50,
                "epochs": 2,
                "batch_size": 128,
                "negatives": 64,
                "max_windows_per_user": 2,
            },
            "item_knn": {"similarity": "cosine", "binary": True},
            "cs_engine": {
                "k": K,
                "retrieval_k": 50,
                "profile_half_life_days": 30,
                "full_pipeline_users": FULL_PIPELINE_USERS,
                "retrieval_index": "training-only time-aware popularity + top-100 sequential co-visitation/transition CSR (window=1)",
                "objective": "homepage template with collaborative=0.20; popularity source time_aware=true",
                "repetition_policy": "suppress_consumed",
            },
            "watch_ratio_threshold": WATCH_RATIO_THRESHOLD,
            "stage": args.stage,
        },
        seeds=SEEDS,
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={
            "run": f".venv/bin/python research/benchmarks/run_kuairec.py --stage {args.stage}"
        },
        notes=["Final test is consumed once through research/manifests/final_test_ledger.json."],
    )
    reservation = (
        reserve_final_test(root=ROOT, experiment_id=experiment_id, key=key, manifest=manifest)
        if args.stage == "final"
        else None
    )
    seed_results = []
    for seed in SEEDS:
        print(f"[kuairec] seed {seed} stage {stage_name}", flush=True)
        seed_results.append(_run_seed(split, split, seed, stage_name))
    model_names = list(seed_results[0]["per_model_user_ndcg"].keys())
    aggregate: dict[str, Any] = {}
    for name in model_names:
        hierarchical = stats.hierarchical_seed_bootstrap(
            {res["seed"]: res["per_model_user_ndcg"][name] for res in seed_results},
            n_resamples=1500,
            seed=20261224,
        )
        aggregate[name] = {
            "ndcg_at_10_mean_seeds": float(
                np.mean([res["models"][name]["ndcg_at_10"] for res in seed_results])
            ),
            "seed_results": {str(res["seed"]): res["models"][name] for res in seed_results},
            "hierarchical_seed_bootstrap_ndcg": hierarchical,
        }
    aggregate["cs_full_pipeline"] = {
        "ndcg_at_10_mean_seeds": float(
            np.mean([res["cs_full_pipeline"]["ndcg_at_10"] for res in seed_results])
        ),
        "seed_results": {str(res["seed"]): res["cs_full_pipeline"] for res in seed_results},
    }

    artifact_result = {
        "status": "REAL_DATA",
        "dataset_id": DATASET_ID,
        "protocol_id": PROTOCOL_ID,
        "benchmark_family": FAMILY,
        "seeds": list(SEEDS),
        "k": K,
        "dataset_summary": {
            "n_users": meta["n_users_union"],
            "n_items": meta["n_items_union"],
            "n_interactions_big": meta["big_rows"],
            "n_interactions_small": meta["small_rows"],
            "evaluable_users": int(len(split["eligible"])),
            "evaluation_cohort_users": int(len(split["cohort"])),
            "cohort_seed": COHORT_SEED,
            "cutoffs": {"cut1": split["cut1"], "cut2": split["cut2"]},
            "train_val_test_rows": {
                "train": split["counts"][0],
                "validation": split["counts"][1],
                "test": split["counts"][2],
            },
            "watch_ratio_binary_threshold": WATCH_RATIO_THRESHOLD,
        },
        "aggregate": aggregate,
        "seed_results": [
            {k_: v for k_, v in res.items() if k_ != "per_model_user_ndcg"} for res in seed_results
        ],
        "total_leakage": 0,
        "limitations": [
            "Evaluation cohort is 600 users (seed 7) of 7,176; model fitting uses only those users' train-band interactions (documented cohort restriction).",
            "Primary comparisons use shared sampled candidates (all unseen positives + 199 negatives); full-catalog NDCG is reported only for popularity, time_popularity, item_knn, bpr_mf and two_tower.",
            "SASRec and two-tower baselines are compact reference implementations, not tuned reproductions of the original papers.",
            "KuaRec big matrix exposure is natural, open-platform logged exposure rather than randomized; metrics describe ranking on logged test-band positives and are not unbiased estimates of online uplift.",
            "The small-matrix dense diagnostic is an exposure-shift check, not a strict temporal holdout; engine rankers and SASRec were excluded from it.",
            "Binary relevance uses watch_ratio>=2; graded NDCG uses min(watch_ratio,5)/5 on the sampled scope only.",
            "KuaiRec license: repository LICENSE is CC BY-SA 4.0 while the Zenodo record lists CC BY 4.0; treated conservatively as CC BY-SA 4.0 with attribution.",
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
