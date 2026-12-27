#!/usr/bin/env python3
"""Real-data benchmark: Amazon Reviews 2023 category datasets (sequential next-item).

Protocol ``amazon-2023-category-loo-v1``
----------------------------------------
* Categories acquired without registration: Digital_Music, Gift_Cards,
  Magazine_Subscriptions, Subscription_Boxes (raw ``review_categories`` JSONL
  files from McAuley-Lab/Amazon-Reviews-2023).
* Preprocessing: items with at least 5 interactions in the training pool (all
  interactions excluding each user's last two) are kept. Users need at least
  three interactions among kept items. This is a documented item-support filter,
  not a silent subset.
* Split: per-user chronological leave-one-out. Test target = last item,
  validation target = second-last item, history = all earlier kept items.
  Test history includes the validation item. Ties in timestamp are ordered by
  item index; the count of tied history/target timestamps is reported.
* Candidates: target item + 99 negatives sampled without replacement from kept
  items the user has not interacted with (seed-specific). Shared by all models.
* Baselines: popularity, time-aware popularity (180-day half-life), item-item
  cosine KNN, BPR-MF, two-tower (CausalStream retriever), compact SASRec, and
  CausalStream default/relevance rankers. A separate full-pipeline run on a
  subcohort reports real engine latency and funnel diagnostics.
* Final test is protected by the global content-addressed ledger (one key per
  category). License note: Amazon Reviews 2023 is research data; results are
  not for commercial advertising claims without permission.

Usage:
    .venv/bin/python research/benchmarks/run_amazon.py --category Gift_Cards --stage validation
    .venv/bin/python research/benchmarks/run_amazon.py --category Gift_Cards --stage final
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

from causal_stream.retrieval import TwoTowerRetriever  # noqa: E402
from csbench import engine_bridge, lock, metrics, stats  # noqa: E402
from csbench.experiment import reserve_final_test, write_experiment_artifact  # noqa: E402
from csbench.models import (  # noqa: E402
    BPRMF,
    ItemKNN,
    PopularityModel,
    SASRecBaseline,
    TimeAwarePopularity,
)

FAMILY = "ecommerce_sessions"
K = 10
N_NEGATIVES = 99
MIN_TRAIN_SUPPORT = 5
MAX_COHORT_USERS = 400
COHORT_SEED = 7
SEEDS = (7, 13, 42)
PROCESSED = ROOT / "research" / "cache" / "processed"
CATEGORIES = {
    "Digital_Music": "amazon-digital-music-2023",
    "Gift_Cards": "amazon-gift-cards-2023",
    "Magazine_Subscriptions": "amazon-magazine-subscriptions-2023",
    "Subscription_Boxes": "amazon-subscription-boxes-2023",
}
PROTOCOL_ID = "amazon-2023-category-loo-v1"
CODE_PATHS = [
    "research/benchmarks/run_amazon.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
    "research/benchmarks/csbench/models.py",
    "research/benchmarks/csbench/engine_bridge.py",
    "src/causal_stream/recommendation.py",
    "src/causal_stream/retrieval.py",
]


def _content_features(
    content_path: Path, good_raw_items: np.ndarray, raw_n_items: int
) -> tuple[np.ndarray, list[str], list[list[str]]]:
    content = np.load(content_path, allow_pickle=False)
    idx = np.asarray(good_raw_items, dtype=np.int64)
    has_meta = content["has_meta"][idx].astype(np.float64)
    avg_rating = content["avg_rating"][idx].astype(np.float64)
    rating_number = content["rating_number"][idx].astype(np.float64)
    price = content["price"][idx].astype(np.float64)
    title_len = content["title_len"][idx].astype(np.float64)
    main_category = content["main_category"][idx]

    def _fill_median(values: np.ndarray) -> np.ndarray:
        arr = values.copy()
        finite = np.isfinite(arr)
        median = float(np.median(arr[finite])) if finite.any() else 0.0
        arr[~finite] = median
        return arr

    base = np.column_stack(
        [
            has_meta,
            _fill_median(avg_rating),
            np.log1p(np.maximum(0.0, _fill_median(rating_number))),
            np.log1p(np.maximum(0.0, _fill_median(price))),
            np.log1p(np.maximum(0.0, _fill_median(title_len))),
        ]
    )
    # main_category one-hot for kept items.
    cats_raw = [str(main_category[row]) for row in range(len(idx))]
    unique_cats = sorted(set(cats_raw))
    cat_index = {name: i for i, name in enumerate(unique_cats)}
    onehot = np.zeros((len(idx), len(unique_cats)), dtype=np.float64)
    for row, name in enumerate(cats_raw):
        onehot[row, cat_index[name]] = 1.0
    features = np.column_stack([base, onehot])
    std = features.std(axis=0)
    std[std < 1e-9] = 1.0
    features = (features - features.mean(axis=0)) / std
    norms = np.maximum(1e-12, np.linalg.norm(features, axis=1, keepdims=True))
    features = features / norms
    tags = [[f"meta_{int(has_meta[row])}", cats_raw[row]] for row in range(len(idx))]
    return features, cats_raw, tags


def _build_split(category: str) -> dict[str, Any]:
    dataset_id = CATEGORIES[category]
    data = np.load(PROCESSED / f"{dataset_id}.npz", allow_pickle=False)
    user_raw = data["user_idx"].astype(np.int64)
    item_raw = data["item_idx"].astype(np.int64)
    ts = data["timestamp"].astype(np.int64)
    rating = data["rating"].astype(np.uint8)
    n_users_raw = int(data["user_ids"].shape[0])
    n_items_raw = int(data["item_ids"].shape[0])
    raw_interaction_rows = int(len(user_raw))

    # Deduplicate repeated (user, item) review rows, keeping the latest review.
    dedupe_order = np.lexsort((ts, item_raw, user_raw))
    u_d, i_d, t_d, r_d = (
        user_raw[dedupe_order],
        item_raw[dedupe_order],
        ts[dedupe_order],
        rating[dedupe_order],
    )
    keep = np.ones(len(u_d), dtype=bool)
    keep[:-1] = (u_d[:-1] != u_d[1:]) | (i_d[:-1] != i_d[1:])
    duplicate_rows_removed = int((~keep).sum())
    user_raw, item_raw, ts, rating = u_d[keep], i_d[keep], t_d[keep], r_d[keep]
    del u_d, i_d, t_d, r_d, dedupe_order, keep

    order = np.lexsort((item_raw, ts, user_raw))
    u_s, i_s, t_s, r_s = user_raw[order], item_raw[order], ts[order], rating[order]
    counts = np.bincount(user_raw, minlength=n_users_raw)
    eligible_raw_users = np.flatnonzero(counts >= 3)
    starts = np.searchsorted(u_s, eligible_raw_users)
    ends = np.searchsorted(u_s, eligible_raw_users, side="right")
    exclude = np.zeros(len(u_s), dtype=bool)
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        exclude[end - 2 : end] = True
    train_support = np.bincount(i_s[~exclude], minlength=n_items_raw)
    good_mask = train_support >= MIN_TRAIN_SUPPORT
    good_items_raw = np.flatnonzero(good_mask)

    # Users with >=3 kept-item interactions, ordered chronologically.
    user_starts = np.searchsorted(u_s, np.arange(n_users_raw))
    user_ends = np.searchsorted(u_s, np.arange(n_users_raw), side="right")
    all_user_rows: list[dict[str, Any]] = []
    for raw_user in eligible_raw_users.tolist():
        start, end = int(user_starts[raw_user]), int(user_ends[raw_user])
        rows = [
            (int(i_s[pos]), int(t_s[pos]))
            for pos in range(start, end)
            if good_mask[i_s[pos]]
        ]
        if len(rows) < 3:
            continue
        all_user_rows.append(
            {
                "raw_user": raw_user,
                "items": [row[0] for row in rows],
                "timestamps": [row[1] for row in rows],
            }
        )
    eligible_users_total = len(all_user_rows)
    # Deterministic evaluation cohort: uniform sample of up to MAX_COHORT_USERS
    # without replacement. Runs the pure-Python engine scorer within budget.
    if len(all_user_rows) > MAX_COHORT_USERS:
        rng = np.random.default_rng(COHORT_SEED)
        picked = np.sort(rng.choice(len(all_user_rows), size=MAX_COHORT_USERS, replace=False))
        user_rows = [all_user_rows[int(i)] for i in picked.tolist()]
    else:
        user_rows = all_user_rows
    good_raw_sorted = good_items_raw
    raw_to_compact_item = {int(raw): idx for idx, raw in enumerate(good_raw_sorted.tolist())}
    for row in user_rows:
        row["items"] = [raw_to_compact_item[x] for x in row["items"]]
    n_items = len(good_raw_sorted)
    n_users = len(user_rows)
    train_pairs: list[tuple[int, int]] = []
    val_history: dict[int, list[int]] = {}
    test_history: dict[int, list[int]] = {}
    val_target: dict[int, int] = {}
    test_target: dict[int, int] = {}
    val_target_ts: dict[int, int] = {}
    test_target_ts: dict[int, int] = {}
    user_timestamps: list[list[int]] = []
    ties = 0
    for compact_user, row in enumerate(user_rows):
        items = row["items"]
        timestamps = row["timestamps"]
        train_items = items[:-2]
        train_ts = timestamps[:-2]
        for item, t in zip(train_items, train_ts, strict=True):
            train_pairs.append((compact_user, item))
        val_history[compact_user] = train_items
        test_history[compact_user] = items[:-1]
        val_target[compact_user] = items[-2]
        test_target[compact_user] = items[-1]
        val_target_ts[compact_user] = timestamps[-2]
        test_target_ts[compact_user] = timestamps[-1]
        user_timestamps.append(timestamps)
        if timestamps[-3] == timestamps[-2] or timestamps[-2] == timestamps[-1]:
            ties += 1
    split_payload = {
        "protocol": PROTOCOL_ID,
        "category": category,
        "n_users": n_users,
        "n_items": n_items,
        "cohort_seed": COHORT_SEED,
        "max_cohort_users": MAX_COHORT_USERS,
        "raw_users": [row["raw_user"] for row in user_rows],
        "users": [
            {
                "u": row["raw_user"],
                "train": row["items"][:-2],
                "val": row["items"][-2],
                "test": row["items"][-1],
                "timestamps": row["timestamps"],
            }
            for row in user_rows
        ],
    }
    split_sha = lock.canonical_sha256(split_payload)
    return {
        "dataset_id": dataset_id,
        "category": category,
        "raw_items": good_raw_sorted,
        "n_items": n_items,
        "n_users": n_users,
        "train_pairs": np.asarray(train_pairs, dtype=np.int64),
        "val_history": val_history,
        "test_history": test_history,
        "val_target": val_target,
        "test_target": test_target,
        "val_target_ts": val_target_ts,
        "test_target_ts": test_target_ts,
        "user_timestamps": user_timestamps,
        "raw_users": [row["raw_user"] for row in user_rows],
        "tie_users": ties,
        "split_sha": split_sha,
        "raw_stats": {
            "raw_users": n_users_raw,
            "raw_items": n_items_raw,
            "raw_interactions": raw_interaction_rows,
            "unique_user_item_pairs": int(len(user_raw)),
            "duplicate_user_item_rows_removed": duplicate_rows_removed,
            "eligible_raw_users": int(len(eligible_raw_users)),
            "eligible_users_total": int(eligible_users_total),
            "items_kept": int(n_items),
            "users_kept": int(n_users),
            "cohort_max_users": int(MAX_COHORT_USERS),
            "cohort_seed": int(COHORT_SEED),
            "train_interactions": int(len(train_pairs)),
        },
        "data": data,
    }


def _run_seed(category: str, stage: str, seed: int, split: dict[str, Any], content: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    n_users = split["n_users"]
    n_items = split["n_items"]
    is_final = stage == "final_test"
    history_map = split["test_history"] if is_final else split["val_history"]
    target_map = split["test_target"] if is_final else split["val_target"]
    target_ts_map = split["test_target_ts"] if is_final else split["val_target_ts"]
    # Stage fitting interactions: test stage uses train+validation history;
    # validation stage uses the training prefix only.
    user_ts = split["user_timestamps"]
    fit_users = np.concatenate(
        [np.full(len(history_map[u]), u, dtype=np.int64) for u in range(n_users)]
    )
    fit_items = np.concatenate(
        [np.asarray(history_map[u], dtype=np.int64) for u in range(n_users)]
    )
    fit_ts = np.concatenate(
        [np.asarray(user_ts[u][: len(history_map[u])], dtype=np.float64) for u in range(n_users)]
    )
    cutoff = float(fit_ts.max())

    # Leakage checks.
    leakage = sum(1 for u in range(n_users) if target_map[u] in set(history_map[u]))
    tie_violations = 0
    for u in range(n_users):
        if user_ts[u][len(history_map[u]) - 1] > target_ts_map[u]:
            tie_violations += 1
    if leakage or tie_violations:
        raise RuntimeError(f"leakage={leakage} temporal_violations={tie_violations}")

    # Shared candidate lists (target + 99 sampled negatives).
    rng = np.random.default_rng(seed)
    candidate_lists: list[np.ndarray] = []
    for u in range(n_users):
        excluded = set(history_map[u])
        excluded.add(target_map[u])
        pool = np.asarray([item for item in range(n_items) if item not in excluded], dtype=np.int64)
        n_neg = min(N_NEGATIVES, len(pool))
        negatives = rng.choice(pool, size=n_neg, replace=False)
        candidates = np.concatenate(
            [np.asarray([target_map[u]], dtype=np.int64), negatives.astype(np.int64)]
        )
        candidate_lists.append(candidates)

    popularity = PopularityModel.fit(n_items, fit_items)
    time_popularity = TimeAwarePopularity.fit(
        n_items, fit_items, fit_ts, cutoff, half_life_s=180.0 * 86400.0
    )
    item_knn = ItemKNN(n_users, n_items, fit_users, fit_items)
    bpr = BPRMF.fit(
        n_users,
        n_items,
        fit_users,
        fit_items,
        dim=32,
        steps=900,
        batch_size=1024,
        negatives=4,
        lr=0.005,
        reg=1e-6,
        seed=seed,
    )
    two_tower, _ = TwoTowerRetriever.fit(
        list(zip(fit_users.tolist(), fit_items.tolist(), strict=True)),
        n_users=n_users,
        n_items=n_items,
        emb_dim=32,
        epochs=4,
        batch_size=512,
        negatives=4,
        lr=0.05,
        logq_alpha=0.5,
        seed=seed,
    )
    sasrec_sequences = [history_map[u] for u in range(n_users)]
    sasrec = SASRecBaseline.fit(
        sasrec_sequences,
        n_items,
        dim=32,
        maxlen=20,
        epochs=5,
        batch_size=128,
        lr=0.005,
        n_negatives=64,
        max_windows_per_user=3,
        seed=seed,
    )
    item_embeddings = content["features"].astype(np.float64)
    item_categories = content["categories"]
    item_tags = content["tags"]
    catalog = engine_bridge.build_real_catalog(
        n_items=n_items,
        train_items=fit_items,
        train_timestamps=fit_ts,
        train_ratings=None,
        stage_cutoff=cutoff,
        item_embeddings=item_embeddings,
        item_categories=item_categories,
        item_tags=item_tags,
    )
    engine, config = engine_bridge.make_engine(catalog, k=K, retrieval_k=min(50, n_items))

    # Popularity percentiles for bias diagnostics.
    pop_order = np.argsort(popularity.scores, kind="mergesort")
    pop_percentile = np.empty(n_items, dtype=np.float64)
    pop_percentile[pop_order] = np.linspace(0.0, 1.0, n_items)
    embedding_map = {i: item_embeddings[i] for i in range(n_items)}

    # Precompute user vectors and inputs.
    if two_tower.normalized_user_embeddings is None:
        raise RuntimeError("two tower missing user embeddings")
    user_vectors = two_tower.normalized_user_embeddings
    item_vectors = two_tower.normalized_item_embeddings
    # Batch ItemKNN full-catalog scores are cheap on these small catalogs.
    model_names = [
        "popularity",
        "time_popularity",
        "item_knn",
        "bpr_mf",
        "two_tower",
        "sasrec",
        "cs_engine_default",
        "cs_engine_relevance",
    ]
    per_user: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list) for name in model_names
    }
    slates: dict[str, list[list[int]]] = {name: [] for name in model_names}
    per_user_ndcg: dict[str, list[float]] = {name: [] for name in model_names}
    engine_score_ms: list[float] = []

    # SASRec scores in batches.
    sasrec_scores = sasrec.score_for_histories(
        [history_map[u] for u in range(n_users)], candidate_lists, batch_size=256
    )
    for u in range(n_users):
        h_items = np.asarray(history_map[u], dtype=np.int64)
        candidates = candidate_lists[u]
        truth = {target_map[u]}
        truth_values = [1.0]
        user_pop = popularity.score_candidates(candidates)
        user_time = time_popularity.score_candidates(candidates)
        knn_all = item_knn.full_catalog_scores(u, h_items)
        user_knn = knn_all[candidates].astype(np.float64)
        user_bpr = bpr.score_pairs(np.full(len(candidates), u, dtype=np.int64), candidates).astype(np.float64)
        user_tt = (item_vectors[candidates] @ user_vectors[u]).astype(np.float64)
        user_sas = np.asarray(sasrec_scores[u], dtype=np.float64)
        # Engine profiles and scores.
        coerced = engine_bridge.coerce_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=np.asarray(user_ts[u][: len(h_items)], dtype=np.float64),
            prefix=f"az-{u}",
            event_type="purchase",
        )
        profile = engine_bridge.profile_from_events(
            coerced,
            f"u{u}",
            cutoff=float(target_ts_map[u]),
            catalog=engine._catalog,
            half_life_s=180.0 * 86400.0,
        )
        candidate_items = [engine._catalog[int(item)] for item in candidates]
        started_engine = time.perf_counter()
        engine_default = engine_bridge.engine_default_scores(engine, config, profile, candidate_items)
        engine_relevance = engine_bridge.engine_relevance_scores(engine, config, profile, candidate_items)
        engine_score_ms.append((time.perf_counter() - started_engine) * 1000.0)
        scores_by_model = {
            "popularity": user_pop,
            "time_popularity": user_time,
            "item_knn": user_knn,
            "bpr_mf": user_bpr,
            "two_tower": user_tt,
            "sasrec": user_sas,
            "cs_engine_default": engine_default,
            "cs_engine_relevance": engine_relevance,
        }
        labels = np.asarray([1.0 if int(c) in truth else 0.0 for c in candidates])
        for name, scores in scores_by_model.items():
            order = sorted(
                range(len(candidates)),
                key=lambda index: (-float(scores[index]), int(candidates[index])),
            )
            top = [int(candidates[index]) for index in order[:K]]
            slate_labels = [1.0 if item in truth else 0.0 for item in top]
            value = metrics.ndcg_at_k_from_truth(slate_labels, truth_values, K)
            per_user_ndcg[name].append(float(value))
            per_user[name]["ndcg"].append(float(value))
            per_user[name]["hit"].append(float(metrics.hit_rate_at_k(slate_labels, K)))
            per_user[name]["mrr"].append(float(metrics.mrr_at_k(slate_labels, K)))
            per_user[name]["recall"].append(float(metrics.recall_at_k(sum(int(x) for x in slate_labels), 1, K)))
            auc_value = metrics.auc_score(labels, scores)
            per_user[name]["auc"].append(float(auc_value) if auc_value is not None else 0.0)
            per_user[name]["pop_pct"].append(float(np.mean(pop_percentile[top])))
            slates[name].append(top)

    model_summary: dict[str, Any] = {}
    for name in model_names:
        model_summary[name] = {
            "evaluation": "shared_sampled_candidates",
            "candidate_policy": "1 target + 99 sampled negatives per user",
            "users_evaluated": len(per_user_ndcg[name]),
            "ndcg_at_10": metrics.mean(per_user_ndcg[name]),
            "hit_rate_at_10": metrics.mean(per_user[name]["hit"]),
            "mrr_at_10": metrics.mean(per_user[name]["mrr"]),
            "recall_at_10": metrics.mean(per_user[name]["recall"]),
            "candidate_auc": metrics.mean(per_user[name]["auc"]),
            "mean_recommended_popularity_percentile": metrics.mean(per_user[name]["pop_pct"]),
            "catalog_coverage_at_10": len({item for slate in slates[name] for item in slate}) / n_items,
            "intra_list_diversity": metrics.mean(
                [
                    metrics.intra_list_diversity([slate], embedding_map)
                    for slate in slates[name]
                ]
            ),
        }
    model_summary["cs_engine_default"]["mean_engine_scoring_ms_per_user"] = metrics.mean(engine_score_ms)
    model_summary["cs_engine_relevance"]["mean_engine_scoring_ms_per_user"] = metrics.mean(engine_score_ms)

    # Paired comparisons vs popularity and vs engine default.
    comparisons: dict[str, Any] = {}
    for name in model_names:
        if name == "popularity":
            continue
        diffs = [
            float(a) - float(b)
            for a, b in zip(per_user_ndcg[name], per_user_ndcg["popularity"], strict=True)
        ]
        comparisons[f"{name}_vs_popularity"] = stats.cluster_bootstrap_paired(
            diffs, None, n_resamples=2000, seed=20261224 + seed, confidence=0.95
        )
    comparisons["cs_engine_relevance_vs_cs_engine_default"] = stats.cluster_bootstrap_paired(
        [
            float(a) - float(b)
            for a, b in zip(
                per_user_ndcg["cs_engine_relevance"], per_user_ndcg["cs_engine_default"], strict=True
            )
        ],
        None,
        n_resamples=2000,
        seed=20261224 + seed,
        confidence=0.95,
    )
    best_baseline = max(
        (name for name in model_names if not name.startswith("cs_")),
        key=lambda name: model_summary[name]["ndcg_at_10"],
    )
    comparisons["cs_engine_relevance_vs_best_baseline"] = stats.cluster_bootstrap_paired(
        [
            float(a) - float(b)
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

    # Full pipeline on a fixed subcohort (first 150 users) to measure real latency.
    subcohort = list(range(min(150, n_users)))
    pipeline_ndcg: list[float] = []
    pipeline_latency: list[float] = []
    retrieval_recall: list[float] = []
    funnel_sums: dict[str, float] = defaultdict(float)
    repetition_violations = 0
    for u in subcohort:
        h_items = np.asarray(history_map[u], dtype=np.int64)
        events = engine_bridge.make_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=np.asarray(user_ts[u][: len(h_items)], dtype=np.float64),
            prefix=f"azfull-{u}",
            event_type="purchase",
        )
        started_call = time.perf_counter()
        result = engine.recommend(
            f"u{u}",
            events,
            as_of_ts=float(target_ts_map[u]),
            knowledge_ts=float(target_ts_map[u]),
            config=config,
        )
        pipeline_latency.append((time.perf_counter() - started_call) * 1000.0)
        slate = [int(item.item_id) for item in result.items]
        labels = [1.0 if item == target_map[u] else 0.0 for item in slate]
        pipeline_ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0], K)))
        pool = [int(item) for item in result.retrieval_pool]
        retrieval_recall.append(1.0 if target_map[u] in pool[:50] else 0.0)
        for key, value in result.funnel.items():
            funnel_sums[str(key)] += float(value)
        recent = set(split["val_history"][u] if is_final else history_map[u])
        repetition_violations += sum(1 for item in slate if item in recent)
    pipeline_summary = {
        "evaluation": "full_pipeline_independent_pool",
        "users_evaluated": len(subcohort),
        "ndcg_at_10": metrics.mean(pipeline_ndcg),
        "retrieval_hit_rate_at_50": metrics.mean(retrieval_recall),
        "latency_ms": {
            "p50": float(np.percentile(pipeline_latency, 50)) if pipeline_latency else 0.0,
            "p95": float(np.percentile(pipeline_latency, 95)) if pipeline_latency else 0.0,
            "p99": float(np.percentile(pipeline_latency, 99)) if pipeline_latency else 0.0,
            "mean": metrics.mean(pipeline_latency),
            "users": len(subcohort),
        },
        "funnel_avg": {key: value / max(1, len(subcohort)) for key, value in sorted(funnel_sums.items())},
        "repetition_violations": int(repetition_violations),
        "note": "Subcohort of the first 150 users; candidate pool from real engine retrieval (top 50), not the shared sampled set.",
    }

    arrays_path = ROOT / "research" / "experiments" / "_per_user" / f"amazon_{category}_{stage}_{seed}.npz"
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrays_path,
        **{name: np.asarray(per_user_ndcg[name], dtype=np.float32) for name in model_names},
    )
    return {
        "seed": seed,
        "stage": stage,
        "protocol_id": PROTOCOL_ID,
        "users_evaluated": n_users,
        "n_items": n_items,
        "split_sha256": split["split_sha"],
        "n_fit_events": int(len(fit_users)),
        "models": model_summary,
        "cs_full_pipeline": pipeline_summary,
        "per_model_user_ndcg": {name: per_user_ndcg[name] for name in model_names},
        "comparisons": comparisons,
        "leakage_checks": {
            "target_in_history": int(leakage),
            "timestamp_order_violations": int(tie_violations),
            "timestamp_tie_users": int(split["tie_users"]),
            "train_validation_test_disjoint_bands": True,
        },
        "runtime_s": round(time.time() - started, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True, choices=sorted(CATEGORIES))
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    args = parser.parse_args()
    stage_name = "final_test" if args.stage == "final" else "validation"
    category = args.category
    dataset_id = CATEGORIES[category]
    started = time.time()

    split = _build_split(category)
    # Reserve the final-test key BEFORE any model scoring.
    dataset_file = PROCESSED / f"{dataset_id}.npz"
    dataset_sha = lock.sha256_file(dataset_file)
    split_sha = split["split_sha"]
    key = lock.EvaluationKey(
        dataset_id=dataset_id,
        dataset_sha256=dataset_sha,
        protocol_id=PROTOCOL_ID,
        split_sha256=split_sha,
        benchmark_family=FAMILY,
    )
    experiment_id = f"{dataset_id}-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": dataset_id,
            "category": category,
            "file": str(dataset_file.relative_to(ROOT)),
            "sha256": dataset_sha,
            "license": "Amazon Reviews 2023 research terms; non-commercial publication only with permission",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "k": K,
            "min_item_train_support": MIN_TRAIN_SUPPORT,
            "candidate_policy": "1 target + 99 sampled negatives per user (shared)",
            "seeds": list(SEEDS),
            "split": "per-user chronological leave-one-out (test=last, val=second-last)",
        },
        split={"sha256": split_sha, "stats": split["raw_stats"]},
        config={
            "bpr_mf": {"dim": 32, "steps": 900, "batch_size": 1024, "negatives": 4, "lr": 0.005},
            "two_tower": {"emb_dim": 32, "epochs": 4, "batch_size": 512, "negatives": 4, "lr": 0.05},
            "sasrec": {"dim": 32, "maxlen": 20, "epochs": 5, "batch_size": 128, "n_negatives": 64, "max_windows_per_user": 3},
            "item_knn": {"similarity": "cosine", "binary": True},
            "cs_engine": {"k": K, "retrieval_k": 50, "profile_half_life_s": 180 * 86400, "subcohort_full_pipeline": 150},
        },
        seeds=SEEDS,
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={"run": f".venv/bin/python research/benchmarks/run_amazon.py --category {category} --stage {args.stage}"},
        notes=["Final test is consumed once through research/manifests/final_test_ledger.json."],
    )
    reservation = (
        reserve_final_test(root=ROOT, experiment_id=experiment_id, key=key, manifest=manifest)
        if args.stage == "final"
        else None
    )
    good_raw = split["raw_items"]
    data = split["data"]

    raw_content_path = PROCESSED / f"{dataset_id}_content.npz"
    features, cats, tags = _content_features(raw_content_path, good_raw, int(data["item_ids"].shape[0]))
    content = {"features": features, "categories": cats, "tags": tags}

    seed_results = []
    for seed in SEEDS:
        print(f"[amazon:{category}] seed {seed} stage {stage_name}", flush=True)
        seed_results.append(_run_seed(category, stage_name, seed, split, content))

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

    result = {
        "status": "REAL_DATA",
        "dataset_id": dataset_id,
        "dataset_file": str(dataset_file.relative_to(ROOT)),
        "dataset_sha256": dataset_sha,
        "protocol_id": PROTOCOL_ID,
        "benchmark_family": FAMILY,
        "category": category,
        "seeds": list(SEEDS),
        "k": K,
        "dataset_summary": split["raw_stats"],
        "aggregate": aggregate,
        "seed_results": [
            {key_: value for key_, value in res.items() if key_ != "per_model_user_ndcg"}
            for res in seed_results
        ],
        "total_leakage": sum(
            res["leakage_checks"]["target_in_history"] + res["leakage_checks"]["timestamp_order_violations"]
            for res in seed_results
        ),
        "limitations": [
            "Amazon Reviews 2023 category files contain review events only; exposures, impressions and negative feedback are not observed.",
            "Per-user leave-one-out is a sequential next-item protocol, not a causal or unbiased policy evaluation.",
            "Item filter keeps items with >=5 training-pool interactions; results do not describe the full long-tail catalog.",
            "Small acquired categories have sparse users; Subscription_Boxes has very few eligible users and wide uncertainty.",
            "Category-specific numbers are not directly comparable to published Amazon benchmark results that use different categories, 5-core filtering and full-catalog ranking.",
            "License: Amazon Reviews 2023 research terms; results are not for commercial advertising claims without permission.",
            "Three seeds isolate candidate sampling and model initialization; seed-level inference with 3 seeds is exploratory.",
        ],
        "runtime_s": round(time.time() - started, 1),
    }
    artifact = write_experiment_artifact(
        root=ROOT,
        experiment_id=experiment_id,
        manifest=manifest,
        result=result,
        final_test=args.stage == "final",
        key=key,
        reservation=reservation,
    )
    print(json.dumps(artifact, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
