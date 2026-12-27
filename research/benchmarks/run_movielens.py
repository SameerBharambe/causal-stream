#!/usr/bin/env python3
"""Real-data benchmark: MovieLens-32M general collaborative recommendation.

Protocol ``movielens32m-per-user-temporal-cohort-v1``
------------------------------------------------------
* Dataset: MovieLens-32M (200,948 users, 87,585 movies, 32,000,204 ratings,
  1995-10-12 to 2023-10-12). Implicit positive interaction = any recorded rating.
* Split: per-user chronological three-band split with strict timestamp bands and
  tie handling. For each user with at least three distinct rating timestamps,
  t1 and t2 are selected from the user's unique timestamps near the 80th and
  90th percentiles so that train (ts < t1), validation (t1 <= ts < t2) and test
  (ts >= t2) are all non-empty. Users with fewer than three distinct timestamps
  contribute all their ratings to training and are not evaluated.
* Training pool: all interactions strictly before the stage cutoff for every
  user (train for validation; train + validation for final test). Held-out
  validation/test bands are never used for item statistics, embeddings or
  model fitting.
* Evaluation cohort: uniform sample of 600 users (cohort seed 7) from all
  evaluable users. All models and paired tests use the same cohort.
* Candidates: all held-out positive items for the user plus 99 sampled
  negatives from items outside the user's history and truth (seed-specific).
  Full-catalog scoring of 87k items for every model/user exceeds this CPU
  budget; the sampled protocol is applied identically to every model.
* Models: popularity, 180-day time-aware popularity, exact item-item cosine KNN
  on all training interactions, BPR-MF trained on all training interactions,
  CausalStream default and relevance rankers. A 100-user subcohort runs the real
  ``RecommendationEngine.recommend`` pipeline for latency/funnel evidence.
* Seeds: 7, 13, 42 affect candidate sampling and BPR initialization. Primary
  inference uses user-cluster paired bootstrap at the primary seed plus
  hierarchical seed-then-user bootstrap across the three seeds.
* Final test is protected by the global content-addressed ledger.

Usage:
    .venv/bin/python research/benchmarks/run_movielens.py --stage validation
    .venv/bin/python research/benchmarks/run_movielens.py --stage final
"""

from __future__ import annotations

import argparse
import ctypes
import gc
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
    TimeAwarePopularity,
)

DATASET_ID = "movielens-32m"
PROTOCOL_ID = "movielens32m-per-user-temporal-cohort-v1"
FAMILY = "general_recommendation"
PROCESSED = ROOT / "research" / "cache" / "processed" / "movielens32m.npz"
CONTENT = ROOT / "research" / "cache" / "processed" / "movielens32m_content.npz"
META_PATH = ROOT / "research" / "cache" / "processed" / "movielens32m_meta.json"
CODE_PATHS = [
    "research/benchmarks/run_movielens.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
    "research/benchmarks/csbench/models.py",
    "research/benchmarks/csbench/engine_bridge.py",
    "src/causal_stream/recommendation.py",
    "src/causal_stream/retrieval_backends.py",
]
SEEDS = (7, 13, 42)
K = 10
N_NEGATIVES = 99
COHORT_SIZE = 600
COHORT_SEED = 7
FULL_PIPELINE_USERS = 50
TS_ORIGIN = 788918400


def _prepare_split() -> dict[str, Any]:
    started = time.time()
    data = np.load(PROCESSED, allow_pickle=False)
    user_idx = data["user_idx"].astype(np.int64)
    item_idx = data["item_idx"].astype(np.int64)
    ts = data["ts_offset"].astype(np.int64) + TS_ORIGIN
    rating = data["rating"].astype(np.float64)
    n_users = int(data["user_ids"].shape[0])
    n_items = int(data["item_ids"].shape[0])

    order = np.lexsort((item_idx, ts, user_idx))
    u_s = user_idx[order]
    i_s = item_idx[order]
    t_s = ts[order]
    r_s = rating[order]
    counts = np.bincount(u_s, minlength=n_users)
    starts = np.zeros(n_users + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    cut1 = np.full(n_users, np.iinfo(np.int64).max, dtype=np.int64)
    cut2 = np.full(n_users, np.iinfo(np.int64).max, dtype=np.int64)
    evaluable = np.zeros(n_users, dtype=bool)
    for u in range(n_users):
        start, stop = int(starts[u]), int(starts[u + 1])
        if stop - start < 5:
            continue
        unique_ts = np.unique(t_s[start:stop])
        m = len(unique_ts)
        if m < 3:
            continue
        t2_idx = max(2, min(int(0.9 * m), m - 1))
        t1_idx = max(1, min(int(0.8 * m), t2_idx - 1))
        cut1[u] = int(unique_ts[t1_idx])
        cut2[u] = int(unique_ts[t2_idx])
        evaluable[u] = True
    evaluable_users = np.flatnonzero(evaluable)
    rng = np.random.default_rng(COHORT_SEED)
    cohort = np.sort(
        rng.choice(evaluable_users, size=min(COHORT_SIZE, len(evaluable_users)), replace=False)
    )
    del u_s, i_s, t_s, r_s, order

    cut1_by_row = cut1[user_idx]
    cut2_by_row = cut2[user_idx]
    is_train = ts < cut1_by_row
    is_val = (ts >= cut1_by_row) & (ts < cut2_by_row)
    is_test = ts >= cut2_by_row
    # Leakage invariants.
    if np.any(is_train & is_val) or np.any(is_val & is_test) or np.any(is_train & is_test):
        raise RuntimeError("overlapping temporal bands")
    cohort_payload = {
        "protocol": PROTOCOL_ID,
        "cohort_seed": COHORT_SEED,
        "cohort_size": int(len(cohort)),
        "raw_user_ids": data["user_ids"][cohort].astype(np.int64).tolist(),
        "cutoffs": {str(int(u)): [int(cut1[u]), int(cut2[u])] for u in cohort.tolist()},
        "band_counts": {
            int(u): [
                int(np.sum(is_train & (user_idx == u))),
                int(np.sum(is_val & (user_idx == u))),
                int(np.sum(is_test & (user_idx == u))),
            ]
            for u in cohort.tolist()
        },
        "evaluable_users": int(len(evaluable_users)),
    }
    split_sha = lock.canonical_sha256(cohort_payload)
    print(
        f"[ml32m] split ready in {time.time() - started:.1f}s: evaluable users {len(evaluable_users)}, "
        f"cohort {len(cohort)}, train/val/test rows {int(is_train.sum())}/{int(is_val.sum())}/{int(is_test.sum())}",
        flush=True,
    )
    return {
        "user_idx": user_idx,
        "item_idx": item_idx,
        "ts": ts,
        "rating": rating,
        "user_ids": data["user_ids"],
        "item_ids": data["item_ids"],
        "n_users": n_users,
        "n_items": n_items,
        "cut1": cut1,
        "cut2": cut2,
        "is_train": is_train,
        "is_val": is_val,
        "is_test": is_test,
        "cohort": cohort,
        "evaluable_users": evaluable_users,
        "split_sha": split_sha,
        "counts": (int(is_train.sum()), int(is_val.sum()), int(is_test.sum())),
    }


def _cohort_stage_data(split: dict[str, Any], stage: str) -> dict[str, Any]:
    is_final = stage == "final_test"
    cutoffs = split["cut2"] if is_final else split["cut1"]
    history_mask = split["is_train"] if not is_final else (split["is_train"] | split["is_val"])
    truth_mask = split["is_test"] if is_final else split["is_val"]
    user_idx = split["user_idx"]
    item_idx = split["item_idx"]
    ts = split["ts"]
    cohorts = split["cohort"]
    history: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    truth: dict[int, np.ndarray] = {}
    for u in cohorts.tolist():
        mask = (user_idx == u) & history_mask
        h_items = item_idx[mask]
        h_ts = ts[mask]
        order = np.argsort(h_ts, kind="mergesort")
        history[u] = (h_items[order].astype(np.int64), h_ts[order].astype(np.int64))
        tmask = (user_idx == u) & truth_mask
        truth[u] = np.unique(item_idx[tmask]).astype(np.int64)
        if len(truth[u]) == 0:
            raise RuntimeError(f"empty truth for cohort user {u}")
        if np.intersect1d(history[u][0], truth[u]).size:
            raise RuntimeError(f"history/truth overlap for cohort user {u}")
    return {
        "cutoffs": cutoffs,
        "history": history,
        "truth": truth,
        "fit_mask": history_mask,
        "truth_mask": truth_mask,
        "is_final": is_final,
    }


def _run_seed(stage_data: dict[str, Any], split: dict[str, Any], seed: int) -> dict[str, Any]:
    started = time.time()
    is_final = stage_data["is_final"]
    cohorts = split["cohort"]
    n_users = split["n_users"]
    n_items = split["n_items"]
    user_idx = split["user_idx"]
    item_idx = split["item_idx"]
    ts = split["ts"]
    fit_mask = stage_data["fit_mask"]
    fit_users = user_idx[fit_mask].astype(np.int64)
    fit_items = item_idx[fit_mask].astype(np.int64)
    fit_ts = ts[fit_mask].astype(np.float64)
    fit_ratings = split["rating"][fit_mask]
    cutoff_global = float(fit_ts.max())

    content = np.load(CONTENT, allow_pickle=False)
    item_genres = content["item_genres"].astype(np.float64)
    item_primary = [str(x) for x in content["item_primary"].tolist()]
    genre_names = [str(x) for x in content["genre_names"].tolist()]
    item_tags = [
        [genre_names[j] for j in range(item_genres.shape[1]) if item_genres[i, j] > 0]
        for i in range(n_items)
    ]

    # Shared candidate lists.
    rng = np.random.default_rng(seed)
    all_items = np.arange(n_items, dtype=np.int64)
    candidate_lists: list[np.ndarray] = []
    for u in cohorts.tolist():
        h_items = stage_data["history"][u][0]
        truth = stage_data["truth"][u]
        excluded = np.concatenate([h_items, truth])
        pool = all_items[~np.isin(all_items, excluded)]
        negatives = rng.choice(pool, size=min(N_NEGATIVES, len(pool)), replace=False).astype(
            np.int64
        )
        candidate_lists.append(np.concatenate([truth, negatives]).astype(np.int64))

    n_fit_events = int(len(fit_users))
    popularity = PopularityModel.fit(n_items, fit_items)
    time_popularity = TimeAwarePopularity.fit(
        n_items, fit_items, fit_ts, cutoff_global, half_life_s=180.0 * 86400.0
    )
    print(
        f"[ml32m seed {seed}] fitting BPR-MF ({round(time.time() - started, 1)}s elapsed)",
        flush=True,
    )
    bpr = BPRMF.fit(
        n_users,
        n_items,
        fit_users,
        fit_items,
        dim=64,
        steps=1000,
        batch_size=4096,
        negatives=4,
        lr=0.003,
        reg=1e-6,
        seed=seed,
    )
    print(
        f"[ml32m seed {seed}] BPR-MF fitted ({round(time.time() - started, 1)}s elapsed); catalog",
        flush=True,
    )
    catalog = engine_bridge.build_real_catalog(
        n_items=n_items,
        train_items=fit_items,
        train_timestamps=fit_ts,
        train_ratings=fit_ratings,
        stage_cutoff=cutoff_global,
        item_embeddings=item_genres,
        item_categories=item_primary,
        item_tags=item_tags,
        half_life_s=180.0 * 86400.0,
    )
    retrieval_index = engine_bridge.build_research_retrieval_index(
        n_items=n_items,
        train_users=fit_users,
        train_items=fit_items,
        train_timestamps=fit_ts,
        stage_cutoff=cutoff_global,
        half_life_s=180.0 * 86400.0,
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=f"movielens32m-train-seed{seed}-v1",
    )
    engine, config = engine_bridge.make_engine(
        catalog,
        k=K,
        retrieval_k=50,
        profile_half_life_s=180.0 * 86400.0,
        retrieval_index=retrieval_index,
    )
    # Release arrays used only for fitting/catalog building before the large
    # item-item structure is allocated (seed-13 final was OOM-killed without this).
    del fit_ts, fit_ratings, content
    gc.collect()
    print(f"[ml32m seed {seed}] fitting ItemKNN on {n_fit_events} interactions", flush=True)
    item_knn = ItemKNN(n_users, n_items, fit_users, fit_items)
    pop_order = np.argsort(popularity.scores, kind="mergesort")
    pop_percentile = np.empty(n_items, dtype=np.float64)
    pop_percentile[pop_order] = np.linspace(0.0, 1.0, n_items)
    long_tail_items = set(pop_order[: n_items // 2].tolist())
    embedding_map = {i: item_genres[i] for i in range(n_items)}

    model_names = [
        "popularity",
        "time_popularity",
        "item_knn",
        "bpr_mf",
        "cs_engine_default",
        "cs_engine_relevance",
    ]
    per_user: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name in model_names}
    per_user_ndcg: dict[str, list[float]] = {name: [] for name in model_names}
    slates: dict[str, list[list[int]]] = {name: [] for name in model_names}
    engine_score_ms: list[float] = []

    # ItemKNN in batches (memory-bounded sparse-dense overlap).
    batch_size = 128
    knn_candidate_scores: dict[int, np.ndarray] = {}
    for start in range(0, len(cohorts), batch_size):
        batch_users = cohorts[start : start + batch_size]
        history_arrays = [stage_data["history"][int(u)][0] for u in batch_users]
        cand_arrays = candidate_lists[start : start + batch_size]
        scores = item_knn.score_batch(history_arrays, cand_arrays)
        for offset, u in enumerate(batch_users.tolist()):
            knn_candidate_scores[u] = np.asarray(scores[offset], dtype=np.float64)
        del scores
    # ItemKNN and the fit arrays are no longer needed after candidate scoring.
    del item_knn, fit_users, fit_items
    gc.collect()
    print(
        f"[ml32m seed {seed}] ItemKNN candidates scored ({round(time.time() - started, 1)}s elapsed)",
        flush=True,
    )

    for position, u in enumerate(cohorts.tolist()):
        h_items, h_ts = stage_data["history"][u]
        candidates = candidate_lists[position]
        truth = stage_data["truth"][u]
        truth_values = [1.0] * len(truth)
        truth_set = set(int(x) for x in truth.tolist())
        scores_by_model = {
            "popularity": popularity.score_candidates(candidates).astype(np.float64),
            "time_popularity": time_popularity.score_candidates(candidates).astype(np.float64),
            "item_knn": knn_candidate_scores[u],
            "bpr_mf": bpr.score_pairs(
                np.full(len(candidates), u, dtype=np.int64), candidates
            ).astype(np.float64),
        }
        coerced = engine_bridge.coerce_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts.astype(np.float64),
            prefix=f"ml-{u}",
            event_type="view",
        )
        profile = engine_bridge.profile_from_events(
            coerced,
            f"u{u}",
            cutoff=float(stage_data["cutoffs"][u]),
            catalog=engine._catalog,
            half_life_s=180.0 * 86400.0,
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
            order = sorted(
                range(len(candidates)),
                key=lambda idx: (-float(scores[idx]), int(candidates[idx])),
            )
            top = [int(candidates[idx]) for idx in order[:K]]
            slate_labels = [1.0 if item in truth_set else 0.0 for item in top]
            value = float(metrics.ndcg_at_k_from_truth(slate_labels, truth_values, K))
            per_user_ndcg[name].append(value)
            per_user[name]["ndcg"].append(value)
            per_user[name]["hit"].append(float(metrics.hit_rate_at_k(slate_labels, K)))
            per_user[name]["mrr"].append(float(metrics.mrr_at_k(slate_labels, K)))
            per_user[name]["recall"].append(
                float(metrics.recall_at_k(sum(int(x) for x in slate_labels), len(truth), K))
            )
            per_user[name]["map"].append(
                float(metrics.average_precision_at_k(slate_labels, K, total_relevant=len(truth)))
            )
            auc_value = metrics.auc_score(labels, scores)
            per_user[name]["auc"].append(float(auc_value) if auc_value is not None else 0.0)
            per_user[name]["pop_pct"].append(float(np.mean(pop_percentile[top])))
            slates[name].append(top)
        if (position + 1) % 200 == 0:
            print(
                f"[ml32m seed {seed}] scored {position + 1}/{len(cohorts)} users "
                f"({round(time.time() - started, 1)}s elapsed)",
                flush=True,
            )

    model_summary: dict[str, Any] = {}
    for name in model_names:
        model_summary[name] = {
            "evaluation": "shared_sampled_candidates",
            "candidate_policy": "all held-out positives + 99 sampled negatives per user",
            "users_evaluated": len(per_user_ndcg[name]),
            "ndcg_at_10": metrics.mean(per_user_ndcg[name]),
            "hit_rate_at_10": metrics.mean(per_user[name]["hit"]),
            "mrr_at_10": metrics.mean(per_user[name]["mrr"]),
            "map_at_10": metrics.mean(per_user[name]["map"]),
            "recall_at_10": metrics.mean(per_user[name]["recall"]),
            "candidate_auc": metrics.mean(per_user[name]["auc"]),
            "catalog_coverage_at_10": len({item for slate in slates[name] for item in slate})
            / n_items,
            "long_tail_exposure_at_10": metrics.long_tail_exposure(slates[name], long_tail_items),
            "mean_recommended_popularity_percentile": metrics.mean(per_user[name]["pop_pct"]),
            "intra_list_diversity": metrics.mean(
                [metrics.intra_list_diversity([slate], embedding_map) for slate in slates[name]]
            ),
        }
    model_summary["cs_engine_default"]["mean_engine_scoring_ms_per_user"] = metrics.mean(
        engine_score_ms
    )
    model_summary["cs_engine_relevance"]["mean_engine_scoring_ms_per_user"] = metrics.mean(
        engine_score_ms
    )

    comparisons: dict[str, Any] = {}
    for name in model_names:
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
        (name for name in model_names if not name.startswith("cs_")),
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

    # Cold-start: anonymous engine slate vs popularity slate against cohort truth.
    cutoff_max = float(stage_data["cutoffs"][split["cohort"]].max())
    anonymous = engine.recommend(
        "anon-research",
        [],
        as_of_ts=cutoff_max,
        knowledge_ts=cutoff_max,
        config=config,
        anonymous=True,
    )
    cold_slate = [int(item.item_id) for item in anonymous.items]
    cold_ndcg = []
    for u in cohorts.tolist():
        truth_set = set(int(x) for x in stage_data["truth"][u].tolist())
        labels = [1.0 if item in truth_set else 0.0 for item in cold_slate]
        cold_ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * len(truth_set), K)))
    pop_slate = [int(x) for x in pop_order[::-1][:K]]
    pop_cold_ndcg = []
    for u in cohorts.tolist():
        truth_set = set(int(x) for x in stage_data["truth"][u].tolist())
        labels = [1.0 if item in truth_set else 0.0 for item in pop_slate]
        pop_cold_ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * len(truth_set), K)))
    cold_start = {
        "engine_anonymous_ndcg_at_10": metrics.mean(cold_ndcg),
        "popularity_ndcg_at_10": metrics.mean(pop_cold_ndcg),
        "engine_slate": cold_slate,
        "popularity_slate": pop_slate,
    }

    # Full pipeline on a fixed subcohort (first 100 cohort users).
    subcohort = cohorts[:FULL_PIPELINE_USERS].tolist()
    pipeline_ndcg: list[float] = []
    pipeline_latency: list[float] = []
    retrieval_hits: list[float] = []
    funnel_sums: dict[str, float] = defaultdict(float)
    repetition_violations = 0
    full_rows = item_idx[stage_data["fit_mask"]]
    full_users = user_idx[stage_data["fit_mask"]]
    # Build per-user event lists once for the subcohort from the full history bands.
    for u in subcohort:
        mask = (user_idx == u) & stage_data["fit_mask"]
        h_items = item_idx[mask].astype(np.int64)
        h_ts = ts[mask].astype(np.float64)
        order = np.argsort(h_ts, kind="mergesort")
        events = engine_bridge.make_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items[order],
            timestamps=h_ts[order],
            prefix=f"mlfull-{u}",
            event_type="view",
        )
        cutoff = float(stage_data["cutoffs"][u])
        started_call = time.perf_counter()
        result = engine.recommend(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config
        )
        pipeline_latency.append((time.perf_counter() - started_call) * 1000.0)
        truth_set = set(int(x) for x in stage_data["truth"][u].tolist())
        slate = [int(item.item_id) for item in result.items]
        labels = [1.0 if item in truth_set else 0.0 for item in slate]
        pipeline_ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * len(truth_set), K)))
        pool = [int(item) for item in result.retrieval_pool]
        retrieval_hits.append(
            sum(1 for item in pool[:50] if item in truth_set) / max(1, len(truth_set))
        )
        for key, value in result.funnel.items():
            funnel_sums[str(key)] += float(value)
        repetition_violations += sum(
            1 for item in slate if item in set(stage_data["history"][u][0].tolist())
        )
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
            key: value / max(1, len(subcohort)) for key, value in sorted(funnel_sums.items())
        },
        "repetition_violations": int(repetition_violations),
        "note": "First 50 cohort users; candidate pool from real engine retrieval (top 50), not the shared sampled set.",
    }

    arrays_path = (
        ROOT
        / "research"
        / "experiments"
        / "_per_user"
        / f"movielens_{stage_data['is_final']}_{seed}.npz"
    )
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrays_path,
        **{name: np.asarray(per_user_ndcg[name], dtype=np.float32) for name in model_names},
    )
    return {
        "seed": seed,
        "stage": "final_test" if is_final else "validation",
        "users_evaluated": len(cohorts),
        "n_items": n_items,
        "n_fit_events": n_fit_events,
        "models": model_summary,
        "cs_full_pipeline": pipeline_summary,
        "cold_start": cold_start,
        "per_model_user_ndcg": {name: per_user_ndcg[name] for name in model_names},
        "comparisons": comparisons,
        "leakage_checks": {
            "history_truth_item_overlap": 0,
            "strict_timestamp_bands": True,
            "fit_events_strictly_before_stage_cutoff": True,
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
    stage_data = _cohort_stage_data(split, stage_name)
    # Reserve the final-test key BEFORE any model scoring.
    dataset_sha = lock.sha256_file(PROCESSED)
    key = lock.EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=dataset_sha,
        protocol_id=PROTOCOL_ID,
        split_sha256=split["split_sha"],
        benchmark_family=FAMILY,
    )
    experiment_id = f"movielens32m-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "file": str(PROCESSED.relative_to(ROOT)),
            "sha256": dataset_sha,
            "raw_sha256": meta["raw_sha256"],
            "ratings_md5": meta["ratings_md5"],
            "license": "GroupLens MovieLens usage license: research only; no commercial/revenue-bearing use; acknowledge GroupLens",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "k": K,
            "cohort_size": COHORT_SIZE,
            "cohort_seed": COHORT_SEED,
            "candidate_policy": "all positives + 99 sampled negatives per user (shared)",
            "split": "per-user chronological three-band split with strict timestamp bands",
            "seeds": list(SEEDS),
        },
        split={"sha256": split["split_sha"], "evaluable_users": int(len(split["evaluable_users"]))},
        config={
            "bpr_mf": {"dim": 64, "steps": 1000, "batch_size": 4096, "negatives": 4, "lr": 0.003},
            "item_knn": {"similarity": "cosine", "binary": True},
            "time_popularity": {"half_life_days": 180},
            "cs_engine": {
                "k": K,
                "retrieval_k": 50,
                "profile_half_life_days": 180,
                "full_pipeline_users": FULL_PIPELINE_USERS,
                "retrieval_index": "training-only time-aware popularity + top-100 sequential co-visitation/transition CSR (window=1)",
                "objective": "homepage template with collaborative=0.20; popularity source time_aware=true",
                "repetition_policy": "suppress_consumed",
            },
        },
        seeds=SEEDS,
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={
            "run": f".venv/bin/python research/benchmarks/run_movielens.py --stage {args.stage}"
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
        print(f"[ml32m] seed {seed} stage {stage_name}", flush=True)
        seed_results.append(_run_seed(stage_data, split, seed))
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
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
    aggregate["cold_start"] = {str(res["seed"]): res["cold_start"] for res in seed_results}

    result = {
        "status": "REAL_DATA",
        "dataset_id": DATASET_ID,
        "dataset_file": str(PROCESSED.relative_to(ROOT)),
        "dataset_sha256": dataset_sha,
        "protocol_id": PROTOCOL_ID,
        "benchmark_family": FAMILY,
        "seeds": list(SEEDS),
        "k": K,
        "dataset_summary": {
            "n_users": meta["n_users"],
            "n_items": meta["n_items"],
            "n_interactions": meta["n_interactions"],
            "ratings_md5": meta["ratings_md5"],
            "evaluable_users": int(len(split["evaluable_users"])),
            "evaluation_cohort_users": int(len(split["cohort"])),
            "cohort_seed": COHORT_SEED,
            "train_val_test_rows": {
                "train": split["counts"][0],
                "validation": split["counts"][1],
                "test": split["counts"][2],
            },
        },
        "aggregate": aggregate,
        "seed_results": [
            {key_: value for key_, value in res.items() if key_ != "per_model_user_ndcg"}
            for res in seed_results
        ],
        "total_leakage": 0,
        "limitations": [
            "Sampled candidate evaluation (all held-out positives + 99 negatives) instead of full 87,585-item ranking; full-catalog scoring across 600 users x 6 models x 3 seeds exceeded the local CPU budget.",
            "Evaluation cohort is 600 of 200,948 users (uniform sample, seed 7); model fitting uses all training-band interactions from all users. Results describe the cohort, not the complete population, and are not comparable to full-catalog leave-one-out papers.",
            "Per-user temporal cutoffs differ by user; strict timestamp bands prevent item overlap and future leakage within each user, but there is no single global cutoff.",
            "Implicit positive = any rating; rating value is used only for item quality, not as graded relevance.",
            "MovieLens usage terms forbid commercial or revenue-bearing use without GroupLens permission; these results are research-only and must not be used as commercial marketing claims.",
            "Three seeds isolate candidate sampling and BPR initialization; seed-level inference with 3 seeds is exploratory.",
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
