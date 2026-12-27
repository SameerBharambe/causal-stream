#!/usr/bin/env python3
"""Validation-only upgrade experiments on MovieLens-32M (single seed 7).

Measures, without touching the final-test ledger:
1. Full-catalog retrieval Recall@50/100/500/1000 for popularity, time-aware
   popularity, exact ItemKNN, BPR two-tower embeddings, content two-tower,
   GRU4Rec, BERT4Rec and reciprocal-rank fusion (RRF hybrid).
2. Full-pipeline engine on 50 cohort users: prior configuration (genre content
   embeddings, suppress_recent) vs upgraded configuration (BPR embeddings,
   versioned retrieval index, item-item/session/time-popularity sources,
   suppress_consumed repetition policy).
3. LightGBM LambdaMART on shared candidates with validation users split 300/300
   between ranker fitting and evaluation, plus feature-group ablations.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

import run_movielens as ml  # noqa: E402
from csbench import advanced_models as adv  # noqa: E402
from csbench import engine_bridge, metrics, stats  # noqa: E402
from csbench.models import BPRMF, ItemKNN, PopularityModel, TimeAwarePopularity  # noqa: E402

from causal_stream.method_registry import get_method  # noqa: E402
from causal_stream.recommendation import (  # noqa: E402
    CandidateSourceConfig,
    HardConstraints,
    RecommendationEngine,
    RerankConfig,
    build_experience_config,
)
from causal_stream.retrieval_backends import reciprocal_rank_fusion  # noqa: E402

OUT = ROOT / "research" / "experiments" / "upgrade-movielens-validation-20261224"
SEED = 7
K_RETRIEVAL = 1000
FULL_PIPELINE_USERS = 50
N_NEGATIVES = 99
HALF_LIFE = 180.0 * 86400.0

FEATURE_NAMES = [
    "log_popularity",
    "log_time_popularity",
    "log_item_count",
    "freshness",
    "quality",
    "content_cosine",
    "bpr_score",
    "item_knn_cosine_score",
    "item_knn_legacy_score",
    "gru4rec_score",
    "bert4rec_score",
    "log_user_activity",
    "user_mean_rating",
]


def _log(message: str) -> None:
    print(f"[ml-upgrade {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _topk_excluding(scores: np.ndarray, histories: list[np.ndarray], k: int) -> np.ndarray:
    work = np.array(scores, dtype=np.float32, copy=True)
    n_items = work.shape[1]
    for row, hist in enumerate(histories):
        arr = np.asarray(hist, dtype=np.int64)
        arr = arr[(arr >= 0) & (arr < n_items)]
        work[row, arr] = -np.inf
    k_eff = min(int(k), n_items)
    part = np.argpartition(-work, kth=k_eff - 1, axis=1)[:, :k_eff]
    vals = np.take_along_axis(work, part, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1).astype(np.int64)


def _retrieval_metrics(
    top_ids: np.ndarray, cohort: np.ndarray, truth: dict[int, np.ndarray]
) -> dict[str, float]:
    recalls: dict[int, list[float]] = {50: [], 100: [], 500: [], 1000: []}
    ndcg10: list[float] = []
    for row, user in enumerate(cohort.tolist()):
        rel = set(int(x) for x in truth[int(user)].tolist())
        ranked = top_ids[row].tolist()
        for k in recalls:
            recalls[k].append(len(set(ranked[:k]) & rel) / max(1, len(rel)))
        labels = [1.0 if item in rel else 0.0 for item in ranked[:10]]
        ndcg10.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * len(rel), 10)))
    return {
        "recall_at_50": metrics.mean(recalls[50]),
        "recall_at_100": metrics.mean(recalls[100]),
        "recall_at_500": metrics.mean(recalls[500]),
        "recall_at_1000": metrics.mean(recalls[1000]),
        "ndcg_at_10": metrics.mean(ndcg10),
        "users_evaluated": len(cohort),
    }


def _engine_eval(
    engine: RecommendationEngine,
    config: Any,
    cohort: np.ndarray,
    stage: dict[str, Any],
    split: dict[str, Any],
    users: list[int],
) -> dict[str, Any]:
    ts = split["ts"]
    item_idx = split["item_idx"]
    user_idx = split["user_idx"]
    ndcg: list[float] = []
    recall50: list[float] = []
    latencies: list[float] = []
    violations_all = 0
    violations_recent = 0
    fallback_count = 0
    for u in users:
        mask = (user_idx == u) & stage["fit_mask"]
        h_items = item_idx[mask].astype(np.int64)
        h_ts = ts[mask].astype(np.float64)
        order = np.argsort(h_ts, kind="mergesort")
        h_items, h_ts = h_items[order], h_ts[order]
        events = engine_bridge.make_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts,
            prefix=f"mlup-{u}",
            event_type="view",
        )
        cutoff = float(stage["cutoffs"][u])
        started = time.perf_counter()
        result = engine.recommend(f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config)
        latencies.append((time.perf_counter() - started) * 1000.0)
        truth_set = set(int(x) for x in stage["truth"][u].tolist())
        slate = [int(item.item_id) for item in result.items]
        labels = [1.0 if item in truth_set else 0.0 for item in slate]
        ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * max(1, len(truth_set)), 10)))
        pool = [int(item) for item in result.retrieval_pool]
        recall50.append(len(set(pool[:50]) & truth_set) / max(1, len(truth_set)))
        history_set = set(int(x) for x in stage["history"][u][0].tolist())
        recent_set = set(int(x) for x in h_items[h_ts >= cutoff - 30.0 * 86400.0].tolist())
        violations_all += sum(1 for item in slate if item in history_set)
        violations_recent += sum(1 for item in slate if item in recent_set)
        fallback_count += int(result.fallback)
    return {
        "users_evaluated": len(users),
        "ndcg_at_10": metrics.mean(ndcg),
        "retrieval_recall_at_50": metrics.mean(recall50),
        "repetition_violations_all_time": int(violations_all),
        "repetition_violations_last_30d": int(violations_recent),
        "slate_positions": len(users) * ml.K,
        "repetition_rate_all_time": violations_all / max(1, len(users) * ml.K),
        "repetition_rate_last_30d": violations_recent / max(1, len(users) * ml.K),
        "fallback_users": int(fallback_count),
        "latency_ms": {
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
            "p99": float(np.percentile(latencies, 99)),
            "mean": metrics.mean(latencies),
        },
        "retrieval_index_version": (
            engine._retrieval_index.version if engine._retrieval_index is not None else None
        ),
    }


def main() -> int:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    _log("preparing MovieLens split (shared protocol v1, validation band only)")
    split = ml._prepare_split()
    stage = ml._cohort_stage_data(split, "validation")
    cohort = split["cohort"]
    n_users, n_items = split["n_users"], split["n_items"]
    user_idx, item_idx, ts, rating = split["user_idx"], split["item_idx"], split["ts"], split["rating"]
    fit_mask = stage["fit_mask"]
    fit_users = user_idx[fit_mask].astype(np.int64)
    fit_items = item_idx[fit_mask].astype(np.int64)
    fit_ts = ts[fit_mask].astype(np.float64)
    fit_ratings = rating[fit_mask].astype(np.float64)
    cutoff_global = float(fit_ts.max())
    history_arrays = [stage["history"][int(u)][0] for u in cohort.tolist()]
    histories = history_arrays
    truth = stage["truth"]

    content = np.load(ml.CONTENT, allow_pickle=False)
    item_genres = content["item_genres"].astype(np.float64)
    item_primary = [str(x) for x in content["item_primary"].tolist()]
    genre_names = [str(x) for x in content["genre_names"].tolist()]
    item_tags = [
        [genre_names[j] for j in range(item_genres.shape[1]) if item_genres[i, j] > 0]
        for i in range(n_items)
    ]
    genre_norms = np.maximum(1e-12, np.linalg.norm(item_genres, axis=1, keepdims=True))
    genres_norm = (item_genres / genre_norms).astype(np.float32)

    # Shared sampled candidates (same recipe as the frozen protocol, seed 7).
    rng = np.random.default_rng(SEED)
    all_items = np.arange(n_items, dtype=np.int64)
    candidate_lists: list[np.ndarray] = []
    for u in cohort.tolist():
        excluded = np.concatenate([stage["history"][u][0], truth[u]])
        pool = all_items[~np.isin(all_items, excluded)]
        negatives = rng.choice(pool, size=min(N_NEGATIVES, len(pool)), replace=False).astype(np.int64)
        candidate_lists.append(np.concatenate([truth[u], negatives]).astype(np.int64))

    popularity = PopularityModel.fit(n_items, fit_items)
    time_popularity = TimeAwarePopularity.fit(n_items, fit_items, fit_ts, cutoff_global, half_life_s=HALF_LIFE)
    item_counts = np.bincount(fit_items, minlength=n_items).astype(np.float64)
    rating_sum = np.bincount(fit_items, weights=np.clip(fit_ratings, 0.0, 5.0), minlength=n_items)
    item_quality = np.divide(rating_sum, np.maximum(1.0, item_counts), out=np.zeros(n_items), where=item_counts > 0) / 5.0
    last_ts = np.zeros(n_items, dtype=np.float64)
    np.maximum.at(last_ts, fit_items, fit_ts)
    freshness = np.exp(-np.maximum(0.0, cutoff_global - last_ts) / 60.0 / HALF_LIFE)
    user_activity = np.bincount(fit_users, minlength=n_users).astype(np.float64)
    user_rating_sum = np.bincount(fit_users, weights=fit_ratings, minlength=n_users)
    user_mean_rating = np.divide(user_rating_sum, np.maximum(1.0, user_activity), out=np.zeros(n_users), where=user_activity > 0)
    del rating_sum, user_rating_sum, content
    gc.collect()

    results: dict[str, Any] = {
        "status": "REAL_DATA_VALIDATION_ONLY",
        "dataset_id": ml.DATASET_ID,
        "protocol_id": ml.PROTOCOL_ID + "+upgrade-validation-seed7",
        "seed": SEED,
        "cohort_size": int(len(cohort)),
        "n_items": n_items,
        "note": "Validation band only. No final-test key was consumed; final-test artifacts are unchanged.",
        "retrieval": {},
        "full_pipeline": {},
        "ranking": {},
        "registry_snapshot": [
            get_method(mid)["id"]
            for mid in ("cs.retrieval.index_artifact", "cs.rerank.repetition", "research.lightgcn", "research.lambda_mart")
        ],
    }
    retrieval: dict[str, Any] = {}
    top_lists: dict[str, np.ndarray] = {}

    # --- Popularity and time-aware popularity ---
    for name, scores in (("popularity", popularity.scores), ("time_popularity", time_popularity.scores)):
        t0 = time.perf_counter()
        top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
        pop_order = np.argsort(-scores, kind="stable")
        masked = pop_order
        for row, hist in enumerate(histories):
            hset = set(int(x) for x in hist.tolist())
            keep = [int(i) for i in masked if int(i) not in hset][:K_RETRIEVAL]
            top[row, : len(keep)] = keep
        retrieval[name] = _retrieval_metrics(top, cohort, truth)
        retrieval[name]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
        top_lists[name] = top
        _log(f"{name}: ndcg@10={retrieval[name]['ndcg_at_10']:.4f} recall@100={retrieval[name]['recall_at_100']:.4f}")

    # --- Content two-tower (genre profile) ---
    t0 = time.perf_counter()
    profiles = np.zeros((len(cohort), item_genres.shape[1]), dtype=np.float64)
    for row, hist in enumerate(histories):
        valid = hist[(hist >= 0) & (hist < n_items)]
        if len(valid):
            vec = item_genres[valid].mean(axis=0)
            profiles[row] = vec / max(1e-12, float(np.linalg.norm(vec)))
    content_top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
    content_block = 100
    for start in range(0, len(cohort), content_block):
        stop = min(len(cohort), start + content_block)
        scores = (profiles[start:stop] @ genres_norm.T).astype(np.float32)
        content_top[start:stop] = _topk_excluding(scores, histories[start:stop], K_RETRIEVAL)
    retrieval["content_genre"] = _retrieval_metrics(content_top, cohort, truth)
    retrieval["content_genre"]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
    top_lists["content_genre"] = content_top
    _log(f"content_genre: ndcg@10={retrieval['content_genre']['ndcg_at_10']:.4f} recall@100={retrieval['content_genre']['recall_at_100']:.4f}")

    # --- ItemKNN: full-catalog top-K and shared-candidate scores ---
    _log("fitting ItemKNN and scoring full catalog top-1000 (batch 64)")
    t0 = time.perf_counter()
    item_knn = ItemKNN(n_users, n_items, fit_users, fit_items)
    _log(f"ItemKNN structure built in {time.perf_counter() - t0:.1f}s")
    knn_top, _ = adv.item_knn_full_catalog_topk(item_knn, histories, K_RETRIEVAL, batch_size=64)
    knn_seconds = time.perf_counter() - t0
    retrieval["item_knn"] = _retrieval_metrics(knn_top, cohort, truth)
    retrieval["item_knn"]["seconds_per_user"] = knn_seconds / len(cohort)
    retrieval["item_knn"]["note"] = "true cosine KNN; seconds include one-time sparse structure build"
    top_lists["item_knn"] = knn_top
    _log(f"item_knn: ndcg@10={retrieval['item_knn']['ndcg_at_10']:.4f} recall@100={retrieval['item_knn']['recall_at_100']:.4f} total={knn_seconds:.1f}s")

    knn_candidate_scores: dict[int, np.ndarray] = {}
    knn_legacy_scores: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    for start in range(0, len(cohort), 128):
        stop = min(len(cohort), start + 128)
        scores = item_knn.score_batch(histories[start:stop], candidate_lists[start:stop])
        for offset, u in enumerate(cohort[start:stop].tolist()):
            knn_legacy_scores[u] = np.asarray(scores[offset], dtype=np.float64)
        cosine_scores = adv.item_knn_score_batch(
            item_knn, histories[start:stop], candidate_lists[start:stop], weighting="cosine"
        )
        for offset, u in enumerate(cohort[start:stop].tolist()):
            knn_candidate_scores[u] = np.asarray(cosine_scores[offset], dtype=np.float64)
    _log(f"ItemKNN shared-candidate scores (cosine + legacy) in {time.perf_counter() - t0:.1f}s")
    del item_knn
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)

    # --- BPR-MF two-tower embeddings, full catalog + candidate scores ---
    _log("fitting BPR-MF (dim 64, 800 steps, seed 7)")
    t0 = time.perf_counter()
    bpr = BPRMF.fit(
        n_users, n_items, fit_users, fit_items, dim=64, steps=800, batch_size=4096,
        negatives=4, lr=0.003, reg=1e-6, seed=SEED,
    )
    _log(f"BPR fitted in {time.perf_counter() - t0:.1f}s")
    bpr_item = bpr.item_factors.astype(np.float32)
    bpr_user = bpr.user_factors.astype(np.float32)
    bpr_top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
    bpr_cand_scores: list[np.ndarray] = []
    for start in range(0, len(cohort), 100):
        stop = min(len(cohort), start + 100)
        block_users = cohort[start:stop]
        scores = bpr_user[block_users] @ bpr_item.T
        bpr_top[start:stop] = _topk_excluding(scores, histories[start:stop], K_RETRIEVAL)
        for row in range(start, stop):
            cand = candidate_lists[row]
            u = int(cohort[row])
            bpr_cand_scores.append((bpr_user[u] * bpr_item[cand]).sum(axis=1).astype(np.float64))
    retrieval["bpr_mf"] = _retrieval_metrics(bpr_top, cohort, truth)
    retrieval["bpr_mf"]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
    top_lists["bpr_mf"] = bpr_top
    _log(f"bpr_mf: ndcg@10={retrieval['bpr_mf']['ndcg_at_10']:.4f} recall@100={retrieval['bpr_mf']['recall_at_100']:.4f}")

    # --- Sequential models: GRU4Rec and BERT4Rec ---
    _log("building train sequences and fitting GRU4Rec/BERT4Rec (compact CPU)")
    seqs = adv.user_sequences(fit_users, fit_items, fit_ts, maxlen=50)
    _log(f"sequences: {len(seqs)} users")
    seq_cand_scores: dict[str, list[np.ndarray]] = {"gru4rec": [None] * len(cohort), "bert4rec": [None] * len(cohort)}  # type: ignore[list-item]
    for name, model_cls in (("gru4rec", adv.GRU4Rec), ("bert4rec", adv.BERT4Rec)):
        t0 = time.perf_counter()
        model = model_cls.fit(
            seqs, n_items, dim=32, maxlen=30, epochs=1, steps_per_epoch=150, batch_size=256,
            negatives=32, lr=0.003, max_windows_per_user=1, seed=SEED,
        )
        fit_seconds = time.perf_counter() - t0
        top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
        t1 = time.perf_counter()
        for start in range(0, len(cohort), 100):
            stop = min(len(cohort), start + 100)
            dense = model.full_catalog_scores(histories[start:stop])
            top[start:stop] = _topk_excluding(dense, histories[start:stop], K_RETRIEVAL)
            for local, row in enumerate(range(start, stop)):
                seq_cand_scores[name][row] = dense[local, candidate_lists[row]].astype(np.float64)
        retrieval[name] = _retrieval_metrics(top, cohort, truth)
        retrieval[name]["train_seconds"] = fit_seconds
        retrieval[name]["seconds_per_user_scoring"] = (time.perf_counter() - t1) / len(cohort)
        top_lists[name] = top
        _log(f"{name}: ndcg@10={retrieval[name]['ndcg_at_10']:.4f} recall@100={retrieval[name]['recall_at_100']:.4f} train={fit_seconds:.1f}s")
        del model
        gc.collect()

    # --- RRF hybrid fusion ---
    t0 = time.perf_counter()
    weights = {"item_knn": 1.0, "bpr_mf": 1.0, "gru4rec": 1.0, "content_genre": 0.5, "popularity": 0.25, "time_popularity": 0.25}
    fused_top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
    for row in range(len(cohort)):
        ranked = {name: top_lists[name][row].tolist() for name in weights}
        fused = reciprocal_rank_fusion(ranked, weights=weights, k=60, limit=K_RETRIEVAL)
        fused_top[row] = [int(r["item_id"]) for r in fused] if fused else 0
    retrieval["rrf_hybrid"] = _retrieval_metrics(fused_top, cohort, truth)
    retrieval["rrf_hybrid"]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
    retrieval["rrf_hybrid"]["fusion_weights"] = weights
    top_lists["rrf_hybrid"] = fused_top
    _log(f"rrf_hybrid: ndcg@10={retrieval['rrf_hybrid']['ndcg_at_10']:.4f} recall@100={retrieval['rrf_hybrid']['recall_at_100']:.4f}")
    results["retrieval"] = retrieval

    # --- Full pipeline: prior vs upgraded engine ---
    _log("running full pipeline comparison on 50 users")
    engine_users = cohort[:FULL_PIPELINE_USERS].tolist()
    old_catalog = engine_bridge.build_real_catalog(
        n_items=n_items, train_items=fit_items, train_timestamps=fit_ts, train_ratings=fit_ratings,
        stage_cutoff=cutoff_global, item_embeddings=item_genres, item_categories=item_primary,
        item_tags=item_tags, half_life_s=HALF_LIFE,
    )
    old_engine, old_config = engine_bridge.make_engine(
        old_catalog, k=ml.K, retrieval_k=50, profile_half_life_s=HALF_LIFE
    )
    old_pipeline = _engine_eval(old_engine, old_config, cohort, stage, split, engine_users)
    _log(f"old pipeline: ndcg@10={old_pipeline['ndcg_at_10']:.4f} recall@50={old_pipeline['retrieval_recall_at_50']:.4f} rep_all={old_pipeline['repetition_violations_all_time']}")
    del old_engine, old_catalog
    gc.collect()

    new_catalog = engine_bridge.build_real_catalog(
        n_items=n_items, train_items=fit_items, train_timestamps=fit_ts, train_ratings=fit_ratings,
        stage_cutoff=cutoff_global, item_embeddings=bpr_item, item_categories=item_primary,
        item_tags=item_tags, half_life_s=HALF_LIFE,
    )
    t0 = time.perf_counter()
    index = adv.build_retrieval_index(
        n_items=n_items, train_users=fit_users, train_items=fit_items, train_timestamps=fit_ts,
        cutoff=cutoff_global, half_life_s=HALF_LIFE, item_embeddings=bpr_item,
        top_neighbors=50, top_transitions=50, version="ml32m-train-seed7-v1",
        metadata={"protocol": "movielens32m-validation-upgrade", "embedding": "bpr_mf_dim64"},
    )
    index_build_s = time.perf_counter() - t0
    new_sources = (
        CandidateSourceConfig("two_tower", quota=100),
        CandidateSourceConfig("item_item", quota=100),
        CandidateSourceConfig("session", quota=50),
        CandidateSourceConfig("popularity", quota=50, params={"time_aware": True}),
        CandidateSourceConfig("cold_start", quota=20),
    )
    new_rerank = RerankConfig(
        diversity_lambda=0.15, suppress_repeated=True, repetition_policy="suppress_consumed"
    )
    new_config = build_experience_config(
        "homepage_personalization", experience_id="research-upgrade", name="Upgrade validation",
        k=ml.K, top_k_retrieve=100, candidate_sources=new_sources,
        hard_constraints=HardConstraints(max_sponsored=0), rerank=new_rerank,
    )
    new_engine = RecommendationEngine(
        new_catalog, retrieval_index=index, default_config=new_config, profile_half_life_s=HALF_LIFE,
        model_version="upgrade-validation",
    )
    new_pipeline = _engine_eval(new_engine, new_config, cohort, stage, split, engine_users)
    _log(f"new pipeline: ndcg@10={new_pipeline['ndcg_at_10']:.4f} recall@50={new_pipeline['retrieval_recall_at_50']:.4f} rep_all={new_pipeline['repetition_violations_all_time']}")
    new_pipeline["index_build_seconds"] = index_build_s
    new_pipeline["index_health"] = index.health()
    new_pipeline["candidate_sources"] = [s.to_dict() for s in new_sources]
    new_pipeline["rerank"] = new_rerank.to_dict()
    results["full_pipeline"] = {
        "prior_engine": old_pipeline,
        "upgraded_engine": new_pipeline,
        "users": engine_users,
        "note": "Prior engine uses genre content embeddings and suppress_recent; upgraded engine uses BPR embeddings, versioned retrieval index and suppress_consumed.",
    }
    (OUT / "partial_pipeline.json").write_text(
        json.dumps(results, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    )
    del new_engine, new_catalog, index
    gc.collect()

    # --- Ranking: LambdaMART on shared candidates (validation users split 300/300) ---
    _log("building ranking features and fitting LambdaMART")
    content_cand_scores: list[np.ndarray] = []
    for row, _u in enumerate(cohort.tolist()):
        hist = histories[row]
        valid = hist[(hist >= 0) & (hist < n_items)]
        if len(valid):
            vec = item_genres[valid].mean(axis=0)
            vec = vec / max(1e-12, float(np.linalg.norm(vec)))
        else:
            vec = np.zeros(item_genres.shape[1], dtype=np.float64)
        cand = candidate_lists[row]
        content_cand_scores.append((item_genres[cand] @ vec).astype(np.float64))

    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    groups: list[int] = []
    user_rows: list[int] = []
    for row, u in enumerate(cohort.tolist()):
        cand = candidate_lists[row]
        truth_set = set(int(x) for x in truth[int(u)].tolist())
        labels = np.asarray([1.0 if int(x) in truth_set else 0.0 for x in cand])
        features = np.column_stack(
            [
                np.log1p(popularity.scores[cand]),
                np.log1p(time_popularity.scores[cand]),
                np.log1p(item_counts[cand]),
                freshness[cand],
                item_quality[cand],
                content_cand_scores[row],
                bpr_cand_scores[row],
                knn_candidate_scores[int(u)],
                knn_legacy_scores[int(u)],
                seq_cand_scores["gru4rec"][row],
                seq_cand_scores["bert4rec"][row],
                np.full(len(cand), np.log1p(user_activity[int(u)])),
                np.full(len(cand), user_mean_rating[int(u)]),
            ]
        )
        x_rows.append(features.astype(np.float32))
        y_rows.append(labels.astype(np.int32))
        groups.append(len(cand))
        user_rows.append(row)
    x_all = np.vstack(x_rows)
    y_all = np.concatenate(y_rows)
    group_sizes = np.asarray(groups, dtype=np.int64)
    row_to_user = np.asarray(user_rows, dtype=np.int64)

    rng_split = np.random.default_rng(SEED)
    perm = rng_split.permutation(len(cohort))
    train_rows = set(perm[: len(cohort) // 2].tolist())
    eval_rows = sorted(set(perm[len(cohort) // 2 :].tolist()))
    assert len(row_to_user) == len(cohort)
    row_offsets = np.concatenate(([0], np.cumsum(group_sizes)))
    assert int(row_offsets[-1]) == len(x_all) == len(y_all)
    train_mask_rows = np.repeat(np.isin(np.arange(len(cohort)), list(train_rows)), group_sizes)
    train_groups = group_sizes[np.isin(np.arange(len(cohort)), list(train_rows))]

    ablations = {
        "popularity_only": [0, 1, 2, 3, 4],
        "cf_only": [6, 7],
        "sequential_only": [9, 10],
        "content_only": [5, 11, 12],
        "all_features": list(range(len(FEATURE_NAMES))),
    }

    def _rank_metrics(score_rows: list[np.ndarray], eval_rows_local: list[int], name: str) -> dict[str, Any]:
        ndcg, hit, mrr, rec, ap, auc = [], [], [], [], [], []
        for row, scores in zip(eval_rows_local, score_rows, strict=True):
            cand = candidate_lists[row]
            labels = np.asarray([1.0 if int(x) in set(int(t) for t in truth[int(cohort[row])].tolist()) else 0.0 for x in cand])
            order = sorted(range(len(cand)), key=lambda idx: (-float(scores[idx]), int(cand[idx])))
            top = order[: ml.K]
            slate_labels = [float(labels[i]) for i in top]
            n_rel = int(labels.sum())
            ndcg.append(float(metrics.ndcg_at_k_from_truth(slate_labels, [1.0] * n_rel, ml.K)))
            hit.append(float(metrics.hit_rate_at_k(slate_labels, ml.K)))
            mrr.append(float(metrics.mrr_at_k(slate_labels, ml.K)))
            rec.append(float(metrics.recall_at_k(int(sum(slate_labels)), n_rel, ml.K)))
            ap.append(float(metrics.average_precision_at_k(slate_labels, ml.K, total_relevant=n_rel)))
            auc_value = metrics.auc_score(labels, np.asarray(scores))
            auc.append(float(auc_value) if auc_value is not None else float("nan"))
        return {
            "users_evaluated": len(eval_rows_local),
            "ndcg_at_10": metrics.mean(ndcg),
            "hit_rate_at_10": metrics.mean(hit),
            "mrr_at_10": metrics.mean(mrr),
            "recall_at_10": metrics.mean(rec),
            "map_at_10": metrics.mean(ap),
            "candidate_auc": float(np.nanmean(auc)),
            "per_user_ndcg": ndcg,
        }

    ranking: dict[str, Any] = {
        "protocol": "shared sampled candidates (all validation positives + 99 negatives), seed 7",
        "validation_user_split": {"ranker_train_users": len(train_rows), "ranker_eval_users": len(eval_rows), "split_seed": SEED},
        "feature_names": FEATURE_NAMES,
        "single_baselines": {},
        "lambda_rank": {},
        "ablations": {},
    }
    baseline_columns = {
        "popularity": 0,
        "time_popularity": 1,
        "content_genre": 5,
        "bpr_mf": 6,
        "item_knn": 7,
        "item_knn_legacy_harness": 8,
        "gru4rec": 9,
        "bert4rec": 10,
    }
    per_user_for_tests: dict[str, list[float]] = {}
    for name, col in baseline_columns.items():
        rows_scores = [x_all[row_offsets[row] : row_offsets[row + 1], col] for row in eval_rows]
        m = _rank_metrics(rows_scores, eval_rows, name)
        per_user_for_tests[name] = m.pop("per_user_ndcg")
        ranking["single_baselines"][name] = m

    feature_importances: dict[str, list[float]] = {}
    for name, cols in ablations.items():
        model = adv.LambdaMART.fit(
            x_all[train_mask_rows][:, cols], y_all[train_mask_rows], train_groups,
            n_estimators=120, learning_rate=0.05, num_leaves=15, min_child_samples=20, seed=SEED,
        )
        rows_scores = []
        for row in eval_rows:
            rows_scores.append(model.score(x_all[row_offsets[row] : row_offsets[row + 1]][:, cols]))
        m = _rank_metrics(rows_scores, eval_rows, name)
        per_user = m.pop("per_user_ndcg")
        per_user_for_tests[f"lambda_{name}"] = per_user
        ranking["lambda_rank"][name] = m
        feature_importances[name] = model.feature_importance()
        _log(f"lambda_{name}: ndcg@10={m['ndcg_at_10']:.4f}")
    ranking["feature_importance_gain"] = {
        name: dict(zip([FEATURE_NAMES[i] for i in ablations[name]], values, strict=True))
        for name, values in feature_importances.items()
    }
    best_single = max(ranking["single_baselines"], key=lambda n: ranking["single_baselines"][n]["ndcg_at_10"])
    ranking["best_single_baseline"] = best_single
    ranking["comparisons"] = {
        "lambda_all_vs_best_single": stats.cluster_bootstrap_paired(
            [a - b for a, b in zip(per_user_for_tests["lambda_all_features"], per_user_for_tests[best_single], strict=True)],
            None, n_resamples=2000, seed=20261224, confidence=0.95,
        ),
        "lambda_all_vs_item_knn": stats.cluster_bootstrap_paired(
            [a - b for a, b in zip(per_user_for_tests["lambda_all_features"], per_user_for_tests["item_knn"], strict=True)],
            None, n_resamples=2000, seed=20261224, confidence=0.95,
        ),
        "lambda_all_vs_item_knn_legacy_harness": stats.cluster_bootstrap_paired(
            [a - b for a, b in zip(per_user_for_tests["lambda_all_features"], per_user_for_tests["item_knn_legacy_harness"], strict=True)],
            None, n_resamples=2000, seed=20261224, confidence=0.95,
        ),
        "lambda_all_vs_bert4rec": stats.cluster_bootstrap_paired(
            [a - b for a, b in zip(per_user_for_tests["lambda_all_features"], per_user_for_tests["bert4rec"], strict=True)],
            None, n_resamples=2000, seed=20261224, confidence=0.95,
        ),
    }
    ranking["comparisons"]["lambda_all_vs_best_single"]["baseline"] = best_single
    results["ranking"] = ranking
    results["runtime_s"] = round(time.time() - started, 1)
    results["git_commit_expected"] = "working-tree"
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    _log(f"wrote {OUT / 'results.json'} runtime={results['runtime_s']}s")
    print(json.dumps({
        "retrieval": {k: {m: round(v, 4) for m, v in d.items() if isinstance(v, float)} for k, d in retrieval.items()},
        "full_pipeline": {
            "prior_ndcg_at_10": round(old_pipeline["ndcg_at_10"], 4),
            "upgraded_ndcg_at_10": round(new_pipeline["ndcg_at_10"], 4),
            "prior_recall_at_50": round(old_pipeline["retrieval_recall_at_50"], 4),
            "upgraded_recall_at_50": round(new_pipeline["retrieval_recall_at_50"], 4),
            "prior_repetition_all": old_pipeline["repetition_violations_all_time"],
            "upgraded_repetition_all": new_pipeline["repetition_violations_all_time"],
        },
        "ranking": {
            "best_single": best_single,
            "lambda_all_ndcg_at_10": round(ranking["lambda_rank"]["all_features"]["ndcg_at_10"], 4),
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
