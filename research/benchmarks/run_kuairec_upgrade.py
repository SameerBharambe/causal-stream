#!/usr/bin/env python3
"""Validation-only upgrade experiments on KuaiRec v2.0 (single seed 7).

Full-catalog retrieval comparison (popularity, time popularity, ItemKNN, BPR,
LightGCN, GRU4Rec, BERT4Rec, RRF hybrid), plus prior-vs-upgraded full pipeline
with repetition policy and retrieval-index diagnostics. No final-test access.
"""

from __future__ import annotations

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

import run_kuairec as kr  # noqa: E402
from csbench import advanced_models as adv  # noqa: E402
from csbench import engine_bridge, metrics  # noqa: E402
from csbench.models import BPRMF, ItemKNN, PopularityModel, TimeAwarePopularity  # noqa: E402

from causal_stream.recommendation import (  # noqa: E402
    CandidateSourceConfig,
    HardConstraints,
    RecommendationEngine,
    RerankConfig,
    build_experience_config,
)
from causal_stream.retrieval_backends import reciprocal_rank_fusion  # noqa: E402

OUT = ROOT / "research" / "experiments" / "upgrade-kuairec-validation-20261224"
SEED = 7
K_RETRIEVAL = 1000
FULL_PIPELINE_USERS = 50
HALF_LIFE = 180.0 * 86400.0


def _log(message: str) -> None:
    print(f"[kuairec-upgrade {time.strftime('%H:%M:%S')}] {message}", flush=True)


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


def _retrieval_metrics(top_ids: np.ndarray, cohort: np.ndarray, truth: dict[int, np.ndarray]) -> dict[str, float]:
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


def _engine_eval(engine: RecommendationEngine, config: Any, split: dict[str, Any], users: list[int]) -> dict[str, Any]:
    ndcg: list[float] = []
    recall50: list[float] = []
    latencies: list[float] = []
    violations = 0
    fallback_count = 0
    truth = split["truth"]["validation"]
    for u in users:
        h_items, h_ts = split["history"][u]
        order = np.argsort(h_ts, kind="mergesort")
        events = engine_bridge.make_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items[order],
            timestamps=h_ts[order].astype(np.float64),
            prefix=f"krup-{u}",
            event_type="view",
        )
        cutoff = float(split["cutoffs"][u]) if "cutoffs" in split else float(h_ts.max())
        started = time.perf_counter()
        result = engine.recommend(f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config)
        latencies.append((time.perf_counter() - started) * 1000.0)
        truth_set = set(int(x) for x in truth[u].tolist())
        slate = [int(item.item_id) for item in result.items]
        labels = [1.0 if item in truth_set else 0.0 for item in slate]
        ndcg.append(float(metrics.ndcg_at_k_from_truth(labels, [1.0] * max(1, len(truth_set)), 10)))
        pool = [int(item) for item in result.retrieval_pool]
        recall50.append(len(set(pool[:50]) & truth_set) / max(1, len(truth_set)))
        history_set = set(int(x) for x in h_items.tolist())
        violations += sum(1 for item in slate if item in history_set)
        fallback_count += int(result.fallback)
    return {
        "users_evaluated": len(users),
        "ndcg_at_10": metrics.mean(ndcg),
        "retrieval_recall_at_50": metrics.mean(recall50),
        "repetition_violations_all_time": int(violations),
        "slate_positions": len(users) * kr.K,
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
    _log("preparing KuaiRec split (shared protocol v1, validation band only)")
    split = kr._prepare_split()
    cohort = split["cohort"]
    n_users, n_items = split["n_users"], split["n_items"]
    user_idx, item_idx, ts = split["user_idx"], split["item_idx"], split["ts"]
    fit_mask = split["fit_mask"]
    fit_users = user_idx[fit_mask].astype(np.int64)
    fit_items = item_idx[fit_mask].astype(np.int64)
    fit_ts = ts[fit_mask].astype(np.float64)
    cutoff_global = float(fit_ts.max())
    histories = [split["history"][int(u)][0] for u in cohort.tolist()]
    truth = split["truth"]["validation"]
    _log(f"split ready: cohort={len(cohort)} fit_pairs={len(fit_users)} train rows={int(split['is_train'].sum())}")
    content = np.load(kr.CONTENT, allow_pickle=False)
    item_categories = content["item_categories"].astype(np.float32)
    item_primary = [str(x) for x in content["item_primary"].tolist()]
    category_names = [str(x) for x in content["category_names"].tolist()]
    item_tags = [
        [category_names[j] for j in range(item_categories.shape[1]) if item_categories[i, j] > 0]
        for i in range(n_items)
    ]

    popularity = PopularityModel.fit(n_items, fit_items)
    time_popularity = TimeAwarePopularity.fit(n_items, fit_items, fit_ts, cutoff_global, half_life_s=HALF_LIFE)
    results: dict[str, Any] = {
        "status": "REAL_DATA_VALIDATION_ONLY",
        "dataset_id": kr.DATASET_ID,
        "protocol_id": kr.PROTOCOL_ID + "+upgrade-validation-seed7",
        "seed": SEED,
        "cohort_size": int(len(cohort)),
        "n_items": n_items,
        "fit_pairs": int(len(fit_users)),
        "note": "Validation band only. No final-test key was consumed; final-test artifacts are unchanged.",
        "retrieval": {},
        "full_pipeline": {},
    }
    retrieval: dict[str, Any] = {}
    top_lists: dict[str, np.ndarray] = {}

    for name, scores in (("popularity", popularity.scores), ("time_popularity", time_popularity.scores)):
        t0 = time.perf_counter()
        order = np.argsort(-scores, kind="stable")
        top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
        for row, hist in enumerate(histories):
            hset = set(int(x) for x in hist.tolist())
            keep = [int(i) for i in order if int(i) not in hset][:K_RETRIEVAL]
            top[row, : len(keep)] = keep
        retrieval[name] = _retrieval_metrics(top, cohort, truth)
        retrieval[name]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
        top_lists[name] = top

    # Content two-tower with category multi-hot profile.
    cat_norm = item_categories / np.maximum(1e-12, np.linalg.norm(item_categories, axis=1, keepdims=True))
    t0 = time.perf_counter()
    cat_top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
    for row, hist in enumerate(histories):
        valid = hist[(hist >= 0) & (hist < n_items)]
        vec = cat_norm[valid].mean(axis=0) if len(valid) else np.zeros(item_categories.shape[1], dtype=np.float32)
        vec = vec / max(1e-12, float(np.linalg.norm(vec)))
        scores = (cat_norm @ vec).astype(np.float32)
        hset = set(int(x) for x in valid.tolist())
        keep = [int(i) for i in np.argsort(-scores, kind="stable") if int(i) not in hset][:K_RETRIEVAL]
        cat_top[row, : len(keep)] = keep
    retrieval["content_categories"] = _retrieval_metrics(cat_top, cohort, truth)
    retrieval["content_categories"]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
    top_lists["content_categories"] = cat_top
    _log(f"popularity/content done: content recall@100={retrieval['content_categories']['recall_at_100']:.4f}")

    _log("fitting ItemKNN and full-catalog top-1000")
    t0 = time.perf_counter()
    knn = ItemKNN(n_users, n_items, fit_users, fit_items)
    knn_top, _ = adv.item_knn_full_catalog_topk(knn, histories, K_RETRIEVAL, batch_size=64)
    knn_seconds = time.perf_counter() - t0
    retrieval["item_knn"] = _retrieval_metrics(knn_top, cohort, truth)
    retrieval["item_knn"]["seconds_per_user"] = knn_seconds / len(cohort)
    top_lists["item_knn"] = knn_top
    del knn
    gc.collect()
    _log(f"item_knn done total={knn_seconds:.1f}s recall@100={retrieval['item_knn']['recall_at_100']:.4f}")

    _log("fitting BPR-MF (dim 64, 600 steps)")
    t0 = time.perf_counter()
    bpr = BPRMF.fit(n_users, n_items, fit_users, fit_items, dim=64, steps=600, batch_size=4096, negatives=4, lr=0.003, reg=1e-6, seed=SEED)
    bpr_item = bpr.item_factors.astype(np.float32)
    bpr_user = bpr.user_factors.astype(np.float32)
    bpr_top = _topk_excluding(bpr_user[cohort] @ bpr_item.T, histories, K_RETRIEVAL)
    retrieval["bpr_mf"] = _retrieval_metrics(bpr_top, cohort, truth)
    retrieval["bpr_mf"]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
    top_lists["bpr_mf"] = bpr_top
    _log(f"bpr_mf done recall@100={retrieval['bpr_mf']['recall_at_100']:.4f}")

    _log("fitting LightGCN (dim 32, 2 layers, 80 steps)")
    t0 = time.perf_counter()
    lightgcn = adv.LightGCN.fit(
        n_users, n_items, fit_users, fit_items, dim=32, layers=2, steps=80, batch_size=4096,
        negatives=2, lr=0.01, reg=1e-4, seed=SEED,
    )
    lgcn_seconds = time.perf_counter() - t0
    lgcn_dense = lightgcn.full_catalog_scores(cohort)
    lgcn_top = _topk_excluding(lgcn_dense, histories, K_RETRIEVAL)
    retrieval["lightgcn"] = _retrieval_metrics(lgcn_top, cohort, truth)
    retrieval["lightgcn"]["train_seconds"] = lgcn_seconds
    retrieval["lightgcn"]["seconds_per_user_scoring"] = 0.0
    top_lists["lightgcn"] = lgcn_top
    del lgcn_dense, lightgcn
    gc.collect()
    _log(f"lightgcn done train={lgcn_seconds:.1f}s recall@100={retrieval['lightgcn']['recall_at_100']:.4f}")

    _log("fitting compact GRU4Rec and BERT4Rec")
    seqs = adv.user_sequences(fit_users, fit_items, fit_ts, maxlen=50)
    for name, model_cls in (("gru4rec", adv.GRU4Rec), ("bert4rec", adv.BERT4Rec)):
        t0 = time.perf_counter()
        model = model_cls.fit(
            seqs, n_items, dim=32, maxlen=30, epochs=1, steps_per_epoch=120, batch_size=256,
            negatives=32, lr=0.003, max_windows_per_user=1, seed=SEED,
        )
        fit_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        dense = model.full_catalog_scores(histories)
        top = _topk_excluding(dense, histories, K_RETRIEVAL)
        retrieval[name] = _retrieval_metrics(top, cohort, truth)
        retrieval[name]["train_seconds"] = fit_seconds
        retrieval[name]["seconds_per_user_scoring"] = (time.perf_counter() - t1) / len(cohort)
        top_lists[name] = top
        del dense, model
        gc.collect()
        _log(f"{name} done train={fit_seconds:.1f}s recall@100={retrieval[name]['recall_at_100']:.4f}")

    t0 = time.perf_counter()
    weights = {"item_knn": 1.0, "bpr_mf": 1.0, "lightgcn": 1.0, "gru4rec": 1.0, "bert4rec": 1.0, "popularity": 0.25}
    fused_top = np.empty((len(cohort), K_RETRIEVAL), dtype=np.int64)
    for row in range(len(cohort)):
        ranked = {name: top_lists[name][row].tolist() for name in weights}
        fused = reciprocal_rank_fusion(ranked, weights=weights, k=60, limit=K_RETRIEVAL)
        fused_top[row] = [int(r["item_id"]) for r in fused]
    retrieval["rrf_hybrid"] = _retrieval_metrics(fused_top, cohort, truth)
    retrieval["rrf_hybrid"]["seconds_per_user"] = (time.perf_counter() - t0) / len(cohort)
    retrieval["rrf_hybrid"]["fusion_weights"] = weights
    top_lists["rrf_hybrid"] = fused_top
    _log(f"rrf_hybrid done recall@100={retrieval['rrf_hybrid']['recall_at_100']:.4f}")
    results["retrieval"] = retrieval

    _log("full pipeline comparison on 50 users")
    engine_users = cohort[:FULL_PIPELINE_USERS].tolist()
    old_catalog = engine_bridge.build_real_catalog(
        n_items=n_items, train_items=fit_items, train_timestamps=fit_ts, train_ratings=None,
        stage_cutoff=cutoff_global, item_embeddings=item_categories, item_categories=item_primary,
        item_tags=item_tags, half_life_s=HALF_LIFE,
    )
    old_engine, old_config = engine_bridge.make_engine(old_catalog, k=kr.K, retrieval_k=50, profile_half_life_s=HALF_LIFE)
    old_pipeline = _engine_eval(old_engine, old_config, split, engine_users)
    _log(f"old pipeline: ndcg@10={old_pipeline['ndcg_at_10']:.4f} recall@50={old_pipeline['retrieval_recall_at_50']:.4f} rep={old_pipeline['repetition_violations_all_time']}")
    del old_engine, old_catalog
    gc.collect()

    new_catalog = engine_bridge.build_real_catalog(
        n_items=n_items, train_items=fit_items, train_timestamps=fit_ts, train_ratings=None,
        stage_cutoff=cutoff_global, item_embeddings=bpr_item, item_categories=item_primary,
        item_tags=item_tags, half_life_s=HALF_LIFE,
    )
    t0 = time.perf_counter()
    index = adv.build_retrieval_index(
        n_items=n_items, train_users=fit_users, train_items=fit_items, train_timestamps=fit_ts,
        cutoff=cutoff_global, half_life_s=HALF_LIFE, item_embeddings=bpr_item,
        top_neighbors=50, top_transitions=50, version="kuairec-train-seed7-v1",
        metadata={"protocol": "kuairec-validation-upgrade", "embedding": "bpr_mf_dim64"},
    )
    index_build_s = time.perf_counter() - t0
    new_sources = (
        CandidateSourceConfig("two_tower", quota=100),
        CandidateSourceConfig("item_item", quota=100),
        CandidateSourceConfig("session", quota=50),
        CandidateSourceConfig("popularity", quota=50, params={"time_aware": True}),
        CandidateSourceConfig("cold_start", quota=20),
    )
    new_rerank = RerankConfig(diversity_lambda=0.15, suppress_repeated=True, repetition_policy="suppress_consumed")
    new_config = build_experience_config(
        "homepage_personalization", experience_id="research-upgrade", name="Upgrade validation",
        k=kr.K, top_k_retrieve=100, candidate_sources=new_sources,
        hard_constraints=HardConstraints(max_sponsored=0), rerank=new_rerank,
    )
    new_engine = RecommendationEngine(
        new_catalog, retrieval_index=index, default_config=new_config, profile_half_life_s=HALF_LIFE,
        model_version="upgrade-validation",
    )
    new_pipeline = _engine_eval(new_engine, new_config, split, engine_users)
    new_pipeline["index_build_seconds"] = index_build_s
    new_pipeline["index_health"] = index.health()
    new_pipeline["candidate_sources"] = [s.to_dict() for s in new_sources]
    new_pipeline["rerank"] = new_rerank.to_dict()
    _log(f"new pipeline: ndcg@10={new_pipeline['ndcg_at_10']:.4f} recall@50={new_pipeline['retrieval_recall_at_50']:.4f} rep={new_pipeline['repetition_violations_all_time']}")
    results["full_pipeline"] = {
        "prior_engine": old_pipeline,
        "upgraded_engine": new_pipeline,
        "users": engine_users,
        "note": "Prior engine uses category multi-hot embeddings and suppress_recent; upgraded engine uses BPR embeddings, versioned retrieval index and suppress_consumed.",
    }
    results["runtime_s"] = round(time.time() - started, 1)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    _log(f"wrote results runtime={results['runtime_s']}s")
    print(json.dumps({
        "retrieval": {k: round(v["recall_at_100"], 4) for k, v in retrieval.items()},
        "full_pipeline": {
            "prior_ndcg_at_10": round(old_pipeline["ndcg_at_10"], 4),
            "upgraded_ndcg_at_10": round(new_pipeline["ndcg_at_10"], 4),
            "prior_recall_at_50": round(old_pipeline["retrieval_recall_at_50"], 4),
            "upgraded_recall_at_50": round(new_pipeline["retrieval_recall_at_50"], 4),
            "prior_repetition_all": old_pipeline["repetition_violations_all_time"],
            "upgraded_repetition_all": new_pipeline["repetition_violations_all_time"],
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
