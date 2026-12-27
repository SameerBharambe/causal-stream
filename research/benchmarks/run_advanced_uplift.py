#!/usr/bin/env python3
"""Validation-only retrieval ablation and identical-candidate ranking benchmark.

This runner uses the real CausalStream retrieval index and recommendation engine
on the 600-user temporal validation cohorts for KuaiRec and MovieLens. It never
reads final-test truth. It records:

* per-source recall@10/50/100/500, catalog coverage, duplication, novelty,
  activity/popularity cohorts, source overlap/contribution, timings and
  bootstrap confidence intervals;
* ranking metrics on one identical candidate pool per user for popularity,
  ItemKNN, BPR fold-in, content/two-tower and the versioned logistic and
  LightGBM LambdaRank rankers, with five seeds and paired user-bootstrap CIs;
* full retrieval-to-slate engine metrics, repetition and latency.

Usage:
    .venv/bin/python research/benchmarks/run_advanced_uplift.py --dataset kuairec --users 600
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

import diagnose_full_pipeline as diag  # noqa: E402
from csbench import engine_bridge, metrics, stats  # noqa: E402
from csbench.models import BPRMF  # noqa: E402

from causal_stream.collaborative import ImplicitALS, UserKNNIndex  # noqa: E402
from causal_stream.ranking import (  # noqa: E402
    LightGBMRanker,
    LogisticRanker,
    Ranker,
    RankingCandidate,
    build_ranking_features,
)
from causal_stream.recommendation import CandidateSourceConfig  # noqa: E402
from causal_stream.retrieval_diagnostics import (  # noqa: E402
    RetrievalUserDiagnostic,
    bootstrap_mean_ci,
    evaluate_retrieval_sources,
    normalized_score_fusion,
)

DEFAULT_OUT = ROOT / "docs" / "acceptance" / "ultimate-uplift-20261225"
SEEDS = (7, 13, 42, 101, 2026)
K = 10
RECALL_K = 500
K_VALUES = (10, 20, 50, 100, 500)
DEFAULT_OUTPUT = DEFAULT_OUT / "retrieval_ranking_{dataset}.json"


def _bpr_foldin_scores(
    bpr: BPRMF,
    history_items: np.ndarray,
    history_ts: np.ndarray,
    cutoff: float,
    half_life_s: float,
) -> np.ndarray:
    factors = np.asarray(bpr.item_factors, dtype=np.float64)
    norms = np.maximum(1e-12, np.linalg.norm(factors, axis=1, keepdims=True))
    normalized = factors / norms
    if len(history_items) == 0:
        return np.zeros(len(factors), dtype=np.float64)
    age = np.maximum(0.0, cutoff - history_ts)
    recency = np.exp(-np.log(2.0) * age / half_life_s)
    user_vec = (normalized[history_items] * recency[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(user_vec))
    if norm <= 1e-12:
        return np.zeros(len(factors), dtype=np.float64)
    return normalized @ (user_vec / norm)


def _item_item_list(
    index: Any,
    recent_items: tuple[int, ...],
    window: int,
    eligible_ids: list[int],
) -> list[tuple[int, float]]:
    seeds = {int(item_id): 1.0 / (1.0 + idx) for idx, item_id in enumerate(recent_items[:window])}
    if not seeds:
        return []
    return index.score_from_seeds(seeds, eligible_ids=eligible_ids, kind="item")[:RECALL_K]


def _top_ids(rows: list[tuple[int, float]] | tuple[tuple[int, float], ...], k: int) -> list[int]:
    return [int(item) for item, _ in rows[:k]]


def _top_from_dense(scores: np.ndarray, exclude: set[int], k: int) -> list[tuple[int, float]]:
    """Return positive top-k item ids from a dense score vector, excluding seen ids."""
    masked = np.asarray(scores, dtype=np.float64).copy()
    if exclude:
        masked[list(exclude)] = -np.inf
    eligible = np.flatnonzero(np.isfinite(masked) & (masked > 0.0))
    if eligible.size == 0:
        return []
    take = min(int(k), int(eligible.size))
    if take < eligible.size:
        selected = np.argpartition(-masked[eligible], kth=take - 1)[:take]
    else:
        selected = np.arange(eligible.size)
    rows = [(int(item), float(masked[item])) for item in eligible[selected]]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows


def _source_score_maps(
    source_scores: dict[str, tuple[tuple[int, float], ...]],
) -> dict[str, dict[int, float]]:
    return {
        source: {int(item): float(score) for item, score in rows}
        for source, rows in source_scores.items()
    }


def _build_features(
    items: list[int],
    source_maps: dict[str, dict[int, float]],
    *,
    history_len: int,
    item_popularity: np.ndarray,
    item_time_popularity: np.ndarray,
    item_degrees: np.ndarray,
) -> np.ndarray:
    candidates = [
        RankingCandidate(
            item_id=int(item),
            source_scores={
                source: lookup[item] for source, lookup in source_maps.items() if item in lookup
            },
        )
        for item in items
    ]
    return build_ranking_features(
        candidates,
        item_popularity=item_popularity,
        item_time_popularity=item_time_popularity,
        item_degrees=item_degrees,
        history_len=history_len,
    )


def _rank_metrics(ranked: list[int], truth: set[int], k: int = K) -> dict[str, float]:
    labels = [1.0 if item in truth else 0.0 for item in ranked[:k]]
    truth_values = [1.0] * len(truth)
    hits = int(sum(1 for value in labels if value > 0.0))
    return {
        "ndcg@10": float(metrics.ndcg_at_k_from_truth(labels, truth_values, k)),
        "mrr@10": float(metrics.mrr_at_k(labels, k)),
        "map@10": float(metrics.average_precision_at_k(labels, k, len(truth))),
        "recall@10": float(metrics.recall_at_k(hits, len(truth), k)),
        "hit_rate@10": float(metrics.hit_rate_at_k(labels, k)),
    }


def _ranked_by_scores(items: list[int], scores: np.ndarray) -> list[int]:
    order = sorted(range(len(items)), key=lambda index: (-float(scores[index]), int(items[index])))
    return [int(items[index]) for index in order]


def _build_user_knn(
    fit_users: np.ndarray, fit_items: np.ndarray, n_users: int, n_items: int
) -> tuple[Any, np.ndarray, Any]:
    from scipy import sparse

    matrix = sparse.csr_matrix(
        (
            np.ones(len(fit_users), dtype=np.float32),
            (fit_users.astype(np.int32), fit_items.astype(np.int32)),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    norms = np.sqrt(np.asarray(matrix.sum(axis=1)).reshape(-1)).astype(np.float32)
    norms = np.maximum(norms, 1e-6)
    return matrix, norms, matrix.T.tocsr()


def _user_knn_list(
    matrix: Any,
    norms: np.ndarray,
    transpose: Any,
    history_items: np.ndarray,
    n_items: int,
    exclude: set[int],
    k: int,
) -> list[tuple[int, float]]:
    if len(history_items) == 0:
        return []
    query = np.zeros(n_items, dtype=np.float32)
    query[history_items] = 1.0
    similarity = np.asarray(matrix @ query).reshape(-1)
    similarity = similarity / norms
    if not np.any(similarity > 0.0):
        return []
    item_scores = np.asarray(transpose @ similarity).reshape(-1)
    if exclude:
        item_scores[list(exclude)] = -np.inf
    eligible = np.flatnonzero(np.isfinite(item_scores) & (item_scores > 0.0))
    if eligible.size == 0:
        return []
    take = min(k, eligible.size)
    selected = np.argpartition(-item_scores[eligible], kth=take - 1)[:take]
    rows = [(int(item), float(item_scores[item])) for item in eligible[selected]]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows


def _per_user_ranker(
    ranker: Ranker,
    feature_groups: list[np.ndarray],
    candidate_groups: list[list[int]],
    truths: list[set[int]],
) -> tuple[list[float], dict[str, float], list[float]]:
    """Return per-user NDCG@10, mean metrics and per-user scoring times in ms."""
    matrices = [matrix for matrix in feature_groups if matrix.shape[0] > 0]
    if matrices:
        stacked = np.vstack(matrices)
        started = time.perf_counter()
        scores_all = np.asarray(ranker.score(stacked), dtype=np.float64).reshape(-1)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
    else:
        scores_all = np.zeros(0, dtype=np.float64)
        elapsed_ms = 0.0
    per_user_ms = elapsed_ms / max(1, len(feature_groups))
    metrics_rows: dict[str, list[float]] = defaultdict(list)
    ndcg_values: list[float] = []
    offset = 0
    for items, truth, _matrix in zip(candidate_groups, truths, feature_groups, strict=True):
        size = len(items)
        if size == 0:
            for key in ("ndcg@10", "mrr@10", "map@10", "recall@10", "hit_rate@10"):
                metrics_rows[key].append(0.0)
            ndcg_values.append(0.0)
            continue
        scores = scores_all[offset : offset + size]
        offset += size
        ranked = _ranked_by_scores(items, scores)
        row = _rank_metrics(ranked, truth)
        ndcg_values.append(row["ndcg@10"])
        for key, value in row.items():
            metrics_rows[key].append(value)
    summary = {key: float(np.mean(values)) for key, values in metrics_rows.items()}
    summary["mean_scoring_ms_per_user"] = float(per_user_ms)
    return ndcg_values, summary, [per_user_ms] * len(feature_groups)


def run(
    dataset: str,
    users: int,
    *,
    output: Path,
    include_user_knn: bool,
    include_als: bool,
    max_training_groups: int,
) -> dict[str, Any]:
    started = time.time()
    data = diag._load_movielens() if dataset == "movielens" else diag._load_kuairec()
    print(f"[uplift {dataset}] split loaded in {time.time() - started:.1f}s", flush=True)
    bpr_seed = 7
    bpr = BPRMF.fit(
        data["n_users"],
        data["n_items"],
        data["fit_users"],
        data["fit_items"],
        seed=bpr_seed,
        **data["bpr"],
    )
    print(f"[uplift {dataset}] BPR seed 7 fitted in {time.time() - started:.1f}s", flush=True)
    content = np.load(data["content_path"], allow_pickle=False)
    matrix = content[data["content_key"]].astype(np.float64)
    primary = [str(x) for x in content["item_primary"].tolist()]
    name_key = "genre_names" if "genre_names" in content.files else "category_names"
    names = [str(x) for x in content[name_key].tolist()]
    tags = [
        [names[j] for j in range(matrix.shape[1]) if matrix[i, j] > 0]
        for i in range(data["n_items"])
    ]
    catalog = engine_bridge.build_real_catalog(
        n_items=data["n_items"],
        train_items=data["fit_items"],
        train_timestamps=data["fit_ts"],
        train_ratings=data["fit_ratings"],
        stage_cutoff=data["global_cutoff"],
        item_embeddings=matrix,
        item_categories=primary,
        item_tags=tags,
        half_life_s=data["half_life_s"],
    )
    index_built = time.perf_counter()
    retrieval_index = engine_bridge.build_research_retrieval_index(
        n_items=data["n_items"],
        train_users=data["fit_users"],
        train_items=data["fit_items"],
        train_timestamps=data["fit_ts"],
        stage_cutoff=data["global_cutoff"],
        half_life_s=data["half_life_s"],
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=f"uplift-{dataset}-training-v1",
    )
    index_build_ms = (time.perf_counter() - index_built) * 1000.0
    print(
        f"[uplift {dataset}] catalog/index built in {time.time() - started:.1f}s: "
        f"item_edges={len(retrieval_index.item_indices)} "
        f"transition_edges={len(retrieval_index.transition_indices)}",
        flush=True,
    )
    homepage_engine, homepage_config = engine_bridge.make_engine(
        catalog,
        k=K,
        retrieval_k=50,
        profile_half_life_s=data["half_life_s"],
        retrieval_index=retrieval_index,
    )
    complement_sources = (
        CandidateSourceConfig("content", quota=30),
        CandidateSourceConfig("session", quota=30),
    )
    from dataclasses import replace

    ranking_config = replace(
        homepage_config,
        candidate_sources=(*homepage_config.candidate_sources, *complement_sources),
    )
    diagnostic_config = replace(
        homepage_config,
        name="Retrieval ablation",
        candidate_sources=(
            CandidateSourceConfig("two_tower", quota=RECALL_K),
            CandidateSourceConfig("item_item", quota=RECALL_K, params={"seed_window": 20}),
            CandidateSourceConfig("session", quota=RECALL_K),
            CandidateSourceConfig("popularity", quota=RECALL_K, params={"time_aware": True}),
            CandidateSourceConfig("content", quota=RECALL_K),
        ),
        top_k_retrieve=RECALL_K,
    )
    cohort = data["cohort"][:users].tolist()
    all_item_ids = list(range(data["n_items"]))
    n_items = int(data["n_items"])
    item_popularity = np.asarray(retrieval_index.popularity, dtype=np.float64)
    item_time_popularity = np.asarray(retrieval_index.time_popularity, dtype=np.float64)
    item_degrees = np.bincount(data["fit_items"].astype(np.int64), minlength=n_items).astype(
        np.float64
    )
    categories = [str(item.get("category", "")) for item in catalog]
    user_knn_index: UserKNNIndex | None = None
    if include_user_knn:
        knn_started = time.perf_counter()
        user_knn_index = UserKNNIndex.fit(
            data["fit_users"],
            data["fit_items"],
            int(data["n_users"]),
            n_items,
            similarity="cosine",
        )
        print(
            f"[uplift {dataset}] product UserKNNIndex fitted in "
            f"{time.perf_counter() - knn_started:.1f}s "
            f"(interactions={user_knn_index.n_interactions}, "
            f"scipy={user_knn_index.has_scipy_acceleration})",
            flush=True,
        )
    als_model: ImplicitALS | None = None
    if include_als:
        als_started = time.perf_counter()
        als_model = ImplicitALS.fit(
            data["fit_users"],
            data["fit_items"],
            int(data["n_users"]),
            n_items,
            factors=32,
            iterations=5,
            alpha=10.0,
            regularization=0.1,
            seed=bpr_seed,
        )
        print(
            f"[uplift {dataset}] product ImplicitALS fitted in "
            f"{time.perf_counter() - als_started:.1f}s",
            flush=True,
        )
    homepage_config_w50 = replace(
        homepage_config,
        name="Homepage seed window 50",
        candidate_sources=tuple(
            replace(src, params={**dict(src.params or {}), "seed_window": 50})
            if src.source == "item_item"
            else src
            for src in homepage_config.candidate_sources
        ),
    )

    diagnostics: list[RetrievalUserDiagnostic] = []
    rank_feature_groups: list[np.ndarray] = []
    rank_candidate_groups: list[list[int]] = []
    rank_truths: list[set[int]] = []
    rank_user_ids: list[int] = []
    ranking_scores: dict[str, list[np.ndarray]] = defaultdict(list)
    full_slate_metrics: dict[str, list[float]] = defaultdict(list)
    full_slate_latency_ms: list[float] = []
    retrieval_pool_recall: list[float] = []
    engine_source_timings: dict[str, list[float]] = defaultdict(list)
    pool_sizes: list[float] = []
    anonymous_cold: dict[str, Any] | None = None
    kernel_times: dict[str, float] = defaultdict(float)
    per_user_truth_recall: dict[str, list[float]] = defaultdict(list)
    raw_hits: dict[str, dict[int, int]] = defaultdict(lambda: {k_val: 0 for k_val in K_VALUES})
    raw_any_hit: dict[str, int] = defaultdict(int)
    quota_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    engine_source_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"candidate_entries": 0, "in_pool": 0, "selected": 0}
    )
    full_slate_w50_metrics: dict[str, list[float]] = defaultdict(list)
    full_slate_w50_latency_ms: list[float] = []

    for position, u in enumerate(cohort):
        h_items, h_ts = data["history"][u]
        truth = {int(x) for x in np.asarray(data["truth"][u]).tolist()}
        cutoff = float(data["cutoffs"][u])
        h_ts_f = h_ts.astype(np.float64)
        events = engine_bridge.coerce_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts_f,
            prefix=f"uplift-{dataset}-{u}",
            event_type="view",
        )
        generated_diag = homepage_engine.generate_candidates(
            f"u{u}",
            events,
            as_of_ts=cutoff,
            knowledge_ts=cutoff,
            config=diagnostic_config,
            raw_capture_limit=RECALL_K,
        )
        diag_scores = dict(generated_diag.source_top_scores)
        profile = generated_diag.profile
        seen = {int(x) for x in h_items.tolist()}
        for raw_source, raw_rows in generated_diag.source_pre_quota_scores.items():
            raw_ids = [int(item) for item, _score in raw_rows[:RECALL_K]]
            for k_val in K_VALUES:
                raw_hits[raw_source][k_val] += len(set(raw_ids[:k_val]) & truth)
            if set(raw_ids) & truth:
                raw_any_hit[raw_source] += 1
        for quota_source, quota_row in generated_diag.source_stats.items():
            target_stats = quota_stats[quota_source]
            for field, value in quota_row.items():
                target_stats[field] += int(value)
        source_lists: dict[str, list[int]] = {}
        source_timings: dict[str, float] = {}
        for source in ("popularity", "session", "two_tower", "content"):
            rows = diag_scores.get(source, ())
            source_lists["popularity_time" if source == "popularity" else source] = _top_ids(
                rows, RECALL_K
            )
            if source in generated_diag.source_timings_ms:
                source_timings["popularity_time" if source == "popularity" else source] = float(
                    generated_diag.source_timings_ms[source]
                )
        source_lists["item_item_w20"] = _top_ids(diag_scores.get("item_item", ()), RECALL_K)
        source_timings["item_item_w20"] = float(
            generated_diag.source_timings_ms.get("item_item", 0.0)
        )
        eligible_pool = [item_id for item_id in all_item_ids if item_id not in seen]
        for window in (5, 50):
            t0 = time.perf_counter()
            rows = _item_item_list(retrieval_index, profile.recent_items, window, eligible_pool)
            source_lists[f"item_item_w{window}"] = _top_ids(rows, RECALL_K)
            source_timings[f"item_item_w{window}"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        static_rows = retrieval_index.ranked_popularity(
            time_aware=False, eligible_ids=eligible_pool
        )
        source_lists["popularity_static"] = _top_ids(static_rows, RECALL_K)
        source_timings["popularity_static"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        bpr_scores_full = _bpr_foldin_scores(
            bpr, h_items, h_ts_f, cutoff, float(data["half_life_s"])
        )
        bpr_masked = bpr_scores_full.copy()
        if seen:
            bpr_masked[list(seen)] = -np.inf
        eligible = np.flatnonzero(np.isfinite(bpr_masked))
        take = min(RECALL_K, eligible.size)
        if take:
            selected = np.argpartition(-bpr_masked[eligible], kth=take - 1)[:take]
            bpr_rows = [(int(item), float(bpr_masked[item])) for item in eligible[selected]]
            bpr_rows.sort(key=lambda row: (-row[1], row[0]))
        else:
            bpr_rows = []
        source_lists["bpr_foldin"] = _top_ids(bpr_rows, RECALL_K)
        source_timings["bpr_foldin"] = (time.perf_counter() - t0) * 1000.0
        als_scores_full: np.ndarray | None = None
        if als_model is not None:
            t0 = time.perf_counter()
            als_scores_full = als_model.score_user(history_items=h_items)
            source_lists["als"] = _top_ids(
                _top_from_dense(als_scores_full, seen, RECALL_K), RECALL_K
            )
            source_timings["als"] = (time.perf_counter() - t0) * 1000.0
        knn_scores_full: np.ndarray | None = None
        if user_knn_index is not None:
            t0 = time.perf_counter()
            knn_scores_full = user_knn_index.score_user(h_items)
            source_lists["user_knn"] = _top_ids(
                _top_from_dense(knn_scores_full, seen, RECALL_K), RECALL_K
            )
            source_timings["user_knn"] = (time.perf_counter() - t0) * 1000.0
        hybrid_rows = normalized_score_fusion(
            {
                "item_item_w20": diag_scores.get("item_item", ()),
                "transition": diag_scores.get("session", ()),
                "two_tower": diag_scores.get("two_tower", ()),
                "content": diag_scores.get("content", ()),
                "popularity": diag_scores.get("popularity", ()),
            },
            quota=RECALL_K,
            exclude=seen,
        )
        source_lists["hybrid_fusion"] = _top_ids(hybrid_rows, RECALL_K)
        source_timings["hybrid_fusion"] = 0.0
        engine_union = [
            int(c.item_id) for c in generated_diag.candidates if int(c.item_id) not in seen
        ][:RECALL_K]
        source_lists["hybrid_engine_union"] = engine_union
        source_timings["hybrid_engine_union"] = 0.0
        diagnostics.append(
            RetrievalUserDiagnostic(
                user_id=f"u{u}",
                history_len=len(h_items),
                relevant=frozenset(truth),
                sources=source_lists,
                is_cold_start=len(h_items) == 0,
                timings_ms=source_timings,
            )
        )
        for source, list_ids in source_lists.items():
            hits = len(set(list_ids[:RECALL_K]) & truth)
            per_user_truth_recall[source].append(hits / max(1, len(truth)))

        # Homepage candidate pool for identical-candidate ranking comparison.
        generated_rank = homepage_engine.generate_candidates(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=ranking_config
        )
        pool_items = sorted(
            {int(c.item_id) for c in generated_rank.candidates if int(c.item_id) not in seen}
        )
        pool_sizes.append(float(len(pool_items)))
        source_maps = _source_score_maps(dict(generated_rank.source_top_scores))
        features = _build_features(
            pool_items,
            source_maps,
            history_len=len(h_items),
            item_popularity=item_popularity,
            item_time_popularity=item_time_popularity,
            item_degrees=item_degrees,
        )
        rank_feature_groups.append(features)
        rank_candidate_groups.append(pool_items)
        rank_truths.append(truth)
        rank_user_ids.append(int(u))
        source_scores_local = dict(generated_rank.source_top_scores)
        item_item_lookup = {
            int(item): float(score) for item, score in source_scores_local.get("item_item", ())
        }
        two_tower_lookup = {
            int(item): float(score) for item, score in source_scores_local.get("two_tower", ())
        }
        content_lookup = {
            int(item): float(score) for item, score in source_scores_local.get("content", ())
        }
        pools = np.asarray(pool_items, dtype=np.int64)
        bpr_pool_scores = bpr_scores_full[pools] if len(pools) else np.zeros(0)
        score_vectors = {
            "popularity_time": item_time_popularity[pools] if len(pools) else np.zeros(0),
            "bpr_foldin": bpr_pool_scores,
            "item_knn": np.asarray([item_item_lookup.get(int(i), 0.0) for i in pool_items]),
            "content_two_tower": np.asarray(
                [
                    0.5 * two_tower_lookup.get(int(i), 0.0) + 0.5 * content_lookup.get(int(i), 0.0)
                    for i in pool_items
                ]
            ),
        }
        if als_scores_full is not None:
            score_vectors["als_foldin"] = als_scores_full[pools] if len(pools) else np.zeros(0)
        if knn_scores_full is not None:
            score_vectors["user_knn"] = knn_scores_full[pools] if len(pools) else np.zeros(0)
        for name, score_vector in score_vectors.items():
            ranking_scores[name].append(np.asarray(score_vector, dtype=np.float64))
        full_result = homepage_engine.recommend(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=homepage_config
        )
        full_slate_latency_ms.append(float(full_result.latency_ms))
        slate = [int(item.item_id) for item in full_result.items]
        row_metrics = _rank_metrics(slate, truth)
        for key, value in row_metrics.items():
            full_slate_metrics[key].append(value)
        repeat_count = sum(1 for item in slate if item in seen)
        full_slate_metrics["repetition_violations"].append(float(repeat_count))
        alt_result = homepage_engine.recommend(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=homepage_config_w50
        )
        full_slate_w50_latency_ms.append(float(alt_result.latency_ms))
        alt_slate = [int(item.item_id) for item in alt_result.items]
        for key, value in _rank_metrics(alt_slate, truth).items():
            full_slate_w50_metrics[key].append(value)
        full_slate_w50_metrics["repetition_violations"].append(
            float(sum(1 for item in alt_slate if item in seen))
        )
        source_by_item = {int(c.item_id): c.source for c in generated_rank.candidates}
        pool_set = {int(x) for x in full_result.retrieval_pool}
        for src_name, count in generated_rank.source_counts.items():
            engine_source_stats[src_name]["candidate_entries"] += int(count)
        for item_id, src_name in source_by_item.items():
            if item_id in pool_set:
                engine_source_stats[src_name]["in_pool"] += 1
        for item_obj in full_result.items:
            src_name = source_by_item.get(int(item_obj.item_id), "unknown")
            engine_source_stats[src_name]["selected"] += 1
        pool = [int(x) for x in full_result.retrieval_pool]
        retrieval_pool_recall.append(float(len(set(pool[:50]) & truth) / max(1, len(truth))))
        for key, value in full_result.funnel.items():
            kernel_times[f"funnel_{key}"] += float(value)
        for source, value in generated_diag.source_timings_ms.items():
            engine_source_timings[source].append(float(value))
        if (position + 1) % 50 == 0:
            print(
                f"[uplift {dataset}] diagnosed {position + 1}/{len(cohort)} users "
                f"in {time.time() - started:.1f}s",
                flush=True,
            )

    print(f"[uplift {dataset}] evaluation loop done in {time.time() - started:.1f}s", flush=True)
    retrieval_report = evaluate_retrieval_sources(
        diagnostics,
        k_values=K_VALUES,
        catalog_size=n_items,
        item_popularity=item_popularity,
        item_categories=categories,
    )
    total_relevant = int(retrieval_report["total_relevant_items"])
    source_name_map = {
        "two_tower": "two_tower",
        "item_item": "item_item_w20",
        "session": "session",
        "popularity": "popularity_time",
        "content": "content",
        "cold_start": "cold_start",
    }
    pre_quota_report: dict[str, Any] = {}
    for raw_source, hits_by_k in sorted(raw_hits.items()):
        raw_recall = {
            str(k_val): (float(hits_by_k[k_val]) / total_relevant if total_relevant else 0.0)
            for k_val in K_VALUES
        }
        post_name = source_name_map.get(raw_source, raw_source)
        post_entry = retrieval_report["sources"].get(post_name, {})
        post_recall = post_entry.get("recall", {}) if isinstance(post_entry, dict) else {}
        pre_quota_report[raw_source] = {
            "raw_recall": raw_recall,
            "raw_users_with_any_hit": int(raw_any_hit[raw_source]),
            "post_quota_source": post_name,
            "post_quota_recall": post_recall,
            "quota_loss_at_50": (
                float(raw_recall["50"] - float(post_recall.get("50", 0.0))) if post_recall else None
            ),
            "quota_loss_at_500": (
                float(raw_recall["500"] - float(post_recall.get("500", 0.0)))
                if post_recall
                else None
            ),
            "capture_limit": RECALL_K,
            "note": (
                "Raw lists captured before quota/dedup/seen filtering up to capture_limit; "
                "compare with the named post-quota diagnostic source"
            ),
        }
    retrieval_report["pre_quota_diagnostics"] = pre_quota_report
    retrieval_report["source_quota_diagnostics"] = {
        src_name: dict(values) for src_name, values in sorted(quota_stats.items())
    }
    retrieval_report["engine_source_survival"] = {
        src_name: {
            **values,
            "candidate_entries": int(values["candidate_entries"]),
            "survival_to_pool": (
                float(values["in_pool"]) / values["candidate_entries"]
                if values["candidate_entries"]
                else 0.0
            ),
            "survival_to_slate": (
                float(values["selected"]) / values["candidate_entries"]
                if values["candidate_entries"]
                else 0.0
            ),
        }
        for src_name, values in sorted(engine_source_stats.items())
    }
    retrieval_report["engine_full_slate_seed_window_50"] = {
        **{key: float(np.mean(values)) for key, values in sorted(full_slate_w50_metrics.items())},
        "latency_ms_mean": float(np.mean(full_slate_w50_latency_ms)),
        "latency_ms_p95": float(np.quantile(full_slate_w50_latency_ms, 0.95)),
    }
    retrieval_report["index_build_ms"] = index_build_ms
    retrieval_report["engine_source_timings_ms"] = {
        source: {
            "mean": float(np.mean(values)),
            "p95": float(np.quantile(values, 0.95)),
        }
        for source, values in sorted(engine_source_timings.items())
    }
    retrieval_report["funnel_average"] = {
        key.removeprefix("funnel_"): value / len(cohort)
        for key, value in sorted(kernel_times.items())
    }
    retrieval_report["ranking_pool_size_mean"] = float(np.mean(pool_sizes))
    retrieval_report["engine_full_slate"] = {
        **{key: float(np.mean(values)) for key, values in sorted(full_slate_metrics.items())},
        "latency_ms_mean": float(np.mean(full_slate_latency_ms)),
        "latency_ms_p95": float(np.quantile(full_slate_latency_ms, 0.95)),
        "pool_recall_at_50": float(np.mean(retrieval_pool_recall)),
    }

    # Anonymous cold-start slate compared with time-aware popularity.
    anonymous = homepage_engine.recommend(
        "anon-uplift",
        [],
        as_of_ts=float(data["global_cutoff"]),
        knowledge_ts=float(data["global_cutoff"]),
        config=homepage_config,
        anonymous=True,
    )
    anon_slate = [int(item.item_id) for item in anonymous.items]
    anon_metrics: dict[str, list[float]] = defaultdict(list)
    for u in cohort:
        truth = {int(x) for x in np.asarray(data["truth"][u]).tolist()}
        for key, value in _rank_metrics(anon_slate, truth).items():
            anon_metrics[key].append(value)
    popularity_slate = _top_ids(retrieval_index.ranked_popularity(time_aware=True), K)
    pop_anon: dict[str, list[float]] = defaultdict(list)
    for u in cohort:
        truth = {int(x) for x in np.asarray(data["truth"][u]).tolist()}
        for key, value in _rank_metrics(popularity_slate, truth).items():
            pop_anon[key].append(value)
    anonymous_cold = {
        "engine_anonymous": {
            **{key: float(np.mean(values)) for key, values in sorted(anon_metrics.items())},
            "slate": anon_slate,
        },
        "popularity_time_aware": {
            **{key: float(np.mean(values)) for key, values in sorted(pop_anon.items())},
            "slate": popularity_slate,
        },
    }

    # Leakage-free training groups for learned rankers: build a prefix index,
    # catalog and popularity/degree statistics strictly before a training-band
    # time boundary, then label each user with their first event at/after that
    # boundary. Neither the label event nor later training rows can influence
    # candidate generation or features. Validation labels are never used here.
    fit_ts_all = np.asarray(data["fit_ts"], dtype=np.float64)
    fit_items_all = np.asarray(data["fit_items"], dtype=np.int64)
    fit_users_all = np.asarray(data["fit_users"], dtype=np.int64)
    raw_fit_ratings = data["fit_ratings"]
    fit_ratings_all = (
        None if raw_fit_ratings is None else np.asarray(raw_fit_ratings, dtype=np.float64)
    )
    # Fixed training-band 80% quantile boundary, chosen before seeing any
    # validation truth. On MovieLens most cohort users have no training-band
    # event after this global timestamp, leaving 0 usable groups; the runner
    # records learned rankers as unavailable rather than lowering the boundary
    # post hoc or leaking later training rows into prefix features.
    training_prefix_quantile = 0.8
    training_boundary = float(np.quantile(fit_ts_all, training_prefix_quantile))
    candidate_boundary_groups = 0
    for candidate_user in cohort[:max_training_groups]:
        _, candidate_hist_ts = data["history"][candidate_user]
        candidate_ts = candidate_hist_ts.astype(np.float64)
        if bool((candidate_ts < training_boundary).any()) and bool(
            (candidate_ts >= training_boundary).any()
        ):
            candidate_boundary_groups += 1
    print(
        f"[uplift {dataset}] training prefix: quantile={training_prefix_quantile:.1f} "
        f"boundary={training_boundary:.3f} cohort_users_with_pre_and_post={candidate_boundary_groups}",
        flush=True,
    )
    prefix_mask = fit_ts_all < training_boundary
    prefix_catalog = engine_bridge.build_real_catalog(
        n_items=data["n_items"],
        train_items=fit_items_all[prefix_mask],
        train_timestamps=fit_ts_all[prefix_mask],
        train_ratings=(None if fit_ratings_all is None else fit_ratings_all[prefix_mask]),
        stage_cutoff=training_boundary,
        item_embeddings=matrix,
        item_categories=primary,
        item_tags=tags,
        half_life_s=data["half_life_s"],
    )
    prefix_index = engine_bridge.build_research_retrieval_index(
        n_items=data["n_items"],
        train_users=fit_users_all[prefix_mask],
        train_items=fit_items_all[prefix_mask],
        train_timestamps=fit_ts_all[prefix_mask],
        stage_cutoff=training_boundary,
        half_life_s=data["half_life_s"],
        top_k=100,
        window=1,
        deduplicate_pairs=False,
        version=f"uplift-{dataset}-training-prefix-v1",
    )
    train_engine, train_config_base = engine_bridge.make_engine(
        prefix_catalog,
        k=K,
        retrieval_k=50,
        profile_half_life_s=data["half_life_s"],
        retrieval_index=prefix_index,
    )
    train_ranking_config = replace(
        train_config_base,
        candidate_sources=(*train_config_base.candidate_sources, *complement_sources),
    )
    prefix_popularity = np.asarray(prefix_index.popularity, dtype=np.float64)
    prefix_time_popularity = np.asarray(prefix_index.time_popularity, dtype=np.float64)
    prefix_degrees = np.bincount(fit_items_all[prefix_mask], minlength=n_items).astype(np.float64)

    train_matrix_rows: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    train_candidates: list[list[int]] = []
    train_group_ids: list[int] = []
    training_groups_total = 0
    training_label_in_pool = 0
    for u in cohort[:max_training_groups]:
        h_items, h_ts = data["history"][u]
        h_ts_f = h_ts.astype(np.float64)
        pre_mask = h_ts_f < training_boundary
        post_indices = np.flatnonzero(h_ts_f >= training_boundary)
        if not bool(pre_mask.any()) or post_indices.size == 0:
            continue
        training_groups_total += 1
        label_item = int(h_items[int(post_indices[0])])
        pseudo_items = h_items[pre_mask]
        pseudo_ts = h_ts_f[pre_mask]
        pseudo_cutoff = training_boundary
        events = engine_bridge.coerce_events(
            user_indices=np.full(len(pseudo_items), u, dtype=np.int64),
            item_indices=pseudo_items,
            timestamps=pseudo_ts,
            prefix=f"train-{dataset}-{u}",
            event_type="view",
        )
        generated_train = train_engine.generate_candidates(
            f"u{u}",
            events,
            as_of_ts=pseudo_cutoff,
            knowledge_ts=pseudo_cutoff,
            config=train_ranking_config,
        )
        seen = {int(x) for x in pseudo_items.tolist()}
        items = sorted(
            {int(c.item_id) for c in generated_train.candidates if int(c.item_id) not in seen}
        )
        if label_item not in items:
            continue
        training_label_in_pool += 1
        source_maps = _source_score_maps(dict(generated_train.source_top_scores))
        matrix_train = _build_features(
            items,
            source_maps,
            history_len=len(pseudo_items),
            item_popularity=prefix_popularity,
            item_time_popularity=prefix_time_popularity,
            item_degrees=prefix_degrees,
        )
        labels = np.asarray([1.0 if item == label_item else 0.0 for item in items])
        train_matrix_rows.append(matrix_train)
        train_labels.append(labels)
        train_candidates.append(items)
        train_group_ids.append(int(u))
    print(
        f"[uplift {dataset}] training groups: {training_label_in_pool}/"
        f"{training_groups_total} had the first post-boundary train item in the pool "
        f"(prefix cutoff={training_boundary:.3f})",
        flush=True,
    )

    primary_seed = SEEDS[0]
    rng = np.random.default_rng(primary_seed)
    group_order = np.arange(len(train_matrix_rows))
    learned_rankers_available = len(train_matrix_rows) >= 2
    selected_group_indices: list[int] = []
    logistic_primary: Any = None
    lightgbm_primary: Any = None
    if learned_rankers_available:
        selected_group_indices = rng.choice(
            group_order, size=max(2, int(round(0.8 * len(group_order)))), replace=False
        ).tolist()
        x_train = np.vstack([train_matrix_rows[i] for i in selected_group_indices])
        y_train = np.concatenate([train_labels[i] for i in selected_group_indices])
        group_sizes = [len(train_labels[i]) for i in selected_group_indices]
        logistic_primary = LogisticRanker.fit(x_train, y_train, l2=1.0)
        lightgbm_primary = LightGBMRanker.fit(
            x_train,
            y_train,
            group_sizes,
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            seed=primary_seed,
        )
        print(
            f"[uplift {dataset}] primary rankers fitted in {time.time() - started:.1f}s",
            flush=True,
        )
    else:
        print(
            f"[uplift {dataset}] learned rankers skipped: only {len(train_matrix_rows)} "
            "leakage-free training groups with a positive label in the candidate pool",
            flush=True,
        )

    ranking_report: dict[str, Any] = {}
    baseline_ndcg: dict[str, list[float]] = {}
    for name, vectors in ranking_scores.items():
        ndcg_values: list[float] = []
        metric_rows: dict[str, list[float]] = defaultdict(list)
        for items, truth, scores in zip(rank_candidate_groups, rank_truths, vectors, strict=True):
            ranked = _ranked_by_scores(items, scores)
            row = _rank_metrics(ranked, truth)
            ndcg_values.append(row["ndcg@10"])
            for key, value in row.items():
                metric_rows[key].append(value)
        baseline_ndcg[name] = ndcg_values
        ranking_report[name] = {
            **{key: float(np.mean(values)) for key, values in sorted(metric_rows.items())},
            "ndcg_ci": bootstrap_mean_ci(ndcg_values, n_resamples=1000, seed=primary_seed),
        }
    comparisons: dict[str, Any] = {}
    if learned_rankers_available and logistic_primary is not None and lightgbm_primary is not None:
        logistic_ndcg, logistic_summary, _ = _per_user_ranker(
            logistic_primary, rank_feature_groups, rank_candidate_groups, rank_truths
        )
        baseline_ndcg["logistic"] = logistic_ndcg
        ranking_report["logistic"] = {
            **logistic_summary,
            "available": True,
            "ndcg_ci": bootstrap_mean_ci(logistic_ndcg, n_resamples=1000, seed=primary_seed),
            "model_version": logistic_primary.version,
            "model_bytes": len(json.dumps(logistic_primary.to_dict())),
            "training_groups": len(selected_group_indices),
        }
        lightgbm_ndcg, lightgbm_summary, _ = _per_user_ranker(
            lightgbm_primary, rank_feature_groups, rank_candidate_groups, rank_truths
        )
        baseline_ndcg["lightgbm_lambdarank"] = lightgbm_ndcg
        ranking_report["lightgbm_lambdarank"] = {
            **lightgbm_summary,
            "available": True,
            "ndcg_ci": bootstrap_mean_ci(lightgbm_ndcg, n_resamples=1000, seed=primary_seed),
            "model_version": lightgbm_primary.version,
            "model_bytes": len(json.dumps(lightgbm_primary.to_dict())),
            "training_groups": len(selected_group_indices),
        }
        for name in (
            "popularity_time",
            "bpr_foldin",
            "item_knn",
            "content_two_tower",
            "als_foldin",
            "user_knn",
        ):
            if name not in baseline_ndcg:
                continue
            comparisons[f"logistic_vs_{name}"] = stats.cluster_bootstrap_paired(
                [a - b for a, b in zip(logistic_ndcg, baseline_ndcg[name], strict=True)],
                rank_user_ids,
                n_resamples=2000,
                seed=20261225,
                confidence=0.95,
            )
            comparisons[f"lightgbm_vs_{name}"] = stats.cluster_bootstrap_paired(
                [a - b for a, b in zip(lightgbm_ndcg, baseline_ndcg[name], strict=True)],
                rank_user_ids,
                n_resamples=2000,
                seed=20261225,
                confidence=0.95,
            )
        comparisons["lightgbm_vs_logistic"] = stats.cluster_bootstrap_paired(
            [a - b for a, b in zip(lightgbm_ndcg, logistic_ndcg, strict=True)],
            rank_user_ids,
            n_resamples=2000,
            seed=20261225,
            confidence=0.95,
        )
    else:
        for unavailable_name in ("logistic", "lightgbm_lambdarank"):
            ranking_report[unavailable_name] = {
                "available": False,
                "reason": "insufficient_leakage_free_training_groups",
                "training_groups_available": len(train_matrix_rows),
                "training_groups": 0,
            }
    ranking_report["paired_comparisons"] = comparisons
    ranking_report["candidate_pool"] = {
        "identical_candidate_sets": True,
        "mean_pool_size": float(np.mean(pool_sizes)),
        "users": len(cohort),
        "seed": primary_seed,
        "relevance": "binary held-out validation truth",
    }

    # Multi-seed comparison: BPR retrained per seed; learned rankers trained on
    # a seed-specific 80% subset of the same training groups and evaluated on
    # the identical fixed validation candidate sets.
    multi_seed: dict[str, Any] = {"seeds": list(SEEDS), "methods": {}}
    seed_scores: dict[str, list[list[float]]] = defaultdict(list)
    seed_summaries: dict[str, list[dict[str, float]]] = defaultdict(list)
    # Baseline seed-independent methods replicate across seeds only for pairing.
    for seed in SEEDS:
        print(f"[uplift {dataset}] multi-seed ranking seed {seed}", flush=True)
        if seed == bpr_seed:
            model = bpr
        else:
            model = BPRMF.fit(
                data["n_users"],
                data["n_items"],
                data["fit_users"],
                data["fit_items"],
                seed=seed,
                **data["bpr"],
            )
        bpr_ndcg: list[float] = []
        bpr_rows: dict[str, list[float]] = defaultdict(list)
        for position, u in enumerate(cohort):
            h_items, h_ts = data["history"][u]
            cutoff = float(data["cutoffs"][u])
            scores_all = _bpr_foldin_scores(
                model, h_items, h_ts.astype(np.float64), cutoff, float(data["half_life_s"])
            )
            items = rank_candidate_groups[position]
            scores = scores_all[np.asarray(items, dtype=np.int64)] if items else np.zeros(0)
            ranked = _ranked_by_scores(items, scores)
            row = _rank_metrics(ranked, rank_truths[position])
            bpr_ndcg.append(row["ndcg@10"])
            for key, value in row.items():
                bpr_rows[key].append(value)
        seed_scores["bpr_foldin"].append(bpr_ndcg)
        seed_summaries["bpr_foldin"].append(
            {key: float(np.mean(values)) for key, values in bpr_rows.items()}
        )
        del model
        gc.collect()
        if not learned_rankers_available:
            continue
        rng_seed = np.random.default_rng(seed)
        indices = rng_seed.choice(
            group_order, size=max(2, int(round(0.8 * len(group_order)))), replace=False
        ).tolist()
        x_seed = np.vstack([train_matrix_rows[i] for i in indices])
        y_seed = np.concatenate([train_labels[i] for i in indices])
        groups_seed = [len(train_labels[i]) for i in indices]
        logistic_seed = LogisticRanker.fit(x_seed, y_seed, l2=1.0)
        lgb_seed = LightGBMRanker.fit(
            x_seed,
            y_seed,
            groups_seed,
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            seed=seed,
        )
        for method_name, model_obj in (
            ("logistic", logistic_seed),
            ("lightgbm_lambdarank", lgb_seed),
        ):
            fold_ndcg, fold_summary, _ = _per_user_ranker(
                model_obj, rank_feature_groups, rank_candidate_groups, rank_truths
            )
            seed_scores[method_name].append(fold_ndcg)
            seed_summaries[method_name].append(fold_summary)
    # Repeat fixed baselines under each seed label for paired seed summaries.
    for base_name in (
        "popularity_time",
        "item_knn",
        "content_two_tower",
        "als_foldin",
        "user_knn",
    ):
        if base_name not in baseline_ndcg:
            continue
        seed_scores[base_name] = [baseline_ndcg[base_name] for _ in SEEDS]
        seed_summaries[base_name] = [ranking_report[base_name] for _ in SEEDS]
    for method_name, score_rows in seed_scores.items():
        mean_by_seed = [float(np.mean(row)) for row in score_rows]
        pooled = [value for row in score_rows for value in row]
        multi_seed["methods"][method_name] = {
            "mean_ndcg_by_seed": {str(seed): mean_by_seed[i] for i, seed in enumerate(SEEDS)},
            "mean_ndcg": float(np.mean(mean_by_seed)),
            "seed_std": float(np.std(mean_by_seed, ddof=1)),
            "pooled_user_seed_ci": bootstrap_mean_ci(pooled, n_resamples=1000, seed=20261225),
            "metric_means": {
                key: float(np.mean([summary[key] for summary in seed_summaries[method_name]]))
                for key in (
                    "ndcg@10",
                    "mrr@10",
                    "map@10",
                    "recall@10",
                    "hit_rate@10",
                )
                if key in seed_summaries[method_name][0]
            },
        }
    multi_seed["paired_seed_deltas"] = {}
    if not learned_rankers_available:
        multi_seed["unavailable_methods"] = {
            "logistic": "insufficient_leakage_free_training_groups",
            "lightgbm_lambdarank": "insufficient_leakage_free_training_groups",
        }
    for method_name in ("logistic", "lightgbm_lambdarank", "bpr_foldin"):
        if method_name not in seed_scores:
            continue
        for baseline_name in ("popularity_time", "bpr_foldin", "logistic"):
            if method_name == baseline_name or baseline_name not in seed_scores:
                continue
            if method_name not in seed_scores or baseline_name not in seed_scores:
                continue
            deltas = []
            for i in range(len(SEEDS)):
                a = np.asarray(seed_scores[method_name][i])
                b = np.asarray(seed_scores[baseline_name][i])
                deltas.append(float(np.mean(a - b)))
            multi_seed["paired_seed_deltas"][f"{method_name}_vs_{baseline_name}"] = {
                "mean_delta": float(np.mean(deltas)),
                "by_seed": {str(seed): deltas[i] for i, seed in enumerate(SEEDS)},
                "min_seed_delta": float(np.min(deltas)),
                "max_seed_delta": float(np.max(deltas)),
            }
    ranking_report["multi_seed"] = multi_seed
    ranking_report["training_group_summary"] = {
        "total_groups": training_groups_total,
        "usable_groups_with_positive_in_pool": training_label_in_pool,
        "feature_dim": int(rank_feature_groups[0].shape[1]) if rank_feature_groups else 0,
        "training_prefix_quantile": training_prefix_quantile,
        "cohort_users_with_pre_and_post_at_boundary": candidate_boundary_groups,
        "training_boundary_ts": training_boundary,
        "training_features_scope": "prefix_catalog_index_popularity_strictly_before_boundary",
        "primary_fitted_groups": len(train_group_ids),
        "learned_rankers_available": learned_rankers_available,
    }

    payload = {
        "dataset": dataset,
        "stage": "validation_only_not_final_test",
        "protocol_note": (
            "Uses the existing per-user temporal validation band and point-in-time "
            "catalog/retrieval index built from training rows only. Final-test truth "
            "is never loaded or evaluated. Ranker training uses training-band labels "
            "only; validation truth is used solely for evaluation."
        ),
        "seed": primary_seed,
        "seeds": list(SEEDS),
        "users": len(cohort),
        "n_items": n_items,
        "ranking_pool_size_mean": float(np.mean(pool_sizes)),
        "ranking": ranking_report,
        "retrieval": retrieval_report,
        "cold_start_anonymous": anonymous_cold,
        "runtime_s": round(time.time() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "notes": [
            "Recall@K is micro-averaged over all held-out relevant items in the cohort; K includes 10, 20, 50, 100 and 500.",
            "All rankers in the identical-candidate comparison score the same filtered homepage candidate set per user.",
            "No final-test artifact or ledger file was read or modified.",
            "User-kNN and ALS use the product collaborative module fitted on training-band pairs only; both are seed-independent baselines replicated across seed labels for paired summaries.",
            "BPR-fold-in and learned rankers use only training-band data; no held-out validation label enters features.",
            "Learned-ranker training features use a prefix catalog/index/popularity/degree scope strictly before the training boundary; labels are each user's first event at/after that boundary.",
            "Pre-quota source lists are captured up to 500 raw items before quota, dedup and seen filtering; post-quota recall uses each source's configured quota.",
            "The full-slate seed-window ablation compares the runner homepage config (seed_window=20) with seed_window=50 on identical cohorts; production homepage template defaults remain unchanged.",
            "Anonymous cold-start slate uses retrieval-index time-aware popularity when available for no-history profiles.",
            "Learned rankers are skipped (recorded as unavailable) when fewer than two leakage-free training groups have a positive label in the pool; the prefix boundary is fixed at the training-band 80% timestamp quantile and is not lowered post hoc.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[uplift {dataset}] wrote {output} in {time.time() - started:.1f}s",
        flush=True,
    )
    print(
        json.dumps(
            {
                "runtime_s": payload["runtime_s"],
                "peak_rss_mb": payload["peak_rss_mb"],
                "retrieval_sources": {
                    name: values["recall"] for name, values in retrieval_report["sources"].items()
                },
                "ranking": {
                    name: values.get("ndcg@10")
                    for name, values in ranking_report.items()
                    if isinstance(values, dict) and "ndcg@10" in values
                },
                "multi_seed_ndcg": {
                    name: values["mean_ndcg"] for name, values in multi_seed["methods"].items()
                },
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["kuairec", "movielens"], required=True)
    parser.add_argument("--users", type=int, default=600)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--include-user-knn", action="store_true", default=False)
    parser.add_argument("--include-als", action="store_true", default=False)
    parser.add_argument("--max-training-groups", type=int, default=600)
    args = parser.parse_args()
    if args.users < 2:
        raise SystemExit("--users must be >= 2")
    output = args.output or Path(str(DEFAULT_OUTPUT).format(dataset=args.dataset))
    run(
        args.dataset,
        args.users,
        output=output,
        include_user_knn=args.include_user_knn,
        include_als=args.include_als,
        max_training_groups=args.max_training_groups,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
