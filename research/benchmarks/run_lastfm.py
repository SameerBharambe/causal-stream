#!/usr/bin/env python3
"""Real-data benchmark: HetRec 2011 Last.fm 2K (music artist recommendation).

Protocol ``lastfm2k-group-holdout-full-v1``
--------------------------------------------
* Dataset: 1,892 users, 17,632 artists, 92,834 user-listened artist relations
  with a positive listening count and no timestamps. Because the released
  ``user_artists.dat`` has no event time, this family uses a *non-temporal*
  per-user grouped split (80% train / 10% validation / 10% test) with a fixed
  seed and discloses the limitation. It is a general collaborative-filtering
  family, not a temporal or causal benchmark.
* Eligible users: at least 10 listened artists. All interactions of eligible
  users are split. Interactions are binary implicit feedback (weight > 0).
* Metrics: full-catalog ranking over every artist not in the user's history.
  NDCG@10 uses full ground-truth IDCG. Baselines: popularity, item-item cosine
  KNN, BPR-MF, two-tower retriever (CausalStream), CausalStream relevance-only
  and default objective rankers (scored on a shared candidate subset because
  the pure-Python engine scorer cannot score 17k items per user within budget;
  the sampled subset is all test positives plus 99 negatives).
* Seeds: 7, 13, 42 (split and model seed). User-cluster bootstrap for the
  primary seed and hierarchical seed-then-user bootstrap across seeds.
* Final test is protected by the global content-addressed ledger.

Usage:
    .venv/bin/python research/benchmarks/run_lastfm.py --stage validation
    .venv/bin/python research/benchmarks/run_lastfm.py --stage final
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
from csbench.models import BPRMF, ItemKNN, PopularityModel  # noqa: E402

DATASET_ID = "hetrec2011-lastfm-2k"
PROTOCOL_ID = "lastfm2k-group-holdout-full-v1"
FAMILY = "general_recommendation"
PROCESSED = ROOT / "research" / "cache" / "processed" / "lastfm2k.npz"
META = ROOT / "research" / "cache" / "processed" / "lastfm2k_meta.json"
CODE_PATHS = [
    "research/benchmarks/run_lastfm.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
    "research/benchmarks/csbench/models.py",
    "research/benchmarks/csbench/engine_bridge.py",
    "src/causal_stream/recommendation.py",
    "src/causal_stream/retrieval.py",
]
SEEDS = (7, 13, 42)
K = 10
MIN_INTERACTIONS = 10
N_NEGATIVES = 99


def _split_user_items(
    items: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    n = len(items)
    n_test = max(1, int(round(0.1 * n)))
    n_val = max(1, int(round(0.1 * n)))
    test = items[order[:n_test]]
    val = items[order[n_test : n_test + n_val]]
    train = items[order[n_test + n_val :]]
    return train, val, test


def _build_split(seed: int) -> dict[str, Any]:
    data = np.load(PROCESSED, allow_pickle=False)
    user_idx = data["user_idx"]
    item_idx = data["item_idx"]
    counts = np.bincount(user_idx, minlength=int(data["user_ids"].shape[0]))
    eligible = np.flatnonzero(counts >= MIN_INTERACTIONS)
    by_user: dict[int, list[int]] = defaultdict(list)
    for u, i in zip(user_idx.tolist(), item_idx.tolist(), strict=True):
        if counts[u] >= MIN_INTERACTIONS:
            by_user[u].append(i)
    train_pairs: list[tuple[int, int]] = []
    val_truth: dict[int, set[int]] = {}
    test_truth: dict[int, set[int]] = {}
    history: dict[int, set[int]] = {}
    for u in eligible.tolist():
        train, val, test = _split_user_items(np.asarray(sorted(by_user[u]), dtype=np.int64), seed)
        train_set = set(train.tolist())
        history[u] = train_set
        for item in train_set:
            train_pairs.append((u, item))
        val_truth[u] = set(val.tolist()) - train_set
        test_truth[u] = set(test.tolist()) - train_set
        if not val_truth[u] or not test_truth[u]:
            raise RuntimeError(f"empty holdout for user {u}")
    eligible_list = sorted(int(u) for u in eligible.tolist())
    split_payload = {
        "seed": seed,
        "protocol": PROTOCOL_ID,
        "train_pairs": sorted(train_pairs),
        "val_truth": {str(u): sorted(v) for u, v in val_truth.items()},
        "test_truth": {str(u): sorted(v) for u, v in test_truth.items()},
    }
    split_sha = lock.canonical_sha256(split_payload)
    return {
        "seed": seed,
        "n_users_eligible": len(eligible_list),
        "users": eligible_list,
        "train_pairs": np.asarray(train_pairs, dtype=np.int64),
        "history": history,
        "val_truth": val_truth,
        "test_truth": test_truth,
        "split_sha": split_sha,
        "n_train": len(train_pairs),
    }


def _sample_candidates(
    truth: set[int], history: set[int], all_items: np.ndarray, rng: np.random.Generator, n_neg: int
) -> np.ndarray:
    positives = np.asarray(sorted(truth), dtype=np.int64)
    excluded = truth | history
    pool = all_items[~np.isin(all_items, np.asarray(sorted(excluded), dtype=np.int64))]
    if len(pool) < n_neg:
        raise RuntimeError("not enough negative items")
    negatives = rng.choice(pool, size=n_neg, replace=False)
    return np.concatenate([positives, negatives]).astype(np.int64)


def _run_seed(
    seed: int, stage: str, split: dict[str, Any] | None = None
) -> dict[str, Any]:
    started = time.time()
    data = np.load(PROCESSED, allow_pickle=False)
    n_users = int(data["user_ids"].shape[0])
    n_items = int(data["item_ids"].shape[0])
    all_items = np.arange(n_items, dtype=np.int64)
    if split is None:
        split = _build_split(seed)
    users = split["users"]
    history = split["history"]
    truth_map = split["test_truth"] if stage == "final_test" else split["val_truth"]
    train_users = split["train_pairs"][:, 0]
    train_items = split["train_pairs"][:, 1]

    # Training matrix for full-catalog models; add validation history for final test.
    fit_users = train_users
    fit_items = train_items
    if stage == "final_test":
        extra_u: list[int] = []
        extra_i: list[int] = []
        # Validation items are the items split into the validation band in the
        # same seed; the final model trains on train+val only.
        for u in users:
            val_items = split["val_truth"][u]
            for item in sorted(val_items):
                extra_u.append(u)
                extra_i.append(item)
        fit_users = np.concatenate([train_users, np.asarray(extra_u, dtype=np.int64)])
        fit_items = np.concatenate([train_items, np.asarray(extra_i, dtype=np.int64)])
    # History at scoring time: train for validation; train+val for final test.
    scoring_history: dict[int, set[int]] = {}
    for u in users:
        h = set(split["history"][u])
        if stage == "final_test":
            h.update(split["val_truth"][u])
        scoring_history[u] = h

    # Leakage checks.
    leakage = (
        sum(len(set(truth_map[u]) & scoring_history[u]) for u in users)
    )
    if leakage != 0:
        raise RuntimeError(f"temporal/grouped leakage detected: {leakage}")
    truth_not_in_catalog = 0  # all artists are in the catalog by construction
    for u in users:
        if any(item < 0 or item >= n_items for item in truth_map[u]):
            truth_not_in_catalog += 1

    popularity = PopularityModel.fit(n_items, fit_items)
    item_knn = ItemKNN(n_users, n_items, fit_users, fit_items)
    bpr = BPRMF.fit(
        n_users,
        n_items,
        fit_users,
        fit_items,
        dim=64,
        steps=1200,
        batch_size=2048,
        negatives=4,
        lr=0.004,
        reg=1e-6,
        seed=seed,
    )
    two_tower, _ = TwoTowerRetriever.fit(
        [(int(u), int(i)) for u, i in zip(fit_users.tolist(), fit_items.tolist(), strict=True)],
        n_users=n_users,
        n_items=n_items,
        emb_dim=32,
        epochs=3,
        batch_size=1024,
        negatives=4,
        lr=0.05,
        logq_alpha=0.5,
        seed=seed,
    )

    # Content/representation embeddings for catalog and diversity: item factors
    # from BPR are learned from training interactions only (point-in-time).
    item_embeddings = bpr.item_factors.astype(np.float64)
    item_categories = ["artist"] * n_items
    catalog = engine_bridge.build_real_catalog(
        n_items=n_items,
        train_items=fit_items,
        train_timestamps=None,
        train_ratings=None,
        stage_cutoff=0.0,
        item_embeddings=item_embeddings,
        item_categories=item_categories,
    )
    engine, config = engine_bridge.make_engine(catalog, k=K, retrieval_k=min(50, n_items))

    # Popularity rank percentiles for popularity-bias diagnostics.
    pop_scores = popularity.scores
    pop_order = np.argsort(pop_scores, kind="mergesort")
    pop_percentile = np.empty(n_items, dtype=np.float64)
    pop_percentile[pop_order] = np.linspace(0.0, 1.0, n_items)
    long_tail_items = set(pop_order[: n_items // 2].tolist())

    per_user: dict[str, list[float]] = defaultdict(list)
    ndcg_by_model: dict[str, list[float]] = defaultdict(list)
    sampled_ndcg_by_model: dict[str, list[float]] = defaultdict(list)
    coverage_union: dict[str, set[int]] = defaultdict(set)
    recommended_slates: dict[str, list[list[int]]] = defaultdict(list)
    diversity_values: dict[str, list[float]] = defaultdict(list)
    popularity_percentiles: dict[str, list[float]] = defaultdict(list)
    sampled_score_rows: list[dict[str, Any]] = []
    sampled_candidates_all: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(seed + 1000)

    full_models = ("popularity", "item_knn", "bpr_mf", "two_tower")
    if two_tower.normalized_user_embeddings is None:
        raise RuntimeError("two-tower retriever missing user embeddings")
    for u in users:
        h = scoring_history[u]
        truth = truth_map[u]
        excluded = np.asarray(sorted(h), dtype=np.int64)
        history_items = np.asarray(sorted(h), dtype=np.int64)
        user_vec = two_tower.normalized_user_embeddings[u]
        if len(history_items) > 0:
            knn_scores = item_knn.full_catalog_scores(u, history_items).astype(np.float64)
        else:
            knn_scores = np.zeros(n_items, dtype=np.float64)
        full_scores: dict[str, np.ndarray] = {
            "popularity": popularity.scores.copy(),
            "item_knn": knn_scores,
            "bpr_mf": (bpr.user_factors[u] @ bpr.item_factors.T).astype(np.float64),
            "two_tower": (two_tower.normalized_item_embeddings @ user_vec).astype(np.float64),
        }
        for model_name in full_models:
            scores = full_scores[model_name].copy()
            scores[excluded] = -np.inf
            top = np.argsort(-scores, kind="mergesort")[:K]
            top_list = [int(item) for item in top]
            labels = [1.0 if item in truth else 0.0 for item in top_list]
            truth_values = [1.0] * len(truth)
            per_user[f"{model_name}::ndcg"].append(
                metrics.ndcg_at_k_from_truth(labels, truth_values, K)
            )
            per_user[f"{model_name}::recall"].append(
                metrics.recall_at_k(sum(int(x) for x in labels), len(truth), K)
            )
            per_user[f"{model_name}::mrr"].append(metrics.mrr_at_k(labels, K))
            per_user[f"{model_name}::hit"].append(metrics.hit_rate_at_k(labels, K))
            ndcg_by_model[model_name].append(float(per_user[f"{model_name}::ndcg"][-1]))
            coverage_union[model_name].update(top_list)
            recommended_slates[model_name].append(top_list)
            popularity_percentiles[model_name].append(float(np.mean(pop_percentile[top])))

        # Shared sampled candidate set for the engine rankers (all test
        # positives + 99 negatives) and matching sampled baseline scores.
        candidates = _sample_candidates(truth, h, all_items, rng, N_NEGATIVES)
        sampled_candidates_all[u] = candidates
        candidate_items_list = [engine._catalog[int(item)] for item in candidates]
        coerced_events = engine_bridge.coerce_events(
            user_indices=np.full(len(history_items), u, dtype=np.int64),
            item_indices=history_items,
            timestamps=np.arange(len(history_items), dtype=np.float64) + 1.0,
            prefix=f"lfm-{u}",
            event_type="view",
        )
        profile = engine_bridge.profile_from_events(
            coerced_events,
            f"u{u}",
            cutoff=float(len(history_items) + 10),
            catalog=engine._catalog,
            half_life_s=180.0 * 86400.0,
        )
        engine_default = engine_bridge.engine_default_scores(engine, config, profile, candidate_items_list)
        engine_rel = engine_bridge.engine_relevance_scores(engine, config, profile, candidate_items_list)
        labels_candidates = np.asarray([1.0 if int(c) in truth else 0.0 for c in candidates])
        sampled_scores = {
            "popularity_sampled": popularity.score_candidates(candidates),
            "bpr_mf_sampled": bpr.score_pairs(np.full(len(candidates), u, dtype=np.int64), candidates),
            "two_tower_sampled": (two_tower.normalized_item_embeddings[candidates] @ user_vec),
            "item_knn_sampled": knn_scores[candidates],
            "cs_engine_default": engine_default,
            "cs_engine_relevance": engine_rel,
        }
        truth_values = [1.0] * len(truth)
        for model_name, scores in sampled_scores.items():
            order = sorted(range(len(candidates)), key=lambda idx: (-float(scores[idx]), int(candidates[idx])))
            top = [int(candidates[idx]) for idx in order[:K]]
            labels = [1.0 if item in truth else 0.0 for item in top]
            value = metrics.ndcg_at_k_from_truth(labels, truth_values, K)
            sampled_ndcg_by_model[model_name].append(value)
            if model_name.startswith("cs_"):
                per_user[f"{model_name}::ndcg"].append(value)
                per_user[f"{model_name}::recall"].append(
                    metrics.recall_at_k(sum(int(x) for x in labels), len(truth), K)
                )
                per_user[f"{model_name}::mrr"].append(metrics.mrr_at_k(labels, K))
                per_user[f"{model_name}::hit"].append(metrics.hit_rate_at_k(labels, K))
                coverage_union[model_name].update(top)
                popularity_percentiles[model_name].append(float(np.mean(pop_percentile[top])))
                diversity_values[model_name].append(0.0)
        # AUC on candidate rows for sampled models (descriptive).
        for model_name, scores in sampled_scores.items():
            auc_value = metrics.auc_score(labels_candidates, scores)
            if auc_value is not None:
                per_user[f"{model_name}::auc"].append(float(auc_value))

    # Aggregates for full-catalog models and sampled engine models.
    model_summary: dict[str, Any] = {}
    all_models = list(full_models) + ["cs_engine_default", "cs_engine_relevance"]
    for model_name in full_models:
        ndcg_values = ndcg_by_model[model_name]
        model_summary[model_name] = {
            "evaluation": "full_catalog",
            "users_evaluated": len(ndcg_values),
            "ndcg_at_10": metrics.mean(ndcg_values),
            "recall_at_10": metrics.mean(per_user[f"{model_name}::recall"]),
            "mrr_at_10": metrics.mean(per_user[f"{model_name}::mrr"]),
            "hit_rate_at_10": metrics.mean(per_user[f"{model_name}::hit"]),
            "catalog_coverage_at_10": len(coverage_union[model_name]) / n_items,
            "long_tail_exposure_at_10": metrics.long_tail_exposure(
                recommended_slates[model_name], long_tail_items
            ),
            "mean_recommended_popularity_percentile": metrics.mean(
                popularity_percentiles[model_name]
            ),
            "intra_list_diversity": metrics.mean(diversity_values[model_name]),
        }
    for model_name in ("cs_engine_default", "cs_engine_relevance"):
        model_summary[model_name] = {
            "evaluation": "shared_sampled_candidates",
            "candidate_policy": "all ground-truth positives + 99 sampled negatives per user",
            "users_evaluated": len(sampled_ndcg_by_model[model_name]),
            "ndcg_at_10_sampled": metrics.mean(sampled_ndcg_by_model[model_name]),
            "ndcg_at_10": metrics.mean(per_user[f"{model_name}::ndcg"]),
            "recall_at_10": metrics.mean(per_user[f"{model_name}::recall"]),
            "mrr_at_10": metrics.mean(per_user[f"{model_name}::mrr"]),
            "hit_rate_at_10": metrics.mean(per_user[f"{model_name}::hit"]),
            "candidate_auc": metrics.mean(per_user[f"{model_name}::auc"]),
            "catalog_coverage_at_10": len(coverage_union[model_name]) / n_items,
            "mean_recommended_popularity_percentile": metrics.mean(
                popularity_percentiles[model_name]
            ),
        }
    sampled_baselines = {
        name: metrics.mean(values)
        for name, values in sampled_ndcg_by_model.items()
        if name != "cs_engine_default" and name != "cs_engine_relevance"
    }
    for name in ("cs_engine_default", "cs_engine_relevance"):
        model_summary[name]["sampled_baseline_ndcg_at_10"] = sampled_baselines

    # Paired comparisons against popularity (full catalog) and sampled baselines.
    comparisons: dict[str, Any] = {}
    for model_name in full_models:
        if model_name == "popularity":
            continue
        comparisons[f"{model_name}_vs_popularity_full"] = metrics_comparison(
            per_user[f"{model_name}::ndcg"], per_user["popularity::ndcg"], seed
        )
    comparisons["item_knn_vs_bpr_mf_full"] = metrics_comparison(
        per_user["item_knn::ndcg"], per_user["bpr_mf::ndcg"], seed
    )
    comparisons["cs_engine_relevance_vs_cs_engine_default_sampled"] = metrics_comparison(
        per_user["cs_engine_relevance::ndcg"], per_user["cs_engine_default::ndcg"], seed
    )
    # Best sampled baseline vs engine relevance on sampled candidates.
    best_sampled = max(sampled_baselines, key=sampled_baselines.get)
    comparisons["cs_engine_relevance_vs_best_sampled_baseline"] = metrics_comparison(
        per_user["cs_engine_relevance::ndcg"],
        sampled_ndcg_by_model[best_sampled],
        seed,
    )
    comparisons["cs_engine_relevance_vs_best_sampled_baseline"]["baseline"] = best_sampled

    # Store per-user metric arrays for audit.
    arrays_path = ROOT / "research" / "experiments" / "_per_user" / f"lastfm_{stage}_{seed}.npz"
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrays_path,
        users=np.asarray(users, dtype=np.int64),
        **{
            key: np.asarray(value, dtype=np.float32)
            for key, value in per_user.items()
            if key.endswith("::ndcg")
        },
    )

    return {
        "seed": seed,
        "stage": stage,
        "protocol_id": PROTOCOL_ID,
        "users_evaluated": len(users),
        "n_items": n_items,
        "split_sha256": split["split_sha"],
        "n_train_events": int(len(fit_users)),
        "models": model_summary,
        "per_model_user_ndcg": {
            name: [float(v) for v in values] for name, values in per_user.items() if name.endswith("::ndcg")
        },
        "comparisons": comparisons,
        "leakage_checks": {
            "history_truth_item_overlap": int(leakage),
            "truth_items_outside_catalog": int(truth_not_in_catalog),
            "temporal_split": False,
            "split_note": "user_artists.dat has no timestamps; grouped random per-user split",
        },
        "runtime_s": round(time.time() - started, 1),
    }


def metrics_comparison(candidate: list[float], baseline: list[float], seed: int) -> dict[str, Any]:
    diffs = [float(c) - float(b) for c, b in zip(candidate, baseline, strict=True)]
    result = stats.cluster_bootstrap_paired(
        diffs, None, n_resamples=2000, seed=20261224 + seed, confidence=0.95
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    args = parser.parse_args()
    stage_name = "final_test" if args.stage == "final" else "validation"
    started = time.time()
    meta = json.loads(META.read_text())
    # Build splits and reserve the final-test key BEFORE any model scoring.
    splits = {seed: _build_split(seed) for seed in SEEDS}
    combined_split_sha = lock.canonical_sha256(
        {str(seed): splits[seed]["split_sha"] for seed in SEEDS}
    )
    dataset_sha = lock.sha256_file(PROCESSED)
    key = lock.EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=dataset_sha,
        protocol_id=PROTOCOL_ID,
        split_sha256=combined_split_sha,
        benchmark_family=FAMILY,
    )
    experiment_id = f"lastfm2k-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "file": str(PROCESSED.relative_to(ROOT)),
            "sha256": dataset_sha,
            "raw_sha256": meta["raw_sha256"],
            "license": "HetRec 2011 / GroupLens research terms; non-commercial",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "k": K,
            "min_interactions": MIN_INTERACTIONS,
            "candidate_policy": "full catalog for vectorized models; shared sampled subset for engine rankers",
            "n_negatives_sampled": N_NEGATIVES,
            "seeds": list(SEEDS),
        },
        split={"combined_sha256": combined_split_sha, "seeds": {str(seed): splits[seed]["split_sha"] for seed in SEEDS}},
        config={
            "bpr_mf": {"dim": 64, "steps": 2500, "batch_size": 2048, "negatives": 4, "lr": 0.004},
            "item_knn": {"similarity": "cosine", "binary": True},
            "two_tower": {"emb_dim": 32, "epochs": 4, "batch_size": 512, "negatives": 4, "lr": 0.05, "logq_alpha": 0.5},
            "cs_engine": {"k": K, "retrieval_k": 50, "profile_half_life_s": 180 * 86400},
        },
        seeds=SEEDS,
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={
            "run": f".venv/bin/python research/benchmarks/run_lastfm.py --stage {args.stage}",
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
        print(f"[lastfm] seed {seed} stage {stage_name}", flush=True)
        seed_results.append(_run_seed(seed, stage_name, splits[seed]))
    aggregate: dict[str, Any] = {}
    model_names = list(seed_results[0]["models"].keys())
    for model_name in model_names:
        values_by_seed = {
            str(res["seed"]): res["per_model_user_ndcg"][model_name]
            if model_name in res["per_model_user_ndcg"]
            else [res["models"][model_name].get("ndcg_at_10", 0.0)]
            for res in seed_results
        }
        # For full-catalog models per-user arrays exist; for engine sampled
        # models they also exist. Keys always present for both.
        hierarchical = stats.hierarchical_seed_bootstrap(
            {int(k): v for k, v in values_by_seed.items()}, n_resamples=1500, seed=20261224
        )
        aggregate[model_name] = {
            "evaluation": seed_results[0]["models"][model_name]["evaluation"],
            "ndcg_at_10_mean_seeds": float(
                np.mean([res["models"][model_name]["ndcg_at_10"] for res in seed_results])
            ),
            "seed_results": {
                str(res["seed"]): res["models"][model_name] for res in seed_results
            },
            "hierarchical_seed_bootstrap_ndcg": hierarchical,
        }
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
            "timestamp_quality": meta["timestamp_quality"],
        },
        "aggregate": aggregate,
        "seed_results": [
            {key_: value for key_, value in res.items() if key_ != "per_model_user_ndcg"}
            for res in seed_results
        ],
        "total_leakage_overlap": sum(
            res["leakage_checks"]["history_truth_item_overlap"] for res in seed_results
        ),
        "limitations": [
            "No timestamps in user_artists.dat; split is grouped random per-user, not temporal.",
            "Listening counts are implicit positive feedback; no exposures or negatives were observed.",
            "CausalStream engine rankers are scored on a shared sampled candidate subset (all test positives + 99 negatives) because full-catalog pure-Python scoring exceeds the local time budget.",
            "Three seeds isolate split/model randomness only; seed-level inference with 3 seeds is exploratory.",
            "Published baselines from the HetRec 2011 papers use different splits and metrics; values here are not directly comparable to those papers.",
            "License: HetRec 2011 dataset usage terms apply; research use only, not for commercial claims without permission.",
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
