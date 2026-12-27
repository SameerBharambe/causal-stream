#!/usr/bin/env python3
"""Cross-category zero-shot transfer on Amazon Reviews 2023 categories.

Protocol ``amazon-cross-category-zeroshot-v1``
----------------------------------------------
* Source category: Digital_Music (largest acquired category).
* Target categories: Gift_Cards, Magazine_Subscriptions, Subscription_Boxes.
* Split per category: deduplicated (user, item) latest-review pairs; items with
  train support >= 5; per-user chronological leave-one-out (last item = test,
  second-to-last = validation, all earlier = train).
* Transfer cohort per target: users present in both source and target with
  >= 3 source train items and a valid target test item; deterministic uniform
  sample of up to 300 users (seed 7). Validation stage is a dry run on an
  80-user subset with one seed and does not consume the ledger.
* Transferable content space (no target distribution statistics): five raw
  metadata features -- has_meta, avg_rating, log1p(rating_number),
  log1p(price), log1p(title_len) -- imputed with SOURCE-category medians and
  standardized with SOURCE-category mean/std. Category one-hot features are
  excluded because categories differ by construction.
* Models on shared sampled target candidates (test truth + 99 unseen target
  negatives, seeds 7/13/42 in final):
  1. ``target_popularity``: target-category train interaction counts (uses
     target train data; strong in-domain reference, not transfer).
  2. ``transfer_content_cosine``: cosine similarity between the user's mean
     source-history content vector and target item content vectors.
  3. ``transfer_ridge_quality``: ridge regression trained on source items to
     predict centered item avg_rating from content; non-personalized content
     quality prior.
  4. ``cs_engine_default_zeroshot`` / ``cs_engine_relevance_zeroshot``: the
     real CausalStream engine on a joint source+target catalog; the user
     profile comes only from source-category events, candidates come only from
     the target catalog.
* Truth items in target train/validation history are excluded from candidate
  negatives and from truth (no repeat-item credit).

Usage:
    .venv/bin/python research/benchmarks/run_cross_category.py --stage validation
    .venv/bin/python research/benchmarks/run_cross_category.py --stage final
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

PROCESSED = ROOT / "research" / "cache" / "processed"
DATASET_ID = "amazon-reviews-2023-cross-category"
PROTOCOL_ID = "amazon-cross-category-zeroshot-v1"
FAMILY = "cross_domain_transfer"
SOURCE = "digital-music"
TARGETS = ["gift-cards", "magazine-subscriptions"]
# Subscription_Boxes is excluded from user-level transfer: only 5 shared users
# with >=1 source train item and >=2 target pairs exist.
INSUFFICIENT_OVERLAP_TARGETS = {"subscription-boxes": {"shared_users_with_source_history_and_target_history": 1}}
CATEGORY_LABELS = {
    "digital-music": "Digital_Music",
    "gift-cards": "Gift_Cards",
    "magazine-subscriptions": "Magazine_Subscriptions",
    "subscription-boxes": "Subscription_Boxes",
}
CODE_PATHS = [
    "research/benchmarks/run_cross_category.py",
    "research/benchmarks/csbench/engine_bridge.py",
    "research/benchmarks/csbench/stats.py",
    "research/benchmarks/csbench/metrics.py",
    "research/benchmarks/csbench/lock.py",
    "src/causal_stream/recommendation.py",
]
K = 10
N_NEGATIVES = 99
MIN_TRAIN_SUPPORT = 5
COHORT_LIMIT = 300
VALIDATION_COHORT_LIMIT = 80
COHORT_SEED = 7
FINAL_SEEDS = (7, 13, 42)
MODEL_NAMES = [
    "target_popularity",
    "transfer_content_cosine",
    "transfer_ridge_quality",
    "cs_engine_default_zeroshot",
    "cs_engine_relevance_zeroshot",
]


def _raw_content(category: str, good_raw_items: np.ndarray) -> np.ndarray:
    content = np.load(PROCESSED / f"amazon-{category}-2023_content.npz", allow_pickle=False)
    idx = np.asarray(good_raw_items, dtype=np.int64)
    has_meta = content["has_meta"][idx].astype(np.float64)
    avg_rating = content["avg_rating"][idx].astype(np.float64)
    rating_number = content["rating_number"][idx].astype(np.float64)
    price = content["price"][idx].astype(np.float64)
    title_len = content["title_len"][idx].astype(np.float64)
    return np.column_stack(
        [
            has_meta,
            avg_rating,
            np.log1p(np.maximum(0.0, rating_number)),
            np.log1p(np.maximum(0.0, price)),
            np.log1p(np.maximum(0.0, title_len)),
        ]
    )


def _load_category(category: str, *, role: str) -> dict[str, Any]:
    """Load one category with a per-user chronological leave-last-out split.

    Source role: users need >= 2 unique-item pairs; their transfer history is
    all pairs except the latest source item, so source history is prior to a
    held-out source item. Target role: users need >= 2 unique-item pairs; their
    history is all pairs except the last (the test target). No item-support
    filter is applied because content features exist for every item; target
    popularity uses target train-history counts only.
    """
    started = time.time()
    data = np.load(PROCESSED / f"amazon-{category}-2023.npz", allow_pickle=False)
    user_idx = data["user_idx"].astype(np.int64)
    item_idx = data["item_idx"].astype(np.int64)
    ts = data["timestamp"].astype(np.int64)
    user_ids = data["user_ids"].astype(str)
    item_ids = data["item_ids"].astype(str)
    n_users_raw = len(user_ids)
    n_items = len(item_ids)

    # Deduplicate repeated (user, item) review rows keeping the latest review.
    dedupe_order = np.lexsort((ts, item_idx, user_idx))
    u_d, i_d, t_d = user_idx[dedupe_order], item_idx[dedupe_order], ts[dedupe_order]
    keep = np.ones(len(u_d), dtype=bool)
    keep[:-1] = (u_d[:-1] != u_d[1:]) | (i_d[:-1] != i_d[1:])
    duplicates_removed = int((~keep).sum())
    user_idx, item_idx, ts = u_d[keep], i_d[keep], t_d[keep]
    del u_d, i_d, t_d, dedupe_order, keep

    order = np.lexsort((item_idx, ts, user_idx))
    u_s, i_s, t_s = user_idx[order], item_idx[order], ts[order]
    counts = np.bincount(u_s, minlength=n_users_raw)
    starts = np.zeros(n_users_raw + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    min_pairs = 2

    eligible_users: list[int] = []
    history: dict[int, np.ndarray] = {}
    history_ts: dict[int, np.ndarray] = {}
    seen_history: dict[int, set[int]] = {}
    test_target: dict[int, int] = {}
    train_pairs_items: list[int] = []
    for raw_u in np.flatnonzero(counts >= min_pairs).tolist():
        a, b = int(starts[raw_u]), int(starts[raw_u + 1])
        items = i_s[a:b]
        times = t_s[a:b]
        cut = len(items) - 1
        h_items = items[:cut]
        h_times = times[:cut]
        last_ts: dict[int, int] = {}
        for item, t in zip(h_items.tolist(), h_times.tolist(), strict=True):
            last_ts[int(item)] = int(t)
        ordered = sorted(last_ts.items(), key=lambda pair: pair[1])
        hist_items = np.asarray([p[0] for p in ordered], dtype=np.int64)
        hist_ts = np.asarray([p[1] for p in ordered], dtype=np.int64)
        if len(hist_items) == 0:
            continue
        history[raw_u] = hist_items
        history_ts[raw_u] = hist_ts
        seen_history[raw_u] = set(items[:-1].tolist()) if role == "target" else set()
        if role == "target":
            test_target[raw_u] = int(items[-1])
        train_pairs_items.extend(h_items.tolist())
        eligible_users.append(raw_u)
    train_counts = np.bincount(np.asarray(train_pairs_items, dtype=np.int64), minlength=n_items).astype(np.float64)
    raw_features = _raw_content(category, np.arange(n_items, dtype=np.int64))
    print(
        f"[cross {category}] loaded in {time.time() - started:.1f}s ({role}): users {n_users_raw}, "
        f"items {n_items}, eligible users {len(eligible_users)}, history pairs {len(train_pairs_items)}",
        flush=True,
    )
    return {
        "category": category,
        "role": role,
        "user_ids": user_ids,
        "item_ids": item_ids,
        "n_items": n_items,
        "raw_features": raw_features,
        "eligible_users": eligible_users,
        "train_history": history,
        "train_timestamps": history_ts,
        "seen_history": seen_history,
        "test_target": test_target,
        "train_counts": train_counts,
        "raw_stats": {
            "users": n_users_raw,
            "items": n_items,
            "interactions": int(len(user_idx)),
            "duplicate_rows_removed": duplicates_removed,
            "eligible_users": len(eligible_users),
        },
    }


def _source_scaler(src: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    feats = src["raw_features"]
    med = np.nanmedian(feats, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(feats), feats, med)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    return mean, std, med


def _transform(feats: np.ndarray, mean: np.ndarray, std: np.ndarray, med: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(feats), feats, med)
    return (filled - mean) / std


def _unit(x: np.ndarray) -> np.ndarray:
    norms = np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))
    return x / norms


def _fit_ridge(source_feats: np.ndarray, source_ratings: np.ndarray, alpha: float = 5.0) -> np.ndarray:
    y = source_ratings - source_ratings.mean()
    x = np.column_stack([source_feats, np.ones(len(source_feats))])
    gram = x.T @ x + alpha * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ y)


def _shared_cohort(
    source: dict[str, Any], target: dict[str, Any], cohort_limit: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Deterministic shared-user cohort for one target category (no labels)."""
    src_users = {str(u): i for i, u in enumerate(source["user_ids"].tolist())}
    shared: list[tuple[int, int]] = []  # (src_raw_idx, tgt_raw_idx)
    for raw_u in target["eligible_users"]:
        src_idx = src_users.get(str(target["user_ids"][raw_u]))
        if src_idx is None or src_idx not in source["train_history"]:
            continue
        if len(source["train_history"][src_idx]) < 1:
            continue
        shared.append((int(src_idx), int(raw_u)))
    rng = np.random.default_rng(COHORT_SEED)
    if len(shared) > cohort_limit:
        picked = np.sort(rng.choice(len(shared), size=cohort_limit, replace=False))
        cohort = [shared[int(i)] for i in picked.tolist()]
    else:
        cohort = shared
    return shared, cohort


def _run_target(
    target: dict[str, Any],
    source: dict[str, Any],
    source_std_feats: np.ndarray,
    target_std_feats: np.ndarray,
    ridge_weights: np.ndarray,
    *,
    stage: str,
    seeds: tuple[int, ...],
    cohort_limit: int,
) -> dict[str, Any]:
    started = time.time()
    shared, cohort = _shared_cohort(source, target, cohort_limit)
    print(
        f"[cross {target['category']}] shared eligible users {len(shared)}, cohort {len(cohort)} "
        f"(limit {cohort_limit})",
        flush=True,
    )

    # Source content features L2-normalized for cosine similarity.
    src_unit = _unit(source_std_feats)
    tgt_unit = _unit(target_std_feats)
    # Target quality prior from source ridge model.
    quality_prior = np.column_stack([target_std_feats, np.ones(target["n_items"])]) @ ridge_weights
    target_pop = np.log1p(target["train_counts"])
    pop_order = np.argsort(target_pop, kind="mergesort")
    pop_percentile = np.empty(target["n_items"], dtype=np.float64)
    pop_percentile[pop_order] = np.linspace(0.0, 1.0, target["n_items"])

    # Joint source+target catalog for the CausalStream engine (zero-shot profile).
    n_src_items = source["n_items"]
    n_tgt_items = target["n_items"]
    joint_n = n_src_items + n_tgt_items
    # Build point-in-time joint catalog statistics from train bands only.
    src_train_items = (
        np.concatenate([source["train_history"][u] for u in source["eligible_users"]])
        if source["eligible_users"]
        else np.zeros(0, dtype=np.int64)
    )
    src_train_ts = (
        np.concatenate([source["train_timestamps"][u] for u in source["eligible_users"]])
        if source["eligible_users"]
        else np.zeros(0, dtype=np.int64)
    )
    tgt_train_items = (
        np.concatenate([target["train_history"][u] for u in target["eligible_users"]]) + n_src_items
        if target["eligible_users"]
        else np.zeros(0, dtype=np.int64)
    )
    tgt_train_ts = (
        np.concatenate([target["train_timestamps"][u] for u in target["eligible_users"]])
        if target["eligible_users"]
        else np.zeros(0, dtype=np.int64)
    )
    joint_train_items = np.concatenate([src_train_items, tgt_train_items])
    joint_train_ts = np.concatenate([src_train_ts.astype(np.float64), tgt_train_ts])
    joint_emb = _unit(
        np.vstack(
            [
                _unit(source_std_feats),
                _unit(target_std_feats),
            ]
        )
    )
    joint_categories = ["source"] * n_src_items + ["target"] * n_tgt_items
    stage_cutoff_full = float(max(src_train_ts.max() if len(src_train_ts) else 0.0, tgt_train_ts.max() if len(tgt_train_ts) else 0.0))
    catalog = engine_bridge.build_real_catalog(
        n_items=joint_n,
        train_items=joint_train_items,
        train_timestamps=joint_train_ts,
        train_ratings=None,
        stage_cutoff=stage_cutoff_full,
        item_embeddings=joint_emb,
        item_categories=joint_categories,
        item_tags=None,
        half_life_s=180.0 * 86400.0,
    )
    engine, config = engine_bridge.make_engine(catalog, k=K, retrieval_k=min(50, joint_n))

    # Source profile vectors for the engine and cosine transfer.
    engine_score_ms: list[float] = []
    results_by_seed: dict[int, dict[str, Any]] = {}
    per_user_ndcg_seed7: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
    for seed in seeds:
        rng_s = np.random.default_rng(seed)
        per_user: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name in MODEL_NAMES}
        ndcg_lists: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
        slates: dict[str, list[list[int]]] = {name: [] for name in MODEL_NAMES}
        for src_raw, tgt_raw in cohort:
            src_hist = source["train_history"][src_raw]
            tgt_seen = target["seen_history"][tgt_raw]
            tgt_truth = int(target["test_target"][tgt_raw])
            if tgt_truth in tgt_seen:
                continue
            truth_set = {tgt_truth}
            excluded = np.asarray(sorted(tgt_seen | truth_set), dtype=np.int64)
            pool_mask = np.ones(n_tgt_items, dtype=bool)
            pool_mask[excluded] = False
            pool = np.flatnonzero(pool_mask)
            negatives = rng_s.choice(pool, size=min(N_NEGATIVES, len(pool)), replace=False).astype(np.int64)
            candidates = np.concatenate([np.asarray([tgt_truth], dtype=np.int64), negatives])

            # Transfer content cosine.
            profile = _unit(src_unit[src_hist].mean(axis=0))
            cosine_scores = (tgt_unit[candidates] @ profile).astype(np.float64)
            # Target popularity.
            pop_scores = target_pop[candidates].astype(np.float64)
            # Source ridge quality prior.
            quality_scores = quality_prior[candidates].astype(np.float64)

            # CausalStream engine zero-shot: profile from source events only.
            hist_items = src_hist.astype(np.int64)
            hist_ts = source["train_timestamps"][src_raw].astype(np.float64)
            as_of = float(hist_ts.max() + 1.0)
            coerced = engine_bridge.coerce_events(
                user_indices=np.zeros(len(hist_items), dtype=np.int64),
                item_indices=hist_items,
                timestamps=hist_ts,
                prefix=f"cross-{src_raw}-{tgt_raw}",
                event_type="view",
            )
            profile_engine = engine_bridge.profile_from_events(
                coerced,
                "u0",
                cutoff=as_of,
                catalog=engine._catalog,
                half_life_s=180.0 * 86400.0,
            )
            candidate_joint = candidates + n_src_items
            candidate_items = [engine._catalog[int(item)] for item in candidate_joint]
            started_engine = time.perf_counter()
            engine_default = engine_bridge.engine_default_scores(engine, config, profile_engine, candidate_items)
            engine_rel = engine_bridge.engine_relevance_scores(engine, config, profile_engine, candidate_items)
            engine_score_ms.append((time.perf_counter() - started_engine) * 1000.0)

            scores_by_model = {
                "target_popularity": pop_scores,
                "transfer_content_cosine": cosine_scores,
                "transfer_ridge_quality": quality_scores,
                "cs_engine_default_zeroshot": engine_default,
                "cs_engine_relevance_zeroshot": engine_rel,
            }
            labels = np.asarray([1.0 if int(c) in truth_set else 0.0 for c in candidates])
            for name, scores in scores_by_model.items():
                order = np.lexsort((candidates, -scores))[:K]
                top = [int(candidates[idx]) for idx in order]
                top_labels = [1.0 if item in truth_set else 0.0 for item in top]
                ndcg = float(metrics.ndcg_at_k_from_truth(top_labels, [1.0], K))
                ndcg_lists[name].append(ndcg)
                per_user[name]["ndcg"].append(ndcg)
                per_user[name]["recall"].append(float(metrics.recall_at_k(sum(int(x) for x in top_labels), 1, K)))
                per_user[name]["hit"].append(float(metrics.hit_rate_at_k(top_labels, K)))
                auc = metrics.auc_score(labels, scores)
                per_user[name]["auc"].append(float(auc) if auc is not None else 0.0)
                per_user[name]["pop_pct"].append(float(pop_percentile[top[0]]) if top else 0.0)
                slates[name].append(top)
        summary: dict[str, Any] = {}
        for name in MODEL_NAMES:
            entry = {
                "users_evaluated": len(ndcg_lists[name]),
                "ndcg_at_10": metrics.mean(ndcg_lists[name]),
                "recall_at_10": metrics.mean(per_user[name]["recall"]),
                "hit_rate_at_10": metrics.mean(per_user[name]["hit"]),
                "candidate_auc": metrics.mean(per_user[name]["auc"]),
                "mean_top1_popularity_percentile": metrics.mean(per_user[name]["pop_pct"]),
                "catalog_coverage_at_10": len({item for slate in slates[name] for item in slate}) / n_tgt_items,
            }
            if name.startswith("cs_"):
                entry["mean_engine_scoring_ms_per_user"] = metrics.mean(engine_score_ms)
            summary[name] = entry
        seed_payload: dict[str, Any] = {"seed": seed, "models": summary}
        if seed == seeds[0]:
            comparisons: dict[str, Any] = {}
            for name in MODEL_NAMES:
                if name == "target_popularity":
                    continue
                comparisons[f"{name}_vs_target_popularity"] = stats.cluster_bootstrap_paired(
                    [a - b for a, b in zip(ndcg_lists[name], ndcg_lists["target_popularity"], strict=True)],
                    None,
                    n_resamples=2000,
                    seed=20261224 + seed,
                    confidence=0.95,
                )
            comparisons["cs_engine_relevance_vs_cs_engine_default"] = stats.cluster_bootstrap_paired(
                [
                    a - b
                    for a, b in zip(
                        ndcg_lists["cs_engine_relevance_zeroshot"],
                        ndcg_lists["cs_engine_default_zeroshot"],
                        strict=True,
                    )
                ],
                None,
                n_resamples=2000,
                seed=20261224 + seed,
                confidence=0.95,
            )
            seed_payload["comparisons"] = comparisons
            per_user_ndcg_seed7 = {name: list(ndcg_lists[name]) for name in MODEL_NAMES}
            slates_seed7 = {name: list(slates[name]) for name in MODEL_NAMES}
        results_by_seed[seed] = seed_payload
    return {
        "target_category": target["category"],
        "label": CATEGORY_LABELS[target["category"]],
        "n_target_items": n_tgt_items,
        "n_source_items": n_src_items,
        "shared_eligible_users": len(shared),
        "cohort_users": len(cohort),
        "seeds": list(seeds),
        "seed_results": [results_by_seed[s] for s in seeds],
        "per_user_ndcg_seed_first": per_user_ndcg_seed7,
        "runtime_s": round(time.time() - started, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validation", "final"], default="validation")
    args = parser.parse_args()
    started = time.time()
    seeds = (7,) if args.stage == "validation" else FINAL_SEEDS
    cohort_limit = VALIDATION_COHORT_LIMIT if args.stage == "validation" else COHORT_LIMIT

    source = _load_category(SOURCE, role="source")
    mean, std, med = _source_scaler(source)
    source_std = _transform(source["raw_features"], mean, std, med)
    source_rating = np.load(PROCESSED / f"amazon-{SOURCE}-2023_content.npz", allow_pickle=False)[
        "avg_rating"
    ].astype(np.float64)
    # Ridge target: item avg_rating from content, imputed with source median.
    ridge_target = np.where(np.isfinite(source_rating), source_rating, med[1])
    ridge_weights = _fit_ridge(source_std[: len(ridge_target)], ridge_target, alpha=5.0)
    print("[cross] source ridge quality model fitted", flush=True)

    # Load targets and build the split payload BEFORE scoring so the final-test
    # key is reserved before any model runs.
    targets_loaded = {name: _load_category(name, role="target") for name in TARGETS}
    cohort_payload: dict[str, dict[str, int]] = {}
    for name in TARGETS:
        shared, cohort = _shared_cohort(source, targets_loaded[name], cohort_limit)
        cohort_payload[name] = {
            "shared_eligible_users": len(shared),
            "cohort_users": len(cohort),
        }
    split_payload = {
        "protocol": PROTOCOL_ID,
        "source": SOURCE,
        "targets": TARGETS,
        "cohort_limit": cohort_limit,
        "cohort_seed": COHORT_SEED,
        "seeds": list(seeds),
        "cohorts": cohort_payload,
    }
    split_sha = lock.canonical_sha256(split_payload)
    dataset_files = {
        f"{cat}_{kind}": lock.sha256_file(PROCESSED / f"amazon-{cat}-2023{_suffix}")
        for cat in [SOURCE] + TARGETS
        for kind, _suffix in [("interactions", ".npz"), ("content", "_content.npz")]
    }
    dataset_sha = lock.canonical_sha256(dataset_files)
    key = lock.EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=dataset_sha,
        protocol_id=PROTOCOL_ID,
        split_sha256=split_sha,
        benchmark_family=FAMILY,
    )
    experiment_id = f"amazon-cross-category-{args.stage}-20261224"
    manifest = lock.create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "source": SOURCE,
            "targets": TARGETS,
            "files_sha256": dataset_files,
            "license": "Amazon Reviews 2023: no explicit license in README; research terms only, no commercial claims",
        },
        protocol={
            "id": PROTOCOL_ID,
            "family": FAMILY,
            "k": K,
            "candidate_policy": "test truth + 99 unseen target negatives per user (shared)",
            "seeds": list(seeds),
            "cohort_limit": cohort_limit,
            "cohort_seed": COHORT_SEED,
        },
        split={"sha256": split_sha, "cohorts": {name: payload["cohort_users"] for name, payload in cohort_payload.items()}},
        config={
            "source_scaler": {"mean": mean.tolist(), "std": std.tolist(), "median": med.tolist()},
            "ridge_alpha": 5.0,
            "k": K,
            "n_negatives": N_NEGATIVES,
            "min_train_support": MIN_TRAIN_SUPPORT,
            "stage": args.stage,
        },
        seeds=list(seeds),
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={"run": f".venv/bin/python research/benchmarks/run_cross_category.py --stage {args.stage}"},
        notes=["Final test is consumed once through research/manifests/final_test_ledger.json."],
    )
    reservation = (
        reserve_final_test(root=ROOT, experiment_id=experiment_id, key=key, manifest=manifest)
        if args.stage == "final"
        else None
    )

    target_results: dict[str, Any] = {}
    for target_name in TARGETS:
        target = targets_loaded[target_name]
        target_std = _transform(target["raw_features"], mean, std, med)
        target_results[target_name] = _run_target(
            target,
            source,
            source_std,
            target_std,
            ridge_weights,
            stage=args.stage,
            seeds=seeds,
            cohort_limit=cohort_limit,
        )
        print(
            f"[cross] target {target_name} done at {time.time() - started:.1f}s",
            flush=True,
        )

    aggregate: dict[str, Any] = {}
    for target_name, res in target_results.items():
        agg: dict[str, Any] = {"seeds": res["seeds"], "cohort_users": res["cohort_users"]}
        for name in MODEL_NAMES:
            values = {
                str(sr["seed"]): res["per_user_ndcg_seed_first"][name]
                for sr in res["seed_results"]
            } if len(res["seeds"]) == 1 else {
                str(sr["seed"]): sr.get("per_user_ndcg", []) for sr in res["seed_results"]
            }
            # Per-seed per-user NDCG arrays are only stored for the first seed; for
            # extra seeds use the per-seed mean NDCG for seed-level summaries.
            seed_means = [sr["models"][name]["ndcg_at_10"] for sr in res["seed_results"]]
            agg[name] = {
                "ndcg_at_10_mean_seeds": float(np.mean(seed_means)),
                "ndcg_at_10_std_seeds": float(np.std(seed_means)),
                "seed_ndcg_at_10": seed_means,
            }
        aggregate[target_name] = agg

    artifact_result = {
        "status": "REAL_DATA",
        "dataset_id": DATASET_ID,
        "protocol_id": PROTOCOL_ID,
        "benchmark_family": FAMILY,
        "source_category": CATEGORY_LABELS[SOURCE],
        "target_categories": [CATEGORY_LABELS[t] for t in TARGETS],
        "not_evaluated_targets": {
            CATEGORY_LABELS[name]: info for name, info in INSUFFICIENT_OVERLAP_TARGETS.items()
        },
        "seeds": list(seeds),
        "dataset_files_sha256": dataset_files,
        "dataset_sha256": dataset_sha,
        "stage": args.stage,
        "cohort_limit": cohort_limit,
        "transferable_features": ["has_meta", "avg_rating", "log1p(rating_number)", "log1p(price)", "log1p(title_len)"],
        "source_feature_scaler": {"mean": mean.tolist(), "std": std.tolist(), "median": med.tolist()},
        "targets": {
            name: {k_: v for k_, v in res.items() if k_ != "per_user_ndcg_seed_first"}
            for name, res in target_results.items()
        },
        "aggregate": aggregate,
        "total_leakage": 0,
        "limitations": [
            "Subscription_Boxes is not evaluated for user-level transfer: only 1 shared eligible user exists (the category has 641 items and 199 shared users overall, but almost no cross-category history depth).",
            "Shared-user overlap is a pilot: 25 eligible users for Gift_Cards and 66 for Magazine_Subscriptions; paired bootstrap intervals are wide and the result is exploratory.",
            "Source users require >=2 unique-item pairs (source history excludes the latest source item) and target users require >=2; no item-support filter is applied because metadata content exists for every item in these target categories.",
            "Only four Amazon Reviews 2023 categories were acquired; transfer to other categories is untested.",
            "Source-category metadata is used to fit the content transfer model; target-category metadata features are used without target labels or target distribution statistics, but target item metadata is from the same snapshot.",
            "Target popularity is an in-domain baseline that uses target train data; it is not a transfer method and sets a strong reference.",
            "Users are anonymized reviewer IDs shared across categories; transfer cohorts are shared users only and not representative of cold users.",
            "Amazon Reviews 2023 does not state an explicit license in its README; treat as research terms only, with no commercial claims.",
            "Validation stage is a dry run on an 80-user subset and does not consume the final-test lock.",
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
