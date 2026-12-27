#!/usr/bin/env python3
"""Diagnose the CausalStream full recommendation pipeline without touching final tests.

Runs on the *validation* temporal band only, with the same point-in-time catalog,
history, and truth definitions as the corresponding real-data runner. It reports
where held-out truth items are lost: retrieval source, candidate-pool truncation,
ranking within the retrieved pool, repetition filtering, and an oracle ceiling.
It also measures a leakage-free collaborative fold-in retriever (BPR item factors
averaged from the user's visible history) to separate retrieval from ranking.

Usage:
    .venv/bin/python research/benchmarks/diagnose_full_pipeline.py --dataset movielens --users 50
    .venv/bin/python research/benchmarks/diagnose_full_pipeline.py --dataset kuairec --users 50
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

from csbench import engine_bridge, metrics  # noqa: E402
from csbench.models import BPRMF  # noqa: E402


def _load_movielens() -> dict[str, Any]:
    import run_movielens as runner

    split = runner._prepare_split()
    stage = runner._cohort_stage_data(split, "validation")
    fit_mask = stage["fit_mask"]
    fit_events = split["user_idx"][fit_mask], split["item_idx"][fit_mask]
    rows = {
        "n_users": split["n_users"],
        "n_items": split["n_items"],
        "cohort": split["cohort"],
        "history": {
            int(u): (stage["history"][int(u)][0], stage["history"][int(u)][1])
            for u in split["cohort"]
        },
        "truth": {int(u): stage["truth"][int(u)] for u in split["cohort"]},
        "cutoffs": {int(u): float(stage["cutoffs"][int(u)]) for u in split["cohort"]},
        "fit_users": fit_events[0].astype(np.int64),
        "fit_items": fit_events[1].astype(np.int64),
        "fit_ts": split["ts"][fit_mask].astype(np.float64),
        "fit_ratings": split["rating"][fit_mask],
        "global_cutoff": float(split["ts"][fit_mask].max()),
        "content_path": runner.CONTENT,
        "content_key": "item_genres",
        "half_life_s": 180.0 * 86400.0,
        "bpr": {
            "dim": 32,
            "steps": 300,
            "batch_size": 4096,
            "negatives": 2,
            "lr": 0.004,
            "reg": 1e-6,
        },
    }
    return rows


def _load_kuairec() -> dict[str, Any]:
    import run_kuairec as runner

    split = runner._prepare_split()
    fit_mask = split["fit_mask"]
    user_idx = split["user_idx"][fit_mask]
    item_idx = split["item_idx"][fit_mask]
    timestamps = split["ts"][fit_mask]
    order = np.lexsort((timestamps, item_idx, user_idx))
    u_s, i_s, t_s = user_idx[order], item_idx[order], timestamps[order]
    keep = np.ones(len(u_s), dtype=bool)
    keep[:-1] = (u_s[:-1] != u_s[1:]) | (i_s[:-1] != i_s[1:])
    split_cut = split["cut1"]
    return {
        "n_users": split["n_users"],
        "n_items": split["n_items"],
        "cohort": split["cohort"],
        "history": {int(u): split["history"][int(u)] for u in split["cohort"]},
        "truth": {int(u): split["truth"]["validation"][int(u)] for u in split["cohort"]},
        "cutoffs": {
            int(u): float(
                min(float(split["history"][int(u)][1][-1]) + 1.0, split_cut)
                if len(split["history"][int(u)][1])
                else split_cut
            )
            for u in split["cohort"]
        },
        "fit_users": u_s[keep].astype(np.int64),
        "fit_items": i_s[keep].astype(np.int64),
        "fit_ts": t_s[keep].astype(np.float64),
        "fit_ratings": None,
        "global_cutoff": float(split_cut),
        "content_path": runner.CONTENT,
        "content_key": "item_categories",
        "half_life_s": 30.0 * 86400.0,
        "bpr": {
            "dim": 32,
            "steps": 250,
            "batch_size": 4096,
            "negatives": 2,
            "lr": 0.004,
            "reg": 1e-6,
        },
    }


def _bpr_foldin_scores(
    bpr: BPRMF, history_items: np.ndarray, history_ts: np.ndarray, cutoff: float, half_life_s: float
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


def _ndcg(top: list[int], truth_set: set[int], truth_size: int, k: int) -> float:
    labels = [1.0 if item in truth_set else 0.0 for item in top[:k]]
    return float(metrics.ndcg_at_k_from_truth(labels, [1.0] * truth_size, k))


def _oracle_ndcg(pool: list[int], truth_set: set[int], truth_size: int, k: int) -> float:
    hits = [item for item in pool if item in truth_set]
    hits.sort()
    return _ndcg(hits + [item for item in pool if item not in truth_set], truth_set, truth_size, k)


def run(dataset: str, users: int, seed: int, output: Path | None) -> dict[str, Any]:
    started = time.time()
    data = _load_movielens() if dataset == "movielens" else _load_kuairec()
    print(f"[diag {dataset}] split loaded in {time.time() - started:.1f}s", flush=True)
    bpr = BPRMF.fit(
        data["n_users"],
        data["n_items"],
        data["fit_users"],
        data["fit_items"],
        seed=seed,
        **data["bpr"],
    )
    print(f"[diag {dataset}] BPR fitted in {time.time() - started:.1f}s", flush=True)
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
        version=f"diagnose-{dataset}-training-v1",
    )
    print(
        f"[diag {dataset}] retrieval index built in {time.time() - started:.1f}s: "
        f"item_edges={len(retrieval_index.item_indices)} "
        f"transition_edges={len(retrieval_index.transition_indices)}",
        flush=True,
    )
    k = 10
    retrieval_k = 50
    engine, config = engine_bridge.make_engine(
        catalog,
        k=k,
        retrieval_k=retrieval_k,
        profile_half_life_s=data["half_life_s"],
        retrieval_index=retrieval_index,
    )
    print(f"[diag {dataset}] engine built in {time.time() - started:.1f}s", flush=True)
    cohort = data["cohort"][:users].tolist()
    metrics_by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    funnel_sums: dict[str, float] = defaultdict(float)
    source_candidate_hits: dict[str, list[float]] = defaultdict(list)
    source_generated_sizes: dict[str, list[int]] = defaultdict(list)
    per_user_rows: list[dict[str, Any]] = []
    all_items = np.arange(data["n_items"], dtype=np.int64)
    for idx, u in enumerate(cohort):
        h_items, h_ts = data["history"][u]
        truth = data["truth"][u]
        truth_set = {int(x) for x in truth.tolist()}
        truth_size = len(truth_set)
        cutoff = data["cutoffs"][u]
        events = engine_bridge.coerce_events(
            user_indices=np.full(len(h_items), u, dtype=np.int64),
            item_indices=h_items,
            timestamps=h_ts.astype(np.float64),
            prefix=f"diag-{dataset}-{u}",
            event_type="view",
        )
        generated = engine.generate_candidates(
            f"u{u}",
            events,
            as_of_ts=cutoff,
            knowledge_ts=cutoff,
            config=config,
        )
        result = engine.recommend(
            f"u{u}", events, as_of_ts=cutoff, knowledge_ts=cutoff, config=config
        )
        pool = [int(x) for x in result.retrieval_pool]
        seen = {int(x) for x in h_items.tolist()}
        repeat_count = sum(1 for item in [int(i.item_id) for i in result.items] if item in seen)
        retrieval_hits = sum(1 for item in pool if item in truth_set)
        source_recall: dict[str, float] = {}
        for source, count in generated.source_counts.items():
            source_ids = {cand.item_id for cand in generated.candidates if cand.source == source}
            hits = len(source_ids & truth_set)
            source_recall[source] = hits / truth_size
            source_candidate_hits[source].append(hits / truth_size)
            source_generated_sizes[source].append(int(count))
        # BPR fold-in retrieval over the full catalog, excluding consumed items.
        bpr_scores = _bpr_foldin_scores(
            bpr, h_items, h_ts.astype(np.float64), cutoff, data["half_life_s"]
        )
        mask = np.ones(data["n_items"], dtype=bool)
        if seen:
            mask[list(seen)] = False
        bpr_scores = np.where(mask, bpr_scores, -np.inf)
        order = np.lexsort((all_items, -bpr_scores))
        bpr_top50 = [int(x) for x in order[:retrieval_k]]
        bpr_top10 = bpr_top50[:k]
        # Rank the existing engine retrieval pool by the collaborative fold-in score.
        pool_scores = np.array([bpr_scores[item] for item in pool], dtype=np.float64)
        pool_order = np.lexsort((np.array(pool, dtype=np.int64), -pool_scores))
        blended_top10 = [pool[i] for i in pool_order[:k]]
        hybrid_pool = list(dict.fromkeys(pool + bpr_top50))
        hybrid_scores = np.array([bpr_scores[item] for item in hybrid_pool], dtype=np.float64)
        hybrid_order = np.lexsort((np.array(hybrid_pool, dtype=np.int64), -hybrid_scores))
        hybrid_top10 = [hybrid_pool[i] for i in hybrid_order[:k]]

        def add(
            method: str,
            ranked: list[int],
            retrieval: list[int] | None = None,
            labels: set[int] = truth_set,
            truth_count: int = truth_size,
        ) -> None:
            metrics_by_method[method]["ndcg@10"].append(_ndcg(ranked, labels, truth_count, k))
            if retrieval is not None:
                metrics_by_method[method]["recall@50"].append(
                    sum(1 for item in retrieval[:retrieval_k] if item in labels) / truth_count
                )

        add("engine_full_pipeline", [int(i.item_id) for i in result.items], pool)
        oracle_ranked = [item for item in pool if item in truth_set] + [
            item for item in pool if item not in truth_set
        ]
        add("engine_candidates_oracle_rank", oracle_ranked, pool)
        add("engine_pool_bpr_rerank", blended_top10, pool)
        add("bpr_foldin_full_catalog", bpr_top10, bpr_top50)
        add("hybrid_pool_bpr_rerank", hybrid_top10, hybrid_pool)
        metrics_by_method["engine_full_pipeline"]["oracle_ndcg@10_pool"].append(
            _oracle_ndcg(pool, truth_set, truth_size, k)
        )
        metrics_by_method["engine_full_pipeline"]["repetition_violations"].append(
            float(repeat_count)
        )
        for key, value in result.funnel.items():
            funnel_sums[str(key)] += float(value)
        for key, value in generated.source_counts.items():
            funnel_sums[f"source_count_{key}"] += float(value)
        per_user_rows.append(
            {
                "user": int(u),
                "truth_items": truth_size,
                "history_items": len(h_items),
                "pool_size": len(pool),
                "retrieval_hits_at_50": int(retrieval_hits),
                "pool_recall": retrieval_hits / truth_size,
                "source_recall": source_recall,
                "repeat_count": repeat_count,
                "pipeline_ndcg": _ndcg(
                    [int(i.item_id) for i in result.items], truth_set, truth_size, k
                ),
                "bpr_foldin_ndcg": _ndcg(bpr_top10, truth_set, truth_size, k),
                "bpr_foldin_recall50": sum(1 for item in bpr_top50 if item in truth_set)
                / truth_size,
                "sources": dict(result.source_contributions[0].items())
                if result.source_contributions
                else {},
            }
        )
        if (idx + 1) % 10 == 0:
            print(f"[diag {dataset}] {idx + 1}/{len(cohort)} users diagnosed", flush=True)
    summary = {
        "dataset": dataset,
        "stage": "validation_only_not_final_test",
        "users": len(cohort),
        "seed": seed,
        "truth_items_mean": float(np.mean([row["truth_items"] for row in per_user_rows])),
        "history_items_mean": float(np.mean([row["history_items"] for row in per_user_rows])),
        "retrieval_recall_at_50_by_source": {
            source: float(np.mean(values)) for source, values in source_candidate_hits.items()
        },
        "source_generated_mean": {
            source: float(np.mean(values)) for source, values in source_generated_sizes.items()
        },
        "methods": {
            method: {key: float(np.mean(values)) for key, values in values_map.items()}
            for method, values_map in metrics_by_method.items()
        },
        "funnel_avg": {
            key: value / max(1, len(cohort)) for key, value in sorted(funnel_sums.items())
        },
        "users_with_any_truth_in_pool": int(
            sum(1 for row in per_user_rows if row["retrieval_hits_at_50"] > 0)
        ),
        "per_user": per_user_rows,
        "runtime_s": round(time.time() - started, 1),
        "notes": [
            "Runs strictly on validation-band truth; never reads or writes final-test artifacts.",
            "BPR fold-in uses only the fitted training-stage item factors and visible history; no held-out data.",
            "Engine uses a retrieval index built only from training interactions (time-aware popularity, sequential transitions, symmetric co-visitation), homepage template collaborative weight and suppress_consumed repetition policy.",
            "Oracle rank sorts retrieved truth ahead of non-truth inside the existing pool to bound ranking loss.",
        ],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"[diag {dataset}] wrote {output}", flush=True)
    print(
        json.dumps({k: v for k, v in summary.items() if k not in {"per_user", "notes"}}, indent=2),
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["movielens", "kuairec"], required=True)
    parser.add_argument("--users", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run(args.dataset, args.users, args.seed, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
