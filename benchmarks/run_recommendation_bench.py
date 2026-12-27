"""Reproducible synthetic benchmark for the CausalStream recommendation engine.

The script generates a synthetic multi-category interaction dataset with known
latent user preferences, evaluates the engine against popularity and embedding
cosine baselines on a temporal holdout, and measures single-process in-memory
recommendation latency. Results are labelled SYNTHETIC; they show implementation
behavior and invariants, not production or real-world quality.

Usage:
    python benchmarks/run_recommendation_bench.py
    python benchmarks/run_recommendation_bench.py --users 80 --items 150 --seed 7 \\
        --json-out /tmp/recommendation_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_stream.recommendation import (  # noqa: E402
    HardConstraints,
    RecommendationEngine,
    build_experience_config,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "recommendation_bench.json"


def _git_value(args: list[str]) -> str | None:
    """Return git output best-effort for the manifest, or None outside a checkout."""
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001 - manifest provenance is best-effort
        return None


def _synthetic_dataset(
    *, n_users: int, n_items: int, dim: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Generate deterministic catalog items and event histories with latent preferences."""
    rng = np.random.default_rng(seed)
    n_categories = 6
    category_names = [f"cat_{idx}" for idx in range(n_categories)]
    category_centers = rng.normal(0.0, 1.0, size=(n_categories, dim))
    category_centers /= np.maximum(1e-12, np.linalg.norm(category_centers, axis=1, keepdims=True))
    item_categories = np.arange(n_items) % n_categories
    rng.shuffle(item_categories)
    embeddings = category_centers[item_categories] * 0.85 + rng.normal(
        0.0, 0.25, size=(n_items, dim)
    )
    embeddings /= np.maximum(1e-12, np.linalg.norm(embeddings, axis=1, keepdims=True))
    # Zipf-like popularity with deterministic noise.
    ranks = np.arange(1, n_items + 1, dtype=np.float64)
    popularity = 1.0 / np.power(ranks, 0.9)
    rng.shuffle(popularity)
    popularity = popularity / popularity.max() * 100.0
    quality = rng.uniform(0.3, 0.95, size=n_items)
    freshness = rng.uniform(0.2, 1.0, size=n_items)
    ctr_score = np.clip(0.2 + 0.5 * quality + 0.2 * rng.random(n_items), 0.02, 0.95)
    catalog: list[dict[str, Any]] = []
    for item_id in range(n_items):
        catalog.append(
            {
                "item_id": item_id,
                "embedding": [float(x) for x in embeddings[item_id]],
                "category": category_names[int(item_categories[item_id])],
                "seller": f"seller_{item_id % max(1, n_items // 8)}",
                "price": float(round(10.0 + 5.0 * (item_id % 8), 2)),
                "popularity": float(popularity[item_id]),
                "quality": float(quality[item_id]),
                "freshness": float(freshness[item_id]),
                "ctr_score": float(ctr_score[item_id]),
                "tags": [f"tag_{item_id % 5}"],
                "metadata": {"available": True},
            }
        )
    events: list[dict[str, Any]] = []
    as_of_ts = 1_700_000_000.0
    item_ids_by_category: dict[int, list[int]] = {
        cat: [item for item in range(n_items) if int(item_categories[item]) == cat]
        for cat in range(n_categories)
    }
    for user_idx in range(n_users):
        preferred_cat = int(rng.integers(0, n_categories))
        secondary_cat = int((preferred_cat + 1) % n_categories)
        preferred_items = item_ids_by_category[preferred_cat]
        secondary_items = item_ids_by_category[secondary_cat]
        n_positive = int(rng.integers(5, 9))
        seen: set[int] = set()
        base_ts = as_of_ts - 5.0 * 86400.0 + user_idx * 17.0
        for step in range(n_positive):
            pool = preferred_items if rng.random() < 0.75 else secondary_items
            candidates = [item for item in pool if item not in seen]
            if not candidates:
                candidates = [item for item in range(n_items) if item not in seen]
            chosen = int(candidates[int(rng.integers(0, len(candidates)))])
            seen.add(chosen)
            event_ts = base_ts + step * 3600.0
            request_id = f"bench-{user_idx}-{step}"
            events.append(
                {
                    "event_id": f"imp-{user_idx}-{step}",
                    "user_id": f"u{user_idx}",
                    "item_id": chosen,
                    "event_type": "impression",
                    "event_ts": event_ts,
                    "session_id": f"s-{user_idx}-{step // 3}",
                    "request_id": request_id,
                    "metadata": {
                        "displayed": True,
                        "policy_version_id": "synthetic-baseline",
                        "model_version": "synthetic-0.2.0",
                        "source": "two_tower",
                    },
                }
            )
            outcome = "purchase" if rng.random() < 0.15 else "click"
            events.append(
                {
                    "event_id": f"out-{user_idx}-{step}",
                    "user_id": f"u{user_idx}",
                    "item_id": chosen,
                    "event_type": outcome,
                    "event_ts": event_ts + 30.0,
                    "session_id": f"s-{user_idx}-{step // 3}",
                    "request_id": request_id,
                    "value": float(round(10.0 + rng.random() * 30.0, 2))
                    if outcome == "purchase"
                    else 0.0,
                }
            )
        # Add one negative signal for some users to exercise exclusion logic.
        if user_idx % 3 == 0 and seen:
            negative_item = int(rng.integers(0, n_items))
            if negative_item not in seen:
                events.append(
                    {
                        "event_id": f"neg-{user_idx}",
                        "user_id": f"u{user_idx}",
                        "item_id": negative_item,
                        "event_type": "skip",
                        "event_ts": base_ts + (n_positive + 1) * 3600.0,
                        "session_id": f"s-{user_idx}",
                    }
                )
    return catalog, events, as_of_ts


def _percentiles(values: list[float]) -> dict[str, float]:
    """Return mean and p50/p95/p99 latency percentiles for a list of milliseconds."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def run_benchmark(
    *,
    users: int,
    items: int,
    dim: int,
    seed: int,
    k: int,
    top_k: int,
    reasoning: str = "single-process in-memory exact retrieval",
) -> dict[str, Any]:
    """Run the synthetic evaluation and latency benchmark and return the artifact."""
    catalog, events, as_of_ts = _synthetic_dataset(n_users=users, n_items=items, dim=dim, seed=seed)
    config = build_experience_config(
        "homepage_personalization",
        experience_id="bench-homepage",
        name="Benchmark homepage",
        k=k,
        top_k_retrieve=top_k,
        hard_constraints=HardConstraints(max_sponsored=0),
    )
    engine = RecommendationEngine(
        catalog,
        default_config=config,
        model_version="synthetic-0.2.0",
        policy_version_id="bench-policy-v1",
        serving_artifact_digest="sha256:synthetic-benchmark-artifact",
    )
    evaluation = engine.evaluate(
        events,
        as_of_ts=as_of_ts,
        knowledge_ts=as_of_ts,
        k=k,
        retrieval_k=top_k,
        max_users=users,
        holdout_fraction=0.25,
        evidence_status="SYNTHETIC",
        config=config,
    )
    latencies: list[float] = []
    funnel_sums: dict[str, list[float]] = {}
    source_totals: dict[str, dict[str, float]] = {}
    started_all = time.perf_counter()
    request_count = 0
    for user_idx in range(users):
        started = time.perf_counter()
        result = engine.recommend(
            f"u{user_idx}",
            events,
            as_of_ts=as_of_ts,
            knowledge_ts=as_of_ts,
            config=config,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        request_count += 1
        for key, value in result.funnel.items():
            funnel_sums.setdefault(key, []).append(float(value))
        for row in result.source_contributions:
            bucket = source_totals.setdefault(
                row["source"], {"candidates": 0.0, "generated": 0.0, "selected": 0.0}
            )
            bucket["candidates"] += float(row["candidates"])
            bucket["generated"] += float(row["generated"])
            bucket["selected"] += float(row["selected"])
    total_seconds = max(1e-9, time.perf_counter() - started_all)
    source_stats: dict[str, dict[str, float]] = {}
    for source, bucket in sorted(source_totals.items()):
        source_stats[source] = {
            "candidates_avg": bucket["candidates"] / request_count,
            "generated_avg": bucket["generated"] / request_count,
            "selected_avg": bucket["selected"] / request_count,
            "selected_share": (
                bucket["selected"]
                / max(1.0, sum(row["selected"] for row in source_totals.values()))
            ),
        }
    command = " ".join(
        [
            "benchmarks/run_recommendation_bench.py",
            f"--users {users}",
            f"--items {items}",
            f"--dim {dim}",
            f"--seed {seed}",
            f"--k {k}",
            f"--top-k {top_k}",
        ]
    )
    dirty = bool(_git_value(["status", "--porcelain"]))
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_value(["rev-parse", "HEAD"]) or "unavailable",
        "git_dirty": dirty,
        "command": command,
        "dataset": "synthetic-recommendation-v1",
        "dataset_status": "SYNTHETIC",
        "seed": seed,
        "config": {
            "users": users,
            "items": items,
            "embedding_dim": dim,
            "categories": 6,
            "k": k,
            "top_k_retrieve": top_k,
            "template_id": "homepage_personalization",
            "objective": config.objective.to_dict(),
            "metric": {
                "relevance": "binary: item in held-out positive event",
                "ndcg": "NDCG@k with full ground-truth IDCG@k (ndcg_at_k_from_truth)",
                "candidate_policy": (
                    "engine: retrieval pool top-k then rerank; baselines: full eligible "
                    "catalog; candidate pools are not identical when eligible items exceed k"
                ),
            },
            "latency_reasoning": reasoning,
        },
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "limitations": [
            "Synthetic interactions from a latent category-mixture generator; not real customer data.",
            "Single-process in-memory exact NumPy retrieval; no network, database, ANN index or feature-store latency.",
            "Latency is a local VM snapshot and varies with host load; record physical hardware and load for formal SLO evidence.",
            "Baselines are popularity and embedding cosine only; not exhaustive state-of-the-art recommenders.",
            "Engine candidates come from two-stage retrieval (top-k) then rerank; popularity and cosine baselines rank the full eligible catalog, so candidate pools differ unless the catalog fits in the retrieval pool.",
            "Older artifacts used slate-only IDCG (computed from returned top-k labels), which inflated NDCG when a user had more held-out items than retrieved; current artifacts use full ground-truth IDCG.",
            "Business counts are observed synthetic outcomes, not incremental lift.",
        ],
    }
    return {
        "manifest": manifest,
        "evaluation": evaluation,
        "latency": _percentiles(latencies),
        "throughput_requests_per_second": float(request_count / total_seconds),
        "requests_measured": request_count,
        "funnel_avg": {key: float(np.mean(values)) for key, values in sorted(funnel_sums.items())},
        "source_stats": source_stats,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options, run the benchmark, write JSON and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=60)
    parser.add_argument("--items", type=int, default=120)
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.users < 2 or args.items < 10 or args.dim < 2 or args.k < 1 or args.top_k < args.k:
        raise SystemExit(
            "invalid benchmark sizes: need users>=2, items>=10, dim>=2, k>=1, top-k>=k"
        )
    result = run_benchmark(
        users=args.users,
        items=args.items,
        dim=args.dim,
        seed=args.seed,
        k=args.k,
        top_k=args.top_k,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    quality = result["evaluation"]["quality"]
    baselines = result["evaluation"]["baselines"]
    latency = result["latency"]
    print("=== CausalStream Recommendation Benchmark (SYNTHETIC) ===")
    print(
        f"users={result['evaluation']['users_evaluated']} items={result['evaluation']['catalog_size']} "
        f"k={args.k} retrieval_k={args.top_k}"
    )
    print(
        f"NDCG@{args.k}: engine={quality['ndcg_at_k']:.4f} "
        f"popularity={baselines['popularity']['ndcg_at_k']:.4f} "
        f"cosine={baselines['cosine']['ndcg_at_k']:.4f}"
    )
    print(
        f"precision={quality['precision_at_k']:.4f} recall={quality['recall_at_k']:.4f} "
        f"diversity={quality['diversity']:.4f} novelty={quality['novelty']:.4f} "
        f"catalog_coverage={quality['catalog_coverage']:.4f}"
    )
    print(
        f"retrieval recall={result['evaluation']['retrieval']['recall_at_k']:.4f} "
        f"hit_rate={result['evaluation']['retrieval']['hit_rate_at_k']:.4f} "
        f"candidate_coverage={result['evaluation']['retrieval']['candidate_coverage']:.4f}"
    )
    print(
        f"latency p50={latency['p50_ms']:.3f} ms p95={latency['p95_ms']:.3f} ms "
        f"p99={latency['p99_ms']:.3f} ms throughput={result['throughput_requests_per_second']:.1f} req/s"
    )
    print(f"artifact: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
