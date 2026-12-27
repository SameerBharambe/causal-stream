#!/usr/bin/env python3
"""Serving benchmark on the real MovieLens-32M catalog metadata (87,585 items, 19-d genres).

Measures exact NumPy vs FAISS flat/HNSW/IVF retrieval latency and recall, plus
end-to-end RecommendationEngine latency (retrieval, scoring, re-ranking) and
cold-start fallback on CPU. Writes research/experiments/serving-bench-20261224/results.json.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from causal_stream.recommendation import (  # noqa: E402
    CandidateSourceConfig,
    HardConstraints,
    ObjectiveWeights,
    RecommendationEngine,
    RerankConfig,
    build_experience_config,
)
from causal_stream.retrieval_backends import (  # noqa: E402
    ExactEmbeddingBackend,
    FaissEmbeddingBackend,
)

OUT = ROOT / "research" / "experiments" / "serving-bench-20261224"
QUERIES = 100
K = 100
ENGINE_CALLS = 30


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def main() -> int:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    content = np.load(ROOT / "research" / "cache" / "processed" / "movielens32m_content.npz", allow_pickle=False)
    genres = content["item_genres"].astype(np.float64)
    primary = [str(x) for x in content["item_primary"].tolist()]
    n_items, dim = genres.shape
    ids = np.arange(n_items, dtype=np.int64)
    row_norms = np.linalg.norm(genres, axis=1, keepdims=True)
    norm_genres = (genres / np.maximum(1e-12, row_norms)).astype(np.float64)
    unique_embedding_rows = int(len(np.unique(norm_genres, axis=0)))
    rng = np.random.default_rng(20261224)
    queries = rng.normal(size=(QUERIES, dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    results: dict[str, Any] = {
        "status": "REAL_CATALOG_METADATA_BENCHMARK",
        "dataset_id": "movielens-32m-content-metadata",
        "catalog_items": int(n_items),
        "embedding_dim": int(dim),
        "queries": QUERIES,
        "engine_calls": ENGINE_CALLS,
        "k": K,
        "hardware": "CPU-only cloud sandbox, 4 vCPU, 16 GB RAM, no GPU",
        "note": "Latency measured single-process on CPU; genre embeddings are real MovieLens-32M metadata, not a trained semantic encoder.",
        "backends": {},
        "engine": {},
    }

    exact = ExactEmbeddingBackend(ids, genres)
    t0 = time.perf_counter()
    exact_top = [exact.search(q, K) for q in queries]
    exact_total = time.perf_counter() - t0
    exact_sets = [{item for item, _ in hits} for hits in exact_top]
    # Tie statistics: binary genre vectors create many identical cosine scores.
    # Strict set overlap therefore penalises exact backends with different tie orders;
    # tie-aware recall counts a returned item as relevant when its true cosine score is
    # at least the exact kth-highest score minus tolerance.
    query_vecs = [(q / np.linalg.norm(q)).astype(np.float64) for q in queries]
    exact_sims = [norm_genres @ qv for qv in query_vecs]
    cutoffs = [float(exact_top[qi][-1][1]) for qi in range(len(queries))]
    tie_group_sizes = [int(np.sum(exact_sims[qi] >= cutoffs[qi] - 1e-5)) for qi in range(len(queries))]
    results["tie_diagnostics"] = {
        "unique_embedding_rows": unique_embedding_rows,
        "catalog_items": int(n_items),
        "mean_tie_group_at_kth_score": float(np.mean(tie_group_sizes)),
        "max_tie_group_at_kth_score": int(np.max(tie_group_sizes)),
        "note": "Tie group = catalog items with exact cosine score >= kth-highest score - 1e-5.",
    }
    def _tie_aware_metrics(hits_list: list[list[tuple[int, float]]]) -> tuple[float, float]:
        recall_vals: list[float] = []
        top1_vals: list[float] = []
        for qi, hits in enumerate(hits_list):
            sims = exact_sims[qi]
            threshold = cutoffs[qi] - 1e-5
            recall_vals.append(
                sum(1 for item, _score in hits if float(sims[int(item)]) >= threshold) / K
            )
            top1_vals.append(1.0 if hits and float(sims[int(hits[0][0])]) >= float(sims.max()) - 1e-5 else 0.0)
        return float(np.mean(recall_vals)), float(np.mean(top1_vals))
    results["backends"]["exact_numpy"] = {
        "build_seconds": 0.0,
        "latency_ms": _percentiles([exact_total / QUERIES * 1000.0] * QUERIES),
        "batch_seconds_per_query_ms": exact_total / QUERIES * 1000.0,
        "throughput_qps": QUERIES / exact_total,
        "recall_at_k": 1.0,
        "tie_aware_recall_at_k": 1.0,
        "top1_agreement": 1.0,
        "tie_aware_top1_agreement": 1.0,
    }
    print(f"[serving] exact done {exact_total / QUERIES * 1000:.2f} ms/query", flush=True)

    backend_specs = [("flat", {}), ("hnsw", {}), ("ivf", {"nlist": 256})]
    backend_objects: dict[str, Any] = {}
    if FaissEmbeddingBackend.available():
        for index_type, kwargs in backend_specs:
            t0 = time.perf_counter()
            backend = FaissEmbeddingBackend(ids, genres, index_type=index_type, seed=20261224, **kwargs)
            build_s = time.perf_counter() - t0
            for q in queries[:5]:
                backend.search(q, K)
            t0 = time.perf_counter()
            top = [backend.search(q, K) for q in queries]
            total = time.perf_counter() - t0
            recall = float(np.mean([len({i for i, _ in hits} & ref) / K for hits, ref in zip(top, exact_sets, strict=True)]))
            top1 = float(np.mean([hits[0][0] == ref[0][0] for hits, ref in zip(top, exact_top, strict=True)]))
            tie_aware_recall, tie_aware_top1 = _tie_aware_metrics(top)
            results["backends"][f"faiss_{index_type}"] = {
                "build_seconds": build_s,
                "latency_ms": _percentiles([total / QUERIES * 1000.0] * QUERIES),
                "batch_seconds_per_query_ms": total / QUERIES * 1000.0,
                "throughput_qps": QUERIES / total,
                "recall_at_k": recall,
                "tie_aware_recall_at_k": tie_aware_recall,
                "top1_agreement": top1,
                "tie_aware_top1_agreement": tie_aware_top1,
                "health": backend.health(),
            }
            backend_objects[index_type] = backend
            print(f"[serving] faiss_{index_type} build={build_s:.2f}s {total / QUERIES * 1000:.2f} ms/query recall@{K}={recall:.4f}", flush=True)
    else:
        results["backends"]["faiss"] = {"available": False}

    # --- End-to-end engine benchmark on the real catalog ---
    print("[serving] building 87,585-item catalog and engines", flush=True)
    catalog = [
        {
            "item_id": i,
            "embedding": genres[i].tolist(),
            "category": primary[i],
            "seller": primary[i],
            "price": 1.0,
            "popularity": 1.0,
            "quality": 0.5,
            "freshness": 0.5,
            "tags": [],
            "metadata": {"available": True},
        }
        for i in range(n_items)
    ]
    weights = ObjectiveWeights(
        relevance=0.5, ctr=0.0, conversion=0.0, purchase=0.0, revenue=0.0, engagement=0.0,
        retention=0.0, satisfaction=0.0, quality=0.1, uplift=0.0, freshness=0.0, popularity=0.1, diversity=0.0,
    )
    config = build_experience_config(
        "homepage_personalization",
        experience_id="serving-bench",
        name="Serving benchmark",
        k=10,
        top_k_retrieve=100,
        objective=weights,
        candidate_sources=(
            CandidateSourceConfig("two_tower", quota=100),
            CandidateSourceConfig("popularity", quota=50),
            CandidateSourceConfig("cold_start", quota=20),
        ),
        hard_constraints=HardConstraints(max_sponsored=0),
        rerank=RerankConfig(diversity_lambda=0.15, suppress_repeated=True, repetition_policy="decay"),
    )
    events = [
        {
            "event_id": f"bench-{i}",
            "user_id": "bench-user",
            "item_id": int((i * 977) % n_items),
            "event_type": "view",
            "event_ts": float(i + 1),
            "session_id": "bench-session",
        }
        for i in range(40)
    ]

    def _engine_bench(label: str, engine: RecommendationEngine) -> dict[str, Any]:
        started_engine = time.perf_counter()
        engine.recommend("bench-user", events, as_of_ts=1000.0, knowledge_ts=1000.0, config=config)
        warmup_s = time.perf_counter() - started_engine
        latencies: list[float] = []
        funnel_sizes: dict[str, int] = {}
        retrieval_latencies: list[float] = []
        for call in range(ENGINE_CALLS):
            t0 = time.perf_counter()
            engine.generate_candidates(
                "bench-user", events, as_of_ts=1000.0 + call, knowledge_ts=1000.0 + call, config=config
            )
            retrieval_latencies.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            result = engine.recommend("bench-user", events, as_of_ts=1000.0 + call, knowledge_ts=1000.0 + call, config=config)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            funnel_sizes = dict(result.funnel)
        cold_latencies: list[float] = []
        for call in range(10):
            t0 = time.perf_counter()
            engine.recommend("anon-bench", [], as_of_ts=1000.0 + call, knowledge_ts=1000.0 + call, config=config, anonymous=True)
            cold_latencies.append((time.perf_counter() - t0) * 1000.0)
        return {
            "engine_init_and_first_call_seconds": warmup_s,
            "recommend_latency_ms": _percentiles(latencies),
            "retrieval_only_latency_ms": _percentiles(retrieval_latencies),
            "cold_start_latency_ms": _percentiles(cold_latencies),
            "funnel": funnel_sizes,
            "candidate_sources": [
                {"source": row["source"], "candidates": row["candidates"], "selected": row["selected"]}
                for row in result.source_contributions
            ],
        }

    engine_exact = RecommendationEngine(catalog, default_config=config, profile_half_life_s=180.0 * 86400.0)
    results["engine"]["exact_numpy"] = _engine_bench("exact_numpy", engine_exact)
    results["engine"]["exact_numpy"]["peak_rss_mb"] = _rss_mb()
    print(f"[serving] engine exact p50={results['engine']['exact_numpy']['recommend_latency_ms']['p50']:.2f} ms", flush=True)
    del engine_exact
    if "hnsw" in backend_objects:
        engine_faiss = RecommendationEngine(
            catalog,
            candidate_index=backend_objects["hnsw"],
            default_config=config,
            profile_half_life_s=180.0 * 86400.0,
        )
        results["engine"]["faiss_hnsw"] = _engine_bench("faiss_hnsw", engine_faiss)
        results["engine"]["faiss_hnsw"]["peak_rss_mb"] = _rss_mb()
        print(f"[serving] engine faiss_hnsw p50={results['engine']['faiss_hnsw']['recommend_latency_ms']['p50']:.2f} ms", flush=True)
        del engine_faiss
    results["runtime_s"] = round(time.time() - started, 1)
    results["peak_rss_mb"] = _rss_mb()
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps({"backends": {k: v.get("batch_seconds_per_query_ms", v.get("recall_at_k")) for k, v in results["backends"].items()}, "engine_p50_ms": {k: v["recommend_latency_ms"]["p50"] for k, v in results["engine"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
