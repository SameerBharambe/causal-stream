# Recommendation Serving Benchmark (2026-12-24)

Measured on a real MovieLens-32M catalog metadata slice: 87,585 items with
19-dimensional genre embeddings. This is real catalog metadata, not a
trained semantic encoder. Hardware: CPU-only cloud sandbox, 4 vCPU, 16 GB RAM, no GPU. One process, sequential calls,
100 queries for vector search (k=100), 30 end-to-end calls after warm-up.

## Tie diagnostic (why strict overlap is not enough here)

The binary genre matrix has only 1,798 unique rows among
87,585 catalog items. At the exact top-100 cutoff, the mean tie group is
651.8 items (maximum 12,443): many items have the
same cosine score, so two exact implementations can pick different items at the boundary.
Two metrics are reported:

- **Strict set Recall@100 / Top-1 agreement:** identical item ids to the exact NumPy top-100.
- **Tie-aware Recall@100 / Top-1 agreement:** a returned item counts as relevant when its
  true cosine score is at least the exact kth-highest score minus 1e-5.

## Vector search backends

| Backend | Build s | p50 ms | p95 ms | p99 ms | QPS | Strict Recall@100 | Tie-aware Recall@100 | Strict Top-1 | Tie-aware Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact_numpy | 0.00 | 1.89 | 1.89 | 1.89 | 528.2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| faiss_flat | 0.19 | 2.53 | 2.53 | 2.53 | 394.9 | 0.7088 | 1.0000 | 0.3500 | 1.0000 |
| faiss_hnsw | 0.63 | 0.18 | 0.18 | 0.18 | 5688.8 | 0.0473 | 0.1439 | 0.0100 | 0.0800 |
| faiss_ivf | 0.89 | 0.21 | 0.21 | 0.21 | 4859.6 | 0.5836 | 0.9192 | 0.3400 | 0.9100 |

- `exact_numpy` computes all cosine scores with a NumPy matrix-vector product and selects
  top-k with `argpartition` (the first draft sorted the full catalog in Python and measured
  169.8 ms/query; the vectorised version measures 1.89 ms/query).
- FAISS `flat` is exact inner product. Its strict overlap is lower only because of tie
  ordering (tie-aware recall 1.0000); it is not
  faster than the vectorised NumPy backend at this catalog size and 19-d dimension
  (2.53 ms vs 1.89 ms per query).
- FAISS `hnsw` and `ivf` use default, untuned parameters (`M=16`, `nlist=256`, `nprobe=8`).
  HNSW is fast but has poor tie-aware recall on this duplicate-heavy matrix; IVF is in
  between. These defaults are not suitable for this data without tuning.
- **Operational decision:** exact NumPy remains the default backend. FAISS stays an
  optional adapter for larger/higher-dimensional catalogs where measurements show a gain;
  this benchmark does not show one at 87,585 x 19 on CPU.

## End-to-end recommendation engine

Configuration: two_tower (quota 100) + popularity (50) + cold_start (20),
K=10, top_k_retrieve=100, MMR diversity lambda 0.15, repetition policy `decay`.
Profile built from 40 visible events; catalog 87,585 items.

| Engine backend | Recommend p50 ms | p95 ms | p99 ms | Retrieval-only p50 ms | Cold-start p50 ms | Peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- |
| exact_numpy | 646.40 | 703.44 | 721.25 | 420.70 | 357.61 | 599 |
| faiss_hnsw | 538.59 | 686.77 | 729.26 | 296.47 | 363.18 | 599 |

Funnel (exact engine): {"catalog": 87585, "eligible_catalog": 87585, "source_candidates": 170, "deduped_candidates": 150, "constraints_removed": 0, "after_repetition": 150, "ranked_candidates": 100, "slate": 10}.
Candidate contributions (exact engine): [{"source": "two_tower", "candidates": 100, "selected": 6}, {"source": "popularity", "candidates": 50, "selected": 4}, {"source": "cold_start", "candidates": 20, "selected": 0}].

- Both engine paths return the same funnel and candidate source counts; the vector
  search is a small part of end-to-end time. Retrieval-only p50 is
  420.7 ms (exact) vs
  296.5 ms (HNSW), while end-to-end p50 is
  646.4 ms vs
  538.6 ms. Per-call Python work over the 87,585-item
  catalog (eligibility filtering, popularity/cold-start candidate materialisation,
  profile building, scoring and re-ranking of 150 candidates) dominates. Optimising that
  path is the next serving task; no claim of low-latency serving is made.

## Failure behavior observed

- Cold-start queries (anonymous, no events) return a popularity fallback slate; their p50
  is listed above and they do not fail.
- The FAISS HNSW engine path returned valid slates with the same funnel shape.
- Zero-vector queries and empty eligibility sets return empty candidate lists in
  `retrieval_backends` unit tests; an unconfigured retrieval index is reported as
  `not configured` with no fabricated latency in the API/Ops endpoints.

## Limitations

- Shared cloud sandbox, CPU-only; latencies are not production SLOs and vary with host
  load. No network, TLS, auth, queueing, or concurrency load was included; QPS is a
  sequential single-process figure. Latency percentiles for vector search are computed
  from per-query batch averages, so p50/p95/p99 coincide.
- Genre embeddings are 19-d metadata features. Learned embeddings (for example BPR 64-d)
  have different kernel/memory behavior and higher-dimensional vectors reduce ties.
- Ranking latency is included in the end-to-end call but not isolated from re-ranking;
  retrieval-only p50 is shown separately.
- No GPU retrieval/training, no feature-lookup latency, no TorchRec/Merlin/Qdrant/Vespa
  benchmark was run.
- Engine initialization/first-call time is excluded from steady-state percentiles; peak
  RSS is a process-lifetime high-water mark for both engine runs together.
