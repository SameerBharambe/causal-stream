# Performance and Scalability Report — 2026-12-25

**Environment:** CPU-only cloud sandbox, shared 4 vCPU / 16 GB RAM, no GPU; Python 3.12.3; SQLite WAL single-host; Uvicorn single process. All timings are **local sandbox measurements**, not fixed-hardware production SLO certification. Prior k6 load/stress evidence in `docs/acceptance/production-uplift-20261225/load/` is reused where marked; new runs this pass are in `docs/acceptance/architecture-product-audit-20261225/`.

## 1. Workloads and local operating targets

These are **local operating targets** used to interpret the measurements; they are not a universal production SLO and are not certified:

| Workload | Local target (proposed) | Production target (not yet certified) |
| :--- | :--- | :--- |
| Two-stage rank (synthetic 10K catalog, in-process) | P50 ≤ 10 ms, P99 ≤ 25 ms | P95 ≤ 100 ms at 50 rps with defined error budget |
| Rank with durable outcome ledger configured | Measure overhead; no silent default | P95 ≤ 150 ms or decoupled outbox with bounded lag |
| HTTP mixed read/rank (64-item demo catalog) | 0 5xx, business errors 0; P95 ≤ 500 ms at ≤5 VUs | 0.1% error budget at target load; documented capacity per replica |
| Event ingestion + outcome write | Measure; single-host batch | P95 ≤ 50 ms per ≤100-row batch, durable queue if multi-host |
| Recovery after crash/restart | RTO ≤ 30 s, RPO = last committed batch (WAL `synchronous=FULL`) | RTO ≤ 15 min, RPO ≤ 5 min with tested failover |
| Soak | 45 s probe in this sandbox; longer soak required pre-production | ≥ 24 h soak with memory/connection tracking |

## 2. Fresh measurements this pass

### 2.1 Controlled benchmark (`benchmarks/run_bench.py`)

| Test | Result | Note |
| :--- | :--- | :--- |
| Two-stage retrieval, 10K synthetic | Final post-audit rerun P50 **5.98 ms**, P99 **13.75 ms**, FullPool NDCG@10 0.9292, DR_OPE 0.7388 | Single process, outcome ledger disabled; range across pass reruns P50 5.68–9.19 ms / P99 11.67–16.29 ms, prior pass 5.06/9.97 ms — large shared-host variance |
| PIT vs leaky join RMSE | 2.6664 vs 8.5424 | Controlled fixture |
| Walk-forward forecast | SM_RMSE 2.4215 vs TSFM_RMSE 2.5667, 7 folds | Controlled series |
| Causal DML/refutation | ATE 2.1152 (true 2.2), placebo -0.1231, RCC 2.1002, AUUC 1.8649 | Controlled fixture |
| Zipfian OPE std (30 runs) | IPS 0.2123 vs DR 0.1039 | Variance reduction check |
| PyTorch DCN-MMoE offline | NDCG@10 0.8342 (3-seed 0.8494 ± 0.0749), ECE 0.1279 after calibration, AUUC 0.769 | Offline only, not serving |

### 2.2 New decision/outcome ledger overhead in `rank()` (measured this pass)

100 measured calls after 20 warm-ups, 200-item catalog, single process, shared VM; script output in `outcome_log_overhead.log`:

| Configuration | P50 | P95 | P99 | Mean | Decisions recorded |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Outcome log disabled | 55.715 ms | 114.642 ms | 175.591 ms | 64.489 ms | 0 |
| Outcome log enabled (SQLite, `synchronous=FULL`) | **72.923 ms** | **162.105 ms** | **226.006 ms** | 84.586 ms | 120 (20 warm + 100) |

**Interpretation:** enabling the synchronous ledger adds roughly **+17 ms P50 / +47 ms P95** in this small in-process test because each rank performs a committed SQLite write. This is a real serving-path coupling and latency cost; for production it requires either a larger latency budget, batched/outbox persistence, or a shared transactional store. It is not hidden by the benchmark default (outcome log disabled unless configured).

### 2.3 Local HTTP soak probe (new this pass)

Command: `deploy/load/local_target.py` + `/tmp/k6bin/k6-v2.4.0-linux-amd64/k6 run -e SCENARIO=steady -e VUS=2 -e DURATION=45s deploy/load/k6_read_path.js`. Logs: `load_soak_45s.log`, `load_soak_45s.json`.

| Metric | Result |
| :--- | ---: |
| Duration / VUs | 45 s / 2 |
| Iterations / HTTP requests | 1,033 / 1,035 |
| `http_req_failed` | **0.00** |
| Business errors | **0.00** |
| Trace header present | 1.00 |
| Overall P50 / P95 / P99 | **46.58 / 209.57 / 326.93 ms** |
| Preview P95 / P99 | 289.39 / 382.50 ms |
| Rank P95 / P99 | 153.82 / 192.60 ms |

This is a **45-second soak probe**, not a 24-hour soak; single host, 64-item synthetic catalog, generic rate limiter disabled by the load target, outcome ledger not configured in the load target. Memory and connection-pool utilization were not profiled.

### 2.4 Feature and retrieval stages

| Stage | Result | Limit |
| :--- | :--- | :--- |
| Feature history microbenchmark (`research/experiments/feature-bench-20261224/results.json`) | 2,000 events written in 75.1 ms = **26,633 events/s**; PIT reads P50 **0.0249 ms**, P95 0.0403, P99 0.0985 ms; 0 future leaks / 0 mismatches | Synthetic 200 entities, in-process, no HTTP/auth; not production capacity |
| Serving retrieval benchmark (`research/experiments/serving-bench-20261224/results.json`, 87,585 MovieLens metadata items, dim 19) | Exact NumPy P50 **1.893 ms**, ~528 qps, recall@K 1.0; FAISS flat 2.532 ms, recall 0.7088 (tie-aware 1.0); FAISS HNSW **0.176 ms**, recall **0.0473**; FAISS IVF 0.206 ms, recall 0.5836 | Single-process CPU; untuned indexes; genre metadata embeddings not trained semantic encoder; HNSW recall loss makes it unsuitable by default |
| Real-data full pipeline (MovieLens 32M seed 7, 50 users) | P50 **942.6 ms**, P95 **1079.0 ms**; NDCG@10 0.0222; retrieval hit@50 0.0435 | Pure Python; far outside a real-time SLO; correctness/quality also weak |

## 3. Prior load, stress and recovery evidence (reused; not rerun)

From `docs/acceptance/production-uplift-20261225/load/` (shared 4 vCPU VM, synthetic demo target):

| Run | Requests | HTTP failures | P95 | P99 | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Smoke | 133 | 0 | 23.65 ms | 34.43 ms | Basic warm check |
| Steady 5 VUs | 796 | 0 | **599.26 ms** | 772.39 ms | Missed prior pre-set 500 ms P95 threshold |
| Stress (ramping to 50 VUs) | 361 | 0 | **4,318.77 ms** | **15,120.25 ms** | Latency collapse under contention; unacceptable for production |
| Restart recovery (`recovery_check.json`) | — | — | — | — | Down detected 0.274 s; ready in **5.239 s**; first preview 200 in 0.1 s; trace header present |

**Failure behavior:** prior recovery probe showed the API process restarts and serves within 5.239 s with SQLite state intact. No automatic failover exists. When outcome logging is enabled, a durable write error returns 503 and a decision conflict returns 409; HTTP event/outcome conflicts return 200 with DLQ counts and warnings. There is no queue/backpressure at the product level beyond quota/rate limits and SQLite `max_records`/`max_rows`.

## 4. Scalability assessment

| Dimension | Finding |
| :--- | :--- |
| Vertical scaling | Single process CPU-bound on full-catalog pure-Python ranking; SQLite writer single-threaded; outcome ledger adds synchronous write per rank |
| Horizontal scaling | **Not supported for live state**: SQLite snapshot/logs are single-writer and process-local; multiple replicas do not share state, caches, rate limits, quotas or TOTP replay state; Ops and customer services not state-coherent |
| Database load / connections | Per-process SQLite connections with WAL/FULL; PostgreSQL optional single-row snapshot; no connection pool/HA tested; PG snapshot throughput not benchmarked |
| Queue lag / processing delay | No queue/worker; ingestion synchronous; DLQ replay manual; no lag metric beyond event watermark lag/queue depth |
| Storage growth | Ingestion logs bounded by `max_rows`/`max_records`/`max_batch_size`; no TTL cleanup for DLQ or metrics; full snapshot grows with all control-plane state |
| Resource utilization | 4 vCPU/16 GB shared sandbox; no per-run CPU/memory profiling for new benchmarks; CPU samples from prior load exist but are not a capacity plan |
| Recovery time / RPO | Local restart 5.2 s; SQLite WAL `synchronous=FULL`; manual backup/restore only (RPO since last backup); no HA/RTO guarantee; PostgreSQL failover untested |

## 5. Performance and scalability scorecard

| Dimension | Baseline | Current | Evidence | Remaining defect severity | Retest |
| :--- | ---: | ---: | :--- | :--- | :--- |
| Real-time serving latency | 52 | **52** | Synthetic two-stage P50 5.98/P99 13.75 ms final post-audit rerun (pass range 5.68–9.19 / 11.67–16.29 ms); local soak rank P95 153.8 ms; steady prior P95 599 ms; stress P99 15.1 s | High: stress latency unacceptable; full real pipeline ~1 s; outcome ledger adds ~17–47 ms sync write | New bench + 45 s soak; no fixed-hardware test |
| Throughput and concurrency | 50 | **52** | New soak 1,035 requests/45 s at 2 VUs, 0 failures; prior 5 VU steady 0 failures; no shared multi-writer | High: single writer/process; no horizontal scaling | 0 HTTP failures in smoke/steady/stress/soak |
| Scalability architecture | 45 | **45** | Single-writer SQLite, whole snapshot, in-memory Python, process-local controls | High: no HA/shared state | Architecture audit |
| Recovery / RTO | 55 | **60** | WAL crash + rollback drill tests; prior restart 5.239 s | Medium: manual backup, no failover; RPO since last backup | New backup tests; prior recovery probe |
| Soak / endurance | 30 | **45** | 45 s soak probe, 0 failures; no memory profiling | Medium: no 24 h soak, no memory/connection sampling | 45 s probe only |
| **Performance readiness** | | **Not production-ready** | | | |

**Verdict:** suitable only for single-host internal evaluation/demo workloads with bounded catalogs and concurrency. Not scalable to production traffic; stress latency, full-pipeline scoring time, synchronous ledger write and single-writer architecture are release blockers. See [RELEASE_BLOCKER_REGISTER_20261225.md](RELEASE_BLOCKER_REGISTER_20261225.md).
