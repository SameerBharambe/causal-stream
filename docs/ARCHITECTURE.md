# GeoCausalEngine Architecture & Engineering Writeup

## 1. Core Design Principle: Strict Offline-vs-Online Separation
Spatiotemporal marketplaces and feed rankers commonly fail in production due to two classes of subtle bugs:
1. **Temporal & Spatial Leakage:** standard cross-validation or unguarded feature joins leak future demand or neighboring hex treatment spillover into training labels.
2. **Tail-Latency Jitter on Serving Hot Paths:** Python GIL contention or dynamic allocations inside telemetry/scoring queues push P99 latency past interactive budgets.

GeoCausalEngine enforces a hard boundary between the **offline Python causal/forecasting decision brain** (`src/geo_causal_engine/`) and the **online wait-free C++20 hot path** (`cpp_engine/`).

## 2. Subsystems & Quantitative Tradeoffs

### 2.1 Hexagonal Spatial Interference & Point-in-Time Lakehouse
- **Spillover Matrix (`spatial_grid.py`):** Axial hex / Uber H3 indexing constructs a row-normalized $k$-ring spillover adjacency matrix $W$ so treatment exposure in adjacent zones enters downstream nuisance/outcome models without violating SUTVA assumptions silently.
- **Point-in-Time Store (`lakehouse.py`):** Binary-searched / timestamp-filtered reads strictly enforce `event_ts <= as_of_ts`, guaranteeing identical historical views during offline backfill and online serving.

### 2.2 Expanding Walk-Forward Forecasting & Double ML Refutations
- **Walk-Forward Forecaster (`forecasting.py`):** Compares interpretable Ridge/AR baselines (`SM_RMSE = 1.7007`) against foundation-style multi-horizon forecasters (`TSFM_RMSE = 2.0797`) over `7` expanding folds with zero future peeking.
- **Orthogonalized DML + Refutation Gates (`causal_dml.py`):** Estimates heterogeneous treatment effects (`ATE = 2.2219` vs `2.20` ground truth, `AUUC = 1.8737`) and automatically validates **Placebo** (`-0.034`), **Random Common Cause** (`2.1743`), and **Subset** refutations before any uplift score is allowed to influence ranking policy.

### 2.3 Two-Stage RecSys + C++20 Lock-Free SPSC Ring
- **Two-Stage Ranker (`recsys_ranker.py`):** Stage-1 vectorized ANN retrieval -> Stage-2 multi-task CTR + uplift scorer -> MMR diversity re-ranking (`10,000` items scored at `P50 = 11.32 ms`, `P99 = 19.11 ms`, `NDCG@10 = 0.9985`).
- **Wait-Free Ring (`cpp_engine/lockfree_ring.hpp`):** Power-of-two capacity with `alignas(64)` (`std::hardware_destructive_interference_size`) padding between `head_`, `cached_tail_`, `tail_`, and `cached_head_` prevents false sharing across CPU cores while maintaining `acquire`/`release` memory ordering and zero heap allocations on `try_push` / `try_pop`. Compiled and stress-tested under AddressSanitizer + UndefinedBehaviorSanitizer in CI.
