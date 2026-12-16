# GeoCausalEngine — Architecture & Engineering Decisions (HLD / LLD / ADRs)

> Structured High-Level Design, Low-Level Component Contracts, and Architecture Decision Records detailing data leakage prevention, causal verification, calibration, and C++20 concurrency.

---

## 1. High-Level Design (HLD)

GeoCausalEngine splits ML decision systems across two strict planes:
- **Time-Safe Offline Training Plane:** Hex Spatial Spillover (`W`) $\to$ `PointInTimeFeatureStore` (`event_ts <= as_of_ts`) $\to$ Walk-Forward + Split Conformal $\to$ Causal DML + Refutations $\to$ PyTorch `TwoTowerMMoERanker`.
- **Wait-Free Online Serving Plane:** C++20 `LockFreeSPSCQueue` (`alignas(64)`) $\to$ low-latency retrieval & calibrated CTR/uplift scoring.

---

## 2. Low-Level Design (LLD)

- **Temporal Storage Contract & Scaling Path:** `PointInTimeFeatureStore` uses `threading.RLock()` around sorted per-entity `FeatureRecord` timelines. Historical joins binary-filter `event_ts <= as_of_ts`, isolating training labels from `get_online()` reads. Embedded memory storage keeps tests self-contained in seconds; warehouse-scale deployments map historical joins to DuckDB/Parquet or Iceberg and online lookups to Redis/DynamoDB.
- **C++20 Memory Layout & Python C-ABI Bridge:** `cpp_engine/lockfree_ring.hpp` aligns producer (`head_`, `cached_tail_`) and consumer (`tail_`, `cached_head_`) indices onto separate `alignas(64)` cache lines with explicit `std::memory_order_acquire`/`release` fences, while `cpp_engine/ring_c_api.cpp` compiles to `libgeo_ring_c.so` and binds cleanly to `NativeSpscQueueBridge` (`native_ring.py`) via `ctypes`.
- **PyTorch Model Graph:** `TwoTowerMMoERanker` applies L2-normalized user/item towers, Hadamard cross interaction, a residual DCNv2 block (`x0 * tanh(W x0) + x0`), 3 shared SiLU experts, and separate CTR/uplift linear heads.

---

## 3. Architecture Decision Records (ADRs)

### ADR-001: Hex Spatial Spillover & Point-in-Time Store (`spatial_grid.py`, `lakehouse.py`)
- **Decision:** Model neighbor interference via row-normalized $k$-ring matrix $W$ (`7x7`) and enforce `event_ts <= as_of_ts` on historical feature reads.
- **Measured Result (`run_bench.py`):** Eliminates future leakage that degrades out-of-time RMSE from **`2.6664`** (PIT) to `8.5424` (naive online join).

### ADR-002: Expanding Walk-Forward Forecasting + Split Conformal (`forecasting.py`)
- **Decision:** Evaluate across `7` expanding chronological splits (`SM_RMSE = 2.4215`, `TSFM_RMSE = 2.5667`) paired with `split_conformal_interval` ($\hat{q} = 3.6618$, empirical coverage **`0.93`** at 90% target).
- **Why not Random K-Fold CV:** Random splits leak future seasonality backwards; Gaussian intervals under-cover skewed errors.

### ADR-003: Orthogonalized DML + Automated Refutations + DR-OPE (`causal_dml.py`, `recsys_ranker.py`)
- **Decision:** Recover CATE (`ATE = 2.1152` vs true `2.20`, `AUUC = 1.8649`) behind automated Placebo (`-0.1231`), RCC (`2.1002`), and 80% Subset gates, paired with Doubly-Robust Off-Policy Evaluation (`DR_OPE = 0.7388`, cutting Zipfian logging std by **`-51.1%`** from `0.2123` IPS to `0.1039` DR-OPE) and full-pool `IDCG` computation in `ndcg_at_k`.

### ADR-004: PyTorch DCNv2-MMoE + Guo Temperature Scaling (`neural_ranker.py`)
- **Decision:** Pair multi-task CTR/uplift experts with held-out validation NLL temperature calibration (`log_temp`).
- **Measured Result:** Full-corpus **`NDCG@10 = 0.8342`** (vs cosine `0.5276`), **`ECE` drops `-64.9%`** (`0.3645 -> 0.1279`), and **`AUUC = 0.7690`**.

### ADR-005: Wait-Free C++20 SPSC Ring, Mutex Comparison & Python Bridge (`cpp_engine/`, `native_ring.py`)
- **Decision:** Pin `kCacheLineSize = 64` rather than `std::hardware_destructive_interference_size` to avoid GCC 15 `-Werror=interference-size` ABI drift, expose a clean C ABI (`ring_c_api.cpp`), and benchmark directly against `std::mutex` + `std::deque`.
- **Verified Linux CI (`bench_ring.cpp`, 200,000 events, Release `-O3`):** Lock-Free SPSC reaches **`23.54 Mops/s`** (`P50 = 37,085 ns`, `P99 = 95,823 ns`) vs `std::mutex` Deque **`3.66 Mops/s`** (`P50 = 15.77 ms`, `P99 = 23.78 ms`) — **`6.4x` throughput improvement** with zero ASan/UBSan sanitizer errors and verified Python `ctypes` bridge execution.
