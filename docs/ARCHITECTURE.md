# GeoCausalEngine — Architecture & Engineering Writeup

> Detailed Architecture Decision Records (ADRs) explaining strict offline-vs-online boundaries, leakage prevention, causal verification, calibration, and C++20 wait-free synchronization.

---

## System Overview

Real-time recommendation, marketplace pricing, and demand systems break silently when:
1. Historical features join across future timestamps (`training-serving skew`).
2. Network interference in adjacent geographic regions violates naive SUTVA causal assumptions.
3. Point forecasts fail without distribution-free uncertainty intervals.
4. Neural CTR rankers overfit binary click labels (`ECE > 0.30`) or optimize raw clicks at the expense of causal incremental uplift.
5. Online ingestion queues suffer Python GIL jitter or false sharing across CPU cache lines.

---

## Architecture Decision Records (ADRs)

### ADR-001: Hexagonal Spatial Spillover (`W`) & Point-in-Time Lakehouse (`spatial_grid.py`, `lakehouse.py`)
- **Decision:** Group events onto hexagonal cells (Uber H3 compatible) with a row-normalized $k$-ring spillover adjacency matrix $W$ (`7x7` verified), and enforce strict `event_ts <= as_of_ts` point-in-time reads in `PointInTimeFeatureStore`.
- **Why this over Flat Geo Joins & Standard Feature Lookups:** Neighboring demand/supply shocks bleed across cell boundaries; omitting $W$ biases treatment estimates upward, and `SELECT latest` feature lookups leak future realizations into historical training rows.

### ADR-002: Expanding Walk-Forward Forecasting + Split Conformal Intervals (`forecasting.py`)
- **Decision:** Evaluate statistical `RidgeAutoregressiveForecaster` (`SM_RMSE = 1.7007`, `MAPE = 0.0112`) against zero-shot seasonal/TSFM adapters (`TSFM_RMSE = 2.0797`, `MAPE = 0.0139`) strictly across `7` non-overlapping expanding folds, and calibrate finite-sample `split_conformal_interval` bands (`q_hat`) over held-out residuals.
- **Why this over Random K-Fold CV & Parametric Intervals:** Random CV leaks future seasonality into past folds, and Gaussian error assumptions under-cover heavy-tailed demand spikes.

### ADR-003: Orthogonalized DML CATE + Automated Refutations + DR-OPE (`causal_dml.py`, `recsys_ranker.py`)
- **Decision:** Estimate heterogeneous CATE via cross-fitted Double Machine Learning (`ATE = 2.2219` vs `2.20` ground truth, `AUUC = 1.8737`) gated by three automated refutation invariants (**Placebo** `-0.034`, **Random Common Cause** `2.1743`, **80% Subset**), and score ranking policies with both `inverse_propensity_score` (`IPS`) and variance-reduced **`doubly_robust_policy_value`** (`DR-OPE`), alongside full-corpus `ndcg_at_k` (sorting `IDCG` across all candidates rather than only retrieved top-$k$).
- **Why this over Raw IPS & Observational Uplift Trees:** Raw IPS exhibits high variance under small propensities, whereas DR-OPE stays unbiased if *either* the direct reward model or propensity model is well-specified.

### ADR-004: PyTorch Two-Tower + DCNv2 Feature Cross + MMoE + Temperature Scaling (`neural_ranker.py`)
- **Decision:** Combine Two-Tower user/item encoders, Hadamard product + DCNv2-style explicit residual feature cross (`x0 * tanh(W x0) + x0`), and a 3-expert MMoE predictor for joint `(CTR, Uplift)` optimization, calibrated post-hoc via Guo et al. Temperature Scaling (`log_temp` NLL optimization on held-out calibration split).
- **Why this over Dual-Tower Cosine Dot Product & Uncalibrated Logits:** Linear dot products cannot isolate non-linear cross-feature interactions, and multi-epoch neural binary cross-entropy drives uncalibrated probability confidence (`ECE = 0.3645`).
- **Observed PyTorch Verification:** Full-corpus **`NDCG@10 = 0.8342`** vs raw cosine `0.5276` (**`+0.3066`**), **`ECE` reduced by `-64.9%`** (`0.3645 -> 0.1279`), and **`AUUC = 0.7690`**.

### ADR-005: Wait-Free C++20 SPSC Ring Buffer with Fixed 64-Byte Cache Alignment (`cpp_engine/lockfree_ring.hpp`)
- **Decision:** Separate `head_`, `cached_tail_`, `tail_`, and `cached_head_` onto independent `alignas(64)` cache lines using `acquire`/`release` atomics and zero hot-path allocations. Explicitly pin `kCacheLineSize = 64` rather than `std::hardware_destructive_interference_size`.
- **Why Fixed 64B over `std::hardware_destructive_interference_size`:** GCC 15 (`-Werror=interference-size`) rejects `std::hardware_destructive_interference_size` in headers because its value varies with `-mtune` flags, risking silent ABI layout drift across translation units.
- **Verified Linux CI Results (`bench_ring.cpp`, 200,000 events):** Zero sanitizer errors under AddressSanitizer + UndefinedBehaviorSanitizer (`P50 = 503 ns`, `P99 = 37,188 ns`), plus Release `-O3` validation.
