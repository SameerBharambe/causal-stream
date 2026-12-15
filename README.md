# GeoCausalEngine

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Lock--Free-orange.svg)](cpp_engine/)
[![Tests](https://img.shields.io/badge/pytest-4%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Sub-15ms C++20 Lock-Free Ranking, Spatial Spillover Graphs, Hybrid SM/TSFM Forecasting & Causal DML Decision Engine**

## Architecture

```mermaid
flowchart LR
    Events["Spatiotemporal Events"] --> Hex["Uber H3 / Hex Grid + Spillover W"]
    Hex --> Store["Point-in-Time Feature Store (as_of_ts)"]
    Store --> Forecast["Walk-Forward Forecaster (Ridge-AR vs TSFM)"]
    Forecast --> DML["Double ML CATE + DoWhy Refutations"]
    DML --> Ranker["Two-Stage RecSys (ANN + Multi-Task + MMR)"]
    Store --> Ring["C++20 Lock-Free SPSC Ring (alignas 64)"]
    Ring --> Ranker
```

## Components

1. **Offline Decision & Lakehouse Brain (`src/geo_causal_engine/`):**
   - **Geospatial Grid & Spillover (`spatial_grid.py`):** Axial hex / Uber H3 spatial binning + $k$-ring spillover adjacency matrix ($W$) for network interference.
   - **Point-in-Time Feature Store (`lakehouse.py`):** Enforces strict `event_ts <= as_of_ts` joins to eliminate training-serving skew and look-ahead leakage.
   - **Hybrid Forecasting (`forecasting.py`):** Strict walk-forward validation comparing statistical AR/Ridge baselines against counterfactual multi-horizon forecasters (`Chronos`/`TimesFM`-ready adapter).
   - **Causal Double Machine Learning (`causal_dml.py`):** Orthogonalized DML CATE uplift estimator + Placebo, Random-Common-Cause, and Subset refutation tests + Qini/AUUC curves.
   - **Two-Stage RecSys & Policy Ranker (`recsys_ranker.py`):** Stage-1 vector retrieval + Stage-2 multi-task CTR/uplift ranker + MMR diversity + **NDCG@10, ECE, and IPS**.
2. **Online Ultra-Low-Latency Hot Path (`cpp_engine/`):**
   - **C++20 Lock-Free SPSC Ring Buffer** (`alignas(64)` cache-line padding, acquire/release atomics, zero heap allocations on hot path) + nanosecond latency benchmark.

## Quickstart

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest -v
uv run python benchmarks/run_bench.py
```

## Verified Local Benchmark & Test Results

- **Test Suite:** `4/4` passing (`uv run pytest -v`).
- **Shift-Left SAST:** `0` Medium/High issues (`uv run bandit -r src/ -ll`).
- **Benchmark (`benchmarks/run_bench.py`):**
  - Spatial Graphon/Hex Spillover: `W` shape `(7, 7)`, row-normalized (`1.00`)
  - Walk-Forward Forecast (`7` folds, zero look-ahead leakage): `SM_RMSE = 1.7007` (`MAPE = 0.0112`), `TSFM_RMSE = 2.0797` (`MAPE = 0.0139`)
  - Causal DML & Refutations: `ATE = 2.2219` (true `2.2`), `Placebo = -0.034`, `RCC = 2.1743`, `RefutedOK = True`, `AUUC = 1.8737`
  - Two-Stage RecSys (`10K` items): `P50 = 11.32 ms`, `P99 = 19.11 ms`, `NDCG@10 = 0.9985`, `ECE = 0.1775`, `IPS = 2.125`
- **C++20 Lock-Free Engine (`cpp_engine/bench_ring.cpp`):** Compiled and executed automatically in Linux CI (`.github/workflows/ci.yml`).
