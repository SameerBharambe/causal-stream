# GeoCausalEngine

[![CI](https://github.com/SameerBharambe/geo-causal-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/geo-causal-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Lock--Free-orange.svg)](cpp_engine/)
[![Tests](https://img.shields.io/badge/pytest-5%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Sub-15ms C++20 Lock-Free Ranking, Spatial Spillover Graphs, Conformal Walk-Forward Forecasting, Causal DML Decisioning & PyTorch Two-Tower DCN-MMoE Ranker**

## Showcase Video & Architecture Deck

- **1080p Showcase Video:** [`docs/media/showcase.mp4`](docs/media/showcase.mp4) · [Watch / Download](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-5.1)
- **Architecture Deck (PDF / Canva):** [`docs/media/architecture-deck.pdf`](docs/media/architecture-deck.pdf) · [View in Canva](https://canva.link/f1cem3u9ia09wme)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Architecture

```mermaid
flowchart LR
    Events["Spatiotemporal Events"] --> Hex["Uber H3 / Hex Grid + Spillover W"]
    Hex --> Store["Point-in-Time Feature Store (as_of_ts)"]
    Store --> Forecast["Walk-Forward Forecast + Split Conformal"]
    Forecast --> DML["Double ML CATE + Placebo/RCC/Subset Refutations"]
    DML --> Ranker["Two-Tower + DCNv2 + MMoE + Temperature Scaling"]
    Store --> Ring["C++20 Lock-Free SPSC Ring (alignas 64)"]
    Ring --> Ranker
```

## Components

1. **Offline Decision & Lakehouse Brain (`src/geo_causal_engine/`):**
   - **Geospatial Spillover & Point-in-Time Store (`spatial_grid.py`, `lakehouse.py`):** Axial hex / Uber H3 spatial binning + row-normalized `k`-ring matrix `W` + strict `event_ts <= as_of_ts` leakage prevention.
   - **Walk-Forward Forecasting & Split Conformal (`forecasting.py`):** Expanding walk-forward evaluation (`RidgeAutoregressiveForecaster` vs `SeasonalTSFMAdapter`) + finite-sample `split_conformal_interval`.
   - **Causal Double ML (`causal_dml.py`):** Orthogonalized DML CATE estimation gated by Placebo, Random Common Cause, and Subset refutations + `AUUC`.
   - **Two-Stage & Neural MMoE RecSys (`recsys_ranker.py`, `neural_ranker.py`):** PyTorch **Two-Tower + DCNv2 Explicit Feature Cross + 3-Expert MMoE** calibrated via **Temperature Scaling**, evaluated using full-corpus `NDCG@10`, `ECE`, `IPS`, and **`doubly_robust_policy_value` (DR-OPE)**.
2. **Online C++20 Hot Path (`cpp_engine/`):**
   - Wait-free SPSC ring buffer with explicit `alignas(64)` cache-line isolation, verified under **ASan + UBSan** and `-O3` in Linux CI.

## Verified Benchmark & Test Results

| Benchmark / Check | Result | Scope |
| :--- | :--- | :--- |
| **Pytest Suite (`uv run pytest -v`)** | **5/5 passed** | Hex spillover, PIT store, DML refutations, DR-OPE, Conformal, PyTorch MMoE |
| **PyTorch DCN-MMoE Ranker (`neural_ranker.py`)** | **`NDCG@10 = 0.8342`** (vs Cosine `0.5276`), **`AUUC = 0.7690`** | Held-out 500-item split (full-corpus IDCG) |
| **Post-Hoc Temperature Scaling** | **`ECE = 0.1279`** (down from uncalibrated `0.3645`, **`-64.9%`**) | Calibrated over 300-row validation split |
| **Causal DML & Walk-Forward (`run_bench.py`)** | `ATE = 2.2219` (true `2.2`), `Placebo = -0.034`, `RefutedOK = True` | `7` walk-forward folds (`SM_RMSE = 1.7007`) |
| **C++20 SPSC Ring (`Linux CI ASan+UBSan`)** | **`P50 = 503 ns`**, `0` sanitizer errors (`200,000` events) | Automated CMake CI (`bench_ring.cpp`) |

## Quickstart

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=geo_causal_engine
uv run python benchmarks/run_bench.py
```
