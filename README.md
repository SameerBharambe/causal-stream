# GeoCausalEngine

[![CI](https://github.com/SameerBharambe/geo-causal-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/geo-causal-engine/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-10B981.svg)](https://gitdiagram.com/SameerBharambe/geo-causal-engine)
[![License: Evaluation Only](https://img.shields.io/badge/License-All_Rights_Reserved_(Eval_Only)-red.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Lock--Free-orange.svg)](cpp_engine/)
[![Tests](https://img.shields.io/badge/pytest-6%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Time-safe marketplace forecasting, causal uplift estimation, calibrated PyTorch recommendation ranking, and sub-microsecond C++20 event ingestion.** Cuts out-of-time error by 68.8% by blocking future-data leakage, lifts ranking quality +58% (`NDCG@10`), and trims confidence calibration error by 64.9%.

![GeoCausalEngine Product Walkthrough](docs/media/demo-preview.gif)

> **Media & Deep Dives:** [Product Video (1080p MP4)](docs/media/showcase.mp4) · [Slides (PDF)](docs/media/architecture-deck.pdf) · [Research Paper (Markdown)](docs/PAPER.md) · [LaTeX Manuscript (`paper.tex`)](docs/paper.tex) · [Architecture & ADRs](docs/ARCHITECTURE.md)

---

## Why This Exists (In Plain English)

In real-world delivery, pricing, and feed-ranking teams, models rarely fail because a neural network isn't big enough — they fail silently because:
1. **Future data leaks into training:** Joining the "latest" database row into yesterday's training row makes offline accuracy look artificially great while live production predictions break.
2. **Neighbors affect each other:** Raising surge or promo incentives in one city zone spills demand into adjacent neighborhoods.
3. **Fake confidence scores:** Neural click models output overconfident probabilities (`ECE > 0.35`), distorting ad/marketplace auctions.
4. **Slow lock-heavy ingestion queues:** Mutex locks and CPU cache-line false sharing bottleneck live feature pipelines.

**GeoCausalEngine** solves all four cleanly:

| What Improved | Baseline | GeoCausalEngine | Verified Result | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Leakage Defense (`RMSE`)** | Naive `SELECT latest` (`8.5424`) | Point-in-Time Join (`ts <= as_of_ts`) | **`2.6664` (`-68.8%` test error)** | Out-of-time split |
| **Ranking Lift (`NDCG@10`)** | Linear Cosine (`0.5276`) | PyTorch DCNv2 + 3-Expert MMoE | **`0.8342` (`+0.3066`)** | Held-out 500-item split |
| **Probability Calibration (`ECE`)** | Raw Neural Logits (`0.3645`) | Guo Temperature Scaling | **`0.1279` (`-64.9%`)** | 300-row validation slice |
| **Uncertainty Bands** | Point predictions only | Split Conformal (`alpha = 0.10`) | **`0.93` empirical coverage** (`q_hat = 3.6618`) | 100-item calibration |
| **Causal Uplift Verification** | Raw correlation | Double ML + 3 Refutation Gates | **`ATE = 2.1152`** (true `2.2`, `Placebo = -0.1231`) | `RefutedOK = True` |
| **Ingestion Speed (`C++20`)** | `std::mutex` Deque (`3.66 Mops/s`, `15.77 ms` P50) | Lock-free `alignas(64)` SPSC + `ctypes` | **`23.54 Mops/s` (`6.4x` faster), `37.1 us` P50** | 200K events (Linux CI `-O3`) |
| **Long-Tail Logging Stability** | Raw IPS Estimator (`std = 0.2123`) | Doubly-Robust OPE (`DR-OPE`) | **`std = 0.1039` (`-51.1%` variance)** | 30 runs, Zipfian skew |

---

## High-Level Design (HLD)

GeoCausalEngine enforces a strict boundary between **Time-Safe Offline Training** (which can only see `event_ts <= as_of_ts`) and **Zero-Allocation Online Ingestion**:

![High-Level Architecture](docs/diagrams/architecture.svg)

```mermaid
flowchart LR
    E["City / User Event Stream"] --> H["1. Hex Spatial Grid + Neighbor Matrix W"]
    H --> P["2. PointInTimeFeatureStore (event_ts <= as_of_ts)"]
    P --> F["3. 7-Fold Walk-Forward + Split Conformal"]
    F --> D["4. Causal DML + Placebo/RCC/Subset Gates"]
    D --> M["5. PyTorch DCNv2-MMoE + Temp Scaling"]
    E --> C["6. C++20 Wait-Free SPSC Ring (alignas 64)"]
    C --> M
```

---

## Low-Level Design (LLD)

| Subsystem | Module Path | Key Classes / Functions | Core Engineering Invariants |
| :--- | :--- | :--- | :--- |
| **Spatial Spillover** | [`spatial_grid.py`](src/geo_causal_engine/spatial_grid.py) | `latlon_to_hex`, `build_spillover_matrix` | Row-normalized $k$-ring neighbor graph $W$ (`7x7`, `row_sum = 1.00`) |
| **Time-Safe Feature Store** | [`lakehouse.py`](src/geo_causal_engine/lakehouse.py) | `PointInTimeFeatureStore` | Thread-safe `RLock` history index; `get_as_of` blocks future reads |
| **Conformal Forecasting** | [`forecasting.py`](src/geo_causal_engine/forecasting.py) | `walk_forward_evaluate`, `split_conformal_interval` | 7 expanding chronological folds + distribution-free $\hat{q}$ intervals |
| **Causal DML & Refutations** | [`causal_dml.py`](src/geo_causal_engine/causal_dml.py) | `estimate_dml_cate`, `uplift_auuc` | Cross-fitted CATE gated by Placebo, Random Common Cause, 80% Subset |
| **PyTorch DCN-MMoE & OPE** | [`neural_ranker.py`](src/geo_causal_engine/neural_ranker.py), [`recsys_ranker.py`](src/geo_causal_engine/recsys_ranker.py) | `TwoTowerMMoERanker`, `doubly_robust_policy_value` | DCNv2 + 3-expert MMoE + full-corpus `IDCG`; `DR-OPE` cuts Zipfian IPS std by **`-51.1%`** (`0.2123 -> 0.1039`) |
| **Wait-Free C++20 & Python Bridge** | [`cpp_engine/`](cpp_engine/), [`native_ring.py`](src/geo_causal_engine/native_ring.py) | `LockFreeSpscRing`, `NativeSpscQueueBridge` | Disjoint `alignas(64)` cache lines, Mutex-vs-SPSC contention benchmark + C ABI `ctypes` `.so` bridge |

---

## ML System Design

- **Offline-vs-Online Leakage Prevention:** `get_as_of(entity_id, as_of_ts)` guarantees training labels never peek at future covariates (`PIT_TestRMSE = 2.6664` vs `8.5424` for naive online joins).
- **Spatial Interference Modeling:** Modeling neighborhood spillover explicitly via row-normalized $W$ prevents neighbor promotions from biasing treatment estimates.
- **Full-Corpus Metric Hygiene & Calibration:** Sorting `IDCG` across all candidate items prevents truncated `IDCG@k` distortion; post-hoc Guo temperature scaling (`log_temp` NLL minimization) drops ECE `-64.9%` without permuting top-$k$ rank order.
- **Off-Policy Safety (`DR-OPE`):** Pairs causal uplift with clipped Doubly-Robust Off-Policy Evaluation (`DR_OPE = 0.7388`), remaining unbiased if either the direct reward model or propensity model is accurate.
- **Honest Scope:** Neural ranker ablations train deterministically on synthetic cross-feature distributions so CI executes fast on CPU; real user/item sparse ID tables plug cleanly into `TwoTowerMMoERanker`.

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

---

## Quickstart & Reproducibility

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=geo_causal_engine
uv run python benchmarks/run_bench.py
```

---

## Documentation Index
- **Research Paper:** [`docs/PAPER.md`](docs/PAPER.md) · [`docs/paper.tex` (LaTeX)](docs/paper.tex)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Milestone Notes:** [`001 Spatial DML & C++20`](docs/lab-updates/001-v0.1-spatial-dml-and-cpp20.md) · [`002 MMoE Calibration & IDCG Fix`](docs/lab-updates/002-v0.2-mmoe-calibration-and-asan.md)
