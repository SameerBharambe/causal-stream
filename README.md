# CausalStream

[![CI](https://github.com/SameerBharambe/causal-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/causal-stream/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-10B981.svg)](https://gitdiagram.com/SameerBharambe/causal-stream)
[![License: Evaluation Only](https://img.shields.io/badge/License-All_Rights_Reserved_(Eval_Only)-red.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Lock--Free-orange.svg)](cpp_engine/)
[![Tests](https://img.shields.io/badge/pytest-6%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Real-time C++20 lock-free feature streaming, zero-leakage Point-in-Time ML data contracts, Doubly-Robust Off-Policy Evaluation (`DR-OPE`), calibrated PyTorch DCNv2-MMoE ranking, and conformal forecasting.** Cuts out-of-time error by 68.8% by blocking future-data leakage, lifts ranking quality (`NDCG@10 = 0.8342`), slashes calibration error by 64.9%, and halves long-tail off-policy evaluation variance (`-51.1%`).

> **Connected AI Systems Portfolio:** [`OmniNano-X`](https://github.com/SameerBharambe/omni-nano-x) *(Train, Distill & Kernels)* $\to$ [`AegisTrust`](https://github.com/SameerBharambe/aegis-trust) *(Serve, Guard, RAG & Align)* $\to$ **`CausalStream`** *(C++20 Stream, Causal OPE & Rank)*

| Subsystem Status | `C++20 SPSC: 22.14 Mops/s` · `4P/4C MPMC: 14.40 Mops/s` · `ASan/UBSan: 0 Errors` · `DR-OPE: -51.1% Std` · `Pytest: 6/6` |
| :--- | :--- |

![CausalStream Product Walkthrough](docs/media/demo-preview.gif)

> **Interactive Assets & Deep Dives:** [Product Video (1080p MP4)](docs/media/showcase.mp4) · [5-Slide Architecture Deck (PDF)](docs/media/architecture-deck.pdf) · [Interactive Repo Map](https://gitdiagram.com/SameerBharambe/causal-stream) · [Research Paper](docs/PAPER.md) · [`paper.tex`](docs/paper.tex) · [ADRs](docs/ARCHITECTURE.md)

---

## Why This Exists (In Plain English)

In real-world AI ranking, experimentation, and real-time decision systems, models rarely fail because a network isn't big enough — they fail silently because:
1. **Future data leaks into training:** Joining the "latest" database row into yesterday's training row makes offline accuracy look artificially great while live production predictions break.
2. **Graph & neighbor spillover biases causal estimates:** Actions or promotions in one entity/cell spill effects into connected neighbors unless explicitly modeled via spillover adjacency $W$.
3. **Fake confidence scores & biased off-policy logging:** Neural rankers output overconfident probabilities (`ECE > 0.35`), and raw Inverse Propensity Scoring (`IPS`) explodes in variance under long-tail exploration.
4. **Slow lock-heavy ingestion queues:** Mutex locks and CPU cache-line false sharing bottleneck live feature streaming pipelines.

**CausalStream** solves all four cleanly:

| What Improved | Baseline | CausalStream | Verified Result | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Leakage Defense (`RMSE`)** | Naive `SELECT latest` (`8.5424`) | Point-in-Time Join (`ts <= as_of_ts`) | **`2.6664` (`-68.8%` test error)** | Out-of-time split |
| **Ranking Lift (`NDCG@10`)** | Linear Cosine (`0.5276`) | PyTorch DCNv2 + 3-Expert MMoE | **`0.8342` (`3-seed: 0.8494+/-0.0749`)** | Held-out 500-item split |
| **Probability Calibration (`ECE`)** | Raw Neural Logits (`0.3645`) | Guo Temperature Scaling | **`0.1279` (`-64.9%`)** | 300-row validation slice |
| **Uncertainty Bands** | Point predictions only | Split Conformal (`alpha = 0.10`) | **`0.93` empirical coverage** (`q_hat = 3.6618`) | 100-item calibration |
| **Causal Uplift Verification** | Raw correlation | Double ML + 3 Refutation Gates | **`ATE = 2.1152`** (true `2.2`, `Placebo = -0.1231`) | `RefutedOK = True` |
| **Ingestion Speed (`C++20`)** | `std::mutex` (`3.20` SPSC / `6.36` MPMC) | Lock-Free SPSC & 4P/4C MPMC + `ctypes` | **`22.14` SPSC / `14.40` MPMC `Mops/s`** | 200K events (Linux CI `-O3`) |
| **Long-Tail Logging Stability** | Raw IPS Estimator (`std = 0.2123`) | Doubly-Robust OPE (`DR-OPE`) | **`std = 0.1039` (`-51.1%` variance)** | 30 runs, Zipfian skew |
| **Public NYC TLC Taxi (`30K` rows)** | Leaky `5.7014`, Fare Bas `0.6438`, ECE `0.0925` | PIT + DCN-MMoE + Temp Scaling | **PIT `2.5193`, NDCG `0.6817`, ECE `0.0619`** | Real `2024-01` Parquet + Conformal `1.0` |

---

## High-Level Design (HLD)

CausalStream enforces a strict boundary between **Time-Safe Offline Training & Policy Evaluation** (which can only see `event_ts <= as_of_ts`) and **Zero-Allocation Online Streaming**:

![High-Level Architecture](docs/diagrams/architecture.svg)

<details>
<summary><b>Click to Expand: Interactive System Flow (Mermaid) & Low-Level Module Contracts (LLD)</b></summary>

```mermaid
flowchart LR
    E["Real-Time Event Stream"] --> H["1. Neighbor Spillover Matrix W"]
    H --> P["2. PointInTimeFeatureStore (event_ts <= as_of_ts)"]
    P --> F["3. 7-Fold Walk-Forward + Split Conformal"]
    F --> D["4. Causal DML + Placebo/RCC/Subset Gates"]
    D --> M["5. PyTorch DCNv2-MMoE + Temp Scaling"]
    E --> C["6. C++20 Lock-Free SPSC / MPMC Rings (alignas 64)"]
    C --> M
```

| Subsystem | Module Path | Key Classes / Functions | Core Engineering Invariants |
| :--- | :--- | :--- | :--- |
| **Neighbor Spillover Graph** | [`spatial_grid.py`](src/causal_stream/spatial_grid.py) | `latlon_to_hex`, `build_spillover_matrix` | Row-normalized $k$-ring spillover adjacency $W$ (`7x7`, `row_sum = 1.00`) |
| **Time-Safe Feature Store** | [`lakehouse.py`](src/causal_stream/lakehouse.py) | `PointInTimeFeatureStore` | Thread-safe `RLock` history index; `get_as_of` blocks future reads |
| **Conformal Forecasting** | [`forecasting.py`](src/causal_stream/forecasting.py) | `walk_forward_evaluate`, `split_conformal_interval` | 7 expanding chronological folds + distribution-free $\hat{q}$ intervals |
| **Causal DML & Refutations** | [`causal_dml.py`](src/causal_stream/causal_dml.py) | `estimate_dml_cate`, `uplift_auuc` | Cross-fitted CATE gated by Placebo, Random Common Cause, 80% Subset |
| **PyTorch DCN-MMoE & OPE** | [`neural_ranker.py`](src/causal_stream/neural_ranker.py), [`recsys_ranker.py`](src/causal_stream/recsys_ranker.py) | `TwoTowerMMoERanker`, `doubly_robust_policy_value` | DCNv2 + 3-expert MMoE + full-corpus `IDCG`; `DR-OPE` cuts Zipfian IPS std by **`-51.1%`** (`0.2123 -> 0.1039`) |
| **Wait-Free C++20 & Python Bridge** | [`cpp_engine/`](cpp_engine/), [`native_ring.py`](src/causal_stream/native_ring.py) | `LockFreeSpscRing`, `LockFreeMpmcRing`, `NativeSpscQueueBridge` | Disjoint `alignas(64)` cache lines, Mutex-vs-SPSC/MPMC bench + C ABI `ctypes` `.so` bridge |

</details>

---

## ML System Design & Measured Results

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary><b>Click to Expand: Trade-offs, Off-Policy Safety & Verified Benchmark Log</b></summary>

- **Offline-vs-Online Leakage Prevention:** `get_as_of(entity_id, as_of_ts)` guarantees training labels never peek at future covariates (`PIT_TestRMSE = 2.6664` vs `8.5424` for naive online joins).
- **Graph / Neighbor Interference Modeling:** Modeling neighborhood spillover explicitly via row-normalized $W$ prevents neighbor promotions from biasing treatment estimates.
- **Full-Corpus Metric Hygiene & Calibration:** Sorting `IDCG` across all candidate items prevents truncated `IDCG@k` distortion; post-hoc Guo temperature scaling (`log_temp` NLL minimization) drops ECE `-64.9%` without permuting top-$k$ rank order.
- **Off-Policy Safety (`DR-OPE`):** Pairs causal uplift with clipped Doubly-Robust Off-Policy Evaluation (`DR_OPE = 0.7388`), remaining unbiased if either the direct reward model or propensity model is accurate.
- **Honest Scope:** Neural ranker ablations train deterministically on synthetic cross-feature distributions so CI executes fast on CPU; real user/item sparse ID tables plug cleanly into `TwoTowerMMoERanker`.

```text
PIT vs Leaky Join RMSE  : PIT_TestRMSE=2.6664 vs NaiveLeaky_TestRMSE=8.5424
Walk-Forward Forecast   : SM_RMSE=2.4215 (MAPE=0.0141) | TSFM_RMSE=2.5667 | folds=7
Split Conformal (90%)   : q_hat=3.6618 | EmpiricalCoverage=0.93
Causal DML & Refutation : ATE=2.1152 (true=2.2) | Placebo=-0.1231 | RCC=2.1002 | RefutedOK=True
Zipfian OPE Std (30run) : Raw_IPS_Std=0.2123 vs DoublyRobust_Std=0.1039 (-51.1%)
PyTorch DCN-MMoE Ranker : NDCG@10=0.8342 (3-seed 0.8494+/-0.0749, Cos 0.5276) | ECE 0.3645 -> 0.1279
C++20 CI (-O3 Linux)    : SPSC=22.14 vs 3.20 Mutex | 4P/4C MPMC=14.40 vs 6.36 Mutex | ctypes OK
NYC TLC 2024-01 (30K)   : PIT RMSE=2.5193 vs Leaky=5.7014 (-55.8%) | ConformalCov=1.0 (q=7.1421)
NYC TLC MMoE Ranker     : NDCG@10=0.6817 vs FareBaseline=0.6438 | ECE 0.0925 -> 0.0619 (-33.1%)
```

</details>

---

## Quickstart & Reproducibility

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=causal_stream
uv run python benchmarks/run_bench.py
uv run python benchmarks/run_public_eval.py --max-rows 30000
```

---

## Documentation Index
- **Research Paper:** [`docs/PAPER.md`](docs/PAPER.md) · [`docs/paper.tex` (LaTeX)](docs/paper.tex)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Milestone Notes:** [`001 Spatial DML & C++20`](docs/lab-updates/001-v0.1-spatial-dml-and-cpp20.md) · [`002 MMoE Calibration & IDCG Fix`](docs/lab-updates/002-v0.2-mmoe-calibration-and-asan.md)
