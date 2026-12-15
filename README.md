# GeoCausalEngine

[![CI](https://github.com/SameerBharambe/geo-causal-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/geo-causal-engine/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-10B981.svg)](https://gitdiagram.com/SameerBharambe/geo-causal-engine)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Lock--Free-orange.svg)](cpp_engine/)
[![Tests](https://img.shields.io/badge/pytest-5%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Spatial Spillover Graphs, Point-in-Time Feature Joins, Split Conformal Forecasting, Causal DML Refutations, PyTorch DCNv2-MMoE Ranking, and C++20 Lock-Free Ingestion.**

![GeoCausalEngine Interactive Demo Preview](docs/media/demo-preview.gif)

> **Media & Technical Docs:** [1080p Showcase Video (MP4)](docs/media/showcase.mp4) · [Watch on invideo](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-5.1) · [Architecture Slides (PDF)](docs/media/architecture-deck.pdf) · [Canva Deck](https://canva.link/f1cem3u9ia09wme) · [Technical Paper](docs/PAPER.md) · [ADRs](docs/ARCHITECTURE.md)

---

## Subsystem Lifecycle Status

| Subsystem | Module Path | Status | Verification Scope |
| :--- | :--- | :--- | :--- |
| **Hex Spillover & PIT Lakehouse** | `spatial_grid.py`, `lakehouse.py` | Active | Row-normalized $W$ `(7,7)`, strict `event_ts <= as_of_ts` |
| **Conformal Walk-Forward Forecast** | `forecasting.py` | Active | 7-fold expanding splits + `split_conformal_interval` |
| **Orthogonal DML + Refutations** | `causal_dml.py` | Active | CATE + Placebo, RCC, Subset gates + AUUC |
| **PyTorch DCNv2-MMoE + DR-OPE** | `neural_ranker.py`, `recsys_ranker.py` | Active | Temp scaling calibration, full-corpus `NDCG@10`, `DR-OPE` |
| **C++20 Wait-Free SPSC Ring** | `cpp_engine/` | Active (CI Verified) | `alignas(64)` atomics, ASan + UBSan & Release `-O3` |

---

## Architecture & Measured Delta

![System Architecture Diagram](docs/diagrams/architecture.svg)

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary>Mermaid Architecture Source (Diagram-as-Code)</summary>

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

</details>

---

## Verified Benchmarks & CI Checks

| Check / Script | Observed Output | Condition |
| :--- | :--- | :--- |
| **`uv run pytest -v`** | `5/5` passed, `0` Bandit Medium/High issues | Local + GitHub Actions Linux CI (PyTorch CPU) |
| **`neural_ranker.train_and_evaluate_mmoe()`** | `NDCG@10 = 0.8342` (vs `0.5276` Cosine), `AUUC = 0.7690` | 500-item held-out test split |
| **Post-Hoc Temperature Scaling** | `ECE = 0.1279` (down from `0.3645`, `-64.9%`) | 300-row validation calibration |
| **`benchmarks/run_bench.py`** | `ATE = 2.2219` (true `2.2`), `Placebo = -0.034`, `RefutedOK = True` | 7 expanding folds (`SM_RMSE = 1.7007`) |
| **`cpp_engine/bench_ring.cpp` (Linux CI)** | `P50 = 503 ns` under ASan + UBSan (`200,000` events) | Automated CMake CI (`build-asan`, `build-rel`) |

---

## Quickstart & Dispatches

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=geo_causal_engine
uv run python benchmarks/run_bench.py
```

- **Technical Paper:** [`docs/PAPER.md`](docs/PAPER.md)
- **Engineering ADRs:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Lab Dispatches:** [`001 Spatial DML & C++20`](docs/lab-updates/001-v0.1-spatial-dml-and-cpp20.md) · [`002 MMoE Calibration & IDCG Fix`](docs/lab-updates/002-v0.2-mmoe-calibration-and-asan.md)
