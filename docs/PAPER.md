# CausalStream: Leakage-Free Point-in-Time Streaming, Doubly-Robust Off-Policy Evaluation, Conformal Forecasting, and Calibrated DCNv2-MMoE Ranking

**Author:** Sameer Satish Bharambe  
**License:** All Rights Reserved (Source-Available Evaluation Only)  
**Source & Benchmarks:** [`src/causal_stream/`](../src/causal_stream/) · [`cpp_engine/`](../cpp_engine/) · [`benchmarks/`](../benchmarks/) · [`LaTeX Source (paper.tex)`](paper.tex)

> **Scope note (December 2026):** This document is the original research write-up. Its benchmark numbers come from earlier synthetic or historical runs and the C++ figures differ from the local VM rerun in the README. Current product positioning, paired OPE gate details, bitemporal features, verified checks and remaining gaps are recorded in [`README.md`](../README.md), [`docs/OPE_EVALUATION.md`](OPE_EVALUATION.md) and [`docs/RELEASE_READINESS.md`](RELEASE_READINESS.md). Do not cite these historical numbers as current production evidence.

---

## Abstract

Real-time AI ranking, off-policy experimentation, and forecasting systems fail silently when future realizations leak into training features, neighboring entities violate causal independence assumptions, binary neural logits turn overconfident, or ingestion queues suffer lock contention. **CausalStream** encodes temporal, causal, and hardware invariants directly into tested Python and C++20 primitives. Enforcing point-in-time feature joins (`event_ts <= as_of_ts`) cuts out-of-time RMSE by `68.8%` relative to naive future-leaked lookups (`2.6664` vs `8.5424`). A PyTorch Two-Tower + DCNv2 + 3-expert MMoE ranker achieves `NDCG@10 = 0.8342` (`3-seed mean: 0.8494+/-0.0749` vs `0.5276` linear cosine) while post-hoc Guo temperature scaling reduces Expected Calibration Error (`ECE`) by `64.9%` (`0.3645 -> 0.1279`) with causal uplift `AUUC = 0.7690`, and `DR-OPE` cuts Zipfian IPS variance by `51.1%`. Split conformal bands achieve `0.93` empirical coverage against a `0.90` target, and the C++20 lock-free SPSC (`22.14 Mops/s`) & 4P/4C Vyukov MPMC (`14.40 Mops/s` vs `6.36 Mops/s` Mutex) rings pass zero-error ASan/UBSan + `ctypes` ABI checks in Linux CI.

---

## 1. Plain-English Overview & System Design

Decision platforms fail far more often from broken data contracts than from weak model backbones. CausalStream separates **Offline Time-Safe Estimation** (strictly bounded by `as_of_ts`) from **Online Low-Latency Streaming** (64-byte cache-aligned C++20 queues), ensuring neither side silently corrupts the other.

---

## 2. Architecture & Mathematical Formulations

### 2.1 Spatial Spillover & Point-in-Time Invariants
*In plain terms: never let tomorrow's data leak into today's training features, and account for spillover between neighboring city zones.*

Events map to hexagonal bins connected via row-normalized $k$-ring spillover matrix $W$ (`7x7`, `row_sum = 1.00`). `PointInTimeFeatureStore` enforces `event_ts <= as_of_ts` on historical `get_as_of` lookups, cutting test RMSE from `8.5424` (naive `get_online`) to `2.6664` (`-68.8%`).

### 2.2 Expanding Walk-Forward Forecasting & Split Conformal Intervals
*In plain terms: evaluate forecasts strictly in chronological order and wrap predictions in distribution-free error bars backed by real held-out mistakes.*

Seven chronological expanding folds yield `SM_RMSE = 2.4215` (`MAPE = 0.0141`) vs seasonal baseline `TSFM_RMSE = 2.5667` (`MAPE = 0.0159`). `split_conformal_interval` sets $\hat{q}$ as the empirical $(1 - \alpha)$ residual quantile $|y_i - \hat{y}_i|$ on calibration data:

$$\mathcal{C}_{1-\alpha}(x) = \left[\hat{y}(x) - \hat{q},\; \hat{y}(x) + \hat{q}\right], \qquad \hat{q} = 3.6618 \implies \text{Empirical Coverage} = 0.93 \;(\text{target } 0.90).$$

### 2.3 Orthogonal DML, Refutation Gates & Doubly-Robust OPE
*In plain terms: isolate true causal impact from confounding variables, run three sanity checks that must pass before accepting the estimate, and evaluate ranking policies safely.*

Cross-fitted Double Machine Learning recovers `ATE = 2.1152` (ground truth `2.20`, `AUUC = 1.8649`) while passing **Placebo** (`-0.1231`), **Random Common Cause** (`2.1002`), and **80% Random Subset** refutations. `recsys_ranker.py` implements Doubly-Robust Off-Policy Evaluation (`DR_OPE = 0.7388`):

$$\widehat{V}_{\text{DR}} = \frac{1}{n} \sum_{i=1}^n \left[ \hat{r}(x_i) + \frac{\mathbb{I}_i}{\max(p_{\min}, e(x_i))} (r_i - \hat{r}(x_i)) \right].$$

### 2.4 PyTorch Two-Tower + DCNv2 + MMoE + Temperature Scaling
*In plain terms: capture non-linear user-item feature combinations across clicks and causal uplift simultaneously, then rescale raw logits so predicted probabilities match real outcomes.*

`TwoTowerMMoERanker` forms `[u_raw, i_raw, u_emb, i_emb, u_emb * i_emb]`, applies a DCNv2 residual cross $x_1 = x_0 \odot \tanh(W x_0) + x_0$, and blends 3 experts through separate CTR and uplift gates. Optimizing scalar temperature $T = \exp(\text{log\_temp})$ on a 300-row validation slice preserves rank order while slashing ECE by `64.9%`.

### 2.5 C++20 Lock-Free SPSC Ring (`cpp_engine/lockfree_ring.hpp`)
Producer (`head_`, `cached_tail_`) and consumer (`tail_`, `cached_head_`) atomics reside on disjoint `alignas(64)` cache lines (`kCacheLineSize = 64`), avoiding false sharing and heap allocations.

---

## 3. Experimental Findings & Engineering Fixes

| Experiment / Check | Baseline | CausalStream | Verified Scope |
| :--- | :---: | :---: | :--- |
| Feature Join Out-of-Time RMSE | `8.5424` (Leaky) | **`2.6664`** (PIT) | `-68.8%` test RMSE |
| Full-Corpus `NDCG@10` | `0.5276` (Cosine) | **`0.8342`** (DCN-MMoE) | 500-item held-out split |
| Calibration Error (`ECE`) | `0.3645` (Raw) | **`0.1279`** (`T`-scaled) | `-64.9%` via Guo scaling |
| Causal Uplift (`AUUC`) | — | **`0.7690`** | Joint MMoE uplift head |
| Causal DML + Refutations | — | `ATE = 2.1152` (true `2.20`) | `Placebo = -0.1231`, `RefutedOK = True` |
| Two-Stage 10K Retrieval + DR-OPE | — | `P50 = 13.78 ms`, `NDCG@10 = 0.9292` | `DR_OPE = 0.7388` |
| Zipfian Off-Policy Variance | `0.2123` std (Raw IPS) | **`0.1039` std** (`DR-OPE`) | `-51.1%` variance (30 runs) |
| C++20 Lock-Free (`Release -O3` Linux CI) | `std::mutex` (`3.20` SPSC / `6.36` MPMC) | **`22.14` SPSC / `14.40` MPMC `Mops/s`** | `ctypes` `.so` + ASan/UBSan CI OK |
| **Public NYC TLC Taxi (`2024-01`, `30K` rows)** | Leaky `5.7014` RMSE, `0.6438` NDCG@10, `0.0925` ECE | **`2.5193` PIT, `0.6817` MMoE, `0.0619` ECE** | Real Parquet (`Conformal=1.0`, `q=7.1421`) |

**Key Engineering Defects Resolved:**
1. **Truncated `IDCG` in `ndcg_at_k`:** Earlier evaluation sorted `relevances[:k]`, compressing weak rankings near `1.0`; sorting `IDCG` over the full candidate pool restored metric discrimination.
2. **GCC 15 `-Werror=interference-size`:** Pinning `kCacheLineSize = 64` eliminated ABI mismatch warnings across compiler flags in Linux CMake CI.

---

## 4. Limitations and Scaling Notes
- `TwoTowerMMoERanker` runs on deterministic synthetic cross-feature distributions for fast CI verification and adapts directly to real sparse ID datasets via `nn.EmbeddingBag`.
- `SeasonalTSFMAdapter` serves as a lightweight CPU baseline unless `chronos-forecasting` is installed on GPU.
