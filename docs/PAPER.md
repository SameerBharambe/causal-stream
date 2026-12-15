# GeoCausalEngine: Leakage-Free Spatial Causal Inference, Conformal Forecasting, and Temperature-Scaled DCN-MMoE Ranking

**Author:** Sameer Satish Bharambe  
**License:** MIT  
**Code & Artifacts:** [`src/geo_causal_engine/`](../../src/geo_causal_engine/) · [`cpp_engine/`](../../cpp_engine/) · [`benchmarks/`](../../benchmarks/)

---

## Abstract

Real-time marketplace, pricing, and feed-ranking systems often degrade due to three subtle failure modes: temporal and spatial feature leakage between offline training and online serving, overconfident uncalibrated binary ranking logits, and memory-bandwidth stalls or false sharing on hot ingestion paths. GeoCausalEngine addresses these issues through strict offline/online separation. The offline Python engine pairs hexagonal k-ring spatial spillover graphs and point-in-time feature joins (`event_ts <= as_of_ts`) with 7-fold expanding walk-forward forecasting, finite-sample split conformal prediction bands, cross-fitted Double Machine Learning (DML) gated by automated refutations, Doubly-Robust Off-Policy Evaluation (DR-OPE), and a PyTorch Two-Tower + DCNv2 + Multi-Gate Mixture-of-Experts (MMoE) ranker calibrated via post-hoc temperature scaling. Across held-out splits, the temperature-scaled DCN-MMoE ranker reaches `NDCG@10 = 0.8342` (compared to `0.5276` for linear cosine dot product) while cutting Expected Calibration Error (ECE) by `64.9%` (`0.3645` to `0.1279`) with causal uplift `AUUC = 0.7690`. Online ingestion runs in a zero-allocation C++20 Single-Producer Single-Consumer (SPSC) lock-free ring buffer (`alignas(64)`) verified under AddressSanitizer and UndefinedBehaviorSanitizer in Linux CI (`P50 = 503 ns` across 200,000 events).

---

## 1. Introduction

Production decision platforms fail less from model expressiveness than from broken data contracts: future outcomes leaking into training features, neighboring geographic units violating independence assumptions, and probability predictions drifting far from empirical conversion rates. GeoCausalEngine encodes these invariants directly into tested library primitives rather than leaving them to ad-hoc pipeline discipline.

---

## 2. Architecture and Mathematical Formulations

### 2.1 Spatial Spillover and Point-in-Time Invariants
Events map to hexagonal bins (`spatial_grid.py`) connected by a row-normalized k-ring spillover adjacency matrix $W$, exposing neighbor treatment exposure explicitly to downstream estimators. `PointInTimeFeatureStore` enforces `event_ts <= as_of_ts` on offline historical joins (`get_as_of`), blocking look-ahead bias relative to online lookups (`get_online`).

### 2.2 Expanding Walk-Forward Forecasting and Split Conformal Intervals
`walk_forward_evaluate` compares statistical `RidgeAutoregressiveForecaster` (`SM_RMSE = 1.7007`, `MAPE = 0.0112`) against `SeasonalTSFMAdapter` (`TSFM_RMSE = 2.0797`, `MAPE = 0.0139`) strictly across 7 expanding chronological folds. To bound tail uncertainty without Gaussian error assumptions, `split_conformal_interval` computes the empirical $(1 - \alpha)$ quantile $\hat{q}$ over held-out calibration residuals $|y_i - \hat{y}_i|$, yielding finite-sample intervals $[\hat{y} - \hat{q}, \hat{y} + \hat{q}]$.

### 2.3 Orthogonalized DML, Automated Refutations, and DR-OPE
`estimate_dml_cate` orthogonalizes treatment $T$ and outcome $Y$ via cross-fitting to recover heterogeneous CATE (`ATE = 2.2219` vs true `2.20`, `AUUC = 1.8737`). Promotion gates verify invariance under three refutations:
1. **Placebo shuffling (`placebo_ate = -0.034`)**
2. **Random Common Cause (`rcc_ate = 2.1743`)**
3. **80% Random Subset stability**

For ranking policy evaluation, `recsys_ranker.py` implements both clipped `inverse_propensity_score` (`IPS = 2.125`) and variance-reduced **Doubly-Robust Off-Policy Evaluation**:

$$\widehat{V}_{\text{DR}} = \frac{1}{n} \sum_{i=1}^n \left[ \hat{r}(x_i) + \frac{\mathbb{I}_i}{\max(p_{\min}, e(x_i))} (r_i - \hat{r}(x_i)) \right].$$

### 2.4 PyTorch Two-Tower + DCNv2 Feature Cross + MMoE + Temperature Scaling
`TwoTowerMMoERanker` projects user/item features into normalized 16-D embeddings, forms `[u_raw, i_raw, u_emb, i_emb, u_emb * i_emb]`, applies a DCNv2 residual cross $x_1 = x_0 \odot \tanh(W x_0) + x_0$, and routes representations through 3 shared experts and task-specific softmax gates for CTR (`BCEWithLogitsLoss`) and uplift (`MSELoss`). After training, scalar temperature $T = \exp(\text{log\_temp})$ minimizes negative log-likelihood on a 300-row validation slice without altering rank order.

### 2.5 C++20 Lock-Free SPSC Ring (`cpp_engine/lockfree_ring.hpp`)
Producer (`head_`, `cached_tail_`) and consumer (`tail_`, `cached_head_`) indices sit on disjoint `alignas(64)` cache lines with `acquire`/`release` atomic fences and zero hot-path heap allocations.

---

## 3. Experimental Findings and Resolved Engineering Defects

| Component | Measured Outcome | Notes / Verified Scope |
| :--- | :---: | :--- |
| Full-Corpus `NDCG@10` | **`0.8342`** (vs `0.5276` Cosine) | Held-out 500-item split, 35 epochs |
| Calibration Error (`ECE`) | **`0.1279`** (vs `0.3645` uncalibrated) | `-64.9%` via Temperature Scaling |
| Causal Uplift (`AUUC`) | **`0.7690`** | Joint MMoE uplift head |
| Causal DML Verification | `ATE=2.2219` (true `2.20`), `Placebo=-0.034` | `RefutedOK=True`, `AUUC=1.8737` |
| C++20 Ring (`ASan+UBSan` CI) | **`P50 = 503 ns`**, `0` sanitizer errors | 200,000 events (`bench_ring.cpp`) |

**Key Bugs Caught During Development:**
1. **Partial-Slice `IDCG` in `ndcg_at_k`:** Earlier sorting of `relevances[:k]` inflated `NDCG@10` toward `1.0` even for weak rankings; sorting across the full candidate pool fixed metric discrimination.
2. **GCC 15 `-Werror=interference-size`:** Pinning `kCacheLineSize = 64` eliminated ABI mismatch warnings across flags in CMake CI.

---

## 4. Limitations and Scaling Notes
- `TwoTowerMMoERanker` benchmarks against controlled synthetic cross-feature distributions so experiments stay deterministic and fast in CI; swapping in sparse ID tables (`nn.EmbeddingBag`) scales to real MovieLens/Criteo datasets cleanly.
- `SeasonalTSFMAdapter` serves as a CPU baseline unless `chronos-forecasting` (`[full]` extra) is installed on GPU.
