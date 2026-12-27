# Scientific Validation Report — Item and Slate OPE

> **Historical report (release-hardening pass).** For the 2026-12-24 final completion pass, current numbers are **412 tests / 89.01% branch coverage**; this file is a historical 2026-12-23 report retained for detail. Current evidence is in `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/RELEASE_READINESS.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/UI_ACCEPTANCE_REPORT.md` and `docs/KNOWN_LIMITATIONS.md`. Statements below that cite 397/88.93%, 255/88.41%, old recommendation benchmark values or superseded statuses are historical. Quality elevation pass (2026-12-24 later): see `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md` and `docs/QUALITY_SCORECARD.md`; corrected benchmark NDCG@10 is 0.2222 vs cosine 0.1725, canonical locked final-test `engine_rank` is 0.2081, and production is not approved.


Date: 2026-12-23. Status: **synthetic validation and reference checks only; no estimator is claimed production-validated.** This report is an independent verification pass over the implementation and the recorded study described in [OPE_EVALUATION.md](OPE_EVALUATION.md). The recorded artifact is [`benchmarks/results/ope_validation_2026-12-23.json`](../benchmarks/results/ope_validation_2026-12-23.json); its manifest records commit `8005326` plus uncommitted work (`git_dirty: true`), the exact command, seed, packages and platform.

## 1. Scope and method

Reviewed files: `src/causal_stream/recsys_ranker.py`, `src/causal_stream/slate_ope.py`, `benchmarks/run_ope_validation.py`, `tests/test_ope_and_bandits.py`, `tests/test_slate_ope.py`, and the new `tests/test_ope_science.py`.

For item OPE, the implementation was checked against Su et al. (ICML 2020, "Doubly Robust Off-Policy Evaluation with Shrinkage"), Wang et al. (2017, Switch-DR), and the Open Bandit Pipeline (OBP) master implementations of `DoublyRobustWithShrinkage` and `SwitchDoublyRobust` (`obp/ope/estimators.py`). For slate OPE, each estimator was checked against OBP `SlateIndependentIPS`, `SlateRewardInteractionIPS` and `SlateCascadeDoublyRobust` (`obp/ope/estimators_slate.py`) and the cited papers (Li et al., KDD 2018; McInerney et al., KDD 2020; Kiyohara et al., WSDM 2022). The stale OBP package was not installed or executed; the comparison is source/formula inspection plus independent loop and exact-enumeration implementations in `tests/test_ope_science.py`.

The recorded Monte Carlo run uses 100 replications, 800 item rows per replicate, 150 slates of length 3 per replicate, 150 bootstrap resamples, seed 42, confidence 0.95, and status `SYNTHETIC`.

## 2. Input contract and DRos correction

Let row `i` have context `x_i`, logged action `a_i`, reward `r_i`, clipping limits `[clip_min, clip_max]`, behavior propensity `p_i`, target action probability/match `m_i`, and importance weight

`w_i = m_i / clip(p_i)`.

The Su et al. / OBP doubly robust estimators require **two** reward-model predictions:

- `q_hat(x_i, pi_e) = sum_a pi_e(a|x_i) q_hat(x_i, a)` — the target-policy direct value, reported as `target_predicted_rewards`;
- `q_hat(x_i, a_i)` — the prediction for the logged action, reported as `logged_predicted_rewards`.

The estimators are:

| Estimator | Value |
| :--- | :--- |
| IPS | `mean(w_i * r_i)` |
| SNIPS | `sum(w_i * r_i) / sum(w_i)` |
| DR | `mean(q_hat(x_i, pi_e) + w_i * (r_i - q_hat(x_i, a_i)))` |
| DRos | `mean(q_hat(x_i, pi_e) + w_o,i * (r_i - q_hat(x_i, a_i)))`, `w_o = lambda * w / (w^2 + lambda)` |
| Switch-DR | `mean(q_hat(x_i, pi_e) + w_s,i * (r_i - q_hat(x_i, a_i)))`, `w_s = w` when `w <= tau`, else `0` |

### Why the earlier DRos study was biased

The earlier code used one vector `predicted_rewards` as both the direct-method term and the residual baseline. The earlier study filled that vector with the oracle target direct value `V_e(x)`, so DRos computed

`V_e(x) + E_b[w_o(x, a) * (r - V_e(x))]`

instead of the Su et al. formula with `q_hat(x, a)` in the residual. Because `w_o` is a shrunken weight and does not have conditional mean one, the term `E_b[w_o(x, a) * (q(x, a) - V_e(x))]` does not vanish. The result was a systematic bias of about `-0.040` in the moderate-overlap study. DR happened to pass because `E_b[w|x] = 1`; Switch-DR showed the same issue when weak overlap triggered the switch.

The fix adds explicit `target_predicted_rewards` and `logged_predicted_rewards` inputs (and matching `baseline_target_predicted_rewards` / `baseline_logged_predicted_rewards`), plus optional two-model arguments on `doubly_robust_policy_value` and `shrinkage_doubly_robust`. The single-vector API remains for backwards compatibility, but every result reports `input_contract` (`two_model`, `legacy_single_model` or `mixed`) and a warning when a legacy or mixed contract is used. The validation harness now uses the two-model contract for both oracle and misspecified Q.

**Runtime integration (completed and corrected in the same release-hardening pass after this workstream's report):** the rank logger records `logged_predicted_rewards` = the policy's decision-time CTR prediction for the served logged item, and `target_predicted_rewards` = the mean per-item CTR over the target top-k set, the direct value `q_hat(x, pi_e)` for the deterministic top-k target policy. Matching `baseline_logged_predicted_rewards` and `baseline_target_predicted_rewards` are recorded too. A review probe showed that conditional per-position propensities and binary top-k membership are not a coherent item-level contract for stochastic logging. The exporter now emits the joint behaviour probability of the logged ordered slate (the product of conditional per-position propensities) as `propensity`, keeps the conditional value as `position_propensity`, and sets `action_match` to 1 only when the complete logged ordered slate exactly equals the target ordered top-k slate. `baseline_action_match` applies the same rule to the baseline slate. Rows are flagged `slate_reward_complete` and `ope_eligible`; Studio loads only eligible complete rows and the API logs every row for inspection. Row averages then equal slate-level IPS/SNIPS/DR/DRos estimators over complete slates. Exact-slate matching is unbiased but can have high variance under randomized logging and zero overlap when a greedy baseline slate differs from the target slate; the promotion gate fails closed on weak overlap/ESS rather than reporting false precision. One-sided payloads without the legacy vector now return HTTP 422; a legacy vector paired with one explicit field remains a valid two-model contract. The new test `test_runtime_stochastic_logs_use_exact_slate_contract_and_are_unbiased` uses 120 stochastic LinUCB decisions with known rewards and confirms IPS/DR/DRos estimates near the true target mean `0.5`. A soft/randomized target policy needs explicit target action probabilities or slate OPE. The Monte Carlo study in section 3 uses synthetic oracle/misspecified Q on the two-model contract, not runtime model predictions; runtime DRos/Switch-DR remain dependent on Q quality and are not real-data validated. Legacy single-vector payloads remain explicitly marked `legacy_single_model` and warned.

## 3. Item-level study results

Artifact command: `benchmarks/run_ope_validation.py --replications 100 --samples 800 --slates 150 --n-bootstrap 150 --seed 42 --json-out benchmarks/results/ope_validation_2026-12-23.json`.

Paired DR/DRos differences are candidate minus the behavior baseline on the same rows. Bias MC SE is the replicate standard deviation divided by `sqrt(100)`; CI coverage MC SE at nominal 0.95 is about 0.022.

### 3.1 Moderate overlap, oracle Q (`true target = 0.5350`)

| Estimator | Bias | Bias MC SE | Variance | RMSE | CI coverage | Mean CI width | Mean ESS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IPS | -0.0012 | 0.0034 | 0.00118 | 0.0342 | 0.93 | 0.1329 | 410.9 |
| SNIPS | -0.0011 | 0.0025 | 0.00061 | 0.0246 | 0.91 | 0.0918 | 410.9 |
| DR | -0.0010 | 0.0021 | 0.00045 | 0.0211 | 0.93 | 0.0829 | 410.9 |
| DRos | -0.0012 | 0.0013 | 0.00016 | 0.0128 | 0.95 | 0.0516 | 410.9 |
| Switch-DR | -0.0010 | 0.0021 | 0.00045 | 0.0211 | 0.93 | 0.0829 | 410.9 |

Paired DR: true `+0.1558`, bias `+0.0009`, RMSE `0.0138`, coverage `0.99`. Paired DRos: bias `+0.0005`, RMSE `0.0063`, coverage `0.99`.

### 3.2 Weak overlap, oracle Q (`true = 0.5208`, mean ESS 114.7)

| Estimator | Bias | Bias MC SE | Variance | RMSE | CI coverage | Mean CI width |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| IPS | +0.0063 | 0.0072 | 0.00519 | 0.0720 | 0.96 | 0.2769 |
| SNIPS | +0.0007 | 0.0046 | 0.00214 | 0.0461 | 0.94 | 0.1750 |
| DR | +0.0011 | 0.0043 | 0.00182 | 0.0424 | 0.91 | 0.1632 |
| DRos | +0.0004 | 0.0010 | 0.00010 | 0.0098 | 0.94 | 0.0377 |
| Switch-DR | +0.0012 | 0.0029 | 0.00083 | 0.0287 | 0.93 | 0.1024 |

Paired DR coverage `0.90`; paired DRos coverage `0.92`. DRos now has the lowest RMSE in this oracle-Q regime.

### 3.3 Very weak overlap, oracle Q (`true = 0.5350`, mean ESS 60.8)

| Estimator | Bias | Bias MC SE | Variance | RMSE | CI coverage | Mean CI width |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| IPS | +0.0127 | 0.0112 | 0.01247 | 0.1118 | 0.89 | 0.3980 |
| SNIPS | -0.0004 | 0.0066 | 0.00439 | 0.0659 | 0.89 | 0.2277 |
| DR | -0.0030 | 0.0067 | 0.00444 | 0.0664 | 0.87 | 0.2231 |
| DRos | -0.0013 | 0.0009 | 0.00008 | 0.0089 | 0.93 | 0.0338 |
| Switch-DR | -0.0018 | 0.0029 | 0.00082 | 0.0285 | 0.94 | 0.1086 |

### 3.4 Limited support, oracle Q (`true = 0.5350`)

Behavior puts zero probability on some actions while the target uses all actions. IPS and SNIPS are biased because unobserved target actions have no support; DR, DRos and Switch-DR remain near-unbiased only because the supplied direct value and logged-action Q are oracle. This is not a claim that OPE works under zero overlap when the reward model is wrong.

| Estimator | Bias | RMSE | CI coverage | Mean ESS |
| :--- | ---: | ---: | ---: | ---: |
| IPS | -0.4533 | 0.4533 | 0.00 | 667.4 |
| SNIPS | -0.2900 | 0.2903 | 0.00 | 667.4 |
| DR | -0.0002 | 0.0047 | 0.95 | 667.4 |
| DRos | -0.0002 | 0.0046 | 0.94 | 667.4 |
| Switch-DR | -0.0002 | 0.0047 | 0.95 | 667.4 |

### 3.5 Misspecified Q (`true = 0.5350`)

Both direct and logged-action Q are fixed at the constant `0.85`. DR stays near-unbiased for a coherent misspecified Q model (double robustness); DRos is biased by `+0.0466` with coverage `0.10`, which is expected for a non-mean-one shrunken weight when Q is wrong. Switch-DR equals DR here because all importance weights are at or below the default threshold 10; the unit tests exercise a low threshold where Switch-DR is biased under misspecified Q.

| Estimator | Bias | RMSE | CI coverage | Mean ESS |
| :--- | ---: | ---: | ---: | ---: |
| IPS | +0.0001 | 0.0343 | 0.93 | 410.3 |
| SNIPS | -0.0009 | 0.0238 | 0.93 | 410.3 |
| DR | -0.0011 | 0.0228 | 0.94 | 410.3 |
| DRos | +0.0466 | 0.0488 | 0.10 | 410.3 |
| Switch-DR | -0.0011 | 0.0228 | 0.94 | 410.3 |

## 4. Slate estimator verification and results

The implementation matches OBP's definitions:

- **IIPS:** per-slot contribution `r_i,l * (target marginal at position l) / (behavior marginal at position l)`, mean over slates of the slot sum.
- **RIPS:** `r_i,l * (target cumulative prefix propensity) / (behavior cumulative prefix propensity)`.
- **Cascade-DR:** `iw_l * (r_i,l - q_hat_observed_i,l) + iw_prev_l * expected_q_hat_target_i,l`, with `iw_prev` shifted one slot and fixed to `1` at slot 0 (matching OBP's reset at each slate boundary).

`tests/test_ope_science.py` adds (1) a loop-based independent reference implementation compared on random matrices for unclipped and clipped weights, and (2) an exact enumeration over all six length-2 slates with a cross-slot reward interaction. In that test IIPS shows a finite independence bias (`> 0.01`), while RIPS and Cascade-DR match the exact target value to `< 1e-12`. The API/validation matrices, propensity domain, complete-pair rules, clipping warnings, bootstrap resampling and numeric-overflow fail-closed paths remain covered by `tests/test_slate_ope.py` and `tests/test_slate_api.py`.

Recorded slate study (150 slates of length 3, 100 replications, oracle or 0.4x scaled Q; true value `1.1825`):

| Scenario | Estimator | Bias | Bias MC SE | Variance | RMSE | CI coverage | Mean ESS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate, oracle Q | IIPS | -0.0134 | 0.0092 | 0.00846 | 0.0925 | 0.93 | 362.4 |
| Moderate, oracle Q | RIPS | -0.0157 | 0.0135 | 0.01815 | 0.1350 | 0.88 | 233.5 |
| Moderate, oracle Q | Cascade-DR | -0.0047 | 0.0099 | 0.00988 | 0.0990 | 0.92 | 233.5 |
| Moderate, 0.4x Q | IIPS | +0.0034 | 0.0088 | 0.00773 | 0.0876 | 0.96 | 360.2 |
| Moderate, 0.4x Q | RIPS | +0.0166 | 0.0132 | 0.01729 | 0.1319 | 0.91 | 231.0 |
| Moderate, 0.4x Q | Cascade-DR | +0.0135 | 0.0115 | 0.01325 | 0.1153 | 0.91 | 231.0 |
| Weak overlap, oracle Q | IIPS | +0.0081 | 0.0127 | 0.01617 | 0.1268 | 0.93 | 215.5 |
| Weak overlap, oracle Q | RIPS | +0.0081 | 0.0421 | 0.17710 | 0.4188 | 0.84 | 50.1 |
| Weak overlap, oracle Q | Cascade-DR | +0.0171 | 0.0283 | 0.08006 | 0.2821 | 0.87 | 50.1 |
| Very weak overlap, oracle Q | IIPS | -0.0175 | 0.0242 | 0.05837 | 0.2410 | 0.90 | 85.0 |
| Very weak overlap, oracle Q | RIPS | -0.0242 | 0.1238 | 1.53321 | 1.2323 | 0.64 | 28.4 |
| Very weak overlap, oracle Q | Cascade-DR | +0.0398 | 0.1035 | 1.07041 | 1.0302 | 0.70 | 28.4 |

The moderate-overlap biases are within about 1-2 Monte Carlo standard errors of zero. Weak and very weak overlap sharply increase variance, lower ESS, and reduce percentile-bootstrap coverage for RIPS/Cascade-DR; this is a real limitation, not something the implementation hides. No real Open Bandit Dataset run or full OBP package comparison has been performed.

## 5. Exact and numerical checks in tests

`tests/test_ope_science.py` covers:

- exact replicated-population expectation of DR, DRos, Switch-DR and paired differences under oracle Q (two-model DRos bias zero, legacy single-vector DRos bias non-zero and warned);
- DR double robustness with misspecified coherent Q and the expected DRos/Switch-DR misspecification bias;
- clipping formula for all three slate estimators against an independent loop reference;
- exact enumeration showing IIPS bias under slot interaction while RIPS/Cascade-DR remain exact;
- invalid/non-finite two-model vectors and `mixed` input-contract warnings;
- standalone `doubly_robust_policy_value` and `shrinkage_doubly_robust` two-model behavior.

Existing tests cover input validation, propensities in `(0, 1]`, shape mismatches, clipping warnings, non-finite caps, overflow, bootstrap behavior, paired slate draws, API validation and advisory-only persistence.

## 6. Limitations and unresolved items

1. All results are synthetic. Real logged data, full Open Bandit Dataset runs and OBP package execution are still required before any real-world accuracy claim.
2. DRos is unbiased only under an adequate logged-action Q model and correct propensities/action probabilities. Under misspecified Q it is biased by design (shrinkage-variance trade-off). The gate must not treat DRos as doubly robust.
3. Switch-DR also needs a correct logged-action Q; when high-weight rows switch to DM, misspecified Q can bias it.
4. Limited or zero overlap cannot be repaired by IPS/SNIPS; DR/DRos/Switch-DR results under zero overlap are conditional on oracle Q. Promotion still requires overlap/support gates.
5. Percentile bootstrap intervals under-cover in very weak overlap for RIPS/Cascade-DR; anytime-valid/sequential intervals and per-segment intervals remain absent.
6. The runtime logger/API integration for the two-model contract is complete (`input_contract: two_model` verified in the browser flow), and its rows use joint propensities with exact ordered-slate matching so item-level row averages are coherent slate-level estimates for complete slates. The target policy remains deterministic top-k; its logged Q predictions are model outputs, not oracle Q; exact-slate matching can have high variance or zero overlap under weak support. The synthetic study validates the estimator implementation and contract, not real-traffic accuracy; legacy single-vector payloads remain labelled and warned.
7. MRDR, automatic PBM weighting, automatic slate OPE from logged joint propensities and real-data validation remain open. No production-readiness claim is made.
