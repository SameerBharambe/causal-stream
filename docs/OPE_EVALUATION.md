# OPE Evaluation and Promotion Gate

> **Historical report (release-hardening pass).** For the 2026-12-24 final completion pass, current numbers are **412 tests / 89.01% branch coverage**; this file is a historical 2026-12-23 report retained for detail. Current evidence is in `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/RELEASE_READINESS.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/UI_ACCEPTANCE_REPORT.md` and `docs/KNOWN_LIMITATIONS.md`. Statements below that cite 397/88.93%, 255/88.41%, old recommendation benchmark values or superseded statuses are historical. Quality elevation pass (2026-12-24 later): see `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md` and `docs/QUALITY_SCORECARD.md`; corrected benchmark NDCG@10 is 0.2222 vs cosine 0.1725, canonical locked final-test `engine_rank` is 0.2081, and production is not approved.


This note describes the off-policy evaluation (OPE) implementation in `src/causal_stream/recsys_ranker.py`, its assumptions and its limits. It is not a substitute for a full statistical validation on representative logged data. The independent verification report is [SCIENTIFIC_VALIDATION_REPORT.md](SCIENTIFIC_VALIDATION_REPORT.md).

## Estimators and input contract

Let row `i` have observed reward `r_i`, logging-policy propensity `p_i`, target-policy action probability/match `m_i ∈ [0, 1]`, and importance weight `w_i = m_i / clip(p_i)` with propensities clipped to `[clip_min, clip_max]` (default `0.05` to `1.0`). Let:

- `q_hat_i^tgt = q_hat(x_i, pi_e) = sum_a pi_e(a|x_i) q_hat(x_i, a)` be the target-policy direct value, passed as `target_predicted_rewards`;
- `q_hat_i^log = q_hat(x_i, a_i)` be the prediction for the logged action, passed as `logged_predicted_rewards`.

| Estimator | Formula | Assumption / note |
| :--- | :--- | :--- |
| IPS | `mean(w_i * r_i)` | Unbiased under correct propensities, clipping aside; high variance under weak overlap |
| SNIPS | `sum(w_i * r_i) / sum(w_i)` | Self-normalized; ratio bias |
| DR | `mean(q_hat_i^tgt + w_i * (r_i - q_hat_i^log))` | Doubly robust when both Q terms come from one coherent reward model; consistent when propensities are correct |
| DRos | `mean(q_hat_i^tgt + w_o,i * (r_i - q_hat_i^log))`, `w_o = λ / (w² + λ) * w` | Su et al. (2020), default `λ = 10`; unbiased under oracle logged-action Q, biased when Q is misspecified because `w_o` is not mean-one |
| Switch-DR | `mean(q_hat_i^tgt + w_s,i * (r_i - q_hat_i^log))`, `w_s = w` when `w <= τ`, else `0` | Wang et al. (2017), default `switch_threshold` `τ = 10`; switches high-weight rows to the direct method, so misspecified Q can bias it |

The formulas match Su et al. (ICML 2020) and the Open Bandit Pipeline (`DoublyRobustWithShrinkage`, `SwitchDoublyRobust`). They require **separate** target direct-value and logged-action Q predictions. Passing only the legacy single `predicted_rewards` vector is still supported for backwards compatibility, but the result then reports `input_contract: "legacy_single_model"` (or `"mixed"` when only one side has separate fields) and includes a warning. Legacy single-vector mode is not a validated unbiased DRos/Switch-DR contract: if the vector is a target direct value, `V_e(x) + w_o * (r - V_e(x))` is biased because `E[w_o|x] != 1`; if it is a logged-action Q, using it as the direct term is also wrong.

Field combinations in `evaluate_ope`:

- `predicted_rewards` + `logged_predicted_rewards`: legacy vector supplies the target direct value, explicit field supplies logged-action Q.
- `predicted_rewards` (as logged-action Q) + `target_predicted_rewards`: explicit field supplies target direct value.
- both `target_predicted_rewards` and `logged_predicted_rewards`: explicit two-model contract; legacy vector is ignored for estimation.
- Paired baseline fields follow the same rules: `baseline_action_match` must accompany baseline predictions; `baseline_predicted_rewards` is the legacy target value, with optional `baseline_target_predicted_rewards` and `baseline_logged_predicted_rewards`. If `baseline_target_predicted_rewards` is explicit, a logged-action residual is required through `baseline_logged_predicted_rewards` or the legacy `baseline_predicted_rewards`.

The same two-model arguments are available on `doubly_robust_policy_value` and `shrinkage_doubly_robust`.

One-sided explicit fields without the legacy positional vector are rejected: `/v1/ope/evaluate` returns HTTP 422 when neither `predicted_rewards` nor both `target_predicted_rewards` and `logged_predicted_rewards` are supplied, or when only one explicit field is supplied without `predicted_rewards`. A legacy vector paired with one explicit field is a valid two-model contract (each supplies the missing side) and is labelled `two_model`; the state layer no longer copies the logged-action vector into the target-direct slot or substitutes zeros.

**Runtime integration (implemented and corrected in the release-hardening pass):** rank decisions log separate `logged_predicted_rewards` (the policy's decision-time CTR prediction for each served logged item) and `target_predicted_rewards` (the mean per-item CTR over the target top-k set, i.e. the direct value `q_hat(x, pi_e)` for the deterministic top-k target policy), plus `baseline_logged_predicted_rewards` and `baseline_target_predicted_rewards`. `/v1/ope/logs` exposes these fields, and the ranker also records the ordered target and baseline top-k slate ids. Export rows use the exact ordered-slate contract:

- `propensity` is the **joint** behaviour probability of the logged ordered slate (the product of conditional per-position propensities, equal to `joint_propensity`). `position_propensity` retains the conditional per-position value.
- `action_match` is `1.0` only when the complete logged ordered slate equals the target ordered top-k slate; `target_position_action_match` retains per-item top-k membership. `baseline_action_match` uses the same exact-slate rule for the baseline top-k slate.
- `logged_predicted_reward` is the per-item logged-action CTR and `target_predicted_reward` is the policy's mean top-k CTR repeated per row; baseline rows follow the same rule.
- `slate_reward_complete` and `ope_eligible` mark whether every slate item has an explicit reward (zero rewards must be logged explicitly) and whether the decision is usable for OPE. Fallback decisions and incomplete slates are ineligible; Studio loads only `ope_eligible` rows, and direct API callers must apply the same filter.

With complete eligibility the item-level row average equals the slate-level IPS/SNIPS/DR/DRos/Switch-DR estimator over the deterministic ordered top-k target slate. This is coherent for stochastic logging: the conditional propensities are never used alone, and unmatched ordered slates carry zero importance weight. The cost is variance: under a randomized behaviour policy, exact ordered-slate matches can be rare, so ESS and overlap diagnostics can fail the promotion gate closed (as they should when support is weak). A baseline-only greedy shadow stream whose slate differs from the target top-k has zero overlap and cannot pass the gate; it does not fabricate target value. A soft or randomized target policy, or per-position estimates for arbitrary slates, still needs explicit marginal propensities or the advisory slate OPE matrices. Runtime logged Q predictions are model outputs, not oracle Q, so DRos/Switch-DR remain model-dependent and the synthetic validation does not prove real-traffic accuracy. `tests/test_integration_hardening.py::test_runtime_stochastic_logs_use_exact_slate_contract_and_are_unbiased` exercises 120 stochastic LinUCB decisions end to end and checks that IPS, DR and DRos recover the known target mean reward `0.5`.

Bootstrap confidence intervals resample the independent unit: rows by default, or whole clusters when `clusters` are supplied. Percentile quantiles use `alpha = (1 - confidence) / n_comparisons` (Bonferroni). `n_comparisons` lets a caller account for multiple policies or candidate comparisons. This is a simple correction, not a full family-wise error procedure for adaptive selection.

## Influence and segment diagnostics

- **Influence rows:** for each estimator the report lists up to five rows with the largest absolute contribution to the point estimate, each with original row `index`, signed `contribution` and `abs_share` (share of total absolute contribution). These are diagnostics; they do not remove rows or change estimates.
- **ESS fraction:** `ess_fraction = ESS / n`. Use `min_ess_fraction` (default `0.0`, disabled) to add a relative ESS requirement alongside absolute `min_ess`.
- **Segments:** supply `segments` with one label per row (strings or integers, at most 50 unique labels). Each segment reports `n`, IPS/SNIPS/DR/DRos/Switch-DR, baseline DRos and paired DRos difference when paired data exists, ESS, ESS fraction, overlap, action coverage, support violations and an `eligible_for_gate` flag (`n >= min_segment_size`, default 30). Segment estimates are point diagnostics with no per-segment confidence intervals.

## Paired candidate-versus-baseline comparison

`evaluate_ope` accepts baseline action match and baseline predictions (legacy or two-model). It evaluates the baseline with the same rows, reward vector, propensity clipping and bootstrap row/cluster weights. Each paired result reports:

- candidate value and baseline value;
- the paired difference `candidate - baseline` on the same logged rows;
- bootstrap standard error and confidence interval for the difference.

Candidate and baseline point estimates are never subtracted using independent bootstrap draws. The API reports `baseline_source` as `paired_data`, `caller_scalar` or `none`.

With the default gate setting `require_paired_baseline=True`, a scalar `baseline_value` alone cannot pass the gate. A legacy scalar-only gate is available only with the explicit `require_paired_baseline=False` option.

## Support and weight diagnostics

Every report includes:

- support floor (default `0.01`), mean action match and overlap fraction (mean target-policy action match on rows whose raw propensity is at least the support floor);
- action coverage (fraction of rows with positive action match);
- count and fraction of support violations (rows with positive target action match whose raw propensity is below the support floor);
- propensity minimum and quantiles (5%, 50%, 95%, max);
- raw and clipped maximum importance weight;
- clipped weight quantiles (50%, 95%, 99%).

ESS is the Kish effective sample size of clipped IPS weights: `(sum w)² / sum(w²)`. `min_ess` (default `100`) is a configurable diagnostic threshold. High ESS does not prove adequate action support or unbiased reward predictions.

## Sensitivity analysis

The report includes:

- direct-method baseline (`mean(q_hat^tgt)`);
- clipping grid (`clip_min` values `0.01, 0.05, 0.1, 0.25`) with DR, DRos and Switch-DR values;
- DRos shrinkage grid (`{0, 1, 10, 100, shrinkage}`; with default `shrinkage=10` this is `0, 1, 10, 100`);
- top-row influence diagnostics for every estimator.

Large swings across these settings indicate that the estimate depends on a few high-weight rows.

## Slate-level estimators (IIPS, RIPS, Cascade-DR)

`src/causal_stream/slate_ope.py` and `POST /v1/ope/slate/evaluate` (scope `ope`) implement slate-level estimators independently from the formulas and assumptions of Open Bandit Pipeline (Li et al., KDD 2018; McInerney et al., KDD 2020; Kiyohara et al., WSDM 2022):

| Estimator | Inputs | Slot/slate contribution |
| :--- | :--- | :--- |
| IIPS | `pscore_item_position`, `target_pscore_item_position` | `r_i,l * target_item_pos / behavior_item_pos`, averaged over slots and slates; assumes slot rewards are independent given item and position |
| RIPS | `pscore_cascade`, `target_pscore_cascade` | `r_i,l * target_cascade / behavior_cascade`, averaged over slots and slates; assumes a cascade reward-interaction model and cumulative prefix propensities |
| Cascade-DR | Cascade propensity pair plus `q_hat_observed` and `expected_q_hat_target` | `iw * (r - q_hat_observed) + iw_prev * expected_q_hat_target`, where `iw = target_cascade / behavior_cascade` and `iw_prev` is shifted one slot with `1` at slot 0 |

All matrices are `n_slates x slate_length` (maximum 2,000 slates, length 1-20 in the API). A pair must be supplied completely; missing pairs fail closed. Estimators run only when their complete input set exists. Optional weight clipping (`clip_min`, `clip_max`) changes the estimand and is flagged in warnings. Bootstrap resamples whole slates with paired draws across estimators; ESS is Kish ESS on flattened clipped prefix weights and `ess_fraction = ESS / (n_slates * slate_length)` (for Cascade-DR, `max_weight` also accounts for the fixed slot-0 control weight of `1.0`). The response includes per-estimator value, std, CI, ESS, max weight, clipping flag, top slate contributions, warnings and assumptions.

Independent checks in `tests/test_ope_science.py` compare the implementation with a loop-based reference on clipped and unclipped weights and with an exact enumeration over all slates. IIPS shows finite bias when slot rewards interact; RIPS and Cascade-DR remain exact under that interaction when cognate propensities and Q are supplied.

Slate OPE is **advisory only**: it does not write a promotion gate, does not change `last_gate`, and cannot authorize rollout advancement. Each call is audited as `ope.slate_evaluate` with `report_id`, canonical `input_digest`, current policy-version snapshot and `advisory_only: true`.

## Promotion gate

`evaluate_promotion_gate` fails closed unless all checks pass:

1. `ess`: ESS is at least `min_ess` and `ess_fraction` is at least `min_ess_fraction` (default `0.0`, disabled).
2. `paired_baseline`: paired DR and paired DRos data exist.
3. `paired_ci_lower_above_threshold`: both paired DR and paired DRos lower confidence bounds exceed `min_practical_gain` (default `0.0`, i.e. the paired lower bound must be strictly positive).
4. `overlap_support`: support violation fraction is at most `max_support_violation_fraction` (default `1%`), overlap fraction is at least `min_overlap_fraction` (default `0.5`), and action coverage is at least `min_action_coverage` (default `0.05`; also must be positive).
5. `max_weight`: maximum clipped importance weight is at most `max_weight_threshold` (default `100`).
6. `placebo_refutation`, `rcc_refutation`, `subset_refutation`: all three causal refutations pass.
7. `calibration_ece`: ECE is provided and at most `ece_threshold`.
8. `spillover_handled`: when the caller-supplied spillover matrix `W` has off-diagonal weight, cluster aggregation must be applied (unless the caller explicitly disables that requirement in a direct library call).
9. `segment_safety`: added only when `max_segment_regression` is set. Every supplied segment must have at least `min_segment_size` rows and a paired DRos difference at or above `-max_segment_regression`. Missing segments, undersized segments, missing paired differences or an evaluation with no segments fail closed. This is a point-estimate guardrail, not a multiplicity-controlled segment test.
10. `policy_approval`: added only when `CAUSALSTREAM_REQUIRE_POLICY_APPROVAL=1` (`PlatformState(require_policy_approval=True)`). Both the current baseline and current candidate immutable policy versions must exist and have status `approved`; missing, pending or rejected versions fail the gate closed.

The API adds rollout-binding checks so a passing report only authorizes one promotion stage for the current candidate, baseline, catalog size, feature-contract hash, immutable policy version IDs and version digests. When policy approval is enabled, approval state is rechecked at rollout time. Policy registration always creates a new pending immutable version and clears `last_gate`; approve or reject pending versions through `POST /v1/rankers/approve` (admin scope), and list history through `GET /v1/rankers/versions`. The overlap defaults are deliberately conservative: a policy whose target mass mostly lies on actions with weak logged support is blocked, and a caller that lowers the threshold does so explicitly.

## Assumptions and current limits

- **SUTVA and interference:** the estimator assumes logged rewards are not affected by other users/items. A caller-supplied `W` warns about spillover and switches to cluster aggregation only when `clusters` are supplied. `W` is not inferred from an exposure graph, and cluster-randomized, switchback or two-sided interference designs are not implemented.
- **Slate logging and paired flow:** the online logger stores per-position propensities and the joint ordered-slate propensity, plus policy identifier/version, eligible candidates, policy config hash, feature-contract hash, model version, decision-time target-policy predictions/action matches, baseline predictions/action matches, fallback flags and reward timestamps. The export and Studio can populate paired baseline arrays from those fields. Item-level OPE rows use joint ordered-slate propensities and exact ordered-slate target/baseline matching with complete-slate eligibility flags; the per-position conditional propensity is kept separately as `position_propensity`, and incomplete/fallback rows are excluded from Studio OPE loading. A soft/randomized target policy would still need explicit per-action target probabilities. Slate-level IIPS/RIPS/Cascade-DR require an explicit caller payload (`POST /v1/ope/slate/evaluate`) with behavior/target propensities (and Q matrices for Cascade-DR); they do not yet consume the logger's joint propensity automatically.
- **Position bias:** PBM examination estimates are a diagnostic report. They are not yet used as position-aware reward weights in OPE.
- **Estimator coverage:** IPS, SNIPS, DR, DRos, Switch-DR and advisory slate IIPS/RIPS/Cascade-DR exist. MRDR is not implemented. Switch-DR switches to the direct method above `switch_threshold`; choosing that threshold changes the estimator and should be predeclared.
- **DRos/Switch-DR assumptions:** the earlier systematic DRos bias (-0.040, coverage 0.22) came from reusing the target direct value as the logged-action residual. The two-model contract removes that bias under oracle logged-action Q (recorded bias -0.0012 moderate, +0.0004 weak, -0.0013 very weak). DRos is still biased when Q is misspecified (+0.0466, coverage 0.10 in the constant-0.85 scenario); it is not doubly robust. Switch-DR can also be biased when Q is misspecified and high-weight rows switch to DM. Runtime payloads that omit the new fields remain explicitly marked `legacy_single_model`.
- **Slate assumptions:** IIPS/RIPS/Cascade-DR are conditional on caller-supplied propensities and click/reward assumptions; Cascade-DR uses caller-supplied observed and target-expected Q values. They do not fit propensities or reward models and their estimates are not proof of unbiased real-world policy value. Under very weak overlap RIPS/Cascade-DR variance is large and percentile-bootstrap coverage falls to 0.64-0.70 in the recorded study.
- **Segment safety:** segment rows are point estimates without per-segment confidence intervals or multiple-testing control. The segment gate is an explicit heuristic; lowering `min_segment_size` increases noise, and undersized segments fail the gate closed. With clusters, segment estimates renormalize row weights inside each segment, so they are descriptive rather than equal-cluster estimates.
- **Influence diagnostics:** influence rows report absolute contribution shares; they do not yet include deletion/refit influence or robust confidence intervals.
- **Causal refutations:** caller-supplied booleans remain an attestation path for trusted callers. Set `CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS=1` to require server-computed DML refutations on `causal_data`.
- **Multiple comparisons:** Bonferroni adjustment is available through `n_comparisons`; selection-aware, anytime-valid or sequential inference is not implemented.
- **Benchmark scope:** synthetic tests and the Monte Carlo study below show implementation behavior and known-ground-truth bias/coverage under simulated logging. They do not establish real-world OPE accuracy, CI coverage or promotion safety.

## Validation in this repository

Tests in `tests/test_ope_and_bandits.py`, `tests/test_ope_science.py`, `tests/test_serving_api.py`, `tests/test_integration_hardening.py`, `tests/test_slate_ope.py`, `tests/test_slate_api.py` and `tests/test_policy_registry.py` cover item-level paired differences and gates, handle-computed slate IIPS/RIPS/Cascade-DR formulas, two-model and legacy contracts, one-sided payload rejection, exact replicated-population and enumeration checks, clipping, partial-input and shape/probability validation, paired slate bootstrap, advisory slate API and audit trail, immutable policy versions, approval decisions, approval-gated promotion and an end-to-end stochastic runtime-log ground-truth check. `benchmarks/run_ope_validation.py` runs a reproducible known-ground-truth Monte Carlo study with manifest provenance; the recorded run is [`benchmarks/results/ope_validation_2026-12-23.json`](../benchmarks/results/ope_validation_2026-12-23.json). Full metrics, assumptions and limitations are in [`docs/SCIENTIFIC_VALIDATION_REPORT.md`](SCIENTIFIC_VALIDATION_REPORT.md).

Recorded study (`status: SYNTHETIC`, seed 42, 100 replications, 800 logged rows per item replicate, 150 slates of length 3 per slate replicate, 150 bootstrap resamples, confidence 0.95):

| Part / scenario | Estimator | True value | Bias | RMSE | CI coverage | Mean ESS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Item, moderate overlap, oracle Q | IPS | 0.535 | -0.001 | 0.034 | 0.93 | 410.9 |
| Item, moderate overlap, oracle Q | SNIPS | 0.535 | -0.001 | 0.025 | 0.91 | 410.9 |
| Item, moderate overlap, oracle Q | DR | 0.535 | -0.001 | 0.021 | 0.93 | 410.9 |
| Item, moderate overlap, oracle Q | DRos | 0.535 | -0.001 | 0.013 | 0.95 | 410.9 |
| Item, moderate overlap, oracle Q | Switch-DR | 0.535 | -0.001 | 0.021 | 0.93 | 410.9 |
| Item, weak overlap, oracle Q | IPS | 0.521 | +0.006 | 0.072 | 0.96 | 114.7 |
| Item, weak overlap, oracle Q | SNIPS | 0.521 | +0.001 | 0.046 | 0.94 | 114.7 |
| Item, weak overlap, oracle Q | DR | 0.521 | +0.001 | 0.042 | 0.91 | 114.7 |
| Item, weak overlap, oracle Q | DRos | 0.521 | +0.000 | 0.010 | 0.94 | 114.7 |
| Item, weak overlap, oracle Q | Switch-DR | 0.521 | +0.001 | 0.029 | 0.93 | 114.7 |
| Item, very weak overlap, oracle Q | IPS | 0.535 | +0.013 | 0.112 | 0.89 | 60.8 |
| Item, very weak overlap, oracle Q | DR | 0.535 | -0.003 | 0.066 | 0.87 | 60.8 |
| Item, very weak overlap, oracle Q | DRos | 0.535 | -0.001 | 0.009 | 0.93 | 60.8 |
| Item, very weak overlap, oracle Q | Switch-DR | 0.535 | -0.002 | 0.029 | 0.94 | 60.8 |
| Item, limited support, oracle Q | IPS | 0.535 | -0.453 | 0.453 | 0.00 | 667.4 |
| Item, limited support, oracle Q | SNIPS | 0.535 | -0.290 | 0.290 | 0.00 | 667.4 |
| Item, limited support, oracle Q | DR | 0.535 | -0.000 | 0.005 | 0.95 | 667.4 |
| Item, limited support, oracle Q | DRos | 0.535 | -0.000 | 0.005 | 0.94 | 667.4 |
| Item, moderate overlap, misspecified Q (0.85) | DR | 0.535 | -0.001 | 0.023 | 0.94 | 410.3 |
| Item, moderate overlap, misspecified Q (0.85) | DRos | 0.535 | +0.047 | 0.049 | 0.10 | 410.3 |
| Slate, moderate overlap, oracle Q | IIPS | 1.1825 | -0.013 | 0.093 | 0.93 | 362.4 |
| Slate, moderate overlap, oracle Q | RIPS | 1.1825 | -0.016 | 0.135 | 0.88 | 233.5 |
| Slate, moderate overlap, oracle Q | Cascade-DR | 1.1825 | -0.005 | 0.099 | 0.92 | 233.5 |
| Slate, moderate overlap, misspecified Q (0.4x) | IIPS | 1.1825 | +0.003 | 0.088 | 0.96 | 360.2 |
| Slate, moderate overlap, misspecified Q (0.4x) | RIPS | 1.1825 | +0.017 | 0.132 | 0.91 | 231.0 |
| Slate, moderate overlap, misspecified Q (0.4x) | Cascade-DR | 1.1825 | +0.014 | 0.115 | 0.91 | 231.0 |
| Slate, weak overlap, oracle Q | IIPS | 1.1825 | +0.008 | 0.127 | 0.93 | 215.5 |
| Slate, weak overlap, oracle Q | RIPS | 1.1825 | +0.008 | 0.419 | 0.84 | 50.1 |
| Slate, weak overlap, oracle Q | Cascade-DR | 1.1825 | +0.017 | 0.282 | 0.87 | 50.1 |
| Slate, very weak overlap, oracle Q | IIPS | 1.1825 | -0.018 | 0.241 | 0.90 | 85.0 |
| Slate, very weak overlap, oracle Q | RIPS | 1.1825 | -0.024 | 1.232 | 0.64 | 28.4 |
| Slate, very weak overlap, oracle Q | Cascade-DR | 1.1825 | +0.040 | 1.030 | 0.70 | 28.4 |

Paired DR difference (item, moderate, oracle Q) has bias +0.0009 and coverage 0.99; paired DRos difference has bias +0.0005 and coverage 0.99. Weak and very weak overlap sharply lower ESS and widen intervals, as expected; RIPS/Cascade-DR variance rises most for slate prefixes. The study is synthetic and sample-sized for a reproducible record; full Open Bandit Dataset bias/coverage validation has not been run.
