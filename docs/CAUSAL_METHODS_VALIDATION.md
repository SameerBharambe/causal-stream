# Causal Methods Validation (2026-12-24)

## Scope and distinction

Recommendation quality, off-policy value estimation (OPE), treatment-effect
estimation and online experimentation are different questions:

- **OPE** estimates the value of a target policy from logged bandit feedback
  with behavior propensities. It requires overlap/positivity and correct
  propensities; it is not a guarantee of online lift.
- **Treatment-effect / uplift methods** (native DML in `causal_dml.py`, and
  external EconML/CausalML) estimate effects of an intervention, not the value
  of a logged recommendation slate. DML, causal forests and uplift learners are
  **not** used as OPE substitutes.
- **Online experiments** remain the reference for causal impact; the platform's
  SRM/CUPED/sequential diagnostics are unchanged.

## Independent reference comparison: Open Bandit Pipeline

- Dataset: Open Bandit Dataset `men` campaign, random log; days 0-2 only
  (same fitting/evaluation rows as the validation dry run of `obd-men-offpolicy-v1`).
  This is validation evidence, not the protected days 3-6 final result.
- Rows: 194,057; observed row-level CTR: 0.005210.
- Reward model: Beta(1,1)-smoothed position-action click rate fit on days 0-2.
- Behavior propensities: random log values; clipped at the listed floor.
- Reference package: PyPI `obp` 0.4.1; estimators **InverseProbabilityWeighting, SelfNormalizedInverseProbabilityWeighting, DirectMethod, DoublyRobust, DoublyRobustWithShrinkage**.
  DRos used `lambda_=10.0` with single-slot `action_dist`
  (third dimension 1, OBP default position slot 0); each row is evaluated at its
  logged position's policy and Q value.
- CausalStream implementations compared:
  - inline formulas in `research/benchmarks/run_causal_reference.py` for IPS, SNIPS,
    DM and DR (reproducing the frozen OBD runner definitions);
  - runtime functions in `src/causal_stream/recsys_ranker.py`:
    `importance_weighted_policy_value` (IPS), `self_normalized_ips` (SNIPS),
    `doubly_robust_policy_value` (DR; target and logged Q supplied separately; the
    function returns a value rounded to 4 decimals) and
    `shrinkage_doubly_robust` (DRos, shrinkage 10.0). The inline runner calls these
    same runtime functions for the table's `runtime` fields; DM is computed inline
    because there is no standalone runtime DM helper.
- **Agreement (inline formulas vs OBP):** maximum absolute difference across IPS,
  SNIPS, DM and DR over all four clipping floors and both target policies =
  5.204e-18 (identical formulas to floating-point tolerance).
- **Agreement (runtime functions vs OBP):** maximum absolute difference across IPS,
  SNIPS, DR and DRos = 4.668e-05
  (runtime estimators agree with OBP within 5e-5; the DR runtime helper rounds to 4 decimals). IPS, SNIPS and DRos match OBP to floating-point
  tolerance; DR differs by up to about 5e-5 because of the runtime 4-decimal
  rounding (the last table column shows the absolute DR runtime difference in
  units of 1e-4).

| Clip floor | Target policy | IPS (CS) | IPS (OBP) | SNIPS (CS) | SNIPS (OBP) | DR (CS) | DR (OBP) | DRos (CS) | DRos (OBP) | DM (CS) | ESS fraction | Max weight | abs DR runtime minus OBP x 1e4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | uniform_random | 0.005210 | 0.005210 | 0.005210 | 0.005210 | 0.005221 | 0.005221 | 0.005268 | 0.005268 | 0.005740 | 1.0000 | 1.0 | 0.21 |
| 0.01 | empirical_greedy_eps | 0.010573 | 0.010573 | 0.011197 | 0.011197 | 0.011384 | 0.011384 | 0.011792 | 0.011792 | 0.011898 | 0.0433 | 27.4 | 0.16 |
| 0.05 | uniform_random | 0.003065 | 0.003065 | 0.005210 | 0.005210 | 0.005435 | 0.005435 | 0.005445 | 0.005445 | 0.005740 | 1.0000 | 0.6 | 0.35 |
| 0.05 | empirical_greedy_eps | 0.006220 | 0.006220 | 0.011197 | 0.011197 | 0.011596 | 0.011596 | 0.011829 | 0.011829 | 0.011898 | 0.0433 | 16.1 | 0.04 |

For `uniform_random`, the target probability equals the behavior probability
(1/34). At a clipping floor of 0.01 (below 1/34) the weights are 1, so IPS equals
observed CTR (0.005210). At a floor of 0.05 every behavior propensity is clipped
to 0.05, giving equal weights of 0.588: IPS falls to 0.003065 while SNIPS stays
at observed CTR because each weight is the same. DM is independent of clipping
and differs because the reward model's average prediction does not equal the
realized click rate.

## Propensity-clipping sensitivity (empirical greedy policy, days 0-2)

| Clip floor | IPS | SNIPS | DR | DRos | DM | ESS fraction | Max weight | Rows below floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.010573 | 0.011197 | 0.011384 | 0.011792 | 0.011898 | 0.0433 | 27.4 | 0 |
| 0.02 | 0.010573 | 0.011197 | 0.011384 | 0.011792 | 0.011898 | 0.0433 | 27.4 | 0 |
| 0.05 | 0.006220 | 0.011197 | 0.011596 | 0.011829 | 0.011898 | 0.0433 | 16.1 | 194,057 |
| 0.10 | 0.003110 | 0.011197 | 0.011747 | 0.011852 | 0.011898 | 0.0433 | 8.1 | 194,057 |

Low effective sample size (ESS fraction around 0.043)
and large weights confirm poor overlap for the greedy target policy. IPS and SNIPS
change with the clipping floor while DM is invariant to clipping, as expected
from their formulas. This is a support problem, not an estimator implementation
bug; the frozen final OBD artifact (days 3-6) reports the same instability and
is not overwritten.

## What was not done

- EconML and CausalML were assessed (see `OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`)
  but not installed or integrated; no treatment-effect comparison against them
  was run. Existing native DML (`causal_dml.py`) retains its unit and refutation
  tests.
- No context-conditional OPE was estimated here; the reward model and behavior
  policy use position/action only.
- Confidence intervals for the validation comparison were not bootstrapped; the
  frozen final OBD report already contains timestamp-cluster bootstrap
  intervals for its estimators.
- Cross-fitting is not applicable to the table-only IPS/SNIPS/DR/DRos/DM
  estimators; it remains a property of the native DML workflow.
- The runtime and OBP comparison covers one real log (OBD men validation days
  0-2), two target policies, four clipping floors and one DRos shrinkage value;
  it is an implementation agreement check, not evidence of estimator accuracy on
  other policies or datasets.
