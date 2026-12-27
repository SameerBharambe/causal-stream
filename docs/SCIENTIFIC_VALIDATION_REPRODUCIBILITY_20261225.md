# Scientific Validation and Reproducibility Report — 2026-12-25

**Scope:** correctness of implemented OPE/causal estimators and diagnostics, propensity logging, causal refutation helpers, canonical evaluation protocol integrity, artifact provenance, and reproducibility of reported numbers. This report is an internal validation; no external peer review or third-party rerun exists.

## 1. Evidence base

| Evidence | Location | Verification this pass |
| :--- | :--- | :--- |
| Full test suite (includes OPE, slate OPE, science, causal, experimentation tests) | `tests/` | **487 passed, 1 skipped, 88.61% branch coverage** with embedded PostgreSQL (final post-audit rerun); `docs/acceptance/architecture-product-audit-20261225/pytest_coverage.log` |
| Fresh controlled benchmark | `benchmarks/run_bench.py` | Exit 0; `benchmark.log` |
| Frozen verification | `research/benchmarks/verify_artifacts.py` | 11/11 artifacts, 22 manifests, 34 dataset hashes, 98 matching code hashes, 60 disclosed drift entries, **failures: []**; `verify_artifacts.log` |
| OBP formula parity fixture | `docs/acceptance/production-uplift-20261225/science/ope_reference_fixture.json` | Prior fixture; **max delta 2.22e-16** across 4 estimators (IPS/SNIPS/DR/DRos); regression tests pass in full suite |
| Historical scientific report | `docs/SCIENTIFIC_VALIDATION_REPORT.md`, `docs/OPE_EVALUATION.md` | Historical details retained; superseded counts/status are not used here |
| Real-data frozen artifacts | `research/experiments/*/final.json`, `validation.json`, manifests | Hash/manifest/ledger verification passed; see [HEAD_TO_HEAD_BENCHMARK_REPORT_20261225.md](HEAD_TO_HEAD_BENCHMARK_REPORT_20261225.md) |
| New decision/outcome ledger integration | `src/causal_stream/ingestion.py`, `src/causal_stream/state.py`, `src/causal_stream/api.py` | `tests/test_ingestion.py`, `tests/test_outcome_integration.py` |

## 2. Estimator and statistical correctness

### 2.1 Item-level OPE (IPS, SNIPS, DR, DRos, Switch-DR)

- **Correct two-model contract:** `target_predicted_rewards` = `q_hat(x, pi_e)` (target policy direct value); `logged_predicted_rewards` = `q_hat(x, a_i)` (logged action prediction). The earlier DRos bias from using one oracle-target vector as both direct term and residual baseline was corrected previously and remains covered by tests; single-vector payloads are explicitly labeled `legacy_single_model` and warned.
- **Runtime contract:** exact ordered-slate logging uses joint propensity `prod(position_propensities)` as `propensity`; `position_propensity` is kept separately; `action_match` is 1 only for an exact ordered-slate match; `ope_eligible`/`slate_reward_complete` flag rows; Studio loads only eligible complete rows.
- **Reference parity:** the fixed OPE fixture matches Open Bandit Pipeline (`DoublyRobustWithShrinkage`, `SwitchDoublyRobust`) to **max absolute delta 2.22e-16** for the compared estimators. The fixture is synthetic; OBP itself was not installed/executed in this pass (prior validation compared source formulas and independent loops).
- **Synthetic Monte Carlo (historical, 100 replications, seed 42):** in moderate overlap with oracle Q, DRos had the lowest bias/RMSE and correct CI coverage (~0.95) versus IPS; in weak overlap (mean ESS ~114.7) intervals were wider and IPS biased upward (+0.0063) while DRos/DR remained closer. These are controlled simulations, not production validation.
- **Slate OPE:** IIPS, RIPS and Cascade-DR estimators implemented and unit-tested; not validated on real logged slate data with known target propensities.

### 2.2 Runtime stochastic logging

Test `test_runtime_stochastic_logs_use_exact_slate_contract_and_are_unbiased` (existing, passes in full suite) uses 120 stochastic LinUCB decisions with known rewards and confirms IPS/DR/DRos estimates near the true target mean 0.5 under the exact-slate contract. This is a synthetic runtime integration test, not a real-traffic validation.

### 2.3 Uplift/CATE and refutations

- `causal_dml.estimate_dml_cate` plus placebo-treatment, random-common-cause and subset-refutation helpers tested; fresh synthetic bench: ATE **2.1152** against true **2.2**, placebo **-0.1231**, random common cause **2.1002**, AUUC **1.8649**, refuted OK.
- Uplift AUUC/Qini helpers tested on controlled data (PyTorch DCN-MMoE bench AUUC 0.769).
- **Limits:** only a focused DML path is implemented; no broad estimator library like EconML/CausalML; no real-data ground-truth ATE validation; refutation passing does not prove unconfoundedness.

### 2.4 Overlap, propensity and sensitivity diagnostics

- Diagnostics include propensity clipping, support/min/max, ESS/ESS fraction, top-row influence shares, per-segment support, weight distribution, clipping/shrinkage sensitivity and spillover/SUTVA warnings; promotion gate fails closed on weak overlap/ESS.
- **Open Bandit (men) evidence:** `uniform_random` reproduces on-policy CTR exactly (IPS difference -1.885e-11); for `empirical_greedy_eps`, ESS fraction is **0.045**, max weight 27.4; IPS/SNIPS 0.585%/0.598% while DRos/Switch/DM estimate 1.172%/1.180%/1.190%. Estimator disagreement under poor overlap is correctly surfaced, not hidden. No production CTR claim is made; behavior log positivity/unconfoundedness cannot be proved from the data.

## 3. Canonical evaluation, ledger and provenance

- **Protocol v1:** frozen historical manifest/artifact verified (`code_matches: 5`, manifest digest `2b8e747b4486e897472431611d3bb2b9eaeebd4a916739405b6111ed239b9853`).
- **Protocol v2:** pre-run ledger reservation before scoring, manifest freeze/pin, refusal of alternate IDs/output paths/reruns, validation and final runs. Official validation wrote no ledger entry; final run reserved sequence **11** / completed **12**; validation manifest digest `55ce81cf…`, final manifest `79a79b17…`, key `5d1a4d06…`, artifact `b3375eb0…`. `verify_artifacts.py` confirms 1 linked reservation, 1 completion, 1 final + 1 validation artifact, **0 unledgered final artifacts**, 0 failures. `git_dirty: true` on the final artifact is limited to the untracked validation output directory; protected code hashes match (documented in `docs/FINAL_COMPLETION_REPORT_20261225.md`).
- **Final-test discipline:** v1/v2 final tests are locked artifacts and were not re-run or altered in this pass. Per-user final/validation NPZ files are preserved under `research/experiments/_per_user/`.
- **Version consistency across product subsystems (new wiring):**
  - `rank()` decision rows carry `decision_id = request_id`, `request_id`, `user_id`, optional `session_id`, `decision_ts`, `policy_id` (`logging_policy_id` = exploration policy + config hash), policy version `"1"`, `model_version`, selected items, propensities and metadata including `variant`, `policy_name`, `policy_config_hash`, `exploration_policy`, `serving_model`, `serving_artifact_digest`, `feature_contract_hash`, target/baseline policy names and `joint_propensity`. Decision identity uses a SHA-256 digest of client-controlled request fields (`client_request_digest` in metadata); server `decision_ts` is excluded, the stored response is replayed for identical live/restart retries (HTTP 200), and changed client payloads return HTTP 409.
  - Event outcomes carry `outcome_id = event_id` (stable idempotency key), `decision_id` (explicit `event.decision_id`, else matched online decision id, else `request_id`), `request_id`, user/session, item, outcome type, value and event time. Event identity hashes the **full normalized envelope** of client-supplied fields plus a client-timestamp provenance flag; outcome identity hashes client identity fields. Identical live or restarted writes dedup; changed content under the same idempotency key dead-letters a conflict, and the durable event store classifies before in-memory mutation so live and restarted behavior agree.
  - `attribute_outcomes` joins by explicit `decision_id` or user/session within the event-time window, checks item membership in the selected slate, scans at most `max_scan_rows=5000` and **fails explicitly** with `truncated`/scan metadata above that rather than silently truncating; API `POST /v1/ingestion/outcomes/attribution` is `ope`-scoped and accepts all `OUTCOME_TYPES` including `not_interested`; Ops and Studio status expose ledger counts.
  - **Regression evidence:** `tests/test_outcome_integration.py` and `tests/test_ingestion.py` verify policy metadata on attributed outcomes, source-scope denial, Ops totals, live and restarted identical retries (200 replay), changed-payload conflict DLQ/409, envelope-only conflict, attribution cap/filter and empty-slate behavior, and full-envelope event identity.
- **Limits of provenance:** decisions and outcomes are in one SQLite database, events in another, and control-plane state in another; writes are not a distributed transaction. Outcome identity uses client-supplied event fields only (so retries after restart produce identical hashes); server enrichment remains in the in-memory interaction log. There is no automatic reconciliation job comparing online exploration logger, durable ledger and serving artifact digest on read; dead letters have no list/replay endpoint and existing local rows' pre-change hashes are not migrated. Cross-store version fencing is not implemented. See [ARCHITECTURE_DATABASE_AUDIT_20261225.md](ARCHITECTURE_DATABASE_AUDIT_20261225.md).

## 4. Reproducibility recipe

```bash
# 1. Static and test gates
uv lock --check
.venv/bin/ruff check src tests benchmarks
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy src/causal_stream
.venv/bin/bandit -r src/ -ll
CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 .venv/bin/python -m pytest -q --cov=causal_stream --cov-report=term-missing

# 2. Controlled benchmark and frozen-artifact verification
.venv/bin/python benchmarks/run_bench.py
.venv/bin/python research/benchmarks/verify_artifacts.py

# 3. New backup/restore tooling
.venv/bin/python -m causal_stream.backup backup --db state.db --db events.db --output backups/run1
.venv/bin/python -m causal_stream.backup verify --backup backups/run1
.venv/bin/python -m causal_stream.backup restore --backup backups/run1 --target restored/

# 4. Focused new regression tests
.venv/bin/python -m pytest tests/test_ingestion.py tests/test_outcome_integration.py tests/test_backup.py -q
```

Exact package versions are pinned in `uv.lock`; Python 3.12.3. Dataset hashes and manifests are recorded in each experiment directory and checked by the verifier. Google BigQuery/network access is not required for the frozen-artifact checks.

## 5. Scientific findings and unresolved limitations

| ID | Severity | Finding | Status |
| :--- | :--- | :--- | :--- |
| SCI-01 | High (commercial claim) | Canonical final test v2 is synthetic; real-data ranking results are mixed-to-negative (Last.fm/MovieLens/Amazon/cross-category), full pipeline weak on MovieLens/KuaiRec. | **OPEN** — no ranking-quality claim allowed; see head-to-head report |
| SCI-02 | High (causal claim) | No real-data ground-truth causal policy validation; OBD men has poor overlap for greedy target (ESS 0.045) and estimator disagreement; positivity/unconfoundedness/SUTVA are assumptions. | **OPEN** — no production CTR/uplift claim; gate fails closed |
| SCI-03 | Medium | Pooled bootstrap ignores seed clustering; multiple comparisons use unadjusted p-values; three seeds give exploratory seed-level inference. | **OPEN** — disclosed in reports; future protocol revision needed |
| SCI-04 | Medium | Untuned compact baselines and shared sampled-candidate scope limit competitive conclusions; full-catalog pure-Python engine scoring is expensive. | **OPEN** — disclosed; not evidence against baseline families |
| SCI-05 | Medium | No third-party reproduction, peer review or external data-science audit; no real customer data. | **OPEN** |
| SCI-06 | Medium | Blocked datasets (MIND license, Yelp 403, full Criteo ~1 TB) and partial scopes (Criteo one shard, OBD men only, Amazon small cohorts). | **OPEN / blocked** |
| SCI-07 | Medium | No automatic cross-store provenance reconciliation; outcome metadata client-only; no outcome DLQ inspector; cross-store writes non-atomic. | **OPEN** — part fixed (ledger now wired), remainder documented |
| SCI-08 | Low | Some legacy artifacts have disclosed code drift (60 entries) recorded by the verifier; canonical v1/v2 unchanged. | **Disclosed, verifier 0 failures** |

## 6. Scientific validation scorecard

| Dimension | Baseline | Current | Evidence | Remaining defect severity | Retest |
| :--- | ---: | ---: | :--- | :--- | :--- |
| Causal/statistical correctness of implemented estimators | 78 | **80** | OBP fixture 2.22e-16; OPE/science tests pass; runtime exact-slate test; synthetic DML refutations | Medium: narrow estimator set vs EconML/CausalML; no real-data causal validation | Full suite passed; fixture prior frozen |
| Statistical reproducibility and provenance | 78 | **82** | Canonical ledger/verifier 0 failures; decision ledger wired with policy/model/artifact metadata; backup manifest hashes | Medium: synthetic canonical final; no third-party rerun; cross-store reconciliation absent | `verify_artifacts.py` passed; new integration tests pass |
| Competitive scientific evidence | 48 | **48** | Real-data artifacts include negative results; no competitor runtime head-to-head | High: weak/mixed real-data recommendation quality; blocked datasets | Not re-run; frozen artifacts verified |
| Real-world causal validity | 35 | **35** | No online A/B, no production propensity logs, assumptions unverified | High: cannot claim production causal/uplift validity | Not testable here |
| **Overall scientific readiness** | | **Not production-validated** | | | |

**Verdict:** scientifically honest and reproducible as a controlled research/engineering implementation, **not** production-validated causal evidence. Claims must remain bounded to implemented methods, fixtures, and the reported real-data results including failures.
