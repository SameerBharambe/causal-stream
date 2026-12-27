# CausalStream v2 — Engineering Handoff

> **2026-12-27 v1.0-rc1 CI-gate and handoff pass (authoritative; supersedes older status paragraphs below).** Branch `v1.0-rc1-source`; start-of-pass HEAD `79a92f5` (annotated tag `v1.0-rc1`). All work is committed locally in the local release workspace only (ahead of `origin/main`; no push, merge or deploy). This pass fixed the clean-runner CI gate: `scipy>=1.17.1` added to the `dev` extra (`uv.lock` diff +3 lines, no package upgrades); the `lint-and-sast` job also syncs the `postgres` extra, and a `_load_connection_pool()` helper in `postgres_store.py` replaces an environment-dependent type ignore so mypy passes with or without that extra; the `python-tests-and-bench` job syncs `--extra dev --extra postgres`, installs CPU PyTorch and pinned `pgserver==0.1.4`, runs pytest with `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1`, and runs `research/benchmarks/verify_artifacts.py`; the frontends job runs `node scripts/design-check.mjs`; added `.github/CODEOWNERS` and commit/branch conventions in `CONTRIBUTING.md`; aligned `README.md`, PR template and the blocker register (FIX-48). One independent audit ran at clean commit `360387b` (SPEC 7 / DESIGN 7 / CORRECTNESS 5 / QUALITY 7, mean 6.50); its lint-job finding (mypy unused-ignore on a dev-only install) was fixed in the follow-up commit and `v1.0-rc1` was re-pointed to the final commit. Verified on the final tree: **626 passed, 3 skipped, 87.93% branch coverage** (full local suite, embedded PostgreSQL, optional research dependencies); clean CI replica **622 passed, 7 skipped, 87.0% branch coverage** (87.02–87.06% across clean runs; lint and test recipes); `uv lock --check`, Ruff check/format (98 files), mypy (42 files), Bandit (0 medium/high), `verify_artifacts.py` (`VERIFIED`, 0 failures), `run_bench.py`, synthetic public-eval schema check, C++20 ASan/UBSan + Release (5/5, ctypes bridge), Helm lint/template (426 lines), Terraform fmt/init/validate, Studio/Ops typecheck/build, `design-check` (0 findings), `npm audit --omit=dev` (0 vulnerabilities) and `actionlint` (exit 0) all pass. Not run: Docker build, browser e2e/axe, cloud/Kubernetes apply, fixed-hardware soak. Classification stays **Code-complete release candidate — not production-ready**. The self-contained full-history git bundle for push handoff is kept outside the tracked tree (ignored `handoff/`).

> **2026-12-25 final completion update (historical; superseded by the 2026-12-27 update above).** Branch `v1.0-rc1-source`; start HEAD `f7a0ba7`; code commit `7bd7a42`; v2 evidence commit `9ea3c9b`; docs/audit commits follow locally. **M5 is closed** with protocol v2 (`benchmarks/run_canonical_eval_v2.py`): global ledger reserve-before-scoring, manifest freeze, alternate-path/rerun refusal, v1 hashes pinned. Official v2 validation (`canonical-eval-v2-validation-20261225`, manifest `55ce81cf…`, clean `7bd7a42`) wrote no ledger entry; final test (`canonical-eval-v2-final-20261225`, manifest `79a79b17…`) reserved sequence 11 and completed sequence 12, key `5d1a4d06…`, artifact `b3375eb0…`; final records `git_dirty: true` only because the untracked validation output directory existed when final started — all protected code hashes match and `verify_artifacts.py` exits 0 with 0 failures. Frozen v1 files are unchanged. Studio/Ops ingestion, dead-letter recovery and durable feature-history workflows are integrated and browser-tested; loading/error states render an `h1`, palette labels match visible text, scrollable regions are keyboard focusable, and the Ops desktop top bar is a `<header>`. Final checks: **428 passed, 1 skipped, 88.85% branch coverage**; Ruff/format (62 files), mypy (27), Bandit (0 medium/high), `uv lock --check`, `run_bench.py`, `verify_artifacts.py` (11/11 artifacts, 22 manifests, 34 dataset hashes, 98 matching code hashes, 60 disclosed drift entries), Studio/Ops builds, `design-check` (0 findings, 36 files), committed Playwright e2e (passes on fresh demo stack), axe/keyboard/responsive matrix (114 runs, 0 any-impact violations via tightened gate, 0 failed checks, 0 overflow, 0 page errors). Post-audit hardening enforces canonical v2 experiment IDs, removes CLI artifact-root/ledger-path overrides, binds repository-root final runs to the repo ledger and makes the verifier scan all experiment dirs for v2 artifacts (official artifacts unchanged; 60 disclosed drift entries include 2 post-run v2 runner-hardening entries). A single independent audit after `582127c` supported readiness 2; actionable findings were fixed and re-checked, and `git_dirty: true` provenance is accepted and disclosed. Evidence: `docs/acceptance/final-completion-20261225/`, `docs/CANONICAL_EVAL_V2_PROTOCOL.md`, `docs/FINAL_COMPLETION_REPORT_20261225.md`, `docs/EXECUTION_LEDGER_20261225.md`. Readiness remains **2 — Functional integrated product (release-candidate state)**, not production approved. Nothing pushed, merged or deployed.

> **2026-12-24 release-candidate final update (authoritative).** Branch `v1.0-rc1-source`; original HEAD at start of this pass `c5f4370`; code commits `06119ef` (API security headers + Studio reranking controls), `6690d65` (pre-run final-test reservation across all seven real-data runners) and `a1237cb` (post-audit manifest freeze/metadata binding, Studio penalty gating and stale-doc fixes); documentation/audit commits follow locally (no push, merge or deploy). Checks on final code: **423 passed, 1 skipped, 1 warning, 88.83% branch coverage** (85% gate); Ruff/format (60 files), mypy (27 source files), Bandit (exit 0; 0 medium/high), `uv lock --check`, core benchmark, `verify_artifacts.py` (`VERIFIED`: 10 artifacts, 20 manifests, 34 dataset hashes, 82 matching code hashes, 58 disclosed drift entries), C++ ring direct g++ `5/5`, `npm audit --omit=dev` (0 vulnerabilities both frontends), Studio/Ops builds and `research/benchmarks/csbench/tests_core.py` (14 passed) pass. New: security headers on both APIs (incl. strict JSON CSP, HTML docs CSP, `Cache-Control: no-store` on `/v1/`, error responses); Studio Recommendations exposes freshness weight and repetition policy/penalty/decay half-life with inline validation and card summaries; final-test keys are reserved before protected evaluation with the manifest frozen and pinned at reservation, finalization copies metadata from the reservation and binds the artifact hash, reuse is refused at reservation time, and the verifier checks links, metadata equality and manifest digests and flags unfinished reservations. Post-audit Studio polish (penalty disabled outside `decay`; cards show freshness/penalty/half-life) was built but not re-viewed in the cloud browser. Cloud-browser acceptance on final code covered all 7 Studio tabs and all 5 Ops tabs at 1440/768/390 px with no overflow, unlabeled controls or console/page errors, plus rerank create/preview/evaluate, ranker approval, OPE log load/evaluate, read-only gating, key creation, rollback/reset, kill-switch engage/release, audit filter/Details/JSON export, OpenLineage export, valid signed-bundle verification and tenant creation (evidence in `docs/acceptance/release-candidate-20261224/`). The committed Playwright suite was still not run locally (Chromium system libraries missing). Production readiness remains **not approved**: shared DB/RLS/HA, external IdP/SAML/SCIM/KMS/SIEM, deployment, fixed-hardware SLO, real-data full-pipeline validation, browser CI and independent security/accessibility review remain open. Full A–H report: [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md).
>
> **2026-12-24 quality elevation update (historical pass; superseded by the release-candidate final update above).** Branch `v1.0-rc1-source`; start-of-pass baseline `5a31a03`; quality commits `5f3ba6a`..`8c452b4`; final-test artifact commit `f6dbe04`; docs are local commits (no push, merge or deploy). Checks on final code: **412 passed**, 0 skipped, 1 warning, **89.01% branch coverage** (85% gate); Ruff/format (57 files), mypy (25 files), Bandit, `uv lock --check`, `git diff --check`, core benchmark, Studio/Ops typecheck+build all pass. Corrected synthetic recommendation benchmark: engine NDCG@10 **0.2222** vs popularity 0.0356 and cosine 0.1725 (old 0.3089/0.2414/0.0499 inflated by slate-only IDCG; fixed in `5f3ba6a`). Canonical 5-seed temporal protocol: validation `engine_rank` 0.1702 vs cosine 0.1251 (+0.0450 [+0.0129, +0.0782]); one recorded final-test artifact `engine_rank` 0.2081, relevance-only 0.2309, cosine 0.1879, popularity 0.0408; leakage and construction-level candidate checks clean (audit: guard is per output path; bootstrap ignores seed clustering). Objective-weight conflict unresolved; no production default change. Research harness exp-004 (corrected metric): default 0.1917 vs cosine 0.1329; relevance-only 0.2218 (+0.0301 [+0.0047, +0.0551]). Synthetic recsys ranking 0.2041 vs Stage-1 retrieval order 0.0740 (legacy baseline key misnamed; artifact now explicit). Both APIs emit structured JSON access logs, validate/generate `X-Request-ID` (echoed on normal, 4xx and unhandled-500 responses), and expose `/readyz` from audit-chain integrity/write health. Playwright acceptance gained basic accessibility and tablet/mobile overflow checks; **not executed locally** (Chromium lacks `libglib-2.0.so.0`; `node --check` only). Prior cloud-browser Studio/Ops acceptance artifacts are under `docs/acceptance/`. OPE validation rerun is identical. Production is **not approved**; shared DB/RLS/HA, external IdP/SAML/SCIM/KMS/SIEM, Kafka/Flink, public/real-data validation, deployment and browser/accessibility/pen-test gates remain.
>
> Required quality and release docs (updated 2026-12-24): `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md`, `docs/QUALITY_SCORECARD.md`, `docs/PRODUCT_SPECIFICATION.md`, `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/BENCHMARK_REPORT.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/OPERATIONS_RUNBOOK.md`, `docs/UI_ACCEPTANCE_REPORT.md`, `docs/RELEASE_READINESS.md`, `docs/KNOWN_LIMITATIONS.md`, and the other `docs/` reports. Sections below describe earlier work and are retained as historical detail where not contradicted by this update.

> **2026-12-24 design upgrade — AI-slop removal update (authoritative for the UI).** Applied [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design) to both frontends only: shared flat "lab instrument / editorial ledger" tokens (neutral green-grey light/dark), flat cards and connect gates, no radial gradient/card shadows/blur/palette animation, plain `StatusText` with square dots (unused pill badge component/CSS and unused icon paths removed), hairline metric strips, dense rows, sentence-case labels and Ops `Internal`, decorative nav icons removed, Recharts entry animations disabled, zero-traffic rollout bar fixed, mobile headers tightened. `frontend/scripts/design-check.mjs` → `ok=true`, 0 findings, 2 allowed spinner exceptions, 36 files / 10,792 lines, CSS parity; contrast ≥4.5:1 in both themes; both frontend builds pass; mandatory Python checks unchanged (423 passed, 1 skipped, 88.83% coverage). Cloud browser on the final UI covered both connect gates (Studio light/dark 1440 + light 768/390; Ops light/dark 1440 + light 390), loaded views of all 7 Studio and 5 Ops tabs at 1440 light/dark and 390 light (one `h1`, zero unlabeled controls, zero badges/uppercase leaves/nav icons, flat shadows, no overflow), and functional flows (Studio decay experience create/preview/evaluate, overview-abort Retry, palette, ranker candidate; Ops palette, tenant form, Models search, audit filter/Details, CSV and lineage downloads). Evidence: `docs/acceptance/design-upgrade-20261224/`, `docs/FRONTEND_ACCEPTANCE_REPORT.md` §11, `docs/DESIGN_UPGRADE_AI_SLOP_PASS.md`. Not verified: committed Playwright suite not run locally (no Chromium/`libglib-2.0.so.0`), connected tabs at 768 px, dark Ops screenshots for Tenants/Stream Health/Models (audited only), axe/WCAG/screen reader/Firefox/Safari/200% zoom. M5 canonical-eval ledger gap remains open; production blockers and readiness **2** unchanged. Nothing pushed, merged or deployed.
>
> **2026-12-24 frontend design transformation addendum.** On top of `72c63de`, Studio and Ops received the full brand, design-system and UI redesign: original three-channel symbol and icon/favicon set, self-hosted Geist Sans + Geist Mono (OFL 1.1), semantic dark/light themes, new Studio/Ops shells, polished connect flow with the exact required copy, and rewritten copy/layout across all tabs. Backend code, APIs and permissions are unchanged. Studio/Ops typecheck and builds pass; **412 tests / 89.01% coverage**, Ruff, mypy, Bandit and `uv lock --check` pass. Manual cloud-browser checks covered the Studio acceptance-equivalent flow on a fresh tenant, Ops tabs, dark/light, 390/768/1440 px overflow, and DOM/keyboard accessibility. The committed Playwright runner was not executable locally (no Chromium binary, `libglib-2.0` absent); 21st live search was token-blocked and only offline `21st check` ran. Ops mutations, approvals, OPE submission and rollout actions were not re-run this pass. Post-audit fixes added truthful shell connection/session status from real API checks, connect-screen skip links, mobile card-first Studio connect, AA placeholder contrast, Ops audit Details drill-down and a recaptured final Ops light Overview. No production-readiness claim. Current frontend evidence and matrix: `docs/FRONTEND_ACCEPTANCE_REPORT.md`, `docs/FRONTEND_DESIGN_AUDIT.md`, `docs/BRAND_GUIDELINES.md`, `docs/DESIGN_SYSTEM.md`, `docs/acceptance/redesign/`. Nothing pushed, merged or deployed.

This document is the handoff for CausalStream v2 on branch `v1.0-rc1-source`. It originally recorded the release-hardening pass on 2026-12-23; see the integration update above for the current state. Nothing was pushed; the branch is local on top of `8005326` (later baseline `9e9d06b`).

Companion evidence:

- [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md) (authoritative A–H release-candidate report)
- [`docs/SCIENTIFIC_VALIDATION_REPORT.md`](docs/SCIENTIFIC_VALIDATION_REPORT.md) and [`docs/OPE_EVALUATION.md`](docs/OPE_EVALUATION.md)
- [`docs/GOVERNANCE_DURABILITY_REPORT.md`](docs/GOVERNANCE_DURABILITY_REPORT.md)
- [`docs/LINEAGE_EVIDENCE_REPORT.md`](docs/LINEAGE_EVIDENCE_REPORT.md)
- [`docs/MODEL_SERVING_PARITY_REPORT.md`](docs/MODEL_SERVING_PARITY_REPORT.md)
- [`docs/SECURITY_TENANT_ISOLATION_REPORT.md`](docs/SECURITY_TENANT_ISOLATION_REPORT.md) and [`SECURITY.md`](SECURITY.md)
- [`docs/UI_ACCEPTANCE_REPORT.md`](docs/UI_ACCEPTANCE_REPORT.md) with screenshots and downloads under [`docs/acceptance/`](docs/acceptance/)
- [`docs/GAP_ANALYSIS.md`](docs/GAP_ANALYSIS.md), [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md) and [`docs/EXTERNAL_REFERENCES_AND_RESEARCH.md`](docs/EXTERNAL_REFERENCES_AND_RESEARCH.md)

## 1. Current state

- **Branch:** `v1.0-rc1-source`; base `8005326`; all release-hardening changes are committed locally on this branch. No push, merge or remote change.
- **Verified test state (historical, superseded above):** **255 passed**, 1 Starlette/httpx deprecation warning, **88.41% branch coverage** (85% gate). Current state is **423 passed, 1 skipped / 88.83% branch coverage**. Ruff check/format (`60 files`), mypy (`27 source files`), Bandit (exit 0; 0 medium/high), `uv lock --check`, benchmarks, synthetic recsys evaluation, Studio/Ops typecheck and Vite builds all pass.
- **Production readiness:** still **not approved as production-ready**. The release-hardening pass materially closes OPE, governance, evidence, serving-parity, security and browser-acceptance gaps, but shared multi-writer durable state, enterprise identity, external audit anchoring, external streaming clusters and real-data validation remain open (section 5; local SQLite durable ingestion/feature history is implemented).

## 2. Delivered platform

| # | Capability | Status | Main files / evidence |
| :--- | :--- | :--- | :--- |
| 1 | C++20 lock-free ingestion ring + `ctypes` bridge | Implemented; prior Release/ASan/UBSan tests 5/5; not rerun here (no C++ changes) | `cpp_engine/`, `native_ring.py` |
| 2 | Bitemporal point-in-time feature store | Implemented; in-memory history (not durable), optional Redis cache, Parquet/Iceberg helpers | `lakehouse.py`, `retrieval.py` |
| 3 | Two-stage retrieval and ranking | Implemented; live NumPy path now loads a verified serving artifact model; offline PyTorch DCNv2-MMoE has deterministic NumPy parity | `retrieval.py`, `recsys_ranker.py`, `neural_ranker.py`, `model_artifact.py` |
| 4 | Item OPE and promotion gate | Implemented; DRos two-model contract fixed; paired DR/DRos bootstrap on shared rows/clusters, Switch-DR, ESS/ESS-fraction, influence, segments, support/overlap/weight diagnostics, clipping grids, Bonferroni option, practical gain, overlap/action-coverage thresholds, spillover and optional policy-approval gate | `recsys_ranker.py`, `state.py`, `api.py`, `tests/test_ope_science.py`, `tests/test_integration_hardening.py` |
| 5 | Slate OPE | Implemented advisory IIPS/RIPS/Cascade-DR with explicit matrices, paired slate bootstrap, ESS and audit provenance; never changes the promotion gate | `slate_ope.py`, `state.py`, `api.py`, `tests/test_slate_ope.py`, `tests/test_slate_api.py` |
| 6 | Scientific validation harness | Implemented and run; synthetic known-ground-truth 9-scenario item+slate Monte Carlo with reproducible manifest/artifact | `benchmarks/run_ope_validation.py`, `benchmarks/results/ope_validation_2026-12-23.json`, `docs/SCIENTIFIC_VALIDATION_REPORT.md` |
| 7 | Exploration logger / bandits | Implemented; per-position and joint propensities; export rows carry joint propensity, exact ordered-slate target/baseline matching, separate logged/target predicted rewards, and `slate_reward_complete`/`ope_eligible` flags; Studio loads only complete non-fallback rows | `bandits.py`, `state.py` |
| 8 | Immutable policy versions and approvals | Implemented; per-policy versions, config/version digests, optional artifact digest, model version, pending/approved/rejected status, single-use approval under tenant lock, role/name binding, audit events, optional fail-closed `policy_approval` gate | `state.py`, `api.py`, `tests/test_policy_registry.py`, `tests/test_governance_durability.py` |
| 9 | Single-host durable control-plane snapshot | Implemented optional SQLite WAL snapshot (`CAUSALSTREAM_STATE_DB_PATH`) with checksums, revisions, startup integrity validation and restart restore; explicitly not multi-writer/shared-database | `persistence.py`, `state.py`, `tests/test_governance_durability.py` |
| 10 | Evidence bundles and integrity | Implemented; report/binding/frozen evaluation-context/audit-trail bundle (log counts and rollout context frozen at evaluation), optional HMAC-SHA256 signing + key rotation, Ops verify endpoint, raw JSON download/verify preserving numeric tokens | `evidence.py`, `state.py`, `internal_api.py`, `tests/test_evidence_integrity.py`, `tests/test_integration_hardening.py` |
| 11 | OpenLineage-compatible audit export | Implemented local RunEvent subset with deterministic run/job ids, hash-chain preservation, resource parsing and relationship extraction; inputs/outputs empty by design | `lineage.py`, `internal_api.py`, `tests/test_lineage*.py` |
| 12 | Serving model artifacts | Implemented deterministic `.csmodel` zip/NPZ artifacts, manifest/digest verification, DCNv2-MMoE NumPy parity (`~1e-8`), live NumPy serving artifact exact parity, optional artifact-dir enforcement at approval/rank with fail-closed HTTP 422/503; reports/evidence/gates bind the verified target-role artifact actually served, advance/rollback/reset transitions and audit carry its version/digest/role, and rollback restores the verified baseline artifact | `model_artifact.py`, `state.py`, `tests/test_model_parity.py`, `tests/test_integration_hardening.py` |
| 13 | Security and tenant isolation | Implemented scoped customer keys, separate Ops key + optional TOTP, route scope matrix, tenant claims, revoked-key race fix, bounded OPE/causal inputs, event replay-at-quota deduplication before quota check, hash-chained audit with client IP and optional JSONL | `api.py`, `internal_api.py`, `state.py`, `SECURITY.md`, `tests/test_security_isolation.py` |
| 14 | Studio and Ops surfaces | Implemented; browser-accepted in this pass at desktop and mobile for all tabs; new panels cover policy approvals, two-model OPE, advisory slate OPE, raw evidence download, OpenLineage download and evidence verification in Ops | `frontend/`, `frontend-ops/`, `docs/UI_ACCEPTANCE_REPORT.md`, `docs/acceptance/` |
| 15 | Operations/rollout | Implemented shadow → canary_5 → canary_25 → prod_100 state machine, drift guardrails, SRM diagnostic, kill switch, forced rollback, auto-rollback; Helm/Terraform templates validated in prior passes; no cloud deploy | `rollout.py`, `monitoring.py`, `state.py`, `internal_api.py`, `deploy/` |

## 3. Release-hardening pass changes (2026-12-23)

### OPE and statistical validity

- **DRos bias resolved.** The earlier bias came from passing one `predicted_rewards` vector as both the direct term and the logged-action residual. The estimator now accepts separate `target_predicted_rewards` (`q_hat(x, pi_e)`) and `logged_predicted_rewards` (`q_hat(x, a_i)`), matching Su et al. (2020) and OBP. Legacy single-vector callers remain supported but report `input_contract: legacy_single_model` and a warning.
- **Known-ground-truth study rerun:** 100 replications, 800 item rows, 150 slates, 150 bootstrap resamples, seed 42, 9 scenarios. Moderate/weak/very-weak overlap oracle-Q DRos bias is about `-0.0012/+0.0004/-0.0013` with coverage `0.95/0.94/0.93`; DR and DRos are near-unbiased, while IPS/SNIPS degrade under weak overlap and zero support. Under misspecified constant Q, DR remains near-unbiased but DRos is biased (`+0.0466`, coverage `0.10`) as expected for a shrunken non-mean-one weight; DRos is not claimed doubly robust. Slate moderate-overlap biases are about `-0.013/-0.016/-0.005` for IIPS/RIPS/Cascade-DR; very weak overlap gives large RIPS/Cascade-DR variance and coverage `0.64-0.70`. Full report: [`docs/SCIENTIFIC_VALIDATION_REPORT.md`](docs/SCIENTIFIC_VALIDATION_REPORT.md).
- **Runtime integration:** rank decisions log `logged_predicted_rewards` (policy CTR for each served item) and `target_predicted_rewards` (mean per-item CTR over the target top-k set, the direct value for the deterministic top-k target policy), plus matching baseline fields and ordered target/baseline slate ids. `/v1/ope/logs` rows use the **joint** ordered-slate propensity (`propensity == joint_propensity`, conditional value kept as `position_propensity`) and exact ordered-slate `action_match`/`baseline_action_match`; incomplete slates and fallback rows carry `ope_eligible=false`, and Studio loads only eligible rows. Row averages therefore match slate-level IPS/SNIPS/DR/DRos/Switch-DR for complete deterministic top-k slates; randomized logging can have rare exact matches/high variance or zero overlap, and the gate fails closed rather than using incoherent conditional weights. One-sided explicit payloads without a legacy vector return HTTP 422; a legacy vector plus one explicit field remains valid `two_model`. Covered by `test_runtime_stochastic_logs_use_exact_slate_contract_and_are_unbiased` (120 LinUCB decisions, true target mean 0.5).

### Governance and durability

- Concurrent approval is exactly-once under the tenant lock; conflicting/stale decisions return HTTP 409; naming collisions and cross-role version reuse are blocked; every registration/decision/gate/rollout transition is audited.
- `TenantState.policy()` baseline-rename crash fixed; audit/report persistence ordering fixed; auto-rollback write lock order fixed.
- Optional SQLite WAL (`synchronous=FULL`) snapshot persists tenants, key hashes/scopes, catalog, policies, policy versions/approvals, rollout, last gate, OPE reports, kill switches, usage and audit chain; verifies checksums/digests/chain on startup and restores across a single-host restart. It is **not** a shared multi-writer database and does not persist feature history, exploration buffers, bandits or rate-limit buckets.

### Evidence and lineage

- Optional HMAC-SHA256 signing via `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` (+ key id and `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS` rotation keyring); active signature metadata includes algorithm, schema, key id, content digest and signed time. Unsigned mode remains the default when the key is unset.
- Evaluation context (rollout stage/fraction, contract, serving model/digest, policy versions, log counts) is captured and stored when the report is evaluated; repeated evidence reads stay byte-identical after unrelated rank/event/log activity. The scoped audit trail is read live; only an event explicitly bound to the report (for example a later rollout advance) appends to it. The bundle is bound to the verified target-role serving artifact, not default metadata.
- `POST /v1/ops/evidence/verify` (5 MB cap, audited, Ops auth) verifies signature and exact report/tenant/audit/input/policy-version/model/evaluation/rollout binding; accepts raw `bundle_json` (preserves browser numeric tokens) and legacy `bundle` object.
- OpenLineage export adds deterministic identifiers and relationship extraction; local JSON only, not a lineage store.

### Model-serving parity

- Deterministic `.csmodel` zip/NPZ format with manifest, tensor digests, weight digest and artifact digest; no pickle; compatibility checks for family, version, schema, embedding dimension and runtime.
- Offline PyTorch `TwoTowerMMoERanker` export and pure-NumPy `DCNv2MMoENumPyModel` parity tested; live `TwoStageCausalRanker` export and `NumPyServingRankerModel` parity is exact.
- `PlatformState` exports/loads the built-in serving artifact (`0.2.0`) through the verified model; when `CAUSALSTREAM_MODEL_ARTIFACT_DIR`/`model_artifact_dir` is configured it verifies the approved policy version's artifact at approval (422 on failure) and rank (503 fail-closed on missing/tampered artifact). Reports and evidence bind the verified target-role artifact actually served; gate records include its version/digest, `_gate_matches_current` re-verifies it, and advance/rollback/reset transitions and audit carry report id, version, digest and artifact role. Rollback restores the baseline artifact/version. Without the directory, the built-in serving artifact remains the default. No ONNX runtime, shared artifact store or KMS attestation.

### Security and failure handling

- Fixed revoked-key resurrection race in authentication (re-read under tenant lock; regression test).
- Bounded `spillover_matrix` (2,000 x 2,000) and causal feature matrices (128 columns, 1,000,000 values) before numeric work; booleans/non-finite rejected.
- Fixed event replay at quota: event IDs are deduplicated (including within-batch duplicates) before the quota check, so retries are idempotent at the quota boundary; removed the strict xfail.
- Browser-discovered evidence signature bug fixed: Studio downloads raw JSON bytes; Ops sends raw `bundle_json`; backend strict-parses it and verifies the original numeric tokens. This was a real end-to-end defect missed by backend unit tests.

### Studio and Ops acceptance

- Browser-tested policy approvals, two-model OPE, advisory slate OPE, raw evidence download, Ops OpenLineage download, valid/tampered/empty evidence verification, read-only and unauthenticated states, audit-filter empty state, 200-entry audit table, and all Studio/Ops tabs at 1440 and 390 px.
- Fixed read-only controls visibility using `/v1/overview` `caller` scope metadata (UI hint only; API enforces 403), stale proxy-port text, label/footer wording, and mobile overflow via `min-w-0` on cards/grid wrappers. Full details and screenshots: [`docs/UI_ACCEPTANCE_REPORT.md`](docs/UI_ACCEPTANCE_REPORT.md).

## 4. Verification record (run in this pass)

| Check | Observed result |
| :--- | :--- |
| `uv lock --check` | Exit 0; lock resolves 176 packages |
| `ruff check src tests benchmarks`; `ruff format --check src tests benchmarks` | Pass; 43 files formatted |
| `mypy src/causal_stream` | Success: no issues in 20 source files |
| `bandit -r src/ -ll` | No issues identified |
| `pytest -q --cov=causal_stream --cov-report=term-missing` | **255 passed**, 1 Starlette/httpx deprecation warning, **88.41% branch coverage** (85% gate) |
| `benchmarks/run_bench.py` | Exit 0; spatial/PIT/forecasting/conformal/DML/two-stage/Zipfian/PyTorch sections completed (e.g. PIT RMSE 2.6664 vs leaky 8.5424; P50 7.78 ms, P99 31.20 ms; PyTorch NDCG@10 0.8342, ECE 0.3645 → 0.1279) |
| `benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25 --json-out /tmp/causalstream_synthetic.json` | Exit 0; JSON status `SYNTHETIC`, manifest present |
| `benchmarks/run_ope_validation.py --replications 100 --samples 800 --slates 150 --n-bootstrap 150 --seed 42` | Exit 0; artifact [`benchmarks/results/ope_validation_2026-12-23.json`](benchmarks/results/ope_validation_2026-12-23.json), status `SYNTHETIC`, 9 scenarios, manifest with exact command/seed/packages (recorded while worktree was dirty); numbers in section 3 and scientific report |
| Studio: `npm run typecheck && npm run build` | Pass (Vite chunk-size warning only) |
| Ops: `npm run typecheck && npm run build` | Pass (Vite chunk-size warning only) |
| Browser acceptance | Pass for documented flows/states; screenshots and artifacts under `docs/acceptance/`; no console/page errors on final sweep |
| `git diff --check` | Exit 0 |
| C++ Release/ASan, Helm/Terraform, Docker, remote CI, cloud deploy | **Not rerun/not executed in this pass** (no C++/deploy changes; Docker and cloud unavailable; branch unpushed). Prior-pass results remain historical, not fresh evidence. |

## 5. Not executed / open gaps (priority order)

**P0 — before any production-readiness claim**

1. **Shared transactional control plane with row-level tenant isolation.** The optional SQLite snapshot is single-host only; multiple replicas still split-brain on live mutations, and rate limits/quotas are per process. A failed persistence write happens after in-memory mutation (request returns 503/409, no automatic rollback/reload). Move to PostgreSQL (or equivalent) with optimistic concurrency, DB-enforced tenant isolation/RLS and outbox; keep memory backend for tests.
2. **Durable registry/artifact storage and KMS/asymmetric evidence signing.** Serving parity and artifact verification are local-file based; rollback restores baseline version/artifact only through configured artifact files. HMAC evidence signing is symmetric and application-managed, not KMS/asymmetric, no external timestamping, no retention/legal hold.
3. **External immutable audit anchoring.** Hash chain/JSONL detects local edits/deletion but not tail truncation or whole-file replacement; no SIEM forwarding, anchoring or retention. HMAC signing of evidence does not anchor the audit chain.
4. **Real-data and production-scale validation.** All OPE bias/coverage evidence is synthetic; no full Open Bandit Dataset run, no OBP package execution, no full MovieLens/Criteo rerun, no fixed-hardware load/SLO profile, no remote CI/Docker/Helm/kind/cloud execution. DRos/Switch-DR remain model-dependent and misspecification-sensitive; runtime target policy is deterministic binary top-k, and automatic slate OPE from logged joint propensities is absent.
5. **Durable streaming/feature history.** REST event ingestion has an in-memory 50k-id idempotency window; no Kafka/DLQ/replay, no durable bitemporal feature history/watermarks, exploration buffers/bandits not persisted. Offline evaluation after restart must rebuild logging data.

**P1 — enterprise and operational hardening**

6. OIDC/SAML SSO, RBAC beyond scopes, SCIM, named staff attribution, service identities and key rotation workflow; optional TOTP has no replay protection; no failed-auth audit/brute-force protection; no app-level body-size limit; CSV formula neutralization absent; rate limiting is rank-only/in-memory.
7. Anytime-valid/sequential OPE confidence sequences, multiplicity-controlled per-segment intervals, automatic SRM promotion policy/A-A workflow, MRDR, automatic PBM weighting and estimator auto-selection audit.
8. Shared model/policy registry across replicas, catalog-embedding digest binding, ONNX or explicit equivalence boundary for arbitrary future models, and KMS-signed artifacts.
9. Durable ingestion with idempotency retention, retries, DLQ, replay and freshness/lag SLOs; durable PIT feature history.
10. Committed Playwright e2e suite in CI (Chromium first), accessibility audit, Firefox/WebKit coverage and delayed/failing-network tests; mobile sticky-column/card-row tables; diagnostics-first Studio overview.
11. Observability/SLOs/incident runbooks; Helm 4 migration before Helm 3 support ends 2027-02-10; K8s probes/PDB after shared state exists; OpenLineage transport and dataset-level lineage.

**P2 — research extensions**

12. Exposure-graph ingestion, cluster/switchback/two-sided designs, carryover diagnostics and randomization inference.
13. Warehouse-native exposure/outcome connectors; fairness/guardrail constraints with sequential bounds; richer model/policy simulation replay.

## 6. Run and verify

```bash
# Python checks from the repository root
uv lock --check
.venv/bin/ruff check src tests benchmarks
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy src/causal_stream
.venv/bin/bandit -r src/ -ll
.venv/bin/python -m pytest -q --cov=causal_stream --cov-report=term-missing
.venv/bin/python benchmarks/run_bench.py
.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25 --json-out /tmp/causalstream_synthetic.json
.venv/bin/python benchmarks/run_ope_validation.py --replications 100 --samples 800 --slates 150 --n-bootstrap 150 --seed 42 --json-out benchmarks/results/ope_validation_2026-12-23.json

# Frontends
cd frontend && npm run typecheck && npm run build
cd frontend-ops && npm run typecheck && npm run build
```

Optional production-relevant environment variables:

```bash
# Single-host control-plane snapshot (SQLite WAL); not a shared multi-writer DB
export CAUSALSTREAM_STATE_DB_PATH=/var/lib/causalstream/state.db
# Verify/serve approved serving artifacts from this directory; fail closed if missing
export CAUSALSTREAM_MODEL_ARTIFACT_DIR=/var/lib/causalstream/models
# Audit JSONL (one owning process only; verify chain at startup)
export CAUSALSTREAM_AUDIT_LOG_PATH=/var/lib/causalstream/audit.jsonl
# Require approved baseline and candidate policy versions in the promotion gate
export CAUSALSTREAM_REQUIRE_POLICY_APPROVAL=1
# Optional HMAC-SHA256 evidence signing + rotation keyring
export CAUSALSTREAM_EVIDENCE_SIGNING_KEY='<at least 16 characters>'
export CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID=primary-2026
# export CAUSALSTREAM_EVIDENCE_VERIFY_KEYS='{"old-key":"<secret>"}'
# Only behind a trusted reverse proxy that overwrites X-Forwarded-For:
# export CAUSALSTREAM_TRUST_PROXY_HEADERS=1
```

Key new endpoints: `GET /v1/rankers/versions`, `POST /v1/rankers/approve`, `GET /v1/ope/reports/{report_id}/evidence`, `POST /v1/ope/slate/evaluate`, `GET /v1/ops/audit/lineage`, `POST /v1/ops/evidence/verify`. See [`README.md`](README.md#api-and-environment-reference) for the full route/env reference.

## 7. Recommended next steps

1. Implement the shared PostgreSQL control-plane repository with row-level tenant isolation, transactional policy/rollout state, outbox audit and multi-replica tests; remove single-host-only assumptions.
2. Add OIDC/SAML SSO, named staff identities/RBAC, SCIM, key rotation and external immutable audit/evidence storage with KMS/asymmetric signatures and retention.
3. Extend validation to the Open Bandit Dataset and full public benchmarks, compare against an isolated OBP run, add sequential/anytime-valid bounds and per-segment confidence intervals, and document DRos/Switch-DR misspecification limits alongside promotion gates.
4. Wire logged joint/per-position propensities into slate OPE automatically, make PBM weighting explicit opt-in, add MRDR only after coverage validation, and bind catalog/embedding digests to serving artifacts.
5. Build durable ingestion/DLQ/replay and bitemporal feature history; then run remote CI, Docker/Helm/kind, fixed-hardware load/SLO tests, and commit a Chromium-first Playwright e2e suite covering the accepted UI flows.

## 8. Real-data benchmark program and frontend command palette (2026-12-24)

- **Evidence:** Real published datasets were checksummed, licensed-checked and prepared into gitignored `research/cache/` (MovieLens 32M, Last.fm 2K, KuaiRec v2.0, Open Bandit men campaign, four Amazon Reviews 2023 categories, one 93 MB Criteo 1TB shard). MIND (MSR license), Yelp (403/terms), full Criteo (size), KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket and Netflix are registered as blocked/not acquired in `research/datasets/registry.yaml`.
- **Governance (updated after the release-candidate audit fix):** Global content-addressed final-test ledger at `research/manifests/final_test_ledger.json`; `FinalTestRegistry.consume` remains for legacy entries, while the seven real-data runners use `reserve_final_test` before protected evaluation. The runner builds its manifest first; reservation freezes `manifest.json` and pins its canonical SHA-256 in the hash-chained reservation, and finalization copies metadata from the reservation and requires the same manifest digest. Reuse is refused at reservation time across output paths and experiment ids; an open reservation may resume for the same key, experiment and path; validation never touches the ledger; manifests are immutable. `write_experiment_artifact` serializes ledger check-and-append across processes with a POSIX file lock (tested with three concurrent writers); direct `FinalTestRegistry.reserve/finalize` callers must take that lock themselves. Train-only preparation (split construction, Open Bandit reward table, cross-category source ridge prior) finishes before reservation; all model fitting and scoring runs after it. `verify_artifacts.py` recomputes the ledger chain, artifact hashes and receipts, completion-vs-reservation metadata and manifest digests, 34 dataset file hashes and manifest code hashes (exit 0, `VERIFIED`: 10 legacy artifacts, 20 manifests, 82 matching code hashes, 58 disclosed drift entries). The frozen final artifacts predate reservation and remain legacy post-run completed entries (no `manifest_sha256`); they were not rerun. Scope limits: the ledger is local tamper-evident file discipline, not an external service; `benchmarks/run_canonical_eval.py` still uses only a per-output-path file lock and is not routed through the global ledger (open acceptance blocker); `EvaluationKey` covers the primary processed dataset file (auxiliary content/small-matrix files are recorded in most manifests but outside the key); ranking runners use split-time leakage guards, with some artifact leakage flags stored as literals. See `docs/PUBLICATION_REPRODUCIBILITY_REPORT.md` for the artifact inventory and ledger entries.
- **Statistics:** paired cluster bootstrap (users/timestamp clusters/row blocks), hierarchical seed bootstrap with 3-seed warning, Holm correction helper, unadjusted p-values labeled descriptive. OPE uses real logged propensities with IPS/SNIPS/DR/DRos/Switch-DR/DM and overlap diagnostics (Open Bandit evaluation: 258,892 rows, about 86,297 impressions grouped into 74,476 unique-timestamp clusters).
- **Reports:** `docs/COMPETITIVE_BENCHMARK_REPORT.md`, `PUBLICATION_REPRODUCIBILITY_REPORT.md`, `DATASET_COVERAGE_REPORT.md`, `MULTI_DOMAIN_GENERALIZATION.md`, `INDUSTRY_BENCHMARK_POSITIONING.md`, `research/benchmarks/BENCHMARK_MATRIX.md` are generated by `research/benchmarks/build_reports.py` from frozen artifacts. Headline finding: results are mixed; the CausalStream engine loses to ItemKNN on the Last.fm sampled scope and to target popularity in the cross-category pilot, while beating popularity/BPR/weak reference baselines on several datasets; no SOTA/FAANG/top-lab claim is supported.
- **Key negative findings:** CausalStream engine relevance/default variants lose on MovieLens sampled candidates (final: item_knn 0.921, popularity 0.888, engine default 0.591, relevance 0.342) and to ItemKNN on Last.fm sampled candidates, lose to target popularity in the cross-category pilot, and beat the available baselines on KuaiRec sampled candidates (final relevance 0.174 vs best baseline time_popularity 0.101). The full retrieval-to-slate pipeline is weak on MovieLens and KuaiRec subcohorts (near-zero retrieval recall, repetition violations because `view` events do not suppress history in the engine); Amazon subcohorts behave better (Gift_Cards pipeline NDCG@10 0.237, Subscription_Boxes 0.075, Digital_Music 0.021). The Criteo artifact stores a per-block-mean ECE point that differs from the pooled full-evaluation ECE; reports show the full-evaluation point and bootstrap draw mean/CI with a caveat.
- **Frontends:** Studio and Ops gained a command palette (`Cmd/Ctrl+K`), tab shortcuts, Commands buttons, view reload, and offline/API-failure banners with retry. Both production builds pass; see `docs/FRONTEND_ACCEPTANCE_REPORT.md` for exact verification status. Backend contracts are unchanged.
- **Remaining gaps:** blocked datasets, sampled-candidate engine ranking on large catalogs, compact rather than tuned baselines, Criteo shard-only scope, OBD men-campaign-only scope, cross-category small-N pilot, no online A/B test and no independent third-party rerun. Continue from priorities in `docs/INDUSTRY_BENCHMARK_POSITIONING.md`.

## 9. Advanced recommendation, retrieval, causal AI and research engine upgrade (2026-12-24)

- **Runtime:** `retrieval_backends.py` (versioned NPZ retrieval index, exact/FAISS embedding backends, RRF with duplicate-id dedupe), `method_registry.py` (49 entries, 21 production-approved), tenant index registration and snapshot persistence in `state.py`, `recsys_ranker.py` public IPS helper, engine `retrieval_index` sources and four repetition policies, API/Ops endpoints, Studio "Methods & Retrieval" and Ops "Models & Indices" tabs (read-only policy list; repetition settings via recommendation-experience API). Covered by `tests/test_advanced_platform.py` (8 tests); both frontends build.
- **Validation evidence:** MovieLens-32M and KuaiRec v2 validation-only retrieval/ranking/pipeline runs (seed 7; cohort 600 retrieval, 50 pipeline users), OBD men days 0-2 estimator agreement against Open Bandit Pipeline (`obp` 0.4.1: inline formulas max abs difference 5.2e-18; runtime `recsys_ranker` functions including DRos max abs difference 4.7e-5, bounded by the 4-decimal DR rounding), a synthetic PIT feature microbenchmark (p50 0.025 ms, 0 future leaks; see `docs/FEATURE_INFRASTRUCTURE_ASSESSMENT.md`), and a CPU serving benchmark (exact vs FAISS flat/HNSW/IVF on 87,585 ML genre embeddings; end-to-end exact vs HNSW engine). Ten reports listed in README summarize measured tables and limitations.
- **Defect found and disclosed:** frozen `csbench.models.ItemKNN` applies extra inverse-degree weighting (not true cosine). Old artifacts were not modified; upgrade tables use corrected cosine KNN and show the legacy score for comparison.
- **Protection:** validation-only runs did not touch the final-test ledger or the 10 frozen final artifacts. `verify_artifacts.py` adds a disclosed `recommendation.py` code-drift rule for the 16 frozen manifests because the engine file changed after those runs, and a disclosed `recsys_ranker.py` rule for the two frozen Open Bandit manifests because a public IPS helper was added after those runs (existing estimator functions unchanged); the prior engine rows in the new reports come from those frozen artifacts. New retrieval/ranking methods were not run on the protected final test.
- **Serving finding:** vectorised exact NumPy search is 1.89 ms/query on the 87,585-item MovieLens genre matrix (previous draft Python sort was 169.8 ms/query); FAISS flat was 2.53 ms with equal tie-aware recall, and default HNSW/IVF had low tie-aware recall (0.144/0.919) because only 1,798 unique embedding rows exist. Exact NumPy remains default; FAISS is optional. End-to-end engine p50 is 0.54-0.65 s, dominated by per-call Python candidate materialisation and scoring over the catalog; reducing that overhead is open.
- **Experiment register:** `research/experiments/UPGRADE_VALIDATION_REGISTER.md` records hypotheses, baselines, changes, runtime, metrics, CI availability, keep/discard decisions and result hashes.
- **Open gaps:** LightGCN not trained on MovieLens (CPU budget); compact CPU models untuned; one seed; feature benchmark is synthetic in-process only (no HTTP/concurrency/external store/range queries); no new Amazon/Last.fm/Criteo validation runs; multi-objective and bandit changes not newly measured; sequence-length/new-session sensitivity and per-constraint slate tradeoffs not measured; no EconML/CausalML/TorchRec/Merlin/Qdrant/Vespa/Feast integration; no GPU; new UI tabs were visually inspected on the pre-polish release-candidate code; the post-audit Studio polish (penalty disabled outside `decay`, cards show freshness/penalty/half-life) was built but not re-viewed in the cloud browser.

## 10. Final completion pass commands and evidence (2026-12-25)

```bash
# Backend checks
uv lock --check
.venv/bin/ruff check src tests benchmarks
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy src/causal_stream
.venv/bin/bandit -r src/ -ll
.venv/bin/pytest -q --cov=causal_stream --cov-report=term-missing
.venv/bin/python benchmarks/run_bench.py
.venv/bin/python research/benchmarks/verify_artifacts.py

# Frontend builds/design check
cd frontend && npm run build && node scripts/design-check.mjs
cd frontend-ops && npm run build

# Local browser suites (Chromium libraries required; e2e needs a fresh demo stack)
cd frontend && npm run test:e2e
cd frontend && STUDIO_URL=http://127.0.0.1:3001 OPS_URL=http://127.0.0.1:5274 npm run test:a11y
```

- **Canonical v2 reproduction:** validation-only runs use a new experiment ID under `research/experiments/` with no ledger write; `--evaluate-final-test` is consumed for `canonical-eval-v2-final-20261225` (ledger 11–12) and must be refused. New final-test evidence requires a new protocol version/identifier.
- **Evidence folder:** `docs/acceptance/final-completion-20261225/` contains e2e/axe/verify/pytest/bandit/bench logs, `design_check.json`, `performance_probe.json`, `axe_report.json`, `axe_summary.txt`, and 42 screenshots under `screens/`.
- **Open production blockers are unchanged:** shared multi-writer DB/RLS/HA, external IdP/SSO/SAML/SCIM, KMS/WORM/SIEM, cloud deployment, fixed-hardware SLO, independent pen test, production/customer data validation, Chromium-only browser coverage without native screen-reader review or WCAG certification.

## 11. 2026-12-25 production uplift handoff

Starting point for this pass: `d32709d` (recovery tag `baseline-pre-uplift-20261225`,
recovery branch `recovery/pre-uplift-d32709d`). Authoritative summary:
[`docs/UPGRADE_COMPLETION_REPORT_20261225.md`](docs/UPGRADE_COMPLETION_REPORT_20261225.md);
decision record: [`docs/DEFECT_REGISTER_20261225.md`](docs/DEFECT_REGISTER_20261225.md) and
[`docs/PRODUCTION_QUALITY_SCORECARD.md`](docs/PRODUCTION_QUALITY_SCORECARD.md).

- **Still release candidate, not production approved.** Classification stays **2**.
- **Tests:** 480 passed, 1 skipped, 89.06% branch coverage in 88.71 s, including 16 real
  PostgreSQL tests and 33 tracing tests. `benchmarks/run_bench.py` exit 0; artifact
  verifier exit 0 with 60 disclosed drift entries and no failures.
- **Post-audit fixes (`7bcc400`):** unknown future-version `traceparent` flags no longer
  crash requests; tracer shutdown flushes queued spans; DSN redaction masks
  `sslpassword` and query secrets; `TenantScopedStore(dsn, tenant_id=...)` binds a tenant;
  auto-migration applies pending versions; Ops `uptime_note` reflects PostgreSQL.
- **Independent audit:** one independent-agent audit ran (SPEC 5, DESIGN 5, CORRECTNESS
  6, QUALITY 6); see `docs/DEFECT_REGISTER_20261225.md` §3. Its top recommendation —
  wiring tenant-bound PostgreSQL into a conflict-safe multi-writer runtime and the
  deployment artifacts — remains open. The 23-dimension scorecard is a provisional
  self-assessment, not an independent score.
- **New runtime code:** `src/causal_stream/postgres_store.py`, `src/causal_stream/tracing.py`;
  small changes in `persistence.py`, `state.py`, `observability.py`, `api.py`.
- **New tests:** `tests/test_postgres_store.py`, `tests/test_tracing.py`,
  `tests/test_ope_fixture_reference.py`.
- **Optional dependency:** `psycopg[binary]>=3.2` behind `[postgres]`; `requires-python` is
  now `>=3.11`; `[full]` floors `filelock>=4.6.1` and `transformers>=5.27.1`.
- **Commands added/changed:**
  ```bash
  # PostgreSQL tests (real server; pgserver is test-only, not in the lock)
  uv sync --extra dev --extra postgres
  uv pip install pgserver
  CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q tests/test_postgres_store.py
  # Or point at your own PostgreSQL instance (role needs CREATEDB for the test fixture):
  CAUSALSTREAM_TEST_POSTGRES_DSN=postgresql://... uv run --no-sync pytest -q tests/test_postgres_store.py

  # OPE reference fixture (optional `obp` is already in the dev env; not runtime)
  uv run python research/benchmarks/run_ope_fixture_reference.py

  # Tracing: opt-in OTLP/HTTP JSON export (no collector configured by default)
  CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 \
    uvicorn causal_stream.api:app --host 127.0.0.1 --port 8000

  # k6 load test against a seeded local target (k6 downloaded to /tmp, not committed)
  uv run python deploy/load/local_target.py &
  k6 run -e SCENARIO=steady -e VUS=10 -e DURATION=30s deploy/load/k6_read_path.js

  # Browser suites with engine selection (default chromium)
  cd frontend && PW_BROWSER=firefox npm run test:e2e
  cd frontend && PW_BROWSER=firefox STUDIO_URL=http://127.0.0.1:3001 OPS_URL=http://127.0.0.1:5274 npm run test:a11y
  ```
- **Deployment:** Terraform/Helm hardened and validated statically; still one task/replica
  per component because state is process-local, and no PostgreSQL wiring exists in either.
- **Evidence:** `docs/acceptance/production-uplift-20261225/` (pytest, ruff, mypy, bandit,
  benchmark, verify logs; `browser/`, `load/`, `security/`, `security-post-fix/`,
  `deployment/`, `science/`).
- **Not verified:** WebKit (EGL/WPE unavailable), Docker build/image scan, cloud/Kubernetes
  apply, fixed-hardware SLO, manual screen-reader/zoom review, independent penetration test.
