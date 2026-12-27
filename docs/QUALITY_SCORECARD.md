# CausalStream Quality Scorecard

Date: 2026-12-24. Branch: `v1.0-rc1-source`. This scorecard assesses each dimension independently. It is not an average and does not override a critical failure in one dimension with strength in another. **Production readiness is not approved.** All recommendation evidence is `SYNTHETIC`.

Allowed statuses: Complete and verified; Implemented, not fully verified; Partially implemented; Blocked externally; Not implemented; Not applicable.

## Summary

| # | Dimension | Status | Critical caveat |
| ---: | :--- | :--- | :--- |
| 1 | Recommendation quality | Implemented, not fully verified | Synthetic gains over cosine are modest and not consistently outside CI; cold start and MMoE are weak; objective-weight result conflicts across validation and final test |
| 2 | Scientific validity | Implemented, not fully verified | Canonical temporal protocol and locked final test exist, but only on synthetic data; a metric defect was found and fixed; weight conflict unresolved |
| 3 | Data and feature correctness | Implemented, not fully verified | PIT/bitemporal/contract tests pass, but persistence is single-host SQLite and no external data platform was validated |
| 4 | Serving performance | Partially implemented | Local synthetic latency is measured; no fixed-hardware SLO/load certification or distributed serving evidence |
| 5 | Product completeness | Implemented, not fully verified | Release-candidate cloud-browser pass verified all 7 Studio tabs and 5 Ops tabs at 1440/768/390, including rerank controls, ranker approval, OPE load/run, key creation, rollback/reset, kill-switch, audit filter/Details/JSON export, OpenLineage export, valid signed-bundle verification and tenant creation; committed browser runner still not executable locally; enterprise identity/shared DB/deployment remain open |
| 6 | Studio design and usability | Implemented, not fully verified | Redesign delivered brand, Geist typography, dark/light themes, shells and all tab layouts; release-candidate cloud browser verified all 7 tabs including Methods & Retrieval and new reranking controls, responsive overflow, zero unlabeled controls and no console/page errors; local Playwright not run, no axe/WCAG or screen-reader audit, network-error/Retry only verified in the prior pass |
| 7 | Ops design and operability | Implemented, not fully verified | Release-candidate cloud browser verified all 5 Ops tabs (including Models & Indices) for real data, plus kill-switch engage/release, audit filter/Details/JSON export, OpenLineage export, valid signed-bundle verification and tenant creation; Ops has real diagnostics, kill switch, audit and readiness/logs; committed Ops e2e is minimal and was not run locally |
| 8 | Security and tenant isolation | Implemented, not fully verified | Good local controls/tests; baseline security headers/CSP/cache policy added and tested; no external IdP/SAML/SCIM/KMS/key rotation/SIEM; rate limits/backoff are process-local; no independent penetration test |
| 9 | Reliability and recovery | Partially implemented | Local durability, rollback, timeout fallback and audit recovery tests pass; no HA, multi-writer RLS, DR exercise or shared infrastructure recovery |
| 10 | Observability | Implemented, not fully verified | New JSON access logs, `X-Request-ID` and `/readyz`; real metrics/health/audit exist; no external log/metric collector, alert routing or production SLO evidence |
| 11 | Documentation | Implemented, not fully verified | Release-candidate docs add an authoritative A–H final report and reconcile counts, tabs, headers and reservation semantics; historical snapshots remain in older reports and no doc generation/CI check enforces consistency |
| 12 | Release readiness | Blocked externally | Classified Functional integrated product (release-candidate state); production not approved; shared DB/HA, identity, deployment, browser CI, SLO, real-data full-pipeline and independent security/accessibility gates remain open |

## 1. Recommendation quality

- **Status:** Implemented, not fully verified.
- **Evidence:** `benchmarks/results/canonical_eval_validation.json`, `benchmarks/results/canonical_eval_2026-12-24.json`, `benchmarks/results/recommendation_bench.json`, `benchmarks/results/recsys_synthetic.json`, `research/autoresearch/results/run_exp-004-full-idcg.json`.
- **Test / benchmark results:**
  - Legacy seed-42 benchmark (corrected full-truth IDCG): engine NDCG@10 **0.2222** vs cosine 0.1725 and popularity 0.0356; recall@50 0.8833.
  - Canonical 5-seed validation: `engine_rank` **0.1702** vs cosine 0.1251 (delta +0.0450, 95% CI [+0.0129, +0.0782]) and popularity 0.0339; full pipeline 0.1694 (vs engine rank -0.0008, CI [-0.0130, +0.0108]); GBDT 0.1421, hybrid 0.1400.
  - Canonical locked final test (single run): `engine_rank_relevance` 0.2309, `engine_rank` **0.2081**, full pipeline 0.1975, hybrid 0.1955, cosine 0.1879. `engine_rank` vs cosine +0.0202 CI [-0.0048, +0.0452]; relevance-only vs engine rank +0.0229 CI [+0.0025, +0.0427].
  - Exp-004 harness (corrected metric, per-user temporal holdout): relevance-only 0.2218 vs default 0.1917 (+0.0301, CI [+0.0047, +0.0551]); no-repetition-suppression 0.1390 (-0.0527).
  - Calibration final test: GBDT calibrated ECE 0.0163 (raw 0.0220); MMoE raw ECE 0.4787, calibrated 0.4918 with temperature clamped at 0.05; catalog CTR ECE 0.5872. Cold-start final test: engine 0.0540 vs popularity 0.0404; validation engine 0.0318 vs popularity 0.0337.
- **Known defects:**
  - Old NDCG implementation used slate-only IDCG; fixed in `5f3ba6a` and old artifacts refreshed.
  - Relevance-only vs default multi-objective weights produce opposite conclusions in validation (single-item labels), per-user harness and final test (multi-item labels). No production default change was made because changing after the final test would be test-set tuning.
  - Two-tower, MMoE and GBDT baselines are untuned and weak on this synthetic task; MMoE temperature saturates at the lower clamp; catalog CTR scores are not calibrated propensities.
  - Cold-start engine slate is near or below popularity on synthetic data.
- **Remaining limitations:** Synthetic latent-category data only; no real-customer relevance or business-uplift evidence; observed business counts are not incremental outcomes.
- **Next acceptance criteria:** Pre-register a relevance-weight experiment on a new prospective validation split; evaluate on an approved real/public dataset with a fresh untouched final-test manifest; require cold-start and calibration thresholds; do not tune on the locked final test.

## 2. Scientific validity

- **Status:** Implemented, not fully verified.
- **Evidence:** `benchmarks/run_canonical_eval.py`, `benchmarks/results/canonical_eval_manifest.json`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md`, `tests/test_canonical_eval.py`, `research/autoresearch/program.md`.
- **Test / benchmark results:**
  - Canonical protocol: fixed seeds 7/13/42/101/2024; global temporal train/validation/test cutoffs; hashed per-seed dataset/split manifests; identity and temporal checks; shared sorted candidate lists for all shared-pool models; binary relevance; full-truth IDCG; 2000-resample paired bootstrap CIs; validation default; explicit lock for final test.
  - Final artifact: `temporal_leakage_violations_total: 0`, `truth_items_missing_from_candidates: 0`, `candidate_sets_identical_for_all_shared_models: true`, `repetition_violations_total: 0`.
  - Manifest hashes six evaluation source files and records split hashes for all seeds; final test run on clean commit `9bcd2b1` (`git_dirty: false` in artifact).
  - `tests/test_canonical_eval.py` (3 tests) covers validation-only lock, manifest mismatch refusal, final-test overwrite refusal, validation-temperature transfer, identity errors, tree sanity and bootstrap determinism.
  - `pytest`: **423 passed, 1 skipped, 1 warning, 88.83% branch coverage** (85% gate).
- **Known defects:** The reconciliation found a real metric defect (slate-only IDCG) that inflated the old benchmark; fixed and disclosed. The objective-weight conflict is unresolved. Recsys synthetic remains non-temporal and its baseline is Stage-1 order, not cosine. Audit found: pooled bootstrap CIs treat 300 user-seed rows as independent and ignore seed clustering (per-seed std shown separately); `candidate_sets_identical_for_all_shared_models` is asserted by shared construction, not measured per model; the final-test no-overwrite guard protects only the chosen output path, so a second run to another `--json-out` against the same manifest is not blocked; the evaluation script is a large single module that uses private engine internals. These were documented rather than changed because evaluation source is manifest-locked after the final-test run.
- **Remaining limitations:** Final-test lock is file-based discipline plus manifest hashing, not an external immutable ledger or global run ledger; one synthetic dataset family; no public/real benchmark; no pre-registered multi-seed final-test replication; research harness shares the delivery branch (no separate research worktree was created).
- **Next acceptance criteria:** Freeze protocol before any real-data run; add a persistent final-test consumption ledger outside the evaluation artifact and test that a second run to a new output path is refused; use seed-clustered or hierarchical bootstrap intervals alongside per-seed dispersion; run a fresh prospective validation and independent final holdout; report effect sizes with uncertainty, not just point estimates; register any metric/split changes as new protocol versions.

## 3. Data and feature correctness

- **Status:** Implemented, not fully verified.
- **Evidence:** PIT feature/lakehouse/ingestion tests, canonical identity/split checks, `docs/DATA_AND_FEATURE_GOVERNANCE.md`.
- **Test / benchmark results:** Full pytest passes (423 tests, 88.83% branch coverage), including bitemporal knowledge cutoffs, PIT fuzz, feature contracts, ingestion validation and canonical identity/split assertions. Core benchmark reports PIT RMSE 2.6664 vs leaky join 8.5424; split conformal coverage 0.93 on its synthetic task.
- **Known defects:** Canonical global early cutoffs exclude generator negative/skip events from training history; early validation has one relevant item per user. Catalog CTR score is not a calibrated probability.
- **Remaining limitations:** Control-plane and durable ingestion stores are SQLite single-host; live feature history, bandits and caches are not all persisted; no Kafka/Flink/warehouse/feature-store integration was tested; no real data quality profile.
- **Next acceptance criteria:** Validate against approved external warehouses/streams; document freshness and ingestion-lag SLOs with measured data; add multi-writer transactional store with row-level tenant isolation; exercise negative-feedback exclusions in temporal splits.

## 4. Serving performance

- **Status:** Partially implemented.
- **Evidence:** `benchmarks/results/canonical_eval_2026-12-24.json`, `benchmarks/results/recommendation_bench.json`, `benchmarks/run_bench.py` output, observability latency logging.
- **Test / benchmark results:**
  - Canonical final-test engine latency (mean of per-seed percentiles): P50 21.69 ms, P95 29.94 ms, P99 43.93 ms on 60-user/120-item synthetic catalog, single process, 2 logical CPUs.
  - Canonical validation: P50 19.89 ms, P95 29.56 ms, P99 34.63 ms. Legacy benchmark refreshed: P50 28.81 ms, P95 37.00 ms, P99 53.42 ms, throughput 32.8 requests/s.
  - Core retrieval 10K benchmark: P50 6.66 ms, P99 12.82 ms (latest local run; earlier runs 5.91–5.97 ms P50), full-pool NDCG@10 0.9292.
  - Frontend production builds pass for Studio and Ops.
- **Known defects:** Latency varies with host load (28–30 ms P50 across runs); MMoE inference/training is slow; no fixed-hardware profile; no production throughput/error-rate load test; no measured CPU/memory limits for multi-tenant load.
- **Remaining limitations:** VM snapshot is not a production SLO; no horizontal scaling, ANN index, cache, external feature-store latency or network/database overhead included; single-host persistence.
- **Next acceptance criteria:** Define measurable SLOs (e.g. request success rate, P95 recommendation latency, timeout/fallback rate, queue lag); run fixed-hardware load tests with warm/cold caches and concurrent tenants; publish capacity limits and resource consumption; test degraded dependency modes.

## 5. Product completeness

- **Status:** Implemented, not fully verified.
- **Evidence:** Studio and Ops source/builds, prior browser acceptance in `docs/UI_ACCEPTANCE_REPORT.md`, `frontend/e2e/acceptance.mjs`, API tests (423 passing, 1 skipped), observability changes.
- **Test / benchmark results:** Studio and Ops `npm run build` pass (`tsc --noEmit` + Vite). Prior 2026-12-24 cloud-browser pass covered Studio connect, onboarding, experience creation, catalog management, preview, evaluation, read-only gating, ranker approval, rollout advance/rollback/reset, and Ops sign-in, tenant kill switch, audit filter/export and evidence input validation. New backend tests cover ready probes, request IDs, redacted logs and unchanged auth/rate-limit behavior.
- **Known defects:** The committed Playwright acceptance suite was not executed in this pass because local Chromium lacks `libglib-2.0.so.0`; new accessibility/tablet checks are unverified at runtime. Ops has no full dedicated browser suite. Valid signed evidence-bundle verification was not repeated in the final prior browser pass. Some governance/approval/evidence/lineage workflows rely on API tests rather than a recorded end-to-end browser run.
- **Remaining limitations:** Product workflows exist but enterprise identity, shared persistence and external integrations remain incomplete; no onboarding wizard persistence beyond current experience state.
- **Next acceptance criteria:** Execute committed Studio and Ops suites in a browser-capable runner across desktop/tablet/mobile; add a dedicated Ops e2e for tenant administration, ingestion failure, security events, incident, evidence and recovery; record screenshots and exact browser/viewport versions for every major workflow.

## 6. Studio design and usability

- **Status:** Implemented, not fully verified.
- **Evidence:** `frontend/src` redesign, `frontend/e2e/acceptance.mjs`, `docs/UI_ACCEPTANCE_REPORT.md`, prior screenshots under `docs/acceptance/`.
- **Test / benchmark results:** Production build passes. Prior cloud-browser pass observed desktop 1440×1000 and mobile 390×844, no page-body overflow on tested tabs, read-only controls disabled with notices, real API state, error/retry in automated script, skip link, focus-visible styles, reduced-motion CSS and accessible nav labels. The committed Playwright script now also contains automated checks for HTML lang, h1, main/nav landmarks, skip-link first Tab focus, unlabeled controls, unlabeled form fields, image alt and tablet/mobile overflow.
- **Known defects:** New accessibility checks have only been syntax-checked; not run in a browser. No axe/WCAG automated audit or screen-reader test. Prior browser pass did not visit every Studio tab; some empty/loading/disabled states are covered only by tests or script. No tablet visual review recorded.
- **Remaining limitations:** Design quality is judged by code review and prior browser evidence, not a fresh visual review in this pass; no user research/usability testing; key stored in `sessionStorage`.
- **Next acceptance criteria:** Execute new checks in a browser, add axe-based WCAG checks, review all Studio tabs at desktop/tablet/mobile, capture fresh screenshots, and test keyboard-only flows for forms, tables and rollout approvals.

## 7. Ops design and operability

- **Status:** Implemented, not fully verified.
- **Evidence:** `frontend-ops/src`, Ops API tests, `state.ops_health()`, `docs/OPERATIONS_RUNBOOK.md`, prior browser pass, new `observability.py` and `/readyz`.
- **Test / benchmark results:** Ops API tests and full suite pass. `ops_health` returns real tenants, rollout stages, traffic, requests/errors, latency, stream health, alerts, audit integrity, persistence status. Prior browser pass verified wrong-key rejection, sign-in, real overview/tenants/stream health/kill switch/audit filter/export, desktop and mobile no overflow. New APIs expose `X-Request-ID`, JSON access logs and readiness based on audit-chain validity; tested with a 503 readiness case.
- **Known defects:** Access logs do not yet attach tenant IDs to every route (auth happens inside handlers); validation/JS/console/network capture per request is basic; Ops committed browser e2e covers only sign-in/audit, not all tabs or recovery workflows; new a11y/tablet checks unexecuted. `readyz` reads audit integrity synchronously and only reflects audit validity, not every dependency.
- **Remaining limitations:** No external SIEM/log/metric/trace collector; no distributed tracing; no real infrastructure signals; TOTP/rate-limit state process-local; no WORM audit; no cross-region operational drill.
- **Next acceptance criteria:** Add Ops browser suite for tenants, health, ingestion failure, security events, evidence inspection, permissions and recovery; add request IDs to logs for handled errors and tenant-scoped diagnostics; integrate log/metric export; externalize audit/rate-limit state; test playbook drills.

## 8. Security and tenant isolation

- **Status:** Implemented, not fully verified.
- **Evidence:** `src/causal_stream/security.py`, `api.py`, `internal_api.py`, API integration tests, `docs/SECURITY_ASSESSMENT.md`, `docs/SECURITY_TENANT_ISOLATION_REPORT.md`.
- **Test / benchmark results:** 423 tests pass, including tenant claim isolation, scoped keys, read-only behaviors, rate limit keyed on client address despite credential rotation, failed-auth backoff and audit, TOTP replay rejection, body-size limit, OIDC local verification, CSV export neutralization, separation of duties, evidence signing and audit hash chain. New tests verify logs redact query strings, API keys and error details, and both APIs propagate request IDs and readiness.
- **Known defects:** Rate limits, failed-auth backoff and TOTP replay state are process-local; `readyz` is unauthenticated status-only; no CSP/security-header audit; Studio stores API key in sessionStorage; body limit/rate defaults are not production-tuned.
- **Remaining limitations:** SQLite has no row-level security and multi-process concurrency is not validated; no external IdP/SAML/SCIM/session revocation/key rotation/secret manager; evidence signing uses application-managed HMAC, no KMS/HSM; audit is local JSONL, no WORM/SIEM; no independent penetration test or dependency CVE audit in this pass.
- **Next acceptance criteria:** Replace evaluation-only trust with shared external identity and secrets; add key rotation/expiry and revocation; validate tenant isolation under concurrent multi-writer storage; add security headers/CSP; complete third-party threat model and penetration test; forward audit to immutable external storage.

## 9. Reliability and recovery

- **Status:** Partially implemented.
- **Evidence:** Persistence/audit durability tests, rollout/kill-switch/rollback tests, `docs/OPERATIONS_RUNBOOK.md`, `docs/GOVERNANCE_DURABILITY_REPORT.md`.
- **Test / benchmark results:** Full test suite passes including state save/restore, audit hash-chain verification, timeout fallback, rollout rollback, kill-switch behavior and durable endpoint 409 responses when unconfigured. Ops health exposes persistence write errors and audit integrity; `/readyz` returns 503 if audit integrity is invalid or audit writes have errors.
- **Known defects:** Local SQLite control-plane store is single-host; live feature history, bandits, caches and several runtime stores are memory-only unless explicitly persisted; no HA/failover, backup/restore drill in this pass, multi-process lock validation or queue recovery against external infrastructure; readiness only checks audit state.
- **Remaining limitations:** Single-host architecture cannot be described as distributed production infrastructure; no disaster recovery RPO/RTO evidence; no retry/backoff integration with external dependencies; no chaos/failure-injection beyond unit tests.
- **Next acceptance criteria:** Implement/test transactional shared control plane and backing stores; add backup/restore drill with measured RPO/RTO; add readiness checks for all critical dependencies; test multi-instance failover, queue replay and degraded operation; define and exercise incident recovery runbooks.

## 10. Observability

- **Status:** Implemented, not fully verified.
- **Evidence:** `src/causal_stream/observability.py`, API/Ops middleware, existing `monitoring.py`, latency/stream/audit state, tests in `tests/test_observability.py`.
- **Test / benchmark results:** New single-line JSON access logs for both APIs include `ts`, level, service, event, request ID, method, path (no query string), status, latency, peer hash and error type; incoming `X-Request-ID` validated/generated and returned on normal, 4xx and unhandled-500 responses (after audit fix; generic body without exception details); health/readiness paths excluded from logs; unhandled errors logged as status 500 and re-raised to the outer handler. Readiness returns ready/not-ready; access log can be disabled via `CAUSALSTREAM_ACCESS_LOG`. Existing ops health reports latency, requests/errors, stream lag/queue depth, model/policy rollout state and audit integrity. 9 observability tests pass.
- **Known defects:** Logs are emitted to stderr only; no request ID propagation into tenant audit/decision records or downstream correlation beyond the response header; log volume/rotation/redaction policy is basic; no OpenTelemetry/metrics endpoint; latency percentiles are process-local; no tested production SLO/alert routing; `audit_integrity()` called by readiness can be costly at scale.
- **Remaining limitations:** No external log/metric/trace backend or SIEM; no cross-service tracing; no automated alert delivery; no production capacity observability.
- **Next acceptance criteria:** Add tested SLOs and alert rules; export structured logs/metrics/traces; attach request ID to decision/audit lineage; add log redaction/rotation and sampling; test alerting and runbook linkage; make readiness checks bounded and dependency-aware.

## 11. Documentation

- **Status:** Implemented, not fully verified.
- **Evidence:** New `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md`, this scorecard; refreshed `docs/BENCHMARK_REPORT.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/RELEASE_READINESS.md`, `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/KNOWN_LIMITATIONS.md`, `docs/OPERATIONS_RUNBOOK.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/UI_ACCEPTANCE_REPORT.md`, `docs/PRODUCT_SPECIFICATION.md`, `docs/MODEL_AND_POLICY_GOVERNANCE.md`, `docs/EXTERNAL_REFERENCES_AND_RESEARCH.md`, `README.md`, `HANDOFF.md`.
- **Test / benchmark results:** Documentation cross-checked against artifacts for 423 tests / 88.83% coverage, corrected benchmark NDCG values, canonical validation/final-test values, manifest/commit provenance, benchmark baseline naming, new observability endpoints, and explicit not-approved release state. Historical reports are marked historical rather than rewritten as current.
- **Known defects:** Repeated numeric tables across five documents drifted (log key `ts` vs `timestamp`, validation latency from standalone vs embedded artifact, final-test lock wording); corrected after the independent audit. Some historical reports retain old snapshot numbers with banner caveats; remaining docs may mention older commit SHAs as historical context. No doc generation/CI link checker.
- **Remaining limitations:** Documentation reflects local VM evidence only; no external legal/compliance certification.
- **Next acceptance criteria:** Derive tables from artifacts or keep one summary document and link to it; add a docs/link/consistency CI check; update after real-data, infrastructure and browser-runner acceptance.

## 12. Release readiness

- **Status:** Blocked externally.
- **Evidence:** `docs/RELEASE_READINESS.md`, `docs/KNOWN_LIMITATIONS.md`, open blockers across data, infrastructure, security and acceptance.
- **Test / benchmark results:** Local engineering gates pass: 423 tests, 88.83% branch coverage, Ruff/format, mypy, Bandit `-ll`, `uv lock --check`, core benchmark, both frontend production builds. Local commits are on branch `v1.0-rc1-source`; no push/deploy was performed.
- **Known defects / blockers:**
  - Synthetic-only recommendation evidence; unresolved relevance-weight conflict; cold-start and MMoE calibration weaknesses.
  - No shared multi-writer transactional database/RLS/HA; single-host SQLite persistence cannot be called distributed infrastructure.
  - No external OIDC/SAML/SCIM identity, key rotation lifecycle, KMS/HSM signing, WORM audit or SIEM forwarding.
  - No Kafka/Flink/Redpanda/warehouse integration validated; no Docker/Helm/Terraform/cloud deployment executed.
  - No fixed-hardware production SLO/load certification; no independent penetration test, dependency CVE audit or accessibility audit.
  - Committed browser acceptance/accessibility suite was not run in this pass due missing local Chromium libraries; valid signed evidence-bundle browser check not repeated.
  - The canonical-eval final-test guard is file-based per output path; the real-data research toolkit now has a global ledger with pre-run reservation/finalization, and the frozen 2026-12-24 final artifacts remain legacy post-run entries (disclosed drift). Canonical bootstrap intervals ignore seed clustering; the research toolkit has cluster/seed-aware statistics.
- **Remaining limitations:** Material acceptance gates remain open; production readiness is not approved.
- **Next acceptance criteria:** Close every blocking item above with testable evidence on target infrastructure and approved data; obtain independent security/accessibility review; run full Studio/Ops acceptance on supported browsers; record signed release evidence and go/no-go approval. Do not claim production readiness before these gates pass.

## Real-data benchmark update (2026-12-24)

- **Closed from the previous scorecard:** the per-output-path final-test guard is replaced by a content-addressed global ledger (`research/manifests/final_test_ledger.json`) with append-only hash chain and writer-level refusal across output paths; bootstrap intervals now support user/impression/row-block clustering and hierarchical seed resampling; the research harness is isolated in `research/benchmarks/csbench/` and `research/autoresearch/` (research-only, not imported by the runtime); real-data evidence now exists across movies, music, short video, e-commerce reviews, off-policy evaluation and CTR calibration, with a license/checksum registry and blocked-dataset records.
- **New evidence:** five required reports and `research/benchmarks/BENCHMARK_MATRIX.md` generated from frozen artifacts; 10 research-toolkit tests pass (including multi-process ledger serialization); `verify_artifacts.py` passes for all 10 final artifacts, 34 dataset file hashes and 139 manifest code hashes; real-data finals consumed ledger sequences 1-10 and validation runs never touch the ledger; both frontend production builds pass with the new command palette and connection/offline banners.
- **Still open (not superseded):** shared PostgreSQL/RLS/HA control plane, external identity/SSO/RBAC, key rotation/KMS/WORM audit, streaming/warehouse integrations, remote CI and container/Helm/kind execution, fixed-hardware performance certification, independent security/accessibility review, independent third-party reproduction of benchmark results, blocked datasets (MIND, Yelp, full Criteo, KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket, Netflix), full-catalog engine ranking at large scale, tuned SOTA baselines, Criteo shard-only scope, OBD men-campaign-only scope, full-pipeline readiness on media catalogs (low retrieval recall and view-history repetition violations on MovieLens/KuaiRec), ledger consumption occurring after scoring instead of a pre-run key reservation, auxiliary feature/small-matrix files outside the ledger key, and duplicated runner/palette code pending consolidation.
- **Claim status:** research-grade, reproducible multi-domain evidence exists, but no SOTA/FAANG/top-lab or production-uplift claim is supported; non-commercial dataset flags restrict commercial marketing use.

## Release-candidate final pass (2026-12-24)

This section supersedes older counts and UI-inspection statements in this scorecard. See [`FINAL_RELEASE_REPORT.md`](FINAL_RELEASE_REPORT.md) for the authoritative A–H record.

- **Engineering checks:** **423 passed, 1 skipped, 1 warning, 88.83% branch coverage**; Ruff check/format (60 files), mypy (27 source files), Bandit (`-ll` exit 0; 0 medium/high, 2 low), `uv lock --check`, `run_bench.py`, `verify_artifacts.py` (`VERIFIED`: 10 artifacts, 20 manifests, 34 dataset hashes, 82 matching code hashes, 58 disclosed drift entries), `research/benchmarks/csbench/tests_core.py` (14 passed), C++ ring direct g++ `5/5`, Studio/Ops builds, `npm audit --omit=dev` (0 vulnerabilities both).
- **Security headers:** both APIs send nosniff, DENY framing, no-referrer, Permissions-Policy, same-origin CORP, strict JSON CSP / HTML docs CSP and `Cache-Control: no-store` on `/v1/`, including 401/404/500 responses; 3 new tests. No external header/CSP audit or pen test was done.
- **Studio:** Recommendations now exposes freshness weight, repetition policy, repetition penalty and decay half-life with inline validation and card summary; cloud browser verified create/preview/evaluate, read-only gating and 7-tab responsive/no-overflow/a11y DOM checks. Methods & Retrieval and Models & Indices tabs were visually verified for the first time on final code (49 methods, FAISS available, tenant index status, search, no overflow at 1440/768/390).
- **Ops:** all 5 tabs verified; kill-switch engage/release, audit filter/Details/JSON export, OpenLineage export, signed evidence verification, tenant creation and Models & Indices updates verified in cloud browser.
- **Science:** pre-run final-test reservation/finalization and verifier links implemented and tested; frozen 2026-12-24 final artifacts remain legacy post-run entries with disclosed drift (runner files, `csbench/lock.py`, `recommendation.py`, `recsys_ranker.py`). Old handoff/acceptance artifact paths remain retained. Frozen ItemKNN weighting, objective-weight conflict, single-seed upgrade validation and real-data scope limits remain unchanged.
- **Still open:** shared DB/RLS/HA, external identity/KMS/SIEM, deployment tools/cloud, fixed-hardware SLO/load, committed Playwright execution in CI, axe/WCAG/screen-reader and pen-test review, real-data full-pipeline readiness, blocked datasets.

## Advanced upgrade update (2026-12-24)

- **Closed or improved in this pass:** modular retrieval artifact and pluggable exact/FAISS backends; engine retrieval-index sources (item-item, session, time-aware popularity); configurable repetition policies (the default pipeline's view-history repetition is fixed in validation when `suppress_consumed` is selected); corrected cosine ItemKNN; unified 49-entry method registry with truthful statuses (profile fields populated by family; autoresearch gate marked experimental/research-script-only); tenant retrieval-index registration and snapshot persistence with configured-status tests; API and Ops endpoints; Studio/Ops inspection tabs (builds pass; visually verified on final code in the release-candidate pass); measured validation evidence for retrieval, LambdaMART ranking, sequential baselines, OPE agreement with Open Bandit Pipeline (runtime functions plus DRos) and CPU serving latency; synthetic PIT feature-read microbenchmark; 10 new reports; 8 platform tests; RRF duplicate-id dedupe.
- **Not closed:** production-readiness gates from the sections above remain open (shared PostgreSQL/RLS/HA, SSO/RBAC, key rotation/KMS/WORM audit, remote CI/containers/fixed-hardware SLO, independent security/accessibility review, third-party rerun). New model results are validation-only with one seed; new methods were not run on the protected final test; feature lookup latency was measured only as a synthetic in-process microbenchmark, not under HTTP load, concurrency or an external store; no new Amazon/Last.fm/Criteo validation runs were made; multi-objective and bandit changes were not newly measured; sequence-length/new-session sensitivity and per-constraint slate tradeoffs were not measured.
- **Remaining limitations:** LightGCN on MovieLens not run (CPU); TorchRec/Merlin/Qdrant/Vespa/Feast/EconML/CausalML assessed only; no GPU; UI tabs are visually verified on final code in the release-candidate pass (section above); code-hash drift disclosed for `recommendation.py` (16 frozen manifests), `recsys_ranker.py` (two Open Bandit manifests), the seven runner files and `csbench/lock.py` (58 entries total) in frozen artifacts; external-project assessment is a snapshot, not an exhaustive source/license/CVE audit.
