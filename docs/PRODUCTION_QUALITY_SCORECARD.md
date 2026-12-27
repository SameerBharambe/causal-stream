# CausalStream Production Quality Scorecard — 2026-12-25 Uplift

Branch: `v1.0-rc1-source`. Baseline: `d32709d` (tag
`baseline-pre-uplift-20261225`). Scope: the local release candidate after the
2026-12-25 uplift. **This scorecard is not a production approval and does not
certify WCAG, security or performance.** **Scoring disclosure:** the 23 dimension
scores and the mean below are a provisional self-assessment by the implementation
owner, not an independent score. The required independent-agent audit (2026-12-25)
scored the uplift SPEC 5/10, DESIGN 5/10, CORRECTNESS 6/10 and QUALITY 6/10 and
found defects that were then fixed (see `DEFECT_REGISTER_20261225.md` §3). No
independent human or external scoring has been done. The scores are informational
only and are not used for approval. Production approval depends on the critical
gates in section 2, which are **not** met and are never averaged away.

## 1. Scoring rubric

| Band | Meaning |
| ---: | :--- |
| 90–100 | Independently verified production capability; external validation, penetration test or certified accessibility evidence present where applicable. |
| 80–89 | Complete and well verified locally, with only minor documented gaps and no known blocker for the dimension. |
| 65–79 | Implemented and locally verified with material limitations or missing external validation. |
| 50–64 | Implemented but weak, incomplete or unverified in an important production aspect; a blocker exists. |
| 0–49 | Missing, broken, or evidence contradicts the claim. |

Rules applied:

- A dimension with missing evidence cannot score above 79.
- A critical production blocker caps the relevant dimension at 64 and caps
  production approval at **NO**, regardless of other scores.
- No score is based on headcount, document count or unverified assertions;
  each score points to run evidence.
- “Baseline” is the same rubric applied to `d32709d` before this uplift.
- “Target” is the exit criterion for production approval, not a guarantee.

## 2. Critical production gates

All gates must pass before production approval. **Overall: FAIL (0 / 9 gates fully passed).**

| Gate | Requirement | Status | Evidence and blocking gap |
| :--- | :--- | :--- | :--- |
| G1 Security | No open critical/high product findings; independent penetration test and threat-model review; hardened identity/KMS/SIEM. | **FAIL** | Default production deps 0 advisories; deployment defaults fixed (TLS required, ECS Exec off, least-privilege secrets). Still open: independent pen test, Vite dev advisories, optional `lightgbm` CVE, no SSO/SAML/SCIM/KMS/SIEM/WORM, no Docker image scan. |
| G2 Tenant isolation | Proven at database and API layers under a shared multi-process runtime. | **FAIL** | API isolation tests pass; PostgreSQL RLS proven on real PostgreSQL 16.2 including restricted login role, forced RLS and opt-in tenant binding on `TenantScopedStore`. Shared multi-process runtime is not supported; the RLS helper is not wired into API handlers and the snapshot store has no per-tenant RLS mapping. |
| G3 Persistence and recovery | Conflict-safe multi-writer store, backup/restore, failover exercised. | **FAIL** | PostgreSQL store, migrations (pending versions auto-applied), row-lock revision guard and logical backup/restore round-trip tested. Single snapshot is single-writer; no HA/failover/pooler; not wired into deploy artifacts. |
| G4 Performance and SLO | Fixed-hardware load/stress/soak meets defined SLOs. | **FAIL** | k6 baseline exists with zero HTTP failures, but preview P95 was 533–692 ms at 5–10 VUs against a pre-set 500 ms threshold and stress P99 reached 15 s on a shared 4-vCPU host. No fixed-hardware certification. |
| G5 Deployment reproducibility | Clean-environment image build/scan, apply/rollback, shared state, TLS by default. | **FAIL** | Terraform/Helm validate and render; TLS mandatory in Terraform; container build/image scan not run (no Docker); no cloud or Kubernetes apply; multi-process state missing. |
| G6 Observability operations | Collector deployment, alert routing, SLO dashboards and on-call evidence. | **FAIL** | Structured logs, request IDs, W3C trace context, tested OTLP/JSON bridge with shutdown flush and `/readyz` exist. No deployed collector, alert routing, SIEM export or SLO dashboard evidence. |
| G7 Accessibility | Independent review with manual screen reader, keyboard, 200% zoom and cross-browser evidence. | **FAIL** | Chromium and Firefox axe each: 114 runs, 0 violation runs, 0 failed checks, 0 overflow, 0 page errors (77 runs/13,015 Chromium and 77 runs/12,545 Firefox `color-contrast` incomplete nodes remain for manual review). WebKit blocked (no EGL/WPE display); no manual screen-reader audit; no WCAG certification. |
| G8 Scientific validity for production | Real-data final test with protocol lock, strong baselines and causal-policy evidence. | **FAIL** | Protocols v1/v2, manifests, immutable ledger and independent verifier pass; OPE formulas agree with OBP to 2.2e-16 on a fixed fixture; real-data artifacts include positive and negative results. Canonical final tests are synthetic; full pipeline underperforms strong real-data baselines; single final-test use per protocol. |
| G9 Independent review | Independent audit of this uplift with findings resolved. | **FAIL** | Independent-agent audit ran on 2026-12-25 (SPEC 5, DESIGN 5, CORRECTNESS 6, QUALITY 6); its actionable defects were fixed and regression-tested in `7bcc400`. External human security/operational review and penetration test remain absent. |

## 3. Dimension scores

Informational unweighted mean: **68.1 / 100 — not used for approval**. Minimum dimension:
**52 (Performance)**. Production approval: **NO**.

| # | Dimension | Baseline | Current | Target | Critical caveat |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 1 | Product functionality | 72 | 72 | 90 | All Studio/Ops workflows verified on one host; multi-process Ops→Customer governance absent. |
| 2 | Backend correctness | 74 | 76 | 90 | 480 tests pass with 89.06% branch coverage; post-audit fixes verified; multi-writer conflicts unresolved. |
| 3 | Recommendation quality | 48 | 48 | 80 | Full pipeline underperforms baselines on real datasets; canonical wins are synthetic and modest. |
| 4 | Retrieval quality | 66 | 66 | 85 | FAISS/exact adapters tested; FAISS showed no gain over vectorised exact search; real-data full retrieval lags ItemKNN. |
| 5 | Ranking quality | 58 | 58 | 85 | Multiple rankers exist; full pipeline does not beat strong real-data baselines. |
| 6 | Personalization | 57 | 57 | 85 | Session/profile/decay implemented; cold start and two-tower are weak on real data. |
| 7 | Causal correctness | 74 | 78 | 90 | Six estimators match OBP on a fixture and OBD validation; real propensity overlap and slate OPE remain limited. |
| 8 | Statistical reproducibility | 78 | 78 | 90 | Frozen protocols, manifest hash, ledger and independent verifier pass; canonical final data synthetic; seed pooling residual. |
| 9 | Dataset breadth | 70 | 70 | 85 | Six real datasets + Criteo shard + cross-category; MIND/Yelp blocked by license/terms, full Criteo infeasible. |
| 10 | API quality | 78 | 80 | 90 | Versioned routes, OpenAPI, auth, errors and trace headers tested; no SDK, default docs exposure, process-local control state. |
| 11 | Frontend usability | 82 | 82 | 92 | All tabs real-data verified; Chromium+Firefox acceptance 17/17; design preserved. |
| 12 | Accessibility | 70 | 72 | 90 | Axe zero violations in Chromium and Firefox; incomplete contrast nodes, no manual screen-reader/zoom audit, WebKit blocked. |
| 13 | Security | 52 | 66 | 90 | Deployment fixes, SBOM, scans, threat model, default deps clean; open high/medium findings and missing identity/KMS/SIEM/pen test remain. |
| 14 | Tenant isolation | 66 | 72 | 92 | API tests plus real PostgreSQL RLS proof and opt-in tenant binding; helper not wired into API; no shared multi-process runtime. |
| 15 | Persistence | 50 | 62 | 90 | PostgreSQL store/RLS/backup and pending-migration auto-apply tested; single-writer snapshot, no HA/failover, not wired into deploy. |
| 16 | Performance | 50 | 52 | 85 | Load/stress measured; pre-set P95 threshold missed and stress latency high; shared-host contention. |
| 17 | Reliability | 55 | 56 | 88 | Restart recovery 5.2 s, DLQ/replay/rollback tested; no HA/failover/soak. |
| 18 | Observability | 66 | 72 | 88 | Trace bridge + 33 tests, shutdown flush, JSON logs, readiness; no collector/alerts/SLO dashboards deployed. |
| 19 | Deployment readiness | 56 | 62 | 88 | TLS mandatory, ECS Exec off, flow logs, Helm NetworkPolicy/PDB; no image build/scan, apply or shared state. |
| 20 | Documentation | 78 | 84 | 92 | New reference matrix, threat model, persistence, load, security, defect and scorecard docs; some historical snapshots remain. |
| 21 | Developer experience | 78 | 78 | 90 | Lock, lint, types, SAST, tests, CI six jobs, design checker; heavy suite and optional research env. |
| 22 | Integration quality | 62 | 66 | 88 | FAISS/OBP optional verified; OTel contract adapted; no third-party runtime models or large frameworks adopted. |
| 23 | Operational readiness | 60 | 60 | 88 | Runbooks, audit, DLQ, kill switch exist; no on-call/SLO/SIEM/DR exercise or multi-process Ops. |

## 4. Dimension evidence

Each entry gives baseline → current → target, measurement, automated gate, evidence,
remaining defects and blockers.

1. **Product functionality — 72 → 72 → 90.** Measurement: browser acceptance of 7 Studio
   and 5 Ops tabs and committed workflow checks. Gate: `npm run test:e2e` (Chromium/Firefox),
   pytest API/integration tests. Evidence: Firefox and Chromium acceptance 17/17
   (`docs/acceptance/production-uplift-20261225/browser/`), previous final pass, `pytest`
   480 passed. Remaining: Ops and Customer run as separate processes without shared state
   (DEP-04); no enterprise identity. Blocker: G2/G3.
2. **Backend correctness — 74 → 76 → 90.** Measurement: 480 passed, 1 skipped, 89.06%
   branch coverage in 88.71 s including real PostgreSQL tests; `7bcc400` fixed four
   actionable audit defects with regression tests. Gate: `pytest` with 85%
   coverage gate, Ruff, mypy, Bandit. Evidence: `pytest_coverage.log`, `mypy.log`,
   `bandit.log`. Remaining: single-writer state conflicts; multi-process consistency untested.
   Blocker: G2/G3.
3. **Recommendation quality — 48 → 48 → 80.** Measurement: frozen real-data artifacts
   (MovieLens 32M, Last.fm, KuaiRec v2, Amazon categories, OBD/Criteo) with paired
   bootstrap intervals. Gate: `research/benchmarks/verify_artifacts.py` exit 0. Evidence:
   `COMPETITIVE_BENCHMARK_REPORT.md`; canonical v2 synthetic artifacts. Remaining: full
   pipeline loses to strong baselines on real data; no new win this pass. Blocker: G8.
4. **Retrieval quality — 66 → 66 → 85.** Measurement: retrieval backend unit tests and
   10K benchmark. Gate: `tests/test_advanced_platform.py`, `benchmarks/run_bench.py`.
   Evidence: benchmark P50 5.06 ms / P99 9.97 ms, full-pool NDCG@10 0.9292 (synthetic);
   reference matrix records FAISS adapter status. Remaining: no real-data recall/coverage
   gain proven; FAISS no advantage at current scale. Blocker: none critical beyond G8.
5. **Ranking quality — 58 → 58 → 85.** Measurement: benchmark rankers and real-data
   comparison tables. Gate: pytest ranker/artifact tests, benchmark run. Evidence:
   benchmark DCN-MMoE NDCG@10 0.8342, 3-seed 0.8494 ± 0.0749; competitive report shows
   engine below ItemKNN on real data. Remaining: real-data ranking gap. Blocker: G8.
6. **Personalization — 57 → 57 → 85.** Measurement: profile/session/decay tests and
   real-data reports. Gate: pytest. Evidence: `SEQUENTIAL_RECOMMENDATION_REPORT.md`,
   `RECOMMENDATION_BENCHMARK_RECONCILIATION.md`. Remaining: weak cold-start and two-tower
   real-data results; objective-weight conflict across validation/test documented. Blocker: G8.
7. **Causal correctness — 74 → 78 → 90.** Measurement: exact formula fixture against
   Open Bandit Pipeline 0.4.1 and existing OBD validation. Gate: `tests/test_ope_fixture_reference.py`,
   `tests/test_slate_ope.py`. Evidence: IPS/SNIPS/DM/DR/DRos/Switch max absolute delta
   2.22e-16; `science/ope_reference_fixture.json`; support/ESS/overlap diagnostics and
   promotion gates tested. Remaining: no real-data causal superiority; OBD validation
   only; overlap diagnostics depend on logged propensities. Blocker: G8.
8. **Statistical reproducibility — 78 → 78 → 90.** Measurement: artifact verifier and
   canonical protocol tests. Gate: `verify_artifacts.py` exit 0 (11/11 artifacts, 60
   disclosed drift entries, 0 failures), protocol tests. Evidence: `verify_artifacts.log`;
   `CANONICAL_EVAL_V2_PROTOCOL.md`. Remaining: canonical final tests synthetic; pooled
   bootstrap ignores seed clustering; one consumed final test per protocol. Blocker: G8.
9. **Dataset breadth — 70 → 70 → 85.** Measurement: manifests/hashes and dataset registry.
   Gate: `verify_artifacts.py`, dataset contract tests. Evidence: `DATASET_COVERAGE_REPORT.md`;
   34 dataset hashes. Remaining: MIND requires license acceptance; Yelp HTTP 403/terms;
   full Criteo ~1 TB exceeds local storage. Blocker: external access.
10. **API quality — 78 → 80 → 90.** Measurement: API contract tests, OpenAPI, error codes,
    auth and trace headers. Gate: pytest API tests; e2e API calls. Evidence:
    `docs/API_REFERENCE.md`; traceparent present on `/v1/overview`; 33 tracing tests.
    Remaining: no client SDK; default `/docs`; process-local control state. Blocker: G5.
11. **Frontend usability — 82 → 82 → 92.** Measurement: browser acceptance across themes,
    viewports and both apps. Gate: `frontend/e2e/acceptance.mjs`, design checker. Evidence:
    Chromium/Firefox acceptance 17/17; previous design screenshots preserved. Remaining:
    duplicated tab/helper code; not manually reviewed by a human designer in this pass.
    Blocker: none critical.
12. **Accessibility — 70 → 72 → 90.** Measurement: axe-core 4.14.1 WCAG 2.0/2.1/2.2 A+AA
    and best-practice, themes × viewports × tabs, keyboard/reflow/reduced-motion checks.
    Gate: `frontend/e2e/accessibility.mjs` (exits non-zero on any violation). Evidence:
    Chromium 114 runs/0 any violations/77 runs 13,015 incomplete contrast nodes; Firefox
    114 runs/0/77 runs 12,545 incomplete nodes; zero failed checks/overflow/page errors.
    Remaining: incomplete contrast nodes need manual review; no screen reader/native
    200% zoom audit; WebKit blocked; axe is not WCAG certification. Blocker: G7.
13. **Security — 52 → 66 → 90.** Measurement: Trivy 0.77.0, gitleaks 8.30.1, pip-audit
    2.10.1, npm audit, threat model, config scans. Gate: Bandit, lock check, CI (scanner
    CI job open). Evidence: `SECURITY_ASSESSMENT_20261225.md`, `THREAT_MODEL.md`; default
    production deps 15 packages/0 vulns; app-scope lock scan 1 HIGH (`lightgbm`, optional);
    deployment findings fixed (TLS, ECS Exec, least privilege, headers, flow logs).
    Remaining: DEP-04/05/06/12/13/14/15; no KMS/SIEM/IdP/WORM; no independent pen test;
    no Docker image scan. Blocker: G1/G5.
14. **Tenant isolation — 66 → 72 → 92.** Measurement: API cross-tenant tests and real
    PostgreSQL RLS tests (SELECT/INSERT/UPDATE/DELETE, unset tenant, `row_security=off`,
    restricted login role). Gate: `tests/test_postgres_store.py` (embedded PG),
    `tests/test_security_isolation.py`. Evidence: 16 PostgreSQL tests pass in full suite;
    opt-in `tenant_id` binding rejects cross-tenant calls with `PermissionError`.
    Remaining: RLS covers `tenant_audit_events`, not the single global snapshot row; no
    shared multi-process runtime. Blocker: G2.
15. **Persistence — 50 → 62 → 90.** Measurement: SQLite durability tests, PostgreSQL
    16.2 integration, backup/restore round-trip, concurrency conflict test. Gate:
    `tests/test_postgres_store.py`, `tests/test_governance_durability.py`. Evidence:
    29 passed combined with embedded PostgreSQL in 26.34 s (16 PostgreSQL tests);
    `PRODUCTION_PERSISTENCE.md`. Remaining:
    single-writer snapshot, no HA/replica/failover/PITR/pooler/TLS-network test; not wired
    into deploy. Blocker: G3.
16. **Performance — 50 → 52 → 85.** Measurement: k6 v2.4.0 read/rank workload on 64-item
    synthetic catalog, one uvicorn per API, shared 4-vCPU host. Gate: k6 thresholds
    (pre-set; not relaxed). Evidence: smoke 44.1 req/s P95 23.65 ms; 5 VUs 26.1 req/s
    P95 599 ms; 10 VUs 44.3 req/s P95 534 ms; stress P99 15.1 s; zero HTTP failures/429s;
    preview P95 thresholds failed at 5/10 VUs. Remaining: optimization, fixed-hardware
    test, SLO definition. Blocker: G4.
17. **Reliability — 55 → 56 → 88.** Measurement: restart recovery, error-free load,
    circuit breakers, queue/DLQ tests. Gate: pytest durability/ingestion tests, k6
    error thresholds. Evidence: `/readyz` recovered 5.239 s after restart; first preview
    200 in 0.100 s; zero HTTP failures under stress; DLQ/replay tests. Remaining: no HA,
    failover, soak or DR exercise; degraded latency under stress. Blocker: G3/G4.
18. **Observability — 66 → 72 → 88.** Measurement: JSON access log contract, traceparent
    propagation, OTLP payload/failure-isolation tests. Gate: `tests/test_tracing.py`,
    `tests/test_observability.py` (45 tracing+observability tests pass). Evidence:
    `src/causal_stream/tracing.py`; 100% trace header presence in k6; 33 tracing tests;
    router shutdown flush and future-version `traceparent` flag regression tests pass.
    Remaining: no deployed collector, alert routing, SLO dashboards or SIEM export;
    OTLP export overhead unmeasured. Blocker: G6.
19. **Deployment readiness — 56 → 62 → 88.** Measurement: Terraform fmt/validate, Helm
    lint/template, Trivy config. Gate: CI validation jobs; new evidence logs. Evidence:
    `deployment/` and `security-post-fix/`; 0 Helm misconfigs; Terraform residual 2 CRITICAL
    (port-restricted 443 egress) + 1 expected public-ALB HIGH. Remaining: no image
    build/scan, apply, rollback drill or shared state. Blocker: G5.
20. **Documentation — 78 → 84 → 92.** Measurement: required topics present and cross-checked
    against evidence. Gate: manual review; no doc-generation CI. Evidence: new
    `OPEN_SOURCE_REFERENCE_INTEGRATION.md` (all 21 repos pinned), `THREAT_MODEL.md`,
    `PRODUCTION_PERSISTENCE.md`, `LOAD_AND_RELIABILITY_REPORT.md`,
    `SECURITY_ASSESSMENT_20261225.md`, this scorecard, defect register and completion
    report. Remaining: historical reports keep snapshots; perfect consistency not enforced.
21. **Developer experience — 78 → 78 → 90.** Measurement: one-command checks and CI
    definition. Gate: `uv lock --check`, Ruff, mypy, Bandit, pytest, benchmark, frontend
    builds, C++ jobs, Helm/Terraform validation. Evidence: all local checks exit 0 this
    pass; 77 s suite. Remaining: research optional env separate; heavy suite; no
    devcontainer. Blocker: none critical.
22. **Integration quality — 62 → 66 → 88.** Measurement: reference pinning, license review,
    adapter contract tests and cross-implementation comparison. Gate: pytest adapter
    tests, OPE fixture. Evidence: `research/references.lock.json` (21 pinned commits),
    `OPEN_SOURCE_REFERENCE_INTEGRATION.md`; FAISS adapter tested; OBP comparison run;
    OTel bridge adopted zero-dependency. Remaining: no third-party framework adopted
    (deliberate); upstream reference suites not run; several references deferred/rejected.
23. **Operational readiness — 60 → 60 → 88.** Measurement: runbooks, audit chain, kill
    switch, DLQ/replay, health endpoints and incident procedures. Gate: pytest
    governance/ingestion tests. Evidence: `OPERATIONS_RUNBOOK.md`, `INCIDENT_RESPONSE.md`,
    previous acceptance evidence, readiness endpoint. Remaining: no on-call/SLO/SIEM,
    no multi-process Ops governance, no DR exercise. Blocker: G4/G6.

## 5. Release classification

- **Classification:** **2 — Functional integrated product (release candidate)**.
- **Production approval:** **NO**. Critical gates G1–G9 fail or remain externally blocked.
- **What is strong:** frozen scientific protocols and ledger verification; causal estimator
  correctness against a reference implementation; API/backend test breadth; accessibility
  automation in two browsers; deployment defaults hardened this pass; honest documentation.
- **What must not be claimed:** production readiness, high availability, WCAG certification,
  independent penetration test, causal/competitive superiority on real data, or
  enterprise identity/KMS/SIEM support.
