# CausalStream Production Uplift — Completion Report (2026-12-25)

Everything in this report was run locally in the workspace. Nothing was pushed,
merged, published, deployed or billed. Prior reports and frozen evidence remain
historical; this report covers the uplift on top of `d32709d`.

## 1. Repository and commits

- **Branch:** `v1.0-rc1-source`.
- **Starting HEAD:** `d32709d5019de5ed47a1bfd3d1939e753ee4a95a`
  ("Fix lock-check command in documentation").
- **Recovery point:** annotated tag `baseline-pre-uplift-20261225` and local branch
  `recovery/pre-uplift-d32709d` at `d32709d`. No existing commit was rewritten.
- **Commits in this uplift:**
  - `c6c00bb` — Document pinned open-source reference integration decisions.
  - `44c7b5e` — Add PostgreSQL control-plane store with forced row-level security.
  - `2996ac6` — Add W3C trace context, OTLP export bridge and k6 load baseline.
  - `7666bc4` — Harden deployment defaults and document security assessment.
  - `572b922` — Add OPE reference fixture and cross-browser suite selection.
  - `d56e510` — Record uplift scorecard, defect register and completion evidence.
  - `7bcc400` — Fix defects found by the independent uplift audit (code and tests).
  - Final documentation/evidence commit follows `7bcc400`; `git log -1` reports the
    final HEAD at handoff.
- **Preserved:** `f3eb27d`, `f7a0ba7`, `d32709d` and all ancestors; frozen v1 and v2
  canonical artifacts, ledgers, manifests, historical reports and screenshots.
  `benchmarks/run_canonical_eval.py` and `benchmarks/results/canonical_eval_*.json`
  were not edited.

## 2. Actual changes

### 2.1 Persistence (PostgreSQL + row-level security)

- New `src/causal_stream/postgres_store.py`:
  - `PostgresControlPlaneStore` implements the same `load`/`save`/`close` contract as
    the SQLite store. `save` locks the snapshot row (`SELECT ... FOR UPDATE`), checks
    the optimistic revision, verifies schema/checksum, and writes in one transaction.
    It raises `PersistenceConflict` (HTTP 409 through `StateError`) on stale revisions,
    and `PersistenceCorruption` on tampered/invalid rows. `auto_migrate=True` consults
    `schema_migrations` and applies pending migrations (not only when the snapshot
    table is absent). DSNs are redacted in `.path`; URL userinfo, password-like query
    keys (`password`, `passwd`, `pwd`, `sslpassword`) and keyword passwords are masked.
  - `TenantScopedStore` reads/writes `tenant_audit_events` with transaction-local
    `app.tenant_id`; parameterized SQL and identifier/length validation. Constructing
    it with `tenant_id=<authenticated tenant>` binds the instance and raises
    `PermissionError` for any other tenant before SQL runs. An unbound instance is an
    administrative helper and the helper is not wired into API handlers.
- `persistence.py`: shared `decode_snapshot_row`, `is_postgres_target`, and
  `open_control_plane_store`; SQLite behavior, messages and schema unchanged.
- `state.py`: store selection by file path vs `postgresql://` DSN; additive
  `backend` field in persistence status; Postgres note in audit source. Existing
  SQLite behavior and APIs unchanged.
- `deploy/postgres/migrations/0001_control_plane.sql`,
  `0002_tenant_rls.sql`: idempotent schema; `causalstream_app` NOLOGIN role with no
  superuser/createdb/createrole/inherit/bypassrls; `ENABLE` + `FORCE ROW LEVEL
  SECURITY`; `tenant_isolation` policy; least-privilege grants. Embedded copies in
  code are asserted byte-identical by a test.
- `pyproject.toml`: optional extra `postgres = ["psycopg[binary]>=3.2"]`.
- **Not done:** wiring the store into Helm/Terraform/Ops UI, conflict-safe multi-writer
  merging, RLS for the existing global snapshot or SQLite ingestion/feature stores,
  HA/failover/pooler/TLS-network tests.

### 2.2 Observability and load

- New zero-dependency `src/causal_stream/tracing.py`: W3C `traceparent`/`tracestate`
  parse/format/validation, random trace/span IDs, sampling flags, bounded background
  OTLP/HTTP JSON exporter (stdlib `urllib`, timeout, queue overflow counter, exporter
  errors isolated), and a `span(...)` child context manager. Credentialed or malformed
  endpoints are rejected. Spans carry only method, route template, scheme, status,
  request ID and error type.
- `observability.py`: request middleware creates one SERVER span per request, continues
  or restarts traces, echoes `traceparent`/`tracestate`, and adds trace fields to JSON
  access logs. Future-version `traceparent` values keep only the sampled flag bit, so
  unknown flags cannot break response formatting. A router shutdown handler flushes
  queued spans and stops the exporter worker. `CAUSALSTREAM_TRACING=0` disables it;
  existing `X-Request-ID`, access log and security-header behavior is preserved.
- `api.py`: INTERNAL child spans for `/v1/recommendations/preview` and `/v1/rank`.
- `deploy/load/`: seeded local target, k6 workload (`k6_read_path.js`), and README.
- **Not done:** deployed collector, alert routing, SLO dashboards, OTLP export
  overhead measurement under load.

### 2.3 Causal reference verification

- New `research/benchmarks/run_ope_fixture_reference.py` and
  `tests/test_ope_fixture_reference.py`. Deterministic 400-row, 5-action fixture with
  exact propensities; compares CausalStream IPS, SNIPS, DM, DR, DRos (`lambda=10`) and
  Switch-DR (`tau=10`) against Open Bandit Pipeline 0.4.1. All six agree with maximum
  absolute delta **2.22e-16**. The script also writes the observed values, diagnostics
  and warnings. OBP remains optional and is never imported by runtime code.
- No runtime estimator logic was changed this pass.

### 2.4 Deployment and security hardening

- Terraform (`deploy/terraform/`):
  - `certificate_arn` is now required and validated as an ACM ARN; plain-HTTP forward
    listeners removed; port 80 only redirects to HTTPS; outputs always `https://`.
  - `enable_ecs_exec` defaults to `false` and gates both services.
  - `CAUSALSTREAM_API_KEYS` (and tenant bootstrap JSON) removed from the Ops task.
  - Fargate platform pinned to `1.4.0`; containers use `readonlyRootFilesystem=true`.
  - ALBs set `drop_invalid_header_fields=true`; target-group health check uses `/readyz`.
  - Added VPC Flow Logs, optional KMS key for log groups, optional ALB access-log
    bucket, `map_public_ip_on_launch=false`, descriptions on all rules, ALB egress to
    its own targets only, and task egress limited to DNS, TCP 443 and PostgreSQL/Redis
    ports in `service_egress_cidrs`.
  - Updated README/example/outputs. Not applied to AWS.
- Helm (`deploy/helm/causalstream/`):
  - Readiness probe `/readyz`; explicit `metadata.namespace` on all resources;
    `automountServiceAccountToken: false`.
  - New per-component NetworkPolicy (ingress from configured ingress namespaces plus
    same namespace; DNS, TCP 443, optional data-store CIDRs) and PodDisruptionBudget
    rendered when replicas > 1.
  - README documents hardening defaults and the single-replica state limitation.
    Chart does **not** wire PostgreSQL; replicas remain 1.
- Dockerfile unchanged; no Docker engine was available for build/scan.

### 2.5 Dependency and Python support changes

- **Added:** `psycopg[binary]>=3.2` (optional `postgres` extra only); security floors
  `filelock>=4.6.1`, `transformers>=5.27.1` in the optional `full` extra.
- **Removed:** no runtime dependency. `requires-python` raised from `>=3.10` to
  `>=3.11` (Python 3.10 is end-of-life); `uv.lock` regenerated (130 packages, removing
  duplicate Python 3.10 resolutions; `uv lock --check` passes). Ruff lint target stays
  `py310` so frozen benchmark scripts need no syntax-only edits; mypy targets 3.11.
- **Test-only, not in lock:** `pgserver 0.1.4` (embedded PostgreSQL 16.2) was installed
  ad hoc in `.venv` for local real-server tests; `obp 0.4.1`, `faiss-cpu 1.16.1`,
  `lightgbm 4.7.0`, `scikit-learn`, `scipy` remain optional research tools.

### 2.6 Browser suites

- `frontend/e2e/acceptance.mjs` and `accessibility.mjs` accept
  `PW_BROWSER=chromium|firefox|webkit` (default Chromium); selectors/flows unchanged.
- Chromium and Firefox acceptance each passed **17/17** checks on a fresh demo stack.
- Chromium and Firefox axe matrices each ran **114 runs** with **0 any-violation runs,
  0 severe, 0 failed checks, 0 overflow, 0 page errors**. Incomplete `color-contrast`
  nodes (manual review needed): Chromium 77 runs/13,015 nodes; Firefox 77 runs/12,545
  nodes. Axe is not WCAG certification.
- WebKit (`webkit-2413`) was downloaded but could not create an EGL display
  (`Could not create EGL display: no supported platform available`) even after runtime
  libraries were supplied. WebKit is **not verified**.

## 3. Reference repositories studied

All 21 requested repositories were shallow/blobless cloned to `/tmp/causalstream-references`
(not committed, not vendored), pinned by full commit SHA in
`research/references.lock.json`, and inspected for README, license, packaging, key
source/architecture and tests. Details: `docs/OPEN_SOURCE_REFERENCE_INTEGRATION.md`.

| Decision | Repositories |
| :--- | :--- |
| Adopt (tooling only; no source copied) | Trivy, Playwright, axe-core |
| Adapt | FAISS (optional adapter), zr-obp/OOBP (optional reference comparison), OpenTelemetry Collector (OTLP contract), OpenTelemetry Python (trace semantics) |
| Benchmark only | RecBole, Microsoft Recommenders, EconML, k6 |
| Defer | TorchRec, NVIDIA Merlin, Merlin Models, CausalML, Vowpal Wabbit, Evidently, OpenFeature spec (design reference only; no adapter built) |
| Reject | Vespa, Qdrant, Feast |

**Actually integrated or used in this uplift:** FAISS adapter re-verified (pre-existing,
optional); OBP 0.4.1 used as optional reference for the fixture comparison; Trivy,
gitleaks, pip-audit, npm audit, Helm, Terraform, actionlint, k6 and Playwright/axe
used as external tools only. The tracing bridge follows W3C/OTLP semantics but does not
depend on the OpenTelemetry SDK or Collector. No large recommendation/causal framework,
GPU stack or vector database was added; OpenFeature SDK integration was not added.

Notable reference findings: k6 is AGPL-3.0 and axe-core is MPL-2.0 (kept as external/dev
tools, no source copied); Trivy OSV advisories fixed in ≥0.71.1/0.72.0 (used 0.77.0);
Feast has six OSV records including UDF deserialization RCEs; OpenTelemetry API
advisories fixed in 1.45.1/1.45.2 (dev env 1.46.2); Playwright browser-download TLS
advisory fixed in 1.55.1 (project ^1.66.1); `recsys-examples` license text is ambiguous;
`autoresearch` has no LICENSE file despite README MIT statement; upstream reference test
suites were not run (missing toolchains/GPU/heavy stacks).

## 4. Verification evidence

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Full pytest + coverage (incl. real PostgreSQL via embedded PG 16.2, tracing, OPE fixture) | **480 passed, 1 skipped, 1 warning, 89.06% branch coverage, 88.71 s**; exit 0 | `acceptance/production-uplift-20261225/pytest_coverage.log` |
| PostgreSQL tests (real server) | 16 tests pass; combined with 13 SQLite governance/durability tests: **29 passed in 26.34 s**; embedded PostgreSQL 16.2 / pgserver 0.1.4 / psycopg 3.3.11 | `tests/test_postgres_store.py`; `docs/PRODUCTION_PERSISTENCE.md` |
| Tracing + observability tests | 33 tracing tests; **45 tracing+observability tests pass in 1.53 s** | `tests/test_tracing.py` |
| OPE reference fixture | All six estimators agree; max abs delta 2.22e-16 | `science/ope_reference_fixture.json` |
| `benchmarks/run_bench.py` | exit 0 | `acceptance/production-uplift-20261225/benchmark.log` |
| Artifact verifier | exit 0, `failures: []`, 60 disclosed drift entries | `acceptance/production-uplift-20261225/verify_artifacts.log` |
| Ruff check / format | exit 0; 67 files checked, all formatted | `ruff_check.log`, `ruff_format.log` |
| mypy | Success, 29 source files | `mypy.log` |
| Bandit (`-ll`) | exit 0; 0 medium/high | `bandit.log` |
| `uv lock --check` | exit 0 (130 packages) | `uv_lock_check.log` |
| Frontend typecheck + build | Studio and Ops both exit 0 | `/tmp` logs; browser evidence |
| Browser acceptance | Chromium 17/17, Firefox 17/17 | `browser/*_acceptance.log` |
| Axe accessibility | Chromium 114 runs/0 violations; Firefox 114 runs/0 violations | `browser/*-a11y/axe_report.json`, `axe_summary.txt` |
| Helm | `helm lint` exit 0; default, TLS and replicas=2 templates exit 0; 0 misconfig findings | `deployment/helm-*`, `security-post-fix/trivy-config-deploy-helm-causalstream.json` |
| Terraform | `fmt -check` exit 0; `validate` exit 0; Trivy config: 2 CRITICAL (port-restricted 443 egress), 1 HIGH (expected public customer ALB), 0 other | `deployment/terraform-fmt-validate.log`, `security-post-fix/trivy-config-deploy-terraform.json` |
| k6 load | Smoke/steady/stress runs complete, zero HTTP/business/429 errors; pre-set preview P95 thresholds missed at 5–10 VUs | `docs/LOAD_AND_RELIABILITY_REPORT.md`, `load/` |
| Security scans | Default prod deps 0 vulns; Trivy app-scope lock scan: 1 HIGH (`lightgbm`, optional extras only), down from 46 lock entries; extras pip-audit: same single CVE; Helm config 0; secrets targeted scan 0 | `docs/SECURITY_ASSESSMENT_20261225.md`, `security/`, `security-post-fix/` |
| Container build/scan | **Not run** — Docker unavailable | — |

## 5. Benchmarks reproduced and performance

Core benchmark (`benchmarks/run_bench.py`, synthetic, exit 0):

- PIT vs leaky join RMSE: **2.6664 vs 8.5424**.
- Walk-forward forecast: state-space RMSE 2.4215 (MAPE 0.0141); TS foundation model
  RMSE 2.5667 (MAPE 0.0159); 7 folds.
- Split conformal (90%): q_hat 3.6618, empirical coverage 0.93.
- Causal DML: ATE 2.1152 (true 2.2); placebo -0.1231; RCC 2.1002; refuted OK; AUUC 1.8649.
- Two-stage retrieval 10K: P50 **5.06 ms**, P99 **9.97 ms**, full-pool NDCG@10 0.9292,
  DR-OPE 0.7388. (The prior run measured 5.01 ms / 10.31 ms; timings vary slightly
  between runs.)
- Zipfian OPE (30 runs): raw IPS std 0.2123 vs DR std 0.1039.
- PyTorch DCN-MMoE ranker: NDCG@10 0.8342 (3-seed 0.8494 ± 0.0749; cosine 0.5276);
  ECE 0.3645 → 0.1279 (mean 0.1044); AUUC 0.769.

OPE reference fixture (200-row comparison in the reference report used 200 rows; the
committed reproducible script uses 400 rows): IPS 0.57856872, SNIPS 0.58441855, DM
0.59237636, DR 0.59738440, DRos 0.59601107, Switch-DR 0.59738440; every value matched
Open Bandit Pipeline 0.4.1 (max delta 2.22e-16). This is formula agreement, not a
quality result.

Load baseline (`deploy/load/k6_read_path.js`, k6 v2.4.0, 64-item synthetic catalog,
single-host, shared 4-vCPU VM with contention, plain loopback HTTP):

| Scenario | Requests | Throughput | P50 | P95 | P99 | HTTP/business errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke, 1 VU | 133 | 44.1 req/s | 10.39 ms | 23.65 ms | 34.43 ms | 0 / 0 |
| Steady, 5 VUs 30 s | 796 | 26.1 req/s | 66.16 ms | 599.26 ms | 772.39 ms | 0 / 0 |
| Steady, 10 VUs 30 s | 1,343 | 44.3 req/s | 120.45 ms | 533.61 ms | 756.07 ms | 0 / 0 |
| Stress, ramp to 50 VUs | 361 | 7.2 req/s over 50 s (incl. ramp-down) | 1,038.31 ms | 4,318.77 ms | 15,120.25 ms | 0 / 0 |

- Preview P95 was 692 ms (5 VUs) and 642 ms (10 VUs), so the pre-set 500 ms threshold
  failed; stress crossed preview/rank thresholds. Thresholds were not relaxed.
- Restart check: down probe failed in 0.274 s; `/readyz` recovered 5.239 s after restart;
  first preview returned 200 with 10 items in 0.100 s.
- CPU: steady-5 34.43 CPU-s over 30 s (≈1.15 cores), RSS ≈123 MB; stress 66.65 CPU-s
  over 49 s (≈1.36 cores), RSS rose to ≈256 MB (single short run; not a leak claim).
- Trace header presence 1.00 in every run; 0 access-log lines dropped.
- **No performance improvement is claimed.** This pass establishes a measured baseline
  and shows that latency thresholds are not met under the tested load.

## 6. Security findings

Full detail and evidence: `docs/SECURITY_ASSESSMENT_20261225.md`,
`docs/THREAT_MODEL.md` and `docs/DEFECT_REGISTER_20261225.md`.

- **Fixed after the independent audit (`7bcc400`):** future-version `traceparent` flags
  no longer cause HTTP 500; `redact_dsn` masks `sslpassword` and other query secrets;
  `TenantScopedStore` can bind the authenticated tenant; pending migrations are
  auto-applied; Ops `uptime_note` matches the active backend; tracer shutdown flushes
  queued spans. The security findings table now marks fixed items as FIXED and the
  OpenFeature decision is `Defer`.
- **Fixed and re-verified:** Terraform mandatory TLS (no HTTP forwards), ECS Exec
  disabled by default, tenant keys removed from Ops task, ALB invalid-header dropping,
  Python 3.10 lock advisories removed (Python ≥3.11 + optional floors), Helm readiness/
  namespace/token/NetworkPolicy/PDB hardening (static validation).
- **Partial:** Flow Logs/KMS option/ALB logs/egress narrowing (TCP 443 to `0.0.0.0/0`
  remains and is flagged twice by Trivy); Fargate pinned/read-only root (not deployed);
  PostgreSQL store + RLS (single-writer, not wired into Ops/customer deployments);
  tracing bridge (no collector/alerts); cross-browser accessibility (WebKit blocked, no
  manual screen-reader review).
- **Open:** shared multi-process Ops↔Customer state; `lightgbm 4.7.0` CVE-2026-92786 in
  optional `full` extra with no fixed version; Vite 5.4.21/esbuild dev-server advisories;
  Dockerfile `HEALTHCHECK`; default `/docs` exposure; API key lifecycle not wired;
  scanner CI job; no SSO/SAML/SCIM/KMS/SIEM/WORM; no independent penetration test;
  no Docker image build/scan.
- Secrets: gitleaks raw scan reported 67 `generic-api-key` hits, manually triaged as
  dummy test/demo/audit/protocol values; targeted config returns 0; no other rule hit.
  Untracked ignored reference copy with 115 lock findings is outside the product.
- SBOMs generated: CycloneDX 1.7 (342 components) and SPDX JSON (343 packages).

## 7. Quality scorecard summary

`docs/PRODUCTION_QUALITY_SCORECARD.md` applies an explicit rubric to all 23 required
dimensions with baseline, current score, target, method, gate, evidence, remaining
defects and blockers.

- **Scoring disclosure:** the 23 dimension scores and mean are a provisional
  self-assessment by the implementation owner, not an independent score. The
  independent-agent audit scored SPEC 5/10, DESIGN 5/10, CORRECTNESS 6/10 and
  QUALITY 6/10; no independent human/external scoring exists.
- Informational unweighted mean: **68.1 / 100 — not used for approval.**
- Lowest dimension: **Performance 52**; other capped dimensions: Security 66,
  Persistence 62, Deployment 62, Reliability 56, Accessibility 72, Recommendation 48.
- **Critical gates: 0 / 9 fully passed.** All production gates (security, multi-process
  tenant isolation, conflict-safe persistence/recovery, fixed-hardware SLO, reproducible
  deployment, operational observability, independent accessibility, production
  scientific validity, external independent review) fail or remain externally blocked.
- **Release classification: 2 — Functional integrated product (release candidate).
  Production approval: NO.**

### 7.1 Independent audit follow-up (2026-12-25)

The one required independent-agent audit reviewed `d32709d..d56e510` and scored
**SPEC 5/10, DESIGN 5/10, CORRECTNESS 6/10, QUALITY 6/10**. It confirmed the
PostgreSQL/tracing foundations and found actionable defects; each was fixed in
`7bcc400` and re-verified (details and evidence: `docs/DEFECT_REGISTER_20261225.md` §3):

- A valid future-version `traceparent` with unknown flag bits returned HTTP 500 →
  only the sampled bit is kept on parse; parse and middleware regression tests added.
- `redact_dsn` leaked `sslpassword` and other query secrets → password-like query
  keys and keyword `sslpassword` are masked; URL redaction no longer drops following
  parameters; tests added.
- `TenantScopedStore` was not bound to a tenant → `tenant_id=...` binds it and other
  tenants raise `PermissionError` before SQL; tests added. The helper is still not
  wired into API handlers.
- `auto_migrate=True` skipped pending `0002` when `0001` existed → pending versions
  are applied from `schema_migrations`; test added.
- Ops `uptime_note` said "SQLite durable control plane" under PostgreSQL → the note
  reflects the selected backend; test added.
- `Tracer.shutdown()` was not wired to app shutdown → a router shutdown handler
  flushes queued spans and stops the worker; regression test added.
- Six fixed findings still read OPEN in the security assessment main table → statuses
  updated with a pointer to §9.
- OpenFeature spec was marked Adapt with no integration → decision changed to Defer
  in the lock file, reference matrix and this report.

The audit's highest-value recommendation — wiring tenant-bound PostgreSQL into a
conflict-safe multi-writer runtime and into Helm/Terraform — remains open production
work (DEP-04, SEC-NEW-04). Design notes not changed: `tracing.py` is one large module,
migration SQL is embedded in Python as well as shipped as files (parity-tested), and
raw scan evidence is large. No second audit was run.

## 8. Failed, negative or inconclusive experiments and limits

- Real-data full pipeline does not beat strong baselines (e.g. ItemKNN/BPR on Last.fm,
  MovieLens); preserved as negative evidence. No new real-data run was done this pass.
- FAISS ANN showed no advantage over vectorised exact NumPy on the prior MovieLens matrix
  and was not re-benchmarked; exact NumPy remains the default.
- k6 thresholds failed for preview/rank latency at 5–10 VUs and under stress; host was
  shared with parallel workstreams, so this is a contended-VM indication, not a capacity
  curve or fixed-hardware benchmark.
- OTLP export overhead and behavior against a real collector were not measured; only
  payload structure and failure isolation are test-verified.
- PostgreSQL RLS covers `tenant_audit_events`, not the single global snapshot row; the
  snapshot store rejects concurrent stale writers but does not merge them.
- WebKit could not launch pages in this sandbox; no Firefox dark-theme screenshot review
  or manual screen-reader/native zoom test.
- MIND (license acceptance), Yelp (HTTP 403/terms) and full Criteo (~1 TB) remain
  blocked; M5 canonical final tests remain synthetic with one consumed final key.
- Docker build/image scan, Terraform plan/apply, Kubernetes apply, independent
  penetration test, fixed-hardware SLO and external review were not performed.
- A first Firefox acceptance attempt failed because Vite proxies pointed at 8000/8001;
  after setting the 8100/8101 proxy targets, the committed suite passed 17/17.
- The committed OPE fixture script had authoring errors during development (action
  indexing and OBP argument order); those were fixed before the evidence run. The
  product estimator code was not changed.

## 9. Remaining production blockers

1. Conflict-safe multi-writer/shared control-plane state and a working multi-process
   Ops↔Customer deployment (current state is one process or one writer).
2. Enterprise identity (SSO/SAML/OIDC/SCIM), API-key expiry/rotation wiring, external
   KMS, WORM audit anchoring and SIEM export.
3. Fixed-hardware load/stress/soak SLO certification and performance optimization
   (preview P95 exceeded the 500 ms target at 5–10 VUs).
4. Reproducible container image build, image vulnerability scan/SBOM attestation, and
   an actual clean-environment deployment/rollback test with TLS and shared state.
5. Operational collector/alert routing/SLO dashboards and DR/failover exercise.
6. Independent penetration test, external security/operational review and manual
   accessibility review (screen reader, native 200% zoom, WebKit/Safari).
7. Real-data scientific improvement proven under the immutable final-test protocol
   (canonical final evidence is synthetic).
8. Upstream or mitigation decision for `lightgbm` CVE-2026-92786 (optional extras) and
   Vite dev-server advisories; add scanners/SBOM to CI.

## 10. Exact commands

```bash
# Environment and locked checks
uv sync --frozen --extra dev --extra postgres
uv lock --check
uv run --frozen ruff check src tests benchmarks
uv run --frozen ruff format --check src tests benchmarks
uv run --frozen mypy src/causal_stream
uv run --frozen bandit -r src/ -ll

# Full tests (SQLite, optional Postgres tests skip without DSN)
uv run --frozen pytest -q --cov=causal_stream --cov-report=term-missing

# Full tests including real PostgreSQL (embedded test-only server)
uv pip install pgserver   # test-only, not in uv.lock
CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q --cov=causal_stream --cov-report=term-missing
# or: CAUSALSTREAM_TEST_POSTGRES_DSN=postgresql://... uv run --no-sync pytest -q tests/test_postgres_store.py

# Benchmarks and frozen evidence verification
uv run python benchmarks/run_bench.py
uv run python research/benchmarks/run_ope_fixture_reference.py
uv run python research/benchmarks/verify_artifacts.py

# PostgreSQL migrations (owner role)
psql "$ADMIN_DSN" -v ON_ERROR_STOP=1 \
  -f deploy/postgres/migrations/0001_control_plane.sql \
  -f deploy/postgres/migrations/0002_tenant_rls.sql

# Tracing (opt-in OTLP/HTTP JSON export; default is no export)
CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 \
  uvicorn causal_stream.api:app --host 127.0.0.1 --port 8000

# Load test (k6 binary downloaded to /tmp, not committed)
uv run python deploy/load/local_target.py &
k6 run -e SCENARIO=smoke  deploy/load/k6_read_path.js
k6 run -e SCENARIO=steady -e VUS=10 -e DURATION=30s deploy/load/k6_read_path.js
k6 run -e SCENARIO=stress deploy/load/k6_read_path.js

# Browser acceptance (fresh demo stack for acceptance.mjs)
CAUSALSTREAM_DEMO_SEED_DLQ=1 uv run python research/_inspect/demo_stack.py &
cd frontend && npm run dev -- --host 127.0.0.1 --port 3001   # with VITE_API_PROXY_TARGET=http://127.0.0.1:8100
cd frontend-ops && npm run dev -- --host 127.0.0.1 --port 5274 # with VITE_OPS_PROXY_TARGET=http://127.0.0.1:8101
cd frontend && PW_BROWSER=chromium npm run test:e2e
cd frontend && PW_BROWSER=firefox  npm run test:e2e
cd frontend && PW_BROWSER=chromium A11Y_REPORT_DIR=../docs/acceptance/production-uplift-20261225/browser/chromium-a11y npm run test:a11y
cd frontend && PW_BROWSER=firefox  A11Y_REPORT_DIR=../docs/acceptance/production-uplift-20261225/browser/firefox-a11y  npm run test:a11y

# Frontends and deployment validation
cd frontend && npm run typecheck && npm run build && node scripts/design-check.mjs
cd frontend-ops && npm run typecheck && npm run build
helm lint deploy/helm/causalstream
helm template causalstream deploy/helm/causalstream --namespace causalstream
(cd deploy/terraform && terraform fmt -check -diff && terraform validate)

# Security scanners used this pass (binaries under /tmp, not committed)
trivy fs --config deploy/security/trivy.yaml .
gitleaks detect --config deploy/security/gitleaks.toml --source . --no-banner
pip-audit -r <(uv export --frozen --no-hashes --no-dev --no-emit-project)
```

## 11. Observed versus unverified

- **Observed locally:** all pytest results (480 passed, 1 skipped), post-audit
  targeted runs (52 passed; 29 PostgreSQL+governance; 45 tracing+observability),
  PostgreSQL RLS/concurrency/backup/migration/binding tests,
  OPE fixture agreement, benchmark, artifact verifier, lint/type/SAST/lock checks,
  frontend typecheck/build, Chromium and Firefox acceptance and axe runs, k6 load and
  restart runs, Helm/Terraform static validation, Trivy/gitleaks/pip-audit/npm audits
  and SBOM generation, OTLP payload/failure-isolation tests.
- **Not verified:** WebKit rendering, manual screen-reader/zoom/Safari accessibility,
  Docker build or image scan, Terraform plan/apply, Kubernetes/AWS runtime behavior of
  the hardened manifests, real external PostgreSQL network/TLS/HA behavior, real OTLP
  collector behavior and overhead, fixed-hardware performance/SLO, external penetration
  test and real-data competitive improvement. Production approval is not claimed.
