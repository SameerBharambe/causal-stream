# CausalStream Defect Register — 2026-12-25 Uplift

Branch: `v1.0-rc1-source`. Baseline: `d32709d` (tag
`baseline-pre-uplift-20261225`). This register lists defects and open gaps found or
confirmed during the 2026-12-25 production uplift, their disposition, and evidence.
It includes the supply-chain/security findings from
[`SECURITY_ASSESSMENT_20261225.md`](SECURITY_ASSESSMENT_20261225.md) and the
architecture/product limits that remain production blockers.

Status values: **FIXED** (changed and re-verified), **PARTIAL** (some controls added,
residual risk stated), **OPEN** (not fixed), **ACCEPTED** (documented residual risk,
not production-blocking for a local release candidate), **BLOCKED** (external or
environmental cause), **NOT PRODUCT** (untracked/irrelevant).

## 1. Defects fixed or tracked in this pass

| ID | Area | Severity | Status | Defect / gap | Fix or mitigation | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DEP-01 | Deployment security | Critical | **FIXED** | Terraform defaulted `certificate_arn` to empty and created plain-HTTP forwarding listeners on both ALBs. | ACM ARN is required and validated; forward listeners removed; port 80 only redirects to 443; outputs always HTTPS; example and README updated. | `deploy/terraform/{variables,main,outputs}.tf`; `docs/acceptance/production-uplift-20261225/deployment/terraform-fmt-validate.log`; Trivy post-fix scan (no AWS-0054). |
| DEP-02 | Deployment security | High | **FIXED** | ECS Exec enabled on both services. | `enable_ecs_exec` defaults to `false`; both services use it. | `deploy/terraform/main.tf`, `variables.tf`. |
| DEP-03 | Deployment security | High | **FIXED** | Ops task received tenant `CAUSALSTREAM_API_KEYS`. | Removed from Ops task secrets; customer keys go only to the customer task. | `deploy/terraform/main.tf`. |
| DEP-04 | Architecture / governance | High | **OPEN** | Helm/Terraform run Customer and Ops as separate processes with no shared control-plane state; Ops kill switch/tenant/rollback actions do not reach Customer state, and multi-replica state is unsafe. | PostgreSQL snapshot store + RLS implemented and tested, but the single-snapshot store is single-writer; it is intentionally not wired into the deploy artifacts; both charts/manifests keep one replica and state the limitation. Conflict-safe multi-writer state remains required. | `docs/PRODUCTION_PERSISTENCE.md`; `deploy/helm/causalstream/README.md`; `deploy/terraform/README.md`. |
| DEP-05 | Supply chain | High (optional extras) | **OPEN / ACCEPTED for RC** | `lightgbm 4.7.0` has CVE-2026-92786 with no fixed version; present only in the optional `full` extra via `econml` and research requirements. | Not installed by default or in the default image; default production dependency set has 0 advisories. Monitor for a fix; do not load untrusted models or install `[full]` in serving images. | `security-post-fix/pip-audit-prod-post.json` (0); `pip-audit-extras-post.json` (lightgbm only); `trivy-vuln-fs-app-post.json` (1 HIGH). |
| DEP-06 | Supply chain | Medium (dev) / Critical advisory | **OPEN** | Both frontends lock `vite 5.4.21` (dev-server RCE/path-traversal advisory; fix requires Vite 8) and `esbuild 0.21.5`. | Production bundles are static; `npm audit --omit=dev` is clean in both apps. Major Vite upgrade deferred to avoid an unverified toolchain migration. Restrict dev servers to trusted hosts/networks. | `security/npm-audit-*-full.json`; `security/npm-audit-*-prod.json`. |
| DEP-07 | Supply chain | Medium | **FIXED** | Python 3.10 lock resolutions for optional `full` carried `filelock 4.1.0` advisories and `transformers 5.20.2` CVE-2026-145808. | Minimum Python raised to 3.11 (3.10 is end-of-life); `full` extra floors `filelock>=4.6.1`, `transformers>=5.27.1`; lock regenerated (130 packages). Post-fix Trivy app-scope scan: 1 HIGH total (lightgbm only); pip-audit extras: lightgbm only. | `pyproject.toml`; `uv.lock`; `security-post-fix/*`. |
| DEP-08 | Deployment security | High | **FIXED** | ALBs did not drop invalid headers. | `drop_invalid_header_fields = true` on both ALBs; Trivy AWS-0052 cleared. | `deploy/terraform/main.tf`; post-fix Trivy config scan. |
| DEP-09 | Deployment security | Medium | **PARTIAL** | Terraform lacked flow logs/KMS option/ALB logs, auto-assigned public IPs, unrestricted egress and rule descriptions. | Added VPC Flow Logs, optional KMS key and ALB access-log bucket, `map_public_ip_on_launch=false`, all rule descriptions, ALB egress restricted to own targets, task egress restricted to DNS/443/5432/6379. Residual: TCP 443 to `0.0.0.0/0` via NAT still flagged as AWS-0104 ×2; no WAF; single NAT; no cloud apply test. | `deploy/terraform/main.tf`; post-fix Trivy config scan; README. |
| DEP-10 | Deployment security | Medium | **PARTIAL** | Fargate `LATEST`, writable root FS, mutable-tag examples. | Pinned Fargate 1.4.0 and `readonlyRootFilesystem=true`; image already runs non-root. Image digest pinning remains an operator practice; runtime behavior not tested because no Docker/cloud deploy. | `deploy/terraform/main.tf`; Dockerfile reviewed only. |
| DEP-11 | Deployment security | Medium | **FIXED (static)** | Helm readiness used `/healthz`, no namespace metadata, token automount allowed, no NetworkPolicy/PDB. | Readiness `/readyz`, explicit namespace, `automountServiceAccountToken: false`, NetworkPolicy and conditional PDB templates, TLS guidance. Helm lint/template pass; Trivy Helm config clean. Not applied to a cluster. | `deploy/helm/causalstream/templates/*`; deployment evidence logs. |
| DEP-12 | Observability | Low | **OPEN** | Dockerfile has no `HEALTHCHECK`. | Probes live in Helm/Terraform; no Docker available to test a HEALTHCHECK. | Trivy DS-0026. |
| DEP-13 | API exposure | Low | **OPEN** | Default FastAPI `/docs`, `/redoc`, `/openapi.json` are enabled on both APIs. | Restrict at ingress or disable in hardened deployments; documented in threat model. | `docs/THREAT_MODEL.md`; assessment SEC-NEW-13. |
| DEP-14 | Identity | Info | **OPEN** | API key expiry/rotation helpers are not wired into authentication or `/v1/keys`; no SSO/SAML/OIDC/SCIM/KMS/SIEM/WORM integration. | Documented production blocker; no claim of enterprise identity. | `docs/THREAT_MODEL.md`; SEC-NEW-14. |
| DEP-15 | CI / supply chain | Info | **OPEN** | Trivy/gitleaks/pip-audit/SBOM are not yet a CI job; scanner configs exist. | Add pinned CI job with thresholds; evidence from this pass is reproducible. | `.github/workflows/ci.yml`; `deploy/security/*`. |
| DEP-16 | Secrets scan | Info | **TRIAGED** | 67 raw gitleaks `generic-api-key` hits are dummy test/demo values, audit IDs or public protocol keys; 0 other rules. | Targeted config returns 0; raw report kept for audit trail. | `security/gitleaks-*.json`, `deploy/security/gitleaks.toml`. |
| DEP-17 | Secrets scan | Info | **NOT PRODUCT** | Untracked, git-ignored `research/_inspect/karpathy_autoresearch/uv.lock` has 115 Trivy entries. | Outside tracked product/packaging and excluded from app-scoped scans. | `security/trivy-vuln-fs.json` vs `-app.json`. |
| DEP-18 | Persistence | High | **PARTIAL** | Only SQLite single-host snapshot existed; no shared database, RLS, or backup/restore test. | PostgreSQL 16.2 store with row-lock/revision guard, forced RLS + non-bypass role, pending-migration auto-apply, opt-in tenant binding on `TenantScopedStore`, and pg_dump/pg_restore round-trip tested. Residual: single-writer snapshot, no HA/failover/pooler/TLS network test, not wired into Ops/customer deploy or existing SQLite ingestion/feature stores. | `src/causal_stream/postgres_store.py`; `deploy/postgres/migrations/*`; `tests/test_postgres_store.py`; `docs/PRODUCTION_PERSISTENCE.md`; pytest evidence. |
| DEP-19 | Observability | Medium | **PARTIAL** | Access logs had request IDs but no distributed trace context or OTLP export. | Zero-dependency W3C Trace Context + OTLP/HTTP JSON bridge with SERVER spans, child spans for rank/preview, sampling/queue bounds, failure isolation, shutdown flush, and 33 tests. Residual: no deployed collector/alert routing/SLO dashboards; export overhead unmeasured under load. | `src/causal_stream/tracing.py`; `tests/test_tracing.py`; `docs/LOAD_AND_RELIABILITY_REPORT.md`. |
| DEP-20 | Performance | High | **OPEN** | No load/stress evidence for the API; subsequent k6 runs showed preview P95 641–692 ms at 5–10 VUs, missing the pre-set 500 ms threshold, and stress latency up to 15 s. Zero HTTP errors/429s. | Scripts and measured baseline published; pre-set thresholds were not relaxed. Optimization, fixed-hardware test and SLO definition remain open. Host was contended by parallel workstreams. | `docs/LOAD_AND_RELIABILITY_REPORT.md`; `deploy/load/*`; load evidence. |
| DEP-21 | Accessibility | Medium | **PARTIAL** | Prior axe evidence was Chromium-only; Firefox/WebKit untested. | Committed suites accept `PW_BROWSER`; Firefox acceptance 17/17 and axe 114 runs/0 violations completed; Chromium acceptance refresh 17/17 and axe 114 runs/0 violations. Residual: WebKit blocked by missing EGL/WPE display in this sandbox; no manual screen-reader or native 200% zoom audit; cannot claim WCAG certification. | `docs/acceptance/production-uplift-20261225/browser/README.md`. |
| DEP-22 | Science | Medium | **OPEN** | CausalStream full pipeline underperforms strong baselines on real datasets (for example Last.fm/MovieLens full-catalog and sampled baselines), and canonical v1/v2 final tests are synthetic. | Preserved as honest negative evidence; no new real-data win claimed. OPE formulas re-verified against Open Bandit Pipeline on a fixed fixture (max delta 2.2e-16). | `docs/COMPETITIVE_BENCHMARK_REPORT.md`; `docs/acceptance/production-uplift-20261225/science/ope_reference_fixture.json`. |
| DEP-23 | Verification | Info | **BLOCKED** | Docker build/image scan, Terraform plan/apply, Kubernetes apply, independent penetration test, manual accessibility review, fixed-hardware SLO, WebKit run. | Not performed; environment has no Docker/cloud/K8s/EGL; no external spend or deployment allowed. | Threat model; load report; browser README. |

## 2. Defect counts

- **Fixed and re-verified:** DEP-01, 02, 03, 07, 08, 11 (static validation).
- **Partial:** DEP-09, 10, 18, 19, 21.
- **Open (tracked):** DEP-04, 05, 06, 12, 13, 14, 15, 20, 22.
- **Accepted / triaged / not product:** DEP-05 (for RC scope), 16, 17.
- **Blocked externally/environmentally:** DEP-23.

No critical or high product-code vulnerability remains in the default production
dependency set. Critical production gates still fail (see
[`PRODUCTION_QUALITY_SCORECARD.md`](PRODUCTION_QUALITY_SCORECARD.md)), so release
classification stays **2 — Functional integrated product (release candidate)**.

## 3. Independent audit follow-up (2026-12-25)

The required independent-agent audit reviewed `d32709d..d56e510`. It scored SPEC 5/10,
DESIGN 5/10, CORRECTNESS 6/10 and QUALITY 6/10, confirmed the PostgreSQL/tracing
foundations and identified the defects below. All actionable defects were fixed in
commit `7bcc400` and re-verified by targeted tests plus the full suite (480 passed,
1 skipped, 89.06% branch coverage).

| ID | Severity | Status | Finding | Fix and verification |
| :--- | :--- | :--- | :--- | :--- |
| AUD-01 | High | **FIXED** | A valid future-version `traceparent` with unknown flag bits (for example `01-<trace>-<span>-ff`) returned HTTP 500 because the middleware tried to format flags outside `0x00/0x01` as version `00`. | Unknown flag bits in future versions are masked to the sampled bit on parse, as W3C requires. Regression tests cover parsing and a middleware request that now returns 200 with valid headers. |
| AUD-02 | High | **FIXED** | `redact_dsn` leaked `sslpassword` and other query secrets, and the URL-with-password branch returned before keyword masking. | Query keys containing `password`, `passwd` or `pwd` (including `sslpassword`) are masked; URL redaction no longer drops following query parameters; keyword `sslpassword` is masked. Tests cover each form. |
| AUD-03 | Medium | **FIXED (helper); OPEN in API** | `TenantScopedStore` took a tenant id per call, so one instance could act for any tenant; its docstring overstated application-level isolation. | `TenantScopedStore(dsn, tenant_id=...)` now binds the authenticated tenant and raises `PermissionError` for any other tenant before SQL runs; unbound use is documented as administrative; helper remains a primitive not wired into API handlers. Tests cover all five methods. |
| AUD-04 | Medium | **FIXED** | `auto_migrate=True` only checked `control_plane_snapshot`, so a database with `0001` only silently skipped `0002_tenant_rls`. | Auto-migration consults `schema_migrations` and applies pending migrations. Test applies only `0001`, opens the store, and verifies `0002` and tenant writes work. |
| AUD-05 | Medium | **FIXED** | Ops `uptime_note` still said "SQLite durable control plane" when PostgreSQL was active. | The note now reflects the selected backend; the PostgreSQL round-trip test asserts the note mentions PostgreSQL and not SQLite. |
| AUD-06 | Medium | **FIXED** | `Tracer.shutdown()` was never wired to application shutdown, so queued spans could be lost when the app exits. | The observability initializer registers a router shutdown handler that flushes queued spans and stops the worker. Test with a long export delay verifies queued spans are exported on client shutdown. |
| AUD-07 | Low | **FIXED** | The security assessment main findings table still marked six already-fixed findings as OPEN, relying on the later addendum. | Main table statuses for SEC-NEW-01/02/03/07/08/11 now read FIXED with a pointer to §9, and the table intro says the finding text describes pre-fix state. |
| AUD-08 | Low | **FIXED** | OpenFeature spec was marked `Adapt` although no adapter or code was integrated. | Decision changed to `Defer` in `research/references.lock.json`, the reference matrix (counts 3 Adopt / 4 Adapt / 4 Benchmark / 7 Defer / 3 Reject) and the completion report. |
| AUD-09 | Info | **OPEN (design/reporting debt)** | Design and reporting notes: `tracing.py` is one large module; migration SQL is embedded in Python as well as shipped as files; `TenantScopedStore` is not wired into the API/Helm/Terraform; raw scan evidence is large; self-assigned dimension scores are not independent. | Not changed in this pass beyond the explicit scoring disclosure in the scorecard. Carried as design/reporting debt; product gaps remain tracked in DEP-04, DEP-18, DEP-19 and the scorecard gates. |

**Audit conclusion:** the audit's "single most valuable next pass" is to make
tenant-bound PostgreSQL a real, safe runtime path with an explicit multi-writer
strategy and deployment wiring; that remains open (DEP-04, SEC-NEW-04). No second
audit was run, per the one-audit limit.
