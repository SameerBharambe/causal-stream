# CausalStream Threat Model

Date: 2026-12-25. Branch: `v1.0-rc1-source`. Baseline: `d32709d` plus the
uncommitted production-uplift pass. This is an engineering threat model written from source,
configuration and scanner review. It is **not** an independent security review, penetration
test, SOC 2 assessment or certification. Related evidence:
[`SECURITY_ASSESSMENT_20261225.md`](SECURITY_ASSESSMENT_20261225.md),
[`SECURITY_ASSESSMENT.md`](SECURITY_ASSESSMENT.md) (historical) and
[`SECURITY_TENANT_ISOLATION_REPORT.md`](SECURITY_TENANT_ISOLATION_REPORT.md) (historical).

## 1. System in scope

CausalStream is a modular monolith with two FastAPI applications over one control plane and
several storage adapters:

- **Studio customer API** (`src/causal_stream/api.py`, default port 8000). Tenant-scoped rank,
  catalog, features, events, experiments, OPE, evidence, rollout, key management. Authenticates
  tenant API keys (`X-API-Key` or bearer) or, when configured, OIDC/JWT bearer tokens.
- **Internal Ops API** (`src/causal_stream/internal_api.py`, default port 8001). Staff-only
  tenant management, kill switch, ingestion dead-letter triage/replay, rollback, audit and
  evidence verification. Authenticates a separate staff key and optional RFC 6238 TOTP.
- **Control plane** (`src/causal_stream/state.py`): tenants, catalog, catalog/features, API key
  hashes, policy versions/approvals, rollout state, OPE reports, audit chain. In-memory by
  default; optional single-host SQLite WAL snapshot (`CAUSALSTREAM_STATE_DB_PATH`) with
  checksum and optimistic revision guard; the uplift pass adds an optional PostgreSQL snapshot
  store and RLS-scoped tenant tables (`src/causal_stream/postgres_store.py`,
  `deploy/postgres/migrations`, `uv sync --extra postgres`).
- **Durable stores**: optional SQLite event log/dead letters (`CAUSALSTREAM_INGESTION_DB_PATH`)
  and bitemporal feature history (`CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`); optional Redis
  online feature cache (`CAUSALSTREAM_REDIS_URL`, tenant-prefixed keys).
- **Research/offline plane**: benchmark runners, canonical evaluation protocols and immutable
  evidence artifacts under `research/`. Not reachable from the APIs; final-test ledger keys are
  public protocol commitments, not credentials.
- **Frontends**: Studio and Ops static React SPAs (no server-side rendering). Both keep the API
  credential in browser `sessionStorage` and send it on each API request.
- **Deployment artifacts**: `Dockerfile` (non-root `causalstream` user, digest-pinned Python
  base, C++20 native ring compiled in a separate build stage), Helm chart
  (`deploy/helm/causalstream`), Terraform AWS stack (`deploy/terraform`: VPC, public customer
  ALB, internal Ops ALB, ECS Fargate services, Secrets Manager references).
- **CI**: `.github/workflows/ci.yml` with commit-SHA-pinned actions, read-only `contents`
  permission, Ruff, mypy, Bandit, pytest with 85% branch coverage, C++ sanitizers, frontend
  builds, Helm/Terraform validation and a Docker import smoke test.

### Data flow (high level)

```
Studio SPA (browser) --HTTPS--> Ingress/ALB --> Customer API --+--> PlatformState (memory / SQLite / PostgreSQL)
                                                        |        +--> Durable event log & feature history (SQLite)
                                                        |        +--> Redis online cache (optional)
                                                        +--> Serving model artifact (.csmodel, filesystem)

Ops SPA (staff) ------HTTPS--> Internal ingress/VPN --> Ops API --+--> PlatformState / audit chain / evidence verify

Offline research CLI --> immutable artifacts + final-test ledger (filesystem; not in serving path)

OIDC provider (optional) <--HTTPS JWKS--> Customer API
```

## 2. Assets

| Asset | Why it matters | Where it lives |
| :--- | :--- | :--- |
| Tenant API keys and OIDC tokens | Tenant-level access to rank, events, features, OPE, rollout and catalog administration | Browser `sessionStorage`, request headers, SHA-256 hashes in control-plane state |
| Ops staff key and TOTP secret | Cross-tenant operations, kill switch, audit access, evidence verification | Ops SPA `sessionStorage`, environment/secret manager, server memory |
| Tenant catalog, events, features and profiles | Customer business data; cross-tenant exposure is a breach | Control plane, SQLite stores, optional PostgreSQL, Redis cache |
| Policies, approvals, rollout state, OPE reports/evidence | Integrity of the causal governance decision chain | Control plane and exported evidence bundles |
| Audit chain and audit JSONL | Tamper evidence and accountability | Memory, SQLite/PostgreSQL snapshot, optional local JSONL, Ops exports |
| Evidence signing keys | Integrity/authenticity of exported evidence bundles | Environment (`CAUSALSTREAM_EVIDENCE_SIGNING_KEY`, `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS`) |
| Serving model artifact | Prediction integrity and policy binding | `CAUSALSTREAM_MODEL_ARTIFACT_DIR` or built-in artifact |
| Infrastructure secrets | Access to managed data stores and app credentials | Kubernetes Secret, AWS Secrets Manager, environment variables |
| Build/release pipeline | Supply-chain integrity of shipped code and images | Git repository, GitHub Actions, container registry (external) |
| Availability of rank/OPE/Ops | Revenue and safety impact if degraded or disabled | Customer and Ops services |

## 3. Actors

- **Tenant end user**: does not call the API directly in the normal product; benefits from
  recommendations.
- **Tenant administrator / analyst / service integration**: holds a scoped tenant API key or
  OIDC token. May be benign, careless or malicious.
- **Staff operator / approver**: holds the Ops key and optional TOTP; can act across tenants.
- **Platform administrator / deployer**: controls infrastructure, secrets, database access and
  release artifacts; trusted but a high-value target.
- **Auditor / regulator**: consumes exported audit and evidence.
- **External attacker**: internet or adjacent-network attacker without credentials.
- **Malicious or compromised tenant**: tries to cross tenant boundaries, poison data, game OPE
  gates or exhaust shared resources.
- **Supply-chain attacker**: compromises a dependency, GitHub Action, base image or dev tool.
- **Insider**: legitimate staff abusing broad Ops or infrastructure access.

## 4. Trust boundaries and assumptions

| Boundary | Assumption / control expected |
| :--- | :--- |
| Browser ↔ API | TLS is terminated by a trusted ingress/ALB; the API enforces auth, CORS allowlist, body limits and rate limits. HSTS is expected at ingress/CDN. |
| Tenant ↔ tenant | Tenant identity is derived only from the authenticated credential; body `tenant_id` claims must match; state and durable stores key on tenant. PostgreSQL RLS additionally isolates `tenant_audit_events` when the app connects as the non-superuser role. |
| Customer API ↔ Ops API | Separate processes/credentials; Ops ingress is restricted to internal/VPN ranges; customer keys are rejected on Ops and Ops keys on Customer. Ops staff identity is a single shared staff key (+ TOTP), not per-person SSO. |
| API ↔ data stores | SQLite files and PostgreSQL connections are protected by host/network/disk controls outside this repository. Redis authentication/TLS depend on the URL and deployment. |
| API ↔ external OIDC JWKS | JWKS URL must use HTTPS unless `CAUSALSTREAM_OIDC_ALLOW_INSECURE_HTTP` is explicitly enabled for local tests; JWKS responses are capped at 1 MB and cached with TTL. |
| API ↔ model artifacts | Artifact directory must be writable only by trusted deployers; artifact digests are verified before use and missing/tampered artifacts fail closed when a directory is configured. |
| Cluster ingress ↔ workloads | Only the intended services are exposed; Ops is internal; Kubernetes/ECS host and network policy controls are operator responsibilities. |
| CI/build ↔ release | Actions pinned by commit SHA; dependencies pinned by `uv.lock` and npm lockfiles; base image pinned by digest; release artifacts should additionally be signed/provenance-attested (not yet implemented). |
| Research plane ↔ serving | Offline code and datasets are not imported by runtime packages; artifacts are presigned/verified separately; no research dataset is exposed through the API. |

Explicit assumptions: API keys and Ops keys have sufficient entropy; proxies strip client-supplied
`X-Forwarded-For` unless `CAUSALSTREAM_TRUST_PROXY_HEADERS` is deliberately enabled behind a
trusted proxy; clocks used for JWTs/TOTP are roughly synchronized; operators protect local
SQLite files and secret-manager values; the Ops identity-aware proxy is not assumed to exist by
default and must be added for enterprise SSO.

## 5. STRIDE analysis

### 5.1 Spoofing

| Threat | Existing controls (evidence) | Residual risk / gaps |
| :--- | :--- | :--- |
| Stolen or guessed tenant API key | Keys generated with 32 random bytes (`cs_live...` prefix) unless caller supplies one; stored as SHA-256, compared in constant time (`verify_api_secret`); failed-auth limiter keyed on client address so rotating invalid keys does not reset backoff; tenant lookup re-read under tenant lock. Tests in `tests/test_security_helpers.py`, `tests/test_security_isolation.py`. | No per-key expiry/rotation enforcement in the request path; lifecycle helpers (`create_key_lifecycle_record`, `evaluate_key_lifecycle`, `rotate_api_key`) exist in `security.py` but are not wired into API authentication or key routes. No device binding or proof-of-possession. SHA-256 without a salt is acceptable for high-entropy keys but weak if a low-entropy custom key is configured. |
| Forged OIDC/JWT token | Optional local verifier: HS256 or RSA JWKS, issuer/audience/expiry/leeway checks, HTTPS-only JWKS (explicit test override), bounded JWKS size and cache, tenant claim must map to a provisioned tenant, roles/scopes mapped with least privilege. | Not tested against an external IdP; no discovery hardening, key rotation ceremony, token revocation/session management, SAML or SCIM; HS256 shared-secret mode relies on strong secret handling. |
| Forged Ops request | Separate `CAUSALSTREAM_OPS_API_KEY` (min 8 characters), optional TOTP with +/-1 step, single-use replay guard per staff credential, failed-auth backoff keyed on client address, distinct limiter. | Ops is a single shared identity, not per-person SSO; TOTP secret is a static shared secret; Ops ingress relies on network restriction/identity-aware proxy and TLS configuration. |
| Client IP spoofing in audit/rate limits | `X-Forwarded-For` is used only when `CAUSALSTREAM_TRUST_PROXY_HEADERS` is enabled; values normalized and bounded; logs use a non-reversible peer hash. | Misconfiguration of the flag lets clients choose their address (and thus bypass per-address limits or forge audit IPs). Only an owning trusted proxy may set it. |

### 5.2 Tampering

| Threat | Existing controls | Residual risk / gaps |
| :--- | :--- | :--- |
| Cross-tenant reads/writes or IDOR | Tenant comes from authenticated context; claim mismatches return 403; state methods take the tenant ID from the key; SQLite stores enforce `tenant_id` and reject payload mismatch; Redis keys tenant-scoped; 2026-12-24 integration tests cover cross-tenant recommendation/event isolation. New optional PostgreSQL `TenantScopedStore` uses `FORCE ROW LEVEL SECURITY` with `set_config('app.tenant_id', ...)` and a non-superuser role (tests in `tests/test_postgres_store.py`). | Application-level isolation is only as good as every query; the PostgreSQL snapshot itself is one shared control-plane row without per-tenant RLS, so control-plane isolation remains application-enforced. No independent tenant-isolation review or fuzzing of every route. |
| Request or payload abuse | FastAPI/Pydantic validation with strict bounds (OPE matrices, spillover, feature vectors, numeric finiteness, max lengths); 5 MiB default body limit middleware; malformed requests return 4xx. | Business-logic abuse (poisoned feedback, crafted events to manipulate OPE/rollout) is only partly mitigated by gates and audit; not a substitute for statistical review. |
| Policy/rollout/evidence manipulation | Immutable policy versions, optional approval requirement, separation-of-duties option, fail-closed promotion gate with artifact binding and computed-refutation option, HMAC-SHA256 evidence bundles with key-id rotation and Ops verification. | HMAC is symmetric and application-managed (no KMS/HSM or asymmetric signatures); approvals are not individually signed; caller-supplied refutation booleans remain a trusted-caller path unless strict env is enabled. |
| Audit log tampering | SHA-256 hash chain over entries, optional append-only JSONL with `fsync` and startup integrity verification, Ops `/v1/ops/audit/integrity` and `/readyz`; CSV formula neutralization on export. | Local JSONL can be tail-truncated or replaced wholesale by someone with file access; no WORM/SIEM forwarding or external head anchor; snapshot and JSONL are single-writer/single-host. |
| Control-plane snapshot tampering/corruption | Canonical JSON checksum, schema version check, optimistic revision guard, WAL + `synchronous=FULL` (SQLite), `SELECT ... FOR UPDATE`/revision guard (PostgreSQL); conflicts fail closed (409). | No encryption/integrity MAC with a key outside the database; a DB administrator can rewrite snapshot + checksum; failed persistence writes do not roll back the in-memory mutation (documented). |
| Model artifact swap | Optional artifact directory verifies approved policy/model digest and fails closed; serving artifact metadata checked. | Depends on filesystem permissions and the trusted deployer; default built-in model is part of the image; image integrity relies on registry/signing (not yet implemented). |
| Supply-chain code/dependency tampering | `uv.lock` and npm lockfiles; GitHub Actions pinned by commit SHA with read-only token; base image digest; Dependabot configured; Trivy/pip-audit/gitleaks scans and SBOMs added in this pass. | Known dependency advisories remain (see `SECURITY_ASSESSMENT_20261225.md`), notably dev-only Vite/esbuild, optional-extra LightGBM with no fix, and Python <3.11 resolved versions in `uv.lock`. No image signing/SLSA provenance, no container image scan (Docker unavailable), scanners are not yet wired into CI. |

### 5.3 Repudiation

- **Controls:** every state mutation appends a hash-chained audit entry with actor, action,
  tenant, resource, detail and client IP; Ops actions record `staff_ops`; customer actions
  record `customer:<key_id>` or `oidc:<sub>`; exports and OpenLineage projections preserve hash
  fields; access logs are structured JSON with request IDs and no bodies/secrets.
- **Gaps:** a single shared `staff_ops` actor means individual staff actions cannot be
  attributed unless the identity-aware proxy logs the person; audit entries do not carry the
  `X-Request-ID` for correlation with access logs; no external notarization, KMS signing or
  SIEM forwarding; evidence HMAC keys and audit file are managed by the same application
  operator; local JSONL can be deleted/truncated by a host administrator.

### 5.4 Information disclosure

| Threat | Existing controls | Residual risk / gaps |
| :--- | :--- | :--- |
| Cross-tenant data leak | Scoped credentials, tenant-bound state, tenant-scoped Redis keys, durable-store tenant filters, Ops-only cross-tenant endpoints. New PostgreSQL RLS for `tenant_audit_events`. | Ops staff and DB administrators can see all tenants; no cell-level encryption or per-tenant database roles in the default SQLite mode; no masking/redaction on evidence/audit exports; backups inherit host/DB controls. |
| Secret leakage in logs, errors or UI | Access logs exclude bodies, query strings, API keys and raw IPs (peer hash only); API key returned once; error handlers return generic 500; `/readyz` hides failure details; secret-redaction helpers in `security.py`; `.gitignore` excludes local env/.venv; scanner evidence shows no live secrets. | Browser `sessionStorage` exposes the key to same-origin XSS; CSP relies on hosting; evidence/audit JSON may contain tenant business data not meant for broad distribution; OIDC token errors include exception text in 401 detail (no token echo observed but should be reviewed); default `/docs` and `/openapi.json` are enabled on both APIs. |
| Network eavesdropping | Security headers on all API responses (nosniff, frame deny, referrer, permissions policy, CORP, JSON CSP, `no-store` on `/v1/`); TLS termination expected at ingress/ALB. | API itself does not enforce TLS or set HSTS; Terraform defaults to HTTP listeners when `certificate_arn` is empty (see assessment finding **SEC-NEW-01**); Helm Ingress TLS is optional (`tlsSecretName: ""` default). Internal service-to-Redis/PostgreSQL/DB traffic encryption depends on deployment configuration and is not enforced by the app. |
| Sensitive data at rest | SQLite/PostgreSQL rely on host disk/volume/DB encryption; event/feature stores are tenant-keyed. | No application-level field encryption for PII; no documented retention/erasure workflow; no PII inventory; local files depend on OS permissions. |
| Data exposure through exports/evidence | Export scope requires tenant admin or staff key; CSV injection neutralized; evidence verification requires Ops key; signature binding checks exact report content. | Exports are plaintext (CSV/JSON) and cannot be recalled after download; no per-export watermark or DLP integration. |

### 5.5 Denial of service

| Threat | Existing controls | Residual risk / gaps |
| :--- | :--- | :--- |
| API flooding / credential stuffing | Per-client-address sliding-window rate limit (default 600/min for Customer and Ops, disableable via env), failed-auth exponential backoff with cap, body-size limit, request timeouts, rank timeout fallback, TOTP replay guard. | Limits, backoff and TOTP replay state are **process-local** and per client address: multiple replicas multiply the effective limit, and shared NAT can lock out legitimate users; no gateway/WAF rate limiting in Terraform; no capped per-tenant OPE/CPU budgets beyond input-size limits; no load/SLO evidence yet (separate pass). |
| Expensive compute / large payloads | Bounded matrices/vectors, max lengths, 5 MiB body limit, rank timeout fallback. | OPE bootstraps and large experiments are CPU-heavy; Ops and tenants share CPU; a tenant with valid scope can consume worker time. |
| Storage exhaustion | Tenant monthly event quota and storage MB settings, dead-letter bounds, SQLite busy timeout. | Quotas are enforced in-process; optional persistent stores are single-host; disks/volumes can fill; no retention job for dead letters except explicit replay/discard; no backup/restore automation in the repo. |
| Audit/readiness failure | Readiness (`/readyz`) fails closed if chain integrity or audit writes fail; audit write errors increment counters and surface in Ops health. | Kubernetes/Terraform read **`/healthz`** (liveness) for readiness too, so a pod with broken audit integrity stays in service (**SEC-NEW-10**). |
| Dependency on Redis / external stores | Optional Redis failure marks online store degraded and falls back to in-memory history; SQLite busy timeout; startup fails cleanly on corrupt state DB. | PostgreSQL/Redis connection pool exhaustion, failover and timeout tuning are new/untested at scale; no circuit breaker or rate limit per database. |

### 5.6 Elevation of privilege

| Threat | Existing controls | Residual risk / gaps |
| :--- | :--- | :--- |
| Tenant key used as staff or across tenants | Separate Ops credential and endpoints; Ops key rejected on Customer and vice versa (tests); tenant-claim match; scopes `admin/read/rank/events/ope/features`; admin scope is per-tenant only. | Any admin tenant key can create/revoke keys and manage catalog/rollout for that tenant by design; no per-action approval workflow for destructive key/catalog actions. |
| Ops compromise becomes full compromise | Ops has optional TOTP + replay protection and backoff; separate ingress; read-only audit lineage/evidence verification; no customer keys accepted by Ops auth. | Ops is an all-powerful single role across tenants; Ops compromise exposes all tenants' control data/audit. In the Terraform stack, the Ops task is also given tenant `CAUSALSTREAM_API_KEYS` (**SEC-NEW-03**) and interactive ECS Exec is enabled (**SEC-NEW-02**), widening an Ops/task compromise. |
| Privilege escalation inside the container/host | Dockerfile runs as non-root `causalstream`; Helm runs non-root with read-only root FS, dropped capabilities, no privilege escalation, RuntimeDefault seccomp; Fargate tasks private subnets, task role has no attached policies; security headers/CORS. | ECS task definitions do not set `readonlyRootFilesystem`, user or `linuxParameters`; `enable_execute_command=true`; secrets are injected as environment variables (visible to a shell in the task); image tag mutability; no Kubernetes NetworkPolicy/automount-token restriction. |
| Platform admin abuse | Trust boundary: deployers control DB, files, secrets and images. | Cannot be mitigated in-app; requires separation of duties, managed KMS/Secrets Manager, immutable audit export, least-privilege cloud roles and monitoring (not present). |

## 6. Abuse cases and current disposition

| # | Scenario | Likelihood / impact | Disposition |
| :---: | :--- | :--- | :--- |
| 1 | Attacker with a stolen tenant key reads/writes another tenant via body `tenant_id` | Medium / High | Blocked by claim check + tenant-scoped state (tests); residual risk from application-layer isolation bugs. |
| 2 | Malicious tenant floods rank/OPE or spins key attempts | High / Medium | Per-address rate limit + body limits + backoff are partial; process-local limits and no WAF are open. |
| 3 | Tenant manipulates logged propensities/rewards to pass the promotion gate | Medium / High | Fail-closed gate, support diagnostics, paired baselines, sensitivity, optional computed refutations and approvals; statistical gaming requires governance review and cannot be fully automated. |
| 4 | Staff laptop compromised, Ops key + TOTP stolen | Medium / High | TOTP replay guard, backoff, audit, network restriction; no per-user SSO, device binding or session revocation. |
| 5 | Public ALB configured without ACM certificate | Medium / High | **Open in defaults** (`certificate_arn=""` in `variables.tf`/`terraform.tfvars.example`); plaintext HTTP forward listeners. Fix required before any pilot. |
| 6 | Attacker with filesystem/DB access edits audit entries or snapshot | Medium / High | Hash chain and checksums detect accidental/simple modification; no external anchor/MAC key or WORM. |
| 7 | Vulnerable dev server on a shared network (`vite --host 0.0.0.0`) | Medium / Medium | Open dev-tool advisory in Vite 5.4.21; upgrade toolchain, restrict dev server binding. |
| 8 | Supply-chain compromise of a dependency/action | Low–Medium / Critical | Pinned lockfiles/actions/base digest, Dependabot, new scans/SBOM; no signing/provenance, no CI gating of scans yet. |
| 9 | Compromised task runs interactive commands | Low / High | **Open**: ECS Exec enabled on customer and Ops services; fix to disabled by default. |
| 10 | Customer and Ops deployed as separate tasks see divergent state | High / High | **Open deployment gap**: control plane is process-local unless the new shared PostgreSQL store is wired through secrets/env in Helm/Terraform; without it Ops actions do not reach Customer state. |

## 7. Security requirements before production approval

The following gates are open and block a production-approved classification:

1. Remove plaintext-by-default ALB listeners; require TLS or an explicit opt-in with a clear
   warning; add ALB `drop_invalid_header_fields`, access logging, WAF/rate-limit policy, VPC
   flow logs and KMS-encrypted log groups.
2. Disable ECS Exec by default; remove tenant API keys from the Ops task; add read-only root
   filesystem/pinned platform version/image digests.
3. Wire the shared PostgreSQL control-plane store (or equivalent) into Helm and Terraform with a
   secret-managed DSN and non-superuser RLS roles, then prove concurrent writer behavior and
   failover/recovery; until then keep a single combined control-plane process and do not claim
   multi-replica availability.
4. Switch workload readiness probes to `/readyz`; add `automountServiceAccountToken: false`,
   NetworkPolicy, PodDisruptionBudget and namespace metadata; document TLS and
   secret rotation.
5. Replace shared Ops key-only identity with enterprise SSO (OIDC/SAML) + per-user RBAC, SCIM
   lifecycle, MFA policy, key expiry/rotation enforcement and separation of duties by default;
   front Ops with an identity-aware proxy until then.
6. Add managed KMS/HSM signing for evidence and audit anchoring, ship audit logs to WORM/SIEM,
   add encryption-at-rest policy and data-retention/erasure procedures.
7. Remediate dependency advisories: upgrade Vite/esbuild dev toolchain, constrain or drop the
   `full` extra LightGBM version when a fix exists, raise the minimum Python to 3.11+ or update
   the Python 3.10 lock resolutions; run Trivy/pip-audit/gitleaks/SBOM generation in CI with
   pinned tool versions and a vulnerability policy.
8. Complete a production load test with explicit SLOs, a backup/restore exercise, an
   independent penetration test, and a second-party review of this threat model. These have not
   been performed.

## 8. Out of scope / not verified

- No independent penetration test, red-team exercise, secure code review by a second party or
  certification was performed.
- No live cloud, Kubernetes, external IdP, Redis, PostgreSQL production cluster or customer
  environment was accessed or tested; deployment validation was static/rendered only.
- Docker image build/scan, registry signing/provenance, Kubernetes admission policy and cloud
  WAF/Shield behavior were not exercised.
- Browser/client-side threats (XSS in a host page, malicious browser extension, supply-chain
  compromise of npm dev dependencies) are only partly covered by static CSP and `npm audit`.
