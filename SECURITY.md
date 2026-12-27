# Security Policy

## Supported versions

| Version | Supported |
| :--- | :--- |
| 0.2.x | Yes |

## Reporting a vulnerability

Report security issues privately through GitHub Security Advisories for this repository. Do not open a public issue for a vulnerability.

Please include:

- A short description of the issue and its impact.
- Steps to reproduce, or a minimal proof of concept.
- Affected version, endpoint or file.
- Any suggested fix or mitigation.

Do not include production credentials, real customer data or live secrets in a report. Use test values and a local environment.

## Scope

In scope includes authentication or authorization bypass, cross-tenant data access, feature-store leakage, promotion-gate bypass, secret exposure, injection flaws in the APIs or frontends, and unsafe defaults in the Helm, Terraform or Docker files.

Out of scope includes findings that require a compromised host, missing product features listed as known limits in `HANDOFF.md`, and reports from automated scanners without a reproducible impact.

## Security controls in this repository

- Customer and Ops APIs use separate credentials; API keys are stored as SHA-256 hashes and compared in constant time. Customer authentication re-reads the key under the tenant lock before updating last-used metadata, so a concurrent revoke cannot be overwritten by a stale key copy.
- API keys are scoped (`read`, `rank`, `events`, `ope`, `features`, `admin`; admin grants all scopes). Tenant claims in request bodies are checked against the authenticated key, and resource lookups are scoped to that tenant. Redis feature keys are tenant-scoped.
- Internal Ops authentication requires its own staff key and optional TOTP; customer keys are rejected on Ops endpoints and Ops keys are rejected on customer endpoints.
- Feature reads enforce point-in-time limits, contract parity and staleness TTL. Cache construction or read/write failures degrade to the committed in-memory feature history without losing writes.
- Event batches validate before mutation, reject duplicate event IDs and enforce tenant monthly quotas. Event IDs are deduplicated (including within-batch duplicates) before the quota check, so replays at the quota boundary remain idempotent. Idempotency is bounded to the most recent 50,000 event IDs per tenant in memory; it is not durable across restarts or replicas.
- OPE request matrices are bounded: slate matrices allow 1-20 values per row and up to 2,000 rows; `spillover_matrix` is capped at 2,000 x 2,000; causal `features` allow up to 128 columns and 1,000,000 total values. Booleans and non-finite numbers are rejected in numeric fields.
- Promotion requires fresh bound gates; gate records include the verified target-role serving artifact's model version and digest, `_gate_matches_current` re-verifies it, and rollout transitions carry the artifact binding. Optional strict mode (`CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS=1`) requires server-computed DML refutations.
- Runtime OPE exports use joint ordered-slate propensities and exact ordered target/baseline slate matching with `slate_reward_complete`/`ope_eligible` flags (Studio loads only eligible rows), so stochastic logging cannot silently inflate importance weights with conditional position propensities. One-sided explicit OPE prediction payloads without the legacy vector are rejected with HTTP 422.
- Audit entries capture the client IP, form a SHA-256 hash chain and optionally persist to a local JSONL file with fsync. Optional single-host SQLite persistence (`CAUSALSTREAM_STATE_DB_PATH`) restores tenants, key hashes/scopes, catalog, policies/versions/approvals, rollout, OPE reports and the audit chain across restart with checksum/revision/integrity checks; it is not a shared multi-writer database and does not persist feature history, exploration buffers or bandits. Use one replica and one owning process per audit file.
- Evidence bundles are reproducible and bind report/tenant/audit/policy-version/model/verified-target-serving-artifact/evaluator/rollout fields. Evaluation context (rollout stage/fraction, contract, serving model/digest, policy versions, log counts) is frozen at report creation so unrelated activity does not change the digest; the scoped audit trail is read live and appends only for report-bound lifecycle events such as rollout advance. Optional HMAC-SHA256 signing (`CAUSALSTREAM_EVIDENCE_SIGNING_KEY`, key id, `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS` rotation) and Ops `POST /v1/ops/evidence/verify` (raw `bundle_json` preserves numeric tokens, 5 MB cap, audited) detect tampering; signing is symmetric/application-managed, not KMS/asymmetric. Studio downloads raw server JSON so browser numeric normalization cannot break the signature.
- Both APIs send baseline security headers on all responses: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Cross-Origin-Resource-Policy: same-origin`, a strict JSON CSP (`default-src 'none'; frame-ancestors 'none'; base-uri 'none'`) or HTML docs CSP (`frame-ancestors 'none'; base-uri 'none'`), and `Cache-Control: no-store` on `/v1/` paths. These headers also apply to 401/404 and unhandled 500 responses. They are baseline controls, not a substitute for an external header/CSP audit.
- CI runs Bandit SAST, Ruff, mypy, tests with coverage, C++ sanitizers, frontend builds, deploy-template checks and a Docker import smoke test. Actions are pinned by commit SHA and Docker builds use a digest-pinned Python base with dependencies installed from `uv.lock`.
- Release-candidate scans on 2026-12-24: Bandit `-r src/ -ll` exits 0 with 0 medium/high-severity findings (2 low-severity/high-confidence baseline findings; 8 documented `#nosec` annotations), and `npm audit --omit=dev` reports 0 vulnerabilities in both `frontend/` and `frontend-ops/`.
- Dependabot keeps Python, npm, GitHub Actions, Docker and Terraform dependencies current. No secrets are stored in the repository or chart values; provide them through environment variables or an external secret manager.

See [`docs/SECURITY_TENANT_ISOLATION_REPORT.md`](docs/SECURITY_TENANT_ISOLATION_REPORT.md) for the validation scope, observed test evidence and open P0/P1/P2 risks.

See [HANDOFF.md](HANDOFF.md) and [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md) for the honest list of open security and architecture gaps, such as the absence of built-in SSO/RBAC, encrypted PII at rest, key rotation, durable shared rate limits/idempotency, shared multi-writer storage and an external immutable audit store. Audit entries capture client IP and form a SHA-256 hash chain with optional local JSONL persistence; deletion of an active file is detected, but local JSONL is single-process/single-host only and tail truncation or whole-file replacement needs an external head anchor or signed store. Evidence HMAC signing does not anchor the audit chain and is off unless configured.
