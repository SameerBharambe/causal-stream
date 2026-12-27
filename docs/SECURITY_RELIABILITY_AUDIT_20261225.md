# Security and Reliability Audit — 2026-12-25

**Scope:** authentication and authorization boundaries, tenant isolation, input/transport hardening, secret handling, audit integrity, dependency/supply-chain evidence, backup safety, failure handling, concurrency, recovery, and operational reliability of the actual repository.
**Related evidence:** `docs/acceptance/production-uplift-20261225/security/`, `docs/acceptance/production-uplift-20261225/security-post-fix/`, `docs/acceptance/architecture-product-audit-20261225/` (`bandit.log`, `pytest_coverage.log`, `backup_cli_*.json`, browser logs), and prior [SECURITY_ASSESSMENT.md](SECURITY_ASSESSMENT.md).

## 1. Executive summary

- **Security gate: FAIL for production.** No new critical/high code finding was found in this pass, and Bandit `-r src/ -ll` exited 0 with **0 medium/high** findings (2 low, pre-existing). Production security certification is still blocked by missing external penetration testing, missing enterprise identity/KMS/SIEM/WORM controls, and tenant isolation that is enforced at the API/SQL-predicate layer rather than wired PostgreSQL RLS for the API control plane.
- **Reliability gate: FAIL for production.** The new backup/restore module and tests add real recovery evidence (WAL crash recovery, uncommitted-row isolation, tamper/traversal refusal, rollback drill, and injected copy/replace failure rollback in the post-audit follow-up). However, failed control-plane or durable writes still do not roll back in-memory mutation, cross-store writes are not atomic, and there is no shared multi-process runtime, HA/failover, or scheduled backup.
- **No claim of WCAG certification, independent penetration testing, or production hardening.** This audit is internal, evidence-based, and limited to the repository and available sandbox tools (no Docker, cloud, Kubernetes or external IdP).

## 2. Authentication and authorization

| Control | Current implementation | Evidence / test status | Residual risk |
| :--- | :--- | :--- | :--- |
| Customer API keys | Keys generated with prefix + secret; only hash/key lookup stored; raw secret returned once; scopes (`read`, `events`, `ope`, `admin`) enforced per route via `require_scope` | API tests and prior browser read-only checks; outcome attribution endpoint new this pass requires `ope`; read-only key gets 403 (tested in `tests/test_outcome_integration.py`) | Keys are bearer secrets in client storage; no rotation/revocation UI policy beyond API; no per-key rate isolation |
| Ops authentication | Ops key (`X-Ops-Key`), optional TOTP (`X-Ops-TOTP`), failed-auth backoff and audit; constant-time comparison | Prior tests cover wrong key/TOTP replay; Ops new status fields returned only to authenticated staff | Ops key is shared/static in deployment; no SSO/RBAC; backoff state is process-local |
| OIDC/JWT bearer | Optional local HS256/JWKS verification, issuer/audience/claim mapping; fail-closed when configured | Prior security tests; not re-run against external IdP | No external IdP integration, key rotation lifecycle, logout or SCIM |
| SSO/SAML/SCIM/RBAC | Not implemented | — | **Blocked for enterprise deployment** |
| Separation of duties | Optional `require_separation_of_duties` for policy approval | Existing governance tests pass | Opt-in, process-local state |
| Tenant isolation | Every ingestion SQL statement filters on `tenant_id`; API `_check_claim` prevents cross-tenant body claims; `TenantScopedStore` binds tenant and RLS policy is tested on real PostgreSQL | `tests/test_ingestion.py`, `tests/test_postgres_store.py` (embedded PostgreSQL executed in full suite), `tests/test_outcome_integration.py`, API scope tests | RLS helper is **not wired into API handlers**; control-plane snapshot is a shared JSON row with application-only tenant filtering; SQLite has no DB-level RLS; single-host/process only |
| Rate limits, body limit, backoff | Per-tenant QPS/monthly quota/storage limit; request body limit; failed-auth backoff; TOTP replay guard; CSV formula neutralization | Existing tests cover 429, 413, backoff/audit, replay 401, CSV neutralization | All counters are process-local; multiple processes multiply limits / lose shared state |

## 3. Transport, headers, secrets and supply chain

- **API headers:** Studio and Ops APIs send nosniff, DENY framing, no-referrer, Permissions-Policy, same-origin CORP, strict JSON/HTML CSP and `Cache-Control: no-store` on `/v1/`; prior tests cover 401/404/500.
- **Deployment hardening (static validation only):** Terraform requires TLS, disables ECS Exec, uses least-privilege secret references; Helm renders PDB and NetworkPolicy. This pass re-ran `helm lint`/`helm template` and `terraform fmt -check`/`terraform validate` successfully (exit 0).
- **Dependency/supply chain evidence:** Prior pass logs are retained: default production dependencies report 0 advisories; Vite dev tooling advisories and optional `lightgbm` CVE remain tracked; Gitleaks history/config scans and actionlint logs exist in the prior security evidence folder. **Not executed this pass:** Docker image build/scan (no Docker), Trivy image scan, cloud apply.
- **Secrets:** No credentials were committed in this pass. Demo keys and Ops keys in tests/demo are local test fixtures. New backup manifests store basenames, hashes, row counts and timestamps — no database content, keys or absolute source paths.
- **New backup-tool hardening:** manifest file names must match a safe basename regex; duplicate entries, symlinks and path escape are rejected; SHA-256, size, SQLite integrity, foreign-key checks and table counts are verified before restore; target must be empty unless `--force`; target equal to backup is rejected; stale WAL/SHM/journal sidecars are deleted on restore. Tests cover tamper, truncation, traversal and overwrite refusal. **Residual:** backups are not encrypted by the tool and inherit filesystem/cloud permissions; operators must place them on encrypted, access-controlled storage with retention policy.

## 4. Security findings register

| ID | Severity | Status | Finding and evidence | Required remediation / owner |
| :--- | :--- | :--- | :--- | :--- |
| SEC-01 | High (release blocker) | **OPEN** | No independent penetration test, threat-model workshop or external security review. Internal tests and Bandit are not a substitute. | Commission external review/pen test before any customer beta; fix and retest findings. |
| SEC-02 | High (release blocker) | **OPEN** | Production deployment has no shared multi-process trust/state model; Ops and customer services not wired to PostgreSQL/RLS; rate limits/backoff/TOTP replay are per process. | Define shared state/runtime; wire PostgreSQL or another transactional multi-tenant store with RLS/tenant binding; test concurrent instances. |
| SEC-03 | Medium | **OPEN** | `TenantScopedStore` RLS helper is tested but unused by API handlers; control-plane snapshot has no row-level tenant isolation. | Integrate helper into tenant-scoped API persistence paths and add negative cross-tenant integration tests. |
| SEC-04 | Medium | **OPEN** | No external IdP (OIDC key rotation/logout/SCIM), no RBAC beyond static scopes; no KMS/HSM for evidence signing keys; no SIEM/WORM export. | Enterprise identity and key-management integration; document key rotation and audit retention. |
| SEC-05 | Medium | **OPEN** | Backup files are unencrypted at rest by the tool; no automated offsite/retention or restore drill schedule. | Use encrypted storage/KMS, retention policy and periodic restore verification in operations. |
| SEC-06 | Medium | **OPEN** | Potential DoS/trust risk from synchronous durable outcome write in `rank()`: when enabled, SQLite write failure returns 503 and conflicts return 409; no outbox/queue decoupling. | Introduce bounded outbox/asynchronous persistence or explicit capacity/availability SLOs and admission controls. |
| SEC-07 | Medium | **OPEN** | Known transitive/dev advisories (Vite dev tooling; optional `lightgbm` CVE in prior evidence) are tracked but not eliminated; container image not scanned here. | Pin/upgrade on next dependency window or document exclusion; run image scan in CI with Docker. |
| SEC-08 | Medium | **OPEN** | In-memory mutation is not rolled back on failed state snapshot write; a 503 leaves the process inconsistent until reload. | Make mutations transactional or reload state on persistence failure; add failure-injection tests for all mutating routes. |
| SEC-09 | Low | **OPEN** | Two low Bandit findings remain (pre-existing; not medium/high). `backup.py` has a quoted-identifier `nosec B608` for table counts, manually justified. | Review low findings periodically; keep identifier quoting and tests. |
| SEC-10 | Low | **FIXED this pass (data-integrity)** | Reused idempotency keys with different content were silently treated as duplicates. Now content-digest compared and dead-lettered as conflict; decision conflict returns 409. | Regression tests in `test_ingestion.py` and `test_outcome_integration.py`. |

## 5. Reliability and failure handling

### 5.1 What is verified

| Failure / recovery behavior | Verification | Result |
| :--- | :--- | :--- |
| Atomic durable batch + validation | `tests/test_ingestion.py`; each store uses `BEGIN IMMEDIATE` | Malformed rows dead-lettered; valid rows commit with metrics/watermark in one transaction |
| Idempotent retry after restart | `tests/test_ingestion.py`, `tests/test_outcome_integration.py` | Same event/outcome payload after reopen is a duplicate; changed payload becomes DLQ conflict and original row is preserved |
| SQLite online backup and restore | `tests/test_backup.py`; CLI demo logs | Exit 0; manifest SHA-256, integrity and table counts verified; restored stores reopen and pass `integrity_check` |
| WAL crash recovery | `tests/test_backup.py` (`os._exit(0)` writer) | 25 committed rows recovered from WAL; backup contains 25 rows and excludes an open uncommitted insert; backup opens standalone |
| Restore overwrite guard and stale sidecar cleanup | `tests/test_backup.py` | Refuses non-empty target without `--force`; forced restore removes stale `-wal` |
| Tamper/traversal detection | `tests/test_backup.py` | SHA-256 mismatch, truncation, missing file and `../` manifest entry fail verification and block restore |
| Rollback drill | `tests/test_backup.py` | Post-backup tenant removed by forced restore of earlier backup |
| Persistence conflict | `tests/test_governance_durability.py` | Stale writer gets HTTP 409; DB retains winning revision; audit marks persistence write error |
| Durable write failure | `tests/test_governance_durability.py` / platform tests | HTTP 503 on failed snapshot save; DB retains previous revision |
| Process restart recovery | Prior load evidence (`recovery_check.json`) | API back ready in **5.239 s**; first preview 200 in 0.1 s; trace header present |
| Audit-chain readiness | `/readyz`, `/v1/ops/audit/integrity`, prior tests | Chain integrity/write status drives readiness; new events status includes outcome ledger |
| Browser workflows against real API | Fresh local demo stack, Chromium/Firefox 17/17 (rerun on post-audit code) | Passed; includes failure/Retry, read-only gating, Ops tabs, dead-letter replay |

### 5.2 What is not fixed (honest list)

1. **ARC-05 / SEC-08 (High):** partial failure can leave in-memory PlatformState mutated after a failed snapshot or durable write; client sees 503 and must reload/reconcile. The durable event write precedes the outcome write; there is no two-store transaction/outbox.
2. **No shared runtime/HA:** multiple API replicas are not state-coherent; Ops process changes do not appear live in a separate customer process; single-writer snapshot is a SPOF; no failover or connection pool tested.
3. **DLQ gaps:** event and feature DLQ have list/replay APIs and UI; outcome/decision dead letters are persisted and counted but have no list/replay API or UI. Replay for events/features is explicit operator/API action only; no daemon.
4. **No background worker/retry policy:** ingestion is synchronous HTTP; no queue, backoff worker, dead-letter retention TTL or cleanup job.
5. **No production load/soak guarantee:** prior k6 on shared 4-vCPU sandbox: smoke 133 requests / 0 failures / P95 23.65 ms / P99 34.43 ms; steady 5 VUs 796 requests / 0 failures / P95 599.26 ms / P99 772.39 ms; stress 361 requests / P95 4318.77 ms / P99 15120.25 ms. Stress latency is unacceptable for a production SLO; this is not fixed-hardware certification.
6. **Process-local limits:** QPS/quota/monthly counters and backoff/TOTP replay are per process; restart resets process-local rate/backoff caches (audit log retains history).
7. **Migrations/backup limits:** PostgreSQL migrations are forward-only; no down migrations; PostgreSQL backup/PITR and automated restore verification are not part of this tool. A failed PostgreSQL migration is not automatically rolled back across scripts.

## 6. Security and reliability scorecard

| Dimension | Baseline (previous pass) | Current | Evidence | Remaining defect severity | Retest |
| :--- | ---: | ---: | :--- | :--- | :--- |
| Security controls (auth, headers, secrets, deps, scans) | 66 | **68** | Prior security tests + logs; Bandit 0 medium/high; new backup hardening; Helm/TF valid | High: no external pen test; Medium: identity/KMS/SIEM backup encryption | Partial: static/unit only; no external retest |
| Tenant isolation | 72 | **72** | API tests, PG RLS helper tests pass in full suite; new attribution scope test | High: helper not wired; snapshot no RLS; single host | Unit/API passed; no multi-process test |
| Reliability and recovery | 56 | **65** | Backup/WAL/rollback tests; 503/409 behavior; recovery 5.2 s prior | High: partial failure/in-memory rollback; no HA/shared runtime; outcome DLQ UI absent | New backup tests pass; failure injection only unit-level |
| Operational observability | 72 | **73** | JSON logs, trace, `/readyz`, outcome status in Ops/Studio | Medium: no collector/alerts/SIEM/SLO dashboards | Not deployed |
| Deployment hardening | 62 | **62** | Helm/Terraform validate this pass; TLS/ECS exec/NetworkPolicy prior | High: no Docker scan/cloud apply/shared DB deploy | Template validation only |

**Verdict: not production-ready; not approved for controlled customer beta.** Internal development and single-host internal evaluation are supported within the limitations above. See [RELEASE_BLOCKER_REGISTER_20261225.md](RELEASE_BLOCKER_REGISTER_20261225.md).
