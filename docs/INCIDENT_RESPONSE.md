# Incident Response

Date: 2026-12-24. This runbook covers locally observable incidents. Organization-specific paging, legal and communications procedures must be added before production use.

## 1. Severity guide

| Severity | Examples | First actions |
| :--- | :--- | :--- |
| SEV1 | Cross-tenant data exposure, evidence/audit integrity failure, harmful ranking in production, total serving outage | Engage kill switch for affected scope, preserve logs/state, isolate access, notify security/incident owner immediately |
| SEV2 | Ops auth compromise, failed promotion gate bypass suspicion, policy/artifact tampering, sustained 5xx/429 outage | Disable affected keys, roll back serving policy/rollout, capture audit/evidence, investigate |
| SEV3 | Drift/latency alert, DLQ growth, recommendation evaluation errors, single-client auth failures | Check Ops health/stream/alerts, inspect status and audit, correct upstream data/config |
| SEV4 | UI rendering error, validation issue, documentation mismatch | Record, fix, verify, release through normal change control |

## 2. Immediate containment

1. **Kill switch:** use Ops **Kill Switch & Audit** (or `POST /v1/ops/kill-switch`) to return deterministic fallback ranking. Record reason and scope. The 2026-12-24 browser pass confirmed engage and release both return HTTP 200, show tenant switch notices, and write audit entries.
2. **Rollback:** if a candidate policy is involved, rollback through the authorized rollout endpoint with a reason (Studio **Rollout & API Keys** asks for confirmation); confirm traffic returns to baseline. In a `rolled_back` state, advance is hidden until reset; reset returns to shadow.
3. **Credentials:** revoke compromised tenant keys or disable Ops access; rotate Ops key/TOTP secret and evidence keys as appropriate. Local auth backoff is not a substitute for revocation. Read-only keys cannot list keys or mutate rollout; if they can, treat as a defect.
4. **Preserve evidence:** snapshot SQLite database files consistently, copy hash-chained audit JSONL, export Ops audit JSON/CSV (with chain fields) and application logs. Do not edit audit records. Use the audit action filter to isolate relevant entries and confirm chain integrity.

## 3. Diagnosis by symptom

| Symptom | Checks |
| :--- | :--- |
| Recommendation preview empty/fallback | `/v1/ingestion/status`, catalog count, constraints, user history, browser/API response detail |
| Catalog item missing after save | Confirm admin key scope, item ID/metadata validation, and catalog table refresh; POST `/v1/catalog/items` returns 403 for read-only keys |
| Evaluation returns zeros | `users_evaluated`/`users_available`; ensure multiple users have ≥2 positive interactions with sane timestamps |
| 401/403 on Customer API | Key active/scope, OIDC issuer/audience/expiry/JWKS, tenant claim match; check `auth.failed` audit |
| 401 on Ops | Ops key, TOTP clock, reused TOTP (single-use); check `auth.ops_failed` audit |
| 429/413 | Rate window/caller, body limit; process-local counters reset on restart |
| Evidence verification failure | Artifact tampering, key mismatch, report immutability, signer key ID; preserve raw bundle. Empty/malformed JSON is rejected client-side |
| DLQ growth | Upstream schema/idempotency/timestamp errors; inspect DLQ reason, replay after fix |
| Rollout gate blocked | Read failed checks from OPE report; do not override gate; fix data/policy and reevaluate |

## 4. Recovery and verification

1. Fix root cause and test in a non-production/local environment first.
2. Restore/restart with consistent SQLite files and audit log; verify `/healthz`, tenant overview, key auth and recommendation preview.
3. Re-run affected tests, OPE/evaluation and evidence verification. Confirm no unexplained DLQ or drift alerts.
4. Re-enable traffic gradually only through guarded rollout with a passing gate.
5. Record timeline, affected tenants/data, root cause, decisions, evidence locations and follow-up owners. For suspected security incidents, involve legal/privacy/compliance as required.

## 5. Known limitations during incidents

- No external SIEM, immutable remote audit, KMS/HSM rotation or multi-replica shared state exists; evidence is local and application-managed HMAC.
- The valid signed-bundle verification path was exercised in the prior pass and by tests, not re-run in the 2026-12-24 browser pass (empty/malformed validation was re-run).
- No on-call/paging integration exists in this release.
- Customer and Ops APIs run as separate processes do not share live state; ensure one shared state owner during a live incident drill.
