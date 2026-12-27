# Lineage and Evidence

Date: 2026-12-24. Branch `v1.0-rc1-source`, baseline `9e9d06b`, recommendation fix `7a49768`, final local commits.

## 1. What exists

| Mechanism | Location | Purpose |
| :--- | :--- | :--- |
| Hash-chained audit log | State + `CAUSALSTREAM_AUDIT_LOG_PATH` JSONL | Ordered records for auth, key, policy, rollout, recommendation and Ops actions |
| OPE report evidence bundle | `GET /v1/ope/reports/{report_id}/evidence` | Raw report, input digest, policy/model provenance and optional HMAC binding |
| Evidence verification | Ops API and Ops UI (prior baseline) | Valid, tampered and empty bundle checks |
| OpenLineage-style subset | `lineage.py`, `/v1/ops/audit/lineage` | Local RunEvent-style audit lineage export |
| Durable ingestion records | SQLite decision/outcome/event rows | Logged action, propensity, direct/reward and sequence lineage for replay and joins |
| Evaluation reports | Recommendation evaluations and OPE reports | Include report ID, tenant, model/policy provenance, assumptions/limitations, generated timestamp and audit ID |
| Audit export | Ops audit JSON/CSV export with CSV neutralization | Incident review and spreadsheet-safe export; 2026-12-24 browser download produced 22 entries with chain fields |

## 2. Audit integrity

- Audit entries are chained with a previous-entry hash so edits or reordering are detectable by recomputation/verification logic from the baseline.
- Failed Customer API auth writes `auth.failed`; failed Ops auth writes `auth.ops_failed`; tenant cross-access and sensitive operations are audited where implemented in baseline.
- CSV exports neutralize formula-leading cells to prevent spreadsheet injection.
- Audit chain and signing tests from the prior baseline still pass in the full 412-test suite (89.01% branch coverage). `/readyz` on both APIs now verifies audit-chain integrity and audit write health on each probe (503 when not ready); access logs include a request ID for correlation but audit entries do not yet carry that ID.

## 3. Evidence verification flow

1. Admin or Ops retrieves the OPE report artifact.
2. Evidence response contains the frozen evaluation context, report, provenance and optional HMAC signature with key ID.
3. Ops verification recomputes the HMAC and checks report identity. Tampered or empty payloads fail.
4. For production, anchor digest/signature in an external immutable store (object lock/WORM, transparency log or SIEM) and use asymmetric KMS/HSM signing.

## 4. Recommendation lineage

- Preview responses expose model version, serving artifact digest, policy identity and source contributions.
- Evaluation reports record the experience ID, status, model provenance, assumptions/limitations and audit ID; the state snapshot persists them.
- Recommendation experience create/evaluate actions are audited through the existing state audit mechanism.

## 5. 2026-12-24 browser evidence update

- Ops **Kill Switch & Audit**: audit filter for `kill_switch` reduced the visible set to 2 entries; JSON export downloaded through the browser to `docs/acceptance/downloads/ops-audit-export-2026-12-24.json` (9,405 bytes, 22 entries, keys `action`, `actor`, `detail`, `entry_hash`, `id`, `ip`, `prev_hash`, `resource`, `tenant_id`, `time`, `timestamp`; last action `ops.audit.export`).
- Kill switch engage and release each returned HTTP 200, displayed tenant switch notices and appended audit entries.
- Evidence verification UI rejected empty input (`Paste an evidence bundle JSON document first.`) and malformed JSON (`Evidence bundle must be valid JSON.`) before any API call. Valid signed-bundle verification and tamper detection were covered by tests and the prior browser pass; they were **not re-run** in this final pass.
- Studio evaluation reports and previews continue to expose model provenance, policy identity, funnel/source provenance and the non-incremental explanation; screenshots under `docs/acceptance/screenshots/`.

## 6. Gaps and external blockers

- No external immutable audit backend, SIEM forwarding, OpenLineage transport (HTTP/Kafka) or dataset-level lineage graph.
- Evidence signing is symmetric application-managed HMAC only; no KMS/HSM or public-key verification.
- SQLite durable logs are local; there is no cross-service trace context, broker offset lineage or warehouse snapshot lineage.
- Audit retention/deletion policy and legal hold are not implemented.
