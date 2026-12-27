# Governance and Durability Validation Report

> **Historical report (release-hardening pass).** For the 2026-12-24 final completion pass, current numbers are **412 tests / 89.01% branch coverage**; this file is a historical 2026-12-23 report retained for detail. Current evidence is in `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/RELEASE_READINESS.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/UI_ACCEPTANCE_REPORT.md` and `docs/KNOWN_LIMITATIONS.md`. Statements below that cite 397/88.93%, 255/88.41%, old recommendation benchmark values or superseded statuses are historical. Quality elevation pass (2026-12-24 later): see `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md` and `docs/QUALITY_SCORECARD.md`; corrected benchmark NDCG@10 is 0.2222 vs cosine 0.1725, canonical locked final-test `engine_rank` is 0.2081, and production is not approved.


Date: 2026-12-23. Scope: independent inspection of `src/causal_stream/state.py` and the new optional SQLite control-plane store in `src/causal_stream/persistence.py`. This report is evidence for the release-hardening pass; it does not mark the product production-ready.

## 1. What was verified

| Requirement | Result | Evidence |
| :--- | :--- | :--- |
| Immutable policy versions under concurrent approvals | Pass | `test_concurrent_approvals_are_exactly_once_and_persisted` starts 8 threads on a barrier; exactly one approval/rejection wins, every loser receives HTTP 409 semantics, one audit entry is written, and the result survives restart. |
| Conflicting approvals and stale versions | Pass | Status is checked under the tenant lock; a second decision on the same version returns 409. Approving an older version of a renamed/replaced policy leaves the current role version pending and fails the approval gate. |
| Concurrent registration | Pass | `test_concurrent_registration_versions_are_unique_and_traceable` registers 6 candidate versions in parallel; version numbers and digests are unique and every registration is audited. |
| Naming-collision bypass | Blocked | Baseline and candidate names must differ in both directions. Current versions are bound by rollout role (`role_policy_version_ids`) as well as policy name, so one version cannot satisfy both approval roles. |
| Tenant isolation and direct state calls | Pass | Version decisions resolve only inside the addressed tenant; a version id from another tenant returns 404. Cross-tenant key authentication is isolated. |
| Audit traceability | Pass | `policy.register`, `policy.approve`, `policy.reject`, `ope.evaluate`, `rollout.advance`, `rollout.rollback`, `rollout.reset_shadow` and `rollout.auto_rollback` entries carry actor, tenant, resource and version/report details. Audit chain linkage is verified after restart and continues with contiguous ids and matching `prev_hash`. |
| Transactional restart recovery | Pass (single-host SQLite scope) | `test_sqlite_restart_recovery_round_trip` restores tenants, key hashes/scopes, catalog, policies, immutable versions, approval state, role/name bindings, rollout stage/history, last gate, stored OPE reports, kill switches, usage counters, feature contract metadata and the audit chain after closing and reopening the database. |
| Corruption and write-failure handling | Pass (fail closed) | Checksum tampering, version-digest tampering and audit-chain tampering stop startup with `ValueError`. A simulated write failure returns 503, increments write-error counters, marks audit integrity invalid, and leaves the last committed revision intact. |
| Optional environment enablement | Pass | `CAUSALSTREAM_STATE_DB_PATH` enables the store automatically when `PlatformState()` is constructed without an explicit path; `test_api_builders_enable_state_db_from_env_and_restart_cleanly` verifies the customer app builder picks it up and restores approved versions after restart. Unset environment keeps prior in-memory behavior. |

## 2. Real defects found and fixed

1. **`TenantState.policy()` crash after baseline rename.** The old fallback evaluated `self.policies["baseline"]` eagerly as a default argument to `dict.get`, so ranking crashed with `KeyError: 'baseline'` after a baseline was registered under a different name (which removes the default `"baseline"` entry). The method now resolves the named policy first and falls back to the current rollout baseline, then any remaining policy. The restart round-trip test ranks after a baseline rename to cover this path.
2. **Audit/report persistence ordering.** `evaluate_ope_for_tenant` previously wrote the audit entry before appending the OPE report and `last_gate`. With persistence enabled that could save an audit entry whose report was not committed. The audit write is now deferred inside one snapshot boundary and the report, gate and audit entry are saved together.
3. **Auto-rollback persistence under a tenant lock.** Auto-rollback runs while the tenant lock is held during rank/event handling. Writing a full snapshot there could invert lock order with another tenant operation. Auto-rollback audit persistence is deferred to a post-unlock scope (`_tenant_write_scope`), which flushes once the tenant lock is released. A dedicated persistence test drives a real drift-triggered auto-rollback and verifies the rolled-back stage and audit entry after restart.

## 3. Durable store behavior

`src/causal_stream/persistence.py` defines `ControlPlaneStore`:

- One `control_plane_snapshot` row in SQLite with `revision`, `schema_version`, `checksum`, `payload`, and `updated_at`.
- `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=FULL`, `PRAGMA busy_timeout=5000`.
- Canonical JSON snapshot with SHA-256 checksum over the exact stored text; non-finite numbers and unknown objects are rejected on save.
- Every save runs in a `BEGIN IMMEDIATE` transaction and increments the revision. If the stored revision does not equal the caller's expected revision, the write is rejected with `PersistenceConflict` and the API returns 409. A failed SQLite write rolls back and leaves the previous snapshot intact.
- On startup the checksum, schema version, policy config/version digests, references between bindings and versions, rollout history/stage consistency, audit chain hash linkage, contiguous audit sequence and audit head hash are verified. Invalid state fails startup instead of serving partial control-plane data.
- `close()` closes the database connection; `persistence_status()` reports enabled/path/revision/write-error state. `audit_integrity()` and Ops health include state-DB persistence fields and mark the platform degraded on persistence write errors.

Configuration: `CAUSALSTREAM_STATE_DB_PATH=/path/to/state.db` (or `PlatformState(state_db_path=...)`). If no state DB path is set, behavior is identical to the prior in-memory implementation.

## 4. Persisted scope and explicit limits

**Persisted control-plane data:** tenant metadata and status, API key records with SHA-256 verifier hashes and scopes plus the existing display metadata (`prefix`, `last4`; no full API key or raw secret is written), catalog items, policies, immutable policy versions and approval records, version id bindings, role bindings, rollout stage and transition history, `last_gate`, OPE report history, feature-contract metadata, usage counters, traffic counts, kill-switch flags and reasons, global counters, and the hash-chained audit entries. Audit JSONL (`CAUSALSTREAM_AUDIT_LOG_PATH`) can be used together with the state DB; matching entries are reconciled at startup and a missing JSONL file is rebuilt from the verified snapshot chain.

**Intentionally not persisted:** live PIT feature history, feature watermark, online cache contents, exploration logger buffers, bandit state, drift monitor history, activity series, alerts and rate-limit token buckets. After restart a tenant with a restored contract has an empty in-memory feature store and must rebuild feature replay state; the contract hash and policy/rollout state are restored.

**Limits that remain open (P0/P1):**

- This is a single-host SQLite snapshot, not a shared multi-writer transactional control plane. Multiple processes that open the same file receive optimistic revision conflicts instead of split-brain overwrites, but they do not read each other's live in-memory mutations, so multi-replica serving still requires a shared database/outbox design with row-level tenant isolation.
- A failed persistence write happens after the in-memory mutation in the current request path. The request fails with 409/503 and persistence errors are visible, but the process should be restarted or reloaded from the last committed snapshot; automatic in-memory rollback on write failure is not implemented.
- The SQLite file is not encrypted at rest and has no KMS-backed signing or external immutable audit anchor. Local file access can read the control-plane snapshot and audit chain. Local tamper/truncation detection still requires the checksum/chain plus host access controls; tail truncation of an external JSONL file or replacement of both DB and file is not detectable without an external anchor.
- Authorization (API scopes, admin-only approval) is enforced in the API layer (`api.py`), not inside `PlatformState` direct method calls. A caller with direct Python access to `PlatformState` is trusted; tests in this pass exercise state-level tenant/version isolation and the API suite covers scopes.
- Approval identity is an attributed actor string plus audit entry, not a verified SSO identity. No RBAC/SCIM, key rotation, external SIEM forwarding or Cloud KMS signing exists yet.
- The state snapshot stores existing key display metadata (`prefix`, `last4`) for UI continuity. Only the SHA-256 hash is used for authentication; no full plaintext API key is persisted. If masked key metadata must also be removed, the API key list display must be changed separately.

## 5. Commands run

```bash
.venv/bin/ruff format src/causal_stream/state.py src/causal_stream/persistence.py tests/test_governance_durability.py
.venv/bin/ruff check src/causal_stream/state.py src/causal_stream/persistence.py tests/test_governance_durability.py
.venv/bin/mypy src/causal_stream/state.py src/causal_stream/persistence.py
.venv/bin/pytest -q tests/test_governance_durability.py
.venv/bin/pytest -q tests/test_governance_durability.py tests/test_policy_registry.py tests/test_platform_ops.py tests/test_serving_api.py
```

Observed results at handoff time: `13 passed` in `tests/test_governance_durability.py`; `60 passed` for the combined governance/platform/serving regression set; Ruff check/format pass; mypy reports no issues in the two touched modules. The final integrated suite after all workstreams, audit fixes and browser fixes reported **255 passed** at **88.41% branch coverage** with Ruff/mypy/Bandit/uv lock clean (see `HANDOFF.md`). Browser acceptance exercised approval buttons against the shared demo state; SQLite restart/corruption behavior is covered by the tests above, not by the browser demo.

## 6. Recommendation

Policy governance and single-host restart durability are now materially stronger: concurrent approvals are once-only, stale/conflicting decisions cannot bypass the approval gate, audit transitions are traceable and hash-chained, and a verified SQLite snapshot restores the control plane exactly across restarts. Do not call this production-ready yet: shared multi-writer state with row-level tenant isolation, automatic rollback after failed persistence writes, encrypted/signed storage and external audit anchoring remain required before multi-replica production use.
