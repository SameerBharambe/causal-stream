# CausalStream Architecture and Database Audit — 2026-12-25

**Branch:** `v1.0-rc1-source`
**Starting HEAD:** `6673b9b3c1136f341a83225307ea3deb2d680278`
**Audit scope:** actual source code, imports, database schemas, migrations, transaction boundaries, API handlers, frontend API usage, persistence adapters, backup/recovery, tenancy, and deployment artifacts in this repository.
**Evidence directory:** `docs/acceptance/architecture-product-audit-20261225/`.

## 1. Executive verdict

**Production-ready: NO.** Architecture score: **63/100** (unweighted, self-assessed, not an independent certification). Final release classification chosen in [FINAL_RELEASE_RECOMMENDATION_20261225.md](FINAL_RELEASE_RECOMMENDATION_20261225.md): **Internal development ready**.

The product is a working, test-covered, single-host control plane with a differentiated OPE/promotion-gate workflow. It is not a shared multi-writer enterprise service. Four verified defects were fixed in this pass; two residual live-path idempotency gaps and non-atomic restore found by the independent post-change audit were then fixed (see the follow-up note after the table):

| ID | Severity | Finding (verified in code) | Fix and regression evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| ARC-01 | High | `DurableDecisionOutcomeLog` existed but was never instantiated by `PlatformState` or the API. `rank()` logged only to the in-memory exploration logger; `/v1/events` wrote only the event log. The product matrix nevertheless claimed decisions/outcomes were complete. | Wired `outcome_db_path` / `CAUSALSTREAM_OUTCOME_DB_PATH`; `rank()` records decisions with policy/model/artifact/contract metadata; `/v1/events` records outcomes with decision linkage; added `POST /v1/ingestion/outcomes/attribution` (`ope` scope), `outcome_log` status in ingestion and Ops, and Studio status. `tests/test_outcome_integration.py` covers rank → ingest → attribution → scope denial → Ops status → restart/idempotency. | **FIXED** |
| ARC-02 | High | Event, feature, decision and outcome stores treated a reused idempotency key with a different payload as a silent duplicate (`duplicates += 1`), losing the conflicting write and hiding the integrity mismatch. | Each store compares content/identity digests. Same content = duplicate; different content = dead-lettered with an explicit conflict reason, additive `conflicts`/`conflict_keys`/`conflict_decision_ids`/`conflict_records` fields. **Post-audit completion:** event hashes cover the full normalized envelope (with a client-timestamp provenance flag so server-assigned fallback times stay idempotent); outcome hashes cover client identity fields; the durable store classifies before in-memory mutation; live and restart tests cover envelope/outcome conflicts. Decision identity excludes server `decision_ts`; identical live/restart retries replay the stored 200 response, changed client payloads return 409. Regression tests in `tests/test_ingestion.py`, `tests/test_outcome_integration.py`. | **FIXED** (verified live + restart) |
| ARC-03 | Medium | Static import graph contained one cycle: `persistence ↔ postgres_store`. `persistence` imported `PostgresControlPlaneStore` inside `open_control_plane_store`, while `postgres_store` imported snapshot helpers from `persistence`. | Extracted shared snapshot contract (`SCHEMA_VERSION`, errors, canonical serializer, checksum/row decoder, DSN classifier, protocol) into `src/causal_stream/snapshot_contract.py`. `persistence` re-exports the same public names. Import graph now reports **30 modules, 43 edges, cycles: none**. | **FIXED** |
| ARC-04 | Medium | `PlatformState.close()` closed tenant online stores and the control-plane DB but did not close `durable_events`, `durable_feature_history` or the new outcome log. | `close()` now closes all three durable stores with best-effort suppression. `tests/test_backup.py` and `tests/test_outcome_integration.py` reopen databases after close. | **FIXED** |

**Post-change independent audit follow-up (2026-12-25):** The independent `independent-auditor` found that the first implementation still let the in-memory event set and online logger bypass durable conflict/idempotency checks, hashed only payload/metadata for events, included server-generated `decision_ts` in decision identity, and restored files non-atomically. All five findings were fixed: full envelope/outcome identity digests with client-only fields and timestamp provenance; durable-store classification before mutation; stored response replay for identical rank retries; stage-all-then-apply restore with saved originals/sidecars and rollback on copy or replace failure; bounded attribution with explicit failure above `max_scan_rows` and `not_interested` API filter. Added regression tests cover live and restarted retries/conflicts, envelope-only changes, injected copy/replace restore failures, and attribution cap/empty-slate. Final rerun: **487 passed, 1 skipped, 88.61% branch coverage**; browser Chromium/Firefox **17/17** each; backup CLI backup/verify/restore exit 0; `backup.py` branch coverage **76%**. The original audit's optional points (manifest signing against full manifest+file replacement, deeper `state.py` refactor, direct competitor runtime runs) remain open/disclosed.

Open architectural risks remain and block production. They are listed in §9 and in [RELEASE_BLOCKER_REGISTER_20261225.md](RELEASE_BLOCKER_REGISTER_20261225.md).

## 2. Method and evidence

- Read `AGENTS.md`, all 30 Python modules under `src/causal_stream`, API and internal API routes, SQLite/PostgreSQL schemas and migration SQL, tests, frontend API paths, and deployment templates.
- Built the import graph with an AST script: [import_graph.log](acceptance/architecture-product-audit-20261225/import_graph.log).
- Ran the mandatory gates and saved logs:
  - `pytest` with embedded PostgreSQL (final post-audit rerun): **487 passed, 1 skipped, 88.61% branch coverage** — [pytest_coverage.log](acceptance/architecture-product-audit-20261225/pytest_coverage.log). The skipped test is the Docker-dependent smoke (no Docker daemon here).
  - Ruff check/format (71 files), mypy (31 files), Bandit (`-ll`; 0 medium/high, 2 low pre-existing), `uv lock --check`, `benchmarks/run_bench.py`, `verify_artifacts.py` (0 failures), Studio typecheck/build, Helm lint/template, Terraform fmt/validate — logs in the same evidence directory.
- Backup/restore demonstration on real control-plane + event + feature + outcome stores: [backup_cli_backup.json](acceptance/architecture-product-audit-20261225/backup_cli_backup.json), [backup_cli_verify.json](acceptance/architecture-product-audit-20261225/backup_cli_verify.json), [backup_cli_restore.json](acceptance/architecture-product-audit-20261225/backup_cli_restore.json).
- Browser acceptance against a fresh local demo stack (now with `outcome_db_path` configured): Chromium **17/17**, Firefox **17/17** — logs in the evidence directory.
- **Not available / not executed:** Docker build or image scan, cloud/Kubernetes apply, managed PostgreSQL failover/HA, external penetration test, manual screen-reader review, WebKit (EGL/WPE unavailable). No third-party runtime service was added.

## 3. Reverse-engineered architecture

### 3.1 Module and dependency map

- **30 Python modules, 29,689 source lines** (including new `backup.py` and `snapshot_contract.py`).
- Import graph edges: **43**, cycles: **none** after ARC-03.
- Highest fan-out: `state` (18 direct module dependencies), `internal_api` (6), `api` (6). `state.py` remains a large orchestration module (about 5.8k lines) and is the primary maintainability risk.
- C++20 `cpp_engine/lockfree_ring.hpp` remains isolated from the Python control plane (no Python dependency).

```mermaid
flowchart LR
    subgraph Clients
      Studio[Studio React SPA]
      OpsUI[Ops React SPA]
      SDK[HTTP API callers]
    end
    subgraph API["Python HTTP layer"]
      CustAPI["api.py<br/>build_customer_app"]
      OpsAPI["internal_api.py<br/>build_ops_app"]
      Sec["security.py<br/>API keys, scopes, rate/backoff"]
    end
    subgraph Core["Control plane"]
      State["state.py<br/>PlatformState (orchestrator)"]
      Rec["recommendation.py<br/>retrieval/ranking engine"]
      Rank["recsys_ranker.py / neural_ranker.py<br/>serving + offline rankers"]
      Exp["experimentation.py / causal_dml.py / slate_ope.py"]
      Gov["rollout.py / lineage.py / evidence.py / monitoring.py"]
      Art["model_artifact.py<br/>verified serving artifact"]
      Obs["observability.py / tracing.py"]
    end
    subgraph Durable["Durability adapters"]
      Snap["snapshot_contract.py"]
      Persist["persistence.py<br/>SQLite ControlPlaneStore"]
      PG["postgres_store.py<br/>PostgresControlPlaneStore + TenantScopedStore"]
      Ingest["ingestion.py<br/>event log, decision/outcome log, feature history"]
      Backup["backup.py<br/>SQLite online backup/verify/restore"]
    end
    subgraph Storage
      SQLite[(SQLite WAL files)]
      Postgres[(PostgreSQL optional)]
    end
    Studio --> CustAPI
    OpsUI --> OpsAPI
    SDK --> CustAPI
    CustAPI --> Sec
    OpsAPI --> Sec
    CustAPI --> State
    OpsAPI --> State
    State --> Rec
    State --> Rank
    State --> Exp
    State --> Gov
    State --> Art
    State --> Obs
    State --> Persist
    State --> Ingest
    Persist --> Snap
    PG --> Snap
    Persist --> SQLite
    Ingest --> SQLite
    Backup --> SQLite
    PG --> Postgres
```

### 3.2 Runtime processes and deployment topology

- **Default local topology:** one Python process (or separate customer and Ops processes) sharing an in-process `PlatformState`; each process opens its own SQLite files under `CAUSALSTREAM_STATE_DB_PATH`, `CAUSALSTREAM_INGESTION_DB_PATH`, `CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`, and (new) `CAUSALSTREAM_OUTCOME_DB_PATH`. The demo stack runs customer API on 8100 and Ops API on 8101 in the **same process** sharing one `PlatformState`.
- **Production templates:** Helm chart renders API/UI deployments, services, PDB, NetworkPolicy; Terraform defines ECS/ALB/RDS-style hardening validated statically. Neither wires PostgreSQL into the application tasks, configures shared state between Ops and customer services, or provisions the new SQLite backup job. Container build/apply remains unverified.
- **Optional PostgreSQL mode:** `open_control_plane_store` selects `PostgresControlPlaneStore` for a PostgreSQL DSN. It stores the same single JSON snapshot row with an optimistic revision guard. `TenantScopedStore` proves a separate RLS-protected `tenant_audit_events` table on real PostgreSQL (embedded test PostgreSQL run in this pass), but **no API handler uses it**, and the snapshot table itself is not tenant-partitioned/RLS-protected.
- **Ops ↔ Customer:** separate processes do **not** share live in-memory state. An Ops mutation (tenant creation, kill switch, rollout rollback) changes only the local process unless both processes share the same control-plane store and reload; no live multi-process invalidation exists.

## 4. Database and schema audit

### 4.1 Storage inventory

| Store | File / engine | Tables | Writer / transaction boundary | Tenant enforcement |
| :--- | :--- | :--- | :--- | :--- |
| Control-plane snapshot | SQLite `ControlPlaneStore` or PostgreSQL `PostgresControlPlaneStore` | SQLite: `control_plane_snapshot` (single row `id=1`). PostgreSQL: same plus `schema_migrations`, `tenant_audit_events` | One snapshot row per save; SQLite `BEGIN IMMEDIATE`; PostgreSQL `SELECT … FOR UPDATE`; checksum + revision guard | Snapshot contains all tenants in one JSON document; tenant filtering is application-level only. Tenant audit table has forced RLS in PostgreSQL. |
| Durable event log | SQLite `DurableEventLog` | `events`, `dead_letters`, `event_watermarks`, `replay_cursors`, `event_metrics` | `BEGIN IMMEDIATE` per batch; WAL + `synchronous=FULL`; one writer process | `tenant_id` predicate on every query; `UNIQUE(tenant_id, idempotency_key)`; DLQ `tenant_id`. |
| Decision / outcome ledger | SQLite `DurableDecisionOutcomeLog` | `decisions`, `outcomes`, `outcome_dead_letters`, `outcome_metrics` | Same | `UNIQUE(tenant_id, decision_id)`, `UNIQUE(tenant_id, idempotency_key)`; every query filtered by tenant. |
| Bitemporal feature history | SQLite `DurableFeatureHistory` | `feature_records`, `feature_dead_letters`, `feature_watermarks`, `feature_metrics` | Same | `UNIQUE(tenant_id, entity_id, feature_name, event_ts, available_at)`; every query filtered by tenant. |
| Backup sets (new) | Filesystem directory + `manifest.json` | n/a | Online backup API per DB; atomic temp-file replace; manifest fsync | Manifest stores basenames only; traversal/symlink/size/hash/integrity/count checks. |

### 4.2 Ingestion and ledger ERD

```mermaid
erDiagram
    EVENTS {
      INTEGER seq PK
      TEXT tenant_id
      TEXT event_id
      TEXT idempotency_key
      TEXT event_type
      REAL event_ts
      REAL available_at
      TEXT payload_json
      TEXT payload_sha256
      INTEGER is_late
    }
    EVENT_DLQ["dead_letters"] {
      INTEGER id PK
      TEXT tenant_id
      TEXT event_id
      TEXT reason
      TEXT raw_json
      REAL replayed_at
    }
    EVENT_WATERMARKS {
      TEXT tenant_id PK
      REAL watermark_ts
      REAL max_ingested_at
    }
    REPLAY_CURSORS {
      TEXT tenant_id PK
      TEXT consumer_name PK
      REAL last_event_ts
      INTEGER last_seq
    }
    EVENT_METRICS {
      TEXT tenant_id PK
      INTEGER accepted
      INTEGER duplicates
      INTEGER dead_lettered
      INTEGER late
    }
    DECISIONS {
      INTEGER seq PK
      TEXT tenant_id
      TEXT decision_id
      TEXT request_id
      TEXT user_id
      REAL decision_ts
      TEXT policy_id
      TEXT policy_version
      TEXT model_version
      TEXT selected_items_json
      TEXT propensities_json
      TEXT metadata_json
    }
    OUTCOMES {
      INTEGER seq PK
      TEXT tenant_id
      TEXT outcome_id
      TEXT idempotency_key
      TEXT decision_id
      TEXT request_id
      TEXT user_id
      TEXT item_id
      TEXT outcome_type
      REAL value
      REAL event_ts
      TEXT raw_sha256
    }
    OUTCOME_DLQ["outcome_dead_letters"] {
      INTEGER id PK
      TEXT tenant_id
      TEXT outcome_id
      TEXT reason
      TEXT raw_json
      REAL replayed_at
    }
    OUTCOME_METRICS {
      TEXT tenant_id PK
      INTEGER decisions_accepted
      INTEGER decisions_duplicates
      INTEGER decisions_dead_lettered
      INTEGER outcomes_accepted
      INTEGER outcomes_duplicates
      INTEGER outcomes_dead_lettered
    }
    FEATURE_RECORDS {
      INTEGER seq PK
      TEXT tenant_id
      TEXT entity_id
      TEXT feature_name
      TEXT value_json
      REAL event_ts
      REAL available_at
      TEXT value_sha256
      INTEGER is_late
    }
    FEATURE_DLQ["feature_dead_letters"] {
      INTEGER id PK
      TEXT tenant_id
      TEXT entity_id
      TEXT feature_name
      TEXT reason
      TEXT raw_json
      REAL replayed_at
    }
    FEATURE_WATERMARKS {
      TEXT tenant_id PK
      REAL watermark_ts
    }
    EVENTS ||--o{ EVENT_DLQ : "rejects"
    EVENTS }o--|| EVENT_WATERMARKS : "advances"
    DECISIONS ||--o{ OUTCOMES : "attributed by decision_id + event_ts window"
    OUTCOMES ||--o{ OUTCOME_DLQ : "rejects"
    FEATURE_RECORDS ||--o{ FEATURE_DLQ : "rejects"
```

Note: the ingestion SQLite files are deliberately independent; `decisions` and `outcomes` live in the same outcome DB, while `events` lives in the event DB. There is **no SQL foreign key across databases**; linkage is by tenant + string `decision_id`/`request_id` and validated in application queries.

### 4.3 PostgreSQL ERD (optional single-writer snapshot + RLS helper)

```mermaid
erDiagram
    SCHEMA_MIGRATIONS {
      TEXT version PK
      TIMESTAMPTZ applied_at
    }
    CONTROL_PLANE_SNAPSHOT {
      INTEGER id PK "CHECK id = 1"
      BIGINT revision
      INTEGER schema_version
      DOUBLE_PRECISION updated_at
      TEXT checksum
      TEXT payload
    }
    TENANT_AUDIT_EVENTS {
      BIGSERIAL id PK
      TEXT tenant_id
      TEXT event_key
      JSONB payload
      TIMESTAMPTZ created_at
    }
    CONTROL_PLANE_SNAPSHOT ||--o{ TENANT_AUDIT_EVENTS : "no FK; application-managed"
```

- Migrations `0001_control_plane.sql`, `0002_tenant_rls.sql` are embedded in `postgres_store.py` and mirrored under `deploy/postgres/migrations/`; a test asserts the copies match.
- `tenant_audit_events` has `UNIQUE(tenant_id, event_key)` and `(tenant_id, id)` index, forced RLS policy on `app.tenant_id`, and grants only to non-superuser `causalstream_app`. `TenantScopedStore` now binds `tenant_id` at construction and refuses cross-tenant calls.
- **Limitation:** the control-plane snapshot itself is a single row readable by the store role; RLS isolation of live state is not implemented. Migrations are forward-only; there is no down migration.

### 4.4 Index, constraint and query-path review

| Table | Access path | Index / constraint coverage | Finding |
| :--- | :--- | :--- | :--- |
| `events` | Tenant time-range/fetch, user filter, idempotency lookup | `UNIQUE(tenant_id, idempotency_key)`, `idx_events_tenant_time(tenant_id, event_ts, seq)`, `idx_events_tenant_user(tenant_id, user_id, event_ts)` | Covered for single-tenant time-window and user reads. Large cross-tenant maintenance/scans not benchmarked. |
| `decisions` / `outcomes` | Attribution lists up to 5,000 rows per tenant; user/type filters | `UNIQUE(tenant_id, decision_id)` / `UNIQUE(tenant_id, idempotency_key)`, `idx_decisions_tenant_user(tenant_id, user_id, decision_ts)`, `idx_outcomes_tenant_user(tenant_id, user_id, event_ts)` | `list_*` without user filter orders by `decision_ts`/`event_ts` with `tenant_id` filter; no composite `(tenant_id, decision_ts)` / `(tenant_id, event_ts)` index. Small local scale only; attribution is O(decisions × outcomes) in Python and capped at 5,000 each. |
| `feature_records` | PIT query `tenant_id, entity_id, feature_name`, `event_ts <= as_of_ts`, `available_at <= knowledge_ts` | `UNIQUE(tenant_id, entity_id, feature_name, event_ts, available_at)` plus `idx_features_pit(... event_ts, available_at, seq)` | Appropriate for PIT reads; correction versions with same `event_ts` and later `available_at` are supported. |
| `control_plane_snapshot` | Single-row load/save | Check `id=1`, revision + SHA-256 in row; optimistic guard in `save` | Simple and atomic per save, but whole-state snapshot rewrite is O(total state) and not multi-writer scalable. |
| `tenant_audit_events` | Per-tenant audit list/write with RLS | PK, unique `(tenant_id, event_key)`, `(tenant_id, id)` index, RLS policy | Good fit for proof helper; **not wired into API handlers**. |

### 4.5 Transaction, idempotency and race-condition behavior (current code)

1. **Per-store atomicity:** every durable ingestion batch runs in one SQLite `BEGIN IMMEDIATE` transaction; malformed rows go to the DLQ in the same transaction; metrics/watermarks commit atomically. WAL + `synchronous=FULL` are set on open.
2. **Idempotency:** identity keys are unique per tenant. Content is hashed and compared:
   - events: canonical payload + metadata hash (`payload_sha256`);
   - features: canonical value hash (`value_sha256`); identity is `(entity, feature, event_ts, available_at)`;
   - decisions: digest of normalized decision fields; outcomes: canonical outcome hash.
   Same identity + same content = duplicate; same key + different content = dead-letter conflict (never overwrites). Feature corrections use a later `available_at`, which is a different identity tuple by design.
3. **Cross-store atomicity is absent.** `ingest_events` mutates in-memory state, then writes the durable event log, then the outcome ledger. If a durable write fails after the in-memory mutation (or after the first store succeeds), the request returns 503 but the in-memory state/event IDs can remain changed; a retry may be treated as an in-memory duplicate and skip the missing ledger write. The control-plane snapshot has the same class of partial-failure gap: a failed snapshot save raises 503 but does not roll back the in-memory mutation (explicitly documented in prior tests/limitations). This is an open high-severity reliability finding (ARC-05).
4. **Multi-writer races:** SQLite snapshot save uses optimistic revision checking and raises 409 to a stale writer. That protects the **database** from lost updates, but the losing process still has its in-memory mutation and must reload. PostgreSQL snapshot uses a row lock and revision guard; no pooler or hot standby is tested. No shared multi-process runtime exists for Ops and customer APIs.
5. **Outcome attribution race:** reads are not in one cross-table transaction with new decision inserts; the ledger uses one SQLite connection per process behind an `RLock`, so a single process sees a consistent sequence. Multi-process writers are prohibited by the SQLite design.
6. **Process-local controls:** rate limits, failed-auth backoff, TOTP replay cache and quotas are per process, not shared via Redis; multiple processes would multiply limits.
7. **Decision writes during `rank()`:** when `outcome_db_path` is configured, a synchronous decision write happens before the rank response; an `IngestionError` returns 503 and a conflicting `request_id` returns 409. This fail-closed provenance behavior adds SQLite write latency and availability coupling to serving. Benchmarks in this pass ran with the outcome log disabled by default.

## 5. Data-flow diagrams

### 5.1 Serving and event-attribution flow (new wiring)

```mermaid
sequenceDiagram
    participant Client
    participant API as Customer API
    participant State as PlatformState
    participant Logger as OnlineExplorationLogger
    participant Outcome as DurableDecisionOutcomeLog
    participant Events as DurableEventLog
    Client->>API: POST /v1/rank (tenant, user, request_id)
    API->>State: rank(...)
    State->>Logger: log_decision (propensities, metadata)
    alt outcome log configured
      State->>Outcome: record_decisions(decision_id=request_id, policy/model/artifact metadata)
      Outcome-->>State: accepted/duplicate or conflict
      Note over State: conflict -> HTTP 409; store error -> HTTP 503
    end
    State-->>API: ranked items + propensities + request_id
    API-->>Client: 200 rank slate
    Client->>API: POST /v1/events (event_id, request_id/decision_id, item, type, value)
    API->>State: ingest_events(...)
    State->>State: validate, dedupe by event_id, update in-memory logger/drift
    State->>Events: append_events (client metadata + payload hash)
    State->>Outcome: record_outcomes (outcome_id=event_id, decision_id=request_id/rec)
    Outcome-->>State: accepted/duplicate/conflict summary; conflicts -> warning
    API-->>Client: 200 accepted + event_log/outcome_log summary
    Client->>API: POST /v1/ingestion/outcomes/attribution (ope scope)
    API->>State: outcome_attribution(...)
    State->>Outcome: attribute_outcomes (decision_id explicit else user/session, event-time window)
    API-->>Client: attributed rows + summary
```

### 5.2 Backup, verify and guarded restore flow

```mermaid
flowchart TD
    A["SQLite source files<br/>(state, events, features, outcomes)"] --> B["create_backup"]
    B --> C["sqlite3 online backup API<br/>→ temp file per source"]
    C --> D["PRAGMA journal_mode=DELETE<br/>PRAGMA integrity_check<br/>foreign_key_check<br/>table row counts"]
    D --> E["atomic os.replace → 00_<name>.sqlite"]
    E --> F["manifest.json<br/>format, created_at, SHA-256, size, tables"]
    F --> G["verify_backup<br/>safe basename, symlink/traversal checks,<br/>size, SHA-256, integrity, counts"]
    G --> H{"all checks pass?"}
    H -- no --> X["BackupError; restore refused"]
    H -- yes --> I["restore_backup<br/>target empty or --force; remove stale -wal/-shm/-journal"]
    I --> J["copy to temp → fsync → os.replace →<br/>re-hash + integrity + counts"]
    J --> K["verified restored directory"]
    subgraph Tests
      T1["WAL crash recovery: abrupt os._exit, committed rows recovered, uncommitted excluded"]
      T2["Tamper/truncate/traversal/overwrite refusal"]
      T3["Rollback drill: post-backup tenant removed by forced restore"]
    end
```

## 6. Backup, crash recovery, migration rollback and failure handling

- **Online backup:** `python -m causal_stream.backup backup --db … --output …` uses the SQLite backup API, converts each destination to rollback-journal mode, and records SHA-256, size, integrity, FK violations and table counts. It refuses a non-empty output directory.
- **Verification:** `verify --backup DIR` validates manifest format, safe basenames, duplicate entries, file existence/non-symlink, size, SHA-256, SQLite integrity, foreign keys and exact table counts. A tampered/truncated file, missing file or `../` manifest entry fails and blocks restore.
- **Guarded restore:** target must be new/empty unless `--force`; target cannot equal backup; stale `-wal`, `-shm`, `-journal` sidecars are removed for restored files; each copy is fsynced, checksum-verified, integrity-verified and count-verified. Tested overwrite refusal and forced restore.
- **WAL crash recovery (tested):** a subprocess writes 25 committed rows in WAL mode with autocheckpoint disabled and exits with `os._exit(0)`. Reopening recovers 25 rows; an online backup taken while another connection holds an uncommitted insert contains exactly 25 rows, no uncommitted row, and opens standalone in `journal_mode=delete`.
- **Rollback drill (tested):** after backup, a new tenant is persisted to the control-plane state DB; forced restore returns the database to the backed-up revision (`acme` present, `after_backup` absent). This is the supported rollback mechanism for SQLite data and is the documented substitute for down migrations.
- **Limits:** PostgreSQL is not backed up by this tool (must use native `pg_dump`/PITR; not executed here). Migrations are forward-only; no automatic down migration exists. The CLI is manual; no scheduled backup job is wired into Helm/Terraform.

## 7. Coupling, duplication, scalability, security and single points of failure

- **Fixed:** persistence↔PostgreSQL static cycle removed; durable stores are now closed on shutdown.
- **Remaining coupling:** `state.py` is a 5.8k-line god object with 18 direct dependencies; recommendation, governance, OPE, ingestion and auth orchestration share it. A service-boundary refactor is justified eventually but is high risk without new integration tests; not attempted in this pass beyond extracting the snapshot contract.
- **Duplicated logic:** SQLite and PostgreSQL snapshot validation previously duplicated hashing/decoding; now centralized in `snapshot_contract.py`. Ingestion stores each repeat small transaction/metrics helpers by design for independent files.
- **Scalability bottlenecks:** whole-state JSON snapshot writes; single-writer SQLite files; in-process Python scoring for full catalogs; `attribute_outcomes` in-memory join capped at 5,000 decisions/outcomes; synchronous SQLite decision write in `rank()` when enabled; process-local rate/quota counters; no queue/worker.
- **Security weaknesses:** see [SECURITY_RELIABILITY_AUDIT_20261225.md](SECURITY_RELIABILITY_AUDIT_20261225.md). Key architecture-specific issues: API-level tenant enforcement only for the snapshot; RLS helper unused; local process state trust; no KMS/HSM/SIEM/WORM; no external pen test.
- **Single points of failure:** one API process / one SQLite file per store; one shared `PlatformState` for Ops and customer in demo; no HA/failover; Ops process changes are not propagated to a separate customer process; backup is manual; no dead-letter replay daemon.
- **Provenance/version consistency:** canonical v1/v2 artifacts verify with 0 failures; decision rows now carry `logging_policy_id`, policy version `"1"`, model version, expected serving artifact digest and feature-contract hash in metadata; outcomes link via `decision_id`; Ops/Studio status shows ledger counts. **Not automatic:** no reconciliation job compares online logger vs durable ledger vs serving artifact after restart; outcome metadata is client-supplied only to keep retries stable; no cross-store version fencing. This is documented as a residual gap, not claimed as full provenance closure.

## 8. Technology decision records (summary)

Full ADRs are appended to [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) (ADR-014 to ADR-019). Summary of decisions against actual workload:

| Technology | Decision | Justification (actual workload) | Not introduced because |
| :--- | :--- | :--- | :--- |
| SQLite WAL | Keep for local single-host control plane and durable ingestion logs | Zero external dependency, ACID batches, online backup API, crash recovery tested, sufficient for single-process/team evaluation and deterministic demo | Not sufficient for shared multi-writer production; PostgreSQL path exists but single-writer snapshot |
| PostgreSQL | Keep optional single-writer snapshot + RLS proof helper; do not claim production DB | Optimistic revision guard and forced RLS helper tested on PostgreSQL 16.2; shared deployment needs migrations, pooler, HA, and tenant-row APIs first | No managed DB/pooler/HA in environment; no Docker/cloud apply |
| Object storage | Defer | Current artifacts are local verified files; no upload/retention/immutability service requirement implemented | Adds credentials, IAM, lifecycle and network dependency with no current feature consuming it |
| Redis | Defer | No cross-process cache/session/rate-limit requirement currently meets a real shared runtime; caches are process-local and correctly documented as such | Would introduce coherence/HA complexity before multi-process runtime exists |
| Kafka/Flink/Redpanda | Defer / blocked | No broker, consumer group or warehouse sink exists; SQLite event log + replay cursors covers single-host durable ingestion and DLQ replay | Operating a broker for unproven throughput is unnecessary infrastructure |
| Analytical storage (warehouse/lake) | Defer / research files only | Workload is small-to-medium local feature/PIT queries and offline research artifacts stored as verified JSON/Parquet/NumPy files; SQLite fits PIT reads with composite index | Distributed query/lakehouse not justified at current scale |
| FAISS / NumPy retrieval | Keep both optional adapters | Real 87,585-item MovieLens metadata benchmark showed exact NumPy recall 1.0 at ~1.9 ms p50; FAISS HNSW ~0.18 ms p50 but recall 0.047 on that benchmark, so no default replacement is justified | Defaulting to approximate index would trade away recall without proven tuning |
| PyTorch / NumPy rankers | Keep NumPy serving default; PyTorch models offline/optional | Serving must stay lightweight and deterministic; PyTorch DCN-MMoE validated offline but not wired into online serving | No GPU/online latency evidence or artifact parity for arbitrary models |
| Backup tool | Add stdlib SQLite CLI/module only | Covers all durable local stores with manifest/hash/integrity/restore guards and tests; no new dependency | PostgreSQL backup remains native-tool responsibility |

## 9. Architecture scorecard and unresolved risks

| # | Dimension | Score /100 | Evidence | Main gap |
| ---: | :--- | ---: | :--- | :--- |
| 1 | Modularity and coupling | 62 | Import graph 0 cycles; snapshot contract extracted; 30 modules | `state.py` god object (~5.8k lines, fan-out 18) |
| 2 | Schema and index design | 74 | Tenant-scoped unique keys, PIT composite index, event/user indexes, PG RLS table | Single JSON snapshot; outcome/decision tenant+time composite indexes missing; cross-DB joins absent |
| 3 | Transaction integrity and idempotency | 66 | `BEGIN IMMEDIATE`, content-hash conflict DLQ, optimistic revision guard, new tests | In-memory mutation not rolled back on persistence/durable failure; cross-store writes not atomic |
| 4 | Concurrency and multi-writer support | 35 | Single-process locks and per-store transactions | No shared Ops/customer runtime, no multi-writer state, process-local limits/backoff |
| 5 | Tenant isolation and authorization | 66 | API scope tests; PG RLS helper bound-tenant tests | RLS helper not wired into API; snapshot has no RLS; SQLite relies on SQL predicates; single-host |
| 6 | Backup, crash recovery and rollback | 72 | New backup CLI+tests: WAL crash, uncommitted isolation, tamper, traversal, overwrite refusal, rollback drill | No PostgreSQL backup/PITR; no scheduled/offsite backup; no HA failover |
| 7 | Migrations and schema evolution | 58 | Two mirrored PostgreSQL migrations, auto-apply pending, idempotence tests | Forward-only, no down migrations; recovery relies on backup/restore; no migration for local store files beyond open-time `CREATE IF NOT EXISTS` |
| 8 | Security posture | 64 | Prior security review + new backup guards; Bandit 0 medium/high; default deps clean | No external pen test; missing SSO/KMS/SIEM/WORM; local auth/rate-limit state; see security audit |
| 9 | Scalability and performance | 45 | Post-audit final 10K two-stage P50 5.98 ms / P99 13.75 ms (range across pass reruns 5.68–9.19 / 11.67–16.29 ms); 87K vector metadata benchmark; prior load logs | Stress P99 ~15 s on shared VM; full Python pipeline slow; single writer; no fixed-hardware SLO |
| 10 | Provenance and version consistency | 82 | 11 artifacts/22 manifests/34 dataset hashes/98 code hashes verified, 0 failures; decision→outcome link and metadata | No automatic cross-store reconciliation or artifact-digest enforcement on read; canonical final is synthetic |
| 11 | Observability and operations | 72 | JSON access logs, W3C trace/OTLP bridge, `/readyz`, Ops status with outcome counts | No deployed collector, alert routing, SIEM export or SLO dashboards; outcome DLQ has no triage UI/API |
| 12 | Deployment readiness | 62 | Helm lint/template (426 lines), Terraform fmt/validate pass; TLS hardening in Terraform | No Docker build/scan, no cloud/K8s apply, no PostgreSQL/backup wiring in deploy, no shared state |
| | **Architecture score (unweighted)** | **63** | Sum 758 / 12; self-assessed | **Not production-ready** |

### Unresolved architecture and database risks (ordered)

1. **ARC-05 (High, open):** failed control-plane/durable write does not roll back in-memory mutation; retry can skip missing outcome write after partial failure.
2. **ARC-06 (High, open):** single-writer snapshot and no shared multi-process runtime; Ops and customer services can diverge; no HA/failover or connection pooling.
3. **ARC-07 (High, open):** tenant RLS helper is not wired into API handlers; the snapshot is not tenant-isolated at the database layer.
4. **ARC-08 (Medium, open):** PostgreSQL backup/PITR and migration rollback are not implemented by the product; forward-only migrations only.
5. **ARC-09 (Medium, open):** outcome dead letters have no list/replay endpoint or UI; operators see counts/warnings only.
6. **ARC-10 (Medium, open):** `state.py` maintainability/coupling and synchronous ledger write in the serving path.
7. **ARC-11 (Medium, open):** no background ingestion/outbox worker; DLQ replay and cleanup require explicit API/operator calls.
8. **ARC-12 (Medium, open):** process-local rate limits, quotas, TOTP replay and backoff; no shared state service.
9. **ARC-13 (Low, open):** `backup.py` coverage is 76% (main paths, copy-failure and replace-failure rollback tested; rare rollback-failure branches untested); no offsite/retention/encryption policy.
10. **ARC-14 (Low, open):** schema/migration provenance is split between embedded SQL and migration files (tests keep them identical) and two ingestion-store indexes needed for large cross-tenant/admin scans are absent.

## 10. Reproducible verification ledger

| Check | Result | Evidence |
| :--- | :--- | :--- |
| `uv lock --check` | Exit 0, 130 packages resolved | `uv_lock_check.log` |
| `ruff check src tests benchmarks` | All checks passed | `ruff_check.log` |
| `ruff format --check src tests benchmarks` | 71 files formatted | `ruff_format.log` |
| `mypy src/causal_stream` | Success, 31 files | `mypy.log` |
| `bandit -r src/ -ll` | Exit 0, 0 medium/high, 2 low pre-existing lows reported | `bandit.log` |
| Full `pytest` with embedded PostgreSQL (final post-audit rerun) | **487 passed, 1 skipped, 88.61% branch coverage** | `pytest_coverage.log` |
| `benchmarks/run_bench.py` | Exit 0; PIT 2.6664 vs leaky 8.5424; final P50 5.98 ms / P99 13.75 ms (range across pass reruns 5.68–9.19 / 11.67–16.29 ms) | `benchmark.log` |
| `research/benchmarks/verify_artifacts.py` | 11 artifacts, 22 manifests, 34 dataset hashes, 98 matching code hashes, 0 failures | `verify_artifacts.log` |
| Backup tests + CLI demo | **3 tests pass** (incl. injected copy/replace rollback); backup/verify/restore CLI exit 0 | `backup_cli_*.json`, `tests/test_backup.py` |
| Outcome integration test | Passes: rank→events→attribution, live/restart replay (200), changed payload conflict (DLQ/409), envelope-only conflict, attribution cap/filter, scope denial, Ops status | `tests/test_outcome_integration.py` |
| Import graph | 30 modules, 43 edges, cycles: none | `import_graph.log` |
| Frontend Studio typecheck/build | Exit 0; build 3.42 s | `frontend_typecheck.log`, `frontend_build.log` |
| Helm lint/template; Terraform fmt/validate | Exit 0; 426 rendered lines; valid config | `helm_lint.log`, `helm_template.yaml`, `terraform_validate.log` |
| Browser acceptance fresh demo stack | Chromium 17/17, Firefox 17/17 | `browser_chromium_acceptance.log`, `browser_firefox_acceptance.log` |

**Assessment:** the architecture is coherent for a single-host integrated product, and the three fixed defects materially improve data integrity and feature truthfulness. It is still **not production-ready**; classification and support boundaries are in [FINAL_RELEASE_RECOMMENDATION_20261225.md](FINAL_RELEASE_RECOMMENDATION_20261225.md).
