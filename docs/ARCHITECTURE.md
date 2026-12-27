# CausalStream Architecture

Date: 2026-12-24. This document reflects the integrated local release on branch `v1.0-rc1-source` (baseline `9e9d06b`, recommendation fix and research harness `7a49768`, final local commits). See `ARCHITECTURE_DECISIONS.md` for decision records.

## 1. System context

```
Customer browser (Studio) ──┐
Customer services/API     ──┼──► Customer API (FastAPI, /v1) ──► PlatformState
                            │                                      ├─ config/state models (in-process)
                            │                                      ├─ SQLite snapshot (single host)
                            │                                      ├─ optional SQLite durable ingestion/features
                            │                                      └─ audit JSONL + evidence signing
Ops browser (Ops console) ──┴──► Internal Ops API (/v1/ops, separated key + TOTP) ──► PlatformState
```

The system is intentionally a single-process control plane for local evaluation. Shared multi-replica storage, brokers, identity providers and cloud infrastructure are external dependencies, not part of this diagram.

## 2. Code map

| Layer | Files | Responsibility |
| :--- | :--- | :--- |
| Customer HTTP | `src/causal_stream/api.py` | Auth, scopes, middleware, request models, all `/v1` routes |
| Internal HTTP | `src/causal_stream/internal_api.py` | Ops auth/TOTP/backoff, health, tenants, kill switch, audit, evidence verification |
| State and orchestration | `src/causal_stream/state.py` | Tenant state, ranking, OPE, evidence, policy approval, recommendation and experiment orchestration, durable store wiring |
| Recommendations | `src/causal_stream/recommendation.py` | Catalog/user profiles, candidate sources, scoring, constraints, re-ranking, preview, evaluation, templates |
| Experimentation | `src/causal_stream/experimentation.py` | SRM, sequential tests, CUPED, segments, switchback, power, reports |
| Durable ingestion | `src/causal_stream/ingestion.py` | Durable event log, DLQ/replay, decisions/outcomes, bitemporal feature history |
| Security helpers | `src/causal_stream/security.py` | OIDC verification, TOTP replay guard, rate limits/backoff helpers, CSV sanitization, secret helpers |
| Persistence | `src/causal_stream/persistence.py` | SQLite snapshot serialization/restore |
| Causal/ranking baseline | `recsys_ranker.py`, `retrieval.py`, `model_artifact.py`, `rollout.py`, `lineage.py`, `audit.py` | Existing ranking, OPE, artifact, rollout and lineage subsystems |
| C++ streaming ring | `cpp_engine/lockfree_ring.hpp`, `ring_c_api.cpp` | Zero-allocation ring buffer and ctypes bridge |
| Studio | `frontend/` | Customer UI (Overview, Features & Streams with catalog management, Rankers & Retrieval, Recommendations, Experiments & OPE, Rollout & API Keys); scope-gated controls |
| Ops | `frontend-ops/` | Internal UI (Overview, Tenants, Stream Health, Kill Switch & Audit); separate auth |
| Shared frontend design | `frontend/src/index.css`, `frontend-ops/src/index.css`, `components/ui.tsx`, both `tailwind.config.js` | Flat graphite panels, 6 px radii, underline tabs, sentence-case labels, focus-visible, reduced motion, skip link |
| Browser acceptance | `frontend/e2e/acceptance.mjs` | Repeatable Playwright flow against live Studio, API and Ops (syntax checked; local Chromium blocked by missing system library; equivalent flow passed in cloud browser) |
| Benchmarks | `benchmarks/` | Core, OPE validation, recommendation and synthetic recsys evaluation artifacts |
| Isolated research | `research/autoresearch/` | Adapted Karpathy Autoresearch loop: baseline config, fixed seeds/splits, immutable `results.tsv`, accepted/rejected summary. Not a runtime dependency |

## 3. Recommendation serving path

1. **Configuration resolution** — an experience ID selects a validated immutable config record; otherwise the tenant default/active strategy is used. Stored configs are parsed back into `RecommendationExperienceConfig`.
2. **Eligibility and visibility** — catalog items are filtered by constraints; interaction events are read with `event_ts <= as_of_ts` and `knowledge_ts` bounds; user profile uses recent, recency-weighted visible interactions and explicit context.
3. **Candidate retrieval** — sources such as `two_tower`, `item_item`, `content`, `popularity`, `trending` and `cold_start` generate candidates with source quotas and weights. A popularity fallback is recorded explicitly when no candidate source yields items.
4. **Hard constraints** — exclusions, blocked categories/sellers, price, availability, eligibility, sponsored caps and per-category/seller limits apply before scoring.
5. **Ranking** — multi-objective weighted score combines relevance, business predictions, quality, freshness, popularity and novelty. `RecommendationEngine._available_objective_weights` renormalizes weights over signals that are actually available on the profile; missing business predictions remain zero and are labelled.
6. **Re-ranking** — optional MMR/XQuAD diversity, novelty/freshness controls and repeat suppression produce the final ordered slate. Repeat suppression removes only positively consumed items (`profile.recent_items`), not impressed items.
7. **Response and provenance** — the response includes rank, item, score, components, contributions, source, constraints applied, fallback status, model version, artifact digest, policy identity and funnel/source statistics. Explanations state that predicted scores are not incremental outcomes.
8. **Feedback** — impression/click/conversion/purchase/skip events are submitted to `/v1/events`; event ingestion joins rewards to logged decisions and can feed durable event and feature stores. Preview calls do not claim to log impressions; callers must log real exposures.

## 4. Persistence model

- **Snapshot store** (`PlatformState` + optional `persistence.py` SQLite file): tenants, keys, catalog, policies, policy versions, OPE reports, audit, recommendation experiences/evaluations, rollout, feature contracts and related state. Writes are coordinated by the in-process state lock. It is a single-host store.
- **Durable ingestion store** (`DurableEventLog`, optional SQLite path): append-only event rows, idempotency/dedup, offsets/sequence, dead letters and replay. It is configured through environment and exposed through ingestion status/DLQ/replay APIs.
- **Durable feature history** (`DurableFeatureHistory`, optional SQLite): bitemporal feature records, availability/correction records and feature dead letters with point-in-time queries. When not configured, APIs report disabled status instead of pretending to be durable.
- **Audit** — hash-chained JSONL audit file plus in-memory/exported views; optional signed evidence bundles.
- **Restart behavior** — tests verify recommendation experiences and evaluations restore from the SQLite snapshot; durable event/feature stores survive restart in the same file.

## 5. Security boundaries

- Customer API and Ops API have separate apps, credentials and middleware.
- Tenant scope checks and optional OIDC bearer authentication gate Customer routes; Ops requires its own key and optional TOTP.
- Body size limits and rate limiting run before route handling; failed auth is backed off and audited.
- Cross-tenant IDs are rejected; tenant isolation tests cover recommendation overview, evaluation, event ingestion and evidence boundaries.
- Production identity, network isolation, KMS, SIEM and shared RLS are outside this local boundary and remain blockers.

## 6. Deployment topology

Local development runs the Customer API on port 8100, Ops API on 8101, Studio Vite on 3001 (reserved preview port) and Ops Vite on 5274. For a live cross-surface demo, both APIs run in one process with a shared `PlatformState`; separate uvicorn processes do not share mutations. Helm and Terraform templates exist in `deploy/`; Docker image definition exists in `Dockerfile`. None of these templates has been applied or freshly validated in this VM because the tools and target infrastructure are absent.

## 7. Frontend build and state gating

- Both frontends use React, TypeScript, Tailwind, Vite, Recharts and TanStack Table. Vite `manualChunks` splits react, charts, table and vendor code so no chunk exceeds 500 kB (largest is the shared charts chunk at ~324 kB).
- Studio fetches caller scope metadata from `/api/v1/overview` to derive `canAdmin`, `canOpe`, `canFeatures` and `canEvents`. Controls are hidden or disabled with notices when the scope is absent; the API enforces scopes and returns 403.
- Ops is a separate SPA and build (`frontend-ops/`) with its own API proxy and credential; customer keys are rejected.
- Table horizontal overflow stays inside local `overflow-x-auto` wrappers, so page body width does not exceed 390 px on mobile.

## 8. Production uplift addendum (2026-12-25)

This addendum covers the 2026-12-25 uplift from baseline `d32709d`. It adds interfaces
and deployment hardening; it does not change the recommendation, ranking or causal
scoring logic, and it does not change the frozen protocols or evidence.

### 8.1 Persistence boundary

```
PlatformState / StateStore
   ├─ SQLite ControlPlaneStore      (default local single-host, unchanged)
   └─ PostgreSQL PostgresControlPlaneStore  (optional extra, single-writer snapshot)
         └─ tenant_audit_events table with FORCE RLS + causalstream_app role
```

- `src/causal_stream/persistence.py` exposes `open_control_plane_store(target)` and a
  shared `decode_snapshot_row`; SQLite behavior, error messages, checksum and revision
  guard are preserved. `StateStore(state_db_path=...)` accepts either a file path or a
  `postgresql://` DSN; status output adds a `backend` field (`sqlite`, `postgresql`, or
  `None`).
- `src/causal_stream/postgres_store.py` implements the same `load`/`save`/`close`
  contract using `SELECT ... FOR UPDATE` and an optimistic revision guard, so a stale
  writer receives `PersistenceConflict` (HTTP 409) instead of overwriting newer state.
  Migrations live in `deploy/postgres/migrations/` and are embedded for wheel/container
  use (a test asserts byte parity). With `auto_migrate=True`, the store checks
  `schema_migrations` and applies any pending migration, not only the first.
- `TenantScopedStore` sets transaction-local `app.tenant_id` and reads/writes
  `tenant_audit_events` under forced row-level security. The application login role
  inherits from the NOLOGIN `causalstream_app` role, which is not superuser, not table
  owner, and has no `BYPASSRLS`. Pass `tenant_id=...` to bind a store instance to the
  authenticated tenant; a different tenant id then raises `PermissionError` before
  SQL runs. An unbound helper accepts any valid tenant id, so callers must use an
  authenticated tenant id. The helper is not yet wired into API handlers.
- **Limit:** the control-plane snapshot is still one global JSON row and the store is
  single-writer. Two active processes sharing it can conflict; it is not wired into
  Helm/Terraform and does not make multi-replica or Ops→Customer shared governance
  safe. Existing SQLite ingestion/feature stores are unchanged. See
  `docs/PRODUCTION_PERSISTENCE.md`.

### 8.2 Observability and trace context

- `src/causal_stream/tracing.py` is a zero-dependency W3C Trace Context parser/formatter
  with an optional OTLP/HTTP JSON exporter (stdlib `urllib`, background bounded queue,
  short timeout, failure isolation).
- `install_request_observability` creates one SERVER span per request, continues a valid
  incoming `traceparent` or starts a new trace, echoes `traceparent`/`tracestate`, and
  adds `trace_id`, `span_id`, `trace_flags`, `trace_sampled` to JSON access logs.
  Future-version `traceparent` values keep only the sampled flag bit, so unknown flags
  cannot break response formatting. Application shutdown flushes queued spans and stops
  the exporter worker. `CAUSALSTREAM_TRACING=0` disables tracing. Exporter configuration
  uses `CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT` (or standard `OTEL_EXPORTER_OTLP_*`).
- Spans contain only method, route template, scheme, status, request id and error type
  (no request bodies, query strings, credentials or raw user identifiers). The customer
  API wraps `/v1/rank` and `/v1/recommendations/preview` in INTERNAL child spans.
- **Limit:** no collector, alert routing or SLO dashboards are deployed; export overhead
  under load is not measured. See `docs/LOAD_AND_RELIABILITY_REPORT.md`.

### 8.3 Retrieval and causal interfaces

- Retrieval remains the optional FAISS adapter behind the `EmbeddingBackend` protocol
  with vectorised exact NumPy as the default (`retrieval_backends.py`). No new runtime
  framework was added.
- Causal OPE runtime estimators (`recsys_ranker.py`) now have a reproducible reference
  fixture against Open Bandit Pipeline (`research/benchmarks/run_ope_fixture_reference.py`,
  `tests/test_ope_fixture_reference.py`); the optional `obp` package is never imported by
  runtime code.

### 8.4 Deployment artifacts

- `deploy/terraform/` now requires an ACM certificate (HTTPS only; HTTP redirects), drops
  invalid headers, disables ECS Exec by default, removes tenant keys from the Ops task,
  pins Fargate platform 1.4.0, runs containers with read-only root filesystems, adds VPC
  Flow Logs, optional KMS log encryption and ALB access logs, and narrows security-group
  egress. Residual limits: TCP 443 egress is still open through NAT, no WAF, single NAT,
  single task per component, and no PostgreSQL wiring.
- `deploy/helm/causalstream/` uses `/readyz` readiness, explicit namespace, no service
  account token automount, per-component NetworkPolicy, and a PDB when replicas > 1.
  Replicas remain 1 because state is process-local.
- `deploy/load/` contains the k6 read/rank workload and a seeded local target. It is a
  measurement harness, not a production server.
- Reference decisions for all 21 open-source repositories are recorded in
  `docs/OPEN_SOURCE_REFERENCE_INTEGRATION.md` and pinned in `research/references.lock.json`.

## 9. Architecture and product audit addendum — 2026-12-25

The full reverse-engineered architecture, database ERDs (SQLite ingestion/feature/outcome
schemas, control-plane snapshot, PostgreSQL RLS/audit tables), findings ARC-01..ARC-14 and
evidence ledger are in [`ARCHITECTURE_DATABASE_AUDIT_20261225.md`](ARCHITECTURE_DATABASE_AUDIT_20261225.md).
Technology choices are recorded in ADR-014..ADR-019; competitive/product evidence is indexed
in [`AUDIT_AND_RELEASE_CERTIFICATION_20261225.md`](AUDIT_AND_RELEASE_CERTIFICATION_20261225.md).

### 9.1 New and changed modules

| Module | Role |
| :--- | :--- |
| `snapshot_contract.py` (new) | Shared control-plane snapshot codec/validation contract; removes `persistence ↔ postgres_store` import cycle. |
| `backup.py` (new) | Online SQLite backup, manifest SHA-256/table counts/integrity verify, guarded restore CLI (`python -m causal_stream.backup`). |
| `ingestion.py` | `DurableDecisionOutcomeLog` wired; content-hash conflict detection in event/feature/decision/outcome appends; dead-letter rows for conflicting reuse; additive `conflicts` counters. |
| `state.py` | `outcome_db_path`/env initialization; rank decision write (409 on conflict); outcome event rows; `attribute_outcomes`; event/outcome conflict warnings; Ops/Studio status; `close()` closes all durable stores. |
| `api.py` | `EventIn.decision_id`; `OutcomeAttributionRequest`; `POST /v1/ingestion/outcomes/attribution` (`ope` scope). |
| `frontend/src/types.ts`, `featuresTab.tsx` | Optional `outcome_log` status type; decision/outcome ledger stat strip and unconfigured notice in Features & Streams. |

### 9.2 Decision → outcome → attribution flow (new wiring)

```mermaid
flowchart LR
    R["POST /v1/rank<br/>or recommendation preview"] --> D["rank() decision<br/>decision_id=request_id"]
    D --> OD[("DurableDecisionOutcomeLog<br/>decisions table")]
    D --> RESP["HTTP response<br/>request_id / slate / propensities"]
    RESP --> CL["Client logs events"]
    CL --> E["POST /v1/events<br/>event.outcome_type, decision_id"]
    E --> EL[("DurableEventLog<br/>events + dead letters")]
    E --> OO[("DurableDecisionOutcomeLog<br/>outcomes table")]
    OO --> AT["POST /v1/ingestion/outcomes/attribution<br/>(ope scope)"]
    OD --> AT
    AT --> SUM["Attribution summary<br/>matched / unmatched / repeated"]
    OD --> ST["GET /v1/ingestion/status<br/>GET /v1/ops/ingestion"]
    OO --> ST
    ST --> UI["Studio Features & Streams<br/>Ops API totals"]
```

### 9.3 Storage and transaction boundaries

| Store | File / mode | Write boundary | Transaction / crash behavior | Main limits |
| :--- | :--- | :--- | :--- | :--- |
| Control-plane snapshot (`persistence` / optional `postgres_store`) | SQLite file or one-row PostgreSQL snapshot | Single writer | Snapshot update guarded by revision/checksum; per-connection WAL+FULL on SQLite | Whole-state snapshot, process-local in-memory state not rolled back on failed write; RLS helper not wired into API |
| `DurableEventLog` | SQLite `event_log_path` | Single writer per DB file | Batched transaction; per-row idempotency/content conflict; DLQ | Separate DB from outcome ledger/snapshot; no outbox |
| `DurableFeatureHistory` | SQLite `feature_history_db_path` | Single writer per DB file | Batched transaction; PIT query index; DLQ | Same cross-store limits |
| `DurableDecisionOutcomeLog` | SQLite `outcome_db_path` | Single writer per DB file | Batched/committed transaction per call; content-hash conflict → dead letter; decision conflict HTTP 409; synchronous per-rank commit when enabled | Outcome/decision dead letters counted but no list/replay endpoint; events and outcomes not atomic together |
| C++ ring | In-process memory / optional native bridge | SPSC/MPMC | N/A to SQLite transactions | Optional acceleration; separate from Python persistence; not re-benchmarked this pass |

**Failure-mode change:** a durable decision conflict now fails the request (HTTP 409) rather than
returning a decision whose persisted provenance differs; event/outcome conflicts return 200 with
DLQ counts and warnings. A failed durable event/outcome write after in-memory interaction
mutation can still leave memory ahead of storage (open BLK-04).

### 9.4 Verified architecture properties (2026-12-25)

- Import graph: 30 modules, 43 edges, 0 cycles.
- Tests: **487 passed, 1 skipped, 88.61% branch coverage** including embedded PostgreSQL.
- Backup/restore: SHA-256 manifest, table counts, integrity checks, WAL crash/uncommitted/
  tamper/traversal/overwrite guards and failed-restore rollback drill pass (manual CLI).
- Browser acceptance: Chromium 17/17, Firefox 17/17 on fresh demo stack (rerun on post-audit code).
- **Post-change independent audit follow-up (same day):** live-path events now use full envelope identity digests with a client-timestamp provenance flag and durable-store classification, so changed envelope fields under one `event_id` dead-letter in-process and after restart; identical rank retries replay a stored response (200) and changed client payloads return 409 (`decision_ts` excluded from decision identity); restore stages/validates all files before an apply-with-rollback swap, and injected copy/replace failures preserve the previous target and sidecars; outcome attribution rejects scans above `max_scan_rows=5000` explicitly and accepts `not_interested`. Regression tests: `tests/test_outcome_integration.py`, `tests/test_ingestion.py`, `tests/test_backup.py` (full suite above).
- Real limits unchanged: single-host SQLite, no shared multi-writer runtime/HA, app-only
  tenant isolation in API, no deployed collector/SIEM/KMS, weak real-data ranking quality.
