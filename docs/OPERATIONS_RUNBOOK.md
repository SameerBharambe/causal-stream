# Operations Runbook

Date: 2026-12-24. Scope: local/single-host deployment and operational procedures. Production multi-replica runbooks depend on external infrastructure choices.

## 1. Service startup and health

| Service | Typical port | Health/check |
| :--- | :--- | :--- |
| Customer API | 8100 (demo) | `GET /healthz`; authenticated `GET /v1/overview` |
| Ops API | 8101 (demo) | `GET /healthz`; authenticated `GET /v1/ops/health` |
| Studio Vite | 3001 (reserved preview port) / 5173 | HTTP 200; `/api` proxied to Customer API |
| Ops Vite | 5274 / 5174 | HTTP 200; `/ops-api` proxied to Ops API |

**Retrieval index health:** authorized Ops staff can inspect `GET /v1/ops/methods` and `GET /v1/ops/retrieval` (or the Ops **Models & Indices** tab). A tenant without a loaded retrieval index reports `configured: false`; index age comes from the artifact build timestamp and is not a synthetic liveness metric. An empty or stale index is a configuration issue, not an outage signal by itself.

**Shared state for a live cross-surface demo:** the Customer API and Ops API must use one shared `PlatformState` instance (one FastAPI app or a shared factory in one process with both apps/ports). Separate `uvicorn` processes with only `CAUSALSTREAM_STATE_DB_PATH` do not share live mutations; they load a snapshot at start and overwrite it on writes. For browser acceptance on 2026-12-24, both APIs were served by one local launcher process on ports 8100 and 8101, and Studio and Ops Vite builds were served on the reserved port 3001 one at a time (the cloud browser permits only the reserved preview port). Check logs after start; a 200 on `/healthz` does not prove authentication or recommendation availability.

## 2. Important environment variables

| Variable | Use |
| :--- | :--- |
| `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` / `_KEY_ID` | HMAC evidence binding |
| `CAUSALSTREAM_MODEL_ARTIFACT_DIR` | Verified serving artifact directory; missing/tampered fails closed |
| `CAUSALSTREAM_AUDIT_LOG_PATH` | Hash-chained audit JSONL path |
| `CAUSALSTREAM_STATE_DB_PATH` | Control-plane snapshot: SQLite file for local single-process dev, or PostgreSQL DSN for shared control plane |
| `CAUSALSTREAM_TENANT_DATA_DSN` (or `CAUSALSTREAM_TENANT_RLS_DSN`) | Restricted PostgreSQL role with `NOBYPASSRLS`, not superuser/owner: mirrors decisions, outcomes, catalog items, interaction events and feature records into migration 0004 forced-RLS tenant tables (decision + audit + outbox and outcome + outbox are atomic). Uses a bounded `psycopg_pool.ConnectionPool` (`min_size=1`, `max_size=4`, `timeout=5s`, `check=ConnectionPool.check_connection`; single-connection fallback if the pool package is absent). Required for PostgreSQL serving; SQLite/in-memory remains local single-process dev only. Write failures return 503, increment `tenant_data_write_errors`, and make `/readyz` / audit integrity fail |
| `CAUSALSTREAM_INGESTION_DB_PATH`, `CAUSALSTREAM_FEATURE_HISTORY_DB_PATH` | Durable event log and feature-history SQLite files |
| `CAUSALSTREAM_MAX_BODY_BYTES` | Request body cap |
| `CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE`, `CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE` | Per-client-address limits |
| `CAUSALSTREAM_AUTH_FAILURE_THRESHOLD`, `_WINDOW_SECONDS`, `_BACKOFF_BASE_SECONDS`, `_BACKOFF_MAX_SECONDS` | Failed-auth backoff per client address |
| `CAUSALSTREAM_OIDC_ISSUER`, `_AUDIENCE`, `_JWKS_JSON`, `_JWKS_URL`, `_HMAC_SECRET`, `_ALLOW_INSECURE_HTTP`, `_LEEWAY_SECONDS` | Optional local OIDC verification |
| `CAUSALSTREAM_REQUIRE_SEPARATION_OF_DUTIES` | Enforce creator ≠ approver |
| `CAUSALSTREAM_OPS_API_KEY`, `CAUSALSTREAM_OPS_TOTP_SECRET` | Ops auth |
| `VITE_API_PROXY_TARGET`, `VITE_OPS_PROXY_TARGET`, `VITE_ALLOWED_HOSTS` | Vite dev/preview proxy targets and allowed preview hosts |

Never commit secrets. Use a secret manager in real deployments.

## 3. Backup and restore (local SQLite)

1. Stop writes or take a consistent SQLite backup using SQLite backup tooling/checkpointing; do not copy a live WAL database without its `-wal`/`-shm` files.
2. Back up audit JSONL separately; it is append-only and hash-chained.
3. To restore, place the snapshot file and durable store files in a consistent set and start the service; verify tenants, keys, policies and recommendation experiences via API.
4. This procedure is single-host only and does not provide HA or point-in-time recovery guarantees.

## 4. Rate limits, auth failures and abuse

- 429 means the per-client-address window or failed-auth backoff was exceeded; wait for the window/backoff to reset or investigate the client. Limits and backoff are per process, keyed by trusted peer/proxy-derived address (not by the presented key), and reset on restart.
- Repeated failed auth triggers temporary backoff and audit entries (`auth.failed`, `auth.ops_failed`). Rotating invalid keys from one address does not bypass backoff. Correlate with audit/logs.
- 413 means request body exceeds the configured cap; check payload sizes and the body-limit env.
- For OIDC failures, verify issuer/audience/JWKS/expiry and that HTTPS is used for JWKS unless explicitly local.

## 5. Durable ingestion and DLQ operations

1. Check `/v1/ingestion/status`. If `enabled:false`, durable backend is not configured; do not treat ingest as durable.
2. List dead letters with `GET /v1/ingestion/dead-letters?scope=events` (or `features`); inspect reason/payload and tenant boundaries.
3. Fix upstream data and replay through `POST /v1/ingestion/dead-letters/replay?scope=events` (or `features`). Consumer cursor replay is `GET /v1/ingestion/replay?consumer=...`. Replay is idempotent; confirm dead-letter count decreases and status counters advance.
4. Feature-history dead letters and point-in-time queries follow the same pattern. Never rewrite history; submit corrections with new event/available times.

## 6. Recommendation and catalog operations

- Manage catalog items in Studio **Features & Streams** (admin key) or `POST /v1/catalog/items` (batch 1–1000). Read-only keys can list items.
- Preview does not log impressions or update recommendation history. When a restricted PostgreSQL tenant-data DSN is configured, preview persists its decision record, audit row and outbox row atomically in one transaction. Ensure the serving client logs real exposures/outcomes to `/v1/events`.
- Evaluation report status `SYNTHETIC` vs `OBSERVED_OFFLINE` matters: check `users_evaluated`, `users_available` and data volume before acting.
- If preview returns a fallback slate, inspect profile interaction history and catalog eligibility. Cold-start and no-candidate cases are explicit.
- If evaluation errors 422, check catalog readiness and request bounds; the API validates. The UI surfaces detail messages.
- On the corrected 2026-12-24 synthetic homepage benchmark (seed 42, 60 users/120 items, full-truth IDCG), the engine scores NDCG@10 **0.2222** vs cosine 0.1725 and popularity 0.0356. Canonical 5-seed temporal validation: `engine_rank` 0.1702 vs cosine 0.1251; locked final test: `engine_rank` 0.2081, relevance-only 0.2309, cosine 0.1879, popularity 0.0408. This is synthetic only; cold-start and calibration are weak, and the objective-weight conflict between validation and multi-item labels is unresolved. Do not tune production on synthetic results; evaluate on tenant data first. See `BENCHMARK_REPORT.md` and `RECOMMENDATION_BENCHMARK_RECONCILIATION.md`.
- Read-only keys should see disabled mutation controls; if they can act, treat it as a defect and check API scope returns 403 directly.

## 7. Kill switch, audit and rollout

- Engage kill switch for a tenant or globally according to incident policy; ranking returns deterministic fallback. In Ops **Kill Switch & Audit**, confirm the tenant switch state and check the audit log entry after engage/release.
- Use the audit action filter (for example `kill_switch`) to narrow large audit sets; export JSON/CSV for incident records. JSON entries carry `prev_hash`/`entry_hash` for chain checks.
- Evidence verification accepts a raw bundle JSON document; empty or malformed JSON is rejected before the API call. A valid signed bundle verifies signature and binding.
- Never bypass the promotion gate to advance traffic. Rollback/reset requires a reason and is audited. Key rotation: create a new scoped key, deploy clients, revoke old key, verify audit.

## 8. Monitoring and limits

- Use Ops **Stream Health**, tenant overview metrics, drift/PSI/ECE/CTR/latency and alerts.
- No Prometheus/OTLP/SIEM export exists in this release; observability beyond the UI/API is an external integration.
- No shared rate-limit state, database HA, autoscaling or production SLO certification exists. Escalate infrastructure gaps before production use.

## 9. Structured logs, request correlation and readiness (2026-12-24)

- Both Customer and Ops APIs write one JSON object per request to stderr with `ts`, `level`, `service`, `event`, `request_id`, `method`, `path`, `status`, `latency_ms`, `peer_hash` and (on failure) `error_type`. Query strings, request bodies, API keys, raw client IPs and exception messages are not logged. Health and readiness probes are excluded.
- Clients may send `X-Request-ID` (printable ASCII, 1–128 chars, no spaces); otherwise the API generates one. The same value is returned in the response header, including 4xx and unhandled 500 error responses (the 500 handler returns generic `Internal Server Error` without exception details). Use it to correlate a user report with the access log line and Ops audit/incident records; tenant audit entries do not yet carry request IDs.
- Liveness: `GET /healthz` on both APIs. Readiness: `GET /readyz` returns 200 `{"status":"ready", ...}` only if the audit hash chain verifies and audit writes have no recorded error; otherwise 503 `{"status":"not_ready", ...}` with bounded details. Probes are unauthenticated, rate-limit exempt and safe to poll from a load balancer. `/readyz` does not verify external databases, queues or object stores because none exist in this single-host deployment.
- Set `CAUSALSTREAM_ACCESS_LOG=0` (or `false`/`no`/`off`, case-insensitive) to disable access log lines without changing API behavior.
- Diagnose 503 readiness with `GET /v1/ops/audit/integrity` (Ops key) and the Ops **Stream Health / Kill Switch & Audit** views; follow section 7 for audit recovery. Collect stderr JSON with an external log collector before production; this repository ships no collector or alert routing.

## 10. PostgreSQL-backed load target, pooling and pgvector (2026-12-26)

- **Local PostgreSQL load fixture (test only):** `LOAD_DIR=/tmp/causalstream_load_pg_k6 .venv/bin/python deploy/load/postgres_target.py` starts an embedded `pgserver` PostgreSQL 16.2 on ports 8110 (customer API) / 8111 (Ops API). It applies migrations `0001`–`0004`, creates a restricted login role in `causalstream_app`, opens `PlatformState(state_db_path=<admin DSN>, tenant_data_dsn=<restricted DSN>)`, seeds 64 synthetic catalog items and 64 synthetic interaction events (both mirrored to PostgreSQL), and writes `<LOAD_DIR>/ready.json` plus a 0.5 s `status.json` with pool stats, write-error counters and tenant-table row counts. It is a test fixture, never a production server; the embedded cluster is deleted on stop. The official logs are in `docs/acceptance/competitive-uplift-20261226/logs/k6_pg/` (`run_k6_pg.sh`; k6 thresholds unchanged). The script derives the repository root from its own path and accepts `K6_BIN`, `CAUSALSTREAM_REPO_ROOT`, `K6_OUT_DIR`, `K6_TARGET_DIR`, `K6_API_PORT` and `K6_OPS_PORT` overrides.
- **Pool and mirror diagnostics:** `PlatformState.tenant_data_status()` returns `enabled`, `backend`, redacted `path`, `write_errors`, and `pool` (`enabled`, `min_size`, `max_size`, `timeout_s`, `health_check`, `connections`, `requests`, `requests_queued`). PostgreSQL control-plane serving requires a restricted tenant-data store; both API builders fail closed when a PostgreSQL control plane is configured without it. `PostgresTenantDataStore` keeps the active connection and open transaction tenant in per-thread state: pooled threads check out separate connections up to `max_size=4` and run concurrent transactions, while nested calls on one thread reuse that thread's connection; `use_pool=False` (or a missing `psycopg_pool` package) falls back to one connection serialized by an internal lock. When a tenant-data write mirror fails (including catalog, feature and interaction-event mirrors), the API returns 503 and `/readyz` turns not-ready because `tenant_data_write_errors` is non-zero; the counter tracks consecutive failures and clears on the next successful tenant-data write, so `/readyz` recovers without a restart once a retry succeeds. For `/v1/events`, in-memory append and quota are applied before the PostgreSQL mirror: a failed mirror leaves zero PostgreSQL event/outcome/outbox rows and retrying the same event returns 200 `accepted=0 duplicates=1` and reconciles the rows; conflicting retries return 409.
- **pgvector >= 0.8 on the embedded test host:** Docker/podman were unavailable, so `deploy/postgres/pgvector/build_embedded_pgvector.sh` builds the pinned upstream `v0.8.7` tarball (SHA-256 `cac0b10c360f05b2d521200105ba3697e773d4cd3731f5a915a7e37ebe0bea85`) against the `pgserver` `pg_config` and installs it into the local `.venv` only. This local build needs network access and a C compiler and is not part of `uv.lock`. Reproduce the iterative-scan/RLS test with `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 .venv/bin/python -m pytest -q tests/test_postgres_store.py -k pgvector_iterative_scan`. Production images/hosts must ship pgvector >= 0.8.7 from their own base image or package; do not rely on the venv-local build.
- **OBD reference parity (research only):** with `sb-obp==0.5.10` installed in the research environment (`research/requirements-benchmark-extra.txt`; not in `uv.lock` because of its `numpy<2` metadata pin), `.venv/bin/python research/benchmarks/verify_obd_reference_parity.py --out docs/acceptance/competitive-uplift-20261226/obd_reference_parity.json` recomputes the frozen days 3-6 evaluation window for both target policies and compares IPS/SNIPS/DM/DR/DRos/Switch-DR with `obp.ope`. It is a read-only parity check: it reserves no final-test key and writes no ledger entry. `tests/test_obd_reference_parity.py` skips when `sb-obp` or the OBD cache is absent.
- **Ranking benchmark extras:** `catboost==1.2.10` (CPU YetiRank) is in `research/requirements-benchmark-extra.txt`; `run_competitive_uplift.py` now also reports the closed-form EASE linear baseline (`lambda=500`, fitted once on the full pre-cutoff training band `ts < T`) and CatBoost YetiRank (retrained per seed), with the same identical pools, 5 seeds and paired user-clustered bootstrap intervals; promotion still requires a 95% CI above zero. EASE and ALS user scores use that full pre-cutoff training band (like the retrieval channels), while supervised rankers train on the prefix (first 80%) with suffix labels; no validation truth is used and the difference is disclosed in the report.
