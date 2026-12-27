# Production Persistence: PostgreSQL Control Plane and Row-Level Tenant Isolation

Date: 2026-12-25. Branch: `v1.0-rc1-source`.
Scope: `src/causal_stream/postgres_store.py`, `src/causal_stream/persistence.py`,
`src/causal_stream/state.py`, `deploy/postgres/migrations/`, `tests/test_postgres_store.py`.
Status: **implemented and verified on a real PostgreSQL 16.2 server**; single-node
evidence only. Production approval is not claimed.

## 1. What changed

| Area | Before | Now |
| :--- | :--- | :--- |
| Control-plane snapshot store | SQLite only (`ControlPlaneStore`) | SQLite unchanged; new `PostgresControlPlaneStore` with the same `load` / `save` / `close` contract and a shared `decode_snapshot_row` validator |
| Store selection | `ControlPlaneStore(path)` hard-coded in `PlatformState` | `open_control_plane_store(target)` selects PostgreSQL for `postgresql://`, `postgres://` or keyword conninfo (`host=... dbname=...`) and keeps SQLite for every file path |
| Multi-writer safety | `BEGIN IMMEDIATE` + optimistic revision guard | `SELECT ... FOR UPDATE` row lock + optimistic revision guard inside one transaction; concurrent initial insert guarded with `ON CONFLICT (id) DO NOTHING`; stale writer raises `PersistenceConflict` (HTTP 409 through `PlatformState`) |
| Integrity | SHA-256 checksum, schema version, JSON object root | Same shared validator, so SQLite and PostgreSQL reject the same tampering cases with `PersistenceCorruption` |
| Tenant isolation | Application-level filters only | New `tenant_audit_events` table with enabled and forced row-level security, restricted `causalstream_app` role, and `TenantScopedStore` helper that sets `app.tenant_id` per transaction; construct it with `tenant_id=<authenticated tenant>` to bind it in-process |
| Secrets in status output | SQLite file path | PostgreSQL DSN is redacted before it is stored as `store.path`, shown in `persistence_status()["path"]` or `/readyz`; URL userinfo, query parameters (`password`, `passwd`, `pwd`, `sslpassword`) and keyword-format passwords become `***` without dropping other query parameters |
| Dependency | None | Optional extra `postgres = ["psycopg[binary]>=3.2"]`; `uv.lock` adds only `psycopg` 3.3.11 and `psycopg-binary` 3.3.11 (130 packages resolved in total). Core install and SQLite mode do not import psycopg |
| Persistence status | Scope string always "single-host SQLite" | `backend` field (`sqlite` / `postgresql`) and a PostgreSQL scope string; audit integrity source is `postgres_state` for PostgreSQL, `sqlite_state` unchanged for SQLite |

## 2. Configuration

```bash
uv sync --extra postgres

# Any of these enable PostgreSQL control-plane persistence:
export CAUSALSTREAM_STATE_DB_PATH='postgresql://causalstream_login:***@db.internal:5432/causalstream?sslmode=verify-full'
# or in Python:
#   PlatformState(state_db_path="postgresql://...")
#   PostgresControlPlaneStore(dsn)
```

- Only one writer should own the in-process control-plane state at a time. A second
  process that loaded the same revision and tries to save gets HTTP 409 and must
  reload state before retrying; it does not silently merge snapshots. This is a
  safety mechanism, not active-active multi-writer support.
- `CAUSALSTREAM_STATE_DB_PATH` still accepts a SQLite path. SQLite remains the
  default local-development and demo backend.
- `PostgresControlPlaneStore(dsn, auto_migrate=True)` checks `schema_migrations`
  and applies every pending idempotent migration, so a database that already has
  `0001_control_plane` also receives `0002_tenant_rls`. Set `auto_migrate=False`
  in deployments where migrations run under a separate privileged role; opening
  then fails with a clear `PersistenceError` if `control_plane_snapshot` is
  missing (`TenantScopedStore` separately fails if `tenant_audit_events` is missing).
- Install `postgres` in the runtime image where the PostgreSQL backend is used.
  The Dockerfile does not add the extra yet; see section 8.

## 3. Migrations and role provisioning

Migration files (identical to the SQL embedded in `postgres_store.py`; a unit test
asserts the two copies match):

- `deploy/postgres/migrations/0001_control_plane.sql` — `schema_migrations` and the
  single-row `control_plane_snapshot` table.
- `deploy/postgres/migrations/0002_tenant_rls.sql` — `tenant_audit_events`, the
  `causalstream_app` NOLOGIN role, `ENABLE` + `FORCE ROW LEVEL SECURITY`, the
  `tenant_isolation` policy, and least-privilege grants.

Apply as a privileged database owner, either with `psql` or Python:

```bash
psql "$ADMIN_DSN" -v ON_ERROR_STOP=1 \
  -f deploy/postgres/migrations/0001_control_plane.sql \
  -f deploy/postgres/migrations/0002_tenant_rls.sql

uv run python -c "from causal_stream.postgres_store import apply_migrations; print(apply_migrations('postgresql://...'))"
```

Both migrations are idempotent and safe to re-run. `schema_migrations` records
applied versions for operators; the runner re-executes every idempotent script.

The migration does **not** create a login user or store a password. Provision the
application login separately from a secret manager, for example:

```sql
CREATE ROLE causalstream_login LOGIN PASSWORD '<from-secret-manager>';
GRANT causalstream_app TO causalstream_login;
```

The login role inherits the table grants from `causalstream_app` (default
`INHERIT`). It is not a superuser, does not own the tables and has no
`BYPASSRLS`, so RLS is enforced for it. The Ops/customer APIs share this
persistence layer; no API route or UI change was required for PostgreSQL control
plane support.

## 4. Row-level security model

```sql
ALTER TABLE tenant_audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_audit_events FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON tenant_audit_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));
```

- `current_setting('app.tenant_id', true)` is NULL when unset; `NULLIF(..., '')`
  turns a reset value into NULL too, so an unset tenant sees zero rows and cannot
  insert rows.
- `TenantScopedStore` sets the tenant inside each transaction with
  `set_config('app.tenant_id', %s, true)` (transaction-local), and every statement
  also filters on the same `tenant_id` as defense in depth. The helper exposes
  `put`, `get`, `list`, `delete` and `count`; it validates identifiers and limits
  and uses parameterized SQL only.
- The helper does not authenticate callers by itself. Pass the authenticated
  tenant at construction (`TenantScopedStore(dsn, tenant_id="acme")`) to bind the
  instance in-process: any call with a different `tenant_id` raises
  `PermissionError` before SQL runs. An unbound instance accepts any valid tenant
  id and is meant for administration and migration use. Callers that keep an
  unbound instance must take the tenant id only from authenticated context.
  `TenantScopedStore` is still a persistence primitive; it is not wired into the
  Studio/Ops API handlers.
- `FORCE ROW LEVEL SECURITY` also applies the policy to the table owner. The
  application login is neither owner nor superuser, and `SET row_security = off`
  does not bypass the policy: PostgreSQL raises `InsufficientPrivilege` instead of
  returning other tenants' rows (tested).
- Explicit cross-tenant writes are rejected by the `WITH CHECK` policy; explicit
  cross-tenant `UPDATE`/`DELETE` affect zero rows; selecting without a tenant
  context returns zero rows (all tested).

## 5. Backup and recovery

Logical backup and restore are supported by PostgreSQL's standard tools and were
exercised in `test_logical_backup_and_restore_roundtrip` with the bundled
`pg_dump` and `pg_restore` binaries:

```bash
pg_dump --format=custom --no-owner --no-privileges "$SOURCE_DSN" > causalstream.dump
createdb causalstream_restore
pg_restore --no-owner --no-privileges --dbname "$RESTORE_DSN" causalstream.dump
```

The test saved snapshot revision 1, dumped the database, restored it into a new
database, verified the snapshot round-tripped byte-for-byte through the store
validator, saved revision 2 on the restored database, and verified the original
database was unchanged. `--no-privileges` omits grants, so after a real restore
to a fresh database re-run the `GRANT` statements from migration `0002` (or drop
`--no-privileges` when the application role already exists in the target
cluster). Physical backups, WAL archiving, point-in-time recovery and standby
failover belong to the managed PostgreSQL service and were **not** tested here.

## 6. Verification evidence

Environment: Python 3.12.3; embedded server **PostgreSQL 16.2**
(`pgserver` 0.1.4, test-only); **psycopg 3.3.11** / **psycopg-binary 3.3.11**.
PostgreSQL ran on the same Linux VM over a Unix socket. No external database or
cloud service was used.

Commands and results (2026-12-25):

| Command | Result |
| :--- | :--- |
| `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q tests/test_postgres_store.py tests/test_governance_durability.py` | **29 passed** in 26.34 s (16 PostgreSQL store/RLS tests + 13 SQLite governance/durability tests) |
| `uv run --no-sync pytest -q tests/test_postgres_store.py` (no DSN, no embedded flag) | **4 passed, 10 skipped** in 0.42 s; skipped tests state the missing DSN clearly |
| `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q tests/test_postgres_store.py` | **14 passed** in 4.21 s (before the final lint-only edits; the combined run above is the final result) |
| `uv lock --check` | Exit 0; 130 packages resolved |
| `ruff check` / `ruff format --check` on changed Python files | Exit 0 |
| `mypy src/causal_stream/persistence.py src/causal_stream/postgres_store.py src/causal_stream/state.py` | Success, no issues |
| `bandit -q -r src/ -ll` | Exit 0 (0 medium/high findings; existing low warnings unchanged) |

The PostgreSQL tests cover:

1. Real server version check and idempotent migrations (`>= 14` required for the
   tested policy semantics).
2. Missing-schema errors with `auto_migrate=False`, and auto-migration of a
   pending `0002_tenant_rls` migration when only `0001_control_plane` was applied.
3. Snapshot round-trip, stale-revision conflicts, failed-save rollback, and
   checksum/schema/JSON/root-object tamper detection.
4. Concurrent writers on two independent connections with a barrier: exactly one
   save succeeds and one raises `PersistenceConflict`; final payload belongs to
   the winner.
5. `PlatformState` end-to-end with PostgreSQL: create tenant, audit, restart and
   authenticate, stale-writer 409 fail-closed behavior, corrupt snapshot rejected
   at startup, redacted status path and `postgres_state` audit source.
6. `TenantScopedStore` input validation, missing-migration failure, and opt-in
   `tenant_id` binding (`PermissionError` for any other tenant, including reads).
7. Forced RLS with a restricted login role: tenant A/B isolation through the
   helper; cross-tenant `UPDATE`/`DELETE` affect zero rows; cross-tenant `INSERT`
   raises `InsufficientPrivilege`; unset tenant sees zero rows; `SET row_security
   = off` raises instead of bypassing; role is not superuser and lacks
   `BYPASSRLS`; `relrowsecurity` and `relforcerowsecurity` are both true.
8. Logical `pg_dump` / `pg_restore` round-trip for the control-plane snapshot.
9. DSN redaction for URL userinfo, query parameters (`password`, `passwd`,
   `sslpassword`) and keyword formats (including `sslpassword`); store selection
   and factory validation; migration files matching embedded SQL.

### How to run the tests

```bash
# Embedded PostgreSQL (test-only; pgserver is deliberately not in uv.lock):
uv pip install --python .venv/bin/python pgserver
CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q tests/test_postgres_store.py

# External server: the DSN role must have CREATEDB because each test creates and
# drops an isolated database, e.g. a disposable test cluster:
CAUSALSTREAM_TEST_POSTGRES_DSN='postgresql://postgres@127.0.0.1:5432/postgres' \
  uv run --no-sync pytest -q tests/test_postgres_store.py
```

In CI without `psycopg` or a DSN, the 10 server tests skip and the 4 unit tests
still run; coverage of the optional module is therefore measured only in jobs
that enable PostgreSQL.

## 7. Threat-model additions (summary)

| Threat | Control | Status |
| :--- | :--- | :--- |
| Tenant reads another tenant's rows | Forced RLS policy keyed on transaction-local `app.tenant_id`; restricted login role; helper filters on tenant id | Tested on real PostgreSQL |
| Tenant writes rows for another tenant | RLS `WITH CHECK`; parameterized SQL; helper sets tenant context itself | Tested |
| Application role disables RLS | Role has no `BYPASSRLS`, is not owner/superuser; `FORCE` applies to owner; `SET row_security = off` errors | Tested |
| Stale writer overwrites newer control-plane state | Row lock + expected-revision guard; API maps conflict to 409; fail-closed write error count | Tested on SQLite and PostgreSQL |
| Tampered snapshot in the database | SHA-256 checksum, schema version and JSON validation before restore | Tested |
| Database password leaks through status/readiness/logs | DSN redacted in `.path`, `persistence_status()` and audit integrity output; psycopg errors are surfaced as generic `PersistenceError` (psycopg messages can include host/user but not the password) | Unit-tested for redaction and status path |
| SQL injection through tenant identifiers | Parameterized values; table names are fixed constants, not caller input | Code review + tests |
| Transport encryption | Use `sslmode=verify-full` in the DSN; enforcement is provided by the PostgreSQL server/network | **Not tested locally** (Unix socket test server) |

## 8. Remaining limitations and blockers

- **Single-node proof only.** Tests used embedded PostgreSQL 16.2 on the same VM
  over a Unix socket. No managed PostgreSQL service, TLS handshake, network
  latency, failover, replication, backup retention job or point-in-time recovery
  was exercised. Do not claim high availability or disaster recovery.
- **Not active-active.** The control-plane state is still one JSON snapshot with
  single-writer conflict semantics. PostgreSQL makes the write durable and
  multi-process safe against silent overwrites, but there is no CRDT/row-level
  merging and no leader election; a second replica still returns 409 until it
  reloads, and caches/rate limits remain process-local.
- **RLS scope is the new `tenant_audit_events` table.** Existing tenant state
  (tenants, keys, policies, rollout, audit chain) is stored inside the global
  snapshot row and is not normalized into RLS-protected tables. Durable
  ingestion and feature-history stores are still SQLite (`ingestion_db_path`,
  `feature_history_db_path`) and were not moved. Ops/Studio do not yet expose
  `TenantScopedStore`; it is a tested persistence primitive for future
  tenant-scoped writes.
- **No production deployment wiring performed.** The Helm chart still documents
  process-local state with 1 replica; no chart values, Kubernetes Secret keys,
  Terraform RDS resource, Dockerfile extra install, or migration Job were added
  or validated for PostgreSQL. No Docker daemon is available in this workspace.
- **Operational hardening not proven.** Connection pooling/PgBouncer, statement
  and lock timeouts, TLS certificate verification, audit table retention
  partitioning, backup automation, monitoring alerts and load/soak performance
  for PostgreSQL remain future work. The default `connect_timeout` is 5 s; there
  is no built-in retry loop.
- **`psycopg` is an optional extra.** Core installs and CI lock checks do not
  install it. A deployment that sets a PostgreSQL DSN without installing the
  extra gets a clear `PersistenceError` at startup, and `PlatformState` raises
  `ValueError` ("State database failed to open"). The runtime image must add the
  extra before using PostgreSQL.
