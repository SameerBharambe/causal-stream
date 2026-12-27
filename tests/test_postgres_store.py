"""Real PostgreSQL tests for the control-plane store and tenant RLS.

These tests run against a real PostgreSQL server. Configure one of:

* ``CAUSALSTREAM_TEST_POSTGRES_DSN`` pointing at a server where the test user
  may create databases (each test gets a fresh database), or
* ``CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1`` with the test-only ``pgserver``
  package installed, which starts an embedded PostgreSQL for the session.

Without either setting the server tests skip cleanly. The SQL-file, DSN
redaction and target-selection tests always run.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.persistence import (
    ControlPlaneStore,
    PersistenceConflict,
    PersistenceCorruption,
    PersistenceError,
    open_control_plane_store,
)
from causal_stream.postgres_store import (
    APP_ROLE,
    DISPATCHER_ROLE,
    MIGRATIONS,
    PostgresControlPlaneStore,
    PostgresOutboxStore,
    PostgresTenantDataStore,
    TenantScopedStore,
    apply_migrations,
    is_postgres_target,
    redact_dsn,
)
from causal_stream.state import PlatformState, StateError

SQL_DIR = Path(__file__).resolve().parents[1] / "deploy" / "postgres" / "migrations"
_EMBEDDED_FLAG = {"1", "true", "yes", "on"}


def _dsn_with_database(dsn: str, dbname: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit((parts.scheme, parts.netloc, f"/{dbname}", parts.query, ""))


def _dsn_with_credentials(dsn: str, user: str, password: str) -> str:
    parts = urlsplit(dsn)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{host}"
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path or "/postgres", parts.query, ""))


def _drop_database(admin_dsn: str, dbname: str) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (dbname,),
        )
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(dbname)))


@pytest.fixture(scope="session")
def pg_admin_dsn() -> Iterator[str]:
    configured = os.environ.get("CAUSALSTREAM_TEST_POSTGRES_DSN", "").strip()
    if configured:
        pytest.importorskip("psycopg")
        yield configured
        return
    if os.environ.get("CAUSALSTREAM_TEST_POSTGRES_EMBEDDED", "").strip().lower() not in (
        _EMBEDDED_FLAG
    ):
        pytest.skip(
            "PostgreSQL tests need CAUSALSTREAM_TEST_POSTGRES_DSN or "
            "CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1"
        )
    pytest.importorskip("psycopg")
    pgserver = pytest.importorskip("pgserver")
    root = Path(tempfile.mkdtemp(prefix="causalstream-pg-"))
    server = pgserver.get_server(root / "data", cleanup_mode="delete")
    try:
        yield str(server.get_uri())
    finally:
        with contextlib.suppress(Exception):
            server.cleanup()
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def fresh_dsn(pg_admin_dsn: str) -> Iterator[str]:
    import psycopg
    from psycopg import sql

    dbname = f"cs_test_{uuid.uuid4().hex[:16]}"
    try:
        with psycopg.connect(pg_admin_dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
    except psycopg.errors.InsufficientPrivilege as exc:
        pytest.skip(f"PostgreSQL test user lacks CREATEDB for isolated test databases: {exc}")
    dsn = _dsn_with_database(pg_admin_dsn, dbname)
    try:
        yield dsn
    finally:
        _drop_database(pg_admin_dsn, dbname)


def _admin_connection(dsn: str) -> Any:
    import psycopg

    return psycopg.connect(dsn, autocommit=True)


def _tamper_snapshot(dsn: str, *, payload: str | None = None, **columns: Any) -> None:
    fields = dict(columns)
    if payload is not None:
        fields.setdefault("schema_version", 1)
        fields["payload"] = payload
        fields["checksum"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assignments = ", ".join(f"{name} = %s" for name in fields)
    with _admin_connection(dsn) as connection:
        connection.execute(
            f"UPDATE control_plane_snapshot SET {assignments} WHERE id = 1",
            tuple(fields.values()),
        )


# ---------------------------------------------------------------------------
# Tests that need no server
# ---------------------------------------------------------------------------


def test_redact_dsn_masks_url_query_and_keyword_passwords() -> None:
    url = redact_dsn("postgresql://alice:s3cret@db.example.com:5432/causal?sslmode=require")
    assert url == "postgresql://alice:***@db.example.com:5432/causal?sslmode=require"
    query = redact_dsn("postgresql://alice@/causal?host=/tmp/pg&password=topsecret")
    assert "topsecret" not in query
    assert "password=***" in query
    keyword = redact_dsn("host=db user=alice password='p w' dbname=causal")
    assert keyword == "host=db user=alice password=*** dbname=causal"
    ssl_query = redact_dsn("postgresql://alice@/causal?sslpassword=topsecret2&sslmode=require")
    assert "topsecret2" not in ssl_query
    assert "sslpassword=***" in ssl_query
    assert "sslmode=require" in ssl_query
    both = redact_dsn(
        "postgresql://alice:s3cret@db.example.com/causal?sslpassword=another&passwd=third"
    )
    for secret in ("s3cret", "another", "third"):
        assert secret not in both
    assert "?sslpassword=***&passwd=***" in both
    keyword_ssl = redact_dsn("host=db user=alice sslpassword='ssl secret' dbname=causal")
    assert "ssl secret" not in keyword_ssl
    assert "sslpassword=***" in keyword_ssl
    # DSNs without a password stay readable apart from explicit password parameters.
    assert (
        redact_dsn("postgresql://alice@localhost/causal") == "postgresql://alice@localhost/causal"
    )
    assert redact_dsn("host=localhost dbname=causal") == "host=localhost dbname=causal"


def test_target_selection_and_validation(tmp_path: Path) -> None:
    assert is_postgres_target("postgresql://user@host/db") is True
    assert is_postgres_target("postgres://user@host/db") is True
    assert is_postgres_target("host=localhost dbname=causal") is True
    assert is_postgres_target(str(tmp_path / "state.db")) is False
    assert is_postgres_target("state.db") is False
    assert is_postgres_target("/tmp/postgresql://lookalike") is False

    sqlite_store = open_control_plane_store(str(tmp_path / "state.db"))
    try:
        assert isinstance(sqlite_store, ControlPlaneStore)
        assert sqlite_store.backend == "sqlite"
    finally:
        sqlite_store.close()

    with pytest.raises(ValueError, match="must not be empty"):
        PostgresControlPlaneStore(" ")
    with pytest.raises(ValueError, match="postgresql:// URL or keyword conninfo"):
        PostgresControlPlaneStore("mysql://localhost/db")


def test_migration_files_match_embedded_sql() -> None:
    versions = [name for name, _sql in MIGRATIONS]
    assert versions == [
        "0001_control_plane",
        "0002_tenant_rls",
        "0003_tenant_outbox",
        "0004_tenant_business_data",
    ]
    on_disk = sorted(path.stem for path in SQL_DIR.glob("*.sql"))
    assert on_disk == versions
    for version, embedded in MIGRATIONS:
        disk_sql = (SQL_DIR / f"{version}.sql").read_text(encoding="utf-8").strip()
        assert disk_sql == embedded.strip()
        assert embedded.endswith(";") and "CREATE TABLE" in embedded
    rls_sql = dict(MIGRATIONS)["0002_tenant_rls"]
    assert "ENABLE ROW LEVEL SECURITY" in rls_sql
    assert "FORCE ROW LEVEL SECURITY" in rls_sql
    assert "GRANT" in rls_sql and APP_ROLE in rls_sql
    outbox_sql = dict(MIGRATIONS)["0003_tenant_outbox"]
    for table in ("outbox_events", "inbox_events", "idempotency_keys", "dead_letter_events"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in outbox_sql
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY" in outbox_sql
        assert f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY" in outbox_sql
        assert f"CREATE POLICY tenant_isolation ON {table}" in outbox_sql
    assert DISPATCHER_ROLE in outbox_sql
    assert "CREATE ROLE causalstream_outbox_dispatcher" in outbox_sql
    assert "NOBYPASSRLS" in outbox_sql
    assert "outbox_dispatcher_global" in outbox_sql
    assert "GRANT SELECT ON outbox_events TO causalstream_outbox_dispatcher" in outbox_sql
    assert "GRANT UPDATE (status, attempts, available_at, delivered_at, last_error)" in outbox_sql
    assert "REVOKE ALL PRIVILEGES ON outbox_events" in outbox_sql
    assert "INSERT INTO schema_migrations (version) VALUES ('0003_tenant_outbox')" in outbox_sql
    rollback_path = SQL_DIR.parent / "rollback" / "0003_tenant_outbox.down.sql"
    assert rollback_path.is_file()
    rollback_sql = rollback_path.read_text(encoding="utf-8")
    for table in ("outbox_events", "inbox_events", "idempotency_keys", "dead_letter_events"):
        assert f"DROP TABLE IF EXISTS {table}" in rollback_sql
    assert "DELETE FROM schema_migrations WHERE version = '0003_tenant_outbox'" in rollback_sql

    business_sql = dict(MIGRATIONS)["0004_tenant_business_data"]
    for table in (
        "tenant_interaction_events",
        "tenant_feature_records",
        "tenant_decisions",
        "tenant_outcomes",
        "tenant_catalog_items",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in business_sql
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY" in business_sql
        assert f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY" in business_sql
        assert f"CREATE POLICY tenant_isolation ON {table}" in business_sql
        assert (
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO causalstream_app" in business_sql
        )
        assert f"ON {table} (tenant_id" in business_sql
    assert (
        "INSERT INTO schema_migrations (version) VALUES ('0004_tenant_business_data')"
        in business_sql
    )
    business_rollback_path = SQL_DIR.parent / "rollback" / "0004_tenant_business_data.down.sql"
    assert business_rollback_path.is_file()
    business_rollback = business_rollback_path.read_text(encoding="utf-8")
    for table in (
        "tenant_interaction_events",
        "tenant_feature_records",
        "tenant_decisions",
        "tenant_outcomes",
        "tenant_catalog_items",
    ):
        assert f"DROP TABLE IF EXISTS {table}" in business_rollback
    assert (
        "DELETE FROM schema_migrations WHERE version = '0004_tenant_business_data'"
        in business_rollback
    )


def test_unreachable_postgres_endpoint_raises_persistence_error() -> None:
    pytest.importorskip("psycopg")
    with pytest.raises(PersistenceError, match="Cannot open PostgreSQL state database"):
        PostgresControlPlaneStore(
            "postgresql://postgres@127.0.0.1:1/postgres?connect_timeout=1", connect_timeout=1
        )


# ---------------------------------------------------------------------------
# Real PostgreSQL tests
# ---------------------------------------------------------------------------


def test_server_version_and_migration_idempotence(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    with _admin_connection(fresh_dsn) as connection:
        version = connection.execute("SELECT current_setting('server_version')").fetchone()[0]
        major = int(str(version).split(".")[0].split()[0])
    assert major >= 14, f"PostgreSQL >= 14 is required for tested RLS semantics, got {version}"
    expected = [
        "0001_control_plane",
        "0002_tenant_rls",
        "0003_tenant_outbox",
        "0004_tenant_business_data",
    ]
    assert apply_migrations(fresh_dsn) == expected
    assert apply_migrations(fresh_dsn) == expected
    with _admin_connection(fresh_dsn) as connection:
        rows = connection.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall()
    assert [row[0] for row in rows] == expected


def test_store_requires_migrated_schema(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    with pytest.raises(PersistenceError, match="schema is missing"):
        PostgresControlPlaneStore(fresh_dsn, auto_migrate=False)
    with pytest.raises(PersistenceError, match="Tenant RLS schema is missing"):
        TenantScopedStore(fresh_dsn)
    with pytest.raises(PersistenceError, match="Postgres outbox schema is missing"):
        PostgresOutboxStore(fresh_dsn)
    with pytest.raises(PersistenceError, match="Tenant business data schema is missing"):
        PostgresTenantDataStore(fresh_dsn)


def test_postgres_store_roundtrip_and_tamper_detection(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    with PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store:
        assert store.load() is None
        assert store.load_revision() == 0
        payload = {"schema_version": 1, "tenants": [{"tenant_id": "acme"}]}
        assert store.save(payload, expected_revision=0) == 1
        assert store.load() == (1, payload)
        payload["tenants"].append({"tenant_id": "beta"})
        assert store.save(payload, expected_revision=1) == 2
        assert store.load_revision() == 2
        with pytest.raises(PersistenceConflict, match="changed from 1 to 2"):
            store.save({"schema_version": 1, "tenants": []}, expected_revision=1)
        with pytest.raises(PersistenceConflict, match="changed from 0 to 2"):
            store.save({"schema_version": 1, "tenants": []}, expected_revision=0)
        # A conflict rolls back without poisoning the connection.
        assert store.load() == (2, payload)
        assert store.save(payload, expected_revision=2) == 3
        assert store.load_revision() == 3

    with _admin_connection(fresh_dsn) as admin:
        admin.execute("UPDATE control_plane_snapshot SET checksum = 'deadbeef' WHERE id = 1")
    with (
        PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store,
        pytest.raises(PersistenceCorruption, match="checksum"),
    ):
        store.load()

    _tamper_snapshot(fresh_dsn, schema_version=99)
    with (
        PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store,
        pytest.raises(PersistenceCorruption, match="schema version"),
    ):
        store.load()

    _tamper_snapshot(fresh_dsn, payload="{not-json")
    with (
        PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store,
        pytest.raises(PersistenceCorruption, match="not valid JSON"),
    ):
        store.load()

    _tamper_snapshot(fresh_dsn, payload="[]")
    with (
        PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store,
        pytest.raises(PersistenceCorruption, match="root must be an object"),
    ):
        store.load()

    _tamper_snapshot(fresh_dsn, payload=json.dumps({"schema_version": 2}))
    with (
        PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store,
        pytest.raises(PersistenceCorruption, match="schema version mismatch"),
    ):
        store.load()


def test_postgres_store_auto_migrates_and_redacts_status_path(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    with PostgresControlPlaneStore(fresh_dsn) as store:
        assert store.backend == "postgresql"
        assert store.path == redact_dsn(fresh_dsn)
        assert store.load() is None
        assert store.save({"schema_version": 1}, expected_revision=0) == 1


def test_auto_migrate_applies_only_pending_rls_migration(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    with _admin_connection(fresh_dsn) as admin:
        admin.execute(MIGRATIONS[0][1])
        versions = admin.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall()
        assert [row[0] for row in versions] == ["0001_control_plane"]
        has_tenant_table = admin.execute(
            "SELECT to_regclass('tenant_audit_events') IS NOT NULL"
        ).fetchone()[0]
        assert has_tenant_table is False
    with PostgresControlPlaneStore(fresh_dsn, auto_migrate=True) as store:
        assert store.load() is None
    with _admin_connection(fresh_dsn) as admin:
        versions = admin.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall()
        assert [row[0] for row in versions] == [
            "0001_control_plane",
            "0002_tenant_rls",
            "0003_tenant_outbox",
            "0004_tenant_business_data",
        ]
    with TenantScopedStore(fresh_dsn, require_restricted_role=False) as store:
        store.put("tenant_a", "evt", {"ok": True})
        assert store.get("tenant_a", "evt") == {"ok": True}


def test_concurrent_writers_exactly_one_wins(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    with PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as seed:
        assert seed.save({"schema_version": 1, "writer": "seed"}, expected_revision=0) == 1

    barrier = threading.Barrier(2)
    outcomes: list[tuple[str, Any]] = []
    lock = threading.Lock()

    def writer(name: str) -> None:
        with PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store:
            loaded = store.load()
            assert loaded is not None and loaded[0] == 1
            barrier.wait(timeout=10)
            try:
                revision = store.save(
                    {"schema_version": 1, "writer": name}, expected_revision=loaded[0]
                )
                result: tuple[str, Any] = ("ok", revision)
            except PersistenceConflict as exc:
                result = ("conflict", str(exc))
            with lock:
                outcomes.append((name, result))

    threads = [threading.Thread(target=writer, args=(f"w{index}",)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert len(outcomes) == 2
    results = sorted(result[0] for _name, result in outcomes)
    assert results == ["conflict", "ok"]
    winner = next(name for name, result in outcomes if result[0] == "ok")
    with PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store:
        loaded = store.load()
        assert loaded is not None
        assert loaded[0] == 2
        assert loaded[1] == {"schema_version": 1, "writer": winner}


def test_platform_state_persistence_roundtrip_and_conflict_on_postgres(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    state = PlatformState(state_db_path=fresh_dsn)
    try:
        assert state.persistence_status()["enabled"] is True
        assert state.persistence_status()["backend"] == "postgresql"
        assert state.persistence_status()["path"] == redact_dsn(fresh_dsn)
        assert "PostgreSQL" in state.persistence_status()["scope"]
        state.create_tenant("acme", api_key="cs_test_pg_secret_key_12345")
        state.audit(actor="tester", action="audit.postgres")
    finally:
        state.close()

    first = PlatformState(state_db_path=fresh_dsn)
    try:
        assert first.authenticate_customer("cs_test_pg_secret_key_12345") is not None
        assert [tenant.tenant_id for tenant in first.list_tenants()] == ["acme"]
        integrity = first.audit_integrity()
        assert integrity["valid"] is True
        assert integrity["source"] == "postgres_state"
        assert integrity["persisted"] is True
        assert first.persistence_status()["revision"] >= 1
        assert "PostgreSQL durable control plane" in first.ops_health()["uptime_note"]
        assert "SQLite" not in first.ops_health()["uptime_note"]

        stale = PlatformState(state_db_path=fresh_dsn)
        try:
            first.create_tenant("beta", api_key="cs_test_pg_beta_secret_key_12345")
            with pytest.raises(StateError) as exc_info:
                stale.create_tenant("gamma", api_key="cs_test_pg_gamma_secret_key_12345")
            assert exc_info.value.status_code == 409
            assert stale.persistence_status()["write_errors"] == 1
            assert stale.audit_integrity()["valid"] is False
        finally:
            stale.close()
    finally:
        first.close()

    reloaded = PlatformState(state_db_path=fresh_dsn)
    try:
        assert {tenant.tenant_id for tenant in reloaded.list_tenants()} == {"acme", "beta"}
        assert reloaded.audit_integrity()["valid"] is True
    finally:
        reloaded.close()


def test_platform_state_rejects_corrupt_postgres_snapshot(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    state = PlatformState(state_db_path=fresh_dsn)
    try:
        state.create_tenant("acme", api_key="cs_test_pg_corrupt_key_12345")
    finally:
        state.close()
    _tamper_snapshot(fresh_dsn, checksum="deadbeef")
    with pytest.raises(ValueError, match="checksum"):
        PlatformState(state_db_path=fresh_dsn)


def test_tenant_scoped_store_validation(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    with TenantScopedStore(fresh_dsn, require_restricted_role=False) as store:
        with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
            store.put("", "event", {"a": 1})
        with pytest.raises(ValueError, match="event_key must be a non-empty string"):
            store.put("tenant_a", "  ", {"a": 1})
        with pytest.raises(ValueError, match="limit must be in"):
            store.list("tenant_a", limit=0)
        with pytest.raises(ValueError, match="limit must be in"):
            store.list("tenant_a", limit=1001)
        with pytest.raises(TypeError, match="not JSON serializable"):
            store.put("tenant_a", "event", {"bad": object()})
        with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
            store.get(" ", "event")
        with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
            store.delete("", "event")
        with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
            store.count(" ")


def test_tenant_scoped_store_can_bind_authenticated_tenant(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
        TenantScopedStore(fresh_dsn, tenant_id="  ")
    with TenantScopedStore(fresh_dsn, tenant_id="tenant_a", require_restricted_role=False) as store:
        assert store.tenant_id == "tenant_a"
        store.put("tenant_a", "evt", {"ok": True})
        assert store.get("tenant_a", "evt") == {"ok": True}
        assert store.list("tenant_a") == [{"event_key": "evt", "payload": {"ok": True}}]
        assert store.count("tenant_a") == 1
        with pytest.raises(PermissionError, match="bound to a different tenant"):
            store.put("tenant_b", "evt", {"ok": False})
        with pytest.raises(PermissionError, match="bound to a different tenant"):
            store.get("tenant_b", "evt")
        with pytest.raises(PermissionError, match="bound to a different tenant"):
            store.list("tenant_b")
        with pytest.raises(PermissionError, match="bound to a different tenant"):
            store.delete("tenant_b", "evt")
        with pytest.raises(PermissionError, match="bound to a different tenant"):
            store.count("tenant_b")
        assert store.get("tenant_a", "evt") == {"ok": True}
        assert store.delete("tenant_a", "evt") is True


def test_rls_enforced_for_restricted_login_role(fresh_dsn: str) -> None:
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql

    apply_migrations(fresh_dsn)
    login_role = f"cs_login_{uuid.uuid4().hex[:10]}"
    password = f"pw_{uuid.uuid4().hex}"
    with _admin_connection(fresh_dsn) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} IN ROLE {}").format(
                sql.Identifier(login_role), sql.Literal(password), sql.Identifier(APP_ROLE)
            )
        )
        role_flags = admin.execute(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = %s", (APP_ROLE,)
        ).fetchone()
        table_flags = admin.execute(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
            "WHERE oid = 'tenant_audit_events'::regclass"
        ).fetchone()
        assert tuple(role_flags) == (False, False)
        assert tuple(table_flags) == (True, True)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with TenantScopedStore(restricted_dsn) as store:
            first_id = store.put("tenant_a", "evt-1", {"value": 1})
            assert store.put("tenant_a", "evt-2", {"value": 2}) != first_id
            store.put("tenant_b", "evt-1", {"value": 10})
            assert store.get("tenant_a", "evt-1") == {"value": 1}
            assert store.put("tenant_a", "evt-1", {"value": 11}) == first_id
            assert store.get("tenant_a", "evt-1") == {"value": 11}
            assert store.get("tenant_a", "missing") is None
            assert store.list("tenant_a") == [
                {"event_key": "evt-1", "payload": {"value": 11}},
                {"event_key": "evt-2", "payload": {"value": 2}},
            ]
            assert store.list("tenant_b") == [{"event_key": "evt-1", "payload": {"value": 10}}]
            assert store.count("tenant_a") == 2
            assert store.count("tenant_b") == 1
            assert store.delete("tenant_a", "evt-2") is True
            assert store.delete("tenant_a", "evt-2") is False
            assert store.count("tenant_a") == 1

        # The same restricted login role can also use the granted control-plane snapshot.
        with PostgresControlPlaneStore(restricted_dsn, auto_migrate=False) as plane:
            assert plane.load() is None
            assert plane.save({"schema_version": 1, "tenants": []}, expected_revision=0) == 1
            assert plane.load_revision() == 1

        # Direct SQL attacks as the restricted login role.
        with psycopg.connect(restricted_dsn) as connection:
            connection.execute("SET app.tenant_id = 'tenant_a'")
            visible = connection.execute(
                "SELECT DISTINCT tenant_id FROM tenant_audit_events"
            ).fetchall()
            assert visible == [("tenant_a",)]
            updated = connection.execute(
                "UPDATE tenant_audit_events SET payload = '{\"hacked\": true}'::jsonb "
                "WHERE tenant_id = 'tenant_b'"
            )
            assert updated.rowcount == 0
            deleted = connection.execute(
                "DELETE FROM tenant_audit_events WHERE tenant_id = 'tenant_b'"
            )
            assert deleted.rowcount == 0
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                connection.execute(
                    "INSERT INTO tenant_audit_events (tenant_id, event_key, payload) "
                    "VALUES ('tenant_b', 'injected', '{}'::jsonb)"
                )
            connection.rollback()
            connection.execute("SET app.tenant_id = 'tenant_a'")
            deleted_own = connection.execute(
                "DELETE FROM tenant_audit_events WHERE tenant_id = 'tenant_b'"
            )
            assert deleted_own.rowcount == 0
            deleted_own = connection.execute(
                "DELETE FROM tenant_audit_events WHERE tenant_id = 'tenant_a'"
            )
            assert deleted_own.rowcount == 1
            connection.commit()
            unset = connection.execute("SELECT set_config('app.tenant_id', '', false)").fetchone()
            assert unset == ("",)
            assert connection.execute("SELECT count(*) FROM tenant_audit_events").fetchone() == (0,)
            # Turning row_security off must not reveal other tenants; PostgreSQL errors instead.
            connection.execute("SET app.tenant_id = 'tenant_a'")
            connection.execute("SET row_security = off")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                connection.execute("SELECT count(*) FROM tenant_audit_events").fetchone()
            connection.rollback()

        with _admin_connection(fresh_dsn) as admin:
            rows = admin.execute(
                "SELECT tenant_id, event_key, payload FROM tenant_audit_events "
                "ORDER BY tenant_id, event_key"
            ).fetchall()
            assert rows == [("tenant_b", "evt-1", {"value": 10})]
    finally:
        with _admin_connection(fresh_dsn) as admin:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE usename = %s AND pid <> pg_backend_pid()",
                (login_role,),
            )
            admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(login_role)))


def test_logical_backup_and_restore_roundtrip(pg_admin_dsn: str, fresh_dsn: str) -> None:
    psycopg = pytest.importorskip("psycopg")
    try:
        import pgserver
    except ImportError:
        pytest.skip("pgserver binaries are needed for the pg_dump/pg_restore round-trip test")
    bin_dir = Path(pgserver.__file__).resolve().parent / "pginstall" / "bin"
    pg_dump = bin_dir / "pg_dump"
    pg_restore = bin_dir / "pg_restore"
    if not (pg_dump.is_file() and pg_restore.is_file()):
        pytest.skip("pg_dump/pg_restore binaries are not available in this environment")

    apply_migrations(fresh_dsn)
    payload = {"schema_version": 1, "tenants": [{"tenant_id": "acme", "state": "backed-up"}]}
    with PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as store:
        assert store.save(payload, expected_revision=0) == 1

    restore_db = f"cs_restore_{uuid.uuid4().hex[:12]}"
    dump_dir = Path(tempfile.mkdtemp(prefix="causalstream-pgdump-"))
    dump_file = dump_dir / "snapshot.dump"
    try:
        with psycopg.connect(pg_admin_dsn, autocommit=True) as admin:
            admin.execute(f'CREATE DATABASE "{restore_db}"')
        dump = subprocess.run(
            [str(pg_dump), "--format=custom", "--no-owner", "--no-privileges", str(fresh_dsn)],
            check=False,
            capture_output=True,
            timeout=120,
        )
        assert dump.returncode == 0, dump.stderr.decode("utf-8", "replace")
        dump_file.write_bytes(dump.stdout)
        restore_dsn = _dsn_with_database(pg_admin_dsn, restore_db)
        restore = subprocess.run(
            [
                str(pg_restore),
                "--no-owner",
                "--no-privileges",
                "--dbname",
                restore_dsn,
                str(dump_file),
            ],
            check=False,
            capture_output=True,
            timeout=120,
        )
        assert restore.returncode == 0, restore.stderr.decode("utf-8", "replace")
        with PostgresControlPlaneStore(restore_dsn, auto_migrate=False) as restored:
            assert restored.load() == (1, payload)
            assert restored.save(payload, expected_revision=1) == 2
        # The original database is unchanged by the restore check.
        with PostgresControlPlaneStore(fresh_dsn, auto_migrate=False) as original:
            assert original.load_revision() == 1
    finally:
        shutil.rmtree(dump_dir, ignore_errors=True)
        _drop_database(pg_admin_dsn, restore_db)


def test_tenant_scoped_store_rejects_privileged_roles(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    from psycopg import sql

    apply_migrations(fresh_dsn)
    with pytest.raises(PersistenceError, match="non-superuser"):
        TenantScopedStore(fresh_dsn)
    with pytest.raises(ValueError, match="Tenant audit RLS store failed to open"):
        PlatformState(tenant_audit_dsn=fresh_dsn)
    login_role = f"cs_bypass_{uuid.uuid4().hex[:10]}"
    password = f"pw_{uuid.uuid4().hex}"
    with _admin_connection(fresh_dsn) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} BYPASSRLS").format(
                sql.Identifier(login_role), sql.Literal(password)
            )
        )
    try:
        privileged_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
        with pytest.raises(PersistenceError, match="non-superuser"):
            TenantScopedStore(privileged_dsn)
        # Explicit opt-out is only for documented administration/test fixtures.
        with TenantScopedStore(privileged_dsn, require_restricted_role=False) as store:
            assert store.tenant_id is None
    finally:
        with _admin_connection(fresh_dsn) as admin:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE usename = %s AND pid <> pg_backend_pid()",
                (login_role,),
            )
            admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(login_role)))


class _BrokenTenantAuditStore:
    """Fake tenant audit sink that fails all reads and writes."""

    def put(self, tenant_id: str, event_key: str, payload: dict[str, Any]) -> int:
        raise PersistenceError(f"write failed for {tenant_id}/{event_key}")

    def list(self, tenant_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        raise PersistenceError(f"read failed for {tenant_id}/{limit}")


def test_tenant_audit_rls_failure_marks_readiness_invalid_and_reads_fail_closed() -> None:
    state = PlatformState(tenant_audit_store=_BrokenTenantAuditStore())
    try:
        state.create_tenant("alpha", api_key="cs_alpha_broken_sink_key_12345")
        integrity = state.audit_integrity()
        assert integrity["tenant_audit_rls_enabled"] is True
        assert integrity["tenant_audit_write_errors"] >= 1
        assert integrity["valid"] is False
        with pytest.raises(StateError) as exc_info:
            state.audit_entries(tenant_id="alpha")
        assert exc_info.value.status_code == 503
        # Cross-tenant unscoped admin reads still use the in-memory chain.
        assert any(e.get("tenant_id") == "alpha" for e in state.audit_entries())
    finally:
        state.close()


def test_rls_enforced_through_customer_and_ops_request_handlers(fresh_dsn: str) -> None:
    from fastapi.testclient import TestClient
    from psycopg import sql

    from causal_stream.api import build_customer_app
    from causal_stream.internal_api import build_ops_app

    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    login_role = f"cs_handler_{uuid.uuid4().hex[:10]}"
    password = f"pw_{uuid.uuid4().hex}"
    with _admin_connection(fresh_dsn) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} IN ROLE {}").format(
                sql.Identifier(login_role), sql.Literal(password), sql.Identifier(APP_ROLE)
            )
        )
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with TenantScopedStore(restricted_dsn) as rls_store:
            state = PlatformState(tenant_audit_store=rls_store)
            try:
                state.create_tenant("alpha", api_key="cs_alpha_rls_handler_key_12345")
                state.create_tenant("beta", api_key="cs_beta_rls_handler_key_12345")
                customer = TestClient(build_customer_app(state, bootstrap_env=False))
                for tenant, key in (
                    ("alpha", "cs_alpha_rls_handler_key_12345"),
                    ("beta", "cs_beta_rls_handler_key_12345"),
                ):
                    response = customer.post(
                        "/v1/keys",
                        headers={"X-API-Key": key},
                        json={"name": f"{tenant}-service", "scopes": ["read"]},
                    )
                    assert response.status_code == 200, response.text
                ops = TestClient(
                    build_ops_app(
                        state,
                        ops_api_key="ops_rls_handler_secret_12345",
                        bootstrap_env=False,
                    )
                )
                for index in range(4):
                    rls_store.put(
                        "alpha",
                        f"probe-{index}",
                        {"tenant_id": "alpha", "action": "probe", "detail": {"n": index}},
                    )
                assert [row["event_key"] for row in rls_store.list_recent("alpha", limit=2)] == [
                    "probe-2",
                    "probe-3",
                ]
                recent_entries = state.audit_entries(tenant_id="alpha", limit=2)
                assert [entry["action"] for entry in recent_entries] == ["probe", "probe"]
                assert [entry["detail"]["n"] for entry in recent_entries] == [2, 3]
                for tenant in ("alpha", "beta"):
                    response = ops.get(
                        "/v1/ops/audit",
                        params={"tenant_id": tenant},
                        headers={"X-Ops-Key": "ops_rls_handler_secret_12345"},
                    )
                    assert response.status_code == 200, response.text
                    entries = response.json()["entries"]
                    assert entries
                    assert all(entry.get("tenant_id") == tenant for entry in entries)
                    actions = {entry["action"] for entry in entries}
                    assert "key.create" in actions
                    other = "beta" if tenant == "alpha" else "alpha"
                    assert all(other not in json.dumps(entry.get("detail")) for entry in entries)
                # Bound store also refuses a cross-tenant call before SQL runs.
                with TenantScopedStore(
                    fresh_dsn, tenant_id="alpha", require_restricted_role=False
                ) as bound:
                    with pytest.raises(PermissionError, match="different tenant"):
                        bound.list("beta")
                    with pytest.raises(PermissionError, match="different tenant"):
                        bound.put("beta", "forged", {"tenant_id": "beta"})
            finally:
                state.close()
    finally:
        with _admin_connection(fresh_dsn) as admin:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE usename = %s AND pid <> pg_backend_pid()",
                (login_role,),
            )
            admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(login_role)))
    with _admin_connection(fresh_dsn) as admin:
        rows = admin.execute(
            "SELECT tenant_id, count(*) FROM tenant_audit_events GROUP BY tenant_id ORDER BY tenant_id"
        ).fetchall()
    counts = {str(row[0]): int(row[1]) for row in rows}
    assert set(counts) == {"alpha", "beta"}
    assert counts["alpha"] >= 2 and counts["beta"] >= 2


def _create_login_role(admin_dsn: str, prefix: str, member_role: str) -> tuple[str, str]:
    from psycopg import sql

    login_role = f"{prefix}_{uuid.uuid4().hex[:10]}"
    password = f"pw_{uuid.uuid4().hex}"
    with _admin_connection(admin_dsn) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} IN ROLE {}").format(
                sql.Identifier(login_role),
                sql.Literal(password),
                sql.Identifier(member_role),
            )
        )
    return login_role, password


def _drop_login_role(admin_dsn: str, login_role: str) -> None:
    from psycopg import sql

    with _admin_connection(admin_dsn) as admin:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE usename = %s AND pid <> pg_backend_pid()",
            (login_role,),
        )
        admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(login_role)))


def test_outbox_migration_rls_and_role_grants(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    with _admin_connection(fresh_dsn) as admin:
        for table in ("outbox_events", "inbox_events", "idempotency_keys", "dead_letter_events"):
            flags = admin.execute(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = %s::regclass",
                (table,),
            ).fetchone()
            assert tuple(flags) == (True, True), table
        dispatcher = admin.execute(
            "SELECT rolsuper, rolbypassrls, rolcreatedb, rolcreaterole, rolinherit "
            "FROM pg_roles WHERE rolname = %s",
            (DISPATCHER_ROLE,),
        ).fetchone()
        assert tuple(dispatcher) == (False, False, False, False, False)
        assert admin.execute(
            "SELECT pg_has_role(%s, %s, 'MEMBER')", (APP_ROLE, DISPATCHER_ROLE)
        ).fetchone() == (False,)
        assert admin.execute(
            "SELECT pg_has_role(%s, %s, 'MEMBER')", (DISPATCHER_ROLE, APP_ROLE)
        ).fetchone() == (False,)
        for table in ("outbox_events", "inbox_events", "idempotency_keys", "dead_letter_events"):
            assert admin.execute(
                "SELECT has_table_privilege(%s, %s, 'SELECT')", (APP_ROLE, table)
            ).fetchone() == (True,)
        assert admin.execute(
            "SELECT has_table_privilege(%s, 'outbox_events', 'SELECT')", (DISPATCHER_ROLE,)
        ).fetchone() == (True,)
        for privilege in ("INSERT", "DELETE", "TRUNCATE"):
            assert admin.execute(
                "SELECT has_table_privilege(%s, 'outbox_events', %s)",
                (DISPATCHER_ROLE, privilege),
            ).fetchone() == (False,)
        assert admin.execute(
            "SELECT has_column_privilege(%s, 'outbox_events', 'status', 'UPDATE')",
            (DISPATCHER_ROLE,),
        ).fetchone() == (True,)
        for column in ("tenant_id", "payload", "event_key", "event_type"):
            assert admin.execute(
                "SELECT has_column_privilege(%s, 'outbox_events', %s, 'UPDATE')",
                (DISPATCHER_ROLE, column),
            ).fetchone() == (False,)
        for table in ("inbox_events", "idempotency_keys"):
            assert admin.execute(
                "SELECT has_table_privilege(%s, %s, 'SELECT')", (DISPATCHER_ROLE, table)
            ).fetchone() == (False,)
            assert admin.execute(
                "SELECT has_table_privilege(%s, %s, 'INSERT')", (DISPATCHER_ROLE, table)
            ).fetchone() == (False,)
            assert admin.execute(
                "SELECT has_table_privilege(%s, %s, 'UPDATE')", (DISPATCHER_ROLE, table)
            ).fetchone() == (False,)
        assert admin.execute(
            "SELECT has_table_privilege(%s, 'dead_letter_events', 'SELECT')",
            (DISPATCHER_ROLE,),
        ).fetchone() == (False,)
        assert admin.execute(
            "SELECT has_table_privilege(%s, 'dead_letter_events', 'UPDATE')",
            (DISPATCHER_ROLE,),
        ).fetchone() == (False,)
        assert admin.execute(
            "SELECT has_table_privilege(%s, 'dead_letter_events', 'DELETE')",
            (DISPATCHER_ROLE,),
        ).fetchone() == (False,)
        assert admin.execute(
            "SELECT has_table_privilege(%s, 'dead_letter_events', 'INSERT')",
            (DISPATCHER_ROLE,),
        ).fetchone() == (True,)
        assert admin.execute(
            "SELECT has_sequence_privilege(%s, 'dead_letter_events_id_seq', 'USAGE')",
            (DISPATCHER_ROLE,),
        ).fetchone() == (True,)
        policy = admin.execute(
            "SELECT policyname, roles FROM pg_policies "
            "WHERE tablename = 'outbox_events' ORDER BY policyname"
        ).fetchall()
        assert policy == [
            ("outbox_dispatcher_global", [DISPATCHER_ROLE]),
            ("tenant_isolation", ["public"]),
        ]
        dead_policy = admin.execute(
            "SELECT policyname, roles FROM pg_policies "
            "WHERE tablename = 'dead_letter_events' ORDER BY policyname"
        ).fetchall()
        assert dead_policy == [
            ("dead_letter_dispatcher_insert", [DISPATCHER_ROLE]),
            ("tenant_isolation", ["public"]),
        ]


def test_outbox_store_helpers_and_tenant_isolation(fresh_dsn: str) -> None:
    psycopg = pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    login_role, password = _create_login_role(fresh_dsn, "cs_outbox", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with PostgresOutboxStore(restricted_dsn) as store:
            first = store.enqueue("tenant_a", "evt-1", "audit", {"n": 1})
            assert first["inserted"] is True
            assert first["status"] == "pending" and first["attempts"] == 0
            duplicate = store.enqueue("tenant_a", "evt-1", "audit", {"n": 99})
            assert duplicate["inserted"] is False
            assert duplicate["id"] == first["id"]
            assert store.enqueue("tenant_a", "evt-2", "audit", {"n": 2})["inserted"] is True
            other = store.enqueue("tenant_b", "evt-1", "audit", {"n": 10})
            assert other["inserted"] is True and other["id"] != first["id"]

            claimed_a = store.claim_outbox("tenant_a", limit=10)
            assert [row["event_key"] for row in claimed_a] == ["evt-1", "evt-2"]
            assert all(row["tenant_id"] == "tenant_a" for row in claimed_a)
            assert all(row["attempts"] == 1 for row in claimed_a)
            assert store.claim_outbox("tenant_a", limit=10) == []
            claimed_b = store.claim_outbox("tenant_b", limit=10)
            assert [row["event_key"] for row in claimed_b] == ["evt-1"]
            assert claimed_b[0]["payload"] == {"n": 10}

            delivered = store.mark_delivered("tenant_a", [int(claimed_a[0]["id"])])
            assert delivered == [int(claimed_a[0]["id"])]
            assert store.mark_delivered("tenant_a", delivered) == []
            dead = store.move_to_dead_letter(
                "tenant_a", int(claimed_a[1]["id"]), "consumer failed", trace_id="trace-1"
            )
            assert dead is not None
            assert dead["event_key"] == "evt-2" and dead["attempts"] == 1
            assert store.move_to_dead_letter("tenant_a", int(claimed_a[1]["id"]), "again") is None
            assert store.mark_delivered("tenant_b", [int(claimed_b[0]["id"])]) == [
                int(claimed_b[0]["id"])
            ]

            assert store.record_inbox("tenant_a", "worker", "key-1", {"ok": True}) is True
            assert store.record_inbox("tenant_a", "worker", "key-1", {"ok": False}) is False
            assert store.record_inbox("tenant_b", "worker", "key-1", {"ok": True}) is True
            assert store.put_idempotency("tenant_a", "rank", "req-1", {"items": [1]}) is True
            assert store.put_idempotency("tenant_a", "rank", "req-1", {"items": [2]}) is False
            assert store.get_idempotency("tenant_a", "rank", "req-1") == {"items": [1]}
            assert store.get_idempotency("tenant_b", "rank", "req-1") is None
            assert store.get_idempotency("tenant_a", "rank", "missing") is None

        with PostgresOutboxStore(restricted_dsn, tenant_id="tenant_a") as bound:
            assert bound.tenant_id == "tenant_a"
            with pytest.raises(PermissionError, match="bound to a different tenant"):
                bound.enqueue("tenant_b", "forged", "audit", {"x": 1})
            with pytest.raises(PermissionError, match="bound to a different tenant"):
                bound.claim_outbox("tenant_b")

        with psycopg.connect(restricted_dsn) as connection:
            connection.execute("SET app.tenant_id = 'tenant_a'")
            visible = connection.execute("SELECT DISTINCT tenant_id FROM outbox_events").fetchall()
            assert visible == [("tenant_a",)]
            assert connection.execute(
                "SELECT count(*) FROM dead_letter_events WHERE tenant_id = 'tenant_b'"
            ).fetchone() == (0,)
            assert (
                connection.execute(
                    "UPDATE outbox_events SET last_error = 'hacked' WHERE tenant_id = 'tenant_b'"
                ).rowcount
                == 0
            )
            assert (
                connection.execute(
                    "DELETE FROM dead_letter_events WHERE tenant_id = 'tenant_b'"
                ).rowcount
                == 0
            )
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                connection.execute(
                    "INSERT INTO outbox_events "
                    "(tenant_id, event_key, event_type, payload) "
                    "VALUES ('tenant_b', 'injected', 'audit', '{}'::jsonb)"
                )
            connection.rollback()
            connection.execute("SELECT set_config('app.tenant_id', '', false)")
            for table in (
                "outbox_events",
                "inbox_events",
                "idempotency_keys",
                "dead_letter_events",
            ):
                assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
            connection.execute("SET app.tenant_id = 'tenant_a'")
            connection.execute("SET row_security = off")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                connection.execute("SELECT count(*) FROM outbox_events").fetchone()
            connection.rollback()
    finally:
        _drop_login_role(fresh_dsn, login_role)

    with _admin_connection(fresh_dsn) as admin:
        rows = admin.execute(
            "SELECT tenant_id, event_key, status FROM outbox_events ORDER BY tenant_id, event_key"
        ).fetchall()
        assert rows == [
            ("tenant_a", "evt-1", "delivered"),
            ("tenant_a", "evt-2", "dead_letter"),
            ("tenant_b", "evt-1", "delivered"),
        ]
        dead_rows = admin.execute(
            "SELECT tenant_id, event_key, error, trace_id, attempts, replayed_at "
            "FROM dead_letter_events"
        ).fetchall()
        assert dead_rows == [("tenant_a", "evt-2", "consumer failed", "trace-1", 1, None)]
        assert admin.execute("SELECT count(*) FROM inbox_events").fetchone() == (2,)
        assert admin.execute("SELECT count(*) FROM idempotency_keys").fetchone() == (1,)


def test_outbox_dispatcher_scope_and_global_claim(fresh_dsn: str) -> None:
    psycopg = pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    app_role, app_password = _create_login_role(fresh_dsn, "cs_disp_app", APP_ROLE)
    dispatch_role, dispatch_password = _create_login_role(
        fresh_dsn, "cs_disp_worker", DISPATCHER_ROLE
    )
    app_dsn = _dsn_with_credentials(fresh_dsn, app_role, app_password)
    dispatch_dsn = _dsn_with_credentials(fresh_dsn, dispatch_role, dispatch_password)
    try:
        with PostgresOutboxStore(app_dsn) as app_store:
            assert app_store.enqueue("tenant_a", "evt-a", "audit", {"a": 1})["inserted"]
            assert app_store.enqueue("tenant_b", "evt-b", "audit", {"b": 1})["inserted"]
            assert app_store.record_inbox("tenant_a", "worker", "key", {"ok": True})
            with pytest.raises(PermissionError, match="dispatcher-mode"):
                app_store.claim_outbox_global()

        with PostgresOutboxStore(dispatch_dsn, dispatcher=True) as dispatcher:
            assert dispatcher.dispatcher is True
            seen = dispatcher._connection.execute(
                "SELECT tenant_id, event_key FROM outbox_events ORDER BY id"
            ).fetchall()
            assert seen == [("tenant_a", "evt-a"), ("tenant_b", "evt-b")]
            for statement in (
                "SELECT count(*) FROM inbox_events",
                "SELECT count(*) FROM idempotency_keys",
                "SELECT count(*) FROM dead_letter_events",
                "INSERT INTO outbox_events (tenant_id, event_key, event_type, payload) "
                "VALUES ('tenant_a', 'bad', 'audit', '{}'::jsonb)",
                "UPDATE outbox_events SET payload = '{}'::jsonb",
                "UPDATE outbox_events SET tenant_id = 'tenant_b'",
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    dispatcher._connection.execute(statement)
                dispatcher._connection.rollback()
            claimed = dispatcher.claim_outbox_global(limit=10)
            assert [(row["tenant_id"], row["event_key"]) for row in claimed] == [
                ("tenant_a", "evt-a"),
                ("tenant_b", "evt-b"),
            ]
            assert all(row["attempts"] == 1 for row in claimed)
            assert dispatcher.claim_outbox_global(limit=10) == []
            dead = dispatcher.move_to_dead_letter(
                "tenant_b", int(claimed[1]["id"]), "worker failed", trace_id="disp-1"
            )
            assert dead is not None
            assert dead["event_key"] == "evt-b" and int(dead["dead_letter_id"]) > 0
            dispatcher._connection.execute(
                "UPDATE outbox_events SET status = 'delivered', delivered_at = now() "
                "WHERE tenant_id = 'tenant_a' AND event_key = 'evt-a'"
            )
            dispatcher._connection.commit()
            assert dispatcher._connection.execute(
                "SELECT status FROM outbox_events WHERE event_key = 'evt-a'"
            ).fetchone() == ("delivered",)
    finally:
        _drop_login_role(fresh_dsn, app_role)
        _drop_login_role(fresh_dsn, dispatch_role)

    with _admin_connection(fresh_dsn) as admin:
        assert admin.execute(
            "SELECT status FROM outbox_events WHERE event_key = 'evt-b'"
        ).fetchall() == [("dead_letter",)]
        assert admin.execute(
            "SELECT tenant_id, event_key, error, trace_id, attempts "
            "FROM dead_letter_events WHERE event_key = 'evt-b'"
        ).fetchall() == [("tenant_b", "evt-b", "worker failed", "disp-1", 1)]


def test_outbox_claim_skips_rows_locked_by_another_transaction(fresh_dsn: str) -> None:
    psycopg = pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    login_role, password = _create_login_role(fresh_dsn, "cs_lock_app", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with PostgresOutboxStore(restricted_dsn) as store:
            first = store.enqueue("tenant_a", "evt-1", "audit", {"n": 1})
            second = store.enqueue("tenant_a", "evt-2", "audit", {"n": 2})
            with psycopg.connect(restricted_dsn) as locker:
                locker.execute("BEGIN")
                locker.execute("SELECT set_config('app.tenant_id', 'tenant_a', true)")
                locked = locker.execute(
                    "SELECT id FROM outbox_events WHERE status = 'pending' "
                    "ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1"
                ).fetchone()
                assert locked == (first["id"],)
                claimed = store.claim_outbox("tenant_a", limit=10)
                assert [row["id"] for row in claimed] == [second["id"]]
                locker.rollback()
            later = store.claim_outbox("tenant_a", limit=10)
            assert later == [
                {
                    "id": first["id"],
                    "tenant_id": "tenant_a",
                    "event_key": "evt-1",
                    "event_type": "audit",
                    "payload": {"n": 1},
                    "attempts": 1,
                }
            ]
    finally:
        _drop_login_role(fresh_dsn, login_role)


def test_outbox_store_validation_and_privileged_role_rejection(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    with pytest.raises(PersistenceError, match="non-superuser"):
        PostgresOutboxStore(fresh_dsn)
    with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
        PostgresOutboxStore(fresh_dsn, tenant_id="  ", require_restricted_role=False)
    with PostgresOutboxStore(fresh_dsn, require_restricted_role=False) as store:
        with pytest.raises(ValueError, match="tenant_id must be a non-empty string"):
            store.enqueue("", "key", "audit", {"a": 1})
        with pytest.raises(ValueError, match="event_key must be a non-empty string"):
            store.enqueue("tenant_a", " ", "audit", {"a": 1})
        with pytest.raises(ValueError, match="event_type must be a non-empty string"):
            store.enqueue("tenant_a", "key", "", {"a": 1})
        for bad_limit in (0, 1001, True):
            with pytest.raises(ValueError, match="limit must be an integer"):
                store.claim_outbox("tenant_a", limit=bad_limit)  # type: ignore[arg-type]
        for bad_lease in (0.0, -1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="lease_seconds"):
                store.claim_outbox("tenant_a", lease_seconds=bad_lease)
        with pytest.raises(ValueError, match="event_ids"):
            store.mark_delivered("tenant_a", ["bad"])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="event_ids"):
            store.mark_delivered("tenant_a", "bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="event_id must be an integer"):
            store.move_to_dead_letter("tenant_a", "bad", "err")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="error must be a non-empty string"):
            store.move_to_dead_letter("tenant_a", 1, " ")
        with pytest.raises(ValueError, match="trace_id must be a non-empty string"):
            store.move_to_dead_letter("tenant_a", 1, "err", trace_id=" ")
        with pytest.raises(ValueError, match="consumer must be a non-empty string"):
            store.record_inbox("tenant_a", "", "key", {"ok": True})
        with pytest.raises(ValueError, match="idempotency_key must be a non-empty string"):
            store.record_inbox("tenant_a", "worker", "", {"ok": True})
        with pytest.raises(ValueError, match="scope must be a non-empty string"):
            store.put_idempotency("tenant_a", "", "key", {"ok": True})
        with pytest.raises(PermissionError, match="dispatcher-mode"):
            store.claim_outbox_global()


def test_outbox_transaction_commits_and_rolls_back_with_domain_writes(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    login_role, password = _create_login_role(fresh_dsn, "cs_outbox_tx", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with PostgresOutboxStore(restricted_dsn, tenant_id="tenant_a") as store:
            with (
                pytest.raises(RuntimeError, match="abort transaction"),
                store.transaction() as connection,
            ):
                connection.execute(
                    "INSERT INTO tenant_audit_events (tenant_id, event_key, payload) "
                    "VALUES ('tenant_a', 'audit-abort', '{}'::jsonb)"
                )
                assert store.enqueue("tenant_a", "evt-abort", "audit", {"n": 0})["inserted"]
                raise RuntimeError("abort transaction")

            with store.transaction() as connection:
                connection.execute(
                    "INSERT INTO tenant_audit_events (tenant_id, event_key, payload) "
                    "VALUES ('tenant_a', 'audit-commit', '{}'::jsonb)"
                )
                assert store.enqueue("tenant_a", "evt-commit", "audit", {"n": 1})["inserted"]
                assert store.put_idempotency("tenant_a", "rank", "req-tx", {"ok": True})
    finally:
        _drop_login_role(fresh_dsn, login_role)

    with _admin_connection(fresh_dsn) as admin:
        assert admin.execute(
            "SELECT event_key FROM outbox_events ORDER BY event_key"
        ).fetchall() == [("evt-commit",)]
        assert admin.execute(
            "SELECT event_key FROM tenant_audit_events ORDER BY event_key"
        ).fetchall() == [("audit-commit",)]
        assert admin.execute(
            "SELECT response FROM idempotency_keys WHERE idempotency_key = 'req-tx'"
        ).fetchall() == [({"ok": True},)]


def test_tenant_business_data_forced_rls_pooled_reuse_and_atomic_outbox(
    fresh_dsn: str,
) -> None:
    psycopg = pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    business_tables = (
        "tenant_interaction_events",
        "tenant_feature_records",
        "tenant_decisions",
        "tenant_outcomes",
        "tenant_catalog_items",
    )
    all_tenant_tables = {
        *business_tables,
        "tenant_audit_events",
        "outbox_events",
        "inbox_events",
        "idempotency_keys",
        "dead_letter_events",
    }
    with _admin_connection(fresh_dsn) as admin:
        rows = admin.execute(
            "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, "
            "EXISTS (SELECT 1 FROM pg_policy p WHERE p.polrelid = c.oid "
            "AND p.polname = 'tenant_isolation') "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind = 'r' "
            "AND EXISTS (SELECT 1 FROM pg_attribute a WHERE a.attrelid = c.oid "
            "AND a.attname = 'tenant_id' AND a.attnum > 0 AND NOT a.attisdropped) "
            "ORDER BY c.relname"
        ).fetchall()
        assert {row[0] for row in rows} == all_tenant_tables
        assert all(row[1] and row[2] and row[3] for row in rows), rows
        missing_tenant_index: list[str] = []
        for table_name in sorted(all_tenant_tables):
            has_index = admin.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_index i "
                "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0] "
                "WHERE i.indrelid = %s::regclass AND a.attname = 'tenant_id')",
                (table_name,),
            ).fetchone()[0]
            if not has_index:
                missing_tenant_index.append(table_name)
        assert missing_tenant_index == []

    login_role, password = _create_login_role(fresh_dsn, "cs_tenant_data", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    decision = {
        "decision_id": "d1",
        "user_id": "u1",
        "decision_ts": 12.0,
        "policy": "greedy",
        "slate": [7, 8],
    }
    try:
        with PostgresTenantDataStore(restricted_dsn) as store:
            first_event = {
                "event_id": "e1",
                "user_id": "u1",
                "item_id": 7,
                "event_type": "click",
                "event_ts": 10.0,
                "payload": {"src": "t"},
            }
            assert store.append_events("tenant_a", [first_event]) == {
                "accepted": 1,
                "duplicates": 0,
            }
            assert store.append_events("tenant_a", [first_event]) == {
                "accepted": 0,
                "duplicates": 1,
            }
            store.append_events(
                "tenant_b",
                [
                    {
                        "event_id": "e1",
                        "user_id": "u2",
                        "item_id": 8,
                        "event_type": "view",
                        "event_ts": 11.0,
                    }
                ],
            )
            written = store.record_decision(
                "tenant_a",
                decision,
                audit={"event_key": "audit:d1", "payload": {"action": "rank"}},
                outbox={
                    "event_key": "decision:d1",
                    "event_type": "decision.recorded",
                    "payload": {"decision_id": "d1"},
                },
            )
            assert written == {
                "tenant_id": "tenant_a",
                "decision_id": "d1",
                "decision_inserted": True,
                "audit_written": True,
                "outbox_inserted": True,
            }
            again = store.record_decision(
                "tenant_a",
                decision,
                audit={"event_key": "audit:d1", "payload": {"action": "rank"}},
                outbox={
                    "event_key": "decision:d1",
                    "event_type": "decision.recorded",
                    "payload": {"decision_id": "d1"},
                },
            )
            assert again["decision_inserted"] is False
            assert again["outbox_inserted"] is False
            assert again["audit_written"] is True
            store.record_decision(
                "tenant_b",
                {**decision, "user_id": "u2", "decision_ts": 13.0},
            )
            outcome = store.record_outcome(
                "tenant_a",
                {
                    "outcome_id": "o1",
                    "decision_id": "d1",
                    "item_id": 7,
                    "user_id": "u1",
                    "outcome_type": "click",
                    "event_ts": 14.0,
                    "value": 1.0,
                    "payload": {"kind": "click"},
                },
                outbox={
                    "event_key": "outcome:o1",
                    "event_type": "outcome.recorded",
                    "payload": {"outcome_id": "o1"},
                },
            )
            assert outcome["outcome_inserted"] is True
            assert outcome["outbox_inserted"] is True
            feature = {
                "entity_id": "u1",
                "feature_name": "affinity",
                "event_ts": 9.0,
                "value": 0.5,
                "contract_hash": "contract-v2",
            }
            assert store.append_feature("tenant_a", feature) is True
            assert store.append_feature("tenant_a", feature) is False
            store.put_catalog_item("tenant_a", 7, {"title": "tail"})
            store.put_catalog_item("tenant_b", 7, {"title": "other"})
            assert [row["decision_id"] for row in store.list_decisions("tenant_a")] == ["d1"]
            assert store.get_decision("tenant_a", "missing") is None
            assert store.get_decision("tenant_a", "d1")["user_id"] == "u1"
            assert store.get_decision("tenant_b", "d1")["user_id"] == "u2"
            assert [
                row["outcome_id"] for row in store.list_outcomes("tenant_a", decision_id="d1")
            ] == ["o1"]
            assert store.list_outcomes("tenant_b") == []
            events_a = store.list_events("tenant_a")
            assert [(row["event_id"], row["item_id"], row["src"]) for row in events_a] == [
                ("e1", 7, "t")
            ]
            assert store.list_events("tenant_a", event_ids=["e1"])[0]["item_id"] == 7
            assert [row["item_id"] for row in store.list_events("tenant_b")] == [8]

            # Invalid outbox input is rejected before any decision row is written.
            with pytest.raises(ValueError, match="event_type"):
                store.record_decision(
                    "tenant_a",
                    {"decision_id": "d-abort", "user_id": "u1", "decision_ts": 15.0},
                    outbox={"event_key": "bad", "event_type": "", "payload": {}},
                )
            assert store.get_decision("tenant_a", "d-abort") is None
            # Aborting the surrounding transaction rolls back decision, audit and outbox.
            with (
                pytest.raises(RuntimeError, match="abort decision tx"),
                store.transaction("tenant_a"),
            ):
                store.record_decision(
                    "tenant_a",
                    {"decision_id": "d-tx-abort", "user_id": "u1", "decision_ts": 15.5},
                    audit={"event_key": "audit:d-tx-abort", "payload": {"action": "rank"}},
                    outbox={
                        "event_key": "decision:d-tx-abort",
                        "event_type": "decision.recorded",
                        "payload": {"decision_id": "d-tx-abort"},
                    },
                )
                raise RuntimeError("abort decision tx")
            assert store.get_decision("tenant_a", "d-tx-abort") is None
            # Tenant B cannot attach an outcome to a decision that only tenant A owns
            # (forced RLS + composite tenant_id/decision_id foreign key).
            store.record_decision(
                "tenant_a",
                {"decision_id": "d-only-a", "user_id": "u1", "decision_ts": 12.5},
            )
            with pytest.raises(PersistenceError):
                store.record_outcome(
                    "tenant_b",
                    {
                        "outcome_id": "o-cross",
                        "decision_id": "d-only-a",
                        "item_id": 7,
                        "user_id": "u2",
                        "outcome_type": "click",
                        "event_ts": 16.0,
                    },
                )
            assert store.list_outcomes("tenant_b", decision_id="d-only-a") == []
            assert store.get_decision("tenant_b", "d-only-a") is None
            # Reusing an id with different content is a conflict, not a silent duplicate.
            with pytest.raises(PersistenceError, match="decision_id conflict"):
                store.record_decision("tenant_a", {**decision, "policy": "different"})
            with pytest.raises(PersistenceError, match="outbox event_key conflict"):
                store.record_decision(
                    "tenant_a",
                    decision,
                    outbox={
                        "event_key": "decision:d1",
                        "event_type": "decision.recorded",
                        "payload": {"decision_id": "changed"},
                    },
                )
            with pytest.raises(PersistenceError, match="outcome_id conflict"):
                store.record_outcome(
                    "tenant_a",
                    {
                        "outcome_id": "o1",
                        "decision_id": "d1",
                        "item_id": 7,
                        "user_id": "u1",
                        "outcome_type": "click",
                        "event_ts": 14.0,
                        "value": 0.0,
                        "payload": {"kind": "click"},
                    },
                )
            # An open transaction pins the tenant: nested calls cannot switch or overwrite it.
            with store.transaction("tenant_a"):
                with pytest.raises(
                    PermissionError, match="cannot switch inside an open transaction"
                ):
                    store.record_decision(
                        "tenant_b",
                        {"decision_id": "nested-b", "user_id": "u2", "decision_ts": 17.0},
                    )
                with (
                    pytest.raises(PermissionError, match="nested transaction tenant mismatch"),
                    store.transaction("tenant_b"),
                ):
                    pass
                store.record_decision(
                    "tenant_a",
                    {"decision_id": "nested-a", "user_id": "u1", "decision_ts": 17.0},
                )
            assert store.get_decision("tenant_b", "nested-b") is None
            assert store.get_decision("tenant_a", "nested-a") is not None

        with PostgresTenantDataStore(restricted_dsn, tenant_id="tenant_a") as bound:
            assert len(bound.list_decisions("tenant_a")) == 3
            with pytest.raises(PermissionError, match="bound to a different tenant"):
                bound.list_decisions("tenant_b")
            with pytest.raises(PermissionError, match="bound to a different tenant"):
                bound.record_decision(
                    "tenant_b", {"decision_id": "x", "user_id": "u", "decision_ts": 1.0}
                )

        # One pooled connection reused across tenants, then unset: A -> B -> unset.
        with psycopg.connect(restricted_dsn, autocommit=True) as pooled:
            pooled.execute("SELECT set_config('app.tenant_id', 'tenant_a', false)")
            assert pooled.execute("SELECT count(*) FROM tenant_decisions").fetchone() == (3,)
            assert pooled.execute("SELECT item_id FROM tenant_interaction_events").fetchall() == [
                (7,)
            ]
            pooled.execute("SELECT set_config('app.tenant_id', 'tenant_b', false)")
            assert pooled.execute("SELECT count(*) FROM tenant_decisions").fetchone() == (1,)
            assert pooled.execute("SELECT item_id FROM tenant_interaction_events").fetchall() == [
                (8,)
            ]
            assert pooled.execute("SELECT count(*) FROM tenant_outcomes").fetchone() == (0,)
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                pooled.execute(
                    "INSERT INTO tenant_decisions (tenant_id, decision_id, user_id, decision_ts, "
                    "payload) VALUES ('tenant_a', 'inject', 'u', 1.0, '{}'::jsonb)"
                )
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                pooled.execute(
                    "INSERT INTO tenant_catalog_items (tenant_id, item_id, payload) "
                    "VALUES ('tenant_a', 99, '{}'::jsonb)"
                )
            assert (
                pooled.execute(
                    "UPDATE tenant_decisions SET policy = 'x' WHERE tenant_id = 'tenant_a'"
                ).rowcount
                == 0
            )
            assert (
                pooled.execute(
                    "DELETE FROM tenant_interaction_events WHERE tenant_id = 'tenant_a'"
                ).rowcount
                == 0
            )
            # Unset tenant: every tenant-owned business table returns zero rows.
            assert pooled.execute("SELECT set_config('app.tenant_id', '', false)").fetchone() == (
                "",
            )
            for table_name in business_tables:
                assert pooled.execute(f"SELECT count(*) FROM {table_name}").fetchone() == (0,)
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                pooled.execute(
                    "INSERT INTO tenant_decisions (tenant_id, decision_id, user_id, decision_ts, "
                    "payload) VALUES ('tenant_a', 'inject2', 'u', 1.0, '{}'::jsonb)"
                )
            # row_security=off must error instead of bypassing forced RLS.
            pooled.execute("SELECT set_config('app.tenant_id', 'tenant_a', false)")
            pooled.execute("SET row_security = off")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                pooled.execute("SELECT count(*) FROM tenant_decisions").fetchone()
    finally:
        _drop_login_role(fresh_dsn, login_role)

    with _admin_connection(fresh_dsn) as admin:
        assert admin.execute(
            "SELECT tenant_id, decision_id, policy FROM tenant_decisions "
            "ORDER BY tenant_id, decision_id"
        ).fetchall() == [
            ("tenant_a", "d-only-a", None),
            ("tenant_a", "d1", "greedy"),
            ("tenant_a", "nested-a", None),
            ("tenant_b", "d1", "greedy"),
        ]
        assert admin.execute(
            "SELECT event_key FROM outbox_events ORDER BY event_key"
        ).fetchall() == [("decision:d1",), ("outcome:o1",)]
        assert admin.execute(
            "SELECT count(*) FROM tenant_audit_events WHERE tenant_id = 'tenant_a'"
        ).fetchone() == (1,)


def test_tenant_data_store_rejects_table_owner_role(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    from psycopg import sql

    apply_migrations(fresh_dsn)
    owner_role, password = _create_login_role(fresh_dsn, "cs_tenant_owner", APP_ROLE)
    owner_dsn = _dsn_with_credentials(fresh_dsn, owner_role, password)
    try:
        with _admin_connection(fresh_dsn) as admin:
            admin.execute(
                sql.SQL("GRANT USAGE, CREATE ON SCHEMA public TO {}").format(
                    sql.Identifier(owner_role)
                )
            )
            admin.execute(
                sql.SQL("ALTER TABLE tenant_catalog_items OWNER TO {}").format(
                    sql.Identifier(owner_role)
                )
            )
        with pytest.raises(PersistenceError, match="non-owner"):
            PostgresTenantDataStore(owner_dsn)
    finally:
        with _admin_connection(fresh_dsn) as admin:
            current_owner = admin.execute("SELECT current_user").fetchone()[0]
            admin.execute(
                sql.SQL("ALTER TABLE tenant_catalog_items OWNER TO {}").format(
                    sql.Identifier(current_owner)
                )
            )
            admin.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(owner_role)))
        _drop_login_role(fresh_dsn, owner_role)


def test_platform_state_postgres_tenant_data_api_writes_atomically_and_restarts(
    fresh_dsn: str,
) -> None:
    psycopg = pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    # The serving tier refuses superuser/owner/BYPASSRLS DSNs at startup.
    with pytest.raises(ValueError, match="Tenant data RLS store failed to open"):
        PlatformState(tenant_data_dsn=fresh_dsn)
    control_state = PlatformState(state_db_path=fresh_dsn)
    try:
        with pytest.raises(ValueError, match="restricted tenant data store"):
            build_customer_app(control_state, bootstrap_env=False)
        from causal_stream.internal_api import build_ops_app

        with pytest.raises(ValueError, match="restricted tenant data store"):
            build_ops_app(
                control_state,
                ops_api_key="ops_guard_secret_12345",
                bootstrap_env=False,
            )
    finally:
        control_state.close()

    login_role, password = _create_login_role(fresh_dsn, "cs_api_data", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    acme_key = "cs_test_pg_acme_key_12345"
    beta_key = "cs_test_pg_beta_key_12345"
    acme_headers = {"X-API-Key": acme_key}
    beta_headers = {"X-API-Key": beta_key}
    state = PlatformState(rank_timeout_ms=1000.0, tenant_data_dsn=restricted_dsn)
    try:
        assert state.tenant_data_status()["enabled"] is True
        assert state.tenant_data_status()["backend"] == "postgresql_rls"
        assert state.tenant_data_status()["path"] == redact_dsn(restricted_dsn)
        assert state.tenant_data_status()["write_errors"] == 0
        state.create_tenant("acme", api_key=acme_key)
        state.create_tenant("beta", api_key=beta_key)
        catalog = {
            "items": [
                {
                    "item_id": 100 + index,
                    "embedding": [1.0, 0.2 * index, 0.1 * (index % 3)],
                    "uplift": 0.1 + 0.02 * index,
                    "popularity": float(10 - index),
                    "metadata": {"eligible": True},
                }
                for index in range(6)
            ]
        }
        with TestClient(build_customer_app(state, bootstrap_env=False)) as client:
            added = client.post("/v1/catalog/items", headers=acme_headers, json=catalog)
            assert added.status_code == 200, added.text
            with _admin_connection(fresh_dsn) as admin:
                assert admin.execute(
                    "SELECT count(*) FROM tenant_catalog_items WHERE tenant_id = 'acme'"
                ).fetchone() == (6,)
                catalog_row = admin.execute(
                    "SELECT payload FROM tenant_catalog_items "
                    "WHERE tenant_id = 'acme' AND item_id = 100"
                ).fetchone()
                assert catalog_row is not None
                assert catalog_row[0]["item_id"] == 100
                assert catalog_row[0]["embedding"] == [1.0, 0.0, 0.0]
            ranked = client.post(
                "/v1/rank",
                headers=acme_headers,
                json={"request_id": "pg-rank-1", "user_id": "u1", "k": 3},
            )
            assert ranked.status_code == 200, ranked.text
            ranking = ranked.json()
            assert ranking["decision_record"]["schema_version"] == (
                "causalstream.decision-record.v1"
            )
            slate = [int(item["item_id"]) for item in ranking["items"]]
            decision_ts = float(ranking["timestamp"])

            # Replaying the same request returns the stored decision without duplicate rows.
            replay = client.post(
                "/v1/rank",
                headers=acme_headers,
                json={"request_id": "pg-rank-1", "user_id": "u1", "k": 3},
            )
            assert replay.status_code == 200, replay.text
            assert (
                replay.json()["decision_record"]["record_digest"]
                == (ranking["decision_record"]["record_digest"])
            )
            changed = client.post(
                "/v1/rank",
                headers=acme_headers,
                json={"request_id": "pg-rank-1", "user_id": "u2", "k": 3},
            )
            assert changed.status_code == 409, changed.text

            preview = client.post(
                "/v1/recommendations/preview",
                headers=acme_headers,
                json={"user_id": "u1", "k": 3},
            )
            assert preview.status_code == 200, preview.text
            preview_body = preview.json()
            assert preview_body["decision_record"]["schema_version"] == (
                "causalstream.decision-record.v1"
            )
            preview_id = str(preview_body["request_id"])

            events = [
                {
                    "event_id": "pg-click-1",
                    "request_id": "pg-rank-1",
                    "item_id": slate[1],
                    "event_type": "click",
                    "user_id": "u1",
                    "value": 1.0,
                    "event_ts": decision_ts + 1.0,
                },
                {
                    "event_id": "pg-purchase-1",
                    "decision_id": "pg-rank-1",
                    "item_id": slate[2],
                    "event_type": "purchase",
                    "user_id": "u1",
                    "value": 19.5,
                    "event_ts": decision_ts + 2.0,
                },
            ]
            ingested = client.post("/v1/events", headers=acme_headers, json={"events": events})
            assert ingested.status_code == 200, ingested.text
            with _admin_connection(fresh_dsn) as admin:
                assert admin.execute(
                    "SELECT count(*) FROM tenant_outcomes WHERE tenant_id = 'acme'"
                ).fetchone() == (2,)
                assert admin.execute(
                    "SELECT count(*) FROM outbox_events "
                    "WHERE tenant_id = 'acme' AND event_type = 'outcome.recorded'"
                ).fetchone() == (2,)
                assert admin.execute(
                    "SELECT event_id, event_type, item_id FROM tenant_interaction_events "
                    "WHERE tenant_id = 'acme' ORDER BY event_id"
                ).fetchall() == [
                    ("pg-click-1", "click", slate[1]),
                    ("pg-purchase-1", "purchase", slate[2]),
                ]

            duplicate_ingest = client.post(
                "/v1/events", headers=acme_headers, json={"events": events}
            )
            assert duplicate_ingest.status_code == 200, duplicate_ingest.text
            assert duplicate_ingest.json()["accepted"] == 0
            assert duplicate_ingest.json()["duplicates"] == 2

            conflicting = client.post(
                "/v1/events",
                headers=acme_headers,
                json={"events": [{**events[0], "value": 9.0}]},
            )
            assert conflicting.status_code == 409, conflicting.text

            contract = client.post(
                "/v1/features/contract",
                headers=acme_headers,
                json={
                    "version": "v1",
                    "name": "demand",
                    "schema": {"demand": "float"},
                    "max_age_s": 3600.0,
                },
            )
            assert contract.status_code == 200, contract.text
            feature_write = client.post(
                "/v1/features/events",
                headers=acme_headers,
                json={
                    "events": [
                        {
                            "entity_id": "u1",
                            "event_ts": 100.0,
                            "ingested_at": 100.0,
                            "available_at": 100.0,
                            "features": {"demand": 2.5},
                        }
                    ]
                },
            )
            assert feature_write.status_code == 200, feature_write.text
            with _admin_connection(fresh_dsn) as admin:
                assert admin.execute(
                    "SELECT entity_id, feature_name, value, contract_hash IS NOT NULL "
                    "FROM tenant_feature_records WHERE tenant_id = 'acme'"
                ).fetchall() == [("u1", "demand", 2.5, True)]

            # Tenant isolation through the HTTP routes and the shared restricted connection.
            beta_rank = client.post(
                "/v1/rank",
                headers=beta_headers,
                json={"request_id": "beta-rank-1", "user_id": "u2", "k": 2},
            )
            assert beta_rank.status_code == 200, beta_rank.text
            cross_tenant = client.post(
                "/v1/rank",
                headers=acme_headers,
                json={
                    "request_id": "cross-1",
                    "tenant_id": "beta",
                    "user_id": "u1",
                    "k": 2,
                },
            )
            assert cross_tenant.status_code == 403, cross_tenant.text
            beta_preview = client.post(
                "/v1/recommendations/preview",
                headers=beta_headers,
                json={"user_id": "u2", "k": 2},
            )
            assert beta_preview.status_code == 200, beta_preview.text
            beta_preview_id = str(beta_preview.json()["request_id"])
            state.set_kill_switch(
                tenant_id="beta", engaged=True, reason="exercise kill-switch fallback"
            )
            try:
                beta_kill = client.post(
                    "/v1/rank",
                    headers=beta_headers,
                    json={"request_id": "beta-kill-rank-1", "user_id": "u2", "k": 2},
                )
                assert beta_kill.status_code == 200, beta_kill.text
                assert beta_kill.json()["status"] == "kill_switch_fallback"
            finally:
                state.set_kill_switch(
                    tenant_id="beta", engaged=False, reason="release kill-switch fallback"
                )

            # Cold-cache replay/conflict reads the PostgreSQL decision, not rank_replay_cache.
            fresh_state = PlatformState(rank_timeout_ms=1000.0, tenant_data_dsn=restricted_dsn)
            try:
                fresh_state.create_tenant("acme", api_key=acme_key)
                with TestClient(
                    build_customer_app(fresh_state, bootstrap_env=False)
                ) as fresh_client:
                    fresh_replay = fresh_client.post(
                        "/v1/rank",
                        headers=acme_headers,
                        json={"request_id": "pg-rank-1", "user_id": "u1", "k": 3},
                    )
                    assert fresh_replay.status_code == 200, fresh_replay.text
                    assert fresh_replay.json() == ranking
                    fresh_conflict = fresh_client.post(
                        "/v1/rank",
                        headers=acme_headers,
                        json={"request_id": "pg-rank-1", "user_id": "u2", "k": 3},
                    )
                    assert fresh_conflict.status_code == 409, fresh_conflict.text
            finally:
                fresh_state.close()
            with psycopg.connect(restricted_dsn, autocommit=True) as pooled:
                pooled.execute("SELECT set_config('app.tenant_id', 'acme', false)")
                acme_ids = [
                    row[0]
                    for row in pooled.execute(
                        "SELECT decision_id FROM tenant_decisions ORDER BY decision_id"
                    ).fetchall()
                ]
                assert acme_ids == ["pg-rank-1", preview_id]
                assert pooled.execute("SELECT count(*) FROM tenant_catalog_items").fetchone() == (
                    6,
                )
                assert pooled.execute(
                    "SELECT count(*) FROM tenant_interaction_events"
                ).fetchone() == (2,)
                assert pooled.execute("SELECT count(*) FROM tenant_feature_records").fetchone() == (
                    1,
                )
                pooled.execute("SELECT set_config('app.tenant_id', 'beta', false)")
                beta_ids = [
                    row[0]
                    for row in pooled.execute(
                        "SELECT decision_id FROM tenant_decisions ORDER BY decision_id"
                    ).fetchall()
                ]
                assert beta_ids == sorted(["beta-rank-1", "beta-kill-rank-1", beta_preview_id])
                assert pooled.execute("SELECT count(*) FROM tenant_outcomes").fetchone() == (0,)
                for isolated_table in (
                    "tenant_catalog_items",
                    "tenant_interaction_events",
                    "tenant_feature_records",
                ):
                    assert pooled.execute(f"SELECT count(*) FROM {isolated_table}").fetchone() == (
                        0,
                    )
                pooled.execute("SELECT set_config('app.tenant_id', '', false)")
                for table in (
                    "tenant_decisions",
                    "tenant_outcomes",
                    "tenant_audit_events",
                    "tenant_interaction_events",
                    "tenant_catalog_items",
                    "tenant_feature_records",
                    "outbox_events",
                ):
                    assert pooled.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)

            with _admin_connection(fresh_dsn) as admin:
                assert admin.execute(
                    "SELECT tenant_id, count(*) FROM tenant_decisions "
                    "GROUP BY tenant_id ORDER BY tenant_id"
                ).fetchall() == [("acme", 2), ("beta", 3)]
                assert admin.execute(
                    "SELECT outcome_type FROM tenant_outcomes "
                    "WHERE tenant_id = 'acme' ORDER BY outcome_type"
                ).fetchall() == [("click",), ("purchase",)]
                assert admin.execute(
                    "SELECT event_key FROM outbox_events "
                    "WHERE tenant_id = 'acme' ORDER BY event_key"
                ).fetchall() == [
                    ("decision:pg-rank-1",),
                    (f"decision:{preview_id}",),
                    ("outcome:pg-click-1",),
                    ("outcome:pg-purchase-1",),
                ]
                assert admin.execute(
                    "SELECT payload->>'action', payload->>'resource' FROM tenant_audit_events "
                    "WHERE tenant_id = 'acme' ORDER BY (payload->>'id')::int"
                ).fetchall() == [
                    ("rank.serve", "pg-rank-1"),
                    ("recommendation.preview", preview_id),
                ]
            assert state.audit_integrity()["valid"] is True

            # Failure injection: an outbox insert error must roll back the outcome write,
            # and retrying the same event must reconcile the previously missing PG outcome.
            with _admin_connection(fresh_dsn) as admin:
                admin.execute(
                    "CREATE OR REPLACE FUNCTION cs_test_fail_outbox() RETURNS trigger AS $$ "
                    "BEGIN IF NEW.payload->>'decision_id' = 'fail-atomic' "
                    "OR NEW.payload->>'outcome_id' = 'pg-fail-outcome' THEN "
                    "RAISE EXCEPTION 'injected outbox failure'; END IF; RETURN NEW; END; "
                    "$$ LANGUAGE plpgsql"
                )
                admin.execute(
                    "CREATE TRIGGER cs_test_fail_outbox BEFORE INSERT ON outbox_events "
                    "FOR EACH ROW EXECUTE FUNCTION cs_test_fail_outbox()"
                )
            try:
                retry_event = {
                    "event_id": "pg-fail-outcome",
                    "request_id": "pg-rank-1",
                    "item_id": slate[0],
                    "event_type": "click",
                    "user_id": "u1",
                    "value": 1.0,
                    "event_ts": decision_ts + 3.0,
                }
                failed_outcome = client.post(
                    "/v1/events", headers=acme_headers, json={"events": [retry_event]}
                )
                assert failed_outcome.status_code == 503, failed_outcome.text
                with _admin_connection(fresh_dsn) as admin:
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_outcomes WHERE outcome_id = 'pg-fail-outcome'"
                    ).fetchone() == (0,)
                    assert admin.execute(
                        "SELECT count(*) FROM outbox_events "
                        "WHERE payload->>'outcome_id' = 'pg-fail-outcome'"
                    ).fetchone() == (0,)
                with _admin_connection(fresh_dsn) as admin:
                    admin.execute("DROP TRIGGER cs_test_fail_outbox ON outbox_events")
                reconciled = client.post(
                    "/v1/events", headers=acme_headers, json={"events": [retry_event]}
                )
                assert reconciled.status_code == 200, reconciled.text
                assert reconciled.json()["accepted"] == 0
                assert reconciled.json()["duplicates"] == 1
                with _admin_connection(fresh_dsn) as admin:
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_outcomes WHERE outcome_id = 'pg-fail-outcome'"
                    ).fetchone() == (1,)
                    assert admin.execute(
                        "SELECT count(*) FROM outbox_events "
                        "WHERE payload->>'outcome_id' = 'pg-fail-outcome'"
                    ).fetchone() == (1,)
                    admin.execute(
                        "CREATE TRIGGER cs_test_fail_outbox BEFORE INSERT ON outbox_events "
                        "FOR EACH ROW EXECUTE FUNCTION cs_test_fail_outbox()"
                    )
                audit_count_before = len(state.audit_entries(tenant_id="acme"))
                failed = client.post(
                    "/v1/rank",
                    headers=acme_headers,
                    json={"request_id": "fail-atomic", "user_id": "u1", "k": 2},
                )
                assert failed.status_code == 503, failed.text
                assert len(state.audit_entries(tenant_id="acme")) == audit_count_before
                with _admin_connection(fresh_dsn) as admin:
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_decisions WHERE decision_id = 'fail-atomic'"
                    ).fetchone() == (0,)
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_audit_events "
                        "WHERE payload->>'resource' = 'fail-atomic'"
                    ).fetchone() == (0,)
                    assert admin.execute(
                        "SELECT count(*) FROM outbox_events "
                        "WHERE payload->>'decision_id' = 'fail-atomic'"
                    ).fetchone() == (0,)
                assert state.tenant_data_status()["write_errors"] >= 1
                assert state.audit_integrity()["valid"] is False
            finally:
                with _admin_connection(fresh_dsn) as admin:
                    admin.execute("DROP TRIGGER IF EXISTS cs_test_fail_outbox ON outbox_events")
                    admin.execute("DROP FUNCTION IF EXISTS cs_test_fail_outbox()")

            # Failure injection for the catalog, feature and interaction-event mirrors.
            mirror_tables = (
                "tenant_catalog_items",
                "tenant_feature_records",
                "tenant_interaction_events",
            )
            with _admin_connection(fresh_dsn) as admin:
                admin.execute(
                    "CREATE OR REPLACE FUNCTION cs_test_fail_mirror() RETURNS trigger AS $$ "
                    "BEGIN "
                    "IF TG_TABLE_NAME = 'tenant_catalog_items' AND NEW.item_id = 999 THEN "
                    "RAISE EXCEPTION 'injected catalog failure'; "
                    "ELSIF TG_TABLE_NAME = 'tenant_feature_records' "
                    "AND NEW.entity_id = 'fail-feature' THEN "
                    "RAISE EXCEPTION 'injected feature failure'; "
                    "ELSIF TG_TABLE_NAME = 'tenant_interaction_events' "
                    "AND NEW.event_id = 'pg-fail-event' THEN "
                    "RAISE EXCEPTION 'injected event failure'; "
                    "END IF; RETURN NEW; END; $$ LANGUAGE plpgsql"
                )
                for table in mirror_tables:
                    admin.execute(
                        f"CREATE TRIGGER cs_test_fail_mirror BEFORE INSERT ON {table} "
                        "FOR EACH ROW EXECUTE FUNCTION cs_test_fail_mirror()"
                    )
            try:
                errors_before = int(state.tenant_data_status()["write_errors"])
                fail_catalog_payload = {
                    "items": [
                        {
                            "item_id": 999,
                            "embedding": [1.0, 0.0, 0.0],
                            "popularity": 1.0,
                        }
                    ]
                }
                failed_catalog = client.post(
                    "/v1/catalog/items", headers=acme_headers, json=fail_catalog_payload
                )
                assert failed_catalog.status_code == 503, failed_catalog.text
                assert state.list_catalog_items("acme")["total"] == 6
                fail_feature_payload = {
                    "events": [
                        {
                            "entity_id": "fail-feature",
                            "event_ts": 101.0,
                            "features": {"demand": 1.0},
                        }
                    ]
                }
                failed_feature = client.post(
                    "/v1/features/events", headers=acme_headers, json=fail_feature_payload
                )
                assert failed_feature.status_code == 503, failed_feature.text
                unlinked_event = {
                    "event_id": "pg-fail-event",
                    "item_id": slate[0],
                    "event_type": "click",
                    "user_id": "u1",
                    "event_ts": decision_ts + 4.0,
                }
                failed_event = client.post(
                    "/v1/events", headers=acme_headers, json={"events": [unlinked_event]}
                )
                assert failed_event.status_code == 503, failed_event.text
                assert int(state.tenant_data_status()["write_errors"]) == errors_before + 3
                assert state.audit_integrity()["valid"] is False
                not_ready = client.get("/readyz")
                assert not_ready.status_code == 503, not_ready.text
                with _admin_connection(fresh_dsn) as admin:
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_catalog_items WHERE item_id = 999"
                    ).fetchone() == (0,)
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_feature_records "
                        "WHERE entity_id = 'fail-feature'"
                    ).fetchone() == (0,)
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_interaction_events "
                        "WHERE event_id = 'pg-fail-event'"
                    ).fetchone() == (0,)
                with _admin_connection(fresh_dsn) as admin:
                    for table in mirror_tables:
                        admin.execute(f"DROP TRIGGER cs_test_fail_mirror ON {table}")
                retried_catalog = client.post(
                    "/v1/catalog/items", headers=acme_headers, json=fail_catalog_payload
                )
                assert retried_catalog.status_code == 200, retried_catalog.text
                assert state.list_catalog_items("acme")["total"] == 7
                retried_feature = client.post(
                    "/v1/features/events", headers=acme_headers, json=fail_feature_payload
                )
                assert retried_feature.status_code == 200, retried_feature.text
                retried_event = client.post(
                    "/v1/events", headers=acme_headers, json={"events": [unlinked_event]}
                )
                assert retried_event.status_code == 200, retried_event.text
                assert retried_event.json()["accepted"] == 0
                assert retried_event.json()["duplicates"] == 1
                with _admin_connection(fresh_dsn) as admin:
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_catalog_items WHERE item_id = 999"
                    ).fetchone() == (1,)
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_feature_records "
                        "WHERE entity_id = 'fail-feature'"
                    ).fetchone() == (1,)
                    assert admin.execute(
                        "SELECT count(*) FROM tenant_interaction_events "
                        "WHERE event_id = 'pg-fail-event'"
                    ).fetchone() == (1,)
                # The consecutive write-error counter clears after a successful write,
                # so readiness recovers without a process restart.
                assert int(state.tenant_data_status()["write_errors"]) == 0
                assert state.audit_integrity()["valid"] is True
                recovered = client.get("/readyz")
                assert recovered.status_code == 200, recovered.text
                assert recovered.json()["status"] == "ready"
            finally:
                with _admin_connection(fresh_dsn) as admin:
                    for table in mirror_tables:
                        admin.execute(f"DROP TRIGGER IF EXISTS cs_test_fail_mirror ON {table}")
                    admin.execute("DROP FUNCTION IF EXISTS cs_test_fail_mirror()")

        # Process-safe restart: a fresh Python process sees committed outbox rows.
        state.close()
        script = (
            "import json, sys\n"
            "import psycopg\n"
            "conn = psycopg.connect(sys.argv[1])\n"
            "with conn.transaction():\n"
            "    conn.execute(\"SELECT set_config('app.tenant_id', %s, true)\", ('acme',))\n"
            '    keys = [row[0] for row in conn.execute("'
            'SELECT event_key FROM outbox_events ORDER BY event_key").fetchall()]\n'
            "print(json.dumps(keys))\n"
        )
        repo_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-c", script, restricted_dsn],
            cwd=repo_root,
            env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        keys = json.loads(completed.stdout.strip().splitlines()[-1])
        assert keys == [
            "decision:pg-rank-1",
            f"decision:{preview_id}",
            "outcome:pg-click-1",
            "outcome:pg-fail-outcome",
            "outcome:pg-purchase-1",
        ]
    finally:
        state.close()
        _drop_login_role(fresh_dsn, login_role)


def test_tenant_data_store_pooled_isolation_and_bounds(fresh_dsn: str) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    apply_migrations(fresh_dsn)
    login_role, password = _create_login_role(fresh_dsn, "cs_pool_data", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    feature_records = [
        {
            "entity_id": "ua",
            "feature_name": "demand",
            "event_ts": 1.0,
            "value": 2.0,
            "available_at": 1.0,
            "contract_hash": "pool-contract-hash",
        },
        {
            "entity_id": "ua",
            "feature_name": "demand",
            "event_ts": 2.0,
            "value": 3.0,
            "available_at": 2.0,
            "contract_hash": "pool-contract-hash",
        },
    ]
    try:
        with PostgresTenantDataStore(
            restricted_dsn, pool_min_size=1, pool_max_size=2, pool_timeout=5.0
        ) as store:
            status = store.pool_status()
            assert status["enabled"] is True
            assert status["min_size"] == 1
            assert status["max_size"] == 2
            assert status["timeout_s"] == 5.0
            assert status["health_check"] == "ConnectionPool.check_connection"
            store.put_catalog_items("tenant_a", [(1, {"name": "alpha"}), (2, {"name": "alpha2"})])
            store.put_catalog_items("tenant_b", [(1, {"name": "beta"})])
            store.append_events(
                "tenant_a",
                [
                    {
                        "event_id": "a-1",
                        "user_id": "ua",
                        "item_id": 1,
                        "event_type": "click",
                        "event_ts": 1.0,
                        "available_at": 1.0,
                        "payload": {"value": 1.0},
                    }
                ],
            )
            store.append_events(
                "tenant_b",
                [
                    {
                        "event_id": "b-1",
                        "user_id": "ub",
                        "item_id": 1,
                        "event_type": "impression",
                        "event_ts": 2.0,
                        "available_at": 2.0,
                        "payload": {"value": 0.0},
                    }
                ],
            )
            assert store.append_features("tenant_a", feature_records) == {
                "accepted": 2,
                "duplicates": 0,
            }
            assert store.append_features("tenant_a", feature_records) == {
                "accepted": 0,
                "duplicates": 2,
            }
            for _ in range(4):
                with store.transaction("tenant_a") as conn:
                    assert conn.execute(
                        "SELECT tenant_id FROM tenant_catalog_items ORDER BY item_id"
                    ).fetchall() == [("tenant_a",), ("tenant_a",)]
                    assert conn.execute(
                        "SELECT count(*) FROM tenant_interaction_events"
                    ).fetchone() == (1,)
                    assert conn.execute(
                        "SELECT count(*) FROM tenant_feature_records"
                    ).fetchone() == (2,)
                with store.transaction("tenant_b") as conn:
                    assert conn.execute(
                        "SELECT tenant_id, payload->>'name' FROM tenant_catalog_items"
                    ).fetchall() == [("tenant_b", "beta")]
                    assert conn.execute(
                        "SELECT event_id FROM tenant_interaction_events"
                    ).fetchall() == [("b-1",)]
                    assert conn.execute(
                        "SELECT count(*) FROM tenant_feature_records"
                    ).fetchone() == (0,)
            # The pooled connection clears transaction-local tenant context on return.
            with store._lock, store._borrow() as conn:
                assert conn.execute(
                    "SELECT NULLIF(current_setting('app.tenant_id', true), '') IS NULL"
                ).fetchone() == (True,)
                for table in (
                    "tenant_catalog_items",
                    "tenant_interaction_events",
                    "tenant_feature_records",
                ):
                    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
            status = store.pool_status()
            assert 1 <= status["connections"] <= 2
            assert status["requests"] >= 8
            assert status["requests_queued"] >= 0
        with PostgresTenantDataStore(
            restricted_dsn, pool_min_size=1, pool_max_size=1, pool_timeout=5.0
        ) as single:
            for _ in range(3):
                with single.transaction("tenant_a") as conn:
                    assert conn.execute("SELECT count(*) FROM tenant_catalog_items").fetchone() == (
                        2,
                    )
                with single.transaction("tenant_b") as conn:
                    assert conn.execute("SELECT count(*) FROM tenant_catalog_items").fetchone() == (
                        1,
                    )
            stats = single.pool_status()
            assert stats["connections"] == 1
            assert stats["requests"] >= 6
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresTenantDataStore(restricted_dsn, pool_min_size=3, pool_max_size=1)
        with pytest.raises(ValueError, match="pool_timeout"):
            PostgresTenantDataStore(restricted_dsn, pool_timeout=0.0)
    finally:
        _drop_login_role(fresh_dsn, login_role)


def test_tenant_data_store_pool_runs_concurrent_transactions_and_falls_back(
    fresh_dsn: str,
) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    apply_migrations(fresh_dsn)
    login_role, password = _create_login_role(fresh_dsn, "cs_pool_conc", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with PostgresTenantDataStore(
            restricted_dsn, pool_min_size=1, pool_max_size=2, pool_timeout=2.0
        ) as store:
            store.put_catalog_items("tenant_a", [(1, {"name": "alpha"})])
            store.put_catalog_items("tenant_b", [(2, {"name": "beta"})])
            barrier = threading.Barrier(2, timeout=8.0)
            results: list[tuple[str, int]] = []
            errors: list[BaseException] = []

            def concurrent_reader(tenant_id: str) -> None:
                try:
                    with store.transaction(tenant_id) as conn:
                        pid = int(conn.execute("SELECT pg_backend_pid()").fetchone()[0])
                        assert conn.execute(
                            "SELECT count(*) FROM tenant_catalog_items"
                        ).fetchone() == (1,)
                        # Both threads must hold their own pooled connection at the same time.
                        barrier.wait()
                        results.append((tenant_id, pid))
                except BaseException as exc:  # pragma: no cover - surfaced in assertion below
                    errors.append(exc)
                    with contextlib.suppress(Exception):
                        barrier.abort()

            threads = [
                threading.Thread(target=concurrent_reader, args=(tenant_id,))
                for tenant_id in ("tenant_a", "tenant_b")
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=20)
            assert not errors, errors
            assert len(results) == 2
            assert {tenant_id for tenant_id, _ in results} == {"tenant_a", "tenant_b"}
            assert len({pid for _, pid in results}) == 2

        # Pool exhaustion: a second thread times out while the only connection is held.
        with PostgresTenantDataStore(
            restricted_dsn, pool_min_size=1, pool_max_size=1, pool_timeout=0.25
        ) as store:
            outcome: dict[str, Any] = {}
            with store.transaction("tenant_a"):
                started = time.monotonic()

                def blocked_reader() -> None:
                    try:
                        store.list_decisions("tenant_a")
                    except PersistenceError as exc:
                        outcome["error"] = str(exc)
                    outcome["elapsed"] = time.monotonic() - started

                reader = threading.Thread(target=blocked_reader)
                reader.start()
                reader.join(timeout=10)
                assert "pool checkout failed" in str(outcome.get("error"))
                assert 0.2 <= float(outcome.get("elapsed", 0.0)) < 5.0
            assert store.list_decisions("tenant_a") == []

        # Single-connection fallback (pool disabled) still works and pins tenant context.
        with PostgresTenantDataStore(restricted_dsn, use_pool=False) as fallback:
            status = fallback.pool_status()
            assert status["enabled"] is False
            assert status["connections"] is None
            fallback.append_events(
                "tenant_a",
                [
                    {
                        "event_id": "fallback-1",
                        "user_id": "ua",
                        "item_id": 1,
                        "event_type": "click",
                        "event_ts": 1.0,
                    }
                ],
            )
            with fallback.transaction("tenant_a") as outer:
                with fallback.transaction("tenant_a") as nested:
                    assert nested.execute(
                        "SELECT count(*) FROM tenant_interaction_events"
                    ).fetchone() == (1,)
                assert outer.execute(
                    "SELECT NULLIF(current_setting('app.tenant_id', true), '')"
                ).fetchone() == ("tenant_a",)
            assert [row["event_id"] for row in fallback.list_events("tenant_a")] == ["fallback-1"]
            assert fallback.list_events("tenant_b") == []
            with (
                pytest.raises(PermissionError, match="nested transaction tenant mismatch"),
                fallback.transaction("tenant_a"),
                fallback.transaction("tenant_b"),
            ):
                pass
    finally:
        _drop_login_role(fresh_dsn, login_role)


def test_pgvector_iterative_scan_relaxed_order_recall_and_rls(fresh_dsn: str) -> None:
    psycopg = pytest.importorskip("psycopg")
    from causal_stream.pgvector import apply_filtered_hnsw_settings, filtered_vector_search

    apply_migrations(fresh_dsn)
    vector_ddl = (
        Path(__file__).resolve().parents[1]
        / "deploy"
        / "postgres"
        / "pgvector"
        / "0001_tenant_embeddings.sql"
    ).read_text(encoding="utf-8")
    with _admin_connection(fresh_dsn) as admin:
        try:
            admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except psycopg.Error as exc:
            pytest.skip(f"pgvector extension unavailable in this PostgreSQL: {exc}")
        version_row = admin.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        assert version_row is not None
        version = str(version_row[0])
        parsed = tuple(int(part) for part in version.split(".")[:2])
        if parsed < (0, 8):
            pytest.skip(
                f"BLK-31 needs pgvector >= 0.8 for real hnsw.iterative_scan; found {version}. "
                "Run deploy/postgres/pgvector/build_embedded_pgvector.sh for the embedded "
                "pgserver test install."
            )
        admin.execute(vector_ddl)
        admin.execute("SELECT set_config('app.tenant_id', '', false)")
        dim = 64
        query = [0.0] * dim
        query[0] = 1.0

        def literal(values: list[float]) -> str:
            norm = sum(value * value for value in values) ** 0.5
            return "[" + ",".join(repr(value / norm) for value in values) + "]"

        # Tenant B has 300 items closer to the query than every tenant A item;
        # tenant A has 30 items. A selective tenant filter over the HNSW index
        # must still return 20 tenant A rows with iterative scan enabled.
        rows: list[tuple[str, int, str]] = []
        for index in range(300):
            vector = list(query)
            vector[1] = 0.002 * (index + 1) / 300.0
            rows.append(("tenant_b", 10000 + index, literal(vector)))
        for index in range(30):
            vector = list(query)
            vector[1] = 0.5 + 0.001 * index
            rows.append(("tenant_a", index, literal(vector)))
        with admin.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO tenant_embedding_items (tenant_id, item_id, embedding) "
                "VALUES (%s, %s, %s::vector)",
                rows,
            )
        admin.execute("ANALYZE tenant_embedding_items")

    login_role, password = _create_login_role(fresh_dsn, "cs_pgv_data", APP_ROLE)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    query_literal = literal(query)
    filtered_sql = (
        "SELECT item_id FROM tenant_embedding_items "
        "WHERE tenant_id = NULLIF(current_setting('app.tenant_id', true), '') "
        "ORDER BY embedding <=> %s::vector LIMIT 20"
    )
    try:
        with psycopg.connect(restricted_dsn) as conn:
            # 1) Baseline without iterative scan: the HNSW index returns < LIMIT rows.
            with conn.transaction():
                conn.execute("SELECT set_config('app.tenant_id', %s, true)", ("tenant_a",))
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute("SET LOCAL enable_bitmapscan = off")
                conn.execute("SET LOCAL enable_sort = off")
                conn.execute("SET LOCAL hnsw.iterative_scan = off")
                conn.execute("SET LOCAL hnsw.ef_search = 8")
                baseline = conn.execute(filtered_sql, (query_literal,)).fetchall()
                assert len(baseline) < 20
                assert all(0 <= int(row[0]) < 30 for row in baseline)
                plan = "\n".join(
                    str(row[0])
                    for row in conn.execute("EXPLAIN " + filtered_sql, (query_literal,)).fetchall()
                )
                assert "tenant_embedding_items_embedding_hnsw_idx" in plan

            # 2) Real relaxed_order iterative scan returns the full LIMIT for tenant A.
            with conn.transaction():
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute("SET LOCAL enable_bitmapscan = off")
                conn.execute("SET LOCAL enable_sort = off")
                settings = apply_filtered_hnsw_settings(
                    conn,
                    iterative_scan="relaxed_order",
                    ef_search=8,
                    max_scan_tuples=1234,
                )
                assert settings[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"
                assert conn.execute("SHOW hnsw.iterative_scan").fetchone() == ("relaxed_order",)
                assert conn.execute("SHOW hnsw.max_scan_tuples").fetchone() == ("1234",)
                relaxed = filtered_vector_search(
                    conn,
                    query,
                    limit=20,
                    tenant_id="tenant_a",
                    iterative_scan="relaxed_order",
                    ef_search=8,
                    max_scan_tuples=1234,
                )
                assert len(relaxed) == 20
                assert all(0 <= item_id < 30 for item_id, _score in relaxed)
                assert [score for _item, score in relaxed] == sorted(
                    (score for _item, score in relaxed), reverse=True
                )
            # SET LOCAL settings are cleared when the transaction ends.
            assert conn.execute("SHOW hnsw.iterative_scan").fetchone() == ("off",)

            # 3) Strict order iterative scan also fills the LIMIT.
            with conn.transaction():
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute("SET LOCAL enable_bitmapscan = off")
                conn.execute("SET LOCAL enable_sort = off")
                strict = filtered_vector_search(
                    conn,
                    query,
                    limit=20,
                    tenant_id="tenant_a",
                    iterative_scan="strict_order",
                    ef_search=8,
                )
                assert len(strict) == 20
                assert all(0 <= item_id < 30 for item_id, _score in strict)

            # 4) Tenant B sees only its own rows (prefix scan is filled iteratively too).
            with conn.transaction():
                conn.execute("SELECT set_config('app.tenant_id', %s, true)", ("tenant_b",))
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute("SET LOCAL enable_bitmapscan = off")
                conn.execute("SET LOCAL enable_sort = off")
                conn.execute("SET LOCAL hnsw.iterative_scan = off")
                conn.execute("SET LOCAL hnsw.ef_search = 8")
                b_baseline = conn.execute(filtered_sql, (query_literal,)).fetchall()
                assert len(b_baseline) < 20
                conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                b_rows = conn.execute(filtered_sql, (query_literal,)).fetchall()
                assert len(b_rows) == 20
                assert all(int(row[0]) >= 10000 for row in b_rows)

            # 5) Unset tenant returns zero rows and an explicit tenant is required.
            with conn.transaction():
                conn.execute("SELECT set_config('app.tenant_id', '', true)")
                assert conn.execute("SELECT count(*) FROM tenant_embedding_items").fetchone() == (
                    0,
                )
            with pytest.raises(ValueError, match="explicit non-empty"):
                filtered_vector_search(conn, query, limit=5, tenant_id="")

            # 6) Forced RLS blocks cross-tenant inserts.
            with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                conn.execute("SELECT set_config('app.tenant_id', %s, true)", ("tenant_b",))
                conn.execute(
                    "INSERT INTO tenant_embedding_items (tenant_id, item_id, embedding) "
                    "VALUES ('tenant_a', 999, %s::vector)",
                    (query_literal,),
                )
    finally:
        _drop_login_role(fresh_dsn, login_role)
