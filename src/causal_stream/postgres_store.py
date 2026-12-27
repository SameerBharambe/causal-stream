"""PostgreSQL persistence for the CausalStream control plane and tenant rows.

Three stores live here:

* :class:`PostgresControlPlaneStore` implements the same snapshot contract as the
  SQLite :class:`causal_stream.persistence.ControlPlaneStore`. Saves lock the
  single snapshot row and enforce an optimistic revision guard, so a concurrent
  writer receives :class:`PersistenceConflict` instead of overwriting newer state.
* :class:`TenantScopedStore` reads and writes ``tenant_audit_events`` through
  PostgreSQL row-level security. Each transaction sets ``app.tenant_id`` with
  ``set_config(..., true)``; the migration enables and forces RLS and grants the
  table only to the non-superuser ``causalstream_app`` role.
* :class:`PostgresOutboxStore` provides tenant-scoped transactional outbox,
  inbox, idempotency and dead-letter helpers. Migration ``0003_tenant_outbox``
  applies forced RLS to all four tables and adds a narrowly scoped
  ``causalstream_outbox_dispatcher`` role that can only read/update outbox rows.
* :class:`PostgresTenantDataStore` covers tenant-owned business tables from
  migration ``0004_tenant_business_data`` (interaction events, feature history,
  decisions, outcomes, catalog items), all with forced RLS and tenant_id
  B-tree indexes. Decision/outcome writes can include audit and outbox rows in
  the same transaction.

``psycopg`` is an optional dependency (``uv sync --extra postgres``). It is
imported lazily so the core package and SQLite mode work without it.

Schema changes live in ``deploy/postgres/migrations``. The same SQL is embedded
here so a wheel or container image can migrate without shipping the repository
tree; ``tests/test_postgres_store.py`` asserts that both copies stay identical.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from .snapshot_contract import (
    SCHEMA_VERSION,
    PersistenceConflict,
    PersistenceCorruption,
    PersistenceError,
    _canonical_payload,
    decode_snapshot_row,
    is_postgres_target,
)
from .telemetry import instrumented

# Alias the builtin because TenantScopedStore.list shadows it inside the class body.
_ListAlias = list

__all__ = [
    "DISPATCHER_ROLE",
    "MIGRATIONS",
    "PostgresControlPlaneStore",
    "PostgresOutboxStore",
    "PostgresTenantDataStore",
    "TenantScopedStore",
    "apply_migrations",
    "is_postgres_target",
    "redact_dsn",
]

APP_ROLE = "causalstream_app"
DISPATCHER_ROLE = "causalstream_outbox_dispatcher"
_OUTBOX_TABLES = (
    "outbox_events",
    "inbox_events",
    "idempotency_keys",
    "dead_letter_events",
)
_TENANT_TABLE = "tenant_audit_events"
_KEYWORD_PASSWORD_RE = re.compile(r"(?i)((?:ssl)?password\s*=\s*)('(?:\\.|[^'])*'|\S+)")
_QUERY_PASSWORD_RE = re.compile(r"(?i)([?&][^=&]*(?:password|passwd|pwd)[^=&]*=)[^&#]*")

_MIGRATION_0001_SQL = """
-- 0001_control_plane.sql: global control-plane snapshot with revision guard.
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS control_plane_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision BIGINT NOT NULL CHECK (revision >= 0),
    schema_version INTEGER NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    checksum TEXT NOT NULL,
    payload TEXT NOT NULL
);
INSERT INTO schema_migrations (version) VALUES ('0001_control_plane')
    ON CONFLICT (version) DO NOTHING;
""".strip()

_MIGRATION_0002_SQL = """
-- 0002_tenant_rls.sql: tenant-scoped table with forced row-level security.
CREATE TABLE IF NOT EXISTS tenant_audit_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, event_key)
);
CREATE INDEX IF NOT EXISTS tenant_audit_events_tenant_idx
    ON tenant_audit_events (tenant_id, id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
END
$$;

ALTER TABLE tenant_audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_audit_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON tenant_audit_events;
CREATE POLICY tenant_isolation ON tenant_audit_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT USAGE ON SCHEMA public TO causalstream_app;
GRANT SELECT, INSERT, UPDATE ON control_plane_snapshot TO causalstream_app;
GRANT SELECT ON schema_migrations TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_audit_events TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE tenant_audit_events_id_seq TO causalstream_app;

INSERT INTO schema_migrations (version) VALUES ('0002_tenant_rls')
    ON CONFLICT (version) DO NOTHING;
""".strip()

_MIGRATION_0003_SQL = """
-- 0003_tenant_outbox.sql: tenant-owned transactional outbox, inbox, idempotency
-- keys and dead-letter events with forced row-level security.
CREATE TABLE IF NOT EXISTS outbox_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    event_type TEXT NOT NULL CHECK (length(event_type) > 0),
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'delivered', 'dead_letter')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    delivered_at TIMESTAMPTZ,
    last_error TEXT,
    UNIQUE (tenant_id, event_key)
);

CREATE TABLE IF NOT EXISTS inbox_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    consumer TEXT NOT NULL CHECK (length(consumer) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    payload JSONB NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, consumer, idempotency_key)
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    scope TEXT NOT NULL CHECK (length(scope) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    response JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, scope, idempotency_key)
);

CREATE TABLE IF NOT EXISTS dead_letter_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    event_type TEXT NOT NULL CHECK (length(event_type) > 0),
    payload JSONB NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    trace_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    replayed_at TIMESTAMPTZ,
    replay_count INTEGER NOT NULL DEFAULT 0 CHECK (replay_count >= 0)
);

CREATE INDEX IF NOT EXISTS outbox_events_claim_idx
    ON outbox_events (status, available_at, id);
CREATE INDEX IF NOT EXISTS outbox_events_tenant_idx
    ON outbox_events (tenant_id, id);
CREATE INDEX IF NOT EXISTS inbox_events_tenant_idx
    ON inbox_events (tenant_id, consumer, id);
CREATE INDEX IF NOT EXISTS idempotency_keys_tenant_idx
    ON idempotency_keys (tenant_id, scope, created_at);
CREATE INDEX IF NOT EXISTS dead_letter_events_tenant_idx
    ON dead_letter_events (tenant_id, replayed_at, id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_outbox_dispatcher') THEN
        CREATE ROLE causalstream_outbox_dispatcher NOLOGIN NOSUPERUSER NOCREATEDB
            NOCREATEROLE NOINHERIT NOBYPASSRLS;
    END IF;
    IF EXISTS (
        SELECT 1
        FROM pg_auth_members m
        JOIN pg_roles r ON r.oid = m.roleid
        JOIN pg_roles u ON u.oid = m.member
        WHERE r.rolname = 'causalstream_outbox_dispatcher'
          AND u.rolname = 'causalstream_app'
    ) THEN
        REVOKE causalstream_outbox_dispatcher FROM causalstream_app;
    END IF;
    IF EXISTS (
        SELECT 1
        FROM pg_auth_members m
        JOIN pg_roles r ON r.oid = m.roleid
        JOIN pg_roles u ON u.oid = m.member
        WHERE r.rolname = 'causalstream_app'
          AND u.rolname = 'causalstream_outbox_dispatcher'
    ) THEN
        REVOKE causalstream_app FROM causalstream_outbox_dispatcher;
    END IF;
END
$$;

ALTER TABLE outbox_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE outbox_events FORCE ROW LEVEL SECURITY;
ALTER TABLE inbox_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE inbox_events FORCE ROW LEVEL SECURITY;
ALTER TABLE idempotency_keys ENABLE ROW LEVEL SECURITY;
ALTER TABLE idempotency_keys FORCE ROW LEVEL SECURITY;
ALTER TABLE dead_letter_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE dead_letter_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON outbox_events;
CREATE POLICY tenant_isolation ON outbox_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON inbox_events;
CREATE POLICY tenant_isolation ON inbox_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON idempotency_keys;
CREATE POLICY tenant_isolation ON idempotency_keys
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON dead_letter_events;
CREATE POLICY tenant_isolation ON dead_letter_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- The dispatcher role is the only global cross-tenant worker. It can read and
-- update only outbox_events, and can INSERT dead-letter records for events it
-- claims; it cannot read/update/delete inbox, idempotency or dead-letter rows
-- and cannot update outbox tenant_id, payload or event data.
DROP POLICY IF EXISTS outbox_dispatcher_global ON outbox_events;
CREATE POLICY outbox_dispatcher_global ON outbox_events
    FOR ALL TO causalstream_outbox_dispatcher
    USING (true)
    WITH CHECK (true);

DROP POLICY IF EXISTS dead_letter_dispatcher_insert ON dead_letter_events;
CREATE POLICY dead_letter_dispatcher_insert ON dead_letter_events
    FOR INSERT TO causalstream_outbox_dispatcher
    WITH CHECK (true);

REVOKE ALL PRIVILEGES ON outbox_events, inbox_events, idempotency_keys, dead_letter_events
    FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO causalstream_app;
GRANT USAGE ON SCHEMA public TO causalstream_outbox_dispatcher;
GRANT SELECT, INSERT, UPDATE, DELETE ON outbox_events, inbox_events, idempotency_keys,
    dead_letter_events TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE outbox_events_id_seq, inbox_events_id_seq,
    dead_letter_events_id_seq TO causalstream_app;
GRANT SELECT ON outbox_events TO causalstream_outbox_dispatcher;
GRANT UPDATE (status, attempts, available_at, delivered_at, last_error)
    ON outbox_events TO causalstream_outbox_dispatcher;
GRANT INSERT ON dead_letter_events TO causalstream_outbox_dispatcher;
GRANT USAGE, SELECT ON SEQUENCE dead_letter_events_id_seq
    TO causalstream_outbox_dispatcher;

INSERT INTO schema_migrations (version) VALUES ('0003_tenant_outbox')
    ON CONFLICT (version) DO NOTHING;
""".strip()

_MIGRATION_0004_SQL = """
-- 0004_tenant_business_data.sql: tenant-owned business data tables with forced
-- row-level security: interaction events, feature history, decisions, outcomes
-- and catalog items. Every table is tenant-scoped by a composite key or unique
-- constraint and a tenant_id B-tree index.
CREATE TABLE IF NOT EXISTS tenant_interaction_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_id TEXT NOT NULL CHECK (length(event_id) > 0),
    user_id TEXT NOT NULL CHECK (length(user_id) > 0),
    item_id BIGINT NOT NULL CHECK (item_id >= 0),
    event_type TEXT NOT NULL CHECK (length(event_type) > 0),
    event_ts DOUBLE PRECISION NOT NULL,
    available_at DOUBLE PRECISION,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, event_id)
);

CREATE TABLE IF NOT EXISTS tenant_feature_records (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    entity_id TEXT NOT NULL CHECK (length(entity_id) > 0),
    feature_name TEXT NOT NULL CHECK (length(feature_name) > 0),
    event_ts DOUBLE PRECISION NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    contract_hash TEXT,
    available_at DOUBLE PRECISION,
    ingested_at DOUBLE PRECISION NOT NULL DEFAULT extract(epoch FROM now()),
    UNIQUE (tenant_id, entity_id, feature_name, event_ts)
);

CREATE TABLE IF NOT EXISTS tenant_decisions (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    decision_id TEXT NOT NULL CHECK (length(decision_id) > 0),
    user_id TEXT NOT NULL CHECK (length(user_id) > 0),
    decision_ts DOUBLE PRECISION NOT NULL,
    policy TEXT,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, decision_id)
);

CREATE TABLE IF NOT EXISTS tenant_outcomes (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    outcome_id TEXT NOT NULL CHECK (length(outcome_id) > 0),
    decision_id TEXT NOT NULL CHECK (length(decision_id) > 0),
    item_id BIGINT NOT NULL,
    user_id TEXT NOT NULL CHECK (length(user_id) > 0),
    outcome_type TEXT NOT NULL CHECK (length(outcome_type) > 0),
    event_ts DOUBLE PRECISION NOT NULL,
    value DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, outcome_id),
    FOREIGN KEY (tenant_id, decision_id)
        REFERENCES tenant_decisions (tenant_id, decision_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tenant_catalog_items (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    item_id BIGINT NOT NULL CHECK (item_id >= 0),
    payload JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, item_id)
);

CREATE INDEX IF NOT EXISTS tenant_interaction_events_tenant_idx
    ON tenant_interaction_events (tenant_id, user_id, event_ts);
CREATE INDEX IF NOT EXISTS tenant_feature_records_tenant_idx
    ON tenant_feature_records (tenant_id, entity_id, feature_name, event_ts);
CREATE INDEX IF NOT EXISTS tenant_decisions_tenant_idx
    ON tenant_decisions (tenant_id, user_id, decision_ts);
CREATE INDEX IF NOT EXISTS tenant_outcomes_tenant_idx
    ON tenant_outcomes (tenant_id, decision_id, item_id);
CREATE INDEX IF NOT EXISTS tenant_catalog_items_tenant_idx
    ON tenant_catalog_items (tenant_id, item_id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
END
$$;

ALTER TABLE tenant_interaction_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_interaction_events FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_feature_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_feature_records FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_decisions FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_outcomes ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_outcomes FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_catalog_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_catalog_items FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON tenant_interaction_events;
CREATE POLICY tenant_isolation ON tenant_interaction_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_feature_records;
CREATE POLICY tenant_isolation ON tenant_feature_records
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_decisions;
CREATE POLICY tenant_isolation ON tenant_decisions
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_outcomes;
CREATE POLICY tenant_isolation ON tenant_outcomes
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_catalog_items;
CREATE POLICY tenant_isolation ON tenant_catalog_items
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_interaction_events TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_feature_records TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_decisions TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_outcomes TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_catalog_items TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE tenant_interaction_events_id_seq TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE tenant_feature_records_id_seq TO causalstream_app;

INSERT INTO schema_migrations (version) VALUES ('0004_tenant_business_data')
    ON CONFLICT (version) DO NOTHING;"""


MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("0001_control_plane", _MIGRATION_0001_SQL),
    ("0002_tenant_rls", _MIGRATION_0002_SQL),
    ("0003_tenant_outbox", _MIGRATION_0003_SQL),
    ("0004_tenant_business_data", _MIGRATION_0004_SQL),
)


def _load_psycopg() -> Any:
    """Import psycopg lazily and turn a missing extra into a clear error."""
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise PersistenceError(
            "PostgreSQL persistence requires the optional 'postgres' extra "
            "(install with: uv sync --extra postgres)"
        ) from exc
    return psycopg


def _load_connection_pool() -> Any | None:
    """Return psycopg_pool.ConnectionPool when the optional pool package is installed."""
    try:
        from psycopg_pool import ConnectionPool
    except ImportError:  # pragma: no cover - exercised only without extra
        return None
    return ConnectionPool


def redact_dsn(dsn: str) -> str:
    """Return a DSN safe for logs and status output (passwords replaced by ``***``)."""
    text = str(dsn).strip()
    if text.lower().startswith(("postgresql://", "postgres://")):
        try:
            parts = urlsplit(text)
            if parts.password is not None:
                host = parts.hostname or ""
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                userinfo = f"{quote(parts.username or '', safe='')}:***"
                netloc = f"{userinfo}@{host}"
                port = parts.port
                if port is not None:
                    netloc = f"{netloc}:{port}"
                text = urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))
        except ValueError:
            pass
        # URLs only use query parameters here; keyword matching would swallow
        # following parameters because values are whitespace-delimited.
        return _QUERY_PASSWORD_RE.sub(r"\1***", text)
    redacted = _KEYWORD_PASSWORD_RE.sub(r"\1***", text)
    return _QUERY_PASSWORD_RE.sub(r"\1***", redacted)


def _validate_dsn(dsn: str) -> str:
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("PostgreSQL state DSN must not be empty")
    raw = dsn.strip()
    if not is_postgres_target(raw):
        raise ValueError("PostgreSQL state DSN must be a postgresql:// URL or keyword conninfo")
    return raw


def apply_migrations(dsn: str, *, connect_timeout: int = 10) -> list[str]:
    """Apply every idempotent SQL migration and return the applied version names."""
    raw = _validate_dsn(dsn)
    psycopg = _load_psycopg()
    applied: list[str] = []
    try:
        with psycopg.connect(raw, connect_timeout=connect_timeout, autocommit=True) as connection:
            for version, sql_text in MIGRATIONS:
                connection.execute(sql_text)
                applied.append(version)
    except psycopg.Error as exc:
        raise PersistenceError(f"Cannot apply PostgreSQL migrations: {exc}") from exc
    return applied


def _pending_migrations(connection: Any) -> list[tuple[str, str]]:
    """Return migrations not recorded in ``schema_migrations`` (all when absent)."""
    has_registry = bool(
        connection.execute("SELECT to_regclass('schema_migrations') IS NOT NULL").fetchone()[0]
    )
    if not has_registry:
        return list(MIGRATIONS)
    applied = {
        str(row[0])
        for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
    }
    return [(version, sql_text) for version, sql_text in MIGRATIONS if version not in applied]


class PostgresControlPlaneStore:
    """PostgreSQL-backed control-plane snapshot store with row locking and checksum."""

    backend = "postgresql"

    def __init__(
        self,
        dsn: str,
        *,
        auto_migrate: bool = True,
        connect_timeout: int = 5,
    ) -> None:
        raw = _validate_dsn(dsn)
        self.path = redact_dsn(raw)
        self._dsn = raw
        self._lock = threading.RLock()
        self._closed = False
        psycopg = _load_psycopg()
        try:
            connection = psycopg.connect(raw, connect_timeout=connect_timeout)
        except psycopg.Error as exc:
            raise PersistenceError(f"Cannot open PostgreSQL state database: {exc}") from exc
        self._connection: Any = connection
        try:
            has_table = bool(
                connection.execute(
                    "SELECT to_regclass('control_plane_snapshot') IS NOT NULL"
                ).fetchone()[0]
            )
            if not has_table and not auto_migrate:
                raise PersistenceError(
                    "PostgreSQL state schema is missing; apply deploy/postgres/migrations "
                    "or call causal_stream.postgres_store.apply_migrations(dsn)"
                )
            if auto_migrate:
                for _version, sql_text in _pending_migrations(connection):
                    connection.execute(sql_text)
            connection.commit()
        except PersistenceError:
            connection.close()
            raise
        except psycopg.Error as exc:
            connection.close()
            raise PersistenceError(f"Cannot initialize PostgreSQL state schema: {exc}") from exc
        self._driver = psycopg

    def load(self) -> tuple[int, dict[str, Any]] | None:
        """Return ``(revision, snapshot)`` or ``None`` for an empty database."""
        with self._lock:
            try:
                row = self._connection.execute(
                    "SELECT revision, schema_version, checksum, payload "
                    "FROM control_plane_snapshot WHERE id = 1"
                ).fetchone()
                self._connection.commit()
            except self._driver.Error as exc:
                self._rollback_quietly()
                raise PersistenceError(f"Cannot read PostgreSQL state database: {exc}") from exc
        if row is None:
            return None
        return decode_snapshot_row(row[0], row[1], row[2], row[3])

    def save(self, payload: Mapping[str, Any], *, expected_revision: int) -> int:
        """Commit a snapshot atomically; stale revisions raise :class:`PersistenceConflict`."""
        raw = _canonical_payload(payload)
        checksum = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        new_revision = int(expected_revision) + 1
        with self._lock:
            try:
                with self._connection.transaction():
                    row = self._connection.execute(
                        "SELECT revision FROM control_plane_snapshot WHERE id = 1 FOR UPDATE"
                    ).fetchone()
                    if row is None:
                        if int(expected_revision) != 0:
                            raise PersistenceConflict(
                                f"State database revision changed from {expected_revision} to 0"
                            )
                        inserted = self._connection.execute(
                            "INSERT INTO control_plane_snapshot "
                            "(id, revision, schema_version, updated_at, checksum, payload) "
                            "VALUES (1, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
                            (new_revision, SCHEMA_VERSION, time.time(), checksum, raw),
                        )
                        if inserted.rowcount == 0:
                            raise PersistenceConflict(
                                "State database was initialized by another writer; reload required"
                            )
                    else:
                        current = int(row[0])
                        if current != int(expected_revision):
                            raise PersistenceConflict(
                                f"State database revision changed from {expected_revision} "
                                f"to {current}"
                            )
                        updated = self._connection.execute(
                            "UPDATE control_plane_snapshot SET revision = %s, schema_version = %s, "
                            "updated_at = %s, checksum = %s, payload = %s "
                            "WHERE id = 1 AND revision = %s",
                            (new_revision, SCHEMA_VERSION, time.time(), checksum, raw, current),
                        )
                        if updated.rowcount != 1:
                            raise PersistenceError(
                                "State snapshot update did not match exactly one row"
                            )
            except PersistenceConflict:
                raise
            except self._driver.Error as exc:
                raise PersistenceError(f"Cannot save PostgreSQL state snapshot: {exc}") from exc
        return new_revision

    def load_revision(self) -> int:
        """Return the stored revision, or ``0`` when no snapshot exists."""
        with self._lock:
            try:
                row = self._connection.execute(
                    "SELECT revision FROM control_plane_snapshot WHERE id = 1"
                ).fetchone()
                self._connection.commit()
            except self._driver.Error as exc:
                self._rollback_quietly()
                raise PersistenceError(f"Cannot read PostgreSQL state revision: {exc}") from exc
        return int(row[0]) if row is not None else 0

    def _rollback_quietly(self) -> None:
        with contextlib.suppress(Exception):
            self._connection.rollback()

    def close(self) -> None:
        """Close the PostgreSQL connection (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(Exception):
                self._connection.close()

    def __enter__(self) -> PostgresControlPlaneStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class TenantScopedStore:
    """RLS-scoped key/value helper for tenant rows in ``tenant_audit_events``.

    Every transaction sets ``app.tenant_id`` locally, and PostgreSQL enforces the
    forced row-level policy for the restricted application role. This helper does
    not authenticate callers by itself: pass the authenticated tenant when you
    construct it (``TenantScopedStore(dsn, tenant_id=...)``) to bind the instance
    in-process, or call it only with tenant ids that come from authenticated
    context. If a bound instance receives a different tenant id, it raises
    ``PermissionError`` before any SQL runs. An unbound instance accepts any valid
    tenant id for migration/administration use.
    """

    backend = "postgresql"

    def __init__(
        self,
        dsn: str,
        *,
        tenant_id: str | None = None,
        connect_timeout: int = 5,
        require_restricted_role: bool = True,
    ) -> None:
        raw = _validate_dsn(dsn)
        self.path = redact_dsn(raw)
        self._bound_tenant = self._validate_tenant(tenant_id) if tenant_id is not None else None
        self._lock = threading.RLock()
        self._closed = False
        self._driver = _load_psycopg()
        try:
            self._connection: Any = self._driver.connect(raw, connect_timeout=connect_timeout)
            has_table = bool(
                self._connection.execute(
                    "SELECT to_regclass('tenant_audit_events') IS NOT NULL"
                ).fetchone()[0]
            )
            role_row = self._connection.execute(
                "SELECT r.rolsuper, r.rolbypassrls, "
                "EXISTS (SELECT 1 FROM pg_roles p WHERE "
                "(p.rolsuper OR p.rolbypassrls) AND pg_has_role(current_user, p.oid, 'MEMBER')) "
                "FROM pg_roles r WHERE r.rolname = current_user"
            ).fetchone()
            self._connection.commit()
        except self._driver.Error as exc:
            with contextlib.suppress(Exception):
                if hasattr(self, "_connection"):
                    self._connection.close()
            raise PersistenceError(f"Cannot open tenant-scoped store: {exc}") from exc
        if not has_table and os.environ.get("CAUSALSTREAM_AUTO_MIGRATE", "").strip() == "1":
            with contextlib.suppress(Exception):
                apply_migrations(raw, connect_timeout=connect_timeout)
                has_table = bool(
                    self._connection.execute(
                        "SELECT to_regclass('tenant_audit_events') IS NOT NULL"
                    ).fetchone()[0]
                )
                self._connection.commit()
        if not has_table:
            self._connection.close()
            self._closed = True
            raise PersistenceError(
                "Tenant RLS schema is missing; apply deploy/postgres/migrations/0002_tenant_rls.sql"
            )
        if require_restricted_role and (
            role_row is None or bool(role_row[0]) or bool(role_row[1]) or bool(role_row[2])
        ):
            self._connection.close()
            self._closed = True
            raise PersistenceError(
                "Tenant RLS store requires a non-superuser role with NOBYPASSRLS "
                "(including no membership in a superuser or BYPASSRLS role)"
            )

    @property
    def tenant_id(self) -> str | None:
        """Return the tenant bound at construction, or ``None`` when unbound."""
        return self._bound_tenant

    @staticmethod
    def _validate_tenant(tenant_id: str) -> str:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        return tenant_id

    def _tenant_for(self, tenant_id: str) -> str:
        tenant = self._validate_tenant(tenant_id)
        if self._bound_tenant is not None and tenant != self._bound_tenant:
            raise PermissionError("tenant-scoped store is bound to a different tenant")
        return tenant

    @staticmethod
    def _validate_key(event_key: str) -> str:
        if not isinstance(event_key, str) or not event_key.strip():
            raise ValueError("event_key must be a non-empty string")
        return event_key

    def _set_tenant(self, tenant_id: str) -> None:
        self._connection.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))

    @instrumented("causalstream.postgres.tenant_audit.put")
    def put(self, tenant_id: str, event_key: str, payload: Mapping[str, Any]) -> int:
        """Insert or replace one tenant event and return its numeric id."""
        tenant = self._tenant_for(tenant_id)
        key = self._validate_key(event_key)
        raw = _canonical_payload(payload)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "INSERT INTO tenant_audit_events (tenant_id, event_key, payload) "
                        "VALUES (%s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, event_key) "
                        "DO UPDATE SET payload = EXCLUDED.payload RETURNING id",
                        (tenant, key, raw),
                    ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Tenant-scoped write failed: {exc}") from exc
        if row is None:
            raise PersistenceError("Tenant-scoped write returned no row")
        return int(row[0])

    def get(self, tenant_id: str, event_key: str) -> dict[str, Any] | None:
        """Return one tenant's payload, or ``None`` when it does not exist for that tenant."""
        tenant = self._tenant_for(tenant_id)
        key = self._validate_key(event_key)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "SELECT payload FROM tenant_audit_events "
                        "WHERE tenant_id = %s AND event_key = %s",
                        (tenant, key),
                    ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Tenant-scoped read failed: {exc}") from exc
        if row is None:
            return None
        payload = row[0]
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            raise PersistenceCorruption("Tenant-scoped payload is not an object")
        return payload

    def list(self, tenant_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return up to ``limit`` events for one tenant in insertion order."""
        tenant = self._tenant_for(tenant_id)
        if not 1 <= int(limit) <= 1000:
            raise ValueError("limit must be in [1, 1000]")
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    rows = self._connection.execute(
                        "SELECT event_key, payload FROM tenant_audit_events "
                        "WHERE tenant_id = %s ORDER BY id LIMIT %s",
                        (tenant, int(limit)),
                    ).fetchall()
            except self._driver.Error as exc:
                raise PersistenceError(f"Tenant-scoped list failed: {exc}") from exc
        result: list[dict[str, Any]] = []
        for key, value in rows:
            payload = json.loads(value) if isinstance(value, str) else value
            result.append({"event_key": key, "payload": payload})
        return result

    @instrumented("causalstream.postgres.tenant_audit.list_recent")
    def list_recent(self, tenant_id: str, *, limit: int = 100) -> _ListAlias[dict[str, Any]]:
        """Return the newest ``limit`` events for one tenant in insertion order."""
        tenant = self._tenant_for(tenant_id)
        if not 1 <= int(limit) <= 1000:
            raise ValueError("limit must be in [1, 1000]")
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    rows = self._connection.execute(
                        "SELECT event_key, payload FROM ("
                        "SELECT id, event_key, payload FROM tenant_audit_events "
                        "WHERE tenant_id = %s ORDER BY id DESC LIMIT %s"
                        ") recent ORDER BY id ASC",
                        (tenant, int(limit)),
                    ).fetchall()
            except self._driver.Error as exc:
                raise PersistenceError(f"Tenant-scoped recent list failed: {exc}") from exc
        result: list[dict[str, Any]] = []
        for key, value in rows:
            payload = json.loads(value) if isinstance(value, str) else value
            result.append({"event_key": key, "payload": payload})
        return result

    def delete(self, tenant_id: str, event_key: str) -> bool:
        """Delete one tenant event; return whether a row was removed."""
        tenant = self._tenant_for(tenant_id)
        key = self._validate_key(event_key)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    cursor = self._connection.execute(
                        "DELETE FROM tenant_audit_events WHERE tenant_id = %s AND event_key = %s",
                        (tenant, key),
                    )
                    deleted = cursor.rowcount > 0
            except self._driver.Error as exc:
                raise PersistenceError(f"Tenant-scoped delete failed: {exc}") from exc
        return bool(deleted)

    def count(self, tenant_id: str) -> int:
        """Return the number of events visible to one tenant."""
        tenant = self._tenant_for(tenant_id)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "SELECT count(*) FROM tenant_audit_events WHERE tenant_id = %s",
                        (tenant,),
                    ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Tenant-scoped count failed: {exc}") from exc
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        """Close the tenant-scoped connection (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(Exception):
                self._connection.close()

    def __enter__(self) -> TenantScopedStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class PostgresOutboxStore:
    """RLS-scoped helper for the tenant outbox, inbox, idempotency and DLQ tables.

    Normal construction uses the restricted ``causalstream_app`` role (a login
    role that inherits it) and binds requests to one tenant, like
    :class:`TenantScopedStore`. Every transaction sets ``app.tenant_id`` locally
    and PostgreSQL enforces the forced RLS policies on all four tables.

    ``dispatcher=True`` is the explicit worker mode. It requires membership in
    ``causalstream_outbox_dispatcher`` and exposes ``claim_outbox_global`` across
    tenants plus dead-letter moves; the dispatcher role has no read/update
    privileges on inbox, idempotency or dead-letter tables and cannot change
    outbox tenant_id/payload/event data.
    Passing ``require_restricted_role=False`` is only for documented local
    administration and test fixtures.
    """

    backend = "postgresql"

    def __init__(
        self,
        dsn: str,
        *,
        tenant_id: str | None = None,
        connect_timeout: int = 5,
        require_restricted_role: bool = True,
        dispatcher: bool = False,
    ) -> None:
        raw = _validate_dsn(dsn)
        self.path = redact_dsn(raw)
        self._bound_tenant = (
            self._validate_text(tenant_id, "tenant_id") if tenant_id is not None else None
        )
        self._lock = threading.RLock()
        self._closed = False
        self._dispatcher = bool(dispatcher)
        self._driver = _load_psycopg()
        dispatcher_member = False
        missing: list[str] = []
        try:
            self._connection: Any = self._driver.connect(raw, connect_timeout=connect_timeout)
            for table in _OUTBOX_TABLES:
                present = bool(
                    self._connection.execute(
                        "SELECT to_regclass(%s) IS NOT NULL", (table,)
                    ).fetchone()[0]
                )
                if not present:
                    missing.append(table)
            role_row = self._connection.execute(
                "SELECT r.rolsuper, r.rolbypassrls, "
                "EXISTS (SELECT 1 FROM pg_roles p WHERE "
                "(p.rolsuper OR p.rolbypassrls) AND pg_has_role(current_user, p.oid, 'MEMBER')) "
                "FROM pg_roles r WHERE r.rolname = current_user"
            ).fetchone()
            if self._dispatcher:
                dispatcher_member = bool(
                    self._connection.execute(
                        "SELECT pg_has_role(current_user, %s, 'MEMBER')", (DISPATCHER_ROLE,)
                    ).fetchone()[0]
                )
            self._connection.commit()
        except self._driver.Error as exc:
            with contextlib.suppress(Exception):
                if hasattr(self, "_connection"):
                    self._connection.close()
            raise PersistenceError(f"Cannot open PostgreSQL outbox store: {exc}") from exc
        if missing:
            self._connection.close()
            self._closed = True
            raise PersistenceError(
                "Postgres outbox schema is missing; apply "
                "deploy/postgres/migrations/0003_tenant_outbox.sql"
            )
        if require_restricted_role and (
            role_row is None or bool(role_row[0]) or bool(role_row[1]) or bool(role_row[2])
        ):
            self._connection.close()
            self._closed = True
            raise PersistenceError(
                "Postgres outbox store requires a non-superuser role with NOBYPASSRLS "
                "(including no membership in a superuser or BYPASSRLS role)"
            )
        if self._dispatcher and not dispatcher_member:
            self._connection.close()
            self._closed = True
            raise PersistenceError(
                "Dispatcher mode requires membership in causalstream_outbox_dispatcher"
            )

    @property
    def tenant_id(self) -> str | None:
        """Return the tenant bound at construction, or ``None`` when unbound."""
        return self._bound_tenant

    @property
    def dispatcher(self) -> bool:
        """Return whether this store was opened in dispatcher worker mode."""
        return self._dispatcher

    @staticmethod
    def _validate_text(value: str | None, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value

    def _tenant_for(self, tenant_id: str) -> str:
        tenant = self._validate_text(tenant_id, "tenant_id")
        if self._bound_tenant is not None and tenant != self._bound_tenant:
            raise PermissionError("outbox store is bound to a different tenant")
        return tenant

    @staticmethod
    def _validate_limit(limit: int) -> int:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer in [1, 1000]")
        return limit

    @staticmethod
    def _validate_lease(lease_seconds: float) -> float:
        lease = float(lease_seconds)
        if isinstance(lease_seconds, bool) or not math.isfinite(lease) or lease <= 0.0:
            raise ValueError("lease_seconds must be a positive finite number")
        return lease

    @staticmethod
    def _json_object(value: Any) -> dict[str, Any]:
        payload = json.loads(value) if isinstance(value, str) else value
        if not isinstance(payload, dict):
            raise PersistenceCorruption("Outbox payload is not an object")
        return payload

    @staticmethod
    def _payload_text(value: Any) -> str:
        payload = json.loads(value) if isinstance(value, str) else value
        if not isinstance(payload, dict):
            raise PersistenceCorruption("Outbox payload is not an object")
        return _canonical_payload(payload)

    def _set_tenant(self, tenant_id: str) -> None:
        self._connection.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))

    @contextlib.contextmanager
    def transaction(self, tenant_id: str | None = None) -> Iterator[Any]:
        """Open one transaction shared by domain writes and outbox helper calls.

        The yielded connection is the store's restricted connection with
        ``app.tenant_id`` set transaction-locally. Helper methods called inside
        the block use nested savepoints, so an exception rolls back both the
        caller's domain SQL and every outbox/inbox/idempotency write.
        """
        tenant = self._tenant_for(tenant_id) if tenant_id is not None else self._bound_tenant
        if tenant is None and not self._dispatcher:
            raise PermissionError("transaction requires tenant_id for an unbound store")
        with self._lock:
            try:
                with self._connection.transaction():
                    if tenant is not None:
                        self._set_tenant(tenant)
                    yield self._connection
            except self._driver.Error as exc:
                raise PersistenceError(f"Outbox transaction failed: {exc}") from exc

    @instrumented("causalstream.postgres.outbox.enqueue")
    def enqueue(
        self,
        tenant_id: str,
        event_key: str,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Insert one pending outbox row idempotently on ``(tenant_id, event_key)``."""
        tenant = self._tenant_for(tenant_id)
        key = self._validate_text(event_key, "event_key")
        kind = self._validate_text(event_type, "event_type")
        raw = _canonical_payload(payload)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "INSERT INTO outbox_events "
                        "(tenant_id, event_key, event_type, payload) "
                        "VALUES (%s, %s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, event_key) DO NOTHING "
                        "RETURNING id, status, attempts",
                        (tenant, key, kind, raw),
                    ).fetchone()
                    inserted = row is not None
                    if row is None:
                        row = self._connection.execute(
                            "SELECT id, status, attempts FROM outbox_events "
                            "WHERE tenant_id = %s AND event_key = %s",
                            (tenant, key),
                        ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Outbox enqueue failed: {exc}") from exc
        if row is None:
            raise PersistenceError("Outbox enqueue returned no row")
        return {
            "id": int(row[0]),
            "event_key": key,
            "inserted": bool(inserted),
            "status": str(row[1]),
            "attempts": int(row[2]),
        }

    def _claim_rows(
        self,
        tenant: str | None,
        *,
        limit: int,
        lease_seconds: float,
    ) -> list[dict[str, Any]]:
        """Claim due pending rows inside one transaction, optionally for one tenant."""
        if tenant is None:
            query = (
                "SELECT id, tenant_id, event_key, event_type, payload, attempts "
                "FROM outbox_events "
                "WHERE status = 'pending' AND available_at <= now() "
                "ORDER BY created_at ASC, id ASC "
                "FOR UPDATE SKIP LOCKED LIMIT %s"
            )
            params: tuple[Any, ...] = (limit,)
        else:
            query = (
                "SELECT id, tenant_id, event_key, event_type, payload, attempts "
                "FROM outbox_events "
                "WHERE tenant_id = %s AND status = 'pending' AND available_at <= now() "
                "ORDER BY created_at ASC, id ASC "
                "FOR UPDATE SKIP LOCKED LIMIT %s"
            )
            params = (tenant, limit)
        with self._connection.transaction():
            if tenant is not None:
                self._set_tenant(tenant)
            rows = self._connection.execute(query, params).fetchall()
            claimed: list[dict[str, Any]] = []
            for row in rows:
                row_id, row_tenant, event_key, event_type, payload, attempts = row
                self._connection.execute(
                    "UPDATE outbox_events "
                    "SET attempts = attempts + 1, "
                    "available_at = now() + (%s * interval '1 second') "
                    "WHERE id = %s",
                    (lease_seconds, int(row_id)),
                )
                claimed.append(
                    {
                        "id": int(row_id),
                        "tenant_id": str(row_tenant),
                        "event_key": str(event_key),
                        "event_type": str(event_type),
                        "payload": self._json_object(payload),
                        "attempts": int(attempts) + 1,
                    }
                )
        return claimed

    @instrumented("causalstream.postgres.outbox.claim")
    def claim_outbox(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
        lease_seconds: float = 60.0,
    ) -> list[dict[str, Any]]:
        """Claim due pending rows for one tenant, incrementing attempts with a lease."""
        tenant = self._tenant_for(tenant_id)
        bound_limit = self._validate_limit(limit)
        lease = self._validate_lease(lease_seconds)
        with self._lock:
            try:
                return self._claim_rows(tenant, limit=bound_limit, lease_seconds=lease)
            except self._driver.Error as exc:
                raise PersistenceError(f"Outbox claim failed: {exc}") from exc

    @instrumented("causalstream.postgres.outbox.claim_global")
    def claim_outbox_global(
        self,
        *,
        limit: int = 100,
        lease_seconds: float = 60.0,
    ) -> list[dict[str, Any]]:
        """Claim due pending rows across tenants; dispatcher-role connections only."""
        if not self._dispatcher:
            raise PermissionError(
                "claim_outbox_global requires a dispatcher-mode store opened with dispatcher=True"
            )
        bound_limit = self._validate_limit(limit)
        lease = self._validate_lease(lease_seconds)
        with self._lock:
            try:
                return self._claim_rows(None, limit=bound_limit, lease_seconds=lease)
            except self._driver.Error as exc:
                raise PersistenceError(f"Global outbox claim failed: {exc}") from exc

    @instrumented("causalstream.postgres.outbox.mark_delivered")
    def mark_delivered(self, tenant_id: str, event_ids: Sequence[int]) -> list[int]:
        """Mark claimed outbox rows delivered and return the updated ids."""
        tenant = self._tenant_for(tenant_id)
        if isinstance(event_ids, (str, bytes)) or not isinstance(event_ids, Sequence):
            raise ValueError("event_ids must be a sequence of integers")
        ids: list[int] = []
        for value in event_ids:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("event_ids must be a sequence of integers")
            ids.append(value)
        if not ids:
            return []
        updated: list[int] = []
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    for event_id in ids:
                        row = self._connection.execute(
                            "UPDATE outbox_events "
                            "SET status = 'delivered', delivered_at = now(), last_error = NULL "
                            "WHERE tenant_id = %s AND id = %s AND status = 'pending' "
                            "RETURNING id",
                            (tenant, event_id),
                        ).fetchone()
                        if row is not None:
                            updated.append(int(row[0]))
            except self._driver.Error as exc:
                raise PersistenceError(f"Outbox mark delivered failed: {exc}") from exc
        return updated

    @instrumented("causalstream.postgres.outbox.dead_letter")
    def move_to_dead_letter(
        self,
        tenant_id: str,
        event_id: int,
        error: str,
        *,
        trace_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically mark one outbox row dead-lettered and insert its DLQ record."""
        tenant = self._tenant_for(tenant_id)
        if isinstance(event_id, bool) or not isinstance(event_id, int):
            raise ValueError("event_id must be an integer")
        message = self._validate_text(error, "error")
        trace = None if trace_id is None else self._validate_text(trace_id, "trace_id")
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "SELECT event_key, event_type, payload, attempts "
                        "FROM outbox_events WHERE tenant_id = %s AND id = %s "
                        "AND status = 'pending' FOR UPDATE",
                        (tenant, event_id),
                    ).fetchone()
                    if row is None:
                        return None
                    event_key, event_type, payload, attempts = row
                    self._connection.execute(
                        "UPDATE outbox_events SET status = 'dead_letter', last_error = %s "
                        "WHERE tenant_id = %s AND id = %s",
                        (message, tenant, event_id),
                    )
                    insert_sql = (
                        "INSERT INTO dead_letter_events "
                        "(tenant_id, event_key, event_type, payload, error, trace_id, attempts) "
                        "VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s)"
                    )
                    insert_params = (
                        tenant,
                        str(event_key),
                        str(event_type),
                        self._payload_text(payload),
                        message,
                        trace,
                        int(attempts),
                    )
                    if self._dispatcher:
                        # The dispatcher role has INSERT but no SELECT on the DLQ;
                        # currval() reads the session's sequence value without a
                        # table read or RETURNING privilege check.
                        self._connection.execute(insert_sql, insert_params)
                        dead = self._connection.execute(
                            "SELECT currval(pg_get_serial_sequence('dead_letter_events', 'id'))"
                        ).fetchone()
                    else:
                        dead = self._connection.execute(
                            insert_sql + " RETURNING id", insert_params
                        ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Outbox dead-letter move failed: {exc}") from exc
        if dead is None:
            raise PersistenceError("Dead-letter insert returned no row")
        return {
            "outbox_id": event_id,
            "dead_letter_id": int(dead[0]),
            "event_key": str(event_key),
            "attempts": int(attempts),
        }

    @instrumented("causalstream.postgres.inbox.record")
    def record_inbox(
        self,
        tenant_id: str,
        consumer: str,
        idempotency_key: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Record one consumed message; return whether it was newly inserted."""
        tenant = self._tenant_for(tenant_id)
        consumer_name = self._validate_text(consumer, "consumer")
        key = self._validate_text(idempotency_key, "idempotency_key")
        raw = _canonical_payload(payload)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "INSERT INTO inbox_events "
                        "(tenant_id, consumer, idempotency_key, payload) "
                        "VALUES (%s, %s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, consumer, idempotency_key) DO NOTHING "
                        "RETURNING id",
                        (tenant, consumer_name, key, raw),
                    ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Inbox record failed: {exc}") from exc
        return row is not None

    @instrumented("causalstream.postgres.idempotency.put")
    def put_idempotency(
        self,
        tenant_id: str,
        scope: str,
        idempotency_key: str,
        response: Mapping[str, Any],
    ) -> bool:
        """Store a response keyed by ``(tenant_id, scope, idempotency_key)``."""
        tenant = self._tenant_for(tenant_id)
        scope_name = self._validate_text(scope, "scope")
        key = self._validate_text(idempotency_key, "idempotency_key")
        raw = _canonical_payload(response)
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "INSERT INTO idempotency_keys "
                        "(tenant_id, scope, idempotency_key, response) "
                        "VALUES (%s, %s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, scope, idempotency_key) DO NOTHING "
                        "RETURNING tenant_id",
                        (tenant, scope_name, key, raw),
                    ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Idempotency store failed: {exc}") from exc
        return row is not None

    def get_idempotency(
        self, tenant_id: str, scope: str, idempotency_key: str
    ) -> dict[str, Any] | None:
        """Return one stored idempotency response, or ``None`` when absent."""
        tenant = self._tenant_for(tenant_id)
        scope_name = self._validate_text(scope, "scope")
        key = self._validate_text(idempotency_key, "idempotency_key")
        with self._lock:
            try:
                with self._connection.transaction():
                    self._set_tenant(tenant)
                    row = self._connection.execute(
                        "SELECT response FROM idempotency_keys "
                        "WHERE tenant_id = %s AND scope = %s AND idempotency_key = %s",
                        (tenant, scope_name, key),
                    ).fetchone()
            except self._driver.Error as exc:
                raise PersistenceError(f"Idempotency read failed: {exc}") from exc
        if row is None:
            return None
        return self._json_object(row[0])

    def close(self) -> None:
        """Close the outbox connection (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(Exception):
                self._connection.close()

    def __enter__(self) -> PostgresOutboxStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class PostgresTenantDataStore:
    """RLS-scoped helper for tenant-owned business data tables (migration 0004).

    Covers ``tenant_interaction_events``, ``tenant_feature_records``,
    ``tenant_decisions``, ``tenant_outcomes`` and ``tenant_catalog_items``. Every
    transaction sets ``app.tenant_id`` locally on a restricted role and PostgreSQL
    enforces the forced RLS policy on every table. ``record_decision`` and
    ``record_outcome`` write the business row, optional audit mirror row and
    optional outbox row inside one transaction, so a failure rolls all of them back.
    """

    backend = "postgresql"
    _TABLES = (
        "tenant_interaction_events",
        "tenant_feature_records",
        "tenant_decisions",
        "tenant_outcomes",
        "tenant_catalog_items",
        "tenant_audit_events",
        "outbox_events",
    )

    def __init__(
        self,
        dsn: str,
        *,
        tenant_id: str | None = None,
        connect_timeout: int = 5,
        require_restricted_role: bool = True,
        pool_min_size: int = 1,
        pool_max_size: int = 4,
        pool_timeout: float = 5.0,
        use_pool: bool = True,
    ) -> None:
        raw = _validate_dsn(dsn)
        self.path = redact_dsn(raw)
        self._bound_tenant = (
            self._validate_text(tenant_id, "tenant_id") if tenant_id is not None else None
        )
        self._lock = threading.RLock()
        # Serializes the single-connection fallback; pooled mode lets each thread
        # hold its own connection concurrently.
        self._single_lock = threading.RLock()
        self._closed = False
        # Per-thread active connection and transaction tenant. Nested borrows and
        # nested transactions on one thread reuse that thread's connection; other
        # threads check out their own pooled connection.
        self._local = threading.local()
        self._driver = _load_psycopg()
        if (
            isinstance(pool_min_size, bool)
            or isinstance(pool_max_size, bool)
            or not isinstance(pool_min_size, int)
            or not isinstance(pool_max_size, int)
            or pool_min_size < 0
            or pool_max_size < 1
            or pool_min_size > pool_max_size
        ):
            raise ValueError("pool sizes must satisfy 0 <= pool_min_size <= pool_max_size")
        if isinstance(pool_timeout, bool) or not isinstance(pool_timeout, (int, float)):
            raise ValueError("pool_timeout must be a positive number")
        if not math.isfinite(float(pool_timeout)) or float(pool_timeout) <= 0.0:
            raise ValueError("pool_timeout must be a positive number")
        self._pool_min_size = int(pool_min_size)
        self._pool_max_size = int(pool_max_size)
        self._pool_timeout = float(pool_timeout)
        self._pool: Any | None = None
        self._connection: Any | None = None
        if use_pool:
            pool_cls = _load_connection_pool()
            if pool_cls is not None:
                try:
                    self._pool = pool_cls(
                        raw,
                        kwargs={"connect_timeout": connect_timeout},
                        min_size=self._pool_min_size,
                        max_size=self._pool_max_size,
                        timeout=self._pool_timeout,
                        check=pool_cls.check_connection,
                        open=True,
                        name="causalstream-tenant-data",
                    )
                except Exception as exc:
                    raise PersistenceError(
                        f"Cannot open PostgreSQL tenant data pool: {exc}"
                    ) from exc
        if self._pool is None:
            try:
                self._connection = self._driver.connect(raw, connect_timeout=connect_timeout)
            except self._driver.Error as exc:
                raise PersistenceError(f"Cannot open PostgreSQL tenant data store: {exc}") from exc
        missing: list[str] = []
        try:
            with self._lock, self._borrow() as conn:
                for table in self._TABLES:
                    present = bool(
                        conn.execute("SELECT to_regclass(%s) IS NOT NULL", (table,)).fetchone()[0]
                    )
                    if not present:
                        missing.append(table)
                role_row = conn.execute(
                    "SELECT r.rolsuper, r.rolbypassrls, "
                    "EXISTS (SELECT 1 FROM pg_roles p WHERE "
                    "(p.rolsuper OR p.rolbypassrls) "
                    "AND pg_has_role(current_user, p.oid, 'MEMBER')) "
                    "FROM pg_roles r WHERE r.rolname = current_user"
                ).fetchone()
                owner_row = conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_class c WHERE c.relkind = 'r' "
                    "AND c.relname = ANY(%s) "
                    "AND pg_has_role(current_user, c.relowner, 'MEMBER'))",
                    (list(self._TABLES),),
                ).fetchone()
                conn.commit()
        except (self._driver.Error, PersistenceError) as exc:
            self._close_resources()
            self._closed = True
            raise PersistenceError(f"Cannot open PostgreSQL tenant data store: {exc}") from exc
        if missing:
            self._close_resources()
            self._closed = True
            raise PersistenceError(
                "Tenant business data schema is missing; apply "
                "deploy/postgres/migrations/0004_tenant_business_data.sql"
            )
        if require_restricted_role and (
            role_row is None
            or bool(role_row[0])
            or bool(role_row[1])
            or bool(role_row[2])
            or (owner_row is not None and bool(owner_row[0]))
        ):
            self._close_resources()
            self._closed = True
            raise PersistenceError(
                "Tenant data store requires a non-superuser, non-owner role with NOBYPASSRLS "
                "(including no membership in a superuser or BYPASSRLS role)"
            )

    @contextlib.contextmanager
    def _borrow(self) -> Iterator[Any]:
        """Reuse the calling thread's connection, or borrow one pooled connection.

        Nested calls on the same thread reuse the active connection (savepoints for
        nested transactions). Different threads each borrow their own pooled
        connection, so up to ``pool_max_size`` transactions run concurrently. The
        single-connection fallback is serialized with ``_single_lock``.
        """
        active = getattr(self._local, "connection", None)
        if active is not None:
            yield active
            return
        if self._pool is not None:
            entered = False
            try:
                with self._pool.connection() as conn:
                    entered = True
                    self._local.connection = conn
                    try:
                        yield conn
                    finally:
                        self._local.connection = None
            except Exception as exc:
                if not entered:
                    raise PersistenceError(f"Tenant data pool checkout failed: {exc}") from exc
                raise
            return
        if self._connection is None:
            raise PersistenceError("Tenant data store is closed")
        with self._single_lock:
            self._local.connection = self._connection
            try:
                yield self._connection
            finally:
                self._local.connection = None

    def _close_resources(self) -> None:
        pool = self._pool
        self._pool = None
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.close(timeout=5.0)
        connection = self._connection
        self._connection = None
        if connection is not None:
            with contextlib.suppress(Exception):
                connection.close()

    def pool_status(self) -> dict[str, Any]:
        """Return bounded-pool configuration and live statistics for diagnostics."""
        pool = self._pool
        if pool is None:
            return {
                "enabled": False,
                "min_size": None,
                "max_size": None,
                "timeout_s": None,
                "health_check": None,
                "connections": None,
                "requests": None,
                "requests_queued": None,
            }
        try:
            stats = pool.get_stats()
        except Exception:  # pragma: no cover - diagnostics must not fail requests
            stats = {}
        return {
            "enabled": True,
            "min_size": self._pool_min_size,
            "max_size": self._pool_max_size,
            "timeout_s": self._pool_timeout,
            "health_check": "ConnectionPool.check_connection",
            "connections": int(stats.get("connections_num", 0) or 0),
            "requests": int(stats.get("requests_num", 0) or 0),
            "requests_queued": int(stats.get("requests_queued", 0) or 0),
        }

    @property
    def tenant_id(self) -> str | None:
        """Return the tenant bound at construction, or ``None`` when unbound."""
        return self._bound_tenant

    @staticmethod
    def _validate_text(value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value

    @staticmethod
    def _validate_number(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number")
        return number

    @staticmethod
    def _validate_item_id(value: Any, name: str = "item_id") -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        return int(value)

    def _tenant_for(self, tenant_id: str) -> str:
        tenant = self._validate_text(tenant_id, "tenant_id")
        if self._bound_tenant is not None and tenant != self._bound_tenant:
            raise PermissionError("tenant data store is bound to a different tenant")
        return tenant

    def _set_tenant(self, connection: Any, tenant_id: str) -> None:
        active_tenant = getattr(self._local, "tx_tenant", None)
        if active_tenant is not None and tenant_id != active_tenant:
            raise PermissionError("tenant context cannot switch inside an open transaction")
        connection.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))

    def _outbox_row(self, tenant: str, outbox: Mapping[str, Any] | None) -> tuple[Any, ...] | None:
        if outbox is None:
            return None
        if not isinstance(outbox, Mapping):
            raise ValueError("outbox must be a mapping")
        event_key = self._validate_text(outbox.get("event_key"), "outbox.event_key")
        event_type = self._validate_text(outbox.get("event_type"), "outbox.event_type")
        payload = outbox.get("payload", {})
        if not isinstance(payload, Mapping):
            raise ValueError("outbox.payload must be a mapping")
        return (tenant, event_key, event_type, _canonical_payload(payload))

    _OUTBOX_INSERT = (
        "INSERT INTO outbox_events (tenant_id, event_key, event_type, payload) "
        "VALUES (%s, %s, %s, %s::jsonb) "
        "ON CONFLICT (tenant_id, event_key) DO NOTHING RETURNING id"
    )

    def _check_outbox_conflict(
        self, connection: Any, tenant: str, outbox_row: tuple[Any, ...]
    ) -> None:
        existing = connection.execute(
            "SELECT event_type, payload FROM outbox_events WHERE tenant_id = %s AND event_key = %s",
            (tenant, outbox_row[1]),
        ).fetchone()
        if (
            existing is None
            or existing[0] != outbox_row[2]
            or _canonical_payload(existing[1]) != outbox_row[3]
        ):
            raise PersistenceError(
                "outbox event_key conflict: existing event has different content"
            )

    @contextlib.contextmanager
    def transaction(self, tenant_id: str | None = None) -> Iterator[Any]:
        """Open one tenant-scoped transaction; nested calls use savepoints.

        A nested transaction must use the same tenant as the open outer transaction;
        tenant context cannot be switched (or overwritten) inside it.
        """
        tenant = self._tenant_for(tenant_id) if tenant_id is not None else self._bound_tenant
        if tenant is None:
            raise PermissionError("transaction requires tenant_id for an unbound store")
        outer_tenant = getattr(self._local, "tx_tenant", None)
        if outer_tenant is not None and tenant != outer_tenant:
            raise PermissionError("nested transaction tenant mismatch")
        try:
            with self._borrow() as conn, conn.transaction():
                if outer_tenant is None:
                    self._local.tx_tenant = tenant
                self._set_tenant(conn, tenant)
                yield conn
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant data transaction failed: {exc}") from exc
        finally:
            if outer_tenant is None:
                self._local.tx_tenant = None

    @instrumented("causalstream.postgres.tenant_events.append")
    def append_events(self, tenant_id: str, events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        """Idempotently append interaction events keyed by ``(tenant_id, event_id)``."""
        tenant = self._tenant_for(tenant_id)
        if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
            raise ValueError("events must be a sequence")
        if len(events) > 10_000:
            raise ValueError("events must contain at most 10000 entries")
        rows: list[tuple[Any, ...]] = []
        for raw in events:
            if not isinstance(raw, Mapping):
                raise ValueError("event must be a mapping")
            event_ts = self._validate_number(raw.get("event_ts"), "event_ts")
            available = raw.get("available_at")
            available_at = (
                None if available is None else self._validate_number(available, "available_at")
            )
            payload = raw.get("payload", {})
            if not isinstance(payload, Mapping):
                raise ValueError("event payload must be a mapping")
            rows.append(
                (
                    tenant,
                    self._validate_text(raw.get("event_id"), "event_id"),
                    self._validate_text(raw.get("user_id"), "user_id"),
                    self._validate_item_id(raw.get("item_id")),
                    self._validate_text(raw.get("event_type"), "event_type"),
                    event_ts,
                    available_at,
                    _canonical_payload(payload),
                )
            )
        accepted = 0
        try:
            with self._borrow() as conn, conn.transaction():
                self._set_tenant(conn, tenant)
                for row in rows:
                    inserted = conn.execute(
                        "INSERT INTO tenant_interaction_events "
                        "(tenant_id, event_id, user_id, item_id, event_type, event_ts, "
                        "available_at, payload) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, event_id) DO NOTHING RETURNING id",
                        row,
                    ).fetchone()
                    if inserted is not None:
                        accepted += 1
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant event append failed: {exc}") from exc
        return {"accepted": accepted, "duplicates": len(rows) - accepted}

    @instrumented("causalstream.postgres.decision.record")
    def record_decision(
        self,
        tenant_id: str,
        decision: Mapping[str, Any],
        *,
        audit: Mapping[str, Any] | None = None,
        outbox: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a decision plus optional audit and outbox rows in one transaction."""
        tenant = self._tenant_for(tenant_id)
        if not isinstance(decision, Mapping):
            raise ValueError("decision must be a mapping")
        decision_id = self._validate_text(decision.get("decision_id"), "decision_id")
        user_id = self._validate_text(decision.get("user_id"), "user_id")
        decision_ts = self._validate_number(decision.get("decision_ts"), "decision_ts")
        raw_policy = decision.get("policy")
        policy = None if raw_policy is None else self._validate_text(raw_policy, "policy")
        decision_payload = _canonical_payload(decision)
        audit_row: tuple[Any, ...] | None = None
        if audit is not None:
            if not isinstance(audit, Mapping):
                raise ValueError("audit must be a mapping")
            audit_payload = audit.get("payload", {})
            if not isinstance(audit_payload, Mapping):
                raise ValueError("audit.payload must be a mapping")
            audit_row = (
                tenant,
                self._validate_text(audit.get("event_key"), "audit.event_key"),
                _canonical_payload(audit_payload),
            )
        outbox_row = self._outbox_row(tenant, outbox)
        result: dict[str, Any] = {
            "tenant_id": tenant,
            "decision_id": decision_id,
            "decision_inserted": False,
            "audit_written": False,
            "outbox_inserted": False,
        }
        try:
            with self._borrow() as conn, conn.transaction():
                self._set_tenant(conn, tenant)
                inserted = conn.execute(
                    "INSERT INTO tenant_decisions "
                    "(tenant_id, decision_id, user_id, decision_ts, policy, payload) "
                    "VALUES (%s, %s, %s, %s, %s, %s::jsonb) "
                    "ON CONFLICT (tenant_id, decision_id) DO NOTHING RETURNING decision_id",
                    (tenant, decision_id, user_id, decision_ts, policy, decision_payload),
                ).fetchone()
                result["decision_inserted"] = inserted is not None
                if inserted is None:
                    existing_decision = conn.execute(
                        "SELECT user_id, decision_ts, policy, payload "
                        "FROM tenant_decisions "
                        "WHERE tenant_id = %s AND decision_id = %s",
                        (tenant, decision_id),
                    ).fetchone()
                    if existing_decision is None or (
                        existing_decision[0] != user_id
                        or float(existing_decision[1]) != decision_ts
                        or existing_decision[2] != policy
                        or _canonical_payload(existing_decision[3]) != decision_payload
                    ):
                        raise PersistenceError(
                            "decision_id conflict: existing decision has different content"
                        )
                if audit_row is not None:
                    audit_inserted = conn.execute(
                        "INSERT INTO tenant_audit_events (tenant_id, event_key, payload) "
                        "VALUES (%s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, event_key) "
                        "DO UPDATE SET payload = EXCLUDED.payload RETURNING id",
                        audit_row,
                    ).fetchone()
                    result["audit_written"] = audit_inserted is not None
                if outbox_row is not None:
                    outbox_inserted = conn.execute(self._OUTBOX_INSERT, outbox_row).fetchone()
                    if outbox_inserted is None:
                        self._check_outbox_conflict(conn, tenant, outbox_row)
                    result["outbox_inserted"] = outbox_inserted is not None
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant decision transaction failed: {exc}") from exc
        return result

    @instrumented("causalstream.postgres.outcome.record")
    def record_outcome(
        self,
        tenant_id: str,
        outcome: Mapping[str, Any],
        *,
        outbox: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write an outcome plus optional outbox row in one transaction."""
        tenant = self._tenant_for(tenant_id)
        if not isinstance(outcome, Mapping):
            raise ValueError("outcome must be a mapping")
        payload = outcome.get("payload", {})
        if not isinstance(payload, Mapping):
            raise ValueError("outcome.payload must be a mapping")
        outcome_id = self._validate_text(outcome.get("outcome_id"), "outcome_id")
        decision_id = self._validate_text(outcome.get("decision_id"), "decision_id")
        item_id = self._validate_item_id(outcome.get("item_id"))
        user_id = self._validate_text(outcome.get("user_id"), "user_id")
        outcome_type = self._validate_text(outcome.get("outcome_type"), "outcome_type")
        event_ts = self._validate_number(outcome.get("event_ts"), "event_ts")
        value = self._validate_number(outcome.get("value", 0.0), "value")
        outcome_payload = _canonical_payload(payload)
        outbox_row = self._outbox_row(tenant, outbox)
        result: dict[str, Any] = {
            "tenant_id": tenant,
            "outcome_id": outcome_id,
            "outcome_inserted": False,
            "outbox_inserted": False,
        }
        try:
            with self._borrow() as conn, conn.transaction():
                self._set_tenant(conn, tenant)
                inserted = conn.execute(
                    "INSERT INTO tenant_outcomes "
                    "(tenant_id, outcome_id, decision_id, item_id, user_id, outcome_type, "
                    "event_ts, value, payload) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb) "
                    "ON CONFLICT (tenant_id, outcome_id) DO NOTHING RETURNING outcome_id",
                    (
                        tenant,
                        outcome_id,
                        decision_id,
                        item_id,
                        user_id,
                        outcome_type,
                        event_ts,
                        value,
                        outcome_payload,
                    ),
                ).fetchone()
                result["outcome_inserted"] = inserted is not None
                if inserted is None:
                    existing_outcome = conn.execute(
                        "SELECT decision_id, item_id, user_id, outcome_type, event_ts, "
                        "value, payload FROM tenant_outcomes "
                        "WHERE tenant_id = %s AND outcome_id = %s",
                        (tenant, outcome_id),
                    ).fetchone()
                    if existing_outcome is None or (
                        existing_outcome[0] != decision_id
                        or int(existing_outcome[1]) != item_id
                        or existing_outcome[2] != user_id
                        or existing_outcome[3] != outcome_type
                        or float(existing_outcome[4]) != event_ts
                        or float(existing_outcome[5]) != value
                        or _canonical_payload(existing_outcome[6]) != outcome_payload
                    ):
                        raise PersistenceError(
                            "outcome_id conflict: existing outcome has different content"
                        )
                if outbox_row is not None:
                    outbox_inserted = conn.execute(self._OUTBOX_INSERT, outbox_row).fetchone()
                    if outbox_inserted is None:
                        self._check_outbox_conflict(conn, tenant, outbox_row)
                    result["outbox_inserted"] = outbox_inserted is not None
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant outcome transaction failed: {exc}") from exc
        return result

    @instrumented("causalstream.postgres.feature.append")
    def append_feature(self, tenant_id: str, record: Mapping[str, Any]) -> bool:
        """Idempotently append one point-in-time feature row; return whether inserted."""
        result = self.append_features(tenant_id, [record])
        return result["accepted"] == 1

    @instrumented("causalstream.postgres.feature.append_many")
    def append_features(
        self, tenant_id: str, records: Sequence[Mapping[str, Any]]
    ) -> dict[str, int]:
        """Idempotently append a batch of point-in-time feature rows in one transaction."""
        tenant = self._tenant_for(tenant_id)
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError("records must be a sequence")
        if len(records) > 10_000:
            raise ValueError("records must contain at most 10000 entries")
        rows: list[tuple[Any, ...]] = []
        for record in records:
            if not isinstance(record, Mapping):
                raise ValueError("record must be a mapping")
            contract_hash = record.get("contract_hash")
            if contract_hash is not None and (
                not isinstance(contract_hash, str) or not contract_hash.strip()
            ):
                raise ValueError("contract_hash must be a non-empty string or null")
            available = record.get("available_at")
            available_at = (
                None if available is None else self._validate_number(available, "available_at")
            )
            rows.append(
                (
                    tenant,
                    self._validate_text(record.get("entity_id"), "entity_id"),
                    self._validate_text(record.get("feature_name"), "feature_name"),
                    self._validate_number(record.get("event_ts"), "event_ts"),
                    self._validate_number(record.get("value"), "value"),
                    contract_hash,
                    available_at,
                )
            )
        accepted = 0
        try:
            with self._borrow() as conn, conn.transaction():
                self._set_tenant(conn, tenant)
                for row in rows:
                    inserted = conn.execute(
                        "INSERT INTO tenant_feature_records "
                        "(tenant_id, entity_id, feature_name, event_ts, value, "
                        "contract_hash, available_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (tenant_id, entity_id, feature_name, event_ts) "
                        "DO NOTHING RETURNING id",
                        row,
                    ).fetchone()
                    if inserted is not None:
                        accepted += 1
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant feature append failed: {exc}") from exc
        return {"accepted": accepted, "duplicates": len(rows) - accepted}

    @instrumented("causalstream.postgres.catalog.put")
    def put_catalog_item(
        self, tenant_id: str, item_id: int, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Insert or replace one tenant catalog item."""
        result = self.put_catalog_items(tenant_id, [(item_id, payload)])
        return {"tenant_id": result["tenant_id"], "item_id": result["item_ids"][0]}

    @instrumented("causalstream.postgres.catalog.put_many")
    def put_catalog_items(
        self, tenant_id: str, items: Sequence[tuple[int, Mapping[str, Any]]]
    ) -> dict[str, Any]:
        """Insert or replace a batch of tenant catalog items in one transaction."""
        tenant = self._tenant_for(tenant_id)
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise ValueError("items must be a sequence")
        if len(items) > 10_000:
            raise ValueError("items must contain at most 10000 entries")
        rows: list[tuple[Any, ...]] = []
        item_ids: list[int] = []
        for raw in items:
            if not isinstance(raw, (tuple, list)) or len(raw) != 2:
                raise ValueError("each catalog item must be an (item_id, payload) pair")
            raw_item_id, payload = raw
            item = self._validate_item_id(raw_item_id)
            if not isinstance(payload, Mapping):
                raise ValueError("payload must be a mapping")
            item_ids.append(item)
            rows.append((tenant, item, _canonical_payload(payload)))
        try:
            with self._borrow() as conn, conn.transaction():
                self._set_tenant(conn, tenant)
                for row in rows:
                    conn.execute(
                        "INSERT INTO tenant_catalog_items (tenant_id, item_id, payload) "
                        "VALUES (%s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, item_id) "
                        "DO UPDATE SET payload = EXCLUDED.payload, updated_at = now()",
                        row,
                    )
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant catalog write failed: {exc}") from exc
        return {"tenant_id": tenant, "items": len(rows), "item_ids": item_ids}

    @staticmethod
    def _validate_limit(limit: int) -> int:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer in [1, 1000]")
        return limit

    def _rows(
        self, tenant_id: str, query: str, params: tuple[Any, ...], name: str
    ) -> list[tuple[Any, ...]]:
        tenant = self._tenant_for(tenant_id)
        try:
            with self._borrow() as conn, conn.transaction():
                self._set_tenant(conn, tenant)
                return list(conn.execute(query, params).fetchall())
        except self._driver.Error as exc:
            raise PersistenceError(f"Tenant {name} read failed: {exc}") from exc

    @staticmethod
    def _json_object(value: Any) -> dict[str, Any]:
        payload = json.loads(value) if isinstance(value, str) else value
        if not isinstance(payload, dict):
            raise PersistenceCorruption("Tenant payload is not an object")
        return payload

    def get_decision(self, tenant_id: str, decision_id: str) -> dict[str, Any] | None:
        """Return one tenant decision payload, or ``None`` when absent."""
        tenant = self._tenant_for(tenant_id)
        key = self._validate_text(decision_id, "decision_id")
        rows = self._rows(
            tenant,
            "SELECT payload FROM tenant_decisions WHERE tenant_id = %s AND decision_id = %s",
            (tenant, key),
            "decision",
        )
        return None if not rows else self._json_object(rows[0][0])

    def list_decisions(self, tenant_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return up to ``limit`` tenant decisions ordered by time, id."""
        tenant = self._tenant_for(tenant_id)
        bound = self._validate_limit(limit)
        rows = self._rows(
            tenant,
            "SELECT payload FROM tenant_decisions WHERE tenant_id = %s "
            "ORDER BY decision_ts ASC, decision_id ASC LIMIT %s",
            (tenant, bound),
            "decision",
        )
        return [self._json_object(row[0]) for row in rows]

    def list_outcomes(
        self, tenant_id: str, *, decision_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` tenant outcomes, optionally for one decision."""
        tenant = self._tenant_for(tenant_id)
        bound = self._validate_limit(limit)
        if decision_id is None:
            rows = self._rows(
                tenant,
                "SELECT outcome_id, payload FROM tenant_outcomes WHERE tenant_id = %s "
                "ORDER BY event_ts ASC, outcome_id ASC LIMIT %s",
                (tenant, bound),
                "outcome",
            )
        else:
            key = self._validate_text(decision_id, "decision_id")
            rows = self._rows(
                tenant,
                "SELECT outcome_id, payload FROM tenant_outcomes "
                "WHERE tenant_id = %s AND decision_id = %s "
                "ORDER BY event_ts ASC, outcome_id ASC LIMIT %s",
                (tenant, key, bound),
                "outcome",
            )
        return [{"outcome_id": str(row[0]), **self._json_object(row[1])} for row in rows]

    def list_events(
        self, tenant_id: str, *, event_ids: Sequence[str] | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` tenant interaction events ordered by event time."""
        tenant = self._tenant_for(tenant_id)
        bound = self._validate_limit(limit)
        if event_ids is None:
            rows = self._rows(
                tenant,
                "SELECT event_id, user_id, item_id, event_type, event_ts, payload "
                "FROM tenant_interaction_events WHERE tenant_id = %s "
                "ORDER BY event_ts ASC, event_id ASC LIMIT %s",
                (tenant, bound),
                "event",
            )
        else:
            keys = [self._validate_text(key, "event_id") for key in event_ids][:bound]
            if not keys:
                return []
            rows = self._rows(
                tenant,
                "SELECT event_id, user_id, item_id, event_type, event_ts, payload "
                "FROM tenant_interaction_events WHERE tenant_id = %s "
                "AND event_id = ANY(%s) ORDER BY event_ts ASC, event_id ASC",
                (tenant, keys),
                "event",
            )
        return [
            {
                "event_id": str(row[0]),
                "user_id": str(row[1]),
                "item_id": int(row[2]),
                "event_type": str(row[3]),
                "event_ts": float(row[4]),
                **self._json_object(row[5]),
            }
            for row in rows
        ]

    def close(self) -> None:
        """Close the tenant data pool/connection (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_resources()

    def __enter__(self) -> PostgresTenantDataStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
