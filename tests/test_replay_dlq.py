"""Tests for the tenant dead-letter replay helper and CLI."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import replay_dlq  # noqa: E402

from causal_stream.postgres_store import (  # noqa: E402
    APP_ROLE,
    PostgresOutboxStore,
    apply_migrations,
)

_EMBEDDED_FLAG = {"1", "true", "yes", "on"}


def _dsn_with_credentials(dsn: str, user: str, password: str) -> str:
    parts = urlsplit(dsn)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{host}"
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path or "/postgres", parts.query, ""))


def _dsn_with_database(dsn: str, dbname: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit((parts.scheme, parts.netloc, f"/{dbname}", parts.query, ""))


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


@pytest.fixture(scope="module")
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
    root = Path(tempfile.mkdtemp(prefix="causalstream-dlq-pg-"))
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

    dbname = f"cs_dlq_{uuid.uuid4().hex[:16]}"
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


def _create_app_role(admin_dsn: str) -> tuple[str, str]:
    from psycopg import sql

    login_role = f"cs_dlq_app_{uuid.uuid4().hex[:10]}"
    password = f"pw_{uuid.uuid4().hex}"
    with _admin_connection(admin_dsn) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} IN ROLE {}").format(
                sql.Identifier(login_role),
                sql.Literal(password),
                sql.Identifier(APP_ROLE),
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


def test_replay_dlq_validates_inputs() -> None:
    with pytest.raises(ValueError, match="dsn must be a non-empty"):
        replay_dlq.replay_dead_letters("", "tenant_a")
    with pytest.raises(ValueError, match="PostgreSQL URL or keyword"):
        replay_dlq.replay_dead_letters("mysql://localhost/db", "tenant_a")
    with pytest.raises(ValueError, match="tenant must be a non-empty string"):
        replay_dlq.replay_dead_letters("postgresql://user@localhost/db", "  ")
    for bad_limit in (0, 1001, True):
        with pytest.raises(ValueError, match="limit must be an integer"):
            replay_dlq.replay_dead_letters(
                "postgresql://user@localhost/db",
                "tenant_a",
                limit=bad_limit,  # type: ignore[arg-type]
            )


def test_replay_dlq_cli_returns_nonzero_for_invalid_input(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert replay_dlq.main(["--dsn", "mysql://localhost/db", "--tenant", "tenant_a"]) == 1
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "dsn must be a PostgreSQL URL or keyword connection string" in captured.err


def test_replay_dlq_dry_run_replay_and_cli_under_restricted_rls(
    fresh_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("psycopg")
    apply_migrations(fresh_dsn)
    login_role, password = _create_app_role(fresh_dsn)
    restricted_dsn = _dsn_with_credentials(fresh_dsn, login_role, password)
    try:
        with PostgresOutboxStore(restricted_dsn) as store:
            for tenant, keys in (("tenant_a", ("evt-1", "evt-2")), ("tenant_b", ("evt-1",))):
                for index, key in enumerate(keys):
                    assert store.enqueue(tenant, key, "audit", {"n": index})["inserted"]
                claimed = store.claim_outbox(tenant, limit=10)
                assert len(claimed) == len(keys)
                for row in claimed:
                    assert (
                        store.move_to_dead_letter(
                            tenant, int(row["id"]), "consumer failed", trace_id="trace-1"
                        )
                        is not None
                    )

        dry = replay_dlq.replay_dead_letters(restricted_dsn, "tenant_a", dry_run=True)
        assert dry["dry_run"] is True and dry["selected"] == 2 and dry["replayed"] == 0
        assert len(dry["ids"]) == 2
        with _admin_connection(fresh_dsn) as admin:
            assert admin.execute(
                "SELECT count(*) FROM dead_letter_events "
                "WHERE tenant_id = 'tenant_a' AND replayed_at IS NULL"
            ).fetchone() == (2,)
            assert admin.execute(
                "SELECT count(*) FROM outbox_events "
                "WHERE tenant_id = 'tenant_a' AND status = 'dead_letter'"
            ).fetchone() == (2,)

        first = replay_dlq.replay_dead_letters(restricted_dsn, "tenant_a", limit=1)
        assert first["dry_run"] is False
        assert first["selected"] == 1 and first["replayed"] == 1
        assert first["ids"] == [dry["ids"][0]]
        second = replay_dlq.replay_dead_letters(restricted_dsn, "tenant_a", limit=10)
        assert second["selected"] == 1 and second["replayed"] == 1
        assert second["ids"] == [dry["ids"][1]]
        again = replay_dlq.replay_dead_letters(restricted_dsn, "tenant_a", limit=10)
        assert again == {
            "tenant": "tenant_a",
            "dry_run": False,
            "limit": 10,
            "selected": 0,
            "replayed": 0,
            "skipped_delivered": 0,
            "ids": [],
        }

        with _admin_connection(fresh_dsn) as admin:
            outbox_a = admin.execute(
                "SELECT event_key, status, attempts, available_at IS NOT NULL, "
                "delivered_at, last_error FROM outbox_events "
                "WHERE tenant_id = 'tenant_a' ORDER BY event_key"
            ).fetchall()
            assert [(row[0], row[1], row[2], row[3], row[4], row[5]) for row in outbox_a] == [
                ("evt-1", "pending", 0, True, None, None),
                ("evt-2", "pending", 0, True, None, None),
            ]
            dead_a = admin.execute(
                "SELECT replayed_at IS NOT NULL, replay_count FROM dead_letter_events "
                "WHERE tenant_id = 'tenant_a' ORDER BY id"
            ).fetchall()
            assert dead_a == [(True, 1), (True, 1)]
            # Tenant B is not touched by tenant A's replay.
            assert admin.execute(
                "SELECT status FROM outbox_events WHERE tenant_id = 'tenant_b'"
            ).fetchall() == [("dead_letter",)]
            assert admin.execute(
                "SELECT replayed_at IS NULL FROM dead_letter_events WHERE tenant_id = 'tenant_b'"
            ).fetchall() == [(True,)]

        # CLI: one fresh dead letter for tenant A, dry-run then actual replay.
        with PostgresOutboxStore(restricted_dsn) as store:
            row = store.enqueue("tenant_a", "evt-cli", "audit", {"cli": True})
            claimed = store.claim_outbox("tenant_a", limit=10)
            assert row["id"] in [item["id"] for item in claimed]
            assert store.move_to_dead_letter("tenant_a", int(row["id"]), "cli failure") is not None
        capsys.readouterr()
        assert (
            replay_dlq.main(
                ["--dsn", restricted_dsn, "--tenant", "tenant_a", "--dry-run", "--limit", "5"]
            )
            == 0
        )
        dry_cli = json.loads(capsys.readouterr().out)
        assert dry_cli["dry_run"] is True and dry_cli["selected"] == 1
        assert (
            replay_dlq.main(["--dsn", restricted_dsn, "--tenant", "tenant_a", "--limit", "5"]) == 0
        )
        replay_cli = json.loads(capsys.readouterr().out)
        assert replay_cli["selected"] == 1 and replay_cli["replayed"] == 1
        with _admin_connection(fresh_dsn) as admin:
            assert admin.execute(
                "SELECT status, attempts, last_error FROM outbox_events "
                "WHERE tenant_id = 'tenant_a' AND event_key = 'evt-cli'"
            ).fetchone() == ("pending", 0, None)
            assert admin.execute(
                "SELECT replayed_at IS NOT NULL, replay_count FROM dead_letter_events "
                "WHERE tenant_id = 'tenant_a' AND event_key = 'evt-cli'"
            ).fetchone() == (True, 1)

        # A dead letter whose outbox row is already delivered must not be reset
        # or counted as replayed.
        with PostgresOutboxStore(restricted_dsn) as store:
            row = store.enqueue("tenant_a", "evt-delivered", "audit", {"done": True})
            claimed = store.claim_outbox("tenant_a", limit=10)
            assert row["id"] in [item["id"] for item in claimed]
            assert store.move_to_dead_letter("tenant_a", int(row["id"]), "late failure") is not None
        with _admin_connection(fresh_dsn) as admin:
            admin.execute(
                "UPDATE outbox_events SET status = 'delivered', delivered_at = now() "
                "WHERE tenant_id = 'tenant_a' AND event_key = 'evt-delivered'"
            )
        skipped = replay_dlq.replay_dead_letters(restricted_dsn, "tenant_a", limit=10)
        assert skipped["selected"] == 1 and skipped["replayed"] == 0
        assert skipped["skipped_delivered"] == 1
        with _admin_connection(fresh_dsn) as admin:
            assert admin.execute(
                "SELECT status, delivered_at IS NOT NULL FROM outbox_events "
                "WHERE tenant_id = 'tenant_a' AND event_key = 'evt-delivered'"
            ).fetchone() == ("delivered", True)
            assert admin.execute(
                "SELECT replayed_at IS NOT NULL, replay_count FROM dead_letter_events "
                "WHERE tenant_id = 'tenant_a' AND event_key = 'evt-delivered'"
            ).fetchone() == (True, 0)
    finally:
        _drop_login_role(fresh_dsn, login_role)
