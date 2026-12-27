#!/usr/bin/env python3
"""Start a seeded CausalStream API target backed by PostgreSQL for local load tests.

This launcher is a test fixture, not a production server. It starts an embedded
PostgreSQL (``pgserver``), applies every SQL migration, creates a restricted
login role in ``causalstream_app`` (non-superuser, non-owner, no BYPASSRLS),
and runs the customer + Ops APIs on loopback with PostgreSQL control-plane
persistence and the forced-RLS tenant data store (``psycopg_pool`` bounded
pool). Catalog items and seeded interaction events are mirrored to the tenant
tables before serving. Every value is synthetic; no customer data or secrets
are used. The embedded cluster is deleted when the launcher stops.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "deploy" / "load"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import local_target as fixture  # noqa: E402

from causal_stream.postgres_store import APP_ROLE, apply_migrations  # noqa: E402
from causal_stream.state import PlatformState, bootstrap_state_from_env  # noqa: E402


def _dsn_with_credentials(dsn: str, user: str, password: str) -> str:
    parts = urlsplit(dsn)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{host}"
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path or "/postgres", parts.query, ""))


def _wait_health(port: int, path: str, timeout_s: float = 30.0) -> bool:
    url = f"http://127.0.0.1:{port}{path}"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:  # nosec B310
                if response.status == 200:
                    return True
        except OSError:
            time.sleep(0.1)
    return False


def main() -> int:
    api_port = int(os.environ.get("LOAD_API_PORT", "8110"))
    ops_port = int(os.environ.get("LOAD_OPS_PORT", "8111"))
    default_dir = str(Path(tempfile.gettempdir()) / "causalstream_load_pg_target")
    base = Path(os.environ.get("LOAD_DIR", default_dir))
    catalog_size = int(os.environ.get("LOAD_CATALOG_SIZE", str(fixture.CATALOG_SIZE)))
    qps_limit = float(os.environ.get("LOAD_QPS_LIMIT", "100000"))

    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    os.environ["CAUSALSTREAM_EVIDENCE_SIGNING_KEY"] = (
        "demo-evidence-signing-key-not-for-production-0001"
    )
    os.environ["CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID"] = "load-key-1"
    os.environ["CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE"] = "0"
    os.environ["CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE"] = "0"

    import pgserver
    import psycopg
    import uvicorn
    from psycopg import sql

    from causal_stream.api import build_customer_app
    from causal_stream.internal_api import build_ops_app

    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    server = pgserver.get_server(base / "pgdata", cleanup_mode="delete")
    state: PlatformState | None = None
    try:
        admin_dsn = str(server.get_uri())
        applied = apply_migrations(admin_dsn)
        login_role = f"cs_load_app_{uuid.uuid4().hex[:8]}"
        password = f"pw_{uuid.uuid4().hex}"
        with psycopg.connect(admin_dsn, autocommit=True) as admin:
            admin.execute(
                sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} IN ROLE {}").format(
                    sql.Identifier(login_role),
                    sql.Literal(password),
                    sql.Identifier(APP_ROLE),
                )
            )
        restricted_dsn = _dsn_with_credentials(admin_dsn, login_role, password)
        state = PlatformState(
            state_db_path=admin_dsn,
            tenant_data_dsn=restricted_dsn,
            rank_timeout_ms=1000.0,
        )
        bootstrap_state_from_env(
            state,
            {
                "CAUSALSTREAM_TENANTS_JSON": json.dumps(
                    [
                        {
                            "tenant_id": fixture.TENANT,
                            "name": "Load test tenant (PostgreSQL)",
                            "api_key": fixture.API_KEY,
                            "qps_limit": qps_limit,
                            "monthly_event_quota": 10_000_000,
                        }
                    ]
                )
            },
        )
        state.register_catalog_items(fixture.TENANT, fixture._catalog_items(catalog_size))
        state.ingest_events(fixture.TENANT, fixture._interaction_events(catalog_size))
        if state.tenant_data_write_errors != 0:
            raise RuntimeError(
                f"tenant data write errors during seed: {state.tenant_data_write_errors}"
            )
        with psycopg.connect(admin_dsn) as admin:
            seeded_rows = {
                "tenant_catalog_items": int(
                    admin.execute(
                        "SELECT count(*) FROM tenant_catalog_items WHERE tenant_id = %s",
                        (fixture.TENANT,),
                    ).fetchone()[0]
                ),
                "tenant_interaction_events": int(
                    admin.execute(
                        "SELECT count(*) FROM tenant_interaction_events WHERE tenant_id = %s",
                        (fixture.TENANT,),
                    ).fetchone()[0]
                ),
                "tenant_audit_events": int(
                    admin.execute(
                        "SELECT count(*) FROM tenant_audit_events WHERE tenant_id = %s",
                        (fixture.TENANT,),
                    ).fetchone()[0]
                ),
            }
            server_version = str(admin.execute("SHOW server_version").fetchone()[0])
            pgvector_row = admin.execute(
                "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'"
            ).fetchone()
            pgvector_available = str(pgvector_row[0]) if pgvector_row else None
            audit_seq = int(admin.execute("SELECT count(*) FROM tenant_audit_events").fetchone()[0])
        if seeded_rows["tenant_catalog_items"] != catalog_size:
            raise RuntimeError(f"catalog mirror row mismatch: {seeded_rows}")
        if seeded_rows["tenant_interaction_events"] < 2 * 8 * 4:
            raise RuntimeError(f"interaction-event mirror row mismatch: {seeded_rows}")

        customer_app = build_customer_app(state, bootstrap_env=False)
        ops_app = build_ops_app(
            state, ops_api_key=fixture.OPS_KEY, ops_totp_secret="", bootstrap_env=False
        )

        def serve(app: object, port: int) -> None:
            config = uvicorn.Config(
                app, host="127.0.0.1", port=port, log_level="warning", access_log=False
            )
            uvicorn.Server(config).run()

        threads = [
            threading.Thread(target=serve, args=(customer_app, api_port), daemon=True),
            threading.Thread(target=serve, args=(ops_app, ops_port), daemon=True),
        ]
        for thread in threads:
            thread.start()
        for port in (api_port, ops_port):
            if not _wait_health(port, "/healthz"):
                print(f"health check failed for 127.0.0.1:{port}", file=sys.stderr)
                return 1

        def status_payload() -> dict[str, Any]:
            return {
                "written_at": time.time(),
                "tenant_data": state.tenant_data_status(),
                "persistence": state.persistence_status(),
                "tenant_data_write_errors": state.tenant_data_write_errors,
                "tenant_audit_write_errors": state.tenant_audit_write_errors,
                "audit_write_errors": state.audit_write_errors,
                "persistence_write_errors": state.persistence_write_errors,
                "requests_total": state.requests_total,
                "errors_total": state.errors_total,
                "seeded_tenant_audit_rows": audit_seq,
            }

        counted_tables = (
            "tenant_decisions",
            "tenant_outcomes",
            "tenant_audit_events",
            "tenant_interaction_events",
            "tenant_catalog_items",
        )

        def status_writer() -> None:
            diag = psycopg.connect(admin_dsn, autocommit=True)
            try:
                while not stop_event.is_set():
                    try:
                        payload = status_payload()
                        payload["pg_row_counts"] = {
                            table: int(diag.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
                            for table in counted_tables
                        }
                        (base / "status.json").write_text(
                            json.dumps(payload, indent=2), encoding="utf-8"
                        )
                    except Exception as exc:  # pragma: no cover - diagnostics only
                        with (base / "status_errors.log").open("a", encoding="utf-8") as handle:
                            handle.write(f"{exc!r}\n")
                    stop_event.wait(0.5)
            finally:
                with contextlib.suppress(Exception):
                    diag.close()

        threading.Thread(target=status_writer, daemon=True).start()
        ready = {
            "ready_at": time.time(),
            "backend": "postgresql",
            "control_plane": state.persistence_status(),
            "tenant_data": state.tenant_data_status(),
            "postgres_server_version": server_version,
            "pgvector_available_version": pgvector_available,
            "migrations_applied": applied,
            "restricted_role": login_role,
            "restricted_role_member_of": APP_ROLE,
            "api_port": api_port,
            "ops_port": ops_port,
            "tenant": fixture.TENANT,
            "catalog_size": catalog_size,
            "qps_limit": qps_limit,
            "rank_timeout_ms": state.rank_timeout_ms,
            "seeded_rows": seeded_rows,
        }
        (base / "ready.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "ready",
                    "backend": "postgresql",
                    "api_port": api_port,
                    "ops_port": ops_port,
                }
            ),
            flush=True,
        )
        while not stop_event.is_set():
            stop_event.wait(0.5)
        return 0
    finally:
        if state is not None:
            with contextlib.suppress(Exception):
                state.close()
        with contextlib.suppress(Exception):
            server.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
