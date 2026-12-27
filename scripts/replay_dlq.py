#!/usr/bin/env python3
"""Replay tenant dead-letter events back into the PostgreSQL outbox.

The script is tenant-scoped: it sets ``app.tenant_id`` transaction-locally so the
forced RLS policies on ``dead_letter_events`` and ``outbox_events`` apply to the
restricted ``causalstream_app`` runtime role. ``--dry-run`` only reports the
selected rows and never writes. Replay is idempotent: the original
``(tenant_id, event_key)`` outbox row is reset to pending with attempts/error
cleared, and the dead-letter row is marked with ``replayed_at`` and
``replay_count`` in the same transaction. If that outbox row is already
``delivered``, it stays delivered and is reported under ``skipped_delivered``
without incrementing ``replay_count``.

Usage:
    python scripts/replay_dlq.py --dsn "$CAUSALSTREAM_PG_DSN" --tenant acme --dry-run
    python scripts/replay_dlq.py --dsn "$CAUSALSTREAM_PG_DSN" --tenant acme --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _validate_dsn(dsn: str) -> str:
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("dsn must be a non-empty PostgreSQL connection string")
    raw = dsn.strip()
    lowered = raw.lower()
    if not (
        lowered.startswith(("postgresql://", "postgres://"))
        or ("host=" in lowered or "dbname=" in lowered)
    ):
        raise ValueError("dsn must be a PostgreSQL URL or keyword connection string")
    return raw


def _validate_tenant(tenant: str) -> str:
    if not isinstance(tenant, str) or not tenant.strip():
        raise ValueError("tenant must be a non-empty string")
    return tenant.strip()


def _validate_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer in [1, 1000]")
    return limit


def replay_dead_letters(
    dsn: str,
    tenant: str,
    *,
    limit: int = 100,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replay up to ``limit`` unreplayed dead-letter rows for one tenant."""
    raw_dsn = _validate_dsn(dsn)
    tenant_id = _validate_tenant(tenant)
    bound_limit = _validate_limit(limit)
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "psycopg is required for DLQ replay (install the postgres extra)"
        ) from exc

    summary: dict[str, Any] = {
        "tenant": tenant_id,
        "dry_run": bool(dry_run),
        "limit": bound_limit,
        "selected": 0,
        "replayed": 0,
        "skipped_delivered": 0,
        "ids": [],
    }
    try:
        with (
            psycopg.connect(raw_dsn, connect_timeout=10) as connection,
            connection.transaction(),
        ):
            connection.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
            rows = connection.execute(
                "SELECT id, event_key, event_type, payload "
                "FROM dead_letter_events "
                "WHERE tenant_id = %s AND replayed_at IS NULL "
                "ORDER BY id ASC LIMIT %s FOR UPDATE SKIP LOCKED",
                (tenant_id, bound_limit),
            ).fetchall()
            summary["ids"] = [int(row[0]) for row in rows]
            summary["selected"] = len(rows)
            if dry_run or not rows:
                return summary
            for row_id, event_key, event_type, payload in rows:
                payload_text = (
                    payload
                    if isinstance(payload, str)
                    else json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
                )
                replayed = (
                    connection.execute(
                        "INSERT INTO outbox_events "
                        "(tenant_id, event_key, event_type, payload) "
                        "VALUES (%s, %s, %s, %s::jsonb) "
                        "ON CONFLICT (tenant_id, event_key) DO UPDATE SET "
                        "status = 'pending', attempts = 0, available_at = now(), "
                        "delivered_at = NULL, last_error = NULL "
                        "WHERE outbox_events.status <> 'delivered' "
                        "RETURNING id",
                        (tenant_id, str(event_key), str(event_type), payload_text),
                    ).fetchone()
                    is not None
                )
                # A delivered outbox row is not reset. Mark its DLQ row resolved
                # without incrementing replay_count or reporting a replay.
                connection.execute(
                    "UPDATE dead_letter_events "
                    "SET replayed_at = now(), replay_count = replay_count + %s "
                    "WHERE tenant_id = %s AND id = %s",
                    (1 if replayed else 0, tenant_id, int(row_id)),
                )
                if replayed:
                    summary["replayed"] += 1
                else:
                    summary["skipped_delivered"] += 1
            return summary
    except Exception as exc:
        raise RuntimeError(f"DLQ replay failed: {type(exc).__name__}: {exc}") from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dsn", required=True, help="PostgreSQL connection string")
    parser.add_argument("--tenant", required=True, help="Tenant identifier")
    parser.add_argument("--limit", type=int, default=100, help="Maximum rows to replay")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report selected rows without writing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; return 0 on success and non-zero on any error."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = replay_dead_letters(
            args.dsn,
            args.tenant,
            limit=args.limit,
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
