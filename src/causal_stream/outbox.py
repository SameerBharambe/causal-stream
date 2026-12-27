"""Durable SQLite outbox for the tenant-audit RLS mirror projection.

The tenant audit hash chain is the source of truth in :class:`PlatformState`.
When PostgreSQL RLS audit mirroring is enabled, every tenant-attributed audit
entry is first written to this durable outbox row set and then delivered to
``tenant_audit_events`` through the restricted-role ``TenantScopedStore``.

Delivery semantics are **at-least-once with an idempotent consumer**:

* the mirror upsert is keyed by ``(tenant_id, event_key)`` so redelivery after
  a crash between the PostgreSQL write and the local acknowledgement rewrites
  the same row;
* pending rows for one tenant are delivered in audit-id order; a failed row
  blocks later rows for that tenant until it is retried or dead-lettered;
* retries use bounded exponential backoff, and rows that exhaust
  ``max_attempts`` move to the ``dead`` state for explicit operator replay;
* the outbox is not a distributed transaction. The in-memory hash chain append
  and the outbox insert are ordered under the state audit lock, and a failed
  outbox insert is counted and exposed as unpersisted so tenant-scoped reads
  fail closed instead of silently omitting entries.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from .telemetry import instrumented

__all__ = ["AuditOutbox", "OutboxError"]


class OutboxError(RuntimeError):
    """Raised when the audit outbox cannot be opened or written."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenant_audit_outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_id INTEGER NOT NULL,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'delivered', 'dead')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    next_attempt_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at REAL NOT NULL,
    delivered_at REAL,
    UNIQUE (tenant_id, event_key)
);
CREATE INDEX IF NOT EXISTS tenant_audit_outbox_status_idx
    ON tenant_audit_outbox (status, tenant_id, audit_id);
"""


class AuditOutbox:
    """SQLite-backed ordered outbox for tenant audit mirror rows.

    Pass ``path=None`` for a process-memory outbox (useful for tests and
    ephemeral deployments, but not crash durable). Any filesystem path gives a
    WAL-mode ``synchronous=FULL`` SQLite database.
    """

    def __init__(self, path: str | None = None) -> None:
        self._lock = threading.RLock()
        self._closed = False
        raw = None if path is None else str(path).strip()
        self.path = ":memory:" if not raw else os.path.abspath(raw)
        self.durable = self.path != ":memory:"
        if self.durable:
            parent = os.path.dirname(self.path)
            if not os.path.isdir(parent):
                raise OutboxError(f"Audit outbox directory does not exist: {parent}")
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(
                self.path, timeout=5.0, isolation_level=None, check_same_thread=False
            )
            connection.row_factory = sqlite3.Row
            if self.durable:
                connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.executescript(_SCHEMA)
        except sqlite3.Error as exc:
            if connection is not None:
                with contextlib.suppress(Exception):
                    connection.close()
            raise OutboxError(f"Cannot open audit outbox: {exc}") from exc
        self._connection = connection

    def _ensure_open(self) -> None:
        if self._closed:
            raise OutboxError("audit outbox is closed")

    @instrumented("causalstream.audit.outbox.enqueue")
    def enqueue(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Insert pending rows idempotently and return how many were new."""
        self._ensure_open()
        if not rows:
            return 0
        inserted = 0
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                for row in rows:
                    audit_id = int(row["audit_id"])
                    tenant_id = str(row["tenant_id"])
                    event_key = str(row["event_key"])
                    if not tenant_id.strip() or not event_key.strip():
                        raise OutboxError("outbox tenant_id and event_key must be non-empty")
                    payload = row["payload"]
                    raw = (
                        payload
                        if isinstance(payload, str)
                        else json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
                    )
                    cursor = self._connection.execute(
                        "INSERT OR IGNORE INTO tenant_audit_outbox "
                        "(audit_id, tenant_id, event_key, payload, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            audit_id,
                            tenant_id,
                            event_key,
                            raw,
                            float(row.get("created_at", time.time())),
                        ),
                    )
                    inserted += int(cursor.rowcount or 0)
                self._connection.execute("COMMIT")
            except (sqlite3.Error, KeyError, TypeError, ValueError) as exc:
                self._safe_rollback()
                raise OutboxError(f"Cannot enqueue audit outbox rows: {exc}") from exc
        return inserted

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "seq": int(row["seq"]),
            "audit_id": int(row["audit_id"]),
            "tenant_id": str(row["tenant_id"]),
            "event_key": str(row["event_key"]),
            "payload": str(row["payload"]),
            "status": str(row["status"]),
            "attempts": int(row["attempts"]),
            "next_attempt_at": float(row["next_attempt_at"]),
            "last_error": row["last_error"],
            "created_at": float(row["created_at"]),
            "delivered_at": row["delivered_at"],
        }

    def pending(self, *, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """Return pending rows ordered by audit id (all tenants, or one tenant)."""
        self._ensure_open()
        with self._lock:
            try:
                if tenant_id is None:
                    rows = self._connection.execute(
                        "SELECT * FROM tenant_audit_outbox WHERE status = 'pending' "
                        "ORDER BY audit_id ASC, seq ASC"
                    ).fetchall()
                else:
                    rows = self._connection.execute(
                        "SELECT * FROM tenant_audit_outbox "
                        "WHERE status = 'pending' AND tenant_id = ? "
                        "ORDER BY audit_id ASC, seq ASC",
                        (str(tenant_id),),
                    ).fetchall()
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot read pending audit outbox rows: {exc}") from exc
        return [self._row_to_dict(row) for row in rows]

    def dead_tenants(self, *, tenant_id: str | None = None) -> set[str]:
        """Return tenants with unresolved dead-letter rows (ordering blockers)."""
        self._ensure_open()
        with self._lock:
            try:
                if tenant_id is None:
                    rows = self._connection.execute(
                        "SELECT DISTINCT tenant_id FROM tenant_audit_outbox WHERE status = 'dead'"
                    ).fetchall()
                else:
                    rows = self._connection.execute(
                        "SELECT DISTINCT tenant_id FROM tenant_audit_outbox "
                        "WHERE status = 'dead' AND tenant_id = ?",
                        (str(tenant_id),),
                    ).fetchall()
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot read dead-lettered audit tenants: {exc}") from exc
        return {str(row[0]) for row in rows}

    def dead_letters(
        self, *, tenant_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return dead-lettered rows in audit-id order."""
        self._ensure_open()
        bound = max(1, min(int(limit), 1000))
        with self._lock:
            try:
                if tenant_id is None:
                    rows = self._connection.execute(
                        "SELECT * FROM tenant_audit_outbox WHERE status = 'dead' "
                        "ORDER BY audit_id ASC, seq ASC LIMIT ?",
                        (bound,),
                    ).fetchall()
                else:
                    rows = self._connection.execute(
                        "SELECT * FROM tenant_audit_outbox "
                        "WHERE status = 'dead' AND tenant_id = ? "
                        "ORDER BY audit_id ASC, seq ASC LIMIT ?",
                        (str(tenant_id), bound),
                    ).fetchall()
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot read dead-lettered audit rows: {exc}") from exc
        return [self._row_to_dict(row) for row in rows]

    def counts(self, *, tenant_id: str | None = None) -> dict[str, int]:
        """Return row counts by state (pending/delivered/dead/total)."""
        self._ensure_open()
        with self._lock:
            try:
                if tenant_id is None:
                    rows = self._connection.execute(
                        "SELECT status, count(*) FROM tenant_audit_outbox GROUP BY status"
                    ).fetchall()
                else:
                    rows = self._connection.execute(
                        "SELECT status, count(*) FROM tenant_audit_outbox "
                        "WHERE tenant_id = ? GROUP BY status",
                        (str(tenant_id),),
                    ).fetchall()
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot count audit outbox rows: {exc}") from exc
        counts = {"pending": 0, "delivered": 0, "dead": 0, "total": 0}
        for status, count in rows:
            key = str(status)
            if key in counts:
                counts[key] = int(count)
            counts["total"] += int(count)
        return counts

    def mark_delivered(self, seqs: Sequence[int], *, now: float | None = None) -> None:
        """Mark rows delivered in one transaction."""
        self._ensure_open()
        if not seqs:
            return
        delivered_at = time.time() if now is None else float(now)
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                self._connection.executemany(
                    "UPDATE tenant_audit_outbox SET status = 'delivered', "
                    "delivered_at = ?, last_error = NULL WHERE seq = ?",
                    [(delivered_at, int(seq)) for seq in seqs],
                )
                self._connection.execute("COMMIT")
            except sqlite3.Error as exc:
                self._safe_rollback()
                raise OutboxError(f"Cannot acknowledge audit outbox rows: {exc}") from exc

    def mark_retry(self, seq: int, *, error: str, attempts: int, next_attempt_at: float) -> None:
        """Record a failed attempt and schedule the next retry."""
        self._ensure_open()
        with self._lock:
            try:
                self._connection.execute(
                    "UPDATE tenant_audit_outbox SET attempts = ?, last_error = ?, "
                    "next_attempt_at = ? WHERE seq = ?",
                    (int(attempts), str(error)[:1000], float(next_attempt_at), int(seq)),
                )
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot record audit outbox retry: {exc}") from exc

    def mark_dead(self, seq: int, *, error: str, attempts: int) -> None:
        """Move a row to the dead-letter state after bounded retries."""
        self._ensure_open()
        with self._lock:
            try:
                self._connection.execute(
                    "UPDATE tenant_audit_outbox SET status = 'dead', attempts = ?, "
                    "last_error = ? WHERE seq = ?",
                    (int(attempts), str(error)[:1000], int(seq)),
                )
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot dead-letter audit outbox row: {exc}") from exc

    def prune_delivered(
        self,
        *,
        keep_last: int = 10_000,
        max_age_s: float | None = None,
        now: float | None = None,
    ) -> int:
        """Delete old delivered rows while keeping the newest ``keep_last`` and recent rows.

        Pending, dead and unpersisted rows are never pruned. ``max_age_s`` is measured
        from ``delivered_at``; rows without a delivery timestamp are kept.
        """
        self._ensure_open()
        keep = max(0, int(keep_last))
        if max_age_s is not None and (not float(max_age_s) >= 0.0):
            raise OutboxError("max_age_s must be non-negative")
        cutoff = (
            None
            if max_age_s is None
            else (time.time() if now is None else float(now)) - float(max_age_s)
        )
        deleted = 0
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                if cutoff is not None:
                    cursor = self._connection.execute(
                        "DELETE FROM tenant_audit_outbox WHERE status = 'delivered' "
                        "AND delivered_at IS NOT NULL AND delivered_at < ?",
                        (cutoff,),
                    )
                    deleted += int(cursor.rowcount or 0)
                cursor = self._connection.execute(
                    "DELETE FROM tenant_audit_outbox WHERE status = 'delivered' "
                    "AND seq NOT IN (SELECT seq FROM tenant_audit_outbox "
                    "WHERE status = 'delivered' ORDER BY seq DESC LIMIT ?)",
                    (keep,),
                )
                deleted += int(cursor.rowcount or 0)
                self._connection.execute("COMMIT")
            except sqlite3.Error as exc:
                self._safe_rollback()
                raise OutboxError(f"Cannot prune delivered audit outbox rows: {exc}") from exc
        return deleted

    def make_due(self, *, tenant_id: str | None = None) -> int:
        """Reset retry backoff so an explicit retry attempt runs immediately."""
        self._ensure_open()
        with self._lock:
            try:
                if tenant_id is None:
                    cursor = self._connection.execute(
                        "UPDATE tenant_audit_outbox SET next_attempt_at = 0 "
                        "WHERE status = 'pending'"
                    )
                else:
                    cursor = self._connection.execute(
                        "UPDATE tenant_audit_outbox SET next_attempt_at = 0 "
                        "WHERE status = 'pending' AND tenant_id = ?",
                        (str(tenant_id),),
                    )
                return int(cursor.rowcount or 0)
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot make audit outbox rows due: {exc}") from exc

    def replay_dead(self, *, tenant_id: str | None = None) -> int:
        """Return dead-lettered rows to pending with a fresh attempt budget."""
        self._ensure_open()
        with self._lock:
            try:
                if tenant_id is None:
                    cursor = self._connection.execute(
                        "UPDATE tenant_audit_outbox SET status = 'pending', attempts = 0, "
                        "next_attempt_at = 0, last_error = NULL WHERE status = 'dead'"
                    )
                else:
                    cursor = self._connection.execute(
                        "UPDATE tenant_audit_outbox SET status = 'pending', attempts = 0, "
                        "next_attempt_at = 0, last_error = NULL "
                        "WHERE status = 'dead' AND tenant_id = ?",
                        (str(tenant_id),),
                    )
                return int(cursor.rowcount or 0)
            except sqlite3.Error as exc:
                raise OutboxError(f"Cannot replay audit outbox dead letters: {exc}") from exc

    def _safe_rollback(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self._connection.execute("ROLLBACK")

    def close(self) -> None:
        """Close the outbox connection (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(sqlite3.Error):
                self._connection.close()

    def __enter__(self) -> AuditOutbox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
