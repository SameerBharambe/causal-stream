"""Transactional persistence for the CausalStream control plane.

Two backends implement the same snapshot contract:

* :class:`ControlPlaneStore` keeps one canonical JSON snapshot in a single
  SQLite row. Every save runs in one ``BEGIN IMMEDIATE`` transaction with a
  SHA-256 checksum and an optimistic revision guard. ``WAL`` journaling and
  ``synchronous=FULL`` make a committed snapshot durable across process restarts.
  This is a single-host durability layer.
* :class:`causal_stream.postgres_store.PostgresControlPlaneStore` keeps the same
  snapshot in PostgreSQL with row locking and an optimistic revision guard. It
  is selected by :func:`open_control_plane_store` when the configured location
  is a PostgreSQL DSN (``postgresql://`` or keyword conninfo).

Live feature history, bandits, exploration buffers and online caches are not
stored here, and a writer that loses a revision race must treat the conflict as
a failed write.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sqlite3
import threading
import time
from collections.abc import Mapping
from typing import Any

from .snapshot_contract import (
    SCHEMA_VERSION,
    ControlPlaneStoreProtocol,
    PersistenceConflict,
    PersistenceCorruption,
    PersistenceError,
    _canonical_payload,
    decode_snapshot_row,
    is_postgres_target,
)

__all__ = [
    "SCHEMA_VERSION",
    "ControlPlaneStore",
    "ControlPlaneStoreProtocol",
    "PersistenceConflict",
    "PersistenceCorruption",
    "PersistenceError",
    "_canonical_payload",
    "decode_snapshot_row",
    "is_postgres_target",
    "open_control_plane_store",
]


def open_control_plane_store(target: str) -> ControlPlaneStoreProtocol:
    """Open the control-plane snapshot store for a SQLite path or PostgreSQL DSN."""
    raw = str(target).strip()
    if is_postgres_target(raw):
        from .postgres_store import PostgresControlPlaneStore

        return PostgresControlPlaneStore(raw)
    return ControlPlaneStore(raw)


class ControlPlaneStore:
    """SQLite-backed control-plane snapshot store with checksum and revision guard."""

    backend = "sqlite"

    def __init__(self, path: str) -> None:
        """Open or create the snapshot database at ``path``."""
        if not path or not str(path).strip():
            raise ValueError("state database path must not be empty")
        resolved = os.path.abspath(str(path))
        parent = os.path.dirname(resolved)
        if not os.path.isdir(parent):
            raise ValueError(f"State database directory does not exist: {parent}")
        if os.path.isdir(resolved):
            raise ValueError(f"State database path is a directory: {resolved}")
        self.path = resolved
        self._lock = threading.RLock()
        try:
            connection = sqlite3.connect(
                resolved, timeout=5.0, isolation_level=None, check_same_thread=False
            )
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS control_plane_snapshot (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    revision INTEGER NOT NULL,
                    schema_version INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    checksum TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
        except (sqlite3.Error, OSError) as exc:
            raise PersistenceError(f"Cannot open state database: {exc}") from exc
        self._connection = connection

    def load(self) -> tuple[int, dict[str, Any]] | None:
        """Return ``(revision, snapshot)`` or ``None`` for an empty database."""
        with self._lock:
            try:
                row = self._connection.execute(
                    "SELECT revision, schema_version, checksum, payload "
                    "FROM control_plane_snapshot WHERE id = 1"
                ).fetchone()
            except sqlite3.Error as exc:
                raise PersistenceError(f"Cannot read state database: {exc}") from exc
        if row is None:
            return None
        revision, schema_version, checksum, raw = row
        return decode_snapshot_row(revision, schema_version, checksum, raw)

    def save(self, payload: Mapping[str, Any], *, expected_revision: int) -> int:
        """Commit a snapshot atomically and return the new revision.

        Raises :class:`PersistenceConflict` when the stored revision is not
        ``expected_revision`` and :class:`PersistenceError` on database failure.
        """
        raw = _canonical_payload(payload)
        checksum = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        new_revision = int(expected_revision) + 1
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                row = self._connection.execute(
                    "SELECT revision FROM control_plane_snapshot WHERE id = 1"
                ).fetchone()
                current = int(row[0]) if row is not None else 0
                if current != int(expected_revision):
                    raise PersistenceConflict(
                        f"State database revision changed from {expected_revision} to {current}"
                    )
                if row is None:
                    self._connection.execute(
                        "INSERT INTO control_plane_snapshot "
                        "(id, revision, schema_version, updated_at, checksum, payload) "
                        "VALUES (1, ?, ?, ?, ?, ?)",
                        (new_revision, SCHEMA_VERSION, time.time(), checksum, raw),
                    )
                else:
                    self._connection.execute(
                        "UPDATE control_plane_snapshot SET revision = ?, schema_version = ?, "
                        "updated_at = ?, checksum = ?, payload = ? WHERE id = 1",
                        (new_revision, SCHEMA_VERSION, time.time(), checksum, raw),
                    )
                self._connection.execute("COMMIT")
            except PersistenceConflict:
                self._safe_rollback()
                raise
            except (sqlite3.Error, TypeError, ValueError) as exc:
                self._safe_rollback()
                raise PersistenceError(f"Cannot save state snapshot: {exc}") from exc
        return new_revision

    def _safe_rollback(self) -> None:
        """Roll back the active SQLite transaction, ignoring rollback errors."""
        with contextlib.suppress(sqlite3.Error):
            self._connection.execute("ROLLBACK")

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock, contextlib.suppress(sqlite3.Error):
            self._connection.close()
