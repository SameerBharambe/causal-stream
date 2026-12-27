"""Shared control-plane snapshot contract for the SQLite and PostgreSQL stores.

Keeping schema version, errors, canonical serialization, checksum validation and
DSN classification here removes the ``persistence`` <-> ``postgres_store`` import
cycle while preserving the public re-exports in :mod:`causal_stream.persistence`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from typing import Any, Protocol

SCHEMA_VERSION = 1
_KEYWORD_DSN_RE = re.compile(r"(?:^|\s)(?:host|hostaddr|dbname|user|service|port)=")


class ControlPlaneStoreProtocol(Protocol):
    """Shared contract implemented by the SQLite and PostgreSQL snapshot stores."""

    path: str

    def load(self) -> tuple[int, dict[str, Any]] | None: ...

    def save(self, payload: Mapping[str, Any], *, expected_revision: int) -> int: ...

    def close(self) -> None: ...


class PersistenceError(RuntimeError):
    """Base error for control-plane persistence failures."""


class PersistenceConflict(PersistenceError):
    """Raised when a writer tries to overwrite a newer persisted revision."""


class PersistenceCorruption(PersistenceError):
    """Raised when a persisted snapshot fails schema, checksum or chain checks."""


def _json_default(value: Any) -> Any:
    """Convert NumPy-like scalars to plain JSON values, rejecting unknown objects."""
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _canonical_payload(payload: Mapping[str, Any]) -> str:
    """Serialize a snapshot deterministically and reject non-finite numbers."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=_json_default,
    )


def decode_snapshot_row(
    revision: Any, schema_version: Any, checksum: Any, raw: Any
) -> tuple[int, dict[str, Any]]:
    """Validate one stored snapshot row and return ``(revision, payload)``.

    Shared by every backend so checksum, schema-version and JSON validation are
    identical for SQLite and PostgreSQL.
    """
    try:
        stored_schema = int(schema_version)
        stored_revision = int(revision)
    except (TypeError, ValueError) as exc:
        raise PersistenceCorruption("State snapshot metadata is malformed") from exc
    if stored_schema != SCHEMA_VERSION:
        raise PersistenceCorruption(f"Unsupported state database schema version {schema_version}")
    if not isinstance(raw, str) or not isinstance(checksum, str):
        raise PersistenceCorruption("State snapshot payload is malformed")
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != checksum:
        raise PersistenceCorruption("State snapshot checksum mismatch")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PersistenceCorruption("State snapshot is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PersistenceCorruption("State snapshot root must be an object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise PersistenceCorruption("State snapshot schema version mismatch")
    return stored_revision, payload


def is_postgres_target(target: str) -> bool:
    """Return whether ``target`` is a PostgreSQL DSN rather than a SQLite path."""
    raw = str(target).strip()
    lowered = raw.lower()
    if lowered.startswith(("postgresql://", "postgres://")):
        return True
    if "://" in raw or os.sep in raw or "/" in raw or "\\" in raw or raw.startswith("."):
        return False
    return bool(_KEYWORD_DSN_RE.search(lowered))
