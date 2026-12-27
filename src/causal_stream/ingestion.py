"""Durable local event ingestion, decision/outcome ledger and bitemporal feature history.

The module provides SQLite WAL (``synchronous=FULL``) stores for single-host
durability and reproducible replays. It is deliberately independent from the
in-memory ``PlatformState`` control plane:

* :class:`SchemaRegistry` - versioned schema validation and safe additive evolution.
* :class:`DurableEventLog` - idempotent tenant-scoped event batches, durable DLQ,
  watermarks/late-arrival detection, bounded log backpressure and consumer replay
  cursors.
* :class:`DurableDecisionOutcomeLog` - recommendation decisions and feedback outcomes
  joined by event time within an attribution window.
* :class:`DurableFeatureHistory` - bitemporal feature records with strict
  ``event_ts <= as_of_ts`` and ``available_at <= knowledge_ts`` queries.

All stores use stdlib SQLite only and enforce tenant isolation in every SQL
statement. They are not a distributed database; multiple processes must not
write the same SQLite file concurrently.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "request",
        "decision",
        "impression",
        "click",
        "conversion",
        "purchase",
        "skip",
        "dwell",
        "dismiss",
        "not_interested",
        "feedback",
    }
)
OUTCOME_TYPES: frozenset[str] = frozenset(
    {
        "impression",
        "click",
        "conversion",
        "purchase",
        "skip",
        "dwell",
        "dismiss",
        "not_interested",
    }
)
JSON_TYPES: frozenset[str] = frozenset(
    {"string", "number", "integer", "boolean", "object", "array", "any"}
)


class IngestionError(RuntimeError):
    """Base error for durable ingestion failures."""


class SchemaValidationError(ValueError):
    """Raised when a payload fails schema registration or validation."""


class SchemaEvolutionError(ValueError):
    """Raised when a schema change is not backward compatible."""


class TenantIsolationError(ValueError):
    """Raised when a payload declares a tenant different from the requested tenant."""


class BackpressureError(RuntimeError):
    """Raised when a batch or retained-log bound would be exceeded."""


class StoreIntegrityError(RuntimeError):
    """Raised when a durable store fails an integrity check."""


# ---------------------------------------------------------------------------
# Versioned schema registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """One field contract inside a versioned JSON schema."""

    name: str
    types: tuple[str, ...] = ("any",)
    required: bool = False
    default: Any = None
    nullable: bool = False
    enum: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        """Validate field definition."""
        if not self.name or not str(self.name).strip():
            raise SchemaValidationError("field name must be non-empty")
        if not self.types or any(t not in JSON_TYPES for t in self.types):
            raise SchemaValidationError(f"Invalid JSON type in field {self.name!r}")


@dataclass(frozen=True)
class EventSchema:
    """Immutable named schema version."""

    name: str
    version: int
    fields: Mapping[str, FieldSpec] = field(default_factory=dict)
    allow_unknown: bool = False
    description: str = ""


def _json_type_matches(value: Any, type_name: str) -> bool:
    """Return whether ``value`` matches a JSON schema type name."""
    if type_name == "any":
        return True
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, (list, tuple))
    return False


def _validate_field_value(spec: FieldSpec, value: Any, path: str) -> None:
    """Validate a single field value against its contract."""
    if value is None:
        if spec.nullable:
            return
        raise SchemaValidationError(f"{path} must not be null")
    if not any(_json_type_matches(value, t) for t in spec.types):
        raise SchemaValidationError(
            f"{path} has type {type(value).__name__}, expected {'/'.join(spec.types)}"
        )
    if (
        any(t == "number" for t in spec.types)
        and isinstance(value, float)
        and not math.isfinite(value)
    ):
        raise SchemaValidationError(f"{path} must be finite")
    if spec.enum is not None and value not in spec.enum:
        raise SchemaValidationError(f"{path} must be one of {list(spec.enum)!r}")


class SchemaRegistry:
    """Thread-safe registry of versioned schemas with additive evolution rules."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._schemas: dict[tuple[str, int], EventSchema] = {}

    def register(self, schema: EventSchema) -> EventSchema:
        """Register one immutable schema version; duplicate versions are rejected."""
        if not schema.name or not str(schema.name).strip():
            raise SchemaValidationError("schema name must be non-empty")
        if not isinstance(schema.version, int) or isinstance(schema.version, bool):
            raise SchemaValidationError("schema version must be an integer")
        if schema.version < 1:
            raise SchemaValidationError("schema version must be >= 1")
        for fname, fspec in schema.fields.items():
            if fname != fspec.name:
                raise SchemaValidationError(
                    f"field map key {fname!r} does not match spec name {fspec.name!r}"
                )
        with self._lock:
            key = (schema.name, schema.version)
            if key in self._schemas:
                raise SchemaValidationError(
                    f"Schema {schema.name!r} version {schema.version} is already registered"
                )
            existing_versions = [v for (name, v) in self._schemas if name == schema.name]
            if existing_versions and schema.version <= max(existing_versions):
                raise SchemaEvolutionError(
                    f"Schema {schema.name!r} version {schema.version} must be greater than "
                    f"latest version {max(existing_versions)}"
                )
            self._schemas[key] = schema
            return schema

    def get(self, name: str, version: int) -> EventSchema:
        """Return a registered schema or raise :class:`SchemaValidationError`."""
        with self._lock:
            schema = self._schemas.get((name, int(version)))
        if schema is None:
            raise SchemaValidationError(f"Unknown schema {name!r} version {version}")
        return schema

    def versions(self, name: str) -> list[int]:
        """Return sorted registered versions for ``name``."""
        with self._lock:
            return sorted(v for (schema_name, v) in self._schemas if schema_name == name)

    def latest_version(self, name: str) -> int | None:
        """Return the latest registered version for ``name``, or ``None``."""
        versions = self.versions(name)
        return versions[-1] if versions else None

    def evolve(
        self,
        name: str,
        new_version: int,
        *,
        add_optional: Mapping[str, FieldSpec] | None = None,
        description: str = "",
    ) -> EventSchema:
        """Create a new version by adding optional fields only.

        Existing fields, their types, required/optional status, nullability, defaults
        and enum constraints are preserved exactly. Required fields cannot be added
        and existing fields cannot be removed or changed.
        """
        with self._lock:
            latest = self.latest_version(name)
            if latest is None:
                raise SchemaValidationError(f"Unknown schema {name!r}")
            if new_version <= latest:
                raise SchemaEvolutionError(
                    f"new_version {new_version} must be greater than latest version {latest}"
                )
            base = self._schemas[(name, latest)]
            fields = dict(base.fields)
            for fname, fspec in (add_optional or {}).items():
                if fname != fspec.name:
                    raise SchemaValidationError(
                        f"field map key {fname!r} does not match spec name {fspec.name!r}"
                    )
                if fname in fields:
                    raise SchemaEvolutionError(
                        f"Cannot change existing field {fname!r} in additive evolution"
                    )
                if fspec.required:
                    raise SchemaEvolutionError(
                        f"Cannot add required field {fname!r} to an existing schema"
                    )
                fields[fname] = fspec
            evolved = EventSchema(
                name=name,
                version=new_version,
                fields=fields,
                allow_unknown=base.allow_unknown,
                description=description or base.description,
            )
            if any(v == new_version for (n, v) in self._schemas if n == name):
                raise SchemaValidationError(
                    f"Schema {name!r} version {new_version} is already registered"
                )
            self._schemas[(name, new_version)] = evolved
            return evolved

    def validate(
        self,
        name: str,
        version: int,
        payload: Mapping[str, Any],
        *,
        apply_defaults: bool = True,
    ) -> dict[str, Any]:
        """Validate ``payload`` and return a normalized copy with optional defaults."""
        if not isinstance(payload, Mapping):
            raise SchemaValidationError("payload must be a JSON object")
        schema = self.get(name, version)
        out: dict[str, Any] = {}
        for key, value in payload.items():
            if key not in schema.fields:
                if schema.allow_unknown:
                    out[str(key)] = value
                    continue
                raise SchemaValidationError(f"Unknown field {key!r} for schema {name!r}")
            _validate_field_value(schema.fields[str(key)], value, str(key))
            out[str(key)] = value
        for fname, spec in schema.fields.items():
            if fname in out:
                continue
            if spec.required:
                raise SchemaValidationError(f"Missing required field {fname!r}")
            if apply_defaults and spec.default is not None:
                _validate_field_value(spec, spec.default, fname)
                out[fname] = spec.default
            elif apply_defaults and spec.nullable:
                out[fname] = None
        return out


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _resolve_db_path(path: str) -> str:
    """Validate and resolve a SQLite path; allow ``:memory:`` for tests."""
    if not path or not str(path).strip():
        raise ValueError("database path must not be empty")
    raw = str(path)
    if raw == ":memory:":
        return raw
    resolved = os.path.abspath(raw)
    parent = os.path.dirname(resolved)
    if not os.path.isdir(parent):
        raise ValueError(f"database directory does not exist: {parent}")
    if os.path.isdir(resolved):
        raise ValueError(f"database path is a directory: {resolved}")
    return resolved


def _canonical_json(value: Any) -> str:
    """Serialize JSON deterministically and reject non-finite numbers."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_digest(record: Mapping[str, Any], fields: Sequence[str]) -> str:
    """Hash selected fields of a prepared record for idempotency conflict checks."""
    return _sha256_text(_canonical_json({field: record[field] for field in fields}))


_EVENT_IDENTITY_FIELDS: tuple[str, ...] = (
    "event_id",
    "idempotency_key",
    "event_type",
    "user_id",
    "session_id",
    "item_id",
    "event_ts",
    "available_at",
    "schema_version",
    "request_id",
    "policy_id",
    "policy_version",
    "model_version",
    "payload_json",
    "metadata_json",
)
_OUTCOME_IDENTITY_FIELDS: tuple[str, ...] = (
    "outcome_id",
    "idempotency_key",
    "decision_id",
    "request_id",
    "user_id",
    "session_id",
    "item_id",
    "outcome_type",
    "value",
    "event_ts",
    "metadata_json",
)
# ``decision_ts`` is server-generated at ranking time and is deliberately excluded so an
# identical client retry after restart compares as a duplicate, not a conflict.
_DECISION_IDENTITY_FIELDS: tuple[str, ...] = (
    "request_id",
    "user_id",
    "session_id",
    "policy_id",
    "policy_version",
    "model_version",
    "selected_items_json",
    "propensities_json",
    "metadata_json",
)


def _event_record_digest(record: Mapping[str, Any]) -> str:
    material = {
        field: record[field]
        for field in _EVENT_IDENTITY_FIELDS
        if field not in ("event_ts", "available_at")
    }
    supplied = bool(record["ts_client_supplied"])
    material["ts_client_supplied"] = supplied
    if supplied:
        material["event_ts"] = record["event_ts"]
        material["available_at"] = record["available_at"]
    return _sha256_text(_canonical_json(material))


def _outcome_record_digest(record: Mapping[str, Any]) -> str:
    material = {field: record[field] for field in _OUTCOME_IDENTITY_FIELDS if field != "event_ts"}
    supplied = bool(record["ts_client_supplied"])
    material["ts_client_supplied"] = supplied
    if supplied:
        material["event_ts"] = record["event_ts"]
    return _sha256_text(_canonical_json(material))


def preview_event_identity_digest(raw: Mapping[str, Any], tenant_id: str) -> str | None:
    """Return the normalized envelope digest for an event without writing it."""
    try:
        prepared = _prepare_event(
            raw,
            tenant_id,
            allowed_event_types=DEFAULT_EVENT_TYPES,
            registry=None,
            schema_name=None,
            default_schema_version=1,
            ingested_at=0.0,
        )
    except (SchemaValidationError, TenantIsolationError):
        return None
    return prepared["payload_sha256"]


def _finite_ts(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaValidationError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise SchemaValidationError(f"{name} must be a finite number")
    return out


def _optional_str(value: Any, name: str, *, max_len: int = 256) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaValidationError(f"{name} must be a string")
    text = value.strip()
    if not text:
        return None
    if len(text) > max_len:
        raise SchemaValidationError(f"{name} exceeds maximum length {max_len}")
    return text


def _required_str(value: Any, name: str, *, max_len: int = 256) -> str:
    text = _optional_str(value, name, max_len=max_len)
    if text is None:
        raise SchemaValidationError(f"{name} is required")
    return text


def _item_id_text(value: Any, name: str = "item_id") -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise SchemaValidationError(f"{name} must be an int or string")
    text = str(value).strip()
    if not text or len(text) > 128:
        raise SchemaValidationError(f"{name} is invalid")
    return text


def _check_tenant_mismatch(raw: Mapping[str, Any], tenant_id: str) -> None:
    declared = raw.get("tenant_id")
    if declared is not None and str(declared) != tenant_id:
        raise TenantIsolationError("Payload tenant_id does not match the requested tenant")


def _open_connection(path: str, schema_sql: str) -> sqlite3.Connection:
    resolved = _resolve_db_path(path)
    try:
        conn = sqlite3.connect(resolved, timeout=5.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(schema_sql)
    except (sqlite3.Error, OSError) as exc:
        raise IngestionError(f"Cannot open ingestion database: {exc}") from exc
    return conn


def _safe_rollback(conn: sqlite3.Connection) -> None:
    with contextlib.suppress(sqlite3.Error):
        conn.execute("ROLLBACK")


def _json_loads(text: Any, default: Any) -> Any:
    if not isinstance(text, str):
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


# ---------------------------------------------------------------------------
# Durable event log
# ---------------------------------------------------------------------------

_EVENT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    event_type TEXT NOT NULL,
    user_id TEXT,
    session_id TEXT,
    item_id TEXT,
    event_ts REAL NOT NULL,
    available_at REAL NOT NULL,
    ingested_at REAL NOT NULL,
    schema_version INTEGER NOT NULL,
    request_id TEXT,
    policy_id TEXT,
    policy_version TEXT,
    model_version TEXT,
    payload_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    is_late INTEGER NOT NULL DEFAULT 0,
    ts_client_supplied INTEGER NOT NULL DEFAULT 1,
    UNIQUE(tenant_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_events_tenant_time ON events(tenant_id, event_ts, seq);
CREATE INDEX IF NOT EXISTS idx_events_tenant_user ON events(tenant_id, user_id, event_ts);
CREATE TABLE IF NOT EXISTS dead_letters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    event_id TEXT,
    reason TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    failed_at REAL NOT NULL,
    replayed_at REAL
);
CREATE INDEX IF NOT EXISTS idx_dlq_tenant ON dead_letters(tenant_id, id);
CREATE TABLE IF NOT EXISTS event_watermarks (
    tenant_id TEXT PRIMARY KEY,
    watermark_ts REAL NOT NULL,
    max_ingested_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS replay_cursors (
    tenant_id TEXT NOT NULL,
    consumer_name TEXT NOT NULL,
    last_event_ts REAL,
    last_seq INTEGER,
    updated_at REAL NOT NULL,
    PRIMARY KEY(tenant_id, consumer_name)
);
CREATE TABLE IF NOT EXISTS event_metrics (
    tenant_id TEXT PRIMARY KEY,
    accepted INTEGER NOT NULL DEFAULT 0,
    duplicates INTEGER NOT NULL DEFAULT 0,
    dead_lettered INTEGER NOT NULL DEFAULT 0,
    late INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
"""


def _prepare_event(
    raw: Any,
    tenant_id: str,
    *,
    allowed_event_types: frozenset[str],
    registry: SchemaRegistry | None,
    schema_name: str | None,
    default_schema_version: int,
    ingested_at: float,
) -> dict[str, Any]:
    """Validate and normalize one event envelope; raise SchemaValidationError."""
    if not isinstance(raw, Mapping):
        raise SchemaValidationError("event must be a JSON object")
    _check_tenant_mismatch(raw, tenant_id)
    data: Mapping[str, Any] = raw
    schema_version = raw.get("schema_version", default_schema_version)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise SchemaValidationError("schema_version must be an integer")
    if schema_version < 1:
        raise SchemaValidationError("schema_version must be >= 1")
    if registry is not None and schema_name is not None:
        data = registry.validate(schema_name, schema_version, raw)
    event_id_raw = data.get("event_id")
    idem_raw = data.get("idempotency_key")
    if event_id_raw is None and idem_raw is None:
        raise SchemaValidationError("event_id or idempotency_key is required")
    event_id = _required_str(event_id_raw if event_id_raw is not None else idem_raw, "event_id")
    idempotency_key = _required_str(
        idem_raw if idem_raw is not None else event_id, "idempotency_key"
    )
    event_type = _required_str(data.get("event_type"), "event_type", max_len=64)
    if event_type not in allowed_event_types:
        raise SchemaValidationError(f"Unsupported event_type {event_type!r}")
    event_ts = _finite_ts(data.get("event_ts"), "event_ts")
    raw_available = data.get("available_at")
    available_at = event_ts if raw_available is None else _finite_ts(raw_available, "available_at")
    payload = data.get("payload", {})
    metadata = data.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise SchemaValidationError("metadata must be a JSON object")
    try:
        payload_json = _canonical_json(payload)
        metadata_json = _canonical_json(dict(metadata))
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"payload/metadata must be finite JSON: {exc}") from exc
    ts_supplied_raw = data.get("_ts_client_supplied", True)
    if not isinstance(ts_supplied_raw, bool):
        raise SchemaValidationError("_ts_client_supplied must be a boolean")
    event_id = event_id[:256]
    idempotency_key = idempotency_key[:256]
    item_id = _item_id_text(data.get("item_id"))
    prepared = {
        "tenant_id": tenant_id,
        "event_id": event_id,
        "idempotency_key": idempotency_key,
        "event_type": event_type,
        "user_id": _optional_str(data.get("user_id"), "user_id"),
        "session_id": _optional_str(data.get("session_id"), "session_id"),
        "item_id": item_id,
        "event_ts": event_ts,
        "available_at": available_at,
        "ingested_at": ingested_at,
        "schema_version": schema_version,
        "request_id": _optional_str(data.get("request_id"), "request_id"),
        "policy_id": _optional_str(data.get("policy_id"), "policy_id"),
        "policy_version": _optional_str(data.get("policy_version"), "policy_version"),
        "model_version": _optional_str(data.get("model_version"), "model_version"),
        "payload_json": payload_json,
        "metadata_json": metadata_json,
        "ts_client_supplied": 1 if ts_supplied_raw else 0,
    }
    prepared["payload_sha256"] = _event_record_digest(prepared)
    return prepared


def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "seq": int(row["seq"]),
        "tenant_id": row["tenant_id"],
        "event_id": row["event_id"],
        "idempotency_key": row["idempotency_key"],
        "event_type": row["event_type"],
        "user_id": row["user_id"],
        "session_id": row["session_id"],
        "item_id": row["item_id"],
        "event_ts": float(row["event_ts"]),
        "available_at": float(row["available_at"]),
        "ingested_at": float(row["ingested_at"]),
        "schema_version": int(row["schema_version"]),
        "request_id": row["request_id"],
        "policy_id": row["policy_id"],
        "policy_version": row["policy_version"],
        "model_version": row["model_version"],
        "payload": _json_loads(row["payload_json"], None),
        "metadata": _json_loads(row["metadata_json"], {}),
        "payload_sha256": row["payload_sha256"],
        "is_late": bool(row["is_late"]),
    }


class DurableEventLog:
    """SQLite-backed tenant-scoped event log with DLQ, replay and watermarks."""

    def __init__(
        self,
        path: str,
        *,
        registry: SchemaRegistry | None = None,
        schema_name: str | None = "event",
        default_schema_version: int = 1,
        allowed_event_types: Sequence[str] | None = None,
        late_tolerance_s: float = 0.0,
        max_batch_size: int = 1000,
        max_rows: int = 1_000_000,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1")
        if late_tolerance_s < 0 or not math.isfinite(late_tolerance_s):
            raise ValueError("late_tolerance_s must be finite and >= 0")
        self.path = _resolve_db_path(path)
        self.registry = registry
        self.schema_name = schema_name
        self.default_schema_version = int(default_schema_version)
        self.allowed_event_types = (
            frozenset(allowed_event_types)
            if allowed_event_types is not None
            else DEFAULT_EVENT_TYPES
        )
        self.late_tolerance_s = float(late_tolerance_s)
        self.max_batch_size = int(max_batch_size)
        self.max_rows = int(max_rows)
        self._lock = threading.RLock()
        self._conn = _open_connection(self.path, _EVENT_SCHEMA_SQL)
        self._ensure_schema()
        self._closed = False

    def _ensure_schema(self) -> None:
        columns = {
            str(row["name"]) for row in self._conn.execute("PRAGMA table_info(events)").fetchall()
        }
        if "ts_client_supplied" not in columns:
            self._conn.execute(
                "ALTER TABLE events ADD COLUMN ts_client_supplied INTEGER NOT NULL DEFAULT 1"
            )

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            if not self._closed:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.close()
                self._closed = True

    def __enter__(self) -> DurableEventLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise IngestionError("DurableEventLog is closed")

    def classify_event(self, tenant_id: str, raw: Mapping[str, Any]) -> tuple[str, str | None]:
        """Classify a candidate event as new/duplicate/conflict against stored rows.

        Returns ``(status, digest)`` where status is one of ``new``, ``duplicate``,
        ``conflict`` or ``invalid``. The digest covers the full normalized envelope so
        changing any envelope field under the same idempotency key is a conflict.
        """
        _required_str(tenant_id, "tenant_id", max_len=64)
        try:
            prepared = _prepare_event(
                raw,
                tenant_id,
                allowed_event_types=self.allowed_event_types,
                registry=self.registry,
                schema_name=self.schema_name,
                default_schema_version=self.default_schema_version,
                ingested_at=0.0,
            )
        except SchemaValidationError:
            return "invalid", None
        digest = prepared["payload_sha256"]
        with self._lock:
            self._check_open()
            existing = self._conn.execute(
                "SELECT payload_sha256 FROM events WHERE tenant_id = ? AND idempotency_key = ?",
                (tenant_id, prepared["idempotency_key"]),
            ).fetchone()
        if existing is None:
            return "new", digest
        if str(existing["payload_sha256"]) == digest:
            return "duplicate", digest
        return "conflict", digest

    def append_events(self, tenant_id: str, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Append a batch atomically and return counts and accepted/duplicate ids."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
            raise SchemaValidationError("events must be a sequence of mappings")
        batch = list(events)
        if len(batch) > self.max_batch_size:
            raise BackpressureError(
                f"batch size {len(batch)} exceeds max_batch_size {self.max_batch_size}"
            )
        # Reject cross-tenant declarations before opening any transaction.
        for raw in batch:
            if isinstance(raw, Mapping):
                _check_tenant_mismatch(raw, tenant_id)
        accepted_ids: list[str] = []
        duplicate_keys: list[str] = []
        conflict_keys: list[str] = []
        dead_letters: list[dict[str, str]] = []
        late_count = 0
        now = time.time()
        if not batch:
            return {
                "accepted": 0,
                "duplicates": 0,
                "conflicts": 0,
                "dead_lettered": 0,
                "late": 0,
                "accepted_event_ids": [],
                "duplicate_keys": [],
                "conflict_keys": [],
                "dead_letters": [],
            }
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                current_rows = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM events WHERE tenant_id = ?", (tenant_id,)
                    ).fetchone()[0]
                )
                if current_rows + len(batch) > self.max_rows:
                    raise BackpressureError(
                        f"retained event rows would exceed max_rows {self.max_rows}"
                    )
                seen_in_batch: dict[str, str] = {}
                raw_by_key: dict[str, str] = {}
                metric_duplicates = 0
                metric_dead = 0
                metric_late = 0
                prepared_events: list[dict[str, Any]] = []
                for raw in batch:
                    raw_json: str
                    try:
                        raw_json = _canonical_json(raw)
                    except (TypeError, ValueError):
                        raw_json = json.dumps({"repr": repr(raw)}, ensure_ascii=True)
                    try:
                        prepared = _prepare_event(
                            raw,
                            tenant_id,
                            allowed_event_types=self.allowed_event_types,
                            registry=self.registry,
                            schema_name=self.schema_name,
                            default_schema_version=self.default_schema_version,
                            ingested_at=now,
                        )
                    except SchemaValidationError as exc:
                        reason = str(exc)
                        event_id = (
                            str(raw.get("event_id"))
                            if isinstance(raw, Mapping) and raw.get("event_id") is not None
                            else None
                        )
                        conn.execute(
                            "INSERT INTO dead_letters (tenant_id, event_id, reason, raw_json, "
                            "failed_at) VALUES (?, ?, ?, ?, ?)",
                            (tenant_id, event_id, reason, raw_json, now),
                        )
                        dead_letters.append({"event_id": event_id or "", "reason": reason})
                        metric_dead += 1
                        continue
                    key = prepared["idempotency_key"]
                    digest = prepared["payload_sha256"]
                    if key in seen_in_batch:
                        if seen_in_batch[key] == digest:
                            duplicate_keys.append(key)
                            metric_duplicates += 1
                        else:
                            reason = (
                                "idempotency key conflict: payload differs from an earlier "
                                "event in this batch"
                            )
                            conn.execute(
                                "INSERT INTO dead_letters (tenant_id, event_id, reason, raw_json, "
                                "failed_at) VALUES (?, ?, ?, ?, ?)",
                                (tenant_id, prepared["event_id"], reason, raw_json, now),
                            )
                            dead_letters.append(
                                {"event_id": prepared["event_id"], "reason": reason}
                            )
                            conflict_keys.append(key)
                            metric_dead += 1
                        continue
                    seen_in_batch[key] = digest
                    raw_by_key[key] = raw_json
                    prepared_events.append(prepared)
                watermark_row = conn.execute(
                    "SELECT watermark_ts FROM event_watermarks WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()
                watermark = (
                    float(watermark_row["watermark_ts"]) if watermark_row is not None else None
                )
                for prepared in prepared_events:
                    key = prepared["idempotency_key"]
                    exists = conn.execute(
                        "SELECT payload_sha256 FROM events WHERE tenant_id = ? "
                        "AND idempotency_key = ?",
                        (tenant_id, key),
                    ).fetchone()
                    if exists is not None:
                        if str(exists["payload_sha256"]) == prepared["payload_sha256"]:
                            duplicate_keys.append(key)
                            metric_duplicates += 1
                        else:
                            reason = (
                                "idempotency key conflict: payload differs from the stored event"
                            )
                            conn.execute(
                                "INSERT INTO dead_letters (tenant_id, event_id, reason, raw_json, "
                                "failed_at) VALUES (?, ?, ?, ?, ?)",
                                (
                                    tenant_id,
                                    prepared["event_id"],
                                    reason,
                                    raw_by_key[key],
                                    now,
                                ),
                            )
                            dead_letters.append(
                                {"event_id": prepared["event_id"], "reason": reason}
                            )
                            conflict_keys.append(key)
                            metric_dead += 1
                        continue
                    is_late = 0
                    if watermark is None:
                        watermark = prepared["event_ts"]
                    else:
                        if prepared["event_ts"] < watermark - self.late_tolerance_s:
                            is_late = 1
                            late_count += 1
                            metric_late += 1
                        watermark = max(watermark, prepared["event_ts"])
                    conn.execute(
                        "INSERT INTO events (tenant_id, event_id, idempotency_key, "
                        "event_type, user_id, session_id, item_id, event_ts, available_at, "
                        "ingested_at, schema_version, request_id, policy_id, policy_version, "
                        "model_version, payload_json, metadata_json, payload_sha256, is_late, "
                        "ts_client_supplied) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            tenant_id,
                            prepared["event_id"],
                            prepared["idempotency_key"],
                            prepared["event_type"],
                            prepared["user_id"],
                            prepared["session_id"],
                            prepared["item_id"],
                            prepared["event_ts"],
                            prepared["available_at"],
                            prepared["ingested_at"],
                            prepared["schema_version"],
                            prepared["request_id"],
                            prepared["policy_id"],
                            prepared["policy_version"],
                            prepared["model_version"],
                            prepared["payload_json"],
                            prepared["metadata_json"],
                            prepared["payload_sha256"],
                            is_late,
                            prepared["ts_client_supplied"],
                        ),
                    )
                    accepted_ids.append(prepared["event_id"])
                if watermark is not None and accepted_ids:
                    conn.execute(
                        "INSERT INTO event_watermarks (tenant_id, watermark_ts, "
                        "max_ingested_at, updated_at) VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(tenant_id) DO UPDATE SET "
                        "watermark_ts = MAX(event_watermarks.watermark_ts, excluded.watermark_ts), "
                        "max_ingested_at = MAX(event_watermarks.max_ingested_at, "
                        "excluded.max_ingested_at), updated_at = excluded.updated_at",
                        (tenant_id, watermark, now, now),
                    )
                conn.execute(
                    "INSERT INTO event_metrics (tenant_id, accepted, duplicates, "
                    "dead_lettered, late, updated_at) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(tenant_id) DO UPDATE SET "
                    "accepted = event_metrics.accepted + excluded.accepted, "
                    "duplicates = event_metrics.duplicates + excluded.duplicates, "
                    "dead_lettered = event_metrics.dead_lettered + excluded.dead_lettered, "
                    "late = event_metrics.late + excluded.late, "
                    "updated_at = excluded.updated_at",
                    (
                        tenant_id,
                        len(accepted_ids),
                        metric_duplicates,
                        metric_dead,
                        metric_late,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except BackpressureError:
                _safe_rollback(conn)
                raise
            except (sqlite3.Error, TypeError, ValueError) as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot append events: {exc}") from exc
        return {
            "accepted": len(accepted_ids),
            "duplicates": len(duplicate_keys),
            "conflicts": len(conflict_keys),
            "dead_lettered": len(dead_letters),
            "late": late_count,
            "accepted_event_ids": accepted_ids,
            "duplicate_keys": duplicate_keys,
            "conflict_keys": conflict_keys,
            "dead_letters": dead_letters,
        }

    def fetch_events(
        self,
        tenant_id: str,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        event_type: str | None = None,
        user_id: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return tenant events in deterministic ``(event_ts, seq)`` order."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clauses = ["tenant_id = ?"]
        params: list[Any] = [tenant_id]
        if start_ts is not None:
            clauses.append("event_ts >= ?")
            params.append(_finite_ts(start_ts, "start_ts"))
        if end_ts is not None:
            clauses.append("event_ts <= ?")
            params.append(_finite_ts(end_ts, "end_ts"))
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        params.append(int(limit))
        sql = (
            "SELECT * FROM events WHERE "  # nosec B608 - clauses are fixed internal fragments
            + " AND ".join(clauses)
            + " ORDER BY event_ts ASC, seq ASC LIMIT ?"
        )
        with self._lock:
            self._check_open()
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_event(row) for row in rows]

    def replay(
        self,
        tenant_id: str,
        consumer_name: str,
        *,
        limit: int = 100,
        reset: bool = False,
    ) -> list[dict[str, Any]]:
        """Replay the next deterministic event page and advance a durable cursor."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        _required_str(consumer_name, "consumer_name")
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                if reset:
                    conn.execute(
                        "DELETE FROM replay_cursors WHERE tenant_id = ? AND consumer_name = ?",
                        (tenant_id, consumer_name),
                    )
                cursor = conn.execute(
                    "SELECT last_event_ts, last_seq FROM replay_cursors "
                    "WHERE tenant_id = ? AND consumer_name = ?",
                    (tenant_id, consumer_name),
                ).fetchone()
                if cursor is None:
                    rows = conn.execute(
                        "SELECT * FROM events WHERE tenant_id = ? "
                        "ORDER BY event_ts ASC, seq ASC LIMIT ?",
                        (tenant_id, int(limit)),
                    ).fetchall()
                else:
                    last_ts = float(cursor["last_event_ts"])
                    last_seq = int(cursor["last_seq"])
                    rows = conn.execute(
                        "SELECT * FROM events WHERE tenant_id = ? AND "
                        "(event_ts > ? OR (event_ts = ? AND seq > ?)) "
                        "ORDER BY event_ts ASC, seq ASC LIMIT ?",
                        (tenant_id, last_ts, last_ts, last_seq, int(limit)),
                    ).fetchall()
                if rows:
                    final = rows[-1]
                    conn.execute(
                        "INSERT INTO replay_cursors (tenant_id, consumer_name, "
                        "last_event_ts, last_seq, updated_at) VALUES (?, ?, ?, ?, ?) "
                        "ON CONFLICT(tenant_id, consumer_name) DO UPDATE SET "
                        "last_event_ts = excluded.last_event_ts, "
                        "last_seq = excluded.last_seq, updated_at = excluded.updated_at",
                        (
                            tenant_id,
                            consumer_name,
                            float(final["event_ts"]),
                            int(final["seq"]),
                            time.time(),
                        ),
                    )
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot replay events: {exc}") from exc
        return [_row_to_event(row) for row in rows]

    def dead_letters(
        self, tenant_id: str, *, limit: int = 100, include_replayed: bool = False
    ) -> list[dict[str, Any]]:
        """List durable dead-letter entries for one tenant."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clause = "tenant_id = ?"
        if not include_replayed:
            clause += " AND replayed_at IS NULL"
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                f"SELECT * FROM dead_letters WHERE {clause} ORDER BY id ASC LIMIT ?",  # nosec B608 - fixed clause fragments
                (tenant_id, int(limit)),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "tenant_id": row["tenant_id"],
                "event_id": row["event_id"],
                "reason": row["reason"],
                "raw_json": row["raw_json"],
                "failed_at": float(row["failed_at"]),
                "replayed_at": (
                    float(row["replayed_at"]) if row["replayed_at"] is not None else None
                ),
            }
            for row in rows
        ]

    def replay_dead_letters(self, tenant_id: str, *, limit: int | None = None) -> dict[str, Any]:
        """Retry dead-letter entries; valid entries move to the event log."""
        effective_limit = min(100, self.max_batch_size) if limit is None else int(limit)
        if effective_limit < 1 or effective_limit > self.max_batch_size:
            raise ValueError("limit must be in [1, max_batch_size]")
        limit = effective_limit
        entries = self.dead_letters(tenant_id, limit=limit)
        replayed = 0
        failed: list[dict[str, str]] = []
        now = time.time()
        for entry in entries:
            raw = _json_loads(entry["raw_json"], None)
            if not isinstance(raw, Mapping):
                failed.append({"id": str(entry["id"]), "reason": "raw payload is not an object"})
                continue
            try:
                # Tenant declaration mismatch was already rejected before DLQ insertion.
                _prepare_event(
                    raw,
                    tenant_id,
                    allowed_event_types=self.allowed_event_types,
                    registry=self.registry,
                    schema_name=self.schema_name,
                    default_schema_version=self.default_schema_version,
                    ingested_at=now,
                )
            except SchemaValidationError as exc:
                failed.append({"id": str(entry["id"]), "reason": str(exc)})
                continue
            try:
                result = self.append_events(tenant_id, [dict(raw)])
            except (IngestionError, BackpressureError) as exc:
                failed.append({"id": str(entry["id"]), "reason": str(exc)})
                continue
            if result["accepted"] + result["duplicates"] > 0 and result["dead_lettered"] == 0:
                with self._lock:
                    self._check_open()
                    try:
                        self._conn.execute(
                            "UPDATE dead_letters SET replayed_at = ? WHERE id = ? AND tenant_id = ?",
                            (now, entry["id"], tenant_id),
                        )
                    except sqlite3.Error as exc:
                        raise IngestionError(f"Cannot mark dead letter replayed: {exc}") from exc
                replayed += 1
            else:
                reason = (
                    result["dead_letters"][0]["reason"]
                    if result["dead_letters"]
                    else "still invalid"
                )
                failed.append({"id": str(entry["id"]), "reason": reason})
        return {"replayed": replayed, "failed": failed}

    def watermark(self, tenant_id: str) -> float | None:
        """Return the tenant event-time watermark, or ``None`` if empty."""
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT watermark_ts FROM event_watermarks WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        return float(row["watermark_ts"]) if row is not None else None

    def status(self, tenant_id: str) -> dict[str, Any]:
        """Return queue depth, counters, watermarks and replay cursor positions."""
        with self._lock:
            self._check_open()
            conn = self._conn
            count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM events WHERE tenant_id = ?", (tenant_id,)
                ).fetchone()[0]
            )
            dlq_open = int(
                conn.execute(
                    "SELECT COUNT(*) FROM dead_letters WHERE tenant_id = ? AND replayed_at IS NULL",
                    (tenant_id,),
                ).fetchone()[0]
            )
            metric = conn.execute(
                "SELECT accepted, duplicates, dead_lettered, late FROM event_metrics "
                "WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            wm = conn.execute(
                "SELECT watermark_ts, max_ingested_at FROM event_watermarks WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            cursors = conn.execute(
                "SELECT consumer_name, last_event_ts, last_seq, updated_at "
                "FROM replay_cursors WHERE tenant_id = ? ORDER BY consumer_name",
                (tenant_id,),
            ).fetchall()
        now = time.time()
        return {
            "tenant_id": tenant_id,
            "event_count": count,
            "queue_depth": count,
            "backlog": count,
            "max_rows": self.max_rows,
            "dead_letters_open": dlq_open,
            "accepted_total": int(metric["accepted"]) if metric is not None else 0,
            "duplicates_total": int(metric["duplicates"]) if metric is not None else 0,
            "dead_lettered_total": int(metric["dead_lettered"]) if metric is not None else 0,
            "late_total": int(metric["late"]) if metric is not None else 0,
            "watermark_ts": float(wm["watermark_ts"]) if wm is not None else None,
            "max_ingested_at": float(wm["max_ingested_at"]) if wm is not None else None,
            "watermark_lag_s": (
                max(0.0, now - float(wm["max_ingested_at"])) if wm is not None else None
            ),
            "cursors": [
                {
                    "consumer_name": row["consumer_name"],
                    "last_event_ts": (
                        float(row["last_event_ts"]) if row["last_event_ts"] is not None else None
                    ),
                    "last_seq": (int(row["last_seq"]) if row["last_seq"] is not None else None),
                    "updated_at": float(row["updated_at"]),
                }
                for row in cursors
            ],
        }

    def prune(self, tenant_id: str, *, before_ts: float) -> dict[str, int]:
        """Delete events and dead letters older than ``before_ts`` for one tenant."""
        cutoff = _finite_ts(before_ts, "before_ts")
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                events_deleted = conn.execute(
                    "DELETE FROM events WHERE tenant_id = ? AND event_ts < ?",
                    (tenant_id, cutoff),
                ).rowcount
                dlq_deleted = conn.execute(
                    "DELETE FROM dead_letters WHERE tenant_id = ? AND failed_at < ?",
                    (tenant_id, cutoff),
                ).rowcount
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot prune event log: {exc}") from exc
        return {"events_deleted": int(events_deleted), "dead_letters_deleted": int(dlq_deleted)}

    def integrity_check(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Verify SQLite integrity and stored event/dead-letter content hashes."""
        errors: list[str] = []
        with self._lock:
            self._check_open()
            sqlite_check = self._conn.execute("PRAGMA integrity_check").fetchone()[0]
            if str(sqlite_check).lower() != "ok":
                errors.append(f"sqlite integrity: {sqlite_check}")
            columns = ", ".join(_EVENT_IDENTITY_FIELDS)
            if tenant_id is None:
                rows = self._conn.execute(
                    f"SELECT seq, {columns}, ts_client_supplied, payload_sha256 "  # nosec B608 - fixed column list
                    "FROM events ORDER BY seq"
                ).fetchall()
                dlq_rows = self._conn.execute(
                    "SELECT id, raw_json FROM dead_letters ORDER BY id"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT seq, {columns}, ts_client_supplied, payload_sha256 "  # nosec B608 - fixed column list
                    "FROM events WHERE tenant_id = ? ORDER BY seq",
                    (tenant_id,),
                ).fetchall()
                dlq_rows = self._conn.execute(
                    "SELECT id, raw_json FROM dead_letters WHERE tenant_id = ? ORDER BY id",
                    (tenant_id,),
                ).fetchall()
        for row in rows:
            identity = {field: row[field] for field in _EVENT_IDENTITY_FIELDS}
            identity["ts_client_supplied"] = row["ts_client_supplied"]
            actual = _event_record_digest(identity)
            if actual != row["payload_sha256"]:
                errors.append(f"event seq {row['seq']} payload hash mismatch")
        for row in dlq_rows:
            if _json_loads(row["raw_json"], None) is None:
                errors.append(f"dead letter {row['id']} raw JSON is invalid")
        return {
            "valid": not errors,
            "checked": len(rows),
            "dead_letters_checked": len(dlq_rows),
            "sqlite_integrity": str(sqlite_check),
            "errors": errors,
        }


# ---------------------------------------------------------------------------
# Durable decision and outcome log
# ---------------------------------------------------------------------------

_OUTCOME_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS decisions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    request_id TEXT,
    user_id TEXT,
    session_id TEXT,
    decision_ts REAL NOT NULL,
    policy_id TEXT,
    policy_version TEXT,
    model_version TEXT,
    selected_items_json TEXT NOT NULL,
    propensities_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    response_json TEXT,
    ingested_at REAL NOT NULL,
    UNIQUE(tenant_id, decision_id)
);
CREATE INDEX IF NOT EXISTS idx_decisions_tenant_user ON decisions(tenant_id, user_id, decision_ts);
CREATE TABLE IF NOT EXISTS outcomes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    outcome_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    decision_id TEXT,
    request_id TEXT,
    user_id TEXT,
    session_id TEXT,
    item_id TEXT,
    outcome_type TEXT NOT NULL,
    value REAL NOT NULL,
    event_ts REAL NOT NULL,
    received_at REAL NOT NULL,
    metadata_json TEXT NOT NULL,
    raw_sha256 TEXT NOT NULL,
    ts_client_supplied INTEGER NOT NULL DEFAULT 1,
    UNIQUE(tenant_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_outcomes_tenant_user ON outcomes(tenant_id, user_id, event_ts);
CREATE TABLE IF NOT EXISTS outcome_dead_letters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    outcome_id TEXT,
    reason TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    failed_at REAL NOT NULL,
    replayed_at REAL
);
CREATE TABLE IF NOT EXISTS outcome_metrics (
    tenant_id TEXT PRIMARY KEY,
    decisions_accepted INTEGER NOT NULL DEFAULT 0,
    decisions_duplicates INTEGER NOT NULL DEFAULT 0,
    decisions_dead_lettered INTEGER NOT NULL DEFAULT 0,
    outcomes_accepted INTEGER NOT NULL DEFAULT 0,
    outcomes_duplicates INTEGER NOT NULL DEFAULT 0,
    outcomes_dead_lettered INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
"""


class DurableDecisionOutcomeLog:
    """SQLite-backed decision and feedback outcome ledger with time-window attribution."""

    def __init__(self, path: str, *, max_batch_size: int = 1000) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.path = _resolve_db_path(path)
        self.max_batch_size = int(max_batch_size)
        self._lock = threading.RLock()
        self._conn = _open_connection(self.path, _OUTCOME_SCHEMA_SQL)
        self._ensure_schema()
        self._closed = False

    def _ensure_schema(self) -> None:
        """Add additive columns to databases created by earlier local builds."""
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(decisions)").fetchall()
        }
        if "response_json" not in columns:
            self._conn.execute("ALTER TABLE decisions ADD COLUMN response_json TEXT")
        outcome_columns = {
            str(row["name"]) for row in self._conn.execute("PRAGMA table_info(outcomes)").fetchall()
        }
        if "ts_client_supplied" not in outcome_columns:
            self._conn.execute(
                "ALTER TABLE outcomes ADD COLUMN ts_client_supplied INTEGER NOT NULL DEFAULT 1"
            )

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            if not self._closed:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.close()
                self._closed = True

    def __enter__(self) -> DurableDecisionOutcomeLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise IngestionError("DurableDecisionOutcomeLog is closed")

    def record_decisions(
        self, tenant_id: str, decisions: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Record recommendation decisions idempotently by ``(tenant, decision_id)``."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        batch = list(decisions)
        if len(batch) > self.max_batch_size:
            raise BackpressureError(
                f"batch size {len(batch)} exceeds max_batch_size {self.max_batch_size}"
            )
        for raw in batch:
            if isinstance(raw, Mapping):
                _check_tenant_mismatch(raw, tenant_id)
        now = time.time()
        accepted_ids: list[str] = []
        duplicates: list[str] = []
        conflict_ids: list[str] = []
        dead: list[dict[str, str]] = []
        if not batch:
            return {
                "accepted": 0,
                "duplicates": 0,
                "conflicts": 0,
                "dead_lettered": 0,
                "accepted_decision_ids": [],
                "duplicate_decision_ids": [],
                "conflict_decision_ids": [],
                "dead_letters": [],
            }
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                seen: dict[str, str] = {}
                for raw in batch:
                    raw_json = _json_or_repr(raw)
                    try:
                        prepared = self._prepare_decision(raw, tenant_id, now)
                    except SchemaValidationError as exc:
                        conn.execute(
                            "INSERT INTO outcome_dead_letters (tenant_id, outcome_id, reason, "
                            "raw_json, failed_at) VALUES (?, ?, ?, ?, ?)",
                            (
                                tenant_id,
                                str(raw.get("decision_id"))
                                if isinstance(raw, Mapping) and raw.get("decision_id") is not None
                                else None,
                                str(exc),
                                raw_json,
                                now,
                            ),
                        )
                        dead.append(
                            {
                                "decision_id": (
                                    str(raw.get("decision_id") or "")
                                    if isinstance(raw, Mapping)
                                    else ""
                                ),
                                "reason": str(exc),
                            }
                        )
                        continue
                    did = prepared["decision_id"]
                    digest = _record_digest(prepared, _DECISION_IDENTITY_FIELDS)
                    existing = conn.execute(
                        "SELECT request_id, user_id, session_id, policy_id, "
                        "policy_version, model_version, selected_items_json, "
                        "propensities_json, metadata_json FROM decisions "
                        "WHERE tenant_id = ? AND decision_id = ?",
                        (tenant_id, did),
                    ).fetchone()
                    if did in seen or existing is not None:
                        stored_digest = (
                            seen[did]
                            if did in seen
                            else _record_digest(dict(existing), _DECISION_IDENTITY_FIELDS)
                        )
                        if stored_digest == digest:
                            duplicates.append(did)
                        else:
                            reason = (
                                "decision_id conflict: payload differs from the stored or "
                                "earlier decision"
                            )
                            conn.execute(
                                "INSERT INTO outcome_dead_letters (tenant_id, outcome_id, reason, "
                                "raw_json, failed_at) VALUES (?, ?, ?, ?, ?)",
                                (tenant_id, did, reason, raw_json, now),
                            )
                            dead.append({"decision_id": did, "reason": reason})
                            conflict_ids.append(did)
                        continue
                    seen[did] = digest
                    conn.execute(
                        "INSERT INTO decisions (tenant_id, decision_id, request_id, user_id, "
                        "session_id, decision_ts, policy_id, policy_version, model_version, "
                        "selected_items_json, propensities_json, metadata_json, response_json, "
                        "ingested_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            tenant_id,
                            did,
                            prepared["request_id"],
                            prepared["user_id"],
                            prepared["session_id"],
                            prepared["decision_ts"],
                            prepared["policy_id"],
                            prepared["policy_version"],
                            prepared["model_version"],
                            prepared["selected_items_json"],
                            prepared["propensities_json"],
                            prepared["metadata_json"],
                            None,
                            now,
                        ),
                    )
                    accepted_ids.append(did)
                self._update_metrics(
                    conn,
                    tenant_id,
                    decisions_accepted=len(accepted_ids),
                    decisions_duplicates=len(duplicates),
                    decisions_dead_letters=len(dead),
                    now=now,
                )
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot record decisions: {exc}") from exc
        return {
            "accepted": len(accepted_ids),
            "duplicates": len(duplicates),
            "conflicts": len(conflict_ids),
            "dead_lettered": len(dead),
            "accepted_decision_ids": accepted_ids,
            "duplicate_decision_ids": duplicates,
            "conflict_decision_ids": conflict_ids,
            "dead_letters": dead,
        }

    @staticmethod
    def _prepare_decision(raw: Any, tenant_id: str, now: float) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise SchemaValidationError("decision must be a JSON object")
        _check_tenant_mismatch(raw, tenant_id)
        decision_id = _required_str(raw.get("decision_id"), "decision_id")
        selected_raw = raw.get("selected_items", raw.get("selected_item_ids", []))
        if not isinstance(selected_raw, Sequence) or isinstance(selected_raw, (str, bytes)):
            raise SchemaValidationError("selected_items must be a list")
        selected: list[Any] = []
        for value in selected_raw:
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                raise SchemaValidationError("selected_items values must be int or string")
            selected.append(value)
        props_raw = raw.get("propensities", [])
        if isinstance(props_raw, Mapping):
            propensities: Any = {
                str(k): _finite_ts(v, "propensities value") for k, v in props_raw.items()
            }
        elif isinstance(props_raw, Sequence) and not isinstance(props_raw, (str, bytes)):
            propensities = [_finite_ts(v, "propensities value") for v in props_raw]
            if propensities and len(propensities) != len(selected):
                raise SchemaValidationError("propensities length must match selected_items length")
        else:
            raise SchemaValidationError("propensities must be a list or object")
        decision_ts_raw = raw.get("decision_ts")
        decision_ts = now if decision_ts_raw is None else _finite_ts(decision_ts_raw, "decision_ts")
        metadata = raw.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise SchemaValidationError("metadata must be a JSON object")
        try:
            selected_json = _canonical_json(selected)
            propensities_json = _canonical_json(propensities)
            metadata_json = _canonical_json(dict(metadata))
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError(f"decision must be finite JSON: {exc}") from exc
        return {
            "decision_id": decision_id,
            "request_id": _optional_str(raw.get("request_id"), "request_id"),
            "user_id": _optional_str(raw.get("user_id"), "user_id"),
            "session_id": _optional_str(raw.get("session_id"), "session_id"),
            "decision_ts": decision_ts,
            "policy_id": _optional_str(raw.get("policy_id"), "policy_id"),
            "policy_version": _optional_str(raw.get("policy_version"), "policy_version"),
            "model_version": _optional_str(raw.get("model_version"), "model_version"),
            "selected_items_json": selected_json,
            "propensities_json": propensities_json,
            "metadata_json": metadata_json,
        }

    def record_outcomes(
        self, tenant_id: str, outcomes: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Record feedback outcomes idempotently and route malformed rows to the DLQ."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        batch = list(outcomes)
        if len(batch) > self.max_batch_size:
            raise BackpressureError(
                f"batch size {len(batch)} exceeds max_batch_size {self.max_batch_size}"
            )
        for raw in batch:
            if isinstance(raw, Mapping):
                _check_tenant_mismatch(raw, tenant_id)
        now = time.time()
        accepted_ids: list[str] = []
        duplicates: list[str] = []
        conflict_keys: list[str] = []
        dead: list[dict[str, str]] = []
        if not batch:
            return {
                "accepted": 0,
                "duplicates": 0,
                "conflicts": 0,
                "dead_lettered": 0,
                "accepted_outcome_ids": [],
                "duplicate_keys": [],
                "conflict_keys": [],
                "dead_letters": [],
            }
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                seen: dict[str, str] = {}
                for raw in batch:
                    raw_json = _json_or_repr(raw)
                    try:
                        prepared = self._prepare_outcome(raw, tenant_id, now)
                    except SchemaValidationError as exc:
                        conn.execute(
                            "INSERT INTO outcome_dead_letters (tenant_id, outcome_id, reason, "
                            "raw_json, failed_at) VALUES (?, ?, ?, ?, ?)",
                            (
                                tenant_id,
                                str(raw.get("outcome_id"))
                                if isinstance(raw, Mapping) and raw.get("outcome_id") is not None
                                else None,
                                str(exc),
                                raw_json,
                                now,
                            ),
                        )
                        dead.append(
                            {
                                "outcome_id": (
                                    str(
                                        (raw.get("outcome_id") or raw.get("idempotency_key"))
                                        if isinstance(raw, Mapping)
                                        else ""
                                    )
                                    or ""
                                ),
                                "reason": str(exc),
                            }
                        )
                        continue
                    key = prepared["idempotency_key"]
                    digest = prepared["raw_sha256"]
                    existing = conn.execute(
                        "SELECT raw_sha256 FROM outcomes WHERE tenant_id = ? "
                        "AND idempotency_key = ?",
                        (tenant_id, key),
                    ).fetchone()
                    if key in seen or existing is not None:
                        stored_digest = seen[key] if key in seen else str(existing["raw_sha256"])
                        if stored_digest == digest:
                            duplicates.append(key)
                        else:
                            reason = (
                                "idempotency key conflict: payload differs from the stored or "
                                "earlier outcome"
                            )
                            conn.execute(
                                "INSERT INTO outcome_dead_letters (tenant_id, outcome_id, reason, "
                                "raw_json, failed_at) VALUES (?, ?, ?, ?, ?)",
                                (tenant_id, prepared["outcome_id"], reason, raw_json, now),
                            )
                            dead.append({"outcome_id": prepared["outcome_id"], "reason": reason})
                            conflict_keys.append(key)
                        continue
                    seen[key] = digest
                    conn.execute(
                        "INSERT INTO outcomes (tenant_id, outcome_id, idempotency_key, "
                        "decision_id, request_id, user_id, session_id, item_id, outcome_type, "
                        "value, event_ts, received_at, metadata_json, raw_sha256, "
                        "ts_client_supplied) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            tenant_id,
                            prepared["outcome_id"],
                            prepared["idempotency_key"],
                            prepared["decision_id"],
                            prepared["request_id"],
                            prepared["user_id"],
                            prepared["session_id"],
                            prepared["item_id"],
                            prepared["outcome_type"],
                            prepared["value"],
                            prepared["event_ts"],
                            now,
                            prepared["metadata_json"],
                            prepared["raw_sha256"],
                            prepared["ts_client_supplied"],
                        ),
                    )
                    accepted_ids.append(prepared["outcome_id"])
                self._update_metrics(
                    conn,
                    tenant_id,
                    outcomes_accepted=len(accepted_ids),
                    outcomes_duplicates=len(duplicates),
                    outcomes_dead_letters=len(dead),
                    now=now,
                )
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot record outcomes: {exc}") from exc
        return {
            "accepted": len(accepted_ids),
            "duplicates": len(duplicates),
            "conflicts": len(conflict_keys),
            "dead_lettered": len(dead),
            "accepted_outcome_ids": accepted_ids,
            "duplicate_keys": duplicates,
            "conflict_keys": conflict_keys,
            "dead_letters": dead,
        }

    @staticmethod
    def _prepare_outcome(raw: Any, tenant_id: str, now: float) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise SchemaValidationError("outcome must be a JSON object")
        _check_tenant_mismatch(raw, tenant_id)
        outcome_raw = raw.get("outcome_id")
        idem_raw = raw.get("idempotency_key")
        if outcome_raw is None and idem_raw is None:
            raise SchemaValidationError("outcome_id or idempotency_key is required")
        outcome_id = _required_str(
            outcome_raw if outcome_raw is not None else idem_raw, "outcome_id"
        )
        idempotency_key = _required_str(
            idem_raw if idem_raw is not None else outcome_id, "idempotency_key"
        )
        outcome_type = _required_str(raw.get("outcome_type"), "outcome_type", max_len=64)
        if outcome_type not in OUTCOME_TYPES:
            raise SchemaValidationError(f"Unsupported outcome_type {outcome_type!r}")
        value_raw = raw.get("value", raw.get("reward", 1.0))
        value = _finite_ts(value_raw, "value")
        event_ts = _finite_ts(raw.get("event_ts"), "event_ts")
        ts_supplied_raw = raw.get("_ts_client_supplied", True)
        if not isinstance(ts_supplied_raw, bool):
            raise SchemaValidationError("_ts_client_supplied must be a boolean")
        metadata = raw.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise SchemaValidationError("metadata must be a JSON object")
        try:
            metadata_json = _canonical_json(dict(metadata))
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError(f"metadata must be finite JSON: {exc}") from exc
        decision_id = _optional_str(raw.get("decision_id"), "decision_id")
        item_id = _item_id_text(raw.get("item_id"))
        prepared = {
            "outcome_id": outcome_id,
            "idempotency_key": idempotency_key,
            "decision_id": decision_id,
            "request_id": _optional_str(raw.get("request_id"), "request_id"),
            "user_id": _optional_str(raw.get("user_id"), "user_id"),
            "session_id": _optional_str(raw.get("session_id"), "session_id"),
            "item_id": item_id,
            "outcome_type": outcome_type,
            "value": value,
            "event_ts": event_ts,
            "metadata_json": metadata_json,
            "ts_client_supplied": 1 if ts_supplied_raw else 0,
        }
        prepared["raw_sha256"] = _outcome_record_digest(prepared)
        return prepared

    def _update_metrics(
        self,
        conn: sqlite3.Connection,
        tenant_id: str,
        *,
        decisions_accepted: int = 0,
        decisions_duplicates: int = 0,
        decisions_dead_letters: int = 0,
        outcomes_accepted: int = 0,
        outcomes_duplicates: int = 0,
        outcomes_dead_letters: int = 0,
        now: float,
    ) -> None:
        conn.execute(
            "INSERT INTO outcome_metrics (tenant_id, decisions_accepted, "
            "decisions_duplicates, decisions_dead_lettered, outcomes_accepted, "
            "outcomes_duplicates, outcomes_dead_lettered, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(tenant_id) DO UPDATE SET "
            "decisions_accepted = outcome_metrics.decisions_accepted + excluded.decisions_accepted, "
            "decisions_duplicates = outcome_metrics.decisions_duplicates + "
            "excluded.decisions_duplicates, "
            "decisions_dead_lettered = outcome_metrics.decisions_dead_lettered + "
            "excluded.decisions_dead_lettered, "
            "outcomes_accepted = outcome_metrics.outcomes_accepted + excluded.outcomes_accepted, "
            "outcomes_duplicates = outcome_metrics.outcomes_duplicates + "
            "excluded.outcomes_duplicates, "
            "outcomes_dead_lettered = outcome_metrics.outcomes_dead_lettered + "
            "excluded.outcomes_dead_lettered, "
            "updated_at = excluded.updated_at",
            (
                tenant_id,
                decisions_accepted,
                decisions_duplicates,
                decisions_dead_letters,
                outcomes_accepted,
                outcomes_duplicates,
                outcomes_dead_letters,
                now,
            ),
        )

    @staticmethod
    def _row_to_decision(row: sqlite3.Row) -> dict[str, Any]:
        response_raw = row["response_json"]
        return {
            "seq": int(row["seq"]),
            "tenant_id": row["tenant_id"],
            "decision_id": row["decision_id"],
            "request_id": row["request_id"],
            "user_id": row["user_id"],
            "session_id": row["session_id"],
            "decision_ts": float(row["decision_ts"]),
            "policy_id": row["policy_id"],
            "policy_version": row["policy_version"],
            "model_version": row["model_version"],
            "selected_items": _json_loads(row["selected_items_json"], []),
            "propensities": _json_loads(row["propensities_json"], []),
            "metadata": _json_loads(row["metadata_json"], {}),
            "response": _json_loads(response_raw, None) if response_raw is not None else None,
            "ingested_at": float(row["ingested_at"]),
        }

    def get_decision(self, tenant_id: str, decision_id: str) -> dict[str, Any] | None:
        """Return one stored decision (with replay response if finalized) or None."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        _required_str(decision_id, "decision_id")
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT * FROM decisions WHERE tenant_id = ? AND decision_id = ?",
                (tenant_id, decision_id),
            ).fetchone()
        return self._row_to_decision(row) if row is not None else None

    def set_decision_response(
        self, tenant_id: str, decision_id: str, response: Mapping[str, Any]
    ) -> bool:
        """Persist the replayable API response for an already-recorded decision."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        _required_str(decision_id, "decision_id")
        try:
            response_json = _canonical_json(dict(response))
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError(f"decision response must be finite JSON: {exc}") from exc
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                updated = conn.execute(
                    "UPDATE decisions SET response_json = ? "
                    "WHERE tenant_id = ? AND decision_id = ?",
                    (response_json, tenant_id, decision_id),
                ).rowcount
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot persist decision response: {exc}") from exc
        return bool(updated)

    @staticmethod
    def _row_to_outcome(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "seq": int(row["seq"]),
            "tenant_id": row["tenant_id"],
            "outcome_id": row["outcome_id"],
            "idempotency_key": row["idempotency_key"],
            "decision_id": row["decision_id"],
            "request_id": row["request_id"],
            "user_id": row["user_id"],
            "session_id": row["session_id"],
            "item_id": row["item_id"],
            "outcome_type": row["outcome_type"],
            "value": float(row["value"]),
            "event_ts": float(row["event_ts"]),
            "received_at": float(row["received_at"]),
            "metadata": _json_loads(row["metadata_json"], {}),
        }

    def list_decisions(
        self, tenant_id: str, *, user_id: str | None = None, limit: int = 1000
    ) -> list[dict[str, Any]]:
        """List decisions for one tenant, oldest first."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clause = "tenant_id = ?"
        params: list[Any] = [tenant_id]
        if user_id is not None:
            clause += " AND user_id = ?"
            params.append(user_id)
        params.append(int(limit))
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                f"SELECT * FROM decisions WHERE {clause} ORDER BY decision_ts ASC, seq ASC LIMIT ?",  # nosec B608 - fixed clause fragments
                params,
            ).fetchall()
        return [self._row_to_decision(row) for row in rows]

    def list_outcomes(
        self,
        tenant_id: str,
        *,
        user_id: str | None = None,
        decision_id: str | None = None,
        outcome_type: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """List feedback outcomes for one tenant, oldest first."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clause = "tenant_id = ?"
        params: list[Any] = [tenant_id]
        if user_id is not None:
            clause += " AND user_id = ?"
            params.append(user_id)
        if decision_id is not None:
            clause += " AND decision_id = ?"
            params.append(decision_id)
        if outcome_type is not None:
            clause += " AND outcome_type = ?"
            params.append(outcome_type)
        params.append(int(limit))
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                f"SELECT * FROM outcomes WHERE {clause} ORDER BY event_ts ASC, seq ASC LIMIT ?",  # nosec B608 - fixed clause fragments
                params,
            ).fetchall()
        return [self._row_to_outcome(row) for row in rows]

    def attribute_outcomes(
        self,
        tenant_id: str,
        *,
        attribution_window_s: float = 86_400.0,
        decision_id: str | None = None,
        outcome_types: Sequence[str] | None = None,
        max_scan_rows: int = 5000,
    ) -> dict[str, Any]:
        """Join outcomes to decisions by event time within an attribution window.

        The scan is bounded and fails explicitly instead of silently truncating existing
        decisions or outcomes when a tenant exceeds ``max_scan_rows``.
        """
        window = _finite_ts(attribution_window_s, "attribution_window_s")
        if window < 0:
            raise ValueError("attribution_window_s must be >= 0")
        if isinstance(max_scan_rows, bool) or not isinstance(max_scan_rows, int):
            raise ValueError("max_scan_rows must be an integer")
        if max_scan_rows < 1 or max_scan_rows > 100_000:
            raise ValueError("max_scan_rows must be in [1, 100000]")
        with self._lock:
            self._check_open()
            total_decisions = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM decisions WHERE tenant_id = ?", (tenant_id,)
                ).fetchone()[0]
            )
            total_outcomes = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM outcomes WHERE tenant_id = ?", (tenant_id,)
                ).fetchone()[0]
            )
        if total_decisions > max_scan_rows or total_outcomes > max_scan_rows:
            raise ValueError(
                "attribution scan exceeds max_scan_rows="
                f"{max_scan_rows} (decisions={total_decisions}, outcomes={total_outcomes}); "
                "narrow the query or export the ledger"
            )
        decisions = self.list_decisions(tenant_id, limit=max_scan_rows)
        outcomes = self.list_outcomes(tenant_id, limit=max_scan_rows)
        allowed = set(outcome_types) if outcome_types is not None else None
        decisions_by_id: dict[str, dict[str, Any]] = {str(d["decision_id"]): d for d in decisions}
        decisions_by_user: dict[str, list[dict[str, Any]]] = {}
        for decision in decisions:
            uid = decision.get("user_id")
            if uid:
                decisions_by_user.setdefault(str(uid), []).append(decision)
        attributed: list[dict[str, Any]] = []
        by_type: dict[str, dict[str, float]] = {}
        for outcome in outcomes:
            if allowed is not None and outcome["outcome_type"] not in allowed:
                continue
            matched: dict[str, Any] | None = None
            out_item = outcome.get("item_id")
            explicit_id = outcome.get("decision_id")
            candidates: list[dict[str, Any]] = []
            if explicit_id is not None:
                explicit_decision = decisions_by_id.get(str(explicit_id))
                if explicit_decision is not None:
                    candidates = [explicit_decision]
            elif outcome.get("user_id"):
                candidates = list(reversed(decisions_by_user.get(str(outcome["user_id"]), [])))
            elif outcome.get("session_id"):
                candidates = [
                    d for d in reversed(decisions) if d.get("session_id") == outcome["session_id"]
                ]
            for decision in candidates:
                dts = float(decision["decision_ts"])
                ets = float(outcome["event_ts"])
                if dts <= ets <= dts + window:
                    selected = [str(x) for x in decision.get("selected_items", [])]
                    if out_item is not None and str(out_item) not in selected:
                        continue
                    matched = decision
                    break
            if decision_id is not None and (
                matched is None or matched["decision_id"] != decision_id
            ):
                continue
            entry = {
                "outcome": outcome,
                "decision_id": matched["decision_id"] if matched else None,
                "decision_ts": matched["decision_ts"] if matched else None,
                "policy_id": matched.get("policy_id") if matched else None,
                "model_version": matched.get("model_version") if matched else None,
                "attributed": matched is not None,
                "attribution_window_s": window,
            }
            attributed.append(entry)
            bucket = by_type.setdefault(
                outcome["outcome_type"], {"count": 0.0, "value": 0.0, "attributed": 0.0}
            )
            bucket["count"] += 1.0
            bucket["value"] += float(outcome["value"])
            if matched is not None:
                bucket["attributed"] += 1.0
        attributed_count = sum(1 for row in attributed if row["attributed"])
        value_by_type = {k: v["value"] for k, v in by_type.items()}
        return {
            "tenant_id": tenant_id,
            "attribution_window_s": window,
            "truncated": False,
            "scan": {
                "max_scan_rows": max_scan_rows,
                "scanned_decisions": len(decisions),
                "scanned_outcomes": len(outcomes),
                "total_decisions": total_decisions,
                "total_outcomes": total_outcomes,
            },
            "outcomes": attributed,
            "summary": {
                "total": len(attributed),
                "attributed": attributed_count,
                "unattributed": len(attributed) - attributed_count,
                "attribution_rate": (attributed_count / len(attributed) if attributed else 0.0),
                "by_type": by_type,
                "value_by_type": value_by_type,
                "total_value": float(sum(value_by_type.values())),
            },
        }

    def dead_letters(
        self, tenant_id: str, *, limit: int = 100, include_replayed: bool = False
    ) -> list[dict[str, Any]]:
        """List durable decision/outcome dead-letter entries for one tenant."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clause = "tenant_id = ?"
        if not include_replayed:
            clause += " AND replayed_at IS NULL"
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                f"SELECT * FROM outcome_dead_letters WHERE {clause} ORDER BY id ASC LIMIT ?",  # nosec B608 - fixed clause fragments
                (tenant_id, int(limit)),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "tenant_id": row["tenant_id"],
                "outcome_id": row["outcome_id"],
                "reason": row["reason"],
                "raw_json": row["raw_json"],
                "failed_at": float(row["failed_at"]),
                "replayed_at": (
                    float(row["replayed_at"]) if row["replayed_at"] is not None else None
                ),
            }
            for row in rows
        ]

    def replay_dead_letters(self, tenant_id: str, *, limit: int | None = None) -> dict[str, Any]:
        """Replay validated open decision/outcome dead letters without duplicating conflicts.

        A dead letter caused by a terminal idempotency conflict or an invalid payload is
        reported as failed and left open; it does not create another dead-letter row.
        The pre-check, record attempt and replay marker run under the re-entrant store
        lock so concurrent threads in this process cannot insert a duplicate dead letter.
        """
        effective_limit = min(100, self.max_batch_size) if limit is None else int(limit)
        if effective_limit < 1 or effective_limit > self.max_batch_size:
            raise ValueError("limit must be in [1, max_batch_size]")
        entries = self.dead_letters(tenant_id, limit=effective_limit)
        replayed = 0
        failed: list[dict[str, str]] = []
        now = time.time()
        for entry in entries:
            raw = _json_loads(entry["raw_json"], None)
            if not isinstance(raw, Mapping):
                failed.append({"id": str(entry["id"]), "reason": "raw payload is not an object"})
                continue
            is_outcome = (
                "outcome_type" in raw
                or "outcome_id" in raw
                or ("idempotency_key" in raw and "decision_id" not in raw)
            )
            with self._lock:
                self._check_open()
                try:
                    if is_outcome:
                        prepared = self._prepare_outcome(raw, tenant_id, now)
                        conflict_reason = (
                            "idempotency key conflict: payload differs from the stored or "
                            "earlier outcome"
                        )
                        existing = self._conn.execute(
                            "SELECT raw_sha256 FROM outcomes WHERE tenant_id = ? "
                            "AND idempotency_key = ?",
                            (tenant_id, prepared["idempotency_key"]),
                        ).fetchone()
                        if existing is not None and str(existing["raw_sha256"]) != str(
                            prepared["raw_sha256"]
                        ):
                            failed.append({"id": str(entry["id"]), "reason": conflict_reason})
                            continue
                    else:
                        prepared = self._prepare_decision(raw, tenant_id, now)
                        conflict_reason = (
                            "decision_id conflict: payload differs from the stored or earlier "
                            "decision"
                        )
                        digest = _record_digest(prepared, _DECISION_IDENTITY_FIELDS)
                        existing = self._conn.execute(
                            "SELECT request_id, user_id, session_id, policy_id, "
                            "policy_version, model_version, selected_items_json, "
                            "propensities_json, metadata_json FROM decisions "
                            "WHERE tenant_id = ? AND decision_id = ?",
                            (tenant_id, prepared["decision_id"]),
                        ).fetchone()
                        if (
                            existing is not None
                            and _record_digest(dict(existing), _DECISION_IDENTITY_FIELDS) != digest
                        ):
                            failed.append({"id": str(entry["id"]), "reason": conflict_reason})
                            continue
                except (SchemaValidationError, TenantIsolationError) as exc:
                    failed.append({"id": str(entry["id"]), "reason": str(exc)})
                    continue
                try:
                    result = (
                        self.record_outcomes(tenant_id, [dict(raw)])
                        if is_outcome
                        else self.record_decisions(tenant_id, [dict(raw)])
                    )
                except (IngestionError, BackpressureError) as exc:
                    failed.append({"id": str(entry["id"]), "reason": str(exc)})
                    continue
                if result["accepted"] + result["duplicates"] > 0 and result["dead_lettered"] == 0:
                    try:
                        self._conn.execute(
                            "UPDATE outcome_dead_letters SET replayed_at = ? "
                            "WHERE id = ? AND tenant_id = ?",
                            (now, entry["id"], tenant_id),
                        )
                    except sqlite3.Error as exc:
                        raise IngestionError(f"Cannot mark dead letter replayed: {exc}") from exc
                    replayed += 1
                else:
                    reason = (
                        result["dead_letters"][0]["reason"]
                        if result["dead_letters"]
                        else "still invalid"
                    )
                    failed.append({"id": str(entry["id"]), "reason": reason})
        return {"replayed": replayed, "failed": failed}

    def status(self, tenant_id: str) -> dict[str, Any]:
        """Return durable decision/outcome counters and DLQ status."""
        with self._lock:
            self._check_open()
            conn = self._conn
            decisions_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM decisions WHERE tenant_id = ?", (tenant_id,)
                ).fetchone()[0]
            )
            outcomes_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM outcomes WHERE tenant_id = ?", (tenant_id,)
                ).fetchone()[0]
            )
            dlq_open = int(
                conn.execute(
                    "SELECT COUNT(*) FROM outcome_dead_letters WHERE tenant_id = ? "
                    "AND replayed_at IS NULL",
                    (tenant_id,),
                ).fetchone()[0]
            )
            metric = conn.execute(
                "SELECT * FROM outcome_metrics WHERE tenant_id = ?", (tenant_id,)
            ).fetchone()
        return {
            "tenant_id": tenant_id,
            "decision_count": decisions_count,
            "outcome_count": outcomes_count,
            "dead_letters_open": dlq_open,
            "decisions_accepted_total": int(metric["decisions_accepted"])
            if metric is not None
            else 0,
            "decisions_duplicates_total": int(metric["decisions_duplicates"])
            if metric is not None
            else 0,
            "decisions_dead_lettered_total": int(metric["decisions_dead_lettered"])
            if metric is not None
            else 0,
            "outcomes_accepted_total": int(metric["outcomes_accepted"])
            if metric is not None
            else 0,
            "outcomes_duplicates_total": int(metric["outcomes_duplicates"])
            if metric is not None
            else 0,
            "outcomes_dead_lettered_total": int(metric["outcomes_dead_lettered"])
            if metric is not None
            else 0,
        }

    def integrity_check(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Verify SQLite integrity and outcome content hashes."""
        errors: list[str] = []
        with self._lock:
            self._check_open()
            sqlite_check = self._conn.execute("PRAGMA integrity_check").fetchone()[0]
            if str(sqlite_check).lower() != "ok":
                errors.append(f"sqlite integrity: {sqlite_check}")
            columns = ", ".join(_OUTCOME_IDENTITY_FIELDS)
            if tenant_id is None:
                rows = self._conn.execute(
                    f"SELECT seq, {columns}, ts_client_supplied, raw_sha256 "  # nosec B608 - fixed column list
                    "FROM outcomes ORDER BY seq"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT seq, {columns}, ts_client_supplied, raw_sha256 "  # nosec B608 - fixed column list
                    "FROM outcomes WHERE tenant_id = ? ORDER BY seq",
                    (tenant_id,),
                ).fetchall()
        for row in rows:
            identity = {field: row[field] for field in _OUTCOME_IDENTITY_FIELDS}
            identity["ts_client_supplied"] = row["ts_client_supplied"]
            expected = _outcome_record_digest(identity)
            if expected != row["raw_sha256"]:
                errors.append(f"outcome seq {row['seq']} hash mismatch")
        return {
            "valid": not errors,
            "checked": len(rows),
            "sqlite_integrity": str(sqlite_check),
            "errors": errors,
        }


def _json_or_repr(raw: Any) -> str:
    try:
        return _canonical_json(raw)
    except (TypeError, ValueError):
        return json.dumps({"repr": repr(raw)}, ensure_ascii=True)


# ---------------------------------------------------------------------------
# Durable bitemporal feature history
# ---------------------------------------------------------------------------

_FEATURE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS feature_records (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    value_json TEXT NOT NULL,
    event_ts REAL NOT NULL,
    available_at REAL NOT NULL,
    ingested_at REAL NOT NULL,
    schema_version INTEGER NOT NULL,
    value_sha256 TEXT NOT NULL,
    is_late INTEGER NOT NULL DEFAULT 0,
    UNIQUE(tenant_id, entity_id, feature_name, event_ts, available_at)
);
CREATE INDEX IF NOT EXISTS idx_features_pit ON feature_records(
    tenant_id, entity_id, feature_name, event_ts, available_at, seq
);
CREATE TABLE IF NOT EXISTS feature_dead_letters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    entity_id TEXT,
    feature_name TEXT,
    reason TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    failed_at REAL NOT NULL,
    replayed_at REAL
);
CREATE TABLE IF NOT EXISTS feature_watermarks (
    tenant_id TEXT PRIMARY KEY,
    watermark_ts REAL NOT NULL,
    max_ingested_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feature_metrics (
    tenant_id TEXT PRIMARY KEY,
    accepted INTEGER NOT NULL DEFAULT 0,
    duplicates INTEGER NOT NULL DEFAULT 0,
    dead_lettered INTEGER NOT NULL DEFAULT 0,
    late INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
"""


def _prepare_feature(raw: Any, tenant_id: str, *, ingested_at: float) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise SchemaValidationError("feature record must be a JSON object")
    _check_tenant_mismatch(raw, tenant_id)
    entity_id = _required_str(raw.get("entity_id"), "entity_id")
    feature_name = _required_str(raw.get("feature_name"), "feature_name")
    if "value" not in raw:
        raise SchemaValidationError("value is required")
    value = raw.get("value")
    event_ts = _finite_ts(raw.get("event_ts"), "event_ts")
    available_raw = raw.get("available_at")
    available_at = event_ts if available_raw is None else _finite_ts(available_raw, "available_at")
    schema_version = raw.get("schema_version", 1)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise SchemaValidationError("schema_version must be an integer")
    if schema_version < 1:
        raise SchemaValidationError("schema_version must be >= 1")
    try:
        value_json = _canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"feature value must be finite JSON: {exc}") from exc
    return {
        "tenant_id": tenant_id,
        "entity_id": entity_id,
        "feature_name": feature_name,
        "value_json": value_json,
        "event_ts": event_ts,
        "available_at": available_at,
        "ingested_at": ingested_at,
        "schema_version": schema_version,
        "value_sha256": _sha256_text(value_json),
    }


def _row_to_feature_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "seq": int(row["seq"]),
        "tenant_id": row["tenant_id"],
        "entity_id": row["entity_id"],
        "feature_name": row["feature_name"],
        "value": _json_loads(row["value_json"], None),
        "event_ts": float(row["event_ts"]),
        "available_at": float(row["available_at"]),
        "ingested_at": float(row["ingested_at"]),
        "schema_version": int(row["schema_version"]),
        "is_late": bool(row["is_late"]),
    }


class DurableFeatureHistory:
    """SQLite-backed bitemporal feature history with strict PIT reads."""

    def __init__(
        self,
        path: str,
        *,
        late_tolerance_s: float = 0.0,
        max_batch_size: int = 1000,
        max_records: int = 1_000_000,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if max_records < 1:
            raise ValueError("max_records must be >= 1")
        if late_tolerance_s < 0 or not math.isfinite(late_tolerance_s):
            raise ValueError("late_tolerance_s must be finite and >= 0")
        self.path = _resolve_db_path(path)
        self.late_tolerance_s = float(late_tolerance_s)
        self.max_batch_size = int(max_batch_size)
        self.max_records = int(max_records)
        self._lock = threading.RLock()
        self._conn = _open_connection(self.path, _FEATURE_SCHEMA_SQL)
        self._closed = False

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            if not self._closed:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.close()
                self._closed = True

    def __enter__(self) -> DurableFeatureHistory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise IngestionError("DurableFeatureHistory is closed")

    def append_features(
        self, tenant_id: str, records: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Append bitemporal feature records atomically and idempotently."""
        _required_str(tenant_id, "tenant_id", max_len=64)
        batch = list(records)
        if len(batch) > self.max_batch_size:
            raise BackpressureError(
                f"batch size {len(batch)} exceeds max_batch_size {self.max_batch_size}"
            )
        for raw in batch:
            if isinstance(raw, Mapping):
                _check_tenant_mismatch(raw, tenant_id)
        accepted: list[dict[str, Any]] = []
        duplicates: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        dead: list[dict[str, str]] = []
        late_count = 0
        now = time.time()
        if not batch:
            return {
                "accepted": 0,
                "duplicates": 0,
                "conflicts": 0,
                "dead_lettered": 0,
                "late": 0,
                "accepted_records": [],
                "duplicate_records": [],
                "conflict_records": [],
                "dead_letters": [],
            }
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                current = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM feature_records WHERE tenant_id = ?",
                        (tenant_id,),
                    ).fetchone()[0]
                )
                if current + len(batch) > self.max_records:
                    raise BackpressureError(
                        f"retained feature records would exceed max_records {self.max_records}"
                    )
                seen: dict[tuple[str, str, float, float], str] = {}
                metric_duplicates = 0
                metric_dead = 0
                metric_late = 0
                watermark_row = conn.execute(
                    "SELECT watermark_ts FROM feature_watermarks WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()
                watermark = (
                    float(watermark_row["watermark_ts"]) if watermark_row is not None else None
                )
                for raw in batch:
                    raw_json = _json_or_repr(raw)
                    try:
                        prepared = _prepare_feature(raw, tenant_id, ingested_at=now)
                    except SchemaValidationError as exc:
                        conn.execute(
                            "INSERT INTO feature_dead_letters (tenant_id, entity_id, "
                            "feature_name, reason, raw_json, failed_at) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                tenant_id,
                                str(raw.get("entity_id"))
                                if isinstance(raw, Mapping) and raw.get("entity_id") is not None
                                else None,
                                str(raw.get("feature_name"))
                                if isinstance(raw, Mapping) and raw.get("feature_name") is not None
                                else None,
                                str(exc),
                                raw_json,
                                now,
                            ),
                        )
                        dead.append(
                            {
                                "entity_id": (
                                    str(raw.get("entity_id") or "")
                                    if isinstance(raw, Mapping)
                                    else ""
                                ),
                                "feature_name": (
                                    str(raw.get("feature_name") or "")
                                    if isinstance(raw, Mapping)
                                    else ""
                                ),
                                "reason": str(exc),
                            }
                        )
                        metric_dead += 1
                        continue
                    key = (
                        prepared["entity_id"],
                        prepared["feature_name"],
                        prepared["event_ts"],
                        prepared["available_at"],
                    )
                    digest = prepared["value_sha256"]
                    existing = conn.execute(
                        "SELECT value_sha256 FROM feature_records WHERE tenant_id = ? "
                        "AND entity_id = ? AND feature_name = ? AND event_ts = ? "
                        "AND available_at = ?",
                        (tenant_id, *key),
                    ).fetchone()
                    record_ref = {
                        "entity_id": prepared["entity_id"],
                        "feature_name": prepared["feature_name"],
                        "event_ts": prepared["event_ts"],
                        "available_at": prepared["available_at"],
                    }
                    if key in seen or existing is not None:
                        stored_digest = seen[key] if key in seen else str(existing["value_sha256"])
                        if stored_digest == digest:
                            duplicates.append(record_ref)
                            metric_duplicates += 1
                        else:
                            reason = (
                                "feature identity conflict: different value for the same "
                                "entity, feature, event_ts and available_at"
                            )
                            conn.execute(
                                "INSERT INTO feature_dead_letters (tenant_id, entity_id, "
                                "feature_name, reason, raw_json, failed_at) "
                                "VALUES (?, ?, ?, ?, ?, ?)",
                                (
                                    tenant_id,
                                    prepared["entity_id"],
                                    prepared["feature_name"],
                                    reason,
                                    raw_json,
                                    now,
                                ),
                            )
                            dead.append({**record_ref, "reason": reason})
                            conflicts.append(record_ref)
                            metric_dead += 1
                        continue
                    seen[key] = digest
                    is_late = 0
                    if watermark is None:
                        watermark = prepared["event_ts"]
                    else:
                        if prepared["event_ts"] < watermark - self.late_tolerance_s:
                            is_late = 1
                            late_count += 1
                            metric_late += 1
                        watermark = max(watermark, prepared["event_ts"])
                    conn.execute(
                        "INSERT INTO feature_records (tenant_id, entity_id, feature_name, "
                        "value_json, event_ts, available_at, ingested_at, schema_version, "
                        "value_sha256, is_late) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            tenant_id,
                            prepared["entity_id"],
                            prepared["feature_name"],
                            prepared["value_json"],
                            prepared["event_ts"],
                            prepared["available_at"],
                            prepared["ingested_at"],
                            prepared["schema_version"],
                            prepared["value_sha256"],
                            is_late,
                        ),
                    )
                    accepted.append(
                        {
                            "entity_id": prepared["entity_id"],
                            "feature_name": prepared["feature_name"],
                            "event_ts": prepared["event_ts"],
                            "available_at": prepared["available_at"],
                        }
                    )
                if watermark is not None and accepted:
                    conn.execute(
                        "INSERT INTO feature_watermarks (tenant_id, watermark_ts, "
                        "max_ingested_at, updated_at) VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(tenant_id) DO UPDATE SET "
                        "watermark_ts = MAX(feature_watermarks.watermark_ts, "
                        "excluded.watermark_ts), "
                        "max_ingested_at = MAX(feature_watermarks.max_ingested_at, "
                        "excluded.max_ingested_at), updated_at = excluded.updated_at",
                        (tenant_id, watermark, now, now),
                    )
                conn.execute(
                    "INSERT INTO feature_metrics (tenant_id, accepted, duplicates, "
                    "dead_lettered, late, updated_at) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(tenant_id) DO UPDATE SET "
                    "accepted = feature_metrics.accepted + excluded.accepted, "
                    "duplicates = feature_metrics.duplicates + excluded.duplicates, "
                    "dead_lettered = feature_metrics.dead_lettered + excluded.dead_lettered, "
                    "late = feature_metrics.late + excluded.late, "
                    "updated_at = excluded.updated_at",
                    (
                        tenant_id,
                        len(accepted),
                        metric_duplicates,
                        metric_dead,
                        metric_late,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except BackpressureError:
                _safe_rollback(conn)
                raise
            except (sqlite3.Error, TypeError, ValueError) as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot append feature records: {exc}") from exc
        return {
            "accepted": len(accepted),
            "duplicates": len(duplicates),
            "conflicts": len(conflicts),
            "dead_lettered": len(dead),
            "late": late_count,
            "accepted_records": accepted,
            "duplicate_records": duplicates,
            "conflict_records": conflicts,
            "dead_letters": dead,
        }

    def query(
        self,
        tenant_id: str,
        entity_id: str,
        *,
        as_of_ts: float,
        knowledge_ts: float | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return the latest eligible feature values as of an event and knowledge time.

        ``knowledge_ts`` defaults to the current server time and is capped at that
        time, so records with ``available_at`` in the future cannot leak into a read.
        """
        _required_str(tenant_id, "tenant_id", max_len=64)
        _required_str(entity_id, "entity_id")
        as_of = _finite_ts(as_of_ts, "as_of_ts")
        server_now = time.time()
        effective_knowledge = (
            server_now
            if knowledge_ts is None
            else min(_finite_ts(knowledge_ts, "knowledge_ts"), server_now)
        )
        clauses = [
            "tenant_id = ?",
            "entity_id = ?",
            "event_ts <= ?",
            "available_at <= ?",
        ]
        params: list[Any] = [tenant_id, entity_id, as_of, effective_knowledge]
        if feature_names is not None:
            names = [str(n) for n in feature_names]
            if not names:
                return {
                    "tenant_id": tenant_id,
                    "entity_id": entity_id,
                    "as_of_ts": as_of,
                    "knowledge_ts": effective_knowledge,
                    "features": {},
                    "count": 0,
                    "missing_feature_names": [],
                }
            placeholders = ",".join("?" for _ in names)
            clauses.append(f"feature_name IN ({placeholders})")
            params.extend(names)
        sql = (
            "SELECT * FROM feature_records WHERE "  # nosec B608 - fixed clause fragments
            + " AND ".join(clauses)
            + " ORDER BY event_ts DESC, available_at DESC, seq DESC"
        )
        with self._lock:
            self._check_open()
            rows = self._conn.execute(sql, params).fetchall()
        chosen: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = row["feature_name"]
            if name in chosen:
                continue
            chosen[name] = {
                "value": _json_loads(row["value_json"], None),
                "event_ts": float(row["event_ts"]),
                "available_at": float(row["available_at"]),
                "ingested_at": float(row["ingested_at"]),
                "schema_version": int(row["schema_version"]),
                "seq": int(row["seq"]),
            }
        missing: list[str] = []
        if feature_names is not None:
            missing = [str(name) for name in feature_names if str(name) not in chosen]
        return {
            "tenant_id": tenant_id,
            "entity_id": entity_id,
            "as_of_ts": as_of,
            "knowledge_ts": effective_knowledge,
            "features": chosen,
            "count": len(chosen),
            "missing_feature_names": missing,
        }

    def latest_all_features(
        self,
        tenant_id: str,
        entity_id: str,
        *,
        as_of_ts: float,
        knowledge_ts: float | None = None,
    ) -> dict[str, Any]:
        """Return the latest eligible value for every feature of an entity."""
        return self.query(
            tenant_id,
            entity_id,
            as_of_ts=as_of_ts,
            knowledge_ts=knowledge_ts,
            feature_names=None,
        )

    def reconstruct(
        self,
        tenant_id: str,
        entity_id: str,
        timestamps: Sequence[float],
        *,
        knowledge_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Reconstruct feature snapshots at multiple event-time cutoffs."""
        snapshots: list[dict[str, Any]] = []
        for ts in sorted(set(_finite_ts(t, "timestamps value") for t in timestamps)):
            snapshots.append(
                self.query(
                    tenant_id,
                    entity_id,
                    as_of_ts=ts,
                    knowledge_ts=knowledge_ts,
                )
            )
        return snapshots

    def replay_records(
        self,
        tenant_id: str,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return raw feature records in deterministic event-time order."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clauses = ["tenant_id = ?"]
        params: list[Any] = [tenant_id]
        if start_ts is not None:
            clauses.append("event_ts >= ?")
            params.append(_finite_ts(start_ts, "start_ts"))
        if end_ts is not None:
            clauses.append("event_ts <= ?")
            params.append(_finite_ts(end_ts, "end_ts"))
        params.append(int(limit))
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                "SELECT * FROM feature_records WHERE "  # nosec B608 - fixed clause fragments
                + " AND ".join(clauses)
                + " ORDER BY event_ts ASC, seq ASC LIMIT ?",
                params,
            ).fetchall()
        return [_row_to_feature_record(row) for row in rows]

    def dead_letters(
        self, tenant_id: str, *, limit: int = 100, include_replayed: bool = False
    ) -> list[dict[str, Any]]:
        """List durable feature dead-letter rows for a tenant."""
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be in [1, 5000]")
        clause = "tenant_id = ?"
        if not include_replayed:
            clause += " AND replayed_at IS NULL"
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                f"SELECT * FROM feature_dead_letters WHERE {clause} ORDER BY id ASC LIMIT ?",  # nosec B608 - fixed clause fragments
                (tenant_id, int(limit)),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "tenant_id": row["tenant_id"],
                "entity_id": row["entity_id"],
                "feature_name": row["feature_name"],
                "reason": row["reason"],
                "raw_json": row["raw_json"],
                "failed_at": float(row["failed_at"]),
                "replayed_at": (
                    float(row["replayed_at"]) if row["replayed_at"] is not None else None
                ),
            }
            for row in rows
        ]

    def replay_dead_letters(self, tenant_id: str, *, limit: int | None = None) -> dict[str, Any]:
        """Retry feature dead letters; valid rows are appended and marked replayed."""
        effective_limit = min(100, self.max_batch_size) if limit is None else int(limit)
        if effective_limit < 1 or effective_limit > self.max_batch_size:
            raise ValueError("limit must be in [1, max_batch_size]")
        limit = effective_limit
        entries = self.dead_letters(tenant_id, limit=limit)
        replayed = 0
        failed: list[dict[str, str]] = []
        now = time.time()
        for entry in entries:
            raw = _json_loads(entry["raw_json"], None)
            if not isinstance(raw, Mapping):
                failed.append({"id": str(entry["id"]), "reason": "raw payload is not an object"})
                continue
            try:
                _prepare_feature(raw, tenant_id, ingested_at=now)
            except SchemaValidationError as exc:
                failed.append({"id": str(entry["id"]), "reason": str(exc)})
                continue
            try:
                result = self.append_features(tenant_id, [dict(raw)])
            except (IngestionError, BackpressureError) as exc:
                failed.append({"id": str(entry["id"]), "reason": str(exc)})
                continue
            if result["accepted"] + result["duplicates"] > 0 and result["dead_lettered"] == 0:
                with self._lock:
                    self._check_open()
                    try:
                        self._conn.execute(
                            "UPDATE feature_dead_letters SET replayed_at = ? "
                            "WHERE id = ? AND tenant_id = ?",
                            (now, entry["id"], tenant_id),
                        )
                    except sqlite3.Error as exc:
                        raise IngestionError(
                            f"Cannot mark feature dead letter replayed: {exc}"
                        ) from exc
                replayed += 1
            else:
                failed.append(
                    {
                        "id": str(entry["id"]),
                        "reason": result["dead_letters"][0]["reason"]
                        if result["dead_letters"]
                        else "still invalid",
                    }
                )
        return {"replayed": replayed, "failed": failed}

    def missingness(
        self,
        tenant_id: str,
        entity_ids: Sequence[str],
        feature_names: Sequence[str],
        *,
        as_of_ts: float,
        knowledge_ts: float | None = None,
    ) -> dict[str, Any]:
        """Compute per-feature missing counts and fractions across entities."""
        entities = [str(e) for e in entity_ids]
        features = [str(f) for f in feature_names]
        missing_counts = {name: 0 for name in features}
        present_counts = {name: 0 for name in features}
        for entity in entities:
            snapshot = self.query(
                tenant_id,
                entity,
                as_of_ts=as_of_ts,
                knowledge_ts=knowledge_ts,
                feature_names=features,
            )
            for name in features:
                if name in snapshot["features"]:
                    present_counts[name] += 1
                else:
                    missing_counts[name] += 1
        total = len(entities)
        return {
            "tenant_id": tenant_id,
            "as_of_ts": float(as_of_ts),
            "entities": total,
            "features": features,
            "missing_counts": missing_counts,
            "present_counts": present_counts,
            "missing_fraction": {
                name: (missing_counts[name] / total if total else 0.0) for name in features
            },
        }

    def watermark(self, tenant_id: str) -> float | None:
        """Return the tenant feature event-time watermark."""
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT watermark_ts FROM feature_watermarks WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        return float(row["watermark_ts"]) if row is not None else None

    def status(self, tenant_id: str) -> dict[str, Any]:
        """Return record counts, watermarks, freshness lag and counters."""
        with self._lock:
            self._check_open()
            conn = self._conn
            record_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM feature_records WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()[0]
            )
            entities = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT entity_id) FROM feature_records WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()[0]
            )
            features = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT feature_name) FROM feature_records WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()[0]
            )
            dlq_open = int(
                conn.execute(
                    "SELECT COUNT(*) FROM feature_dead_letters WHERE tenant_id = ? "
                    "AND replayed_at IS NULL",
                    (tenant_id,),
                ).fetchone()[0]
            )
            metric = conn.execute(
                "SELECT accepted, duplicates, dead_lettered, late FROM feature_metrics "
                "WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            wm = conn.execute(
                "SELECT watermark_ts, max_ingested_at FROM feature_watermarks WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        now = time.time()
        return {
            "tenant_id": tenant_id,
            "record_count": record_count,
            "entity_count": entities,
            "feature_count": features,
            "max_records": self.max_records,
            "dead_letters_open": dlq_open,
            "accepted_total": int(metric["accepted"]) if metric is not None else 0,
            "duplicates_total": int(metric["duplicates"]) if metric is not None else 0,
            "dead_lettered_total": int(metric["dead_lettered"]) if metric is not None else 0,
            "late_total": int(metric["late"]) if metric is not None else 0,
            "watermark_ts": float(wm["watermark_ts"]) if wm is not None else None,
            "max_ingested_at": float(wm["max_ingested_at"]) if wm is not None else None,
            "watermark_lag_s": (
                max(0.0, now - float(wm["max_ingested_at"])) if wm is not None else None
            ),
        }

    def prune(self, tenant_id: str, *, before_event_ts: float) -> dict[str, int]:
        """Delete feature records and dead letters older than an event-time cutoff."""
        cutoff = _finite_ts(before_event_ts, "before_event_ts")
        with self._lock:
            self._check_open()
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                records_deleted = conn.execute(
                    "DELETE FROM feature_records WHERE tenant_id = ? AND event_ts < ?",
                    (tenant_id, cutoff),
                ).rowcount
                dlq_deleted = conn.execute(
                    "DELETE FROM feature_dead_letters WHERE tenant_id = ? AND failed_at < ?",
                    (tenant_id, cutoff),
                ).rowcount
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _safe_rollback(conn)
                raise IngestionError(f"Cannot prune feature history: {exc}") from exc
        return {
            "records_deleted": int(records_deleted),
            "dead_letters_deleted": int(dlq_deleted),
        }

    def integrity_check(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Verify SQLite integrity and feature value hashes."""
        errors: list[str] = []
        with self._lock:
            self._check_open()
            sqlite_check = self._conn.execute("PRAGMA integrity_check").fetchone()[0]
            if str(sqlite_check).lower() != "ok":
                errors.append(f"sqlite integrity: {sqlite_check}")
            if tenant_id is None:
                rows = self._conn.execute(
                    "SELECT seq, value_json, value_sha256 FROM feature_records ORDER BY seq"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT seq, value_json, value_sha256 FROM feature_records "
                    "WHERE tenant_id = ? ORDER BY seq",
                    (tenant_id,),
                ).fetchall()
        for row in rows:
            if _sha256_text(row["value_json"]) != row["value_sha256"]:
                errors.append(f"feature seq {row['seq']} value hash mismatch")
        return {
            "valid": not errors,
            "checked": len(rows),
            "sqlite_integrity": str(sqlite_check),
            "errors": errors,
        }


__all__ = [
    "BackpressureError",
    "DEFAULT_EVENT_TYPES",
    "DurableDecisionOutcomeLog",
    "DurableEventLog",
    "DurableFeatureHistory",
    "EventSchema",
    "FieldSpec",
    "IngestionError",
    "OUTCOME_TYPES",
    "SchemaEvolutionError",
    "SchemaRegistry",
    "SchemaValidationError",
    "StoreIntegrityError",
    "TenantIsolationError",
]
