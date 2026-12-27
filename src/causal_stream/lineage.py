"""OpenLineage-compatible projection of CausalStream's hash-chained audit entries.

The projection is a metadata subset, not a lineage store. OpenLineage defines the
``RunEvent`` envelope (``eventTime``, ``producer``, ``schemaURL``, ``eventType``,
``run``, ``job``, ``inputs`` and ``outputs``) plus named facets. CausalStream maps
each audit entry to one read-only ``RunEvent``:

* ``eventTime`` is the UTC ISO timestamp derived from the audit entry's numeric
  ``timestamp``.
* ``eventType`` is ``COMPLETE`` for state-changing audit actions and ``OTHER`` for
  read/export actions (detected by action tokens such as ``read``, ``list``,
  ``export``, ``integrity``, ``health`` or ``status``) and for unknown actions.
* ``run.runId`` is deterministic for an audit entry: ``causalstream:audit:<id>``.
  ``job.namespace`` (default ``causalstream``) and ``job.name`` (audit action)
  identify the logical operation, so one job has many distinct runs.
* The ``causalstream_audit`` run facet preserves actor, action, tenant, resource,
  client IP, detail, ``prev_hash`` and ``entry_hash``; no hash-chain field is
  dropped. The facet also includes normalized ``resource_type``/``resource_id``
  and a ``relationships`` object (tenant, report, policy name/role/version,
  version/artifact digests, model version, rollout transition and decision) when
  those fields are present in the audit resource/detail. Missing optional fields
  become ``null``; malformed core fields fail closed.
* The custom facet uses the resolvable base OpenLineage schema URL for
  ``_schemaURL`` (no separately hosted facet schema exists); its fields are
  defined in this module.
* ``inputs`` and ``outputs`` are empty because CausalStream does not record
  dataset-level inputs/outputs for its control-plane actions. Emitting invented
  datasets would be worse than emitting none.

The local hash-chained audit log and Ops audit endpoints remain the system of
record. An OpenLineage-compatible backend or catalog is an external consumer of
these events. The projection uses only the Python standard library.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

OPENLINEAGE_PRODUCER = "https://github.com/SameerBharambe/causal-stream"
OPENLINEAGE_SCHEMA_URL = "https://openlineage.io/spec/2-0-2/OpenLineage.json"
OPENLINEAGE_SUBSET_SCHEMA = "openlineage-2-0-2-causalstream-audit-subset"
OPENLINEAGE_FACET_SCHEMA_URL = OPENLINEAGE_SCHEMA_URL
OPENLINEAGE_LINEAGE_SCHEMA_VERSION = "causalstream-lineage-1.0"
AUDIT_FACET_NAME = "causalstream_audit"
_READ_ONLY_TOKENS = frozenset({"read", "list", "export", "integrity", "health", "status"})


def _validate_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _strict_json_copy(value: Any, name: str) -> Any:
    """Return a detached strict-JSON copy or fail closed with a stable error."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"audit entry {name} must be strict-JSON serializable") from exc


def _optional_text(value: Any) -> str | None:
    """Return stripped text for relationship fields and None for absent/other values."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _split_resource(resource: Any) -> tuple[str | None, str | None]:
    """Split ``kind:identifier`` resources without failing on partial input."""
    text = _optional_text(resource)
    if text is None:
        return None, None
    if ":" not in text:
        return text, None
    kind, identifier = text.split(":", 1)
    return _optional_text(kind), _optional_text(identifier)


def _validate_entry(entry: Any) -> tuple[Any, float, str, str, str]:
    if not isinstance(entry, Mapping):
        raise ValueError("audit entry must be a mapping")
    raw_id = entry.get("id")
    if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
        raise ValueError("audit entry id is required")
    if isinstance(raw_id, str) and not raw_id.strip():
        raise ValueError("audit entry id is required")
    timestamp = entry.get("timestamp")
    if (
        isinstance(timestamp, bool)
        or not isinstance(timestamp, (int, float))
        or not math.isfinite(float(timestamp))
    ):
        raise ValueError("audit entry timestamp must be a finite number")
    prev_hash = _validate_text(entry.get("prev_hash"), "prev_hash")
    entry_hash = _validate_text(entry.get("entry_hash"), "entry_hash")
    raw_action = entry.get("action")
    if raw_action is None or (isinstance(raw_action, str) and not raw_action.strip()):
        action = "unknown"
    elif isinstance(raw_action, str):
        action = raw_action.strip()
    else:
        raise ValueError("audit entry action must be a string")
    return raw_id, float(timestamp), prev_hash, entry_hash, action


def _openlineage_event_type(action: str) -> str:
    """Map an audit action to an OpenLineage RunEvent type deterministically."""
    if action == "unknown":
        return "OTHER"
    tokens = set(action.lower().replace("-", "_").replace(".", "_").split("_"))
    if tokens & _READ_ONLY_TOKENS:
        return "OTHER"
    return "COMPLETE"


def _lineage_relationships(
    entry: Mapping[str, Any],
    *,
    resource_type: str | None,
    resource_id: str | None,
    detail: Any,
) -> dict[str, Any]:
    """Extract stable cross-event relationship keys from a resource and detail mapping."""
    detail_map = detail if isinstance(detail, Mapping) else {}
    report_id = _optional_text(detail_map.get("report_id"))
    if report_id is None and resource_type in {"report", "slate_report"}:
        report_id = resource_id
    policy_name = _optional_text(detail_map.get("policy_name"))
    if policy_name is None and resource_type == "policy":
        policy_name = resource_id
    policy_version_id = _optional_text(detail_map.get("version_id"))
    if policy_version_id is None and resource_type == "policy_version":
        policy_version_id = resource_id
    return {
        "tenant_id": _optional_text(entry.get("tenant_id")),
        "resource_type": resource_type,
        "resource_id": resource_id,
        "report_id": report_id,
        "policy_name": policy_name,
        "policy_role": _optional_text(detail_map.get("role")),
        "policy_version_id": policy_version_id,
        "version_digest": _optional_text(detail_map.get("version_digest")),
        "artifact_digest": _optional_text(detail_map.get("artifact_digest")),
        "model_version": _optional_text(detail_map.get("model_version")),
        "input_digest": _optional_text(detail_map.get("input_digest")),
        "decision": _optional_text(detail_map.get("decision")),
        "rollout_from": _optional_text(detail_map.get("from")),
        "rollout_to": _optional_text(detail_map.get("to")),
    }


def audit_entry_to_openlineage(
    entry: Mapping[str, Any],
    *,
    producer: str = OPENLINEAGE_PRODUCER,
    schema_url: str = OPENLINEAGE_SCHEMA_URL,
    namespace: str = "causalstream",
) -> dict[str, Any]:
    """Project one audit entry to an OpenLineage-compatible RunEvent mapping.

    Raises:
        ValueError: if the entry is malformed, has an invalid timestamp/id/hash
            field, or contains metadata/detail that cannot be serialized as strict JSON.
    """
    producer = _validate_text(producer, "producer")
    schema_url = _validate_text(schema_url, "schema_url")
    namespace = _validate_text(namespace, "namespace")
    raw_id, timestamp, prev_hash, entry_hash, action = _validate_entry(entry)
    try:
        event_time = (
            datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        )
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError("audit entry timestamp is outside the supported range") from exc
    detail = entry.get("detail")
    safe_detail = _strict_json_copy(detail, "detail")
    actor = _strict_json_copy(entry.get("actor"), "actor")
    tenant_id = _strict_json_copy(entry.get("tenant_id"), "tenant_id")
    resource = _strict_json_copy(entry.get("resource"), "resource")
    ip = _strict_json_copy(entry.get("ip"), "ip")
    resource_type, resource_id = _split_resource(resource)
    relationships = _lineage_relationships(
        entry,
        resource_type=resource_type,
        resource_id=resource_id,
        detail=safe_detail,
    )
    event_type = _openlineage_event_type(action)
    audit_facet: dict[str, Any] = {
        "_producer": producer,
        "_schemaURL": OPENLINEAGE_FACET_SCHEMA_URL,
        "lineage_schema_version": OPENLINEAGE_LINEAGE_SCHEMA_VERSION,
        "audit_id": raw_id,
        "timestamp": timestamp,
        "actor": actor,
        "action": action,
        "tenant_id": tenant_id,
        "resource": resource,
        "ip": ip,
        "detail": safe_detail,
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "relationships": relationships,
    }
    return {
        "eventTime": event_time,
        "eventType": event_type,
        "producer": producer,
        "schemaURL": schema_url,
        "run": {
            "runId": f"causalstream:audit:{raw_id}",
            "facets": {AUDIT_FACET_NAME: audit_facet},
        },
        "job": {"namespace": namespace, "name": action},
        "inputs": [],
        "outputs": [],
    }


def audit_entries_to_openlineage(
    entries: Sequence[Mapping[str, Any]],
    *,
    producer: str = OPENLINEAGE_PRODUCER,
    schema_url: str = OPENLINEAGE_SCHEMA_URL,
    namespace: str = "causalstream",
) -> list[dict[str, Any]]:
    """Project a sequence of audit entries to OpenLineage-compatible RunEvents."""
    return [
        audit_entry_to_openlineage(
            entry, producer=producer, schema_url=schema_url, namespace=namespace
        )
        for entry in entries
    ]


def project_audit_entries(
    entries: Sequence[Mapping[str, Any]],
    *,
    strict: bool = True,
    producer: str = OPENLINEAGE_PRODUCER,
    schema_url: str = OPENLINEAGE_SCHEMA_URL,
    namespace: str = "causalstream",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project entries and return ``(events, errors)``.

    With ``strict=True`` (the default and API behavior), the first invalid entry
    raises ``ValueError`` and no partial projection is returned. With
    ``strict=False``, valid entries are projected and each invalid entry is
    reported in ``errors`` with its index, best-effort audit id and error text.
    Hash-chain fields are never repaired or synthesized.
    """
    events: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        try:
            events.append(
                audit_entry_to_openlineage(
                    entry, producer=producer, schema_url=schema_url, namespace=namespace
                )
            )
        except ValueError as exc:
            if strict:
                raise
            audit_id = entry.get("id") if isinstance(entry, Mapping) else None
            if isinstance(audit_id, bool) or not isinstance(audit_id, (int, str)):
                audit_id = None
            errors.append({"index": index, "audit_id": audit_id, "error": str(exc)})
    return events, errors


def openlineage_jsonl(events: Sequence[Mapping[str, Any]]) -> str:
    """Serialize projected events as strict JSON Lines (one event per line).

    Returns an empty string for an empty input. The output ends with a newline when
    it contains at least one event.
    """
    lines: list[str] = []
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise ValueError(f"event {index} must be a mapping")
        try:
            lines.append(
                json.dumps(dict(event), sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"event {index} is not strict-JSON serializable") from exc
    return "".join(f"{line}\n" for line in lines)


__all__ = [
    "AUDIT_FACET_NAME",
    "OPENLINEAGE_FACET_SCHEMA_URL",
    "OPENLINEAGE_LINEAGE_SCHEMA_VERSION",
    "OPENLINEAGE_PRODUCER",
    "OPENLINEAGE_SCHEMA_URL",
    "OPENLINEAGE_SUBSET_SCHEMA",
    "audit_entries_to_openlineage",
    "audit_entry_to_openlineage",
    "openlineage_jsonl",
    "project_audit_entries",
]
