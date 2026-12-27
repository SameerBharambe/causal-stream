from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from causal_stream.lineage import (
    AUDIT_FACET_NAME,
    OPENLINEAGE_FACET_SCHEMA_URL,
    OPENLINEAGE_LINEAGE_SCHEMA_VERSION,
    OPENLINEAGE_PRODUCER,
    OPENLINEAGE_SCHEMA_URL,
    OPENLINEAGE_SUBSET_SCHEMA,
    audit_entries_to_openlineage,
    audit_entry_to_openlineage,
    openlineage_jsonl,
    project_audit_entries,
)


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": 7,
        "timestamp": 1_700_000_000.0,
        "actor": "tenant",
        "action": "policy.register",
        "tenant_id": "acme",
        "resource": "policy:candidate_v2",
        "detail": {"role": "candidate", "version_id": "pv_123"},
        "ip": "127.0.0.1",
        "prev_hash": "a" * 64,
        "entry_hash": "b" * 64,
    }
    entry.update(overrides)
    return entry


def test_audit_entry_projects_to_openlineage_run_event() -> None:
    entry = _entry()
    original = copy.deepcopy(entry)
    event = audit_entry_to_openlineage(entry)

    assert entry == original
    assert event["eventTime"] == "2023-11-14T22:13:20Z"
    assert event["eventType"] == "COMPLETE"
    assert event["producer"] == OPENLINEAGE_PRODUCER
    assert event["schemaURL"] == OPENLINEAGE_SCHEMA_URL
    assert event["run"]["runId"] == "causalstream:audit:7"
    assert event["job"] == {"namespace": "causalstream", "name": "policy.register"}
    assert event["inputs"] == []
    assert event["outputs"] == []
    facet = event["run"]["facets"][AUDIT_FACET_NAME]
    assert facet["_producer"] == OPENLINEAGE_PRODUCER
    assert facet["_schemaURL"] == OPENLINEAGE_FACET_SCHEMA_URL
    assert facet["audit_id"] == 7
    assert facet["timestamp"] == 1_700_000_000.0
    assert facet["actor"] == "tenant"
    assert facet["action"] == "policy.register"
    assert facet["tenant_id"] == "acme"
    assert facet["resource"] == "policy:candidate_v2"
    assert facet["ip"] == "127.0.0.1"
    assert facet["detail"] == {"role": "candidate", "version_id": "pv_123"}
    assert facet["prev_hash"] == "a" * 64
    assert facet["entry_hash"] == "b" * 64
    assert facet["lineage_schema_version"] == OPENLINEAGE_LINEAGE_SCHEMA_VERSION
    assert facet["resource_type"] == "policy"
    assert facet["resource_id"] == "candidate_v2"
    assert facet["relationships"] == {
        "tenant_id": "acme",
        "resource_type": "policy",
        "resource_id": "candidate_v2",
        "report_id": None,
        "policy_name": "candidate_v2",
        "policy_role": "candidate",
        "policy_version_id": "pv_123",
        "version_digest": None,
        "artifact_digest": None,
        "model_version": None,
        "input_digest": None,
        "decision": None,
        "rollout_from": None,
        "rollout_to": None,
    }
    assert OPENLINEAGE_SUBSET_SCHEMA == "openlineage-2-0-2-causalstream-audit-subset"
    assert OPENLINEAGE_FACET_SCHEMA_URL == OPENLINEAGE_SCHEMA_URL
    assert OPENLINEAGE_FACET_SCHEMA_URL.startswith("https://openlineage.io/spec/")
    json.dumps(event, allow_nan=False)


@pytest.mark.parametrize(
    "action,expected",
    [
        ("policy.register", "COMPLETE"),
        ("rollout.advance", "COMPLETE"),
        ("key.revoke", "COMPLETE"),
        ("ops.kill_switch", "COMPLETE"),
        ("ops.audit.export", "OTHER"),
        ("ops.audit.lineage_export", "OTHER"),
        ("ops.tenants.list", "OTHER"),
        ("ops.tenant.read", "OTHER"),
        ("ops.audit.integrity", "OTHER"),
        ("feature_contract.bind", "COMPLETE"),
    ],
)
def test_event_type_rule_for_reads_and_mutations(action: str, expected: str) -> None:
    event = audit_entry_to_openlineage(_entry(action=action))
    assert event["eventType"] == expected
    assert event["job"]["name"] == action


def test_missing_action_is_other_with_unknown_job_name() -> None:
    for overrides in ({"action": None}, {"action": "  "}):
        event = audit_entry_to_openlineage(_entry(**overrides))
        assert event["eventType"] == "OTHER"
        assert event["job"]["name"] == "unknown"
    # The documented rule treats any action without a read-only token as a mutation.
    event = audit_entry_to_openlineage(_entry(action="mystery"))
    assert event["eventType"] == "COMPLETE"
    assert event["job"]["name"] == "mystery"


def test_string_id_is_supported_and_custom_envelope_values_apply() -> None:
    event = audit_entry_to_openlineage(
        _entry(id="audit-9"),
        producer="https://example.test/producer",
        schema_url="https://example.test/schema.json",
        namespace="custom-ns",
    )
    assert event["run"]["runId"] == "causalstream:audit:audit-9"
    assert event["producer"] == "https://example.test/producer"
    assert event["schemaURL"] == "https://example.test/schema.json"
    assert event["job"]["namespace"] == "custom-ns"
    assert event["run"]["facets"][AUDIT_FACET_NAME]["_producer"] == "https://example.test/producer"


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": None},
        {"id": True},
        {"id": ""},
        {"id": "   "},
        {"id": {"nested": 1}},
        {"timestamp": None},
        {"timestamp": "1700000000"},
        {"timestamp": True},
        {"timestamp": float("nan")},
        {"timestamp": float("inf")},
        {"timestamp": 1e300},
        {"prev_hash": ""},
        {"prev_hash": None},
        {"prev_hash": 123},
        {"entry_hash": ""},
        {"entry_hash": None},
        {"action": 42},
        {"detail": {1, 2, 3}},
        {"detail": float("nan")},
        {"actor": float("nan")},
        {"tenant_id": {1, 2}},
        {"resource": {1, 2}},
        {"ip": float("inf")},
    ],
)
def test_malformed_entries_fail_closed(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        audit_entry_to_openlineage(_entry(**overrides))


def test_non_mapping_entry_and_empty_envelope_values_fail_closed() -> None:
    with pytest.raises(ValueError):
        audit_entry_to_openlineage(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_entry_to_openlineage(_entry(), producer=" ")
    with pytest.raises(ValueError):
        audit_entry_to_openlineage(_entry(), schema_url="")
    with pytest.raises(ValueError):
        audit_entry_to_openlineage(_entry(), namespace="  ")


def test_projection_sequence_preserves_order_and_copies_details() -> None:
    first = _entry(id=1, action="tenant.create", detail={"name": "Acme"})
    second = _entry(id=2, action="ops.tenants.list", detail="cross_tenant_read")
    events = audit_entries_to_openlineage([first, second])
    assert [event["run"]["runId"] for event in events] == [
        "causalstream:audit:1",
        "causalstream:audit:2",
    ]
    assert [event["eventType"] for event in events] == ["COMPLETE", "OTHER"]
    facet_detail = events[0]["run"]["facets"][AUDIT_FACET_NAME]["detail"]
    assert facet_detail == {"name": "Acme"}
    assert facet_detail is not first["detail"]
    assert events[1]["run"]["facets"][AUDIT_FACET_NAME]["detail"] == "cross_tenant_read"


def test_missing_optional_metadata_is_normalized_without_losing_chain() -> None:
    entry = _entry(
        actor=None,
        tenant_id=None,
        resource=None,
        ip=None,
        detail=None,
        action=None,
    )
    event = audit_entry_to_openlineage(entry)
    facet = event["run"]["facets"][AUDIT_FACET_NAME]
    assert event["job"]["name"] == "unknown"
    assert event["eventType"] == "OTHER"
    assert facet["actor"] is None
    assert facet["tenant_id"] is None
    assert facet["resource"] is None
    assert facet["ip"] is None
    assert facet["detail"] is None
    assert facet["relationships"]["tenant_id"] is None
    assert facet["relationships"]["resource_type"] is None
    assert facet["prev_hash"] == "a" * 64
    assert facet["entry_hash"] == "b" * 64
    json.dumps(event, allow_nan=False)


def test_resource_and_detail_relationships_link_policy_report_and_rollout_events() -> None:
    register = audit_entry_to_openlineage(
        _entry(
            id=1,
            action="policy.register",
            resource="policy:candidate_v2",
            detail={
                "role": "candidate",
                "version_id": "pv_abc",
                "version_digest": "v" * 64,
                "artifact_digest": "sha256:" + "a" * 64,
                "model_version": "0.2.0",
                "extra": "kept",
            },
        )
    )["run"]["facets"][AUDIT_FACET_NAME]["relationships"]
    approve = audit_entry_to_openlineage(
        _entry(
            id=2,
            action="policy.approve",
            resource="policy_version:pv_abc",
            detail={
                "policy_name": "candidate_v2",
                "role": "candidate",
                "version_id": "pv_abc",
                "decision": "approve",
            },
        )
    )["run"]["facets"][AUDIT_FACET_NAME]["relationships"]
    evaluate = audit_entry_to_openlineage(
        _entry(
            id=3,
            action="ope.evaluate",
            resource="report:ope_123",
            detail={"passed": True, "input_digest": "i" * 64},
        )
    )["run"]["facets"][AUDIT_FACET_NAME]["relationships"]
    advance = audit_entry_to_openlineage(
        _entry(
            id=4,
            action="rollout.advance",
            resource=None,
            detail={
                "from": "shadow",
                "to": "canary_5",
                "reason": "gate passed",
                "report_id": "ope_123",
            },
        )
    )["run"]["facets"][AUDIT_FACET_NAME]["relationships"]
    assert register["policy_name"] == "candidate_v2"
    assert register["policy_version_id"] == "pv_abc"
    assert register["policy_role"] == "candidate"
    assert register["model_version"] == "0.2.0"
    assert approve["policy_name"] == "candidate_v2"
    assert approve["policy_version_id"] == "pv_abc"
    assert approve["decision"] == "approve"
    assert evaluate["report_id"] == "ope_123"
    assert evaluate["input_digest"] == "i" * 64
    assert advance["report_id"] == "ope_123"
    assert advance["rollout_from"] == "shadow"
    assert advance["rollout_to"] == "canary_5"
    assert (
        "extra"
        in audit_entry_to_openlineage(
            _entry(
                id=5,
                resource="policy:candidate_v2",
                detail={"extra": "kept", "version_id": "pv_abc"},
            )
        )["run"]["facets"][AUDIT_FACET_NAME]["detail"]
    )


def test_deterministic_ids_and_partial_meta_do_not_break_projection() -> None:
    entry = _entry(
        id="audit-partial",
        resource="policy_version:pv_1",
        detail=["not", "a", "mapping"],
        actor=42,
        tenant_id={"partial": True},
        ip=None,
    )
    first = audit_entry_to_openlineage(entry)
    second = audit_entry_to_openlineage(entry)
    assert first == second
    assert first["run"]["runId"] == "causalstream:audit:audit-partial"
    facet = first["run"]["facets"][AUDIT_FACET_NAME]
    assert facet["actor"] == 42
    assert facet["tenant_id"] == {"partial": True}
    assert facet["relationships"]["policy_version_id"] == "pv_1"
    assert facet["relationships"]["tenant_id"] is None
    assert facet["relationships"]["policy_role"] is None
    json.dumps(first, allow_nan=False)


def test_project_audit_entries_strict_and_partial_modes() -> None:
    valid = _entry(id=1, action="policy.register")
    invalid = {"id": 2, "timestamp": "bad"}
    events, errors = project_audit_entries([valid, invalid, valid], strict=False)
    assert [event["run"]["runId"] for event in events] == [
        "causalstream:audit:1",
        "causalstream:audit:1",
    ]
    assert len(errors) == 1
    assert errors[0]["index"] == 1
    assert errors[0]["audit_id"] == 2
    assert "timestamp" in errors[0]["error"]
    with pytest.raises(ValueError):
        project_audit_entries([valid, invalid])


def test_openlineage_jsonl_serializes_strict_lines() -> None:
    events = audit_entries_to_openlineage(
        [_entry(id=1, action="policy.register"), _entry(id=2, action="ops.audit.export")]
    )
    rendered = openlineage_jsonl(events)
    assert rendered.endswith("\n")
    lines = rendered.splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed == events
    assert "NaN" not in rendered
    assert openlineage_jsonl([]) == ""
    with pytest.raises(ValueError):
        openlineage_jsonl([{"eventTime": float("nan")}])
    with pytest.raises(ValueError):
        openlineage_jsonl(["not-a-mapping"])  # type: ignore[list-item]
