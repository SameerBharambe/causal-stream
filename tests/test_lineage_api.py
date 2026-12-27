from __future__ import annotations

from conftest import ApiEnv

from causal_stream.lineage import (
    AUDIT_FACET_NAME,
    OPENLINEAGE_LINEAGE_SCHEMA_VERSION,
    OPENLINEAGE_PRODUCER,
    OPENLINEAGE_SCHEMA_URL,
    OPENLINEAGE_SUBSET_SCHEMA,
    audit_entries_to_openlineage,
)


def test_ops_lineage_requires_auth(api_env: ApiEnv) -> None:
    response = api_env.ops.get("/v1/ops/audit/lineage")
    assert response.status_code == 401
    assert (
        api_env.ops.get("/v1/ops/audit/lineage", headers={"X-Ops-Key": "wrong-key"}).status_code
        == 401
    )


def test_ops_lineage_exports_events_and_audits_export(api_env: ApiEnv) -> None:
    api_env.platform.create_tenant("beta", api_key="cs_test_beta_key_12345")
    headers = {"X-Ops-Key": api_env.ops_key}

    response = api_env.ops.get("/v1/ops/audit/lineage", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["schema"] == OPENLINEAGE_SUBSET_SCHEMA
    assert body["lineage_schema_version"] == OPENLINEAGE_LINEAGE_SCHEMA_VERSION
    assert body["producer"] == OPENLINEAGE_PRODUCER
    assert body["schema_url"] == OPENLINEAGE_SCHEMA_URL
    assert body["count"] == len(body["events"])
    assert body["count"] >= 3
    assert "events" in body
    for event in body["events"]:
        assert event["producer"] == OPENLINEAGE_PRODUCER
        assert event["schemaURL"] == OPENLINEAGE_SCHEMA_URL
        assert event["inputs"] == [] and event["outputs"] == []
        facet = event["run"]["facets"][AUDIT_FACET_NAME]
        assert facet["prev_hash"] and facet["entry_hash"]
        assert facet["lineage_schema_version"] == OPENLINEAGE_LINEAGE_SCHEMA_VERSION
        relationships = facet["relationships"]
        assert isinstance(relationships, dict)
        assert relationships["tenant_id"] == facet["tenant_id"]
        assert "report_id" in relationships and "policy_version_id" in relationships
    export_events = [
        event for event in body["events"] if event["job"]["name"] == "ops.audit.lineage_export"
    ]
    assert len(export_events) == 1
    assert export_events[0]["eventType"] == "OTHER"
    assert export_events[0]["run"]["facets"][AUDIT_FACET_NAME]["detail"]["scope"] == (
        "cross_tenant_read"
    )

    entries = api_env.platform.audit_entries(limit=500)
    exports = [e for e in entries if e["action"] == "ops.audit.lineage_export"]
    assert len(exports) == 1
    assert exports[0]["detail"] == {"limit": 500, "scope": "cross_tenant_read"}
    assert exports[0]["actor"] == "staff_ops"
    assert api_env.platform.audit_integrity()["valid"] is True


def test_ops_lineage_filters_by_tenant_and_limit(api_env: ApiEnv) -> None:
    api_env.platform.create_tenant("beta", api_key="cs_test_beta_key_12345")
    headers = {"X-Ops-Key": api_env.ops_key}
    response = api_env.ops.get("/v1/ops/audit/lineage?tenant_id=acme&limit=2", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == len(body["events"]) <= 2
    assert body["events"]
    assert all(
        event["run"]["facets"][AUDIT_FACET_NAME]["tenant_id"] == "acme" for event in body["events"]
    )
    assert body["events"][-1]["job"]["name"] == "ops.audit.lineage_export"
    exports = [
        entry
        for entry in api_env.platform.audit_entries(tenant_id="acme", limit=500)
        if entry["action"] == "ops.audit.lineage_export"
    ]
    assert exports[-1]["detail"] == {"limit": 2, "scope": "tenant_scoped"}
    assert api_env.platform.audit_integrity()["valid"] is True


def test_ops_lineage_limit_validation(api_env: ApiEnv) -> None:
    headers = {"X-Ops-Key": api_env.ops_key}
    assert api_env.ops.get("/v1/ops/audit/lineage?limit=0", headers=headers).status_code == 422
    assert api_env.ops.get("/v1/ops/audit/lineage?limit=5001", headers=headers).status_code == 422


def test_projection_of_state_entries_matches_api_shape(api_env: ApiEnv) -> None:
    entries = api_env.platform.audit_entries(limit=50)
    events = audit_entries_to_openlineage(entries)
    assert len(events) == len(entries)
    assert [event["run"]["runId"] for event in events] == [
        f"causalstream:audit:{entry['id']}" for entry in entries
    ]
    assert len({event["run"]["runId"] for event in events}) == len(events)
    assert all(event["job"]["name"] for event in events)


def test_ops_lineage_fails_closed_on_malformed_audit_entry(api_env: ApiEnv) -> None:
    headers = {"X-Ops-Key": api_env.ops_key}

    def malformed_entries(**_: object) -> list[dict[str, object]]:
        return [{"id": 1, "timestamp": "not-a-number"}]

    original = api_env.platform.audit_entries
    api_env.platform.audit_entries = malformed_entries  # type: ignore[method-assign]
    try:
        response = api_env.ops.get("/v1/ops/audit/lineage", headers=headers)
    finally:
        api_env.platform.audit_entries = original  # type: ignore[method-assign]
    assert response.status_code == 500
    assert "could not be projected" in response.json()["detail"]
    assert api_env.platform.audit_integrity()["valid"] is True
