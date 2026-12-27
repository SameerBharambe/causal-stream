from __future__ import annotations

from typing import Any

import pytest

from causal_stream.lakehouse import (
    FeatureContract,
    FeatureContractError,
    PointInTimeFeatureStore,
)


def _contract(**overrides: Any) -> FeatureContract:
    kwargs: dict[str, Any] = {
        "version": "v1",
        "schema": {"demand": "float", "promo": "bool", "segment": "str"},
        "max_age_s": 60.0,
    }
    kwargs.update(overrides)
    return FeatureContract(**kwargs)


def test_lifecycle_fields_hash_compatibility_and_validation() -> None:
    base = _contract()
    explicit_defaults = _contract(
        entity="entity", owner="", missing_value_policy="reject", description=""
    )
    assert base.contract_hash == explicit_defaults.contract_hash

    owned = _contract(entity="customer", owner="growth-ml", description="Demand features")
    assert owned.contract_hash != base.contract_hash
    assert owned.definition()["entity"] == "customer"
    assert owned.definition()["owner"] == "growth-ml"
    assert owned.definition()["features"][0] == {
        "name": "demand",
        "dtype": "float",
        "owner": "growth-ml",
        "missing_value_policy": "reject",
    }
    changed_policy = _contract(
        schema={"demand": "float", "promo": "bool"}, missing_value_policy="fill_zero"
    )
    assert changed_policy.contract_hash != base.contract_hash
    assert changed_policy.definition()["missing_value_policy"] == "fill_zero"

    with pytest.raises(ValueError, match="missing_value_policy"):
        _contract(missing_value_policy="impute_mean")
    with pytest.raises(ValueError, match="fill_zero requires numeric or bool"):
        _contract(missing_value_policy="fill_zero")
    with pytest.raises(ValueError, match="entity"):
        _contract(entity=" ")


def test_missing_value_policies_reject_or_fill_numeric_zero() -> None:
    strict = _contract()
    with pytest.raises(FeatureContractError, match="missing="):
        strict.validate_features({"demand": 1.0, "promo": True})
    with pytest.raises(FeatureContractError, match="extra="):
        strict.validate_features({"demand": 1.0, "promo": True, "segment": "a", "unknown": 2.0})

    fill = _contract(schema={"demand": "float", "promo": "bool"}, missing_value_policy="fill_zero")
    assert fill.validate_features({"demand": 1.5}) == {"demand": 1.5, "promo": 0.0}
    assert fill.validate_features({"demand": 1.5, "promo": True}) == {
        "demand": 1.5,
        "promo": 1.0,
    }
    with pytest.raises(FeatureContractError, match="extra="):
        fill.validate_features({"demand": 1.5, "unexpected": 1.0})

    store = PointInTimeFeatureStore(fill)
    store.write("e1", 100.0, {"demand": 2.0}, ingested_at=100.0, available_at=100.0)
    read = store.read_training("e1", 150.0, knowledge_ts=150.0)
    assert read.features == {"demand": 2.0, "promo": 0.0}
    assert read.status == "ok"


def test_no_future_feature_values_enter_historical_training_or_evaluation() -> None:
    contract = _contract(schema={"demand": "float", "promo": "bool"}, max_age_s=None)
    store = PointInTimeFeatureStore(contract, max_age_s=None)
    store.write("e1", 100.0, {"demand": 1.0, "promo": False}, ingested_at=100.0, available_at=100.0)
    store.write("e1", 300.0, {"demand": 9.0, "promo": True}, ingested_at=250.0, available_at=250.0)

    # Simulated training/evaluation rows use fixed per-user cutoffs; a record after the
    # cutoff must never be visible, even if its label arrives later.
    cutoffs = {"e1": 200.0, "e2": 400.0}
    training_rows = [
        store.read_training(entity, cutoff, knowledge_ts=cutoff)
        for entity, cutoff in cutoffs.items()
    ]
    assert training_rows[0].features == {"demand": 1.0, "promo": 0.0}
    assert training_rows[0].event_ts == 100.0
    assert training_rows[1].status == "missing"

    # A late-arriving record is also hidden when knowledge time is earlier, even when
    # valid time (as_of_ts) is after the event.
    assert store.get_as_of("e1", 350.0, knowledge_ts=200.0) == {"demand": 1.0, "promo": 0.0}
    assert store.get_as_of("e1", 350.0, knowledge_ts=260.0) == {"demand": 9.0, "promo": 1.0}
    assert store.read_serving("e1", 250.0, knowledge_ts=260.0).event_ts == 100.0
    audit = store.leakage_audit()
    assert audit["zero_leakage"] is True
    assert audit["violations"] == 0


def test_freshness_coverage_and_lineage_diagnostics() -> None:
    contract = _contract(
        schema={"demand": "float", "promo": "bool"},
        owner="growth-ml",
        entity="customer",
        max_age_s=50.0,
        dependencies={"events": "interaction_events@v2"},
    )
    store = PointInTimeFeatureStore(contract)
    store.write("fresh", 100.0, {"demand": 1.0, "promo": True})
    store.write("stale", 40.0, {"demand": 2.0, "promo": False})
    diagnostics = store.diagnostics(now=130.0)
    assert diagnostics["entities"] == 2
    assert diagnostics["records"] == 2
    assert diagnostics["fresh_entities"] == 1
    assert diagnostics["stale_entities"] == 1
    assert diagnostics["max_age_s"] == 50.0
    assert diagnostics["latest_event_ts"] == 100.0
    assert diagnostics["freshness_lag_s"] == 30.0
    assert diagnostics["oldest_entity_age_s"] == 90.0
    assert diagnostics["mean_entity_age_s"] == 60.0
    assert diagnostics["feature_coverage"] == {"demand": 1.0, "promo": 1.0}
    assert diagnostics["feature_missing_counts"] == {"demand": 0, "promo": 0}
    assert diagnostics["lineage"] == {
        "contract_hash": contract.contract_hash,
        "contract_version": "v1",
        "entity": "customer",
        "owner": "growth-ml",
        "missing_value_policy": "reject",
        "dependencies": {"events": "interaction_events@v2"},
        "transform_spec": {},
    }

    legacy = PointInTimeFeatureStore()
    legacy.write("e1", 100.0, {"demand": 1.0})
    legacy.write("e2", 100.0, {"demand": 2.0, "promo": 1.0})
    legacy_diag = legacy.diagnostics(now=100.0)
    assert legacy_diag["feature_coverage"] == {"demand": 1.0, "promo": 0.5}
    assert legacy_diag["feature_missing_counts"] == {"demand": 0, "promo": 1}
    assert legacy_diag["lineage"]["entity"] is None
    with pytest.raises(ValueError, match="now must be finite"):
        legacy.diagnostics(now=float("nan"))


def test_feature_lifecycle_api_registry_freshness_and_persistence(api_env: Any) -> None:
    headers = {"X-API-Key": api_env.customer_key}
    bound = api_env.customer.post(
        "/v1/features/contract",
        headers=headers,
        json={
            "version": "v2",
            "name": "demand_features",
            "schema": {"demand": "float", "promo": "bool"},
            "transform_spec": {"demand": "log1p"},
            "dependencies": {"source": "orders"},
            "max_age_s": 3600.0,
            "entity": "customer",
            "owner": "growth-ml",
            "description": "Customer demand features",
            "missing_value_policy": "fill_zero",
        },
    )
    assert bound.status_code == 200, bound.text
    body = bound.json()
    assert body["contract"]["entity"] == "customer"
    assert body["contract"]["owner"] == "growth-ml"
    assert body["contract"]["missing_value_policy"] == "fill_zero"
    assert body["registry"]["owner"] == "growth-ml"
    assert body["registry"]["features"] == [
        {
            "name": "demand",
            "dtype": "float",
            "owner": "growth-ml",
            "missing_value_policy": "fill_zero",
        },
        {
            "name": "promo",
            "dtype": "bool",
            "owner": "growth-ml",
            "missing_value_policy": "fill_zero",
        },
    ]
    assert body["registry"]["dependencies"] == {"source": "orders"}
    assert body["freshness"]["entities"] == 0
    assert body["freshness"]["lineage"]["owner"] == "growth-ml"

    written = api_env.customer.post(
        "/v1/features/events",
        headers=headers,
        json={
            "events": [
                {"entity_id": "c1", "event_ts": 100.0, "features": {"demand": 2.5}},
                {"entity_id": "c2", "event_ts": 150.0, "features": {"demand": 4.0, "promo": True}},
            ]
        },
    )
    assert written.status_code == 200, written.text
    snap = api_env.customer.get("/v1/features", headers=headers).json()
    assert snap["freshness"]["entities"] == 2
    assert snap["freshness"]["feature_coverage"] == {"demand": 1.0, "promo": 1.0}
    assert snap["registry"]["missing_value_policy"] == "fill_zero"
    assert snap["stats"]["records"] == 2

    # Optional lifecycle fields must survive snapshot serialization/restore.
    control = api_env.platform._serialize_control_plane()
    tenant_record = next(row for row in control["tenants"] if row["tenant_id"] == api_env.tenant_id)
    feature_contract = tenant_record["feature_contract"]
    assert feature_contract["entity"] == "customer"
    assert feature_contract["owner"] == "growth-ml"
    assert feature_contract["missing_value_policy"] == "fill_zero"
    assert feature_contract["description"] == "Customer demand features"


def test_feature_lifecycle_fields_survive_state_restart(tmp_path: Any) -> None:
    from causal_stream.state import PlatformState

    path = str(tmp_path / "state.sqlite3")
    platform = PlatformState(state_db_path=path)
    try:
        platform.create_tenant("acme", api_key="cs_test_feature_restart_12345")
        contract = _contract(
            version="v3",
            schema={"demand": "float"},
            entity="customer",
            owner="growth-ml",
            missing_value_policy="fill_zero",
            description="Persisted lifecycle fields",
        )
        platform.set_feature_contract("acme", contract)
    finally:
        platform.close()
    restored = PlatformState(state_db_path=path)
    try:
        restored_contract = restored.get_tenant("acme").contract
        assert restored_contract is not None
        assert restored_contract.contract_hash == contract.contract_hash
        assert restored_contract.entity == "customer"
        assert restored_contract.owner == "growth-ml"
        assert restored_contract.missing_value_policy == "fill_zero"
        assert restored_contract.description == "Persisted lifecycle fields"
    finally:
        restored.close()
