from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.lakehouse import FeatureContract
from causal_stream.persistence import PersistenceError
from causal_stream.state import (
    PlatformState,
    StateError,
    TenantExists,
    state_db_path_from_env,
)


def _ope_payload(n: int = 200, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "rewards": [1.0, 1.0, 0.0, 1.0] * (n // 4),
        "propensities": [0.5] * n,
        "predicted_rewards": [0.7] * n,
        "action_match": [1.0] * n,
        "baseline_predicted_rewards": [0.3] * n,
        "baseline_action_match": [0.2] * n,
        "baseline_value": 0.5,
        "ece": 0.05,
        "ece_threshold": 0.15,
        "min_ess": 100.0,
        "n_bootstrap": 60,
        "refutations": {
            "placebo_passed": True,
            "rcc_passed": True,
            "subset_passed": True,
        },
    }
    payload.update(overrides)
    return payload


def _register(
    state: PlatformState,
    tenant_id: str,
    *,
    name: str,
    role: str,
    artifact_digest: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return state.register_policy(
        tenant_id,
        name=name,
        role=role,
        uplift_lambda=0.5,
        mmr_diversity=0.1,
        top_k_retrieve=100,
        artifact_digest=artifact_digest,
        model_version="0.2.0",
        notes=notes,
        actor="tester",
    )


def _approve(
    state: PlatformState,
    tenant_id: str,
    version_id: str,
    decision: str = "approve",
    actor: str = "admin",
) -> dict[str, Any]:
    return state.approve_policy_version(
        tenant_id, version_id=version_id, decision=decision, actor=actor, note="verified"
    )


def _approved_pair(state: PlatformState, tenant_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    baseline = _register(state, tenant_id, name="baseline_v2", role="baseline")
    _approve(state, tenant_id, baseline["version"]["version_id"])
    candidate = _register(
        state,
        tenant_id,
        name="candidate_v2",
        role="candidate",
        artifact_digest="sha256:" + "b" * 64,
        notes="candidate for durable test",
    )
    _approve(state, tenant_id, candidate["version"]["version_id"])
    return baseline, candidate


def _rewrite_snapshot(path: Path, mutate: Any) -> None:
    connection = sqlite3.connect(path)
    try:
        row = connection.execute(
            "SELECT payload FROM control_plane_snapshot WHERE id = 1"
        ).fetchone()
        assert row is not None
        payload = json.loads(row[0])
        mutate(payload)
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        checksum = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        connection.execute(
            "UPDATE control_plane_snapshot SET payload = ?, checksum = ? WHERE id = 1",
            (raw, checksum),
        )
        connection.commit()
    finally:
        connection.close()


def test_concurrent_approvals_are_exactly_once_and_persisted(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    state = PlatformState(state_db_path=db)
    try:
        state.create_tenant("acme", api_key="cs_durable_secret_key_12345")
        registered = _register(state, "acme", name="candidate_v2", role="candidate")
        version_id = registered["version"]["version_id"]
        barrier = threading.Barrier(8)

        def worker(index: int) -> int | str:
            barrier.wait(timeout=5)
            try:
                _approve(
                    state,
                    "acme",
                    version_id,
                    decision="approve" if index % 2 == 0 else "reject",
                    actor=f"admin-{index}",
                )
                return "ok"
            except StateError as exc:
                return exc.status_code

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(worker, range(8)))
        assert results.count("ok") == 1
        assert all(value in {"ok", 409} for value in results)
        versions = state.get_tenant("acme").policy_versions
        assert len(versions) == 1
        assert versions[0].status in {"approved", "rejected"}
        approval_audits = [
            entry
            for entry in state.audit_entries()
            if entry["action"] in {"policy.approve", "policy.reject"}
        ]
        assert len(approval_audits) == 1
        assert approval_audits[0]["detail"]["version_id"] == version_id
        assert approval_audits[0]["detail"]["version_digest"] == versions[0].version_digest
        assert state.audit_integrity()["valid"] is True
        assert state.persistence_status()["write_errors"] == 0
    finally:
        state.close()

    restored = PlatformState(state_db_path=db)
    try:
        versions = restored.get_tenant("acme").policy_versions
        assert len(versions) == 1 and versions[0].status in {"approved", "rejected"}
        restored_audits = [
            entry
            for entry in restored.audit_entries()
            if entry["action"] in {"policy.approve", "policy.reject"}
        ]
        assert len(restored_audits) == 1
        assert restored.audit_integrity()["valid"] is True
        assert restored.audit_integrity()["source"] == "sqlite_state"
    finally:
        restored.close()


def test_concurrent_registration_versions_are_unique_and_traceable(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    state = PlatformState(state_db_path=db)
    try:
        state.create_tenant("acme", api_key="cs_durable_secret_key_12345")
        barrier = threading.Barrier(6)

        def worker(index: int) -> str:
            barrier.wait(timeout=5)
            result = _register(
                state,
                "acme",
                name="candidate_v2",
                role="candidate",
                artifact_digest=f"sha256:{index:064x}",
                notes=f"concurrent {index}",
            )
            return str(result["version"]["version_id"])

        with ThreadPoolExecutor(max_workers=6) as executor:
            version_ids = list(executor.map(worker, range(6)))
        assert len(set(version_ids)) == 6
        tenant = state.get_tenant("acme")
        assert sorted(v.version_number for v in tenant.policy_versions) == [1, 2, 3, 4, 5, 6]
        assert len({v.version_digest for v in tenant.policy_versions}) == 6
        assert tenant.policy_version_ids["candidate_v2"] in version_ids
        current = state._current_role_policy_version(tenant, "candidate")
        assert current is not None
        assert current.version_id == tenant.role_policy_version_ids["candidate"]
        register_audits = [
            entry for entry in state.audit_entries() if entry["action"] == "policy.register"
        ]
        assert len(register_audits) == 6
        assert {entry["detail"]["version_id"] for entry in register_audits} == set(version_ids)
        assert state.audit_integrity()["valid"] is True
    finally:
        state.close()


def test_conflicting_and_stale_approvals_cannot_bypass_current_gate(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    state = PlatformState(state_db_path=db, require_policy_approval=True, rank_timeout_ms=1000)
    try:
        state.create_tenant("acme", api_key="cs_durable_secret_key_12345")
        baseline = _register(state, "acme", name="base", role="baseline")
        candidate_v1 = _register(state, "acme", name="cand", role="candidate")
        candidate_v2 = _register(state, "acme", name="cand", role="candidate")
        assert candidate_v1["version"]["version_number"] == 1
        assert candidate_v2["version"]["version_number"] == 2

        # Approving the stale version must not approve the current pending version.
        _approve(state, "acme", baseline["version"]["version_id"])
        stale = _approve(state, "acme", candidate_v1["version"]["version_id"])
        assert stale["current"]["status"] == "pending"
        rollout = state.rollout_snapshot("acme")
        assert rollout["policy_approval"]["candidate_approved"] is False
        assert (
            rollout["policy_approval"]["candidate_version_id"]
            == candidate_v2["version"]["version_id"]
        )

        with pytest.raises(StateError) as exc_info:
            _approve(state, "acme", candidate_v1["version"]["version_id"], decision="reject")
        assert exc_info.value.status_code == 409
        with pytest.raises(StateError) as exc_info:
            _approve(state, "acme", candidate_v2["version"]["version_id"], decision="maybe")
        assert exc_info.value.status_code == 422
        with pytest.raises(StateError) as exc_info:
            state.approve_policy_version(
                "acme",
                version_id=candidate_v2["version"]["version_id"],
                decision="approve",
                note="x" * 501,
            )
        assert exc_info.value.status_code == 422

        _approve(state, "acme", candidate_v2["version"]["version_id"])
        assert state.rollout_snapshot("acme")["policy_approval"]["candidate_approved"] is True
        with pytest.raises(FrozenInstanceError):
            state.get_tenant("acme").policy_versions[0].status = "rejected"  # type: ignore[misc]
    finally:
        state.close()


def test_tenant_isolation_and_direct_state_lookup(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    state = PlatformState(state_db_path=db)
    try:
        state.create_tenant("acme", api_key="cs_durable_secret_key_12345")
        state.create_tenant("beta", api_key="cs_beta_secret_key_67890")
        acme = _register(state, "acme", name="shared_policy", role="candidate")
        beta = _register(state, "beta", name="shared_policy", role="candidate")
        acme_version = acme["version"]["version_id"]
        beta_version = beta["version"]["version_id"]
        assert acme_version != beta_version
        _approve(state, "acme", acme_version)
        assert state.get_tenant("acme").policy_versions[0].status == "approved"
        assert state.get_tenant("beta").policy_versions[0].status == "pending"
        with pytest.raises(StateError) as exc_info:
            state.approve_policy_version("beta", version_id=acme_version, decision="approve")
        assert exc_info.value.status_code == 404
        with pytest.raises(StateError) as exc_info:
            state.approve_policy_version("missing", version_id=acme_version, decision="approve")
        assert exc_info.value.status_code == 404
        acme_auth = state.authenticate_customer("cs_durable_secret_key_12345")
        beta_auth = state.authenticate_customer("cs_beta_secret_key_67890")
        assert acme_auth is not None and acme_auth[0].tenant_id == "acme"
        assert beta_auth is not None and beta_auth[0].tenant_id == "beta"
    finally:
        state.close()

    restored = PlatformState(state_db_path=db)
    try:
        assert restored.authenticate_customer("cs_durable_secret_key_12345")[0].tenant_id == "acme"
        assert restored.authenticate_customer("cs_beta_secret_key_67890")[0].tenant_id == "beta"
        assert (
            restored.get_tenant("acme").policy_versions[0].version_id
            != restored.get_tenant("beta").policy_versions[0].version_id
        )
        assert restored.get_tenant("acme").policy_versions[0].status == "approved"
        assert restored.get_tenant("beta").policy_versions[0].status == "pending"
    finally:
        restored.close()


def test_sqlite_restart_recovery_round_trip(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    key = "cs_durable_secret_key_12345"
    state = PlatformState(state_db_path=db, require_policy_approval=True, rank_timeout_ms=1000)
    try:
        state.create_tenant("acme", api_key=key)
        state.create_tenant("beta", api_key="cs_beta_secret_key_67890", scopes=["read"])
        baseline, candidate = _approved_pair(state, "acme")
        contract = FeatureContract(
            version="v1",
            schema={"age": "float", "tier": "int"},
            max_age_s=60.0,
            name="ranking",
        )
        state.set_feature_contract("acme", contract)
        state.register_catalog_items(
            "acme",
            [
                {"item_id": 1, "embedding": [1.0, 0.0], "uplift": 0.4, "popularity": 2.0},
                {"item_id": 2, "embedding": [0.0, 1.0], "uplift": 0.1, "popularity": 1.0},
            ],
        )
        rank_response = state.rank(state.get_tenant("acme"), {"user_id": "u1", "k": 2})
        assert rank_response["status"] == "ok"
        first_report = state.evaluate_ope_for_tenant("acme", _ope_payload())
        assert first_report["gate"]["passed"] is True
        state.advance_rollout("acme", reason="canary start", actor="admin")
        second_report = state.evaluate_ope_for_tenant("acme", _ope_payload())
        assert second_report["gate"]["passed"] is True
        state.set_kill_switch(tenant_id="beta", engaged=True, reason="maintenance", actor="ops")
        state.set_kill_switch(tenant_id=None, engaged=True, reason="global drill", actor="ops")
        assert state.persistence_status()["enabled"] is True
        assert state.persistence_status()["write_errors"] == 0
        audit_before = state.audit_entries(limit=500)
        assert state.audit_integrity()["valid"] is True
        audit_head = audit_before[-1]
        policy_version_ids = {
            "baseline": baseline["version"]["version_id"],
            "candidate": candidate["version"]["version_id"],
        }
    finally:
        state.close()

    raw_db = Path(db).read_bytes()
    assert key.encode() not in raw_db
    assert b"key_hash" in raw_db
    connection = sqlite3.connect(db)
    try:
        payload_raw = connection.execute(
            "SELECT payload FROM control_plane_snapshot WHERE id = 1"
        ).fetchone()[0]
    finally:
        connection.close()
    snapshot = json.loads(payload_raw)
    assert key not in payload_raw
    acme_snapshot = next(t for t in snapshot["tenants"] if t["tenant_id"] == "acme")
    assert "secret" not in json.dumps(acme_snapshot["keys"]).lower()
    assert acme_snapshot["keys"][0]["key_hash"] == hashlib.sha256(key.encode()).hexdigest()

    restored = PlatformState(state_db_path=db, require_policy_approval=True, rank_timeout_ms=1000)
    try:
        assert restored.authenticate_customer(key) is not None
        assert restored.authenticate_customer("cs_beta_secret_key_67890")[1].scopes == ("read",)
        assert restored.authenticate_customer("wrong") is None
        tenant = restored.get_tenant("acme")
        assert len(tenant.catalog) == 2
        assert tenant.catalog[1].metadata == {}
        assert tenant.contract is not None and tenant.contract.short_hash == contract.short_hash
        # Live feature records are intentionally outside the persisted control-plane scope.
        assert tenant.feature_store.stats()["records"] == 0
        versions = restored.list_policy_versions("acme")
        assert versions["total"] == 2
        assert versions["current"]["baseline"]["version_id"] == policy_version_ids["baseline"]
        assert versions["current"]["candidate"]["version_id"] == policy_version_ids["candidate"]
        assert all(v["status"] == "approved" for v in versions["current"].values())
        assert tenant.policy_version_ids == {
            "baseline_v2": policy_version_ids["baseline"],
            "candidate_v2": policy_version_ids["candidate"],
        }
        assert tenant.role_policy_version_ids == policy_version_ids
        reports = restored.ope_history("acme")["reports"]
        assert [report["report_id"] for report in reports] == [
            first_report["report_id"],
            second_report["report_id"],
        ]
        rollout = restored.rollout_snapshot("acme")
        assert rollout["stage"] == "canary_5"
        assert len(rollout["history"]) == 1
        assert rollout["history"][0]["from_stage"] == "shadow"
        assert rollout["history"][0]["to_stage"] == "canary_5"
        assert rollout["history"][0]["reason"] == "canary start"
        assert rollout["last_gate"] is not None and rollout["last_gate"]["passed"] is True
        assert rollout["rollout_gate_ready"] is True
        assert rollout["policy_approval"]["baseline_approved"] is True
        assert rollout["policy_approval"]["candidate_approved"] is True
        assert tenant.usage.snapshot()["rank_requests"] == 1
        assert restored.get_tenant("beta").kill_switch is True
        assert restored.global_kill_switch is True
        assert restored.global_kill_switch_reason == "global drill"
        audit_after = restored.audit_entries(limit=500)
        assert audit_after == audit_before
        integrity = restored.audit_integrity()
        assert integrity["valid"] is True
        assert integrity["source"] == "sqlite_state"
        assert integrity["state_db"] is True

        # The audit chain continues exactly where the restored head ended.
        continued = restored.audit(actor="ops", action="audit.after_restart")
        assert continued["id"] == audit_head["id"] + 1
        assert continued["prev_hash"] == audit_head["entry_hash"]
        assert restored.audit_integrity()["valid"] is True

        # Approval transitions remain traceable with exact version provenance.
        actions = [entry["action"] for entry in audit_after]
        assert actions.count("policy.register") == 2
        assert actions.count("policy.approve") == 2
        assert "ope.evaluate" in actions and "rollout.advance" in actions
        approval_entries = [entry for entry in audit_after if entry["action"] == "policy.approve"]
        assert {entry["detail"]["version_id"] for entry in approval_entries} == set(
            policy_version_ids.values()
        )
        assert all(entry["detail"]["version_digest"] for entry in approval_entries)
        assert all(entry["actor"] == "admin" for entry in approval_entries)
    finally:
        restored.close()


def test_restart_env_bootstrap_is_idempotent_and_rejects_changed_key(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    env = {"CAUSALSTREAM_API_KEYS": "acme:cs_durable_env_key_12345"}
    state = PlatformState(state_db_path=db)
    try:
        state.create_tenant("acme", api_key="cs_durable_env_key_12345", actor="env_bootstrap")
        state.audit(actor="tester", action="audit.before_restart")
    finally:
        state.close()

    restored = PlatformState(state_db_path=db)
    try:
        # Same env key is accepted as an idempotent bootstrap after restart.
        from causal_stream.state import bootstrap_state_from_env

        bootstrap_state_from_env(restored, env)
        assert [t.tenant_id for t in restored.list_tenants()] == ["acme"]
        assert len(restored.audit_entries()) >= 2
        with pytest.raises(TenantExists):
            bootstrap_state_from_env(
                restored, {"CAUSALSTREAM_API_KEYS": "acme:cs_changed_env_key_99999"}
            )
        tenants_json = json.dumps(
            [
                {
                    "tenant_id": "beta",
                    "api_key": "cs_durable_beta_key_54321",
                    "scopes": ["read"],
                }
            ]
        )
        bootstrap_state_from_env(restored, {"CAUSALSTREAM_TENANTS_JSON": tenants_json})
        assert {t.tenant_id for t in restored.list_tenants()} == {"acme", "beta"}
    finally:
        restored.close()

    second_restart = PlatformState(state_db_path=db)
    try:
        assert {t.tenant_id for t in second_restart.list_tenants()} == {"acme", "beta"}
        assert second_restart.authenticate_customer("cs_durable_beta_key_54321") is not None
    finally:
        second_restart.close()


def test_state_db_env_configuration_and_disabled_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert state_db_path_from_env({}) is None
    assert state_db_path_from_env({"CAUSALSTREAM_STATE_DB_PATH": "  "}) is None
    assert state_db_path_from_env({"CAUSALSTREAM_STATE_DB_PATH": " /tmp/s.db "}) == "/tmp/s.db"
    monkeypatch.delenv("CAUSALSTREAM_STATE_DB_PATH", raising=False)
    in_memory = PlatformState()
    try:
        assert in_memory.persistence_status()["enabled"] is False
        assert in_memory.audit_integrity()["source"] == "memory"
        in_memory.audit(actor="tester", action="in_memory.audit")
        assert in_memory.persistence_status()["revision"] == 0
    finally:
        in_memory.close()

    db = str(tmp_path / "env-state.db")
    monkeypatch.setenv("CAUSALSTREAM_STATE_DB_PATH", f" {db} ")
    persisted = PlatformState()
    try:
        assert persisted.persistence_status()["enabled"] is True
        assert persisted.persistence_status()["path"] == db
        persisted.create_tenant("acme", api_key="cs_env_state_db_key_12345")
        assert persisted.persistence_status()["revision"] >= 1
    finally:
        persisted.close()
    monkeypatch.delenv("CAUSALSTREAM_STATE_DB_PATH", raising=False)
    reloaded = PlatformState(state_db_path=db)
    try:
        assert reloaded.authenticate_customer("cs_env_state_db_key_12345") is not None
    finally:
        reloaded.close()


def test_state_db_rejects_missing_directory_and_corruption(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="directory does not exist"):
        PlatformState(state_db_path=str(tmp_path / "missing" / "state.db"))
    directory_path = tmp_path / "is-a-dir"
    directory_path.mkdir()
    with pytest.raises(ValueError, match="is a directory"):
        PlatformState(state_db_path=str(directory_path))

    db = tmp_path / "state.db"
    state = PlatformState(state_db_path=str(db))
    try:
        state.create_tenant("acme", api_key="cs_corrupt_secret_key_12345")
        state.audit(actor="tester", action="audit.corruption")
    finally:
        state.close()

    connection = sqlite3.connect(db)
    try:
        connection.execute("UPDATE control_plane_snapshot SET checksum = 'deadbeef' WHERE id = 1")
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(ValueError, match="checksum"):
        PlatformState(state_db_path=str(db))


def test_state_db_rejects_tampered_version_and_audit_snapshot(tmp_path: Path) -> None:
    db = tmp_path / "tampered-version.db"
    state = PlatformState(state_db_path=str(db))
    try:
        state.create_tenant("acme", api_key="cs_tamper_secret_key_12345")
        _register(state, "acme", name="cand", role="candidate")
    finally:
        state.close()

    _rewrite_snapshot(
        db,
        lambda payload: payload["tenants"][0]["policy_versions"][0].update(
            {"version_digest": "0" * 64}
        ),
    )
    with pytest.raises(ValueError, match="digest|validation"):
        PlatformState(state_db_path=str(db))

    audit_db = tmp_path / "tampered-audit.db"
    state = PlatformState(state_db_path=str(audit_db))
    try:
        state.create_tenant("acme", api_key="cs_tamper_secret_key_12345")
        state.audit(actor="tester", action="audit.tamper")
    finally:
        state.close()
    _rewrite_snapshot(
        audit_db,
        lambda payload: payload["audit"][-1].update({"actor": "attacker"}),
    )
    with pytest.raises(ValueError, match="audit chain|audit"):
        PlatformState(state_db_path=str(audit_db))


def test_persistence_conflict_and_write_failure_are_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "conflict.db")
    first = PlatformState(state_db_path=db)
    try:
        first.create_tenant("alpha", api_key="cs_alpha_secret_key_12345")
        stale_writer = PlatformState(state_db_path=db)
        try:
            first.create_tenant("beta", api_key="cs_beta_secret_key_67890")
            with pytest.raises(StateError) as exc_info:
                stale_writer.create_tenant("gamma", api_key="cs_gamma_secret_key_24680")
            assert exc_info.value.status_code == 409
            assert stale_writer.persistence_status()["write_errors"] == 1
            assert stale_writer.audit_integrity()["valid"] is False
            assert stale_writer.audit_integrity()["persistence_write_errors"] == 1
        finally:
            stale_writer.close()
    finally:
        first.close()

    reloaded = PlatformState(state_db_path=db)
    try:
        assert {t.tenant_id for t in reloaded.list_tenants()} == {"alpha", "beta"}
        assert reloaded.audit_integrity()["valid"] is True
    finally:
        reloaded.close()

    failure_db = str(tmp_path / "failure.db")
    failing = PlatformState(state_db_path=failure_db)
    try:
        failing.create_tenant("acme", api_key="cs_failure_secret_key_12345")
        good_revision = failing.persistence_status()["revision"]
        assert failing._persistence_store is not None

        def fail_save(_payload: Any, *, expected_revision: int) -> int:
            raise PersistenceError("simulated disk failure")

        monkeypatch.setattr(failing._persistence_store, "save", fail_save)
        with pytest.raises(StateError) as exc_info:
            _register(failing, "acme", name="cand", role="candidate")
        assert exc_info.value.status_code == 503
        assert failing.persistence_status()["write_errors"] == 1
        assert failing.audit_integrity()["valid"] is False
        # The failed mutation is not written to the database; the last good revision remains.
        connection = sqlite3.connect(failure_db)
        try:
            stored_revision = connection.execute(
                "SELECT revision FROM control_plane_snapshot WHERE id = 1"
            ).fetchone()[0]
        finally:
            connection.close()
        assert stored_revision == good_revision
    finally:
        failing.close()

    recovered = PlatformState(state_db_path=failure_db)
    try:
        assert recovered.get_tenant("acme").policy_versions == []
        assert recovered.audit_integrity()["valid"] is True
    finally:
        recovered.close()


def test_overview_and_persisted_audit_do_not_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: overview must not take ``_lock`` while holding ``tenant.lock``.

    A persisted audit holds ``_persistence_lock`` and ``_lock`` while it waits for
    ``tenant.lock``. If ``overview`` holds ``tenant.lock`` and then asks for
    ``_lock`` (through ``rollout_snapshot``/``features_snapshot``), the two
    threads deadlock. Guard ``get_tenant`` to flag any registry lookup made while
    the calling thread already holds the tenant lock, and keep the save slow so
    the overlap is exercised on every run.
    """
    state = PlatformState(state_db_path=str(tmp_path / "lock-order.db"))
    threads: list[threading.Thread] = []
    try:
        state.create_tenant("acme", api_key="cs_lock_order_secret_key_12345")
        original_get_tenant = state.get_tenant
        nested_registry_lookups: list[str] = []

        def guarded_get_tenant(tenant_id: str) -> Any:
            tenant = state._tenants.get(tenant_id)
            if tenant is not None and tenant.lock._is_owned():
                nested_registry_lookups.append(tenant_id)
            return original_get_tenant(tenant_id)

        monkeypatch.setattr(state, "get_tenant", guarded_get_tenant)
        store = state._persistence_store
        assert store is not None
        original_save = store.save

        def slow_save(payload: Any, *, expected_revision: int) -> int:
            time.sleep(0.004)
            return original_save(payload, expected_revision=expected_revision)

        monkeypatch.setattr(store, "save", slow_save)
        errors: list[BaseException] = []
        start = threading.Barrier(10)

        def writer() -> None:
            try:
                start.wait(timeout=5)
                for index in range(40):
                    state.audit(
                        actor="tester", action=f"lock_order.write.{index}", tenant_id="acme"
                    )
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        def reader() -> None:
            try:
                start.wait(timeout=5)
                for _ in range(40):
                    state.overview("acme")
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=writer, daemon=True) for _ in range(5)] + [
            threading.Thread(target=reader, daemon=True) for _ in range(5)
        ]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 20.0
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [thread.name for thread in threads if thread.is_alive()]
        assert nested_registry_lookups == [], (
            f"overview called get_tenant while holding tenant.lock: {nested_registry_lookups}"
        )
        assert alive == [], f"lock-order deadlock: threads still blocked: {alive}"
        assert errors == []
    finally:
        if not any(thread.is_alive() for thread in threads):
            state.close()


def test_state_db_and_jsonl_audit_log_restart_round_trip(tmp_path: Path) -> None:
    db = str(tmp_path / "state.db")
    audit_path = tmp_path / "audit.jsonl"
    state = PlatformState(state_db_path=db, audit_log_path=str(audit_path))
    try:
        state.create_tenant("acme", api_key="cs_combo_secret_key_12345")
        _register(state, "acme", name="cand", role="candidate")
        state.audit(actor="tester", action="audit.combo")
        entries = state.audit_entries()
        assert len(entries) == 3
        assert len(audit_path.read_text(encoding="utf-8").splitlines()) == 3
    finally:
        state.close()

    restored = PlatformState(state_db_path=db, audit_log_path=str(audit_path))
    try:
        assert restored.audit_entries() == entries
        assert restored.audit_integrity()["valid"] is True
        assert restored.audit_integrity()["source"] == "jsonl_file"
        continued = restored.audit(actor="tester", action="audit.combo.after_restart")
        assert continued["id"] == 4
        assert len(audit_path.read_text(encoding="utf-8").splitlines()) == 4
    finally:
        restored.close()

    # Missing JSONL on restart is reconstructed from the verified snapshot chain.
    audit_path.unlink()
    rebuilt = PlatformState(state_db_path=db, audit_log_path=str(audit_path))
    try:
        assert len(rebuilt.audit_entries()) == 4
        assert rebuilt.audit_integrity()["valid"] is True
        assert rebuilt.audit_integrity()["source"] == "jsonl_file"
    finally:
        rebuilt.close()


def test_api_builders_enable_state_db_from_env_and_restart_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "api-state.db")
    monkeypatch.setenv("CAUSALSTREAM_STATE_DB_PATH", db)
    monkeypatch.setenv("CAUSALSTREAM_API_KEYS", "acme:cs_api_restart_key_12345")
    monkeypatch.setenv("CAUSALSTREAM_REQUIRE_POLICY_APPROVAL", "1")
    app = build_customer_app(bootstrap_env=True)
    headers = {"X-API-Key": "cs_api_restart_key_12345"}
    with TestClient(app) as client:
        baseline = client.post(
            "/v1/rankers",
            headers=headers,
            json={"name": "base", "role": "baseline", "uplift_lambda": 0.3},
        )
        assert baseline.status_code == 200, baseline.text
        assert (
            client.post(
                "/v1/rankers/approve",
                headers=headers,
                json={
                    "version_id": baseline.json()["version"]["version_id"],
                    "decision": "approve",
                },
            ).status_code
            == 200
        )
        candidate = client.post(
            "/v1/rankers",
            headers=headers,
            json={"name": "cand", "role": "candidate", "uplift_lambda": 0.5},
        )
        assert candidate.status_code == 200, candidate.text
        assert (
            client.post(
                "/v1/rankers/approve",
                headers=headers,
                json={
                    "version_id": candidate.json()["version"]["version_id"],
                    "decision": "approve",
                },
            ).status_code
            == 200
        )
        before = client.get("/v1/rankers/versions", headers=headers).json()
        assert before["total"] == 2
        assert before["current"]["baseline"]["status"] == "approved"
        assert before["current"]["candidate"]["status"] == "approved"
    app.state.platform.close()

    restarted_app = build_customer_app(bootstrap_env=True)
    try:
        with TestClient(restarted_app) as client:
            after = client.get("/v1/rankers/versions", headers=headers).json()
            assert after["total"] == 2
            assert after["current"] == before["current"]
            assert after["versions"] == before["versions"]
            overview = client.get("/v1/overview", headers=headers)
            assert overview.status_code == 200, overview.text
            assert overview.json()["tenant_id"] == "acme"
    finally:
        restarted_app.state.platform.close()


def test_deferred_auto_rollback_persists_after_lock_release(tmp_path: Path) -> None:
    db = str(tmp_path / "auto-rollback.db")
    state = PlatformState(state_db_path=db, rank_timeout_ms=1000)
    try:
        state.create_tenant("acme", api_key="cs_auto_secret_key_12345")
        state.register_policy(
            "acme",
            name="candidate_v2",
            role="candidate",
            uplift_lambda=0.45,
            mmr_diversity=0.1,
            top_k_retrieve=100,
        )
        state.register_catalog_items(
            "acme",
            [
                {"item_id": item_id, "embedding": [1.0, float(item_id) / 10.0]}
                for item_id in range(1, 7)
            ],
        )
        report = state.evaluate_ope_for_tenant("acme", _ope_payload())
        assert report["gate"]["passed"] is True
        state.advance_rollout("acme", reason="canary")
        tenant = state.get_tenant("acme")
        tenant.drift.set_baseline_ctr(0.6)
        for _ in range(30):
            tenant.drift.record_outcome(label=0, variant="candidate", score=0.95)
        response = state.rank(tenant, {"user_id": "drift-user", "k": 2})
        assert response["auto_rollback_triggered"] is True
        assert tenant.rollout.stage.value == "rolled_back"
        assert state.persistence_status()["write_errors"] == 0
        assert state.audit_integrity()["valid"] is True
    finally:
        state.close()

    restored = PlatformState(state_db_path=db)
    try:
        assert restored.get_tenant("acme").rollout.stage.value == "rolled_back"
        assert any(
            entry["action"] == "rollout.auto_rollback"
            for entry in restored.audit_entries(tenant_id="acme")
        )
        assert restored.audit_integrity()["valid"] is True
    finally:
        restored.close()
