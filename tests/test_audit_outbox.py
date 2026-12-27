"""Tests for the durable tenant-audit mirror outbox and Ops replay routes."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from causal_stream.internal_api import build_ops_app
from causal_stream.outbox import AuditOutbox, OutboxError
from causal_stream.state import PlatformState, StateError


class FakeMirrorStore:
    """Thread-safe in-memory stand-in for TenantScopedStore."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls: list[tuple[str, str, int]] = []
        self.fail_all = False
        self.fail_tenants: set[str] = set()
        self.delay_s = 0.0

    def put(self, tenant_id: str, event_key: str, payload: dict[str, Any]) -> None:
        if self.delay_s:
            time.sleep(self.delay_s)
        with self.lock:
            failing = self.fail_all or tenant_id in self.fail_tenants
            if not failing:
                self.calls.append((tenant_id, event_key, int(payload["id"])))
                self.rows[(tenant_id, event_key)] = dict(payload)
        if failing:
            raise RuntimeError("mirror unavailable")

    def list_recent(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            rows = [
                {"tenant_id": tenant_id, "event_key": key, "payload": dict(payload)}
                for (row_tenant, key), payload in self.rows.items()
                if row_tenant == tenant_id
            ]
        rows.sort(key=lambda row: int(row["payload"]["id"]), reverse=True)
        return rows[:limit]

    def close(self) -> None:
        return None


def _audit_state(
    store: FakeMirrorStore,
    *,
    outbox_path: str | None = None,
    max_attempts: int = 5,
    backoff_s: float = 0.0,
    retention_rows: int = 10_000,
    retention_s: float = 7 * 86_400.0,
) -> PlatformState:
    return PlatformState(
        tenant_audit_store=store,
        audit_outbox_path=outbox_path,
        audit_outbox_max_attempts=max_attempts,
        audit_outbox_base_backoff_s=backoff_s,
        audit_outbox_retention_rows=retention_rows,
        audit_outbox_retention_s=retention_s,
    )


def test_outbox_orders_concurrent_audits_by_audit_id() -> None:
    store = FakeMirrorStore()
    store.delay_s = 0.002
    state = _audit_state(store)
    try:
        errors: list[BaseException] = []

        def worker(index: int) -> None:
            try:
                state.audit(
                    actor="tester",
                    action="alpha.event",
                    tenant_id="alpha",
                    detail={"n": index},
                )
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert not errors
        ids = [row[2] for row in store.calls]
        assert len(ids) == 24
        assert ids == sorted(ids)
        assert len(set(ids)) == 24
        status = state.audit_outbox_status(tenant_id="alpha")
        assert status["pending"] == 0
        assert status["delivered"] == 24
        assert status["dead"] == 0
        assert state.audit_integrity()["valid"] is True
        mirror = state.audit_entries(tenant_id="alpha", limit=100)
        assert [int(row["id"]) for row in mirror] == sorted(ids, reverse=True)
        assert sorted(int(row["detail"]["n"]) for row in mirror) == list(range(24))
    finally:
        state.close()


def test_outbox_failure_fails_closed_until_retry_then_recovers() -> None:
    store = FakeMirrorStore()
    store.fail_tenants.add("alpha")
    state = _audit_state(store, backoff_s=60.0)
    try:
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        status = state.audit_outbox_status(tenant_id="alpha")
        assert status["pending"] == 1
        assert status["delivered"] == 0
        integrity = state.audit_integrity()
        assert integrity["valid"] is False
        assert integrity["tenant_audit_outbox_pending"] == 1
        assert integrity["tenant_audit_outbox_retries"] >= 1
        with pytest.raises(StateError) as exc_info:
            state.audit_entries(tenant_id="alpha")
        assert exc_info.value.status_code == 503
        # Unscoped reads stay on the in-memory hash chain and are not blocked.
        unscoped = state.audit_entries()
        assert any(row["action"] == "alpha.event" for row in unscoped)
        # Retry while the mirror is still down increments retry state, stays fail-closed.
        store.fail_tenants.clear()
        retried = state.retry_audit_outbox(tenant_id="alpha")
        assert retried["delivered"] == 1
        assert retried["outbox"]["pending"] == 0
        assert state.audit_integrity()["valid"] is True
        rows = state.audit_entries(tenant_id="alpha")
        assert [row["action"] for row in rows] == ["alpha.event"]
    finally:
        state.close()


def test_outbox_per_tenant_failure_does_not_block_other_tenants() -> None:
    store = FakeMirrorStore()
    store.fail_tenants.add("alpha")
    state = _audit_state(store, backoff_s=0.0)
    try:
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        state.audit(actor="root", action="beta.event", tenant_id="beta", detail={"n": 2})
        # Beta delivered while alpha was failing; retrying delivers only alpha.
        store.fail_tenants.clear()
        drained = state.retry_audit_outbox()
        assert drained["delivered"] == 1
        assert [row[0] for row in store.calls] == ["beta", "alpha"]
        assert state.audit_integrity()["valid"] is True
        assert len(state.audit_entries(tenant_id="alpha")) == 1
        assert len(state.audit_entries(tenant_id="beta")) == 1
        # With alpha still failing, beta still delivers and is readable.
        store.fail_tenants.add("alpha")
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 3})
        state.audit(actor="root", action="beta.event", tenant_id="beta", detail={"n": 4})
        with pytest.raises(StateError):
            state.audit_entries(tenant_id="alpha")
        beta_rows = state.audit_entries(tenant_id="beta")
        assert [int(row["detail"]["n"]) for row in beta_rows] == [4, 2]
    finally:
        state.close()


def test_outbox_dead_letter_and_explicit_replay(tmp_path: Any) -> None:
    store = FakeMirrorStore()
    store.fail_all = True
    outbox_path = str(tmp_path / "audit-outbox.sqlite3")
    state = _audit_state(store, outbox_path=outbox_path, max_attempts=2, backoff_s=0.0)
    try:
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        retry = state.retry_audit_outbox()
        assert retry["dead_lettered"] == 1
        assert retry["outbox"]["pending"] == 0
        assert retry["outbox"]["dead"] == 1
        assert state.audit_integrity()["valid"] is False
        dead = state.audit_outbox_dead_letters(tenant_id="alpha")
        assert dead["count"] == 1
        assert dead["entries"][0]["attempts"] == 2
        assert "mirror unavailable" in dead["entries"][0]["last_error"]
        with pytest.raises(StateError) as exc_info:
            state.audit_entries(tenant_id="alpha")
        assert exc_info.value.status_code == 503
        # A newer audit must not overtake the unresolved dead-letter row.
        store.fail_all = False
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 2})
        assert store.calls == []
        assert state.audit_outbox_status(tenant_id="alpha")["pending"] == 1
        # A normal retry does not replay dead letters or bypass the ordering block.
        normal = state.retry_audit_outbox()
        assert normal["delivered"] == 0
        assert normal["outbox"]["dead"] == 1
        assert normal["outbox"]["pending"] == 1
        assert store.calls == []
        replay = state.retry_audit_outbox(include_dead=True)
        assert replay["replayed_dead"] == 1
        assert replay["delivered"] == 2
        assert replay["outbox"]["dead"] == 0
        assert replay["outbox"]["pending"] == 0
        assert [int(row[2]) for row in store.calls] == [1, 2]
        assert state.audit_integrity()["valid"] is True
        entries = state.audit_entries(tenant_id="alpha")
        assert sorted(int(row["detail"]["n"]) for row in entries) == [1, 2]
    finally:
        state.close()


def test_outbox_survives_restart_and_drains_pending_rows(tmp_path: Any) -> None:
    outbox_path = str(tmp_path / "durable-outbox.sqlite3")
    store_one = FakeMirrorStore()
    store_one.fail_all = True
    state_one = _audit_state(store_one, outbox_path=outbox_path, max_attempts=5, backoff_s=60.0)
    try:
        state_one.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        state_one.audit(actor="root", action="beta.event", tenant_id="beta", detail={"n": 2})
        assert state_one.audit_outbox_status()["pending"] == 2
        assert state_one.audit_outbox_status()["durable"] is True
    finally:
        state_one.close()
    store_two = FakeMirrorStore()
    state_two = _audit_state(store_two, outbox_path=outbox_path, max_attempts=5, backoff_s=0.0)
    try:
        status = state_two.audit_outbox_status()
        assert status["durable"] is True
        assert status["pending"] == 2
        result = state_two.retry_audit_outbox()
        assert result["delivered"] == 2
        assert [row[0] for row in store_two.calls] == ["alpha", "beta"]
        assert [int(row["detail"]["n"]) for row in state_two.audit_entries(tenant_id="beta")] == [2]
        assert state_two.audit_integrity()["valid"] is True
    finally:
        state_two.close()


def test_outbox_unpersisted_gap_survives_restart_and_fails_closed(
    tmp_path: Any, monkeypatch: Any
) -> None:
    state_db = str(tmp_path / "state.sqlite3")

    def broken_enqueue(rows: Any) -> int:
        raise OutboxError("disk full")

    failing_store = FakeMirrorStore()
    failing_store.fail_all = True
    first = PlatformState(
        tenant_audit_store=failing_store,
        state_db_path=state_db,
        audit_outbox_base_backoff_s=0.0,
    )
    try:
        outbox = first._tenant_audit_outbox
        assert outbox is not None
        monkeypatch.setattr(outbox, "enqueue", broken_enqueue)
        first.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        assert first.audit_integrity()["valid"] is False
        assert first.audit_outbox_status(tenant_id="alpha")["unpersisted"] == 1
    finally:
        first.close()

    reopened_store = FakeMirrorStore()
    reopened = PlatformState(tenant_audit_store=reopened_store, state_db_path=state_db)
    try:
        status = reopened.audit_outbox_status(tenant_id="alpha")
        assert status["unpersisted"] == 1
        assert status["delivered"] == 0
        integrity = reopened.audit_integrity()
        assert integrity["valid"] is False
        assert integrity["tenant_audit_unpersisted"] == 1
        assert integrity["tenant_audit_ok"] is False
        with pytest.raises(StateError) as exc_info:
            reopened.audit_entries(tenant_id="alpha")
        assert exc_info.value.status_code == 503
        assert reopened_store.rows == {}
    finally:
        reopened.close()


def test_outbox_fallback_cannot_overtake_dead_lettered_row(monkeypatch: Any) -> None:
    store = FakeMirrorStore()
    store.fail_all = True
    state = _audit_state(store, max_attempts=1, backoff_s=0.0)
    try:
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        assert state.audit_outbox_status(tenant_id="alpha")["dead"] == 1
        store.fail_all = False
        outbox = state._tenant_audit_outbox
        assert outbox is not None

        def broken_enqueue(rows: Any) -> int:
            raise OutboxError("disk full")

        monkeypatch.setattr(outbox, "enqueue", broken_enqueue)
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 2})
        status = state.audit_outbox_status(tenant_id="alpha")
        assert status["dead"] == 1
        assert status["pending"] == 0
        assert status["unpersisted"] == 1
        # The healthy mirror must not receive newer audit n=2 ahead of dead n=1.
        assert store.calls == []
        assert state.audit_integrity()["valid"] is False
        with pytest.raises(StateError) as exc_info:
            state.audit_entries(tenant_id="alpha")
        assert exc_info.value.status_code == 503
    finally:
        state.close()


def test_outbox_retention_prunes_old_delivered_rows() -> None:
    store = FakeMirrorStore()
    state = _audit_state(store, retention_rows=2, retention_s=3600.0)
    try:
        for index in range(5):
            state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": index})
        status = state.audit_outbox_status(tenant_id="alpha")
        assert status["pending"] == 0
        assert status["dead"] == 0
        assert status["delivered"] == 2
        assert status["total"] == 2
        assert len(store.calls) == 5
        assert state.audit_integrity()["valid"] is True
    finally:
        state.close()


def test_ops_outbox_poll_does_not_amplify_tenant_backlog() -> None:
    store = FakeMirrorStore()
    store.fail_all = True
    state = _audit_state(store, max_attempts=1, backoff_s=0.0)
    app = build_ops_app(state=state, ops_api_key="ops_test_key_123", bootstrap_env=False)
    headers = {"X-Ops-Key": "ops_test_key_123"}
    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        assert state.audit_outbox_status(tenant_id="alpha")["dead"] == 1
        for _ in range(3):
            response = client.get(
                "/v1/ops/audit/outbox", params={"tenant_id": "alpha"}, headers=headers
            )
            assert response.status_code == 200
            assert response.json()["outbox"]["dead"] == 1
            assert response.json()["outbox"]["pending"] == 0
        status = state.audit_outbox_status(tenant_id="alpha")
        assert status["dead"] == 1
        assert status["pending"] == 0
        assert status["total"] == 1
        reads = [
            row
            for row in state.audit_entries(limit=100)
            if row["action"] == "ops.audit.outbox.read"
        ]
        assert len(reads) == 3
        assert all(row["tenant_id"] is None for row in reads)
        assert all(row["detail"]["target_tenant_id"] == "alpha" for row in reads)
    finally:
        state.close()


def test_outbox_enqueue_failure_uses_direct_fallback_and_fails_closed(
    monkeypatch: Any,
) -> None:
    def broken_enqueue(rows: Any) -> int:
        raise OutboxError("disk full")

    # Fallback also fails: the entry is counted as unpersisted and reads fail closed.
    failing_store = FakeMirrorStore()
    failing_store.fail_all = True
    failing_state = _audit_state(failing_store)
    try:
        failing_outbox = failing_state._tenant_audit_outbox
        assert failing_outbox is not None
        monkeypatch.setattr(failing_outbox, "enqueue", broken_enqueue)
        failing_state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        status = failing_state.audit_outbox_status(tenant_id="alpha")
        assert status["pending"] == 0
        assert status["unpersisted"] == 1
        assert status["write_errors"] == 1
        assert failing_state.audit_integrity()["valid"] is False
        with pytest.raises(StateError) as exc_info:
            failing_state.audit_entries(tenant_id="alpha")
        assert exc_info.value.status_code == 503
    finally:
        failing_state.close()

    # Fallback succeeds: the mirror row exists, so tenant reads stay available.
    store = FakeMirrorStore()
    state = _audit_state(store)
    try:
        outbox = state._tenant_audit_outbox
        assert outbox is not None
        monkeypatch.setattr(outbox, "enqueue", broken_enqueue)
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 2})
        status = state.audit_outbox_status(tenant_id="alpha")
        assert status["pending"] == 0
        assert status["unpersisted"] == 0
        assert status["write_errors"] == 1
        assert len(store.calls) == 1
        rows = state.audit_entries(tenant_id="alpha")
        assert [int(row["detail"]["n"]) for row in rows] == [2]
        assert state.audit_integrity()["valid"] is True
    finally:
        state.close()


def test_ops_audit_outbox_routes_and_auth() -> None:
    store = FakeMirrorStore()
    store.fail_all = True
    state = _audit_state(store, max_attempts=2, backoff_s=0.0)
    app = build_ops_app(state=state, ops_api_key="ops_test_key_123", bootstrap_env=False)
    headers = {"X-Ops-Key": "ops_test_key_123"}
    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        assert client.get("/v1/ops/audit/outbox").status_code == 401
        state.audit(actor="root", action="alpha.event", tenant_id="alpha", detail={"n": 1})
        first = client.get("/v1/ops/audit/outbox", headers=headers)
        assert first.status_code == 200
        body = first.json()
        assert body["outbox"]["pending"] == 1
        assert body["dead_letters"]["count"] == 0
        store.fail_all = False
        retry = client.post(
            "/v1/ops/audit/outbox/retry",
            headers=headers,
            json={"tenant_id": "alpha", "include_dead": True},
        )
        assert retry.status_code == 200
        payload = retry.json()
        assert payload["delivered"] == 1
        assert payload["outbox"]["pending"] == 0
        assert payload["outbox"]["dead"] == 0
        actions = [row["action"] for row in state.audit_entries()]
        assert "ops.audit.outbox.retry" in actions
        assert "ops.audit.outbox.read" in actions
        assert state.audit_integrity()["valid"] is True
    finally:
        state.close()


def test_audit_outbox_rejects_empty_keys_at_open() -> None:
    with AuditOutbox(None) as outbox, pytest.raises(OutboxError):
        outbox.enqueue([{"audit_id": 1, "tenant_id": " ", "event_key": "k", "payload": {}}])
    with pytest.raises(OutboxError):
        AuditOutbox("/nonexistent-directory-for-causalstream/outbox.sqlite3")
