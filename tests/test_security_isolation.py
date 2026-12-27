"""Security, tenant-isolation, idempotency and failure-recovery validation tests."""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.internal_api import build_ops_app, generate_totp
from causal_stream.lakehouse import OnlineStoreUnavailable
from causal_stream.state import PlatformState


def _auth(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


def _ops(key: str) -> dict[str, str]:
    return {"X-Ops-Key": key}


def _make_platform() -> PlatformState:
    return PlatformState(rank_timeout_ms=1000.0)


def _ope_payload(**overrides: Any) -> dict[str, Any]:
    n = 8
    payload: dict[str, Any] = {
        "rewards": [1.0, 0.0, 1.0, 0.0] * 2,
        "propensities": [0.5] * n,
        "predicted_rewards": [0.5] * n,
        "action_match": [1.0] * n,
        "baseline_value": 0.5,
        "ece": 0.1,
        "ece_threshold": 0.2,
        "n_bootstrap": 10,
        "refutations": {
            "placebo_passed": True,
            "rcc_passed": True,
            "subset_passed": True,
        },
    }
    payload.update(overrides)
    return payload


def _slate_payload() -> dict[str, Any]:
    return {
        "slates": [[10, 11], [10, 11]],
        "rewards": [[1.0, 0.0], [0.0, 1.0]],
        "pscore_item_position": [[0.5, 0.5], [0.5, 0.5]],
        "target_pscore_item_position": [[0.5, 0.5], [0.5, 0.5]],
        "n_bootstrap": 5,
    }


def _seed_acme_resources(customer: TestClient, key: str) -> dict[str, Any]:
    headers = _auth(key)
    created_item = customer.post(
        "/v1/catalog/items",
        headers=headers,
        json={"items": [{"item_id": 1, "embedding": [1.0, 0.0], "popularity": 1.0}]},
    )
    assert created_item.status_code == 200, created_item.text
    policy = customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    assert policy.status_code == 200, policy.text
    version_id = policy.json()["version"]["version_id"]
    evaluated = customer.post("/v1/ope/evaluate", headers=headers, json=_ope_payload())
    assert evaluated.status_code == 200, evaluated.text
    report_id = evaluated.json()["report_id"]
    key_created = customer.post(
        "/v1/keys", headers=headers, json={"name": "victim-key", "scopes": ["read"]}
    )
    assert key_created.status_code == 200, key_created.text
    return {
        "version_id": version_id,
        "report_id": report_id,
        "key_id": key_created.json()["key"]["key_id"],
    }


def test_customer_route_scope_matrix(api_env) -> None:
    keys = {
        scope: api_env.platform.create_key("acme", name=f"scope-{scope}", scopes=[scope])[1]
        for scope in ("read", "rank", "events", "ope", "features")
    }
    read_key = keys["read"]
    routes: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("GET", "/v1/overview", "read", None),
        ("GET", "/v1/features", "read", None),
        (
            "POST",
            "/v1/features/contract",
            "features",
            {"version": "v1", "schema": {"x": "float"}, "max_age_s": 60.0},
        ),
        (
            "POST",
            "/v1/features/events",
            "features",
            {"events": [{"entity_id": "e1", "event_ts": 1.0, "features": {"x": 1.0}}]},
        ),
        (
            "POST",
            "/v1/features/query",
            "read",
            {"entity_id": "e1", "as_of_ts": 2.0, "mode": "serving"},
        ),
        ("GET", "/v1/catalog/items", "read", None),
        (
            "POST",
            "/v1/catalog/items",
            "admin",
            {"items": [{"item_id": 1, "embedding": [1.0]}]},
        ),
        ("GET", "/v1/rankers", "read", None),
        (
            "POST",
            "/v1/rankers",
            "admin",
            {"name": "candidate_v2", "role": "candidate"},
        ),
        ("GET", "/v1/rankers/versions", "read", None),
        (
            "POST",
            "/v1/rankers/approve",
            "admin",
            {"version_id": "pv_missing", "decision": "approve"},
        ),
        ("POST", "/v1/rank", "rank", {"user_id": "u1", "k": 1}),
        (
            "POST",
            "/v1/events",
            "events",
            {"events": [{"event_type": "impression", "event_id": "scope-imp"}]},
        ),
        ("POST", "/v1/ope/evaluate", "ope", _ope_payload()),
        ("POST", "/v1/ope/slate/evaluate", "ope", _slate_payload()),
        ("GET", "/v1/ope/reports/missing/evidence", "ope", None),
        ("GET", "/v1/ope/logs", "ope", None),
        ("GET", "/v1/ope/history", "ope", None),
        ("GET", "/v1/rollout", "read", None),
        ("POST", "/v1/rollout/advance", "admin", {"reason": "scope-check"}),
        ("POST", "/v1/rollout/rollback", "admin", {"reason": "scope-check"}),
        ("POST", "/v1/rollout/reset", "admin", {"reason": "scope-check"}),
        ("GET", "/v1/keys", "admin", None),
        ("POST", "/v1/keys", "admin", {"name": "scope-check", "scopes": ["read"]}),
        ("DELETE", "/v1/keys/key_missing", "admin", None),
    ]
    for scope, key in keys.items():
        headers = _auth(key)
        for method, path, required, body in routes:
            kwargs: dict[str, Any] = {"headers": headers}
            if body is not None:
                kwargs["json"] = body
            response = api_env.customer.request(method, path, **kwargs)
            if required == scope:
                assert response.status_code != 403, (scope, method, path, response.text)
            else:
                assert response.status_code == 403, (scope, method, path, response.text)

    # An admin key grants every scope.
    admin_headers = _auth(api_env.customer_key)
    assert api_env.customer.get("/v1/keys", headers=admin_headers).status_code == 200
    assert api_env.customer.get("/v1/overview", headers=_auth(read_key)).status_code == 200
    assert (
        api_env.customer.post("/v1/rank", headers=admin_headers, json={"user_id": "u"}).status_code
        == 200
    )


def test_cross_tenant_isolation_on_resources_and_claims(api_env) -> None:
    seeded = _seed_acme_resources(api_env.customer, api_env.customer_key)
    _beta, beta_key = api_env.platform.create_tenant("beta", api_key="cs_beta_security_key_12345")
    beta_headers = _auth(beta_key)

    # Beta sees only its own empty tenant view.
    assert api_env.customer.get("/v1/overview", headers=beta_headers).json()["tenant_id"] == "beta"
    assert api_env.customer.get("/v1/overview", headers=beta_headers).json()["catalog_size"] == 0
    assert (
        api_env.customer.get("/v1/rankers", headers=beta_headers).json()["policies"][0]["name"]
        == "baseline"
    )
    assert (
        api_env.customer.get("/v1/rankers", headers=beta_headers).json()["candidate_policy"] is None
    )
    assert api_env.customer.get("/v1/ope/history", headers=beta_headers).json()["reports"] == []
    assert (
        api_env.customer.get("/v1/features", headers=beta_headers).json()["stats"]["records"] == 0
    )
    assert api_env.customer.get("/v1/catalog/items", headers=beta_headers).json()["total"] == 0

    # Cross-tenant resource identifiers are not visible to beta.
    for method, path, body in (
        ("GET", f"/v1/ope/reports/{seeded['report_id']}/evidence", None),
        (
            "POST",
            "/v1/rankers/approve",
            {"version_id": seeded["version_id"], "decision": "approve"},
        ),
        ("DELETE", f"/v1/keys/{seeded['key_id']}", None),
    ):
        kwargs: dict[str, Any] = {"headers": beta_headers}
        if body is not None:
            kwargs["json"] = body
        response = api_env.customer.request(method, path, **kwargs)
        assert response.status_code == 404, (method, path, response.text)

    # Cross-tenant body claims are denied on every write surface before state changes.
    write_claims: list[tuple[str, str, dict[str, Any]]] = [
        (
            "POST",
            "/v1/features/contract",
            {"tenant_id": "acme", "version": "v1", "schema": {"x": "float"}},
        ),
        (
            "POST",
            "/v1/features/events",
            {
                "tenant_id": "acme",
                "events": [{"entity_id": "e1", "event_ts": 1.0, "features": {"x": 1.0}}],
            },
        ),
        (
            "POST",
            "/v1/features/query",
            {"tenant_id": "acme", "entity_id": "e1", "as_of_ts": 2.0},
        ),
        (
            "POST",
            "/v1/catalog/items",
            {"tenant_id": "acme", "items": [{"item_id": 9, "embedding": [1.0]}]},
        ),
        (
            "POST",
            "/v1/rankers",
            {"tenant_id": "acme", "name": "stolen", "role": "candidate"},
        ),
        (
            "POST",
            "/v1/rankers/approve",
            {"tenant_id": "acme", "version_id": seeded["version_id"], "decision": "approve"},
        ),
        ("POST", "/v1/rank", {"tenant_id": "acme", "user_id": "u1"}),
        (
            "POST",
            "/v1/events",
            {"tenant_id": "acme", "events": [{"event_type": "impression", "event_id": "steal"}]},
        ),
        (
            "POST",
            "/v1/ope/evaluate",
            {"tenant_id": "acme", **{k: v for k, v in _ope_payload().items() if k != "tenant_id"}},
        ),
        (
            "POST",
            "/v1/ope/slate/evaluate",
            {
                "tenant_id": "acme",
                **{k: v for k, v in _slate_payload().items() if k != "tenant_id"},
            },
        ),
        ("POST", "/v1/rollout/advance", {"tenant_id": "acme", "reason": "steal"}),
        ("POST", "/v1/rollout/rollback", {"tenant_id": "acme", "reason": "steal"}),
        ("POST", "/v1/rollout/reset", {"tenant_id": "acme", "reason": "steal"}),
        ("POST", "/v1/keys", {"tenant_id": "acme", "name": "stolen", "scopes": ["read"]}),
    ]
    for method, path, body in write_claims:
        response = api_env.customer.request(method, path, headers=beta_headers, json=body)
        assert response.status_code == 403, (method, path, response.text)

    # Failed cross-tenant claims do not mutate the target tenant.
    acme_tenant = api_env.platform.get_tenant("acme")
    assert len(acme_tenant.policy_versions) == 1
    assert acme_tenant.policy_versions[0].status == "pending"
    assert len(acme_tenant.ope_reports) == 1
    assert len(acme_tenant.catalog) == 1

    # Ops sees both tenants, but customer keys cannot call Ops endpoints.
    assert api_env.ops.get("/v1/ops/tenants", headers=_ops(api_env.ops_key)).json()["total"] == 2
    assert api_env.customer.get("/v1/overview", headers=_ops(api_env.ops_key)).status_code == 401
    assert (
        api_env.customer.get("/v1/overview", headers=_auth(api_env.customer_key)).status_code == 200
    )
    assert api_env.ops.get("/v1/ops/tenants", headers={"X-Ops-Key": beta_key}).status_code == 401


def test_revoked_key_cannot_be_resurrected_by_authentication_race(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, secret = api_env.platform.create_key("acme", name="race-key", scopes=["read"])
    original = api_env.platform.authenticate_customer

    def racing_authenticate(api_key: str):
        result = original(api_key)
        if result is not None and api_key == secret:
            # Simulate a concurrent revoke between authentication lookup and last-used update.
            api_env.platform.revoke_key("acme", record.key_id, actor="race-test")
        return result

    monkeypatch.setattr(api_env.platform, "authenticate_customer", racing_authenticate)
    response = api_env.customer.get("/v1/overview", headers=_auth(secret))
    assert response.status_code == 401, response.text
    assert api_env.platform.get_tenant("acme").keys[record.key_id].revoked_at is not None
    assert api_env.customer.get("/v1/overview", headers=_auth(secret)).status_code == 401


def test_ops_totp_and_key_separation() -> None:
    state = _make_platform()
    _, customer_key = state.create_tenant("acme", api_key="cs_totp_customer_key_12345")
    secret_b32 = base64.b32encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    ops_key = "ops_security_key_123456"
    app = build_ops_app(state, ops_api_key=ops_key, ops_totp_secret=secret_b32, bootstrap_env=False)
    code = generate_totp(secret_b32, timestamp=time.time())
    wrong = "000000" if code != "000000" else "111111"
    with TestClient(app) as ops:
        assert ops.get("/v1/ops/tenants", headers=_ops(ops_key)).status_code == 401
        assert (
            ops.get("/v1/ops/tenants", headers={**_ops(ops_key), "X-Ops-TOTP": wrong}).status_code
            == 401
        )
        assert ops.get("/v1/ops/tenants", headers=_ops(customer_key)).status_code == 401
        assert (
            ops.get(
                "/v1/ops/tenants", headers={"X-Ops-Key": ops_key, "X-Ops-TOTP": code}
            ).status_code
            == 200
        )

    customer_app = build_customer_app(state, bootstrap_env=False)
    with TestClient(customer_app) as customer:
        assert customer.get("/v1/overview", headers=_auth(ops_key)).status_code == 401
        assert customer.get("/v1/overview", headers=_auth(customer_key)).status_code == 200
    state.close()


def test_event_idempotency_replay_and_concurrent_duplicates() -> None:
    state = PlatformState(rank_timeout_ms=1000.0)
    _tenant, _key = state.create_tenant("acme", api_key="cs_idem_key_123456789")
    event_a = {"event_id": "evt-a", "event_type": "impression"}
    event_b = {"event_id": "evt-b", "event_type": "impression"}
    event_c = {"event_id": "evt-c", "event_type": "impression"}

    first = state.ingest_events("acme", [event_a, event_b])
    assert first["accepted"] == 2 and first["duplicates"] == 0
    replay = state.ingest_events("acme", [event_a, event_b])
    assert replay["accepted"] == 0 and replay["duplicates"] == 2
    partial = state.ingest_events("acme", [event_a, event_c])
    assert partial["accepted"] == 1 and partial["duplicates"] == 1
    assert state.get_tenant("acme").usage.snapshot()["events_ingested"] == 3
    in_batch = state.ingest_events("acme", [event_c, event_c])
    assert in_batch["accepted"] == 0 and in_batch["duplicates"] == 2
    assert state.get_tenant("acme").usage.snapshot()["events_ingested"] == 3

    concurrent_event = {"event_id": "evt-concurrent", "event_type": "impression"}
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: state.ingest_events("acme", [concurrent_event]), range(8))
        )
    assert sum(r["accepted"] for r in results) == 1
    assert sum(r["duplicates"] for r in results) == 7
    assert state.get_tenant("acme").usage.snapshot()["events_ingested"] == 4
    state.close()


def test_event_replay_at_quota_is_idempotent() -> None:
    state = PlatformState(rank_timeout_ms=1000.0)
    _tenant, _key = state.create_tenant(
        "acme", api_key="cs_quota_replay_key_123", monthly_event_quota=2
    )
    batch = [
        {"event_id": "q1", "event_type": "impression"},
        {"event_id": "q2", "event_type": "impression"},
    ]
    assert state.ingest_events("acme", batch)["accepted"] == 2
    replay = state.ingest_events("acme", batch)
    assert replay["accepted"] == 0 and replay["duplicates"] == 2
    state.close()


def test_trusted_proxy_disabled_ignores_spoofed_forwarded_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CAUSALSTREAM_TRUST_PROXY_HEADERS", raising=False)
    state = _make_platform()
    _, key = state.create_tenant("acme", api_key="cs_proxy_untrusted_key_1")
    app = build_customer_app(state, bootstrap_env=False)
    with TestClient(app) as customer:
        created = customer.post(
            "/v1/keys",
            headers={**_auth(key), "X-Forwarded-For": "203.0.113.99"},
            json={"name": "spoof-test", "scopes": ["read"]},
        )
        assert created.status_code == 200, created.text
        direct = customer.post(
            "/v1/keys", headers=_auth(key), json={"name": "direct-test", "scopes": ["read"]}
        )
        assert direct.status_code == 200, direct.text
    entries = state.audit_entries(tenant_id="acme", limit=100)
    spoofed = next(e for e in entries if e["detail"].get("name") == "spoof-test")
    assert spoofed["ip"] == "testclient"
    state.close()


def test_cache_outage_and_cache_write_failure_degrade_to_memory() -> None:
    def unavailable_factory(_tenant_id: str):
        raise OnlineStoreUnavailable("cache down")

    state = PlatformState(rank_timeout_ms=1000.0, online_store_factory=unavailable_factory)
    _, key = state.create_tenant("acme", api_key="cs_cache_failure_key_123")
    app = build_customer_app(state, bootstrap_env=False)
    contract = {"version": "v1", "schema": {"x": "float"}, "max_age_s": 600.0}
    as_of = time.time() + 1.0
    with TestClient(app) as customer:
        headers = _auth(key)
        bound = customer.post("/v1/features/contract", headers=headers, json=contract)
        assert bound.status_code == 200, bound.text
        written = customer.post(
            "/v1/features/events",
            headers=headers,
            json={"events": [{"entity_id": "e1", "event_ts": as_of, "features": {"x": 1.5}}]},
        )
        assert written.status_code == 200, written.text
        assert state.get_tenant("acme").online_store_degraded is True
        queried = customer.post(
            "/v1/features/query",
            headers=headers,
            json={"entity_id": "e1", "as_of_ts": as_of, "mode": "serving"},
        )
        assert queried.status_code == 200, queried.text
        assert queried.json()["features"]["x"] == 1.5
    state.close()

    class BrokenCache:
        def put(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("cache write failed")

        def get(self, *_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
            raise RuntimeError("cache read failed")

        def delete(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def close(self) -> None:
            return None

    state2 = PlatformState(
        rank_timeout_ms=1000.0, online_store_factory=lambda _tenant_id: BrokenCache()
    )
    _, key2 = state2.create_tenant("acme", api_key="cs_cache_broken_key_1234")
    app2 = build_customer_app(state2, bootstrap_env=False)
    as_of2 = time.time() + 1.0
    with TestClient(app2) as customer:
        headers = _auth(key2)
        assert (
            customer.post("/v1/features/contract", headers=headers, json=contract).status_code
            == 200
        )
        assert (
            customer.post(
                "/v1/features/events",
                headers=headers,
                json={"events": [{"entity_id": "e1", "event_ts": as_of2, "features": {"x": 2.5}}]},
            ).status_code
            == 200
        )
        assert state2.get_tenant("acme").feature_store.online_store_degraded is True
        queried = customer.post(
            "/v1/features/query",
            headers=headers,
            json={"entity_id": "e1", "as_of_ts": as_of2, "mode": "serving"},
        )
        assert queried.status_code == 200, queried.text
        assert queried.json()["features"]["x"] == 2.5
        assert queried.json()["degraded"] is True
    state2.close()


def test_oversized_and_malformed_payloads_are_rejected(api_env) -> None:
    headers = _auth(api_env.customer_key)
    base = _ope_payload()
    # 2001 x 1 spillover matrix exceeds the bounded matrix limit; rewards length is 8.
    too_many_rows = dict(base, spillover_matrix=[[0.0]] * 2001)
    response = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=too_many_rows)
    assert response.status_code == 422
    bad_spillover = dict(base, spillover_matrix=[[-1.0]])
    assert (
        api_env.customer.post("/v1/ope/evaluate", headers=headers, json=bad_spillover).status_code
        == 422
    )
    bad_causal_width = dict(
        base,
        causal_data={
            "features": [[0.0] * 129 for _ in range(5)],
            "treatment": [1.0] * 5,
            "outcome": [1.0] * 5,
        },
    )
    assert (
        api_env.customer.post(
            "/v1/ope/evaluate", headers=headers, json=bad_causal_width
        ).status_code
        == 422
    )
    bool_causal = dict(
        base,
        causal_data={
            "features": [[True, 0.0] for _ in range(5)],
            "treatment": [1.0] * 5,
            "outcome": [1.0] * 5,
        },
    )
    assert (
        api_env.customer.post("/v1/ope/evaluate", headers=headers, json=bool_causal).status_code
        == 422
    )
    huge_slate = {
        "slates": [[1] * 21],
        "rewards": [[0.0] * 21],
        "pscore_item_position": [[0.5] * 21],
        "target_pscore_item_position": [[0.5] * 21],
    }
    assert (
        api_env.customer.post(
            "/v1/ope/slate/evaluate", headers=headers, json=huge_slate
        ).status_code
        == 422
    )
    malformed = api_env.customer.post(
        "/v1/rank",
        headers={**headers, "Content-Type": "application/json"},
        content=b"{not-json",
    )
    assert malformed.status_code == 422
    oversized_limit = api_env.customer.get("/v1/ope/logs", headers=headers, params={"limit": 5001})
    assert oversized_limit.status_code == 422


def test_audit_log_survives_restart_but_control_plane_does_not(tmp_path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    state1 = PlatformState(rank_timeout_ms=1000.0, audit_log_path=str(audit_path))
    _, key = state1.create_tenant("acme", api_key="cs_audit_restart_key_123")
    app1 = build_customer_app(state1, bootstrap_env=False)
    with TestClient(app1) as customer:
        created = customer.post(
            "/v1/keys", headers=_auth(key), json={"name": "persist-key", "scopes": ["read"]}
        )
        assert created.status_code == 200, created.text
    assert state1.audit_integrity()["valid"] is True
    state1.close()
    assert audit_path.exists() and audit_path.read_text().strip()

    state2 = PlatformState(rank_timeout_ms=1000.0, audit_log_path=str(audit_path))
    integrity = state2.audit_integrity()
    assert integrity["valid"] is True
    assert integrity["source"] == "jsonl_file"
    assert integrity["checked"] >= 2
    # Audit JSONL persists the hash-chained trail, but tenants/keys/policy state remain in-memory.
    assert state2.list_tenants() == []
    assert state2.authenticate_customer(key) is None
    state2.close()
