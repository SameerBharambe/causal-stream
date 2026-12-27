from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest


def _headers(env) -> dict[str, str]:
    return {"X-API-Key": env.customer_key}


def _ops_headers(env) -> dict[str, str]:
    return {"X-Ops-Key": env.ops_key}


def _catalog(n: int = 12, dim: int = 4) -> list[dict[str, Any]]:
    rng = np.random.default_rng(17)
    items = []
    for i in range(n):
        angle = 0.7 * i
        emb = [float(np.cos(angle)), float(np.sin(angle)), float(rng.normal()), float(rng.normal())]
        items.append(
            {
                "item_id": 1000 + i,
                "embedding": emb[:dim],
                "uplift": round(0.1 + 0.06 * i, 4),
                "popularity": float(n - i),
                "metadata": {"slot": i % 4},
            }
        )
    return items


def _seed_catalog(env) -> None:
    resp = env.customer.post(
        "/v1/catalog/items",
        headers=_headers(env),
        json={"items": _catalog()},
    )
    assert resp.status_code == 200, resp.text


def _passing_ope_payload(**overrides: Any) -> dict[str, Any]:
    n = 200
    rewards = [1.0, 1.0, 0.0, 1.0] * (n // 4)
    payload: dict[str, Any] = {
        "rewards": rewards,
        "propensities": [0.5] * n,
        "predicted_rewards": [0.7] * n,
        "action_match": [1.0] * n,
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
    row_count = len(payload["rewards"])
    if "baseline_predicted_rewards" not in payload:
        payload["baseline_predicted_rewards"] = [0.3] * row_count
    if "baseline_action_match" not in payload:
        payload["baseline_action_match"] = [0.2] * row_count
    return payload


def _bind_contract(env, version: str = "v1") -> Any:
    return env.customer.post(
        "/v1/features/contract",
        headers=_headers(env),
        json={
            "version": version,
            "name": "demand",
            "schema": {"demand": "float", "promo": "bool"},
            "transform_spec": {"demand": "log1p"},
            "max_age_s": 60.0,
        },
    )


def _promote_to_prod(env) -> None:
    env.customer.post(
        "/v1/rankers",
        headers=_headers(env),
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    for _ in range(3):
        # Each stage requires a fresh evaluation bound to the current policy/catalog state.
        ope = env.customer.post(
            "/v1/ope/evaluate", headers=_headers(env), json=_passing_ope_payload()
        )
        assert ope.status_code == 200, ope.text
        assert ope.json()["gate"]["passed"] is True
        resp = env.customer.post(
            "/v1/rollout/advance",
            headers=_headers(env),
            json={"reason": "gate passed"},
        )
        assert resp.status_code == 200, resp.text


def test_health_and_customer_auth_required(api_env) -> None:
    health = api_env.customer.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert api_env.customer.get("/v1/overview").status_code == 401
    assert (
        api_env.customer.get("/v1/overview", headers={"X-API-Key": "wrong-key-123456"}).status_code
        == 401
    )
    ok = api_env.customer.get("/v1/overview", headers=_headers(api_env))
    assert ok.status_code == 200 and ok.json()["tenant_id"] == "acme"
    bearer = api_env.customer.get(
        "/v1/overview", headers={"Authorization": f"Bearer {api_env.customer_key}"}
    )
    assert bearer.status_code == 200


def test_customer_and_internal_auth_are_isolated(api_env) -> None:
    for headers in (
        {"Authorization": f"Bearer {api_env.customer_key}"},
        {"X-Ops-Key": api_env.customer_key},
        {"X-API-Key": api_env.customer_key},
    ):
        resp = api_env.ops.get("/v1/ops/tenants", headers=headers)
        assert resp.status_code == 401
    # The reverse direction: an ops key must not authenticate against the customer API.
    assert (
        api_env.customer.get("/v1/overview", headers={"X-API-Key": api_env.ops_key}).status_code
        == 401
    )
    assert (
        api_env.customer.get(
            "/v1/overview", headers={"Authorization": f"Bearer {api_env.ops_key}"}
        ).status_code
        == 401
    )
    ops_ok = api_env.ops.get("/v1/ops/tenants", headers=_ops_headers(api_env))
    assert ops_ok.status_code == 200
    assert ops_ok.json()["total"] == 1


def test_tenant_claim_isolation_and_scoped_keys(api_env) -> None:
    mismatch = api_env.customer.get(
        "/v1/overview", headers=_headers(api_env), params={"tenant_id": "other"}
    )
    assert mismatch.status_code == 200  # GET has no claim body; tenant comes from the key
    assert mismatch.json()["tenant_id"] == "acme"

    rank_mismatch = api_env.customer.post(
        "/v1/rank",
        headers=_headers(api_env),
        json={"tenant_id": "beta", "user_id": "u1", "k": 3},
    )
    assert rank_mismatch.status_code == 403

    beta, beta_key = api_env.platform.create_tenant("beta", api_key="cs_beta_customer_key_67890")
    assert beta.tenant_id == "beta"
    assert (
        api_env.customer.post(
            "/v1/rank",
            headers={"X-API-Key": beta_key},
            json={"tenant_id": "acme", "user_id": "u1", "k": 3},
        ).status_code
        == 403
    )
    assert (
        api_env.customer.get("/v1/overview", headers={"X-API-Key": beta_key}).json()["catalog_size"]
        == 0
    )

    reader_record, reader_secret = api_env.platform.create_key(
        "acme", name="reader", scopes=["read"], actor="test"
    )
    reader_headers = {"X-API-Key": reader_secret}
    assert api_env.customer.get("/v1/overview", headers=reader_headers).status_code == 200
    assert (
        api_env.customer.post(
            "/v1/rank", headers=reader_headers, json={"user_id": "u1"}
        ).status_code
        == 403
    )
    assert api_env.customer.get("/v1/keys", headers=reader_headers).status_code == 403
    assert reader_record.scopes == ("read",)


def test_strict_pydantic_schemas_reject_bad_requests(api_env) -> None:
    headers = _headers(api_env)
    extra = api_env.customer.post(
        "/v1/rank", headers=headers, json={"user_id": "u1", "unexpected": 1}
    )
    assert extra.status_code == 422
    bad_k = api_env.customer.post("/v1/rank", headers=headers, json={"user_id": "u1", "k": 0})
    assert bad_k.status_code == 422
    bad_policy = api_env.customer.post(
        "/v1/rank", headers=headers, json={"user_id": "u1", "exploration_policy": "epsilon"}
    )
    assert bad_policy.status_code == 422
    bad_contract = api_env.customer.post(
        "/v1/features/contract",
        headers=headers,
        json={"version": "v1", "schema": {"x": "decimal"}},
    )
    assert bad_contract.status_code == 422
    bad_catalog = api_env.customer.post(
        "/v1/catalog/items",
        headers=headers,
        json={"items": [{"item_id": 1, "embedding": [1.0], "popularity": -1.0}]},
    )
    assert bad_catalog.status_code == 422
    bad_event = api_env.customer.post(
        "/v1/events", headers=headers, json={"events": [{"event_type": "hover"}]}
    )
    assert bad_event.status_code == 422

    ope_mismatch = _passing_ope_payload()
    ope_mismatch["rewards"] = [1.0, 0.0]
    assert (
        api_env.customer.post("/v1/ope/evaluate", headers=headers, json=ope_mismatch).status_code
        == 422
    )
    ope_zero_prop = _passing_ope_payload()
    ope_zero_prop["propensities"][0] = 0.0
    assert (
        api_env.customer.post("/v1/ope/evaluate", headers=headers, json=ope_zero_prop).status_code
        == 422
    )
    ope_bad_w = _passing_ope_payload(spillover_matrix=[[0.0, 1.0]])
    assert (
        api_env.customer.post("/v1/ope/evaluate", headers=headers, json=ope_bad_w).status_code
        == 422
    )


def test_feature_contract_ingestion_asof_query_and_stale_fallback(api_env) -> None:
    headers = _headers(api_env)
    assert (
        api_env.customer.post(
            "/v1/features/events",
            headers=headers,
            json={"events": [{"entity_id": "store-1", "event_ts": 1.0, "features": {"x": 1}}]},
        ).status_code
        == 409
    )
    contract = _bind_contract(api_env)
    assert contract.status_code == 200, contract.text
    body = contract.json()
    assert body["changed"] is True
    assert len(body["contract_hash"]) == 64
    assert body["contract"]["version"] == "v1"
    assert body["leakage_audit"]["zero_leakage"] is True

    write = api_env.customer.post(
        "/v1/features/events",
        headers=headers,
        json={
            "events": [
                {
                    "entity_id": "store-1",
                    "event_ts": 100.0,
                    "features": {"demand": 10.0, "promo": False},
                },
                {
                    "entity_id": "store-1",
                    "event_ts": 200.0,
                    "features": {"demand": 20.0, "promo": True},
                },
            ]
        },
    )
    assert write.status_code == 200, write.text
    assert write.json()["written"] == 2

    as_of = api_env.customer.post(
        "/v1/features/query",
        headers=headers,
        json={"entity_id": "store-1", "as_of_ts": 150.0, "mode": "as_of"},
    )
    assert as_of.status_code == 200
    assert as_of.json()["features"] == {"demand": 10.0, "promo": 0.0}
    assert as_of.json()["status"] == "ok"

    serving = api_env.customer.post(
        "/v1/features/query",
        headers=headers,
        json={"entity_id": "store-1", "as_of_ts": 250.0, "mode": "serving"},
    )
    assert serving.status_code == 200
    assert serving.json()["features"]["demand"] == 20.0
    assert serving.json()["age_s"] == 50.0

    stale = api_env.customer.post(
        "/v1/features/query",
        headers=headers,
        json={"entity_id": "store-1", "as_of_ts": 270.0, "mode": "serving"},
    )
    assert stale.status_code == 200
    assert stale.json()["status"] == "stale"
    assert stale.json()["degraded"] is True
    assert stale.json()["features"] is None

    snapshot = api_env.customer.get("/v1/features", headers=headers).json()
    assert snapshot["stats"]["records"] == 2
    assert snapshot["leakage_audit"]["zero_leakage"] is True
    assert snapshot["contract"]["max_age_s"] == 60.0

    bad_write = api_env.customer.post(
        "/v1/features/events",
        headers=headers,
        json={
            "events": [
                {
                    "entity_id": "store-1",
                    "event_ts": 300.0,
                    "features": {"demand": 1.0, "extra": 2.0},
                }
            ]
        },
    )
    assert bad_write.status_code == 422

    rebind = _bind_contract(api_env, version="v2")
    assert rebind.status_code == 409


def test_catalog_ranking_exploration_events_and_ope_logs(api_env) -> None:
    headers = _headers(api_env)
    assert (
        api_env.customer.post("/v1/rank", headers=headers, json={"user_id": "u1", "k": 5}).json()[
            "status"
        ]
        == "empty_catalog"
    )
    _seed_catalog(api_env)
    catalog = api_env.customer.get("/v1/catalog/items", headers=headers).json()
    assert catalog["total"] == 12

    greedy = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={"user_id": "u1", "k": 5, "context_features": {"hour": 9.0}},
    )
    assert greedy.status_code == 200, greedy.text
    g = greedy.json()
    assert g["status"] == "ok" and g["degraded"] is False
    assert g["variant"] == "baseline" and g["served_policy"] == "baseline"
    assert g["rollout_stage"] == "shadow"
    assert len(g["items"]) == 5
    assert len({item["item_id"] for item in g["items"]}) == 5
    assert all(item["propensity"] == 1.0 for item in g["items"])
    assert all(item["source"] == "retrieval" for item in g["items"])
    assert [item["position"] for item in g["items"]] == list(range(5))

    explored = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={
            "user_id": "u1",
            "k": 4,
            "exploration_policy": "linucb",
            "user_features": [0.2, -0.4, 0.7],
        },
    )
    assert explored.status_code == 200, explored.text
    ex = explored.json()
    assert ex["logging_policy"] == "linucb"
    props = [item["propensity"] for item in ex["items"]]
    assert all(np.isfinite(p) and 0.02 - 1e-9 <= p <= 1.0 for p in props)

    chosen = ex["items"][0]
    click = api_env.customer.post(
        "/v1/events",
        headers=headers,
        json={
            "events": [
                {
                    "event_id": "evt-1",
                    "request_id": ex["request_id"],
                    "item_id": chosen["item_id"],
                    "event_type": "click",
                    "reward": 1.0,
                }
            ]
        },
    )
    assert click.status_code == 200, click.text
    assert click.json()["accepted"] == 1
    assert click.json()["logged_rewards"] == 1
    duplicate = api_env.customer.post(
        "/v1/events",
        headers=headers,
        json={
            "events": [
                {
                    "event_id": "evt-1",
                    "request_id": ex["request_id"],
                    "item_id": chosen["item_id"],
                    "event_type": "click",
                }
            ]
        },
    )
    assert duplicate.json()["accepted"] == 0 and duplicate.json()["duplicates"] == 1

    logs = api_env.customer.get("/v1/ope/logs", headers=headers).json()
    assert logs["count"] == 1
    row = logs["rows"][0]
    assert row["item_id"] == chosen["item_id"]
    assert row["propensity"] == row["joint_propensity"]
    assert row["position_propensity"] == chosen["propensity"]
    assert row["slate_reward_complete"] is False and row["ope_eligible"] is False
    assert row["reward"] == 1.0

    overview = api_env.customer.get("/v1/overview", headers=headers).json()
    assert overview["requests_total"] >= 2
    assert overview["events_total"] >= 1
    assert overview["incremental_lift"] is None  # no OPE result yet, nothing fabricated
    assert overview["usage"]["billable_units"] >= 1
    assert len(overview["series"]) == 12


def test_ope_gate_rollout_and_rollback_flow(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    register = api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={
            "name": "candidate_v2",
            "role": "candidate",
            "uplift_lambda": 0.5,
            "mmr_diversity": 0.1,
            "top_k_retrieve": 100,
        },
    )
    assert register.status_code == 200, register.text
    registered = register.json()
    assert registered["version"]["version_number"] == 1
    assert registered["version"]["status"] == "pending"
    rankers = api_env.customer.get("/v1/rankers", headers=headers).json()
    assert rankers["candidate_policy"] == "candidate_v2"
    assert len(rankers["policies"]) == 2
    assert rankers["approval_required"] is False
    assert (
        rankers["current_policy_versions"]["candidate"]["version_id"]
        == registered["version"]["version_id"]
    )
    assert len(rankers["policy_versions"]) == 1

    blocked = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "ship it"}
    )
    assert blocked.status_code == 409

    ope = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert ope.status_code == 200, ope.text
    report = ope.json()
    assert report["gate"]["passed"] is True
    assert report["ope"]["ess"] == 200.0
    assert set(report["ope"]["estimators"]) == {"ips", "snips", "dr", "dros", "switch"}
    assert report["ope"]["estimators"]["dros"]["ci_lower"] > 0.5
    assert len(report["report_id"]) > 4

    history = api_env.customer.get("/v1/ope/history", headers=headers).json()
    assert len(history["reports"]) == 1
    rollout = api_env.customer.get("/v1/rollout", headers=headers).json()
    assert rollout["stage"] == "shadow" and rollout["rollout_gate_ready"] is True

    expected = ["canary_5", "canary_25", "prod_100"]
    for index, stage in enumerate(expected):
        if index > 0:
            fresh = api_env.customer.post(
                "/v1/ope/evaluate", headers=headers, json=_passing_ope_payload()
            )
            assert fresh.status_code == 200 and fresh.json()["gate"]["passed"] is True
        adv = api_env.customer.post(
            "/v1/rollout/advance", headers=headers, json={"reason": "gate passed"}
        )
        assert adv.status_code == 200, adv.text
        assert adv.json()["rollout"]["stage"] == stage
        assert adv.json()["rollout"]["last_gate"] is None
        if index == 0:
            stale = api_env.customer.post(
                "/v1/rollout/advance", headers=headers, json={"reason": "reuse old gate"}
            )
            assert stale.status_code == 409
    assert adv.json()["rollout"]["traffic_percent"] == 100.0
    past_prod = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "one more"}
    )
    assert past_prod.status_code == 409

    ranked = api_env.customer.post(
        "/v1/rank", headers=headers, json={"user_id": "u-canary", "k": 3}
    )
    assert ranked.status_code == 200
    assert ranked.json()["variant"] == "candidate"
    assert ranked.json()["served_policy"] == "candidate_v2"
    assert ranked.json()["rollout_stage"] == "prod_100"

    rolled = api_env.customer.post(
        "/v1/rollout/rollback", headers=headers, json={"reason": "manual safety stop"}
    )
    assert rolled.status_code == 200
    assert rolled.json()["rollout"]["stage"] == "rolled_back"
    post_rollback = api_env.customer.post(
        "/v1/rank", headers=headers, json={"user_id": "u-canary", "k": 3}
    )
    assert post_rollback.json()["variant"] == "baseline"
    assert post_rollback.json()["served_policy"] == "baseline"

    cannot_advance = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "retry"}
    )
    assert cannot_advance.status_code == 409
    reset = api_env.customer.post(
        "/v1/rollout/reset", headers=headers, json={"reason": "new experiment"}
    )
    assert reset.status_code == 200
    assert reset.json()["rollout"]["stage"] == "shadow"
    assert reset.json()["rollout"]["last_gate"] is None
    assert (
        api_env.customer.post(
            "/v1/rollout/advance", headers=headers, json={"reason": "no gate now"}
        ).status_code
        == 409
    )


def test_ope_causal_refutations_spillover_and_fail_closed_checks(api_env) -> None:
    headers = _headers(api_env)
    rng = np.random.default_rng(31)
    n = 600
    x = rng.normal(0.0, 1.0, size=(n, 3))
    prop = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.3 * x[:, 1])))
    treat = rng.binomial(1, prop).astype(float)
    spill = rng.uniform(0.0, 0.4, size=n)
    y = (
        1.5 * x[:, 0]
        - 0.8 * x[:, 1]
        + 0.5 * spill
        + (2.0 + 1.2 * x[:, 0]) * treat
        + rng.normal(0, 0.3, size=n)
    )
    payload = _passing_ope_payload(
        baseline_value=0.3,
        refutations=None,
        causal_data={
            "features": x.tolist(),
            "treatment": treat.tolist(),
            "outcome": y.tolist(),
            "spillover_treatment": spill.tolist(),
        },
        n_bootstrap=30,
    )
    resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["causal"]["refutation_passed"] is True
    assert 1.5 < body["causal"]["ate"] < 2.5
    assert body["causal"]["auuc"] > 0.2
    assert body["refutations"] == {
        "placebo_passed": True,
        "rcc_passed": True,
        "subset_passed": True,
    }
    assert body["gate"]["passed"] is True

    # Missing ECE and refutations fail closed.
    failing = _passing_ope_payload(refutations=None)
    failing.pop("ece")
    fail_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=failing)
    assert fail_resp.status_code == 200
    failed = fail_resp.json()["gate"]
    assert failed["passed"] is False
    assert {
        "placebo_refutation",
        "rcc_refutation",
        "subset_refutation",
        "calibration_ece",
    }.issubset(failed["failed_checks"])
    # A failed evaluation replaces last_gate and blocks rollout.
    assert (
        api_env.customer.post(
            "/v1/rollout/advance", headers=headers, json={"reason": "should block"}
        ).status_code
        == 409
    )

    # ESS fail-closed with fewer than min_ess effective samples.
    small = _passing_ope_payload(
        rewards=[1.0, 1.0, 0.0, 1.0] * 12,
        propensities=[0.5] * 48,
        predicted_rewards=[0.7] * 48,
        action_match=[1.0] * 48,
        baseline_value=0.3,
        n_bootstrap=30,
    )
    small_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=small)
    assert small_resp.status_code == 200
    assert "ess" in small_resp.json()["gate"]["failed_checks"]

    # Spillover warning requires cluster aggregation when W has off-diagonal weight.
    n_ope = 200
    w_matrix = np.ones((n_ope, n_ope))
    np.fill_diagonal(w_matrix, 0.0)
    spill_payload = _passing_ope_payload(
        baseline_value=0.3, spillover_matrix=w_matrix.tolist(), n_bootstrap=20
    )
    spill_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=spill_payload)
    assert spill_resp.status_code == 200
    spill_body = spill_resp.json()
    assert spill_body["ope"]["network_interference_warning"] is True
    assert "spillover_handled" in spill_body["gate"]["failed_checks"]

    clustered = _passing_ope_payload(
        baseline_value=0.3,
        spillover_matrix=w_matrix.tolist(),
        clusters=[f"c{i % 20}" for i in range(n_ope)],
        n_bootstrap=20,
    )
    clustered_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=clustered)
    assert clustered_resp.status_code == 200
    clustered_body = clustered_resp.json()
    assert clustered_body["ope"]["cluster_aggregation_applied"] is True
    assert clustered_body["ope"]["n_clusters"] == 20
    assert clustered_body["gate"]["passed"] is True


def test_kill_switch_forces_graceful_fallback(api_env) -> None:
    _seed_catalog(api_env)
    ops_headers = _ops_headers(api_env)
    engage = api_env.ops.post(
        "/v1/ops/kill-switch",
        headers=ops_headers,
        json={"tenant_id": "acme", "engaged": True, "reason": "bad model detected"},
    )
    assert engage.status_code == 200, engage.text
    assert engage.json()["target"] == "acme" and engage.json()["engaged"] is True

    ranked = api_env.customer.post(
        "/v1/rank", headers=_headers(api_env), json={"user_id": "u1", "k": 4}
    )
    assert ranked.status_code == 200
    body = ranked.json()
    assert body["status"] == "kill_switch_fallback"
    assert body["degraded"] is True
    assert "kill switch" in body["degraded_reason"]
    assert len(body["items"]) == 4
    assert all(item["source"] == "fallback" for item in body["items"])
    assert body["serving_model"] == "fallback_popularity"
    assert body["model_version"] == "fallback_popularity_v1"
    assert body["logging_policy_id"] == "fallback:fallback"
    assert body["joint_propensity"] == 1.0
    # Fallback slate is deterministic top-popular (popularity 12, 11, 10, 9).
    assert [item["item_id"] for item in body["items"]] == [1000, 1001, 1002, 1003]
    overview = api_env.customer.get("/v1/overview", headers=_headers(api_env)).json()
    assert overview["kill_switch"]["tenant_engaged"] is True

    disengage = api_env.ops.post(
        "/v1/ops/kill-switch",
        headers=ops_headers,
        json={"tenant_id": "acme", "engaged": False, "reason": "resolved"},
    )
    assert disengage.status_code == 200
    recovered = api_env.customer.post(
        "/v1/rank", headers=_headers(api_env), json={"user_id": "u1", "k": 4}
    ).json()
    assert recovered["status"] == "ok" and recovered["degraded"] is False

    glob = api_env.ops.post(
        "/v1/ops/kill-switch",
        headers=ops_headers,
        json={"engaged": True, "reason": "global incident"},
    )
    assert glob.status_code == 200 and glob.json()["target"] == "global"
    fallback = api_env.customer.post(
        "/v1/rank", headers=_headers(api_env), json={"user_id": "u1", "k": 2}
    ).json()
    assert fallback["status"] == "kill_switch_fallback"
    assert "global kill switch" in fallback["degraded_reason"]
    api_env.ops.post(
        "/v1/ops/kill-switch",
        headers=ops_headers,
        json={"engaged": False, "reason": "global resolved"},
    )
    assert (
        api_env.ops.post(
            "/v1/ops/kill-switch", json={"engaged": True, "reason": "missing auth"}
        ).status_code
        == 401
    )


def test_rate_limit_monthly_quota_and_usage_metering(api_env) -> None:
    rate_tenant, rate_key = api_env.platform.create_tenant(
        "rate-limited", api_key="cs_rate_limited_key_11111", qps_limit=1.0
    )
    assert rate_tenant.qps_limit == 1.0
    h = {"X-API-Key": rate_key}
    first = api_env.customer.post("/v1/rank", headers=h, json={"user_id": "u", "k": 1})
    assert first.status_code == 200
    second = api_env.customer.post("/v1/rank", headers=h, json={"user_id": "u", "k": 1})
    assert second.status_code == 429
    assert "Retry-After" in second.headers

    _quota_tenant, quota_key = api_env.platform.create_tenant(
        "quota-limited", api_key="cs_quota_limited_key_22222", monthly_event_quota=2
    )
    qh = {"X-API-Key": quota_key}
    events = [
        {"event_id": "q1", "event_type": "impression"},
        {"event_id": "q2", "event_type": "impression"},
    ]
    assert (
        api_env.customer.post("/v1/events", headers=qh, json={"events": events}).status_code == 200
    )
    over = api_env.customer.post(
        "/v1/events",
        headers=qh,
        json={"events": [{"event_id": "q3", "event_type": "impression"}]},
    )
    assert over.status_code == 429
    usage = _quota_tenant.usage.snapshot(_quota_tenant.monthly_event_quota)
    assert usage["events_ingested"] == 2
    assert usage["monthly_event_remaining"] == 0
    assert usage["billable_units"] == 2


def test_api_key_lifecycle_and_hashed_storage(api_env) -> None:
    headers = _headers(api_env)
    listed = api_env.customer.get("/v1/keys", headers=headers)
    assert listed.status_code == 200
    data = listed.json()
    assert data["count"] == 1
    assert "secret" not in listed.text
    assert "key_hash" not in listed.text
    default_key_id = data["keys"][0]["key_id"]
    assert data["keys"][0]["prefix"].startswith("cs_test_")
    assert data["keys"][0]["last4"] == "2345"

    created = api_env.customer.post(
        "/v1/keys", headers=headers, json={"name": "ci-reader", "scopes": ["read"]}
    )
    assert created.status_code == 200, created.text
    created_body = created.json()
    secret = created_body["secret"]
    key_id = created_body["key"]["key_id"]
    assert secret.startswith("cs_live_")
    assert secret not in str(created_body["key"])
    record = api_env.platform.get_tenant("acme").keys[key_id]
    assert record.key_hash == hashlib.sha256(secret.encode()).hexdigest()
    assert record.key_hash != secret
    assert "secret" not in str(record.as_dict()) and "key_hash" not in str(record.as_dict())

    new_headers = {"X-API-Key": secret}
    assert api_env.customer.get("/v1/overview", headers=new_headers).status_code == 200
    assert (
        api_env.customer.post("/v1/rank", headers=new_headers, json={"user_id": "u"}).status_code
        == 403
    )
    revoked = api_env.customer.delete(f"/v1/keys/{key_id}", headers=headers)
    assert revoked.status_code == 200 and revoked.json()["key"]["revoked"] is True
    assert api_env.customer.get("/v1/overview", headers=new_headers).status_code == 401
    # The last active admin key cannot be revoked.
    last_admin = api_env.customer.delete(f"/v1/keys/{default_key_id}", headers=headers)
    assert last_admin.status_code == 409
    assert api_env.customer.delete("/v1/keys/key_missing", headers=headers).status_code == 404


def test_timeout_fallback_and_zero_vector_cold_start(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    timeout = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={"user_id": "u1", "k": 3, "timeout_ms": 0.000001},
    )
    assert timeout.status_code == 200, timeout.text
    t = timeout.json()
    assert t["status"] == "timeout_fallback"
    assert t["degraded"] is True
    assert all(item["source"] == "fallback" for item in t["items"])
    assert [item["item_id"] for item in t["items"]] == [1000, 1001, 1002]

    cold = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={"user_id": "u1", "k": 4, "user_embedding": [0.0, 0.0, 0.0, 0.0]},
    )
    assert cold.status_code == 200
    c = cold.json()
    assert c["status"] == "ok"
    assert c["cold_start"] is True
    assert c["embedding_source"] == "request"
    assert all(item["source"] == "cold_start" for item in c["items"])

    derived = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={"user_id": "u1", "k": 3, "context_features": {"hour": 12.0}},
    )
    assert derived.json()["embedding_source"] == "hashed_fallback"
    assert derived.json()["cold_start"] is False


def test_auto_rollback_on_drift_after_canary(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.45},
    )
    ope = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert ope.json()["gate"]["passed"] is True
    adv = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "start canary"}
    )
    assert adv.json()["rollout"]["stage"] == "canary_5"

    tenant = api_env.platform.get_tenant("acme")
    tenant.drift.set_baseline_ctr(0.6)
    for _ in range(30):
        tenant.drift.record_outcome(label=0, variant="candidate", score=0.95)
    drift = tenant.drift.evaluate()
    assert drift.rollback_recommended is True
    codes = {a.code for a in drift.alerts}
    assert {"ece_regression", "ctr_drop"}.issubset(codes)

    ranked = api_env.customer.post(
        "/v1/rank", headers=headers, json={"user_id": "drift-user", "k": 2}
    )
    assert ranked.status_code == 200, ranked.text
    body = ranked.json()
    assert body["auto_rollback_triggered"] is True
    assert body["rollout_stage"] == "rolled_back"
    assert tenant.rollout.stage.value == "rolled_back"
    audit = api_env.platform.audit_entries(tenant_id="acme")
    assert any(e["action"] == "rollout.auto_rollback" for e in audit)
    assert any(e["code"] == "auto_rollback" for e in api_env.platform.global_alerts)


def test_ops_tenants_and_audit_export(api_env) -> None:
    ops_headers = _ops_headers(api_env)
    tenants = api_env.ops.get("/v1/ops/tenants", headers=ops_headers)
    assert tenants.status_code == 200
    body = tenants.json()
    assert body["total"] == 1
    summary = body["tenants"][0]
    assert summary["tenant_id"] == "acme"
    assert "key_hash" not in str(body) and "cs_test_customer_key" not in str(body)
    assert summary["qps_limit"] == 25.0
    assert summary["rollout"]["stage"] == "shadow"
    assert "drift" in summary and "usage" in summary

    detail = api_env.ops.get("/v1/ops/tenants/acme", headers=ops_headers)
    assert detail.status_code == 200 and detail.json()["tenant_id"] == "acme"
    assert api_env.ops.get("/v1/ops/tenants/ghost", headers=ops_headers).status_code == 404

    created = api_env.ops.post(
        "/v1/ops/tenants",
        headers=ops_headers,
        json={
            "tenant_id": "beta",
            "name": "Beta Co",
            "region": "eu-west-1",
            "qps_limit": 5.0,
            "monthly_event_quota": 100,
            "storage_mb": 256,
        },
    )
    assert created.status_code == 200, created.text
    created_body = created.json()
    assert created_body["tenant"]["tenant_id"] == "beta"
    assert created_body["api_key"].startswith("cs_live_")
    assert created_body["tenant"]["region"] == "eu-west-1"
    assert (
        api_env.ops.post(
            "/v1/ops/tenants", headers=ops_headers, json={"tenant_id": "beta"}
        ).status_code
        == 409
    )
    beta_key = created_body["api_key"]
    assert (
        api_env.customer.get("/v1/overview", headers={"X-API-Key": beta_key}).json()["tenant_id"]
        == "beta"
    )

    audit_json = api_env.ops.get("/v1/ops/audit", headers=ops_headers)
    assert audit_json.status_code == 200
    entries = audit_json.json()["entries"]
    actions = {e["action"] for e in entries}
    assert "tenant.create" in actions
    assert "ops.tenants.list" in actions
    assert "ops.audit.export" in actions  # export access is logged before the snapshot is taken

    csv_resp = api_env.ops.get("/v1/ops/audit", headers=ops_headers, params={"format": "csv"})
    assert csv_resp.status_code == 200
    assert csv_resp.headers["content-type"].startswith("text/csv")
    assert "attachment; filename=" in csv_resp.headers["content-disposition"]
    lines = csv_resp.text.strip().splitlines()
    assert lines[0].startswith("id,time,actor,action,tenant_id,resource,detail,ip")
    assert len(lines) >= 3

    glob = api_env.ops.post(
        "/v1/ops/kill-switch",
        headers=ops_headers,
        json={"engaged": True, "reason": "maintenance"},
    )
    assert glob.status_code == 200
    assert api_env.platform.global_kill_switch is True
    after = api_env.ops.get("/v1/ops/audit", headers=ops_headers).json()["entries"]
    assert any(e["action"] == "ops.kill_switch" for e in after)


def test_large_catalog_exploration_and_leak_free_ope_rows(api_env) -> None:
    headers = _headers(api_env)
    seeded = api_env.customer.post(
        "/v1/catalog/items", headers=headers, json={"items": _catalog(n=80)}
    )
    assert seeded.status_code == 200, seeded.text
    ranked = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={
            "user_id": "large-catalog-user",
            "k": 5,
            "exploration_policy": "linucb",
            "timeout_ms": 1000,
        },
    )
    assert ranked.status_code == 200, ranked.text
    body = ranked.json()
    assert body["status"] == "ok"
    assert len(body["items"]) == 5
    assert all(0.0 < item["propensity"] <= 1.0 for item in body["items"])
    first = body["items"][0]
    event = api_env.customer.post(
        "/v1/events",
        headers=headers,
        json={
            "events": [
                {
                    "event_id": "evt-large-1",
                    "request_id": body["request_id"],
                    "item_id": first["item_id"],
                    "event_type": "click",
                }
            ]
        },
    )
    assert event.status_code == 200 and event.json()["logged_rewards"] == 1
    logs = api_env.customer.get("/v1/ope/logs", headers=headers).json()
    row = next(r for r in logs["rows"] if r["decision_id"] == body["request_id"])
    # The direct-method prediction must come from decision-time ctr_pred, never from the reward.
    assert abs(row["predicted_reward"] - first["ctr_pred"]) < 1e-6
    assert row["action_match"] in {0.0, 1.0}
    assert row["target_policy_name"] == body["served_policy"]
    assert row["baseline_predicted_reward"] is not None
    assert 0.0 <= row["baseline_action_match"] <= 1.0
    assert row["fallback"] is False


def test_gate_bound_to_policy_state(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    ope = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert ope.json()["gate"]["passed"] is True
    assert api_env.customer.get("/v1/rollout", headers=headers).json()["rollout_gate_ready"] is True
    changed = api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "baseline_v2", "role": "baseline", "uplift_lambda": 0.2},
    )
    assert changed.status_code == 200, changed.text
    rollout = api_env.customer.get("/v1/rollout", headers=headers).json()
    assert rollout["last_gate"] is None
    assert rollout["rollout_gate_ready"] is False
    blocked = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "stale gate"}
    )
    assert blocked.status_code == 409


def test_timeout_fallback_records_latency_drift(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    resp = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={"user_id": "timeout-user", "k": 3, "timeout_ms": 0.000001},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "timeout_fallback" and body["degraded"] is True
    tenant = api_env.platform.get_tenant("acme")
    drift = tenant.drift.evaluate()
    assert drift.latency_p99_ms is not None
    assert tenant.latency.snapshot()["count"] >= 1


def test_computed_dml_refutations_cannot_be_overridden(api_env) -> None:
    headers = _headers(api_env)
    # Deterministic small sample where the computed placebo refutation fails.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 2))
    treatment = rng.binomial(1, 0.5, size=6).astype(float)
    outcome = 2.0 * treatment + rng.normal(size=6)
    payload = _passing_ope_payload(
        baseline_value=0.5,
        n_bootstrap=10,
        seed=0,
        causal_data={
            "features": x.tolist(),
            "treatment": treatment.tolist(),
            "outcome": outcome.tolist(),
        },
        refutations={"placebo_passed": True, "rcc_passed": True, "subset_passed": True},
    )
    resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["causal"]["refutation_passed"] is False
    assert isinstance(body["causal"]["qini"], float)
    assert body["refutations_source"] == "computed"
    assert body["refutations"]["placebo_passed"] is False
    assert body["gate"]["passed"] is False
    assert "placebo_refutation" in body["gate"]["failed_checks"]


def test_strict_refutation_mode_rejects_caller_booleans(api_env) -> None:
    headers = _headers(api_env)
    api_env.platform.require_computed_refutations = True
    resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refutations_source"] == "rejected_caller"
    assert body["refutations"] is None
    assert body["gate"]["passed"] is False
    assert {
        "placebo_refutation",
        "rcc_refutation",
        "subset_refutation",
    }.issubset(body["gate"]["failed_checks"])


def test_ope_position_bias_report(api_env) -> None:
    headers = _headers(api_env)
    payload = _passing_ope_payload(
        baseline_value=0.5,
        n_bootstrap=10,
        position_bias={
            "clicks_by_position": [50.0, 20.0, 10.0],
            "impressions_by_position": [100.0, 100.0, 100.0],
        },
    )
    resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    pbm = body["position_bias"]
    assert len(pbm["examination"]) == 3
    assert pbm["examination"][0] >= pbm["examination"][1] >= pbm["examination"][2]
    assert pbm["raw_ctr"] == [0.5, 0.2, 0.1]
    assert abs(pbm["debiased_ctr"][0] - 0.5 / pbm["examination"][0]) < 1e-4
    assert body["gate"]["passed"] is True

    bad = _passing_ope_payload(
        position_bias={
            "clicks_by_position": [1.0],
            "impressions_by_position": [1.0, 2.0],
        }
    )
    assert api_env.customer.post("/v1/ope/evaluate", headers=headers, json=bad).status_code == 422


def test_feature_batch_is_atomic_and_watermark_tracks_max(api_env) -> None:
    headers = _headers(api_env)
    assert _bind_contract(api_env).status_code == 200
    rejected = False
    try:
        api_env.platform.write_features(
            "acme",
            [
                {"entity_id": "e1", "event_ts": 100.0, "features": {"demand": 1.0, "promo": False}},
                {
                    "entity_id": "e2",
                    "event_ts": 200.0,
                    "features": {"demand": "bad", "promo": False},
                },
            ],
        )
    except ValueError:
        rejected = True
    assert rejected
    snap = api_env.customer.get("/v1/features", headers=headers).json()
    assert snap["stats"]["records"] == 0
    assert snap["watermark_event_ts"] is None

    written = api_env.customer.post(
        "/v1/features/events",
        headers=headers,
        json={
            "events": [
                {"entity_id": "e1", "event_ts": 100.0, "features": {"demand": 1.0, "promo": False}},
                {"entity_id": "e2", "event_ts": 250.0, "features": {"demand": 2.0, "promo": True}},
            ]
        },
    )
    assert written.status_code == 200, written.text
    snap = api_env.customer.get("/v1/features", headers=headers).json()
    assert snap["stats"]["records"] == 2
    assert snap["watermark_event_ts"] == 250.0
    assert snap["watermark"] is not None
    assert snap["watermark_lag_s"] is not None
    assert snap["watermark_lag_exceeded"] is True


def test_event_batch_is_atomic_for_idempotency(api_env) -> None:
    from causal_stream.state import StateError

    ok_event = {"event_id": "evt-atomic-1", "event_type": "impression"}
    rejected = False
    try:
        api_env.platform.ingest_events("acme", [ok_event, {"event_type": "hover"}])
    except StateError:
        rejected = True
    assert rejected
    result = api_env.platform.ingest_events("acme", [ok_event])
    assert result["accepted"] == 1 and result["duplicates"] == 0


def test_candidate_registration_during_canary_does_not_mutate(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    ope = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert ope.json()["gate"]["passed"] is True
    adv = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "start canary"}
    )
    assert adv.json()["rollout"]["stage"] == "canary_5"
    blocked = api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v3", "role": "candidate", "uplift_lambda": 0.5},
    )
    assert blocked.status_code == 409
    rankers = api_env.customer.get("/v1/rankers", headers=headers).json()
    names = {p["name"] for p in rankers["policies"]}
    assert names == {"baseline", "candidate_v2"}
    assert rankers["candidate_policy"] == "candidate_v2"


def test_redis_online_store_is_tenant_scoped(api_env, monkeypatch) -> None:
    from causal_stream.lakehouse import RedisOnlineStore
    from causal_stream.state import online_store_from_env

    shared: dict[str, str] = {}
    captured: list[str] = []

    class FakeRedis:
        def ping(self) -> bool:
            return True

        def set(self, key: str, value: str, ex: int | None = None) -> bool:
            shared[key] = value
            return True

        def get(self, key: str) -> str | None:
            return shared.get(key)

        def delete(self, key: str) -> int:
            return 1 if shared.pop(key, None) is not None else 0

        def close(self) -> None:
            return None

    class CapturingRedisStore(RedisOnlineStore):
        def __init__(
            self,
            url: str | None = None,
            *,
            client=None,
            prefix: str = "causalstream:features:",
            socket_timeout_s: float = 0.25,
        ) -> None:
            captured.append(prefix)
            super().__init__(
                url=url,
                client=client if client is not None else FakeRedis(),
                prefix=prefix,
                socket_timeout_s=socket_timeout_s,
            )

    monkeypatch.setattr("causal_stream.lakehouse.RedisOnlineStore", CapturingRedisStore)
    api_env.platform.online_store_factory = online_store_from_env(
        {"CAUSALSTREAM_REDIS_URL": "redis://fake"}
    )
    _, beta_key = api_env.platform.create_tenant("beta", api_key="cs_beta_online_key_123")
    beta_headers = {"X-API-Key": beta_key}
    contract_payload = {
        "version": "v1",
        "name": "demand",
        "schema": {"demand": "float", "promo": "bool"},
        "transform_spec": {"demand": "log1p"},
        "max_age_s": 60.0,
    }
    for hdr in (_headers(api_env), beta_headers):
        bound = api_env.customer.post("/v1/features/contract", headers=hdr, json=contract_payload)
        assert bound.status_code == 200, bound.text
    for hdr, demand in ((_headers(api_env), 1.0), (beta_headers, 9.0)):
        written = api_env.customer.post(
            "/v1/features/events",
            headers=hdr,
            json={
                "events": [
                    {
                        "entity_id": "e1",
                        "event_ts": 100.0,
                        "features": {"demand": demand, "promo": False},
                    }
                ]
            },
        )
        assert written.status_code == 200, written.text
    acme_read = api_env.customer.post(
        "/v1/features/query",
        headers=_headers(api_env),
        json={"entity_id": "e1", "as_of_ts": 110.0, "mode": "serving"},
    ).json()
    beta_read = api_env.customer.post(
        "/v1/features/query",
        headers=beta_headers,
        json={"entity_id": "e1", "as_of_ts": 110.0, "mode": "serving"},
    ).json()
    assert acme_read["features"]["demand"] == 1.0
    assert beta_read["features"]["demand"] == 9.0
    assert len(captured) == 2 and captured[0] != captured[1]
    assert "acme" in captured[0] and "beta" in captured[1]
    assert len(shared) == 2
    assert all(
        key.startswith("causalstream:features:acme:")
        or key.startswith("causalstream:features:beta:")
        for key in shared
    )


def test_ope_gate_requires_paired_baseline_and_reports_diagnostics(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    legacy = _passing_ope_payload()
    legacy.pop("baseline_predicted_rewards")
    legacy.pop("baseline_action_match")
    legacy_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=legacy)
    assert legacy_resp.status_code == 200, legacy_resp.text
    legacy_body = legacy_resp.json()
    assert legacy_body["gate"]["passed"] is False
    assert "paired_baseline" in legacy_body["gate"]["failed_checks"]
    assert legacy_body["ope"]["baseline_source"] == "caller_scalar"
    assert "support" in legacy_body["ope"] and "sensitivity" in legacy_body["ope"]
    assert legacy_body["ope"]["paired"]["dros"]["paired"] is False

    paired = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert paired.status_code == 200, paired.text
    paired_body = paired.json()
    assert paired_body["gate"]["passed"] is True, paired_body["gate"]
    ope = paired_body["ope"]
    assert ope["baseline_source"] == "paired_data"
    assert ope["paired"]["dros"]["paired"] is True
    assert ope["paired"]["dros"]["difference"] > 0.0
    assert ope["support"]["max_weight_raw"] == 2.0
    assert ope["support"]["support_violations"] == 0
    assert ope["sensitivity"]["clipping"]
    assert ope["sensitivity"]["shrinkage"]
    overview = api_env.customer.get("/v1/overview", headers=headers).json()
    assert overview["incremental_lift"] is not None
    assert overview["incremental_lift_estimator"] == "dros_paired"

    strict = _passing_ope_payload(min_practical_gain=0.9)
    strict_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=strict)
    assert strict_resp.status_code == 200
    assert "paired_ci_lower_above_threshold" in strict_resp.json()["gate"]["failed_checks"]

    low_overlap = _passing_ope_payload(action_match=[0.1] * 200)
    low_resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=low_overlap)
    assert low_resp.status_code == 200
    low_body = low_resp.json()
    assert low_body["ope"]["support"]["overlap_fraction"] == 0.1
    assert "overlap_support" in low_body["gate"]["failed_checks"]


def test_feature_bitemporal_query_and_rank_logging_provenance(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    candidate = api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    assert candidate.status_code == 200, candidate.text
    bound = api_env.customer.post(
        "/v1/features/contract",
        headers=headers,
        json={
            "version": "v2",
            "name": "demand",
            "schema": {"demand": "float", "promo": "bool"},
            "transform_spec": {"demand": "log1p"},
            "dependencies": {"source": "orders", "revision": "v1"},
            "max_age_s": 60.0,
        },
    )
    assert bound.status_code == 200, bound.text
    written = api_env.customer.post(
        "/v1/features/events",
        headers=headers,
        json={
            "events": [
                {
                    "entity_id": "e1",
                    "event_ts": 100.0,
                    "ingested_at": 1000.0,
                    "available_at": 2000.0,
                    "features": {"demand": 4.0, "promo": True},
                }
            ]
        },
    )
    assert written.status_code == 200, written.text
    early = api_env.customer.post(
        "/v1/features/query",
        headers=headers,
        json={
            "entity_id": "e1",
            "as_of_ts": 100.0,
            "knowledge_ts": 1500.0,
            "mode": "as_of",
        },
    )
    assert early.status_code == 200
    assert early.json()["status"] == "missing" and early.json()["features"] is None
    available = api_env.customer.post(
        "/v1/features/query",
        headers=headers,
        json={
            "entity_id": "e1",
            "as_of_ts": 100.0,
            "knowledge_ts": 2000.0,
            "mode": "as_of",
        },
    )
    assert available.status_code == 200
    available_body = available.json()
    assert available_body["status"] == "ok"
    assert available_body["features"]["demand"] == 4.0
    assert available_body["ingested_at"] == 1000.0
    assert available_body["available_at"] == 2000.0
    assert available_body["knowledge_ts"] == 2000.0

    ranked = api_env.customer.post(
        "/v1/rank",
        headers=headers,
        json={
            "user_id": "provenance-user",
            "k": 3,
            "user_features": [0.2, -0.4],
            "exploration_policy": "linucb",
        },
    )
    assert ranked.status_code == 200, ranked.text
    body = ranked.json()
    assert body["serving_model"] == "two_stage_causal_numpy_reranker"
    assert body["model_version"] == "0.2.0"
    assert body["feature_contract_hash"] == bound.json()["contract_hash"][:12]
    assert "logging_policy_id" in body
    assert 0.0 < body["joint_propensity"] <= 1.0
    first = body["items"][0]
    click = api_env.customer.post(
        "/v1/events",
        headers=headers,
        json={
            "events": [
                {
                    "event_type": "click",
                    "request_id": body["request_id"],
                    "item_id": first["item_id"],
                    "timestamp": 5000.0,
                }
            ]
        },
    )
    assert click.status_code == 200, click.text
    logs = api_env.customer.get("/v1/ope/logs", headers=headers).json()
    row = next(r for r in logs["rows"] if r["decision_id"] == body["request_id"])
    assert row["position"] == 0
    assert row["reward_timestamp"] == 5000.0
    assert row["logging_policy_version"] == 1
    assert row["policy_config_hash"]
    assert row["feature_contract_hash"] == bound.json()["contract_hash"][:12]
    assert row["model_version"] == "0.2.0"
    assert row["eligible_candidate_count"] == 12
    assert row["target_policy_name"] == "candidate_v2"
    assert row["baseline_policy_name"] == "baseline"
    assert row["action_match"] in {0.0, 1.0}
    assert isinstance(row["baseline_predicted_reward"], float)
    assert row["baseline_action_match"] in {0.0, 1.0}
    assert row["fallback"] is False


def test_ope_segments_influence_and_evidence_bundle(api_env) -> None:
    headers = _headers(api_env)
    _seed_catalog(api_env)
    registered = api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    assert registered.status_code == 200
    payload = _passing_ope_payload(
        switch_threshold=2.5,
        min_ess_fraction=0.5,
        segments=["new", "returning"] * 100,
        min_segment_size=50,
        max_segment_regression=0.0,
    )
    evaluated = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=payload)
    assert evaluated.status_code == 200, evaluated.text
    report = evaluated.json()
    assert report["gate"]["passed"] is True
    checks = {check["name"]: check for check in report["gate"]["checks"]}
    assert checks["segment_safety"]["passed"] is True
    ope = report["ope"]
    assert ope["switch_threshold"] == 2.5
    assert ope["ess_fraction"] == pytest.approx(1.0)
    assert "switch" in ope["estimators"]
    assert set(ope["influence"]) == {"ips", "snips", "dr", "dros", "switch"}
    assert [segment["segment"] for segment in ope["segments"]] == ["new", "returning"]
    assert report["segments_supplied"] is True
    assert report["max_segment_regression"] == 0.0
    assert report["input_digest"] and len(report["input_digest"]) == 64
    assert isinstance(report["audit_id"], int)
    assert report["policy_snapshot"]["candidate"]["name"] == "candidate_v2"
    assert report["policy_snapshot"]["baseline"]["name"] == "baseline"
    assert report["policy_versions"]["candidate"]["version_number"] == 1
    assert report["approval_required"] is False
    assert report["evaluator_version"]

    evidence = api_env.customer.get(
        f"/v1/ope/reports/{report['report_id']}/evidence", headers=headers
    )
    assert evidence.status_code == 200, evidence.text
    bundle = evidence.json()
    assert bundle["report_id"] == report["report_id"]
    assert "evaluation" not in bundle
    assert bundle["binding"]["audit_id"] == report["audit_id"]
    assert bundle["audit_trail_complete"] is True
    assert bundle["binding"]["input_digest"] == report["input_digest"]
    assert bundle["binding"]["policy_snapshot"]["candidate"]["name"] == "candidate_v2"
    assert bundle["binding"]["policy_versions"]["candidate"]["status"] == "pending"
    assert (
        bundle["evaluation_context"]["policy_versions"]["candidate"]["policy_name"]
        == "candidate_v2"
    )
    assert bundle["binding"]["serving_model"] == "two_stage_causal_numpy_reranker"
    assert bundle["evaluation_context"]["rollout_stage"] == report["rollout_stage"]
    assert "gate_matches_current" not in bundle["evaluation_context"]
    assert "report_is_latest" not in bundle["evaluation_context"]
    assert "rollout" not in bundle["evaluation_context"]
    assert bundle["exploration_logs"] == bundle["evaluation_context"]["exploration_logs"]
    assert any(
        entry["id"] == report["audit_id"]
        and entry["action"] == "ope.evaluate"
        and entry["resource"] == f"report:{report['report_id']}"
        for entry in bundle["audit_trail"]
    )
    missing = api_env.customer.get("/v1/ope/reports/ope_missing/evidence", headers=headers)
    assert missing.status_code == 404
    assert (
        api_env.customer.get(f"/v1/ope/reports/{report['report_id']}/evidence").status_code == 401
    )
    mismatch = api_env.customer.post(
        "/v1/ope/evaluate", headers=headers, json=_passing_ope_payload(segments=["only-one"])
    )
    assert mismatch.status_code == 422


def test_audit_client_ip_and_rollout_traffic_health(api_env) -> None:
    headers = _headers(api_env)
    created = api_env.customer.post(
        "/v1/keys", headers=headers, json={"name": "ip-check", "scopes": ["read"]}
    )
    assert created.status_code == 200
    entries = api_env.platform.audit_entries(tenant_id=api_env.tenant_id, limit=100)
    key_entry = next(entry for entry in entries if entry["action"] == "key.create")
    assert key_entry["ip"] == "testclient"
    assert key_entry["entry_hash"] and key_entry["prev_hash"]
    integrity = api_env.ops.get("/v1/ops/audit/integrity", headers=_ops_headers(api_env))
    assert integrity.status_code == 200
    assert integrity.json()["valid"] is True
    assert integrity.json()["checked"] >= 2

    _seed_catalog(api_env)
    api_env.customer.post(
        "/v1/rankers",
        headers=headers,
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    ope = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
    assert ope.status_code == 200 and ope.json()["gate"]["passed"] is True
    advanced = api_env.customer.post(
        "/v1/rollout/advance", headers=headers, json={"reason": "canary"}
    )
    assert advanced.status_code == 200
    for index in range(25):
        ranked = api_env.customer.post(
            "/v1/rank", headers=headers, json={"user_id": f"traffic-{index}", "k": 3}
        )
        assert ranked.status_code == 200, ranked.text
    rollout = api_env.customer.get("/v1/rollout", headers=headers).json()
    health = rollout["traffic_health"]
    assert health["assignment"] == "deterministic_sha256_user_bucket"
    assert health["expected_candidate_fraction"] == 0.05
    assert health["observed"]["total"] == 25
    assert health["observed"]["baseline"] + health["observed"]["candidate"] == 25
    assert "srm_detected" in health and "p_value" in health


def test_api_trusted_proxy_header_ip_capture(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from causal_stream.api import build_customer_app
    from causal_stream.state import PlatformState

    monkeypatch.setenv("CAUSALSTREAM_TRUST_PROXY_HEADERS", "1")
    state = PlatformState()
    _, key = state.create_tenant("acme", api_key="cs_proxy_customer_key_12345")
    app = build_customer_app(state, bootstrap_env=False)
    with TestClient(app) as client:
        response = client.post(
            "/v1/keys",
            headers={
                "X-API-Key": key,
                "X-Forwarded-For": "203.0.113.7, 10.0.0.1",
            },
            json={"name": "proxy-key", "scopes": ["read"]},
        )
        assert response.status_code == 200, response.text
        direct = client.post(
            "/v1/keys",
            headers={"X-API-Key": key},
            json={"name": "direct-key", "scopes": ["read"]},
        )
        assert direct.status_code == 200, direct.text
    entries = state.audit_entries(tenant_id="acme", limit=100)
    proxy_entry = next(
        entry
        for entry in entries
        if entry["action"] == "key.create" and entry["detail"]["name"] == "proxy-key"
    )
    direct_entry = next(
        entry
        for entry in entries
        if entry["action"] == "key.create" and entry["detail"]["name"] == "direct-key"
    )
    assert proxy_entry["ip"] == "203.0.113.7"
    assert direct_entry["ip"] == "testclient"
    state.close()
