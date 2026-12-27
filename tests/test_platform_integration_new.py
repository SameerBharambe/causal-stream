from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.internal_api import build_ops_app
from causal_stream.state import PlatformState


def _headers(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


def _catalog(n: int = 16) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        angle = 0.55 * i
        items.append(
            {
                "item_id": 100 + i,
                "embedding": [
                    float(np.cos(angle)),
                    float(np.sin(angle)),
                    float((i % 3) - 1),
                    float((i % 4) - 1.5),
                ],
                "uplift": 0.1 + 0.02 * i,
                "popularity": float(n - i),
                "metadata": {
                    "categories": [f"cat{i % 4}"],
                    "price": float(10 + i),
                    "seller": f"s{i % 3}",
                    "available": True,
                    "eligible": True,
                },
            }
        )
    return items


def _interaction_events() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for user in range(6):
        for j in range(4):
            item_id = 100 + ((user * 3 + j) % 16)
            events.append(
                {
                    "event_id": f"imp-{user}-{j}",
                    "request_id": "req-smoke",
                    "item_id": item_id,
                    "event_type": "impression",
                    "user_id": f"u{user}",
                    "timestamp": 1000.0 + user * 100 + j,
                }
            )
            if j < 2:
                events.append(
                    {
                        "event_id": f"clk-{user}-{j}",
                        "request_id": "req-smoke",
                        "item_id": item_id,
                        "event_type": "click",
                        "user_id": f"u{user}",
                        "value": 1.0,
                        "timestamp": 1000.0 + user * 100 + j + 1,
                    }
                )
    return events


def _sign_hs256(claims: dict[str, Any], secret: str) -> str:
    def enc(value: dict[str, Any]) -> str:
        raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    signing_input = f"{enc({'alg': 'HS256', 'typ': 'JWT'})}.{enc(claims)}"
    digest = hmac.new(
        secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    signature = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{signing_input}.{signature}"


def test_recommendation_experience_preview_overview_and_evaluate(api_env: Any) -> None:
    headers = _headers(api_env.customer_key)
    catalog = api_env.customer.post(
        "/v1/catalog/items", headers=headers, json={"items": _catalog()}
    )
    assert catalog.status_code == 200, catalog.text

    empty_overview = api_env.customer.get("/v1/recommendations/overview", headers=headers)
    assert empty_overview.status_code == 200
    empty = empty_overview.json()
    assert empty["catalog"]["items"] == 16
    assert empty["quality"]["evaluated"] is False
    assert empty["workflow"][0]["status"] == "complete"
    assert empty["workflow"][1]["status"] == "action_required"
    assert all(isinstance(row["count"], int) for row in empty["funnel"])
    assert empty["model"]["serving_artifact_digest"]

    bad_template = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=headers,
        json={"name": "Bad", "template_id": "does_not_exist"},
    )
    assert bad_template.status_code == 422
    bad_constraint = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=headers,
        json={
            "name": "Bad constraint",
            "template_id": "homepage_personalization",
            "constraints": {"sponsored_cap": 2.5},
        },
    )
    assert bad_constraint.status_code == 422

    created = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=headers,
        json={
            "name": "Homepage",
            "template_id": "homepage_personalization",
            "k": 5,
            "constraints": {"sponsored_cap": 0.25},
            "exploration_policy": "greedy",
        },
    )
    assert created.status_code == 200, created.text
    experience_id = created.json()["experience"]["experience_id"]

    preview = api_env.customer.post(
        "/v1/recommendations/preview",
        headers=headers,
        json={"experience_id": experience_id, "user_id": "u0", "k": 4},
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["experience_id"] == experience_id
    assert body["personalization_mode"]
    assert isinstance(body["funnel"], list) and len(body["funnel"]) >= 5
    assert len(body["items"]) <= 4
    assert body["items"]
    first = body["items"][0]
    assert {"item_id", "rank", "score", "source", "score_components", "explanation"} <= set(first)
    assert "not a measured incremental outcome" in first["explanation"].lower()
    assert "model" in body and body["model"]["serving_artifact_digest"]
    assert "constraints_applied" in body

    unknown_preview = api_env.customer.post(
        "/v1/recommendations/preview",
        headers=headers,
        json={"experience_id": "exp_unknown", "user_id": "u0"},
    )
    assert unknown_preview.status_code == 404

    # Cold-start / fallback preview still returns a bounded slate.
    cold = api_env.customer.post(
        "/v1/recommendations/preview",
        headers=headers,
        json={"experience_id": experience_id, "user_id": "brand-new-user", "k": 3},
    )
    assert cold.status_code == 200
    assert len(cold.json()["items"]) <= 3

    ingest = api_env.customer.post(
        "/v1/events", headers=headers, json={"events": _interaction_events()}
    )
    assert ingest.status_code == 200, ingest.text
    duplicate = api_env.customer.post(
        "/v1/events", headers=headers, json={"events": _interaction_events()[:2]}
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["accepted"] == 0
    assert duplicate.json()["duplicates"] == 2

    evaluated = api_env.customer.post(
        "/v1/recommendations/evaluate",
        headers=headers,
        json={"experience_id": experience_id, "max_users": 20, "k": 5},
    )
    assert evaluated.status_code == 200, evaluated.text
    report = evaluated.json()
    assert report["quality"]["evaluated"] is True
    assert report["quality"]["users_evaluated"] >= 1
    assert "ndcg_at_k" in report["quality"]["metrics"]
    assert "calibration_ece" in report["quality"]["metrics"]
    assert "popularity_ndcg_at_k" in report["quality"]["baselines"]
    assert report["business"]["impressions"] == 24
    assert report["business"]["clicks"] == 12
    assert "incremental revenue" in report["business"]["note"].lower()
    assert report["assumptions"] and report["limitations"]
    assert report["audit_id"]

    overview = api_env.customer.get("/v1/recommendations/overview", headers=headers)
    assert overview.status_code == 200
    overview_body = overview.json()
    assert overview_body["active_experience"]["experience_id"] == experience_id
    assert overview_body["quality"]["evaluated"] is True
    assert overview_body["workflow"][2]["status"] == "complete"
    assert overview_body["workflow"][3]["status"] == "complete"

    # Tenant isolation: a second tenant cannot reference the first tenant's experience.
    _other, other_key = api_env.platform.create_tenant(
        "other", api_key="cs_other_tenant_key_123456"
    )
    other_headers = _headers(other_key)
    other_preview = api_env.customer.post(
        "/v1/recommendations/preview",
        headers=other_headers,
        json={"experience_id": experience_id, "user_id": "u0"},
    )
    assert other_preview.status_code == 404
    other_overview = api_env.customer.get("/v1/recommendations/overview", headers=other_headers)
    assert other_overview.status_code == 200
    assert other_overview.json()["experiences"] == []
    assert other_overview.json()["catalog"]["items"] == 0
    # Cross-tenant claim in the body is rejected.
    cross = api_env.customer.post(
        "/v1/recommendations/preview",
        headers=other_headers,
        json={"tenant_id": "acme", "user_id": "u0"},
    )
    assert cross.status_code == 403

    # Scope enforcement: read-only key cannot create or evaluate.
    _record, read_only = api_env.platform.create_key("acme", name="reader", scopes=("read",))
    denied = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=_headers(read_only),
        json={"name": "Denied", "template_id": "homepage_personalization"},
    )
    assert denied.status_code == 403
    denied_eval = api_env.customer.post(
        "/v1/recommendations/evaluate",
        headers=_headers(read_only),
        json={"experience_id": experience_id},
    )
    assert denied_eval.status_code == 403


def test_recommendation_evaluation_requires_catalog(api_env: Any) -> None:
    headers = _headers(api_env.customer_key)
    response = api_env.customer.post(
        "/v1/recommendations/evaluate", headers=headers, json={"max_users": 5}
    )
    assert response.status_code == 422
    preview = api_env.customer.post(
        "/v1/recommendations/preview", headers=headers, json={"user_id": "u0"}
    )
    assert preview.status_code == 200
    preview_body = preview.json()
    assert preview_body["items"] == []
    assert preview_body["fallback"]


def test_experiment_analyze_endpoint_full_and_validation(api_env: Any) -> None:
    headers = _headers(api_env.customer_key)
    payload = {
        "experiment_id": "checkout-test",
        "arms": ["control", "treatment"],
        "observed_counts": {"control": 500, "treatment": 520},
        "treatment": [1.0] * 40 + [0.0] * 10,
        "control": [0.2] * 40 + [0.0] * 10,
        "treatment_pre": [float(i % 5) / 4.0 for i in range(50)],
        "control_pre": [float((i + 2) % 5) / 4.0 for i in range(50)],
        "segments": {
            "mobile": {"treatment": [1.0] * 20, "control": [0.1] * 20},
            "desktop": {"treatment": [0.5] * 20, "control": [0.4] * 20},
        },
        "switchback": {"block_size_s": 1800, "n_blocks": 4},
        "baseline_rate": 0.1,
        "mde_absolute": 0.02,
    }
    response = api_env.customer.post("/v1/experiments/analyze", headers=headers, json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["experiment_id"] == "checkout-test"
    assert body["srm"]["status"] in {"ok", "srm_detected", "srm", "warning"}
    assert body["sequential"] is not None
    assert body["cuped"] is not None
    assert body["segments"] is not None
    assert body["switchback"] is not None
    assert body["design"]["workflow"]
    assert body["audit_id"]

    bad_segments = api_env.customer.post(
        "/v1/experiments/analyze",
        headers=headers,
        json={"segments": {"mobile": [1.0, 2.0]}},
    )
    assert bad_segments.status_code == 422
    bad_method = api_env.customer.post(
        "/v1/experiments/analyze",
        headers=headers,
        json={"treatment": [1.0] * 20, "control": [0.5] * 20, "sequential_method": "unknown"},
    )
    assert bad_method.status_code == 422
    bad_arms = api_env.customer.post(
        "/v1/experiments/analyze",
        headers=headers,
        json={
            "arms": ["a", "a"],
            "treatment": [1.0] * 20,
            "control": [0.5] * 20,
        },
    )
    assert bad_arms.status_code == 422


def test_datetime_helpers_are_stable() -> None:
    # Keep imports used by type checkers and ensure wall-clock time is usable in this module.
    assert isinstance(time.time(), float)


def test_durable_ingestion_and_feature_history_env_integration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("CAUSALSTREAM_INGESTION_DB_PATH", str(tmp_path / "events.sqlite3"))
    monkeypatch.setenv("CAUSALSTREAM_FEATURE_HISTORY_DB_PATH", str(tmp_path / "features.sqlite3"))
    monkeypatch.setenv("CAUSALSTREAM_OUTCOME_DB_PATH", str(tmp_path / "outcomes.sqlite3"))
    platform = PlatformState(rank_timeout_ms=1000.0)
    _tenant, key = platform.create_tenant("acme", api_key="cs_durable_key_123456789")
    customer = build_customer_app(platform, bootstrap_env=False)
    ops = build_ops_app(platform, ops_api_key="ops_durable_123456789", bootstrap_env=False)
    headers = _headers(key)
    try:
        with TestClient(customer) as client, TestClient(ops) as ops_client:
            status = client.get("/v1/ingestion/status", headers=headers)
            assert status.status_code == 200
            body = status.json()
            assert body["event_log"]["enabled"] is True
            assert body["feature_history"]["enabled"] is True
            assert body["outcome_log"]["enabled"] is True

            ingest = client.post(
                "/v1/events",
                headers=headers,
                json={
                    "events": [
                        {
                            "event_id": "durable-1",
                            "event_type": "impression",
                            "item_id": 1,
                            "user_id": "u1",
                            "timestamp": 100.0,
                        },
                        {
                            "event_id": "durable-2",
                            "event_type": "click",
                            "item_id": 1,
                            "user_id": "u1",
                            "value": 1.0,
                            "timestamp": 101.0,
                        },
                    ]
                },
            )
            assert ingest.status_code == 200, ingest.text
            replay = client.get(
                "/v1/ingestion/replay",
                headers=headers,
                params={"consumer": "test-consumer", "limit": 10},
            )
            assert replay.status_code == 200
            replayed = replay.json()
            assert replayed["count"] == 2
            second_page = client.get(
                "/v1/ingestion/replay",
                headers=headers,
                params={"consumer": "test-consumer", "limit": 10},
            )
            assert second_page.json()["count"] == 0
            reset = client.get(
                "/v1/ingestion/replay",
                headers=headers,
                params={"consumer": "test-consumer", "limit": 10, "reset": "true"},
            )
            assert reset.json()["count"] == 2

            dead = client.get(
                "/v1/ingestion/dead-letters",
                headers=headers,
                params={"scope": "events"},
            )
            assert dead.status_code == 200
            assert dead.json()["count"] == 0
            replayed_dlq = client.post(
                "/v1/ingestion/dead-letters/replay",
                headers=headers,
                params={"scope": "events"},
            )
            assert replayed_dlq.status_code == 200
            missing_scope = client.get(
                "/v1/ingestion/dead-letters",
                headers=headers,
                params={"scope": "other"},
            )
            assert missing_scope.status_code == 422
            assert platform.durable_outcomes is not None
            platform.durable_outcomes.record_decisions(
                "acme", [{"decision_id": "dlq-d1", "selected_items": [1]}]
            )
            conflict = platform.durable_outcomes.record_decisions(
                "acme", [{"decision_id": "dlq-d1", "selected_items": [2]}]
            )
            assert conflict["dead_lettered"] == 1
            outcome_dlq = client.get(
                "/v1/ingestion/dead-letters",
                headers=headers,
                params={"scope": "outcomes"},
            )
            assert outcome_dlq.status_code == 200
            assert outcome_dlq.json()["count"] == 1
            assert outcome_dlq.json()["entries"][0]["outcome_id"] == "dlq-d1"
            outcome_replay = client.post(
                "/v1/ingestion/dead-letters/replay",
                headers=headers,
                params={"scope": "outcomes"},
            )
            assert outcome_replay.status_code == 200
            assert outcome_replay.json()["replayed"] == 0
            assert len(outcome_replay.json()["failed"]) == 1
            ops_headers = {"X-Ops-Key": "ops_durable_123456789"}
            ops_dlq = ops_client.get(
                "/v1/ops/ingestion/dead-letters",
                headers=ops_headers,
                params={"tenant_id": "acme", "scope": "outcomes"},
            )
            assert ops_dlq.status_code == 200
            assert ops_dlq.json()["count"] == 1
            ops_replay = ops_client.post(
                "/v1/ops/ingestion/dead-letters/replay",
                headers=ops_headers,
                json={"tenant_id": "acme", "scope": "outcomes", "limit": 10},
            )
            assert ops_replay.status_code == 200
            assert len(ops_replay.json()["failed"]) == 1

            contract = client.post(
                "/v1/features/contract",
                headers=headers,
                json={
                    "version": "v1",
                    "name": "demand",
                    "schema": {"demand": "float", "promo": "bool"},
                    "transform_spec": {"demand": "log1p"},
                },
            )
            assert contract.status_code == 200, contract.text
            feature_write = client.post(
                "/v1/features/events",
                headers=headers,
                json={
                    "events": [
                        {
                            "entity_id": "u1",
                            "event_ts": 100.0,
                            "ingested_at": 100.0,
                            "available_at": 100.0,
                            "features": {"demand": 2.0, "promo": True},
                        }
                    ]
                },
            )
            assert feature_write.status_code == 200, feature_write.text
            query = client.post(
                "/v1/features/history/query",
                headers=headers,
                json={"entity_id": "u1", "as_of_ts": 150.0, "knowledge_ts": 200.0},
            )
            assert query.status_code == 200, query.text
            queried = query.json()
            assert queried["count"] == 2
            assert queried["features"]["demand"]["value"] == 2.0
            assert queried["features"]["promo"]["value"] is True
            early = client.post(
                "/v1/features/history/query",
                headers=headers,
                json={"entity_id": "u1", "as_of_ts": 50.0, "knowledge_ts": 200.0},
            )
            assert early.status_code == 200
            assert early.json()["count"] == 0
            missing_contract = client.get("/v1/ingestion/dead-letters", headers=headers)
            assert missing_contract.status_code == 200
    finally:
        platform.close()


def test_durable_endpoints_return_409_when_not_configured(api_env: Any) -> None:
    headers = _headers(api_env.customer_key)
    response = api_env.customer.post(
        "/v1/ingestion/dead-letters/replay", headers=headers, params={"scope": "events"}
    )
    assert response.status_code == 409
    replay = api_env.customer.get("/v1/ingestion/replay", headers=headers)
    assert replay.status_code == 409
    feature_query = api_env.customer.post(
        "/v1/features/history/query",
        headers=headers,
        json={"entity_id": "u1", "as_of_ts": 10.0},
    )
    assert feature_query.status_code == 409


def test_ops_ingestion_status_dead_letter_triage_and_audit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("CAUSALSTREAM_INGESTION_DB_PATH", str(tmp_path / "events.sqlite3"))
    monkeypatch.setenv("CAUSALSTREAM_FEATURE_HISTORY_DB_PATH", str(tmp_path / "features.sqlite3"))
    platform = PlatformState(rank_timeout_ms=1000.0)
    _tenant, acme_key = platform.create_tenant("acme", api_key="cs_ops_ingest_acme_123456")
    _beta, _beta_key = platform.create_tenant("beta", api_key="cs_ops_ingest_beta_123456")
    customer = build_customer_app(platform, bootstrap_env=False)
    ops = build_ops_app(platform, ops_api_key="ops_ingest_123456789", bootstrap_env=False)
    headers = _headers(acme_key)
    ops_headers = {"X-Ops-Key": "ops_ingest_123456789"}
    try:
        with TestClient(customer) as client, TestClient(ops) as ops_client:
            assert ops_client.get("/v1/ops/ingestion").status_code == 401
            assert ops_client.get("/v1/ops/ingestion/dead-letters").status_code == 401
            assert (
                ops_client.post(
                    "/v1/ops/ingestion/dead-letters/replay",
                    json={"tenant_id": "acme", "scope": "events"},
                ).status_code
                == 401
            )
            read_key = client.post(
                "/v1/keys", headers=headers, json={"name": "ops-ingest-reader", "scopes": ["read"]}
            )
            assert read_key.status_code == 200, read_key.text
            read_headers = _headers(read_key.json()["secret"])
            assert client.get("/v1/ingestion/dead-letters", headers=read_headers).status_code == 403
            assert (
                client.post("/v1/ingestion/dead-letters/replay", headers=read_headers).status_code
                == 403
            )

            valid = client.post(
                "/v1/events",
                headers=headers,
                json={
                    "events": [
                        {
                            "event_id": "ops-ingest-1",
                            "event_type": "impression",
                            "item_id": 1,
                            "user_id": "u1",
                            "timestamp": 100.0,
                        }
                    ]
                },
            )
            assert valid.status_code == 200, valid.text
            # Seed a durable dead letter directly in the event log (the customer API
            # validates event_type before the log, so malformed backfill entries are the
            # operator triage case).
            assert platform.durable_events is not None
            dead_lettered = platform.durable_events.append_events(
                "acme",
                [
                    {
                        "event_id": "ops-ingest-bad",
                        "event_type": "not_allowed",
                        "item_id": 1,
                        "user_id": "u1",
                        "event_ts": 101.0,
                    }
                ],
            )
            assert dead_lettered["dead_lettered"] == 1

            fleet = ops_client.get("/v1/ops/ingestion", headers=ops_headers)
            assert fleet.status_code == 200, fleet.text
            body = fleet.json()
            assert body["durable_event_log_configured"] is True
            assert body["durable_feature_history_configured"] is True
            assert body["total"] == 2
            rows = {row["tenant_id"]: row for row in body["tenants"]}
            assert rows["acme"]["event_count"] == 1
            assert rows["acme"]["dead_letters_open"] >= 1
            assert rows["beta"]["event_count"] == 0
            assert rows["beta"]["dead_letters_open"] == 0
            assert body["totals"]["events_stored"] == 1
            assert body["totals"]["dead_letters_open"] >= 1
            assert "raw_json" not in json.dumps(body)

            dead = ops_client.get(
                "/v1/ops/ingestion/dead-letters",
                headers=ops_headers,
                params={"tenant_id": "acme", "scope": "events"},
            )
            assert dead.status_code == 200, dead.text
            dead_body = dead.json()
            assert dead_body["tenant_id"] == "acme"
            assert dead_body["scope"] == "events"
            assert dead_body["count"] >= 1
            assert all(entry["tenant_id"] == "acme" for entry in dead_body["entries"])
            beta_dead = ops_client.get(
                "/v1/ops/ingestion/dead-letters",
                headers=ops_headers,
                params={"tenant_id": "beta", "scope": "events"},
            )
            assert beta_dead.status_code == 200
            assert beta_dead.json()["count"] == 0
            missing = ops_client.get("/v1/ops/ingestion/dead-letters", headers=ops_headers)
            assert missing.status_code == 422
            dead_letter_reads_before = [
                entry
                for entry in platform.audit_entries(tenant_id=None, limit=1000)
                if entry["action"] == "ops.ingestion.dead_letter.list"
            ]
            unknown = ops_client.get(
                "/v1/ops/ingestion/dead-letters",
                headers=ops_headers,
                params={"tenant_id": "missing-tenant"},
            )
            assert unknown.status_code == 404
            dead_letter_reads_after = [
                entry
                for entry in platform.audit_entries(tenant_id=None, limit=1000)
                if entry["action"] == "ops.ingestion.dead_letter.list"
            ]
            assert len(dead_letter_reads_after) == len(dead_letter_reads_before)
            assert all(
                entry.get("tenant_id") != "missing-tenant" for entry in dead_letter_reads_after
            )
            bad_scope = ops_client.get(
                "/v1/ops/ingestion/dead-letters",
                headers=ops_headers,
                params={"tenant_id": "acme", "scope": "other"},
            )
            assert bad_scope.status_code == 422
            bad_limit = ops_client.post(
                "/v1/ops/ingestion/dead-letters/replay",
                headers=ops_headers,
                json={"tenant_id": "acme", "scope": "events", "limit": 1001},
            )
            assert bad_limit.status_code == 422

            replay = ops_client.post(
                "/v1/ops/ingestion/dead-letters/replay",
                headers=ops_headers,
                json={"tenant_id": "acme", "scope": "events", "limit": 10},
            )
            assert replay.status_code == 200, replay.text
            replay_body = replay.json()
            assert replay_body["tenant_id"] == "acme"
            assert replay_body["replayed"] == 0
            assert len(replay_body["failed"]) >= 1
            assert replay_body["audit_id"]
            after = ops_client.get(
                "/v1/ops/ingestion/dead-letters",
                headers=ops_headers,
                params={"tenant_id": "acme", "scope": "events"},
            )
            assert after.status_code == 200
            assert after.json()["count"] >= 1
            assert replay_body["replayed"] + len(replay_body["failed"]) == dead_body["count"]

            audit_actions = {
                entry["action"] for entry in platform.audit_entries(tenant_id=None, limit=300)
            }
            assert {
                "ops.ingestion.list",
                "ops.ingestion.dead_letter.list",
                "ingestion.dead_letters.replay",
            } <= audit_actions
            replay_entry = next(
                entry
                for entry in platform.audit_entries(tenant_id="acme", limit=300)
                if entry["action"] == "ingestion.dead_letters.replay"
            )
            assert replay_entry["actor"] == "staff_ops"
            assert replay_entry["detail"]["scope"] == "events"
    finally:
        platform.close()


def test_auth_backoff_and_failed_auth_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALSTREAM_AUTH_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CAUSALSTREAM_AUTH_BACKOFF_BASE_SECONDS", "10")
    monkeypatch.setenv("CAUSALSTREAM_AUTH_BACKOFF_MAX_SECONDS", "60")
    platform = PlatformState(rank_timeout_ms=1000.0)
    _tenant, good_key = platform.create_tenant("acme", api_key="cs_good_key_123456789")
    app = build_customer_app(platform, bootstrap_env=False)
    try:
        with TestClient(app) as client:
            # Rotate invalid credentials from one client address: backoff must
            # follow the client identity, not the presented secret.
            for index in range(2):
                bad_headers = _headers(f"cs_wrong_key_00000000{index}")
                assert (
                    client.get("/v1/recommendations/overview", headers=bad_headers).status_code
                    == 401
                )
            blocked = client.get(
                "/v1/recommendations/overview", headers=_headers("cs_wrong_key_rotated_000")
            )
            assert blocked.status_code == 429
            assert float(blocked.headers["Retry-After"]) > 0
            # While the address is in backoff, even a valid key waits; this
            # prevents password/key spraying from one host.
            assert (
                client.get("/v1/recommendations/overview", headers=_headers(good_key)).status_code
                == 429
            )
            entries = platform.audit_entries(limit=500)
            failed = [entry for entry in entries if entry["action"] == "auth.failed"]
            assert len(failed) == 2
            assert all(entry["detail"]["method"] == "api_key" for entry in failed)
            assert all("key_hash_prefix" in entry["detail"] for entry in failed)
            assert not any("wrong_key" in json.dumps(entry) for entry in entries)
    finally:
        platform.close()


def test_rate_limit_middleware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE", "2")
    platform = PlatformState(rank_timeout_ms=1000.0)
    _tenant, key = platform.create_tenant("acme", api_key="cs_rate_key_123456789")
    app = build_customer_app(platform, bootstrap_env=False)
    try:
        with TestClient(app) as client:
            first = client.get("/v1/recommendations/overview", headers=_headers(key))
            second = client.get("/v1/recommendations/overview", headers=_headers(key))
            # A different credential from the same client must not reset the limit.
            third = client.get(
                "/v1/recommendations/overview", headers=_headers("cs_rotated_key_123456789")
            )
            assert first.status_code == 200
            assert second.status_code == 200
            assert third.status_code == 429
            assert third.headers["Retry-After"]
            assert first.headers["X-RateLimit-Limit"] == "2"
            assert first.headers["X-RateLimit-Remaining"] == "1"
            # Health endpoint is exempt.
            assert client.get("/healthz").status_code == 200
    finally:
        platform.close()


def test_body_size_limit_middleware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALSTREAM_MAX_BODY_BYTES", "200")
    platform = PlatformState(rank_timeout_ms=1000.0)
    _tenant, key = platform.create_tenant("acme", api_key="cs_body_key_123456789")
    app = build_customer_app(platform, bootstrap_env=False)
    try:
        with TestClient(app) as client:
            huge = {"events": [{"event_id": "x" * 500, "event_type": "impression"}]}
            response = client.post("/v1/events", headers=_headers(key), json=huge)
            assert response.status_code == 413
            assert "exceeds maximum size" in response.json()["detail"].lower()
            assert client.get("/healthz").status_code == 200
    finally:
        platform.close()


def test_oidc_bearer_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "oidc-integration-test-secret-0123456789abcdef"
    monkeypatch.setenv("CAUSALSTREAM_OIDC_ISSUER", "https://idp.example.test")
    monkeypatch.setenv("CAUSALSTREAM_OIDC_AUDIENCE", "causalstream-studio")
    monkeypatch.setenv("CAUSALSTREAM_OIDC_HMAC_SECRET", secret)
    platform = PlatformState(rank_timeout_ms=1000.0)
    platform.create_tenant("acme", api_key="cs_oidc_key_123456789")
    app = build_customer_app(platform, bootstrap_env=False)
    assert app.state.security["oidc_enabled"] is True
    now = time.time()
    try:
        with TestClient(app) as client:
            claims: dict[str, Any] = {
                "iss": "https://idp.example.test",
                "aud": "causalstream-studio",
                "sub": "user-123",
                "exp": now + 3600,
                "iat": now - 5,
                "tenant_id": "acme",
                "roles": ["analyst"],
                "scope": "read ope",
                "email": "analyst@example.test",
            }
            token = _sign_hs256(claims, secret)
            bearer = {"Authorization": f"Bearer {token}"}
            overview = client.get("/v1/recommendations/overview", headers=bearer)
            assert overview.status_code == 200, overview.text
            # analyst has read + ope, but not admin: experience creation is denied.
            denied = client.post(
                "/v1/recommendations/experiences",
                headers=bearer,
                json={"name": "OIDC", "template_id": "homepage_personalization"},
            )
            assert denied.status_code == 403
            # OIDC token with current timestamp is accepted for OPE scope.
            evaluate = client.post("/v1/recommendations/evaluate", headers=bearer, json={})
            assert evaluate.status_code == 422  # empty catalog, authenticated and authorized

            admin_token = _sign_hs256({**claims, "roles": ["admin"], "scope": "admin"}, secret)
            created = client.post(
                "/v1/recommendations/experiences",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"name": "OIDC Admin", "template_id": "homepage_personalization"},
            )
            assert created.status_code == 200, created.text

            unknown_tenant = _sign_hs256({**claims, "tenant_id": "missing"}, secret)
            assert (
                client.get(
                    "/v1/recommendations/overview",
                    headers={"Authorization": f"Bearer {unknown_tenant}"},
                ).status_code
                == 401
            )
            no_tenant = _sign_hs256({k: v for k, v in claims.items() if k != "tenant_id"}, secret)
            assert (
                client.get(
                    "/v1/recommendations/overview",
                    headers={"Authorization": f"Bearer {no_tenant}"},
                ).status_code
                == 403
            )
            malformed = client.get(
                "/v1/recommendations/overview",
                headers={"Authorization": "Bearer bad.token.value"},
            )
            assert malformed.status_code == 401
            assert "OIDC" in malformed.json()["detail"]
    finally:
        platform.close()


def test_oidc_requires_complete_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALSTREAM_OIDC_ISSUER", "https://idp.example.test")
    monkeypatch.delenv("CAUSALSTREAM_OIDC_AUDIENCE", raising=False)
    platform = PlatformState(rank_timeout_ms=1000.0)
    try:
        with pytest.raises(ValueError, match="must be set together"):
            build_customer_app(platform, bootstrap_env=False)
    finally:
        platform.close()


def test_separation_of_duties_enforced_in_approval(api_env: Any) -> None:
    platform = PlatformState(rank_timeout_ms=1000.0, require_separation_of_duties=True)
    _tenant, key_one = platform.create_tenant("acme", api_key="cs_sod_key_one_123456")
    _record, key_two = platform.create_key("acme", name="approver", scopes=("admin",))
    app = build_customer_app(platform, bootstrap_env=False)
    try:
        with TestClient(app) as client:
            registered = client.post(
                "/v1/rankers",
                headers=_headers(key_one),
                json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
            )
            assert registered.status_code == 200, registered.text
            version_id = registered.json()["version"]["version_id"]
            same_actor = client.post(
                "/v1/rankers/approve",
                headers=_headers(key_one),
                json={"version_id": version_id, "decision": "approve"},
            )
            assert same_actor.status_code == 409
            assert "Separation of duties" in same_actor.json()["detail"]
            independent = client.post(
                "/v1/rankers/approve",
                headers=_headers(key_two),
                json={"version_id": version_id, "decision": "approve", "note": '=HYPERLINK("x")'},
            )
            assert independent.status_code == 200, independent.text
            assert independent.json()["version"]["status"] == "approved"
            assert (
                independent.json()["version"]["approved_by"]
                != independent.json()["version"]["created_by"]
            )
            csv_text, media = platform.export_audit(fmt="csv", tenant_id="acme")
            assert media == "text/csv"
            assert "HYPERLINK" in csv_text
            assert "policy.approve" in csv_text
    finally:
        platform.close()


def test_csv_audit_export_neutralizes_formula_cells(api_env: Any) -> None:
    api_env.platform.audit(
        actor="=cmd|' /C calc'!A0",
        action="test.csv_safety",
        tenant_id="acme",
        resource="+danger",
        detail={"note": "@SUM(1,1)"},
    )
    text, media = api_env.platform.export_audit(fmt="csv", tenant_id="acme")
    assert media == "text/csv"
    assert "'=cmd" in text
    assert "'+danger" in text
    assert "@SUM(1,1)" in text
