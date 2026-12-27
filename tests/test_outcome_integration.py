from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.ingestion import DurableDecisionOutcomeLog
from causal_stream.internal_api import build_ops_app
from causal_stream.state import PlatformState

TENANT = "acme"
CUSTOMER_KEY = "cs_test_outcome_integration_key_123"
OPS_KEY = "ops_test_outcome_integration_key_123"


def _catalog(n: int = 8) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        angle = 0.7 * i
        items.append(
            {
                "item_id": 100 + i,
                "embedding": [
                    float(np.cos(angle)),
                    float(np.sin(angle)),
                    float((i % 3) - 1),
                ],
                "uplift": 0.1 + 0.02 * i,
                "popularity": float(n - i),
                "metadata": {"available": True, "eligible": True},
            }
        )
    return items


def _open_state(outcome_db_path: Path) -> PlatformState:
    platform = PlatformState(
        rank_timeout_ms=1000.0,
        outcome_db_path=str(outcome_db_path),
        ingestion_db_path=str(outcome_db_path.with_name("events.db")),
    )
    platform.create_tenant(TENANT, api_key=CUSTOMER_KEY)
    return platform


def test_rank_events_outcome_attribution_and_ops_status(tmp_path: Path) -> None:
    outcome_db = tmp_path / "outcomes.db"
    platform = _open_state(outcome_db)
    customer_app = build_customer_app(platform, bootstrap_env=False)
    ops_app = build_ops_app(platform, ops_api_key=OPS_KEY, bootstrap_env=False)
    customer_headers = {"X-API-Key": CUSTOMER_KEY}
    ops_headers = {"X-Ops-Key": OPS_KEY}
    _, read_key = platform.create_key(TENANT, name="reader", scopes=["read"])
    _, ope_key = platform.create_key(TENANT, name="ope-analyst", scopes=["ope"])
    try:
        with TestClient(customer_app) as customer, TestClient(ops_app) as ops:
            catalog = customer.post(
                "/v1/catalog/items", headers=customer_headers, json={"items": _catalog()}
            )
            assert catalog.status_code == 200, catalog.text

            rank_request = {"request_id": "req-out-1", "user_id": "u1", "k": 4}
            ranked = customer.post("/v1/rank", headers=customer_headers, json=rank_request)
            assert ranked.status_code == 200, ranked.text
            ranking = ranked.json()
            assert ranking["request_id"] == "req-out-1"
            slate = [int(item["item_id"]) for item in ranking["items"]]
            assert len(slate) == 4
            decision_ts = float(ranking["timestamp"])

            # Identical live retry replays the original decision response (idempotent);
            # a changed client payload under the same request_id is a 409 conflict.
            live_replay = customer.post("/v1/rank", headers=customer_headers, json=rank_request)
            assert live_replay.status_code == 200, live_replay.text
            assert live_replay.json()["request_id"] == "req-out-1"
            assert live_replay.json()["items"] == ranking["items"]
            live_changed = customer.post(
                "/v1/rank",
                headers=customer_headers,
                json={"request_id": "req-out-1", "user_id": "u2", "k": 4},
            )
            assert live_changed.status_code == 409, live_changed.text

            events = [
                {
                    "event_id": "evt-imp-1",
                    "request_id": "req-out-1",
                    "item_id": slate[0],
                    "event_type": "impression",
                    "user_id": "u1",
                    "event_ts": decision_ts + 1.0,
                },
                {
                    "event_id": "evt-click-1",
                    "request_id": "req-out-1",
                    "item_id": slate[1],
                    "event_type": "click",
                    "user_id": "u1",
                    "value": 1.0,
                    "event_ts": decision_ts + 2.0,
                },
                {
                    "event_id": "evt-purchase-1",
                    "decision_id": "req-out-1",
                    "item_id": slate[2],
                    "event_type": "purchase",
                    "user_id": "u1",
                    "value": 19.5,
                    "event_ts": decision_ts + 3.0,
                },
            ]
            ingested = customer.post(
                "/v1/events", headers=customer_headers, json={"events": events}
            )
            assert ingested.status_code == 200, ingested.text
            body = ingested.json()
            assert body["accepted"] == 3
            assert body["outcome_log"]["accepted"] == 3
            assert body["outcome_log"]["conflicts"] == 0

            # Exact live retry of one event is an idempotent duplicate.
            click_event = {
                "event_id": "evt-click-1",
                "request_id": "req-out-1",
                "item_id": slate[1],
                "event_type": "click",
                "user_id": "u1",
                "value": 1.0,
                "event_ts": decision_ts + 2.0,
            }
            exact_live = customer.post(
                "/v1/events", headers=customer_headers, json={"events": [click_event]}
            )
            assert exact_live.status_code == 200, exact_live.text
            assert exact_live.json()["accepted"] == 0
            assert exact_live.json()["duplicates"] == 1

            # Same event_id with changed envelope fields is dead-lettered as a conflict in
            # the live process and does not mutate the stored outcome.
            live_conflict = customer.post(
                "/v1/events",
                headers=customer_headers,
                json={
                    "events": [
                        {
                            **click_event,
                            "item_id": slate[2],
                            "user_id": "u2",
                            "request_id": "req-other",
                            "event_ts": decision_ts + 4.0,
                        }
                    ]
                },
            )
            assert live_conflict.status_code == 200, live_conflict.text
            conflict_body = live_conflict.json()
            assert conflict_body["accepted"] == 0
            assert conflict_body["event_log"]["conflicts"] == 1
            assert conflict_body["event_log"]["dead_lettered"] == 1
            assert conflict_body["outcome_log"]["conflicts"] == 1
            assert any(
                "event(s) dead-lettered as idempotency conflicts" in w
                for w in conflict_body["warnings"]
            )

            attribution = customer.post(
                "/v1/ingestion/outcomes/attribution",
                headers={"X-API-Key": ope_key},
                json={"tenant_id": TENANT},
            )
            assert attribution.status_code == 200, attribution.text
            result = attribution.json()
            assert result["summary"]["total"] == 3
            assert result["summary"]["attributed"] == 3
            by_id = {row["outcome"]["outcome_id"]: row for row in result["outcomes"]}
            assert by_id["evt-imp-1"]["decision_id"] == "req-out-1"
            assert by_id["evt-click-1"]["policy_id"].startswith("greedy:")
            assert by_id["evt-purchase-1"]["outcome"]["value"] == 19.5
            assert result["summary"]["value_by_type"]["purchase"] == 19.5
            assert result["truncated"] is False
            assert result["scan"]["scanned_decisions"] == 1
            assert result["scan"]["scanned_outcomes"] == 3

            # The API filter accepts every outcome type, including not_interested.
            filtered = customer.post(
                "/v1/ingestion/outcomes/attribution",
                headers={"X-API-Key": ope_key},
                json={"tenant_id": TENANT, "outcome_types": ["not_interested"]},
            )
            assert filtered.status_code == 200, filtered.text
            assert filtered.json()["summary"]["total"] == 0

            # Oversized ledgers fail explicitly instead of silently truncating existing rows.
            with pytest.raises(ValueError, match="scan exceeds max_scan_rows"):
                platform.durable_outcomes.attribute_outcomes(TENANT, max_scan_rows=1)

            # Scope boundary: read-only keys cannot read OPE attribution data.
            denied = customer.post(
                "/v1/ingestion/outcomes/attribution",
                headers={"X-API-Key": read_key},
                json={"tenant_id": TENANT},
            )
            assert denied.status_code == 403

            status = customer.get("/v1/ingestion/status", headers=customer_headers)
            assert status.status_code == 200
            outcome_status = status.json()["outcome_log"]
            assert outcome_status["enabled"] is True
            assert outcome_status["decision_count"] == 1
            assert outcome_status["outcome_count"] == 3

            ops_status = ops.get("/v1/ops/ingestion", headers=ops_headers)
            assert ops_status.status_code == 200, ops_status.text
            ops_body = ops_status.json()
            assert ops_body["outcome_log_configured"] is True
            assert ops_body["totals"]["decisions_stored"] == 1
            assert ops_body["totals"]["outcomes_stored"] == 3
            row = next(r for r in ops_body["tenants"] if r["tenant_id"] == TENANT)
            assert row["outcome_log_enabled"] is True
            assert row["decision_count"] == 1
            assert row["outcome_count"] == 3
    finally:
        platform.close()

    # Reopen the same outcome database: an identical retry stays an idempotent duplicate
    # even though in-memory request enrichment is gone after the restart.
    reopened = _open_state(outcome_db)
    reopened_app = build_customer_app(reopened, bootstrap_env=False)
    try:
        with TestClient(reopened_app) as customer:
            exact = customer.post(
                "/v1/events",
                headers=customer_headers,
                json={
                    "events": [
                        {
                            "event_id": "evt-click-1",
                            "request_id": "req-out-1",
                            "item_id": slate[1],
                            "event_type": "click",
                            "user_id": "u1",
                            "value": 1.0,
                            "event_ts": decision_ts + 2.0,
                        }
                    ]
                },
            )
            assert exact.status_code == 200, exact.text
            assert exact.json()["accepted"] == 0
            assert exact.json()["duplicates"] == 1
            assert exact.json()["warnings"] == []
            assert reopened.durable_outcomes.status(TENANT)["outcome_count"] == 3

            # Identical ranking retry after restart replays the stored response, not 409.
            replay_rank = customer.post(
                "/v1/rank",
                headers=customer_headers,
                json={"request_id": "req-out-1", "user_id": "u1", "k": 4},
            )
            assert replay_rank.status_code == 200, replay_rank.text
            assert replay_rank.json()["request_id"] == "req-out-1"
            assert [int(i["item_id"]) for i in replay_rank.json()["items"]] == slate
            # Changed client payload after restart is still a 409 conflict.
            changed_rank = customer.post(
                "/v1/rank",
                headers=customer_headers,
                json={"request_id": "req-out-1", "user_id": "u2", "k": 4},
            )
            assert changed_rank.status_code == 409, changed_rank.text
            stored_decision = reopened.durable_outcomes.get_decision(TENANT, "req-out-1")
            assert stored_decision is not None
            assert stored_decision["response"]["request_id"] == "req-out-1"
            assert reopened.durable_outcomes.status(TENANT)["decision_count"] == 1
    finally:
        reopened.close()

    # A changed payload reusing the same event/outcome id is dead-lettered as a conflict
    # and the originally stored outcome is kept unchanged.
    conflicted = _open_state(outcome_db)
    conflicted_app = build_customer_app(conflicted, bootstrap_env=False)
    try:
        with TestClient(conflicted_app) as customer:
            conflict = customer.post(
                "/v1/events",
                headers=customer_headers,
                json={
                    "events": [
                        {
                            "event_id": "evt-click-1",
                            "request_id": "req-out-1",
                            "item_id": slate[1],
                            "event_type": "click",
                            "user_id": "u1",
                            "value": 2.0,
                            "event_ts": decision_ts + 2.0,
                        }
                    ]
                },
            )
            assert conflict.status_code == 200, conflict.text
            conflict_body = conflict.json()
            assert conflict_body["event_log"]["conflicts"] == 1
            assert conflict_body["event_log"]["dead_lettered"] == 1
            assert conflict_body["outcome_log"]["conflicts"] == 1
            assert conflict_body["outcome_log"]["dead_lettered"] == 1
            assert any(
                "event(s) dead-lettered as idempotency conflicts" in w
                for w in conflict_body["warnings"]
            )
            assert any(
                "outcome(s) dead-lettered as idempotency conflicts" in w
                for w in conflict_body["warnings"]
            )

            stored = conflicted.durable_outcomes.list_outcomes(TENANT)
            click_rows = [row for row in stored if row["outcome_id"] == "evt-click-1"]
            assert len(click_rows) == 1
            assert click_rows[0]["value"] == 1.0
            assert conflicted.durable_outcomes.integrity_check(TENANT)["valid"] is True

            # A different decision payload under an existing request_id is rejected.
            catalog = customer.post(
                "/v1/catalog/items", headers=customer_headers, json={"items": _catalog()}
            )
            assert catalog.status_code == 200
            duplicate_rank = customer.post(
                "/v1/rank",
                headers=customer_headers,
                json={"request_id": "req-out-1", "user_id": "u2", "k": 4},
            )
            assert duplicate_rank.status_code == 409, duplicate_rank.text
    finally:
        conflicted.close()


def test_outcome_attribution_scan_cap_and_empty_slate(tmp_path: Path) -> None:
    ledger = DurableDecisionOutcomeLog(str(tmp_path / "outcomes.db"))
    try:
        ledger.record_decisions(
            "acme",
            [
                {
                    "decision_id": "empty-slate",
                    "user_id": "u1",
                    "decision_ts": 10.0,
                    "selected_items": [],
                    "propensities": [],
                }
            ],
        )
        for outcome_id, event_ts in (("o1", 11.0), ("o2", 12.0)):
            ledger.record_outcomes(
                "acme",
                [
                    {
                        "outcome_id": outcome_id,
                        "decision_id": "empty-slate",
                        "item_id": 123,
                        "outcome_type": "click",
                        "event_ts": event_ts,
                    }
                ],
            )
        result = ledger.attribute_outcomes("acme")
        assert result["summary"]["total"] == 2
        assert result["summary"]["attributed"] == 0
        assert result["scan"]["total_outcomes"] == 2
        assert result["truncated"] is False
        with pytest.raises(ValueError, match="scan exceeds max_scan_rows"):
            ledger.attribute_outcomes("acme", max_scan_rows=1)
        assert ledger.integrity_check("acme")["valid"] is True
    finally:
        ledger.close()
