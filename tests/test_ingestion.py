"""Tests for durable ingestion, decision/outcome and bitemporal feature history stores."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

import pytest

from causal_stream.ingestion import (
    BackpressureError,
    DurableDecisionOutcomeLog,
    DurableEventLog,
    DurableFeatureHistory,
    EventSchema,
    FieldSpec,
    IngestionError,
    SchemaEvolutionError,
    SchemaRegistry,
    SchemaValidationError,
    TenantIsolationError,
)


def _event(
    event_id: str,
    *,
    event_ts: float = 100.0,
    tenant_id: str | None = "acme",
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "event_id": event_id,
        "event_type": "click",
        "event_ts": event_ts,
        "user_id": "u1",
        "item_id": 7,
        "payload": {"value": 1},
    }
    if tenant_id is not None:
        payload["tenant_id"] = tenant_id
    payload.update(extra)
    return payload


def _feature(
    entity_id: str,
    feature_name: str,
    value: Any,
    *,
    event_ts: float,
    available_at: float | None = None,
    tenant_id: str | None = "acme",
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "entity_id": entity_id,
        "feature_name": feature_name,
        "value": value,
        "event_ts": event_ts,
    }
    if tenant_id is not None:
        record["tenant_id"] = tenant_id
    if available_at is not None:
        record["available_at"] = available_at
    record.update(extra)
    return record


# ---------------------------------------------------------------------------
# SchemaRegistry
# ---------------------------------------------------------------------------


def test_schema_registry_validation_defaults_and_unknowns() -> None:
    registry = SchemaRegistry()
    schema = EventSchema(
        name="event",
        version=1,
        fields={
            "event_id": FieldSpec("event_id", ("string",), required=True),
            "event_type": FieldSpec("event_type", ("string",), required=True),
            "event_ts": FieldSpec("event_ts", ("number",), required=True),
            "count": FieldSpec("count", ("integer",), default=2),
            "flag": FieldSpec("flag", ("boolean",), nullable=True),
            "kind": FieldSpec("kind", ("string",), enum=("a", "b")),
            "anything": FieldSpec("anything", ("any",)),
        },
    )
    registry.register(schema)
    assert registry.versions("event") == [1]
    assert registry.latest_version("event") == 1
    normalized = registry.validate(
        "event",
        1,
        {"event_id": "e1", "event_type": "click", "event_ts": 1.5, "kind": "a"},
    )
    assert normalized["count"] == 2
    assert normalized["flag"] is None
    assert "anything" not in normalized

    with pytest.raises(SchemaValidationError, match="Missing required field"):
        registry.validate("event", 1, {"event_id": "e1", "event_type": "click"})
    with pytest.raises(SchemaValidationError, match="type"):
        registry.validate("event", 1, {"event_id": "e1", "event_type": "click", "event_ts": True})
    with pytest.raises(SchemaValidationError, match="Unknown field"):
        registry.validate(
            "event",
            1,
            {"event_id": "e1", "event_type": "click", "event_ts": 1, "extra": 1},
        )
    with pytest.raises(SchemaValidationError, match="must be one of"):
        registry.validate(
            "event",
            1,
            {"event_id": "e1", "event_type": "click", "event_ts": 1, "kind": "c"},
        )
    with pytest.raises(SchemaValidationError, match="null"):
        registry.validate(
            "event",
            1,
            {"event_id": "e1", "event_type": "click", "event_ts": 1, "count": None},
        )
    with pytest.raises(SchemaValidationError, match="Unknown schema"):
        registry.get("missing", 1)
    with pytest.raises(SchemaValidationError):
        registry.register(schema)
    with pytest.raises(SchemaValidationError):
        registry.register(EventSchema(name="event", version=1, fields={}))
    with pytest.raises(SchemaValidationError):
        FieldSpec("", ("string",))
    with pytest.raises(SchemaValidationError):
        FieldSpec("x", ("bad",))
    with pytest.raises(SchemaValidationError):
        registry.register(EventSchema(name="bad", version=1, fields={"x": FieldSpec("y")}))
    with pytest.raises(SchemaValidationError):
        registry.register(EventSchema(name="v", version=0))
    with pytest.raises(SchemaValidationError, match="already registered"):
        registry.register(EventSchema(name="v", version=1))
        registry.register(EventSchema(name="v", version=1))


def test_schema_registry_additive_evolution_rejects_breaking_changes() -> None:
    registry = SchemaRegistry()
    registry.register(
        EventSchema(
            name="event",
            version=1,
            fields={
                "event_id": FieldSpec("event_id", ("string",), required=True),
                "event_ts": FieldSpec("event_ts", ("number",), required=True),
            },
        )
    )
    evolved = registry.evolve(
        "event",
        2,
        add_optional={"channel": FieldSpec("channel", ("string",), default="web")},
        description="add channel",
    )
    assert evolved.version == 2
    assert registry.latest_version("event") == 2
    assert registry.validate("event", 2, {"event_id": "e1", "event_ts": 1.0})["channel"] == "web"
    assert registry.validate("event", 1, {"event_id": "e1", "event_ts": 1.0}) == {
        "event_id": "e1",
        "event_ts": 1.0,
    }

    with pytest.raises(SchemaEvolutionError, match="greater than latest"):
        registry.evolve("event", 2)
    with pytest.raises(SchemaEvolutionError, match="existing field"):
        registry.evolve("event", 3, add_optional={"event_id": FieldSpec("event_id")})
    with pytest.raises(SchemaEvolutionError, match="required field"):
        registry.evolve(
            "event",
            3,
            add_optional={"tenant": FieldSpec("tenant", ("string",), required=True)},
        )
    with pytest.raises(SchemaValidationError, match="Unknown schema"):
        registry.evolve("missing", 1)
    with pytest.raises(SchemaValidationError, match="field map key"):
        registry.evolve("event", 3, add_optional={"x": FieldSpec("y")})


# ---------------------------------------------------------------------------
# DurableEventLog
# ---------------------------------------------------------------------------


def test_event_log_batch_duplicates_late_watermark_and_fetch(tmp_path: Any) -> None:
    log = DurableEventLog(str(tmp_path / "events.db"), late_tolerance_s=5.0)
    result = log.append_events(
        "acme",
        [
            _event("e1", event_ts=100.0),
            _event("e1", event_ts=100.0),  # within-batch duplicate idempotency key
            _event("e2", event_ts=200.0, event_type="purchase"),
        ],
    )
    assert result["accepted"] == 2
    assert result["duplicates"] == 1
    assert result["late"] == 0
    assert result["accepted_event_ids"] == ["e1", "e2"]

    # Cross-batch duplicate is idempotent and does not change watermark.
    result2 = log.append_events(
        "acme", [_event("e1", event_ts=100.0), _event("e3", event_ts=150.0)]
    )
    assert result2["duplicates"] == 1
    assert result2["accepted"] == 1
    # e3 is 50 seconds behind watermark 200 with a 5-second tolerance: late.
    assert result2["late"] == 1
    # Reordered event far behind watermark is marked late.
    result3 = log.append_events("acme", [_event("e4", event_ts=10.0)])
    assert result3["late"] == 1
    assert log.watermark("acme") == 200.0

    # Another tenant is isolated and has its own watermark.
    other = log.append_events("globex", [_event("g1", event_ts=50.0, tenant_id="globex")])
    assert other["accepted"] == 1
    assert log.watermark("globex") == 50.0
    assert [e["event_id"] for e in log.fetch_events("acme")] == ["e4", "e1", "e3", "e2"]
    assert [e["event_id"] for e in log.fetch_events("globex")] == ["g1"]
    filtered = log.fetch_events("acme", start_ts=140.0, event_type="purchase")
    assert [e["event_id"] for e in filtered] == ["e2"]
    assert filtered[0]["payload"] == {"value": 1}
    assert filtered[0]["is_late"] is False
    assert log.fetch_events("acme", user_id="nobody") == []

    status = log.status("acme")
    assert status["event_count"] == 4
    assert status["accepted_total"] == 4
    assert status["duplicates_total"] == 2
    assert status["late_total"] == 2
    assert status["watermark_ts"] == 200.0
    assert status["queue_depth"] == 4
    assert status["cursors"] == []
    with pytest.raises(ValueError, match="limit"):
        log.fetch_events("acme", limit=0)
    with pytest.raises(ValueError, match="limit"):
        log.fetch_events("acme", limit=6000)
    with pytest.raises(SchemaValidationError):
        log.append_events("acme", "not-a-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DurableEventLog(str(tmp_path / "events.db"), max_batch_size=0)
    with pytest.raises(ValueError):
        DurableEventLog(str(tmp_path / "events.db"), max_rows=0)
    with pytest.raises(ValueError):
        DurableEventLog(str(tmp_path / "events.db"), late_tolerance_s=-1)
    with pytest.raises(ValueError):
        DurableEventLog(str(tmp_path / "missing-dir" / "events.db"))
    assert log.append_events("acme", [])["accepted"] == 0
    log.close()
    with pytest.raises(IngestionError, match="closed"):
        log.append_events("acme", [_event("late")])
    log.close()


def test_event_log_idempotency_conflict_is_dead_lettered(tmp_path: Any) -> None:
    log = DurableEventLog(str(tmp_path / "events.db"))
    first = log.append_events("acme", [_event("e1", event_ts=100.0)])
    assert first["accepted"] == 1
    assert first["conflicts"] == 0

    # Same key, same payload: idempotent duplicate.
    retry = log.append_events("acme", [_event("e1", event_ts=100.0)])
    assert retry["duplicates"] == 1
    assert retry["conflicts"] == 0

    # Same key, different payload: rejected as a conflict, stored event unchanged.
    conflict = log.append_events("acme", [_event("e1", event_ts=100.0, payload={"value": 99})])
    assert conflict["accepted"] == 0
    assert conflict["duplicates"] == 0
    assert conflict["conflicts"] == 1
    assert conflict["dead_lettered"] == 1
    assert conflict["conflict_keys"] == ["e1"]
    events = log.fetch_events("acme")
    assert len(events) == 1
    assert events[0]["payload"] == {"value": 1}

    # A conflicting replay within one batch is also dead-lettered.
    in_batch = log.append_events(
        "acme",
        [
            _event("e2", event_ts=110.0),
            _event("e2", event_ts=110.0, payload={"value": 2}),
        ],
    )
    assert in_batch["accepted"] == 1
    assert in_batch["conflicts"] == 1
    assert in_batch["dead_lettered"] == 1
    dlq = log.dead_letters("acme")
    assert len(dlq) == 2
    assert all("conflict" in entry["reason"] for entry in dlq)
    assert log.status("acme")["dead_letters_open"] == 2
    assert log.integrity_check("acme")["valid"] is True
    log.close()


def test_event_log_envelope_fields_are_part_of_identity(tmp_path: Any) -> None:
    path = str(tmp_path / "events.db")
    log = DurableEventLog(path)
    original = {
        "event_id": "env-1",
        "event_type": "click",
        "user_id": "u1",
        "request_id": "req-1",
        "item_id": 7,
        "event_ts": 100.0,
        "available_at": 100.5,
        "metadata": {"source": "sdk"},
        "payload": {"value": 1.0},
    }
    assert log.append_events("acme", [original])["accepted"] == 1
    log.close()

    reopened = DurableEventLog(path)
    try:
        # The full envelope is hashed, not only payload/metadata: changing only
        # available_at or user_id after restart must dead-letter as a conflict.
        changed_available = reopened.append_events("acme", [{**original, "available_at": 101.0}])
        assert changed_available["accepted"] == 0
        assert changed_available["conflicts"] == 1
        assert changed_available["dead_lettered"] == 1
        changed_user = reopened.append_events("acme", [{**original, "user_id": "u2"}])
        assert changed_user["conflicts"] == 1
        changed_request = reopened.append_events("acme", [{**original, "request_id": "req-2"}])
        assert changed_request["conflicts"] == 1
        exact = reopened.append_events("acme", [original])
        assert exact["duplicates"] == 1
        assert exact["conflicts"] == 0
        stored = reopened.fetch_events("acme")
        assert len(stored) == 1
        assert stored[0]["user_id"] == "u1"
        assert stored[0]["available_at"] == 100.5
        assert reopened.status("acme")["dead_letters_open"] == 3
        assert reopened.integrity_check("acme")["valid"] is True
    finally:
        reopened.close()


def test_event_log_tenant_isolation_and_validation_dlq(tmp_path: Any) -> None:
    log = DurableEventLog(str(tmp_path / "events.db"))
    with pytest.raises(TenantIsolationError):
        log.append_events("acme", [_event("e1", tenant_id="globex", event_ts=1.0)])
    with pytest.raises(TenantIsolationError):
        log.append_events("acme", [_event("e1", tenant_id="globex", event_ts="bad")])
    # Payload declarations mismatching tenant are rejected even in mixed batches.
    assert log.fetch_events("acme") == []

    result = log.append_events(
        "acme",
        [
            _event("ok", event_ts=5.0),
            _event("bad-type", event_type="unknown", event_ts=5.0),
            _event("bad-ts", event_ts="not-a-number"),  # type: ignore[arg-type]
            {"event_type": "click", "event_ts": 5.0},  # missing id
            {
                "event_id": "bad-json",
                "event_type": "click",
                "event_ts": 5.0,
                "payload": {"x": float("nan")},
            },
            "not-a-mapping",
        ],
    )
    assert result["accepted"] == 1
    assert result["dead_lettered"] == 5
    assert len(result["dead_letters"]) == 5
    dlq = log.dead_letters("acme")
    assert len(dlq) == 5
    assert all(entry["replayed_at"] is None for entry in dlq)
    assert log.dead_letters("globex") == []
    assert log.status("acme")["dead_letters_open"] == 5

    # Invalid dead letters stay in DLQ on replay and do not create extra rows.
    retry = log.replay_dead_letters("acme")
    assert retry["replayed"] == 0
    assert len(retry["failed"]) == 5
    assert len(log.dead_letters("acme")) == 5

    log.close()


def test_event_log_dead_letter_replay_after_schema_evolution(tmp_path: Any) -> None:
    registry = SchemaRegistry()
    registry.register(
        EventSchema(
            name="event",
            version=1,
            allow_unknown=True,
            fields={
                "event_id": FieldSpec("event_id", ("string",), required=True),
                "event_type": FieldSpec("event_type", ("string",), required=True),
                "event_ts": FieldSpec("event_ts", ("number",), required=True),
            },
        )
    )
    log = DurableEventLog(str(tmp_path / "events.db"), registry=registry, schema_name="event")
    raw = _event("v2", event_ts=10.0, schema_version=2, channel="mobile")
    first = log.append_events("acme", [raw])
    assert first["accepted"] == 0
    assert first["dead_lettered"] == 1
    assert "Unknown schema" in first["dead_letters"][0]["reason"]
    registry.evolve("event", 2, add_optional={"channel": FieldSpec("channel", ("string",))})
    retry = log.replay_dead_letters("acme")
    assert retry["replayed"] == 1
    assert retry["failed"] == []
    assert log.dead_letters("acme") == []
    assert [e["event_id"] for e in log.fetch_events("acme")] == ["v2"]
    # Replaying again is a no-op because the original DLQ row is marked replayed.
    assert log.replay_dead_letters("acme")["replayed"] == 0
    assert len(log.dead_letters("acme", include_replayed=True)) == 1
    log.close()


def test_event_log_replay_cursors_are_deterministic_and_durable(tmp_path: Any) -> None:
    path = str(tmp_path / "events.db")
    log = DurableEventLog(path)
    log.append_events(
        "acme",
        [
            _event("b", event_ts=20.0),
            _event("a", event_ts=10.0),
            _event("c", event_ts=20.0),
            _event("d", event_ts=30.0),
        ],
    )
    page1 = log.replay("acme", "consumer-1", limit=2)
    assert [e["event_id"] for e in page1] == ["a", "b"]
    page2 = log.replay("acme", "consumer-1", limit=2)
    assert [e["event_id"] for e in page2] == ["c", "d"]
    assert log.replay("acme", "consumer-1", limit=2) == []
    # Different consumer gets full log from the start.
    assert [e["event_id"] for e in log.replay("acme", "consumer-2", limit=10)] == [
        "a",
        "b",
        "c",
        "d",
    ]
    reset = log.replay("acme", "consumer-1", limit=1, reset=True)
    assert [e["event_id"] for e in reset] == ["a"]
    assert log.replay("globex", "consumer-1", limit=10) == []
    status = log.status("acme")
    names = {c["consumer_name"]: c for c in status["cursors"]}
    assert names["consumer-1"]["last_seq"] == 2
    assert names["consumer-2"]["last_seq"] == 4
    with pytest.raises(ValueError):
        log.replay("acme", "consumer-1", limit=0)
    with pytest.raises(SchemaValidationError):
        log.replay("", "consumer-1")
    log.close()

    reopened = DurableEventLog(path)
    assert reopened.replay("acme", "consumer-1", limit=10)[0]["event_id"] == "b"
    assert reopened.status("acme")["event_count"] == 4
    reopened.close()


def test_event_log_backpressure_prune_integrity_and_restart(tmp_path: Any) -> None:
    path = str(tmp_path / "events.db")
    log = DurableEventLog(path, max_batch_size=2, max_rows=3)
    with pytest.raises(BackpressureError, match="max_batch_size"):
        log.append_events("acme", [_event("a"), _event("b"), _event("c")])
    assert log.status("acme")["event_count"] == 0
    log.append_events("acme", [_event("a", event_ts=10.0), _event("b", event_ts=20.0)])
    with pytest.raises(BackpressureError, match="max_rows"):
        log.append_events("acme", [_event("c", event_ts=30.0), _event("d", event_ts=40.0)])
    assert log.status("acme")["event_count"] == 2
    log.append_events("acme", [_event("c", event_ts=30.0)])
    # Pruning frees capacity and deletes old events only for this tenant.
    log.append_events("globex", [_event("g", event_ts=1.0, tenant_id="globex")])
    pruned = log.prune("acme", before_ts=25.0)
    assert pruned["events_deleted"] == 2
    assert [e["event_id"] for e in log.fetch_events("acme")] == ["c"]
    assert [e["event_id"] for e in log.fetch_events("globex")] == ["g"]
    assert log.integrity_check()["valid"] is True
    assert log.integrity_check("acme")["checked"] == 1
    log.close()

    reopened = DurableEventLog(path)
    assert [e["event_id"] for e in reopened.fetch_events("acme")] == ["c"]
    assert reopened.status("acme")["watermark_ts"] == 30.0
    reopened.close()

    # Tamper with a stored payload directly; integrity check must detect it.
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE events SET payload_json = ? WHERE tenant_id = ? AND event_id = ?",
        ('{"tampered":true}', "acme", "c"),
    )
    conn.commit()
    conn.close()
    check = DurableEventLog(path)
    integrity = check.integrity_check("acme")
    assert integrity["valid"] is False
    assert any("hash mismatch" in err for err in integrity["errors"])
    check.close()


# ---------------------------------------------------------------------------
# DurableDecisionOutcomeLog
# ---------------------------------------------------------------------------


def test_decision_outcome_log_idempotency_attribution_and_dlq(tmp_path: Any) -> None:
    ledger = DurableDecisionOutcomeLog(str(tmp_path / "outcomes.db"))
    decisions = [
        {
            "decision_id": "d1",
            "user_id": "u1",
            "session_id": "s1",
            "decision_ts": 100.0,
            "policy_id": "candidate",
            "policy_version": "pv_1",
            "model_version": "0.2.0",
            "selected_items": [1, 2, 3],
            "propensities": [1.0, 1.0, 1.0],
        },
        {
            "decision_id": "d2",
            "user_id": "u1",
            "decision_ts": 200.0,
            "selected_items": ["2", "4"],
            "propensities": {"2": 0.5, "4": 0.5},
        },
        {
            "decision_id": "d1",
            "user_id": "u1",
            "decision_ts": 100.0,
            "selected_items": [1],
            "propensities": [1.0],
        },
    ]
    recorded = ledger.record_decisions("acme", decisions)
    assert recorded["accepted"] == 2
    assert recorded["duplicates"] == 0
    assert recorded["conflicts"] == 1
    assert recorded["dead_lettered"] == 1
    assert recorded["conflict_decision_ids"] == ["d1"]
    retried = ledger.record_decisions("acme", [decisions[0]])
    assert retried["duplicates"] == 1
    assert retried["conflicts"] == 0
    assert ledger.record_decisions("acme", [])["accepted"] == 0
    with pytest.raises(TenantIsolationError):
        ledger.record_decisions("acme", [{"decision_id": "x", "tenant_id": "globex"}])
    bad = ledger.record_decisions(
        "acme",
        [
            {"decision_id": "bad1", "propensities": [1.0, 2.0], "selected_items": [1]},
            {"decision_id": "bad2", "decision_ts": "oops"},
            "not-a-mapping",
        ],
    )
    assert bad["dead_lettered"] == 3
    with pytest.raises(BackpressureError):
        ledger.record_decisions("acme", [{"decision_id": str(i)} for i in range(1001)])
    assert (
        ledger.record_decisions("acme", [{"decision_id": "x", "selected_items": [True]}])[
            "dead_lettered"
        ]
        == 1
    )
    assert (
        ledger.record_decisions(
            "acme", [{"decision_id": "y", "selected_items": [1], "metadata": []}]
        )["dead_lettered"]
        == 1
    )

    outcomes = [
        {
            "outcome_id": "o1",
            "outcome_type": "impression",
            "item_id": 1,
            "user_id": "u1",
            "event_ts": 101.0,
        },
        {
            "outcome_id": "o2",
            "outcome_type": "click",
            "item_id": 2,
            "user_id": "u1",
            "value": 1.0,
            "event_ts": 102.0,
        },
        {
            "outcome_id": "o3",
            "outcome_type": "purchase",
            "item_id": 2,
            "user_id": "u1",
            "value": 19.5,
            "event_ts": 150.0,
        },
        {
            "outcome_id": "o4",
            "outcome_type": "click",
            "item_id": 4,
            "user_id": "u1",
            "event_ts": 250.0,
        },
        # Item 9 was never in d1/d2: must remain unattributed.
        {
            "outcome_id": "o5",
            "outcome_type": "click",
            "item_id": 9,
            "user_id": "u1",
            "event_ts": 260.0,
        },
        # Explicit decision outside window: unattributed.
        {
            "outcome_id": "o6",
            "decision_id": "d1",
            "outcome_type": "conversion",
            "item_id": 1,
            "user_id": "u1",
            "event_ts": 5000.0,
        },
        {
            "outcome_id": "o7",
            "outcome_type": "dwell",
            "item_id": 1,
            "user_id": "u1",
            "value": 12.5,
            "metadata": {"seconds": 12.5},
            "event_ts": 103.0,
        },
        # Duplicate within batch and against stored outcome.
        {
            "outcome_id": "o1",
            "outcome_type": "impression",
            "item_id": 1,
            "user_id": "u1",
            "event_ts": 101.0,
        },
    ]
    result = ledger.record_outcomes("acme", outcomes)
    assert result["accepted"] == 7
    assert result["duplicates"] == 1
    assert result["conflicts"] == 0
    # Same key with different content: conflict, not a silent duplicate.
    dup = ledger.record_outcomes(
        "acme",
        [{"outcome_id": "o1", "outcome_type": "impression", "event_ts": 101.0}],
    )
    assert dup["duplicates"] == 0
    assert dup["conflicts"] == 1
    assert dup["dead_lettered"] == 1
    exact = ledger.record_outcomes("acme", [outcomes[0]])
    assert exact["duplicates"] == 1
    assert exact["conflicts"] == 0
    bad_outcomes = ledger.record_outcomes(
        "acme",
        [
            {"outcome_id": "bad1", "outcome_type": "unknown", "event_ts": 1.0},
            {"outcome_id": "bad2", "outcome_type": "click", "event_ts": 1.0, "value": float("inf")},
            {"outcome_type": "click", "event_ts": 1.0},
            {"outcome_id": "bad4", "outcome_type": "click", "event_ts": 1.0, "item_id": True},
            {"outcome_id": "bad5", "outcome_type": "click", "event_ts": 1.0, "metadata": []},
        ],
    )
    assert bad_outcomes["dead_lettered"] == 5
    assert ledger.record_outcomes("acme", [])["accepted"] == 0
    assert ledger.record_outcomes("globex", [])["duplicates"] == 0
    with pytest.raises(TenantIsolationError):
        ledger.record_outcomes(
            "acme",
            [{"outcome_id": "x", "outcome_type": "click", "event_ts": 1.0, "tenant_id": "globex"}],
        )
    with pytest.raises(BackpressureError):
        ledger.record_outcomes(
            "acme",
            [
                {"outcome_id": f"big{i}", "outcome_type": "click", "event_ts": 1.0}
                for i in range(1001)
            ],
        )

    attribution = ledger.attribute_outcomes("acme", attribution_window_s=100.0)
    by_id = {row["outcome"]["outcome_id"]: row for row in attribution["outcomes"]}
    # o1/o2/o3/o7 attach to d1 (d2 starts at 200); o4 attaches to d2.
    assert by_id["o1"]["decision_id"] == "d1"
    assert by_id["o2"]["decision_id"] == "d1"
    assert by_id["o3"]["decision_id"] == "d1"
    assert by_id["o7"]["decision_id"] == "d1"
    assert by_id["o4"]["decision_id"] == "d2"
    assert by_id["o5"]["attributed"] is False
    assert by_id["o6"]["attributed"] is False
    assert attribution["summary"]["total"] == 7
    assert attribution["summary"]["attributed"] == 5
    assert attribution["summary"]["unattributed"] == 2
    assert attribution["summary"]["by_type"]["purchase"]["value"] == pytest.approx(19.5)
    assert attribution["summary"]["total_value"] == pytest.approx(
        1.0 + 1.0 + 19.5 + 1.0 + 1.0 + 1.0 + 12.5
    )

    # Smaller window excludes outcomes more than 10 units after d1.
    narrow = ledger.attribute_outcomes("acme", attribution_window_s=3.0)
    narrow_by_id = {row["outcome"]["outcome_id"]: row for row in narrow["outcomes"]}
    assert narrow_by_id["o2"]["decision_id"] == "d1"
    assert narrow_by_id["o3"]["attributed"] is False
    assert narrow_by_id["o4"]["attributed"] is False

    explicit = ledger.attribute_outcomes("acme", decision_id="d2", attribution_window_s=100.0)
    assert [row["outcome"]["outcome_id"] for row in explicit["outcomes"]] == ["o4"]
    assert explicit["summary"]["total"] == 1
    assert explicit["summary"]["attributed"] == 1
    typed = ledger.attribute_outcomes("acme", outcome_types=["purchase"])
    assert typed["summary"]["total"] == 1
    filtered = ledger.list_outcomes("acme", user_id="u1", outcome_type="click")
    assert [o["outcome_id"] for o in filtered] == ["o2", "o4", "o5"]
    assert ledger.list_decisions("globex") == []
    assert ledger.list_outcomes("globex") == []
    assert ledger.attribute_outcomes("globex")["summary"]["total"] == 0

    status = ledger.status("acme")
    assert status["decision_count"] == 2
    assert status["outcome_count"] == 7
    assert status["outcomes_duplicates_total"] == 2
    assert status["decisions_dead_lettered_total"] == 6
    assert status["outcomes_dead_lettered_total"] == 6
    assert status["dead_letters_open"] == 12
    assert ledger.integrity_check("acme")["valid"] is True
    ledger.close()

    reopened = DurableDecisionOutcomeLog(str(tmp_path / "outcomes.db"))
    assert reopened.status("acme")["decision_count"] == 2
    assert len(reopened.list_outcomes("acme")) == 7
    reopened.close()


def test_decision_outcome_log_integrity_and_restart(tmp_path: Any) -> None:
    path = str(tmp_path / "outcomes.db")
    ledger = DurableDecisionOutcomeLog(path)
    ledger.record_decisions(
        "acme",
        [{"decision_id": "d1", "decision_ts": 1.0, "selected_items": [5]}],
    )
    ledger.record_outcomes(
        "acme",
        [
            {
                "outcome_id": "o1",
                "decision_id": "d1",
                "item_id": 5,
                "outcome_type": "click",
                "event_ts": 2.0,
            }
        ],
    )
    assert ledger.integrity_check() == {
        "valid": True,
        "checked": 1,
        "sqlite_integrity": "ok",
        "errors": [],
    }
    ledger.close()
    conn = sqlite3.connect(path)
    conn.execute("UPDATE outcomes SET value = 999.0 WHERE outcome_id = 'o1'")
    conn.commit()
    conn.close()
    reopened = DurableDecisionOutcomeLog(path)
    result = reopened.integrity_check("acme")
    assert result["valid"] is False
    assert "hash mismatch" in result["errors"][0]
    with pytest.raises(IngestionError, match="closed"):
        reopened.close()
        reopened.record_decisions("acme", [{"decision_id": "d2"}])
    reopened.close()


# ---------------------------------------------------------------------------
# DurableFeatureHistory
# ---------------------------------------------------------------------------


def test_feature_history_pit_leakage_reconstruction_latest_and_missingness(
    tmp_path: Any,
) -> None:
    history = DurableFeatureHistory(str(tmp_path / "features.db"), late_tolerance_s=5.0)
    now = time.time()
    result = history.append_features(
        "acme",
        [
            _feature("u1", "age", 19, event_ts=10.0),
            _feature("u1", "age", 20, event_ts=100.0),
            # Record whose event time is early but availability is in the future.
            _feature("u1", "future_feature", 1, event_ts=100.0, available_at=now + 3600.0),
            _feature("u1", "country", "IN", event_ts=150.0),
            _feature("u1", "age", 21, event_ts=200.0),
            _feature("u1", "age", 21, event_ts=200.0),  # duplicate
            # A correction (same event_ts, later available_at) must win when known.
            _feature("u1", "score", 0.1, event_ts=300.0, available_at=305.0),
            _feature("u1", "score", 0.9, event_ts=300.0, available_at=320.0),
            _feature("u2", "age", 30, event_ts=100.0),
            _feature("u2", "score", 0.5, event_ts=50.0, available_at=now + 3600.0),
        ],
    )
    assert result["accepted"] == 9
    assert result["duplicates"] == 1
    assert result["conflicts"] == 0
    # Same identity tuple with a different value is a dead-lettered conflict, not a duplicate.
    conflict = history.append_features("acme", [_feature("u1", "age", 99, event_ts=200.0)])
    assert conflict["accepted"] == 0
    assert conflict["conflicts"] == 1
    assert conflict["dead_lettered"] == 1
    assert conflict["conflict_records"][0]["feature_name"] == "age"
    assert history.query("acme", "u1", as_of_ts=200.0)["features"]["age"]["value"] == 21
    assert history.integrity_check("acme")["valid"] is True
    # u2's older events arrive after u1 pushed the tenant watermark to 300.
    assert result["late"] == 2
    globex = history.append_features(
        "globex", [_feature("u2", "age", 30, tenant_id="globex", event_ts=90.0)]
    )
    assert globex["accepted"] == 1
    assert history.watermark("acme") == 300.0
    assert history.watermark("globex") == 90.0

    # Event-time cutoff: age=20 at t=150 (latest event_ts <= 150).
    snap = history.query("acme", "u1", as_of_ts=150.0, feature_names=["age", "country", "score"])
    assert snap["features"]["age"]["value"] == 20
    assert snap["features"]["country"]["value"] == "IN"
    assert "score" not in snap["features"]
    assert snap["missing_feature_names"] == ["score"]
    assert snap["count"] == 2

    # Knowledge-time cutoff: at knowledge_ts=310, score correction 0.9 (available 320) must not leak.
    snap2 = history.query("acme", "u1", as_of_ts=400.0, knowledge_ts=310.0)
    assert snap2["features"]["score"]["value"] == 0.1
    assert snap2["features"]["age"]["value"] == 21
    snap3 = history.query("acme", "u1", as_of_ts=400.0, knowledge_ts=330.0)
    assert snap3["features"]["score"]["value"] == 0.9
    assert snap3["features"]["score"]["available_at"] == 320.0
    # Latest all features also excludes event_ts > as_of and future available_at.
    latest = history.latest_all_features("acme", "u1", as_of_ts=250.0)
    assert "future_feature" not in latest["features"]
    assert "score" not in latest["features"]
    assert latest["features"]["age"]["value"] == 21

    # Future available_at never leaks even if caller asks for a future knowledge_ts.
    future_snap = history.query("acme", "u1", as_of_ts=now + 10_000.0, knowledge_ts=now + 20_000.0)
    assert "future_feature" not in future_snap["features"]
    future_u2 = history.latest_all_features(
        "acme", "u2", as_of_ts=now + 10_000.0, knowledge_ts=now + 20_000.0
    )
    assert "score" not in future_u2["features"]
    assert future_u2["features"]["age"]["value"] == 30

    # Tenant isolation: globex record invisible to acme and vice versa.
    assert history.query("acme", "u2", as_of_ts=90.0)["features"] == {}
    assert history.query("globex", "u2", as_of_ts=90.0)["features"]["age"]["value"] == 30
    assert history.latest_all_features("globex", "u1", as_of_ts=1000.0)["features"] == {}
    assert history.replay_records("globex")[0]["tenant_id"] == "globex"

    # Historical reconstruction returns ordered snapshots.
    snaps = history.reconstruct("acme", "u1", [300.0, 100.0, 100.0], knowledge_ts=330.0)
    assert [s["as_of_ts"] for s in snaps] == [100.0, 300.0]
    assert snaps[0]["features"]["age"]["value"] == 20
    assert snaps[1]["features"]["age"]["value"] == 21
    assert snaps[1]["features"]["score"]["value"] == 0.9
    with pytest.raises(ValueError):
        history.query("acme", "u1", as_of_ts=float("nan"))
    with pytest.raises(ValueError):
        history.query("acme", "u1", as_of_ts=1.0, knowledge_ts=float("inf"))
    empty_names = history.query("acme", "u1", as_of_ts=100.0, feature_names=[])
    assert empty_names["features"] == {}
    assert history.query("acme", "u1", as_of_ts=100.0, feature_names=["missing"])[
        "missing_feature_names"
    ] == ["missing"]

    missing = history.missingness(
        "acme",
        ["u1", "u2"],
        ["age", "score", "unknown"],
        as_of_ts=250.0,
        knowledge_ts=now + 20_000.0,
    )
    assert missing["entities"] == 2
    assert missing["missing_counts"] == {"age": 0, "score": 2, "unknown": 2}
    assert missing["missing_fraction"]["score"] == pytest.approx(1.0)
    assert missing["missing_fraction"]["unknown"] == pytest.approx(1.0)
    assert history.missingness("acme", [], ["age"], as_of_ts=1.0)["missing_fraction"] == {
        "age": 0.0
    }

    replay = history.replay_records("acme", start_ts=100.0, end_ts=250.0)
    assert replay[0]["event_ts"] == 100.0
    assert all(100.0 <= r["event_ts"] <= 250.0 for r in replay)
    with pytest.raises(ValueError):
        history.replay_records("acme", limit=0)
    status = history.status("acme")
    assert status["record_count"] == 9
    assert status["entity_count"] == 2
    assert status["feature_count"] == 4
    assert status["accepted_total"] == 9
    assert status["duplicates_total"] == 1
    assert status["late_total"] == 2
    assert status["watermark_ts"] == 300.0
    assert status["watermark_lag_s"] is not None and status["watermark_lag_s"] >= 0.0
    history.close()


def test_feature_history_tenant_isolation_dlq_backpressure_prune_integrity_restart(
    tmp_path: Any,
) -> None:
    path = str(tmp_path / "features.db")
    bp = DurableFeatureHistory(str(tmp_path / "features_bp.db"), max_batch_size=2, max_records=3)
    history = DurableFeatureHistory(path, max_batch_size=10, max_records=100)
    with pytest.raises(TenantIsolationError):
        bp.append_features("acme", [_feature("u1", "age", 1, event_ts=1.0, tenant_id="globex")])
    with pytest.raises(BackpressureError, match="max_batch_size"):
        bp.append_features(
            "acme",
            [
                _feature("u1", "x", 1, event_ts=1.0),
                _feature("u1", "x", 2, event_ts=2.0),
                _feature("u1", "x", 3, event_ts=3.0),
            ],
        )
    with pytest.raises(ValueError):
        DurableFeatureHistory(str(tmp_path / "features.db"), max_records=0)
    with pytest.raises(ValueError):
        DurableFeatureHistory(str(tmp_path / "features.db"), max_batch_size=0)
    with pytest.raises(ValueError):
        DurableFeatureHistory(str(tmp_path / "features.db"), late_tolerance_s=-1)
    with pytest.raises(ValueError):
        DurableFeatureHistory(str(tmp_path / "missing" / "features.db"))
    bp.append_features(
        "acme",
        [
            _feature("u1", "x", 1, event_ts=10.0),
            _feature("u1", "x", 2, event_ts=20.0),
        ],
    )
    with pytest.raises(BackpressureError, match="max_records"):
        bp.append_features(
            "acme",
            [
                _feature("u1", "y", 1, event_ts=30.0),
                _feature("u1", "y", 2, event_ts=40.0),
            ],
        )
    assert bp.status("acme")["record_count"] == 2
    assert bp.prune("acme", before_event_ts=15.0)["records_deleted"] == 1
    bp.close()

    with pytest.raises(TenantIsolationError):
        history.append_features(
            "acme",
            [
                _feature("u1", "x", 1, event_ts=10.0),
                _feature("u1", "x", 2, event_ts=20.0, tenant_id="globex"),
            ],
        )
    assert history.status("acme")["record_count"] == 0
    history.append_features(
        "acme",
        [
            _feature("u1", "x", 1, event_ts=10.0),
            _feature("u1", "x", 2, event_ts=20.0),
        ],
    )
    appended = history.append_features(
        "acme",
        [
            _feature("u1", "y", 1, event_ts=30.0),
            _feature("u2", "x", 1, event_ts=5.0),
            _feature("u2", "x", float("nan"), event_ts=5.0),
            {"entity_id": "u2", "feature_name": "x", "value": 1, "tenant_id": "acme"},
            "bad",
            _feature("u1", "q", None, event_ts=5.0, schema_version=2),
        ],
    )
    assert appended["accepted"] == 3
    assert appended["dead_lettered"] == 3
    # Null feature value with schema_version 2 is valid JSON data.
    null_snapshot = history.query("acme", "u1", as_of_ts=10.0, knowledge_ts=time.time())
    assert null_snapshot["features"]["q"]["value"] is None
    assert null_snapshot["features"]["q"]["schema_version"] == 2
    status = history.status("acme")
    assert status["dead_lettered_total"] == 3
    assert status["dead_letters_open"] == 3
    dlq = history.dead_letters("acme")
    assert len(dlq) == 3
    retry = history.replay_dead_letters("acme")
    assert retry["replayed"] == 0
    assert len(retry["failed"]) == 3
    assert len(history.dead_letters("acme")) == 3
    with pytest.raises(ValueError):
        history.replay_dead_letters("acme", limit=0)
    with pytest.raises(ValueError):
        history.dead_letters("acme", limit=0)
    assert history.dead_letters("globex") == []

    # Prune acme old records only: x@10, u2/x@5 and u1/q@5 are removed.
    pruned = history.prune("acme", before_event_ts=15.0)
    assert pruned["records_deleted"] == 3
    remaining = history.replay_records("acme")
    assert [record["event_ts"] for record in remaining] == [20.0, 30.0]
    assert all(record["event_ts"] >= 15.0 for record in remaining)
    assert history.integrity_check("acme")["valid"] is True
    assert history.integrity_check()["valid"] is True
    history.close()
    with pytest.raises(IngestionError, match="closed"):
        history.status("acme")
    history.close()

    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE feature_records SET value_json = ? WHERE tenant_id = ? AND feature_name = ?",
        ("999", "acme", "y"),
    )
    conn.commit()
    conn.close()
    reopened = DurableFeatureHistory(path)
    integrity = reopened.integrity_check("acme")
    assert integrity["valid"] is False
    assert any("value hash mismatch" in err for err in integrity["errors"])
    # Restart preserved decisions on data and counters.
    assert reopened.status("acme")["record_count"] == len(remaining)
    reopened.close()


def test_decision_outcome_dead_letter_inspection_and_controlled_replay(tmp_path: Any) -> None:
    path = str(tmp_path / "outcomes-dlq.db")
    ledger = DurableDecisionOutcomeLog(path)
    ledger.record_decisions(
        "acme", [{"decision_id": "d1", "selected_items": [1], "propensities": [1.0]}]
    )
    conflict = ledger.record_decisions(
        "acme", [{"decision_id": "d1", "selected_items": [2], "propensities": [1.0]}]
    )
    assert conflict["conflicts"] == 1
    bad = ledger.record_decisions(
        "acme", [{"decision_id": "recover", "selected_items": [1], "propensities": [1.0, 2.0]}]
    )
    assert bad["dead_lettered"] == 1
    ledger.record_decisions("globex", [{"decision_id": "g1", "selected_items": [1]}])
    ledger.record_decisions(
        "globex", [{"decision_id": "g1", "selected_items": [2], "propensities": [1.0]}]
    )
    assert len(ledger.dead_letters("acme")) == 2
    assert len(ledger.dead_letters("globex")) == 1
    # Simulate an operator-corrected payload for the validation dead letter.
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE outcome_dead_letters SET raw_json = ? WHERE tenant_id = ? AND outcome_id = ?",
        (
            '{"decision_id":"recover","selected_items":[1],"propensities":[1.0],"user_id":"u1"}',
            "acme",
            "recover",
        ),
    )
    conn.commit()
    conn.close()
    replayed = ledger.replay_dead_letters("acme")
    assert replayed["replayed"] == 1
    assert len(replayed["failed"]) == 1
    assert "conflict" in replayed["failed"][0]["reason"]
    # Failed terminal conflicts stay open and are not duplicated by replay.
    assert len(ledger.dead_letters("acme")) == 1
    rows = ledger.dead_letters("acme", include_replayed=True)
    assert any(row["outcome_id"] == "recover" and row["replayed_at"] is not None for row in rows)
    assert ledger.status("acme")["dead_letters_open"] == 1
    ledger.close()
