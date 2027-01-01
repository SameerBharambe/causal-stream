"""Focused unit tests for optional Stage 2/3 scale connectors."""

from __future__ import annotations

import urllib.request
from typing import Any

import pytest

from causal_stream.scale_connectors import (
    ClickHouseSink,
    KafkaOutboxProducer,
    KafkaRelayConfig,
    parse_kafka_bootstrap,
    scale_backends_status,
)


def test_scale_backends_status_unconfigured() -> None:
    status = scale_backends_status({})
    assert status["redis"] == {"configured": False, "endpoint": None}
    assert status["kafka"] == {"configured": False}
    assert status["clickhouse"] == {"configured": False}


def test_scale_backends_status_redacts_credentials() -> None:
    status = scale_backends_status(
        {
            "CAUSALSTREAM_REDIS_URL": "redis://user:supersecret@valkey.internal:6379/0",
            "KAFKA_BOOTSTRAP_SERVERS": "redpanda:29092, broker2:9092",
            "CLICKHOUSE_URL": "https://admin:secret@ch.internal:8443/db?token=abc",
        }
    )
    assert status["redis"]["configured"] is True
    assert status["redis"]["endpoint"] == "redis://valkey.internal:6379"
    assert "supersecret" not in str(status)
    assert "secret" not in str(status)
    assert "token=abc" not in str(status)
    assert status["kafka"]["brokers"] == ["redpanda:29092", "broker2:9092"]
    assert status["clickhouse"]["endpoint"] == "https://ch.internal:8443"


def test_parse_kafka_bootstrap_rejects_bad_entries() -> None:
    with pytest.raises(ValueError, match="at least one"):
        parse_kafka_bootstrap(" , ")
    with pytest.raises(ValueError, match="host:port"):
        parse_kafka_bootstrap("redpanda")
    with pytest.raises(ValueError, match="out of range"):
        parse_kafka_bootstrap("redpanda:70000")
    assert KafkaRelayConfig.from_env({}) is None


def test_clickhouse_sink_insert_formats_ndjson(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
        captured["url"] = req.full_url
        captured["body"] = req.data
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    sink = ClickHouseSink("http://clickhouse:8123", database="analytics", timeout_s=1.5)
    written = sink.insert_json_each_row("impressions", [{"tenant_id": "t1", "item": 42}])
    assert written == 1
    assert "database=analytics" in captured["url"]
    assert b'"item": 42' in captured["body"]
    assert captured["timeout"] == 1.5
    with pytest.raises(ValueError, match="Invalid ClickHouse table name"):
        sink.insert_json_each_row("bad;drop table", [{"a": 1}])


def test_kafka_outbox_producer_publishes_tenant_keyed_json() -> None:
    sent: list[tuple[str, bytes, bytes]] = []
    flushed: list[bool] = []

    class _FakeProducer:
        def send(self, topic: str, *, key: bytes, value: bytes) -> None:
            sent.append((topic, key, value))

        def flush(self) -> None:
            flushed.append(True)

    cfg = KafkaRelayConfig(bootstrap_servers=("redpanda:29092",), topic="cs.events")
    prod = KafkaOutboxProducer(cfg, producer=_FakeProducer())
    prod.publish(tenant_id="t1", event_key="evt-9", payload={"action": "rank"})
    prod.flush()

    assert sent == [("cs.events", b"t1:evt-9", b'{"action":"rank"}')]
    assert flushed == [True]
    with pytest.raises(ValueError, match="tenant_id and event_key"):
        prod.publish(tenant_id=" ", event_key="evt-9", payload={})
