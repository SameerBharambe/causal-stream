"""Optional Stage 2/3 external scale connectors (ClickHouse, Kafka/Redpanda).

All connectors are opt-in via environment variables and never add mandatory
runtime dependencies to the core Stage 1 service:

* ``CAUSALSTREAM_REDIS_URL`` — wired directly to :class:`causal_stream.lakehouse.RedisOnlineStore`
* ``KAFKA_BOOTSTRAP_SERVERS`` — Redpanda / Kafka bootstrap servers for outbox CDC fan-out
* ``CLICKHOUSE_URL`` — ClickHouse HTTP endpoint for columnar OLAP / OPE sinks

Status helpers redact credentials and never echo secret URL userinfo.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ClickHouseSink",
    "KafkaOutboxProducer",
    "KafkaRelayConfig",
    "parse_kafka_bootstrap",
    "scale_backends_status",
]


def _safe_endpoint_label(raw_url: str) -> str:
    """Return ``scheme://host[:port]`` with userinfo, path, and query redacted."""
    parsed = urllib.parse.urlparse(raw_url.strip())
    if not parsed.scheme or not parsed.hostname:
        return "invalid"
    host = parsed.hostname
    if parsed.port is not None:
        return f"{parsed.scheme}://{host}:{parsed.port}"
    return f"{parsed.scheme}://{host}"


def _validate_http_url(raw_url: str, name: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{name} must be an http:// or https:// URL with a hostname")
    return cleaned


def parse_kafka_bootstrap(raw: str) -> tuple[str, ...]:
    """Validate comma-separated ``host:port`` Kafka/Redpanda bootstrap entries."""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("KAFKA_BOOTSTRAP_SERVERS must contain at least one host:port entry")
    validated: list[str] = []
    for entry in items:
        if ":" not in entry:
            raise ValueError(f"Invalid Kafka bootstrap entry (expected host:port): {entry!r}")
        host, port_s = entry.rsplit(":", 1)
        if not host or not port_s.isdigit():
            raise ValueError(f"Invalid Kafka bootstrap entry: {entry!r}")
        port = int(port_s)
        if port < 1 or port > 65535:
            raise ValueError(f"Kafka bootstrap port out of range: {port}")
        validated.append(f"{host}:{port}")
    return tuple(validated)


@dataclass(frozen=True)
class KafkaRelayConfig:
    """Validated configuration for an outbox-to-Kafka/Redpanda relay."""

    bootstrap_servers: tuple[str, ...]
    topic: str = "causalstream.audit.events"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> KafkaRelayConfig | None:
        source = os.environ if env is None else env
        raw = source.get("KAFKA_BOOTSTRAP_SERVERS", "").strip()
        if not raw:
            return None
        topic = source.get("KAFKA_OUTBOX_TOPIC", "causalstream.audit.events").strip()
        if not topic:
            raise ValueError("KAFKA_OUTBOX_TOPIC must be non-empty")
        return cls(bootstrap_servers=parse_kafka_bootstrap(raw), topic=topic)

    def status(self) -> dict[str, Any]:
        return {
            "configured": True,
            "brokers": list(self.bootstrap_servers),
            "topic": self.topic,
        }


class KafkaOutboxProducer:
    """Real Kafka/Redpanda producer that publishes JSON events with tenant keying.

    Uses ``kafka-python`` lazily when installed (or accepts any injectable
    producer exposing ``send(topic, key=..., value=...)`` and ``flush()``).
    """

    def __init__(
        self,
        config: KafkaRelayConfig,
        *,
        producer: Any | None = None,
    ) -> None:
        self.config = config
        self._owns_producer = producer is None
        if producer is not None:
            self._producer = producer
        else:
            try:
                from kafka import KafkaProducer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "kafka-python is required when KAFKA_BOOTSTRAP_SERVERS is used without an "
                    "injected producer"
                ) from exc
            self._producer = KafkaProducer(
                bootstrap_servers=list(config.bootstrap_servers),
                acks="all",
                retries=3,
            )

    def publish(self, *, tenant_id: str, event_key: str, payload: Mapping[str, Any]) -> None:
        """Publish one idempotently keyed event to the configured topic."""
        tid = tenant_id.strip()
        ekey = event_key.strip()
        if not tid or not ekey:
            raise ValueError("tenant_id and event_key are required")
        key_bytes = f"{tid}:{ekey}".encode("utf-8")
        value_bytes = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        self._producer.send(self.config.topic, key=key_bytes, value=value_bytes)

    def flush(self) -> None:
        if hasattr(self._producer, "flush"):
            self._producer.flush()

    def close(self) -> None:
        if self._owns_producer and hasattr(self._producer, "close"):
            self._producer.close()


class ClickHouseSink:
    """Lightweight ClickHouse HTTP JSONEachRow sink with zero third-party deps."""

    def __init__(
        self,
        url: str,
        *,
        database: str = "causalstream_olap",
        timeout_s: float = 2.0,
    ) -> None:
        self.url = _validate_http_url(url, "CLICKHOUSE_URL")
        if not database.strip():
            raise ValueError("database must be non-empty")
        self.database = database.strip()
        self.timeout_s = max(0.1, float(timeout_s))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ClickHouseSink | None:
        source = os.environ if env is None else env
        raw = source.get("CLICKHOUSE_URL", "").strip()
        if not raw:
            return None
        db = source.get("CLICKHOUSE_DB", "causalstream_olap").strip() or "causalstream_olap"
        return cls(raw, database=db)

    def ping(self) -> bool:
        """Return True if ClickHouse ``/ping`` responds HTTP 200."""
        req = urllib.request.Request(f"{self.url}/ping", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
                return bool(resp.status == 200)
        except (OSError, urllib.error.URLError):
            return False

    def insert_json_each_row(self, table: str, rows: Sequence[Mapping[str, Any]]) -> int:
        """Write batch rows to ClickHouse using HTTP ``FORMAT JSONEachRow``."""
        if not table or not table.replace("_", "").isalnum():
            raise ValueError(f"Invalid ClickHouse table name: {table!r}")
        if not rows:
            return 0
        query = urllib.parse.urlencode(
            {
                "database": self.database,
                "query": f"INSERT INTO {table} FORMAT JSONEachRow",
            }
        )
        body = ("\n".join(json.dumps(dict(row), sort_keys=True) for row in rows) + "\n").encode(
            "utf-8"
        )
        req = urllib.request.Request(
            f"{self.url}/?{query}",
            data=body,
            headers={"Content-Type": "application/x-ndjson"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
            if resp.status >= 400:
                raise RuntimeError(f"ClickHouse insert failed with HTTP {resp.status}")
        return len(rows)


def scale_backends_status(env: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Report redacted configuration status for optional Stage 2/3 scale backends."""
    source = os.environ if env is None else env
    redis_raw = source.get("CAUSALSTREAM_REDIS_URL", "").strip()
    kafka_raw = source.get("KAFKA_BOOTSTRAP_SERVERS", "").strip()
    ch_raw = source.get("CLICKHOUSE_URL", "").strip()

    kafka_status: dict[str, Any] = {"configured": False}
    if kafka_raw:
        try:
            kafka_status = KafkaRelayConfig(
                bootstrap_servers=parse_kafka_bootstrap(kafka_raw),
                topic=source.get("KAFKA_OUTBOX_TOPIC", "causalstream.audit.events").strip()
                or "causalstream.audit.events",
            ).status()
        except ValueError as exc:
            kafka_status = {"configured": False, "error": str(exc)}

    ch_status: dict[str, Any] = {"configured": False}
    if ch_raw:
        try:
            _validate_http_url(ch_raw, "CLICKHOUSE_URL")
            ch_status = {"configured": True, "endpoint": _safe_endpoint_label(ch_raw)}
        except ValueError as exc:
            ch_status = {"configured": False, "error": str(exc)}

    return {
        "redis": {
            "configured": bool(redis_raw),
            "endpoint": _safe_endpoint_label(redis_raw) if redis_raw else None,
        },
        "kafka": kafka_status,
        "clickhouse": ch_status,
    }
