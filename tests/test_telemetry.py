"""Tests for the OpenTelemetry-compatible telemetry bridge."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from causal_stream import telemetry


class FakeSpan:
    def __init__(self, name: str, attributes: dict[str, Any]) -> None:
        self.name = name
        self.attributes = dict(attributes)
        self.events: list[tuple[str, dict[str, Any] | None]] = []
        self.exceptions: list[BaseException] = []
        self.statuses: list[Any] = []
        self.ended = False

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, attributes))

    def record_exception(self, exc: BaseException) -> None:
        self.exceptions.append(exc)

    def set_status(self, status: Any) -> None:
        self.statuses.append(status)

    def end(self) -> None:
        self.ended = True


class FakeManager:
    def __init__(self, span: FakeSpan) -> None:
        self.span = span

    def __enter__(self) -> FakeSpan:
        return self.span

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.span.ended = True


class FakeTracer:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []

    def start_as_current_span(self, name: str, attributes: dict[str, Any] | None = None) -> Any:
        span = FakeSpan(name, attributes or {})
        self.spans.append(span)
        return FakeManager(span)

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> FakeSpan:
        span = FakeSpan(name, attributes or {})
        self.spans.append(span)
        return span


class FakeCounter:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple[float, dict[str, Any]]] = []

    def add(self, value: float, attributes: dict[str, Any]) -> None:
        self.calls.append((value, dict(attributes)))


class FakeMeter:
    def __init__(self) -> None:
        self.counters: dict[str, FakeCounter] = {}

    def create_counter(self, name: str) -> FakeCounter:
        counter = self.counters.setdefault(name, FakeCounter(name))
        return counter


@pytest.fixture(autouse=True)
def _reset_telemetry() -> Any:
    telemetry.set_tracer(None)
    yield
    telemetry.set_tracer(None)


def test_status_reports_api_and_noop_provider_without_sdk() -> None:
    status = telemetry.telemetry_status()
    assert isinstance(status, telemetry.TelemetryStatus)
    assert status["otel_api_available"] is True
    assert status["tracer_available"] is True
    # Only opentelemetry-api is installed in this environment: no SDK provider records.
    assert status["recording"] is False
    assert status["tracer_override"] is False
    with telemetry.start_span("noop.span", {"tenant_id": "acme"}) as span:
        span.set_attribute("ignored", 1)
    # A no-op context must never raise and must not count as a recorded span.
    assert telemetry.telemetry_status()["spans_started"] == 0
    assert telemetry.add_counter("noop.counter", 1) is False


def test_sanitize_attributes_drops_sensitive_and_bounds_values() -> None:
    long_text = "x" * 400
    cleaned = telemetry.sanitize_attributes(
        {
            "http.method": "GET",
            "http route": "/v1/rank",
            "status.code": 200,
            "ok": True,
            "empty": None,
            "tenant_id": "acme",
            "user_id": "u-1",
            "user_email": "a@example.com",
            "authorization": "Bearer secret",
            "api_key": "cs_live_abc",
            "password": "hunter2",
            "dsn": "postgresql://user:pw@host/db",
            "client_ip": "203.0.113.7",
            "user_hash": "a1b2c3d4e5f6",
            "tenant_hash": "not-a-hex-digest!",
            "nested": {"tenant": "acme"},
            "items": [1, 2, 3],
            "long": long_text,
            123: "numeric-key",
        }
    )
    assert cleaned["http.method"] == "GET"
    assert cleaned["http_route"] == "/v1/rank"
    assert cleaned["status.code"] == 200
    assert cleaned["ok"] is True
    assert cleaned["user_hash"] == "a1b2c3d4e5f6"
    assert "tenant_hash" not in cleaned
    assert "attr_123" in cleaned  # non-alpha prefix is normalized
    for dropped in (
        "empty",
        "tenant_id",
        "user_id",
        "user_email",
        "authorization",
        "api_key",
        "password",
        "dsn",
        "client_ip",
        "nested",
        "items",
    ):
        assert dropped not in cleaned
    assert len(cleaned["long"]) == 256


def test_start_span_records_sanitized_attributes_and_success_status() -> None:
    tracer = FakeTracer()
    telemetry.set_tracer(tracer, meter=FakeMeter())
    with telemetry.start_span(
        "recommendation.preview",
        {
            "http.method": "POST",
            "tenant_id": "acme",
            "api_key": "cs_live_secret",
            "user_hash": "0123456789abcdef",
            "optional": None,
            "latency_ms": 12.5,
        },
    ) as span:
        span.add_event("retrieved")
    assert len(tracer.spans) == 1
    recorded = tracer.spans[0]
    assert recorded.name == "recommendation.preview"
    assert recorded.attributes["http.method"] == "POST"
    assert recorded.attributes["user_hash"] == "0123456789abcdef"
    assert recorded.attributes["latency_ms"] == 12.5
    assert "tenant_id" not in recorded.attributes
    assert "api_key" not in recorded.attributes
    assert "optional" not in recorded.attributes
    assert recorded.ended is True
    # With a fake tracer injected, status reports and counters reflect recording.
    status = telemetry.telemetry_status()
    assert status["recording"] is True
    assert status["tracer_override"] is True
    assert status["spans_started"] == 1
    assert status["spans_errored"] == 0


def test_start_span_marks_error_and_reraises() -> None:
    tracer = FakeTracer()
    telemetry.set_tracer(tracer)
    with (
        pytest.raises(ValueError, match="boom"),
        telemetry.start_span("causal.ope", {"estimator": "dr"}),
    ):
        raise ValueError("boom")
    recorded = tracer.spans[0]
    assert recorded.ended is True
    assert len(recorded.exceptions) == 1
    assert isinstance(recorded.exceptions[0], ValueError)
    assert recorded.attributes["error.type"] == "ValueError"
    # Error messages are never copied into span attributes.
    assert "boom" not in str(recorded.attributes)
    assert len(recorded.statuses) >= 1
    status = telemetry.telemetry_status()
    assert status["spans_errored"] == 1


def test_start_span_tolerates_tracer_without_context_manager() -> None:
    class SpanOnlyTracer:
        def __init__(self) -> None:
            self.span: FakeSpan | None = None

        def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> FakeSpan:
            self.span = FakeSpan(name, attributes or {})
            return self.span

    tracer = SpanOnlyTracer()
    telemetry.set_tracer(tracer)
    with telemetry.start_span("rollout.advance", {"stage": "canary"}) as span:
        span.set_attribute("step", 2)
    assert tracer.span is not None
    assert tracer.span.attributes["stage"] == "canary"
    assert tracer.span.attributes["step"] == 2
    assert tracer.span.ended is True


def test_tracer_failure_is_isolated() -> None:
    class BrokenTracer:
        def start_as_current_span(self, name: str, attributes: Any = None) -> Any:
            raise RuntimeError("collector misconfigured")

    telemetry.set_tracer(BrokenTracer())
    with telemetry.start_span("broken.span") as span:
        span.set_attribute("k", "v")
    assert telemetry.telemetry_status()["spans_started"] == 0


def test_add_counter_records_values_and_sanitizes_attributes() -> None:
    meter = FakeMeter()
    telemetry.set_tracer(FakeTracer(), meter=meter)
    assert telemetry.add_counter(
        "causalstream.ope.evaluations", 2, {"estimator": "ips", "tenant_id": "acme"}
    )
    assert telemetry.add_counter("causalstream.ope.evaluations", 1.5) is True
    counter = meter.counters["causalstream.ope.evaluations"]
    assert counter.calls == [(2.0, {"estimator": "ips"}), (1.5, {})]
    assert telemetry.add_counter("bad", float("nan")) is False
    assert telemetry.add_counter("bad", "not-a-number") is False
    status = telemetry.telemetry_status()
    assert status["registered_counters"] == 1
    assert status["counters_recorded"] == 2


def test_instrumented_wraps_sync_and_async_functions() -> None:
    tracer = FakeTracer()
    telemetry.set_tracer(tracer)

    @telemetry.instrumented("retrieval.search", attributes={"source": "item_item"})
    def add(a: int, b: int = 1) -> int:
        return a + b

    @telemetry.instrumented(
        "ranking.score",
        attributes=lambda items, **_: {"item_count": len(items)},
    )
    async def score(items: list[int]) -> int:
        return sum(items)

    assert add(2, b=3) == 5
    assert add.__name__ == "add"
    assert asyncio.run(score([1, 2, 3])) == 6
    assert [span.name for span in tracer.spans] == ["retrieval.search", "ranking.score"]
    assert tracer.spans[0].attributes == {"source": "item_item"}
    assert tracer.spans[1].attributes == {"item_count": 3}
    assert all(span.ended for span in tracer.spans)


def test_instrumented_records_attribute_callable_failure_as_empty() -> None:
    tracer = FakeTracer()
    telemetry.set_tracer(tracer)

    def broken_attributes(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("cannot derive")

    @telemetry.instrumented("rollout.step", attributes=broken_attributes)
    def step() -> str:
        return "ok"

    assert step() == "ok"
    assert tracer.spans[0].attributes == {}


def test_noop_fallback_when_otel_package_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "_HAS_OTEL", False)
    monkeypatch.setattr(telemetry, "_otel_trace", None)
    monkeypatch.setattr(telemetry, "_otel_metrics", None)
    status = telemetry.telemetry_status()
    assert status["otel_api_available"] is False
    assert status["tracer_available"] is False
    assert status["recording"] is False
    with telemetry.start_span("offline.span", {"tenant_id": "acme"}) as span:
        span.set_attribute("x", 1)
        span.add_event("event")
        span.record_exception(RuntimeError("ignored"))
    assert telemetry.add_counter("offline.counter", 1) is False
    assert isinstance(span, telemetry._NoopSpan)
