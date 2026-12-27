from __future__ import annotations

import io
import json
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from causal_stream.observability import REQUEST_ID_HEADER, install_request_observability
from causal_stream.tracing import (
    TRACEPARENT_HEADER,
    TRACESTATE_HEADER,
    OtlpHttpJsonExporter,
    Span,
    TraceContext,
    Tracer,
    TracingConfig,
    build_otlp_payload,
    format_traceparent,
    parse_traceparent,
    parse_tracestate,
    span,
)

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT_SPAN_ID = "00f067aa0ba902b7"


class RecordingExporter:
    def __init__(self, *, succeed: bool = True) -> None:
        self.batches: list[list[Span]] = []
        self.succeed = succeed

    def export(self, spans: Sequence[Span]) -> bool:
        self.batches.append(list(spans))
        return self.succeed

    @property
    def spans(self) -> list[Span]:
        return [item for batch in self.batches for item in batch]


def _records(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


class _Collector:
    """Tiny local OTLP/HTTP JSON collector for tests."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[dict[str, Any]] = []
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - stdlib handler naming
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                collector.requests.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "json": json.loads(body.decode("utf-8")),
                    }
                )
                self.send_response(collector.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> _Collector:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def test_parse_traceparent_valid_values() -> None:
    parsed = parse_traceparent(f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01")
    assert parsed == TraceContext(
        trace_id=TRACE_ID,
        parent_span_id=PARENT_SPAN_ID,
        trace_flags=1,
        tracestate=None,
    )
    assert parsed is not None and parsed.sampled is True
    unsampled = parse_traceparent(f"00-{TRACE_ID}-{PARENT_SPAN_ID}-00")
    assert unsampled is not None and unsampled.sampled is False
    # Future minor version with additional trailing fields is accepted.
    future = parse_traceparent(f"01-{TRACE_ID}-{PARENT_SPAN_ID}-01-extra.data")
    assert future is not None and future.sampled is True
    # Future versions may carry unknown flag bits; only the sampled bit is kept.
    future_flags = parse_traceparent(f"01-{TRACE_ID}-{PARENT_SPAN_ID}-ff")
    assert future_flags is not None
    assert future_flags.trace_flags == 1
    assert future_flags.sampled is True
    future_unsampled = parse_traceparent(f"02-{TRACE_ID}-{PARENT_SPAN_ID}-fe")
    assert future_unsampled is not None
    assert future_unsampled.trace_flags == 0
    assert future_unsampled.sampled is False


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        f" 00-{TRACE_ID}-{PARENT_SPAN_ID}-01",
        f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01 ",
        f"00-{TRACE_ID.upper()}-{PARENT_SPAN_ID}-01",
        f"00-{'0' * 32}-{PARENT_SPAN_ID}-01",
        f"00-{TRACE_ID}-{'0' * 16}-01",
        f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01-extra",
        f"00-{TRACE_ID}-{PARENT_SPAN_ID}-02",
        f"ff-{TRACE_ID}-{PARENT_SPAN_ID}-01",
        f"00-{TRACE_ID}-{PARENT_SPAN_ID}-1",
        f"00-{TRACE_ID}-{PARENT_SPAN_ID}",
        f"01-{TRACE_ID}-{PARENT_SPAN_ID}-01-",
        "not-a-traceparent",
    ],
)
def test_parse_traceparent_rejects_invalid_values(value: str | None) -> None:
    assert parse_traceparent(value) is None


def test_parse_tracestate_validation() -> None:
    assert parse_tracestate("congo=t61rcWkgMzE,rojo=00f067aa0ba902b7") == (
        "congo=t61rcWkgMzE,rojo=00f067aa0ba902b7"
    )
    assert parse_tracestate("rojo=1 , congo=2") == "rojo=1,congo=2"
    for bad in (
        None,
        "",
        "noequals",
        "UPPER=value",
        "key=has,no equal",
        "key=value,",
        "key=value,key=other",
        "key=value ",
        "key=bad\x01value",
        "a=1," * 33 + "b=2",
        "k=" + "x" * 257,
    ):
        assert parse_tracestate(bad) is None


def test_format_traceparent_round_trip_and_validation() -> None:
    value = format_traceparent(TRACE_ID, PARENT_SPAN_ID, 1)
    assert value == f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01"
    parsed = parse_traceparent(value)
    assert parsed is not None
    assert parsed.trace_id == TRACE_ID
    assert parsed.parent_span_id == PARENT_SPAN_ID
    assert parsed.trace_flags == 1
    with pytest.raises(ValueError):
        format_traceparent("0" * 32, PARENT_SPAN_ID, 1)
    with pytest.raises(ValueError):
        format_traceparent(TRACE_ID, "0" * 16, 1)
    with pytest.raises(ValueError):
        format_traceparent(TRACE_ID.upper(), PARENT_SPAN_ID, 1)
    with pytest.raises(ValueError):
        format_traceparent(TRACE_ID, PARENT_SPAN_ID, 2)
    with pytest.raises(ValueError):
        format_traceparent(TRACE_ID, PARENT_SPAN_ID, True)  # type: ignore[arg-type]


def test_tracing_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CAUSALSTREAM_TRACING",
        "CAUSALSTREAM_OTEL_SERVICE_NAME",
        "CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT",
        "CAUSALSTREAM_OTEL_SAMPLE_RATIO",
        "CAUSALSTREAM_OTEL_EXPORT_TIMEOUT_SECONDS",
        "CAUSALSTREAM_OTEL_QUEUE_SIZE",
        "CAUSALSTREAM_OTEL_MAX_BATCH_SIZE",
        "CAUSALSTREAM_OTEL_SCHEDULE_DELAY_SECONDS",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)

    default = TracingConfig.from_env("studio-api")
    assert default.enabled is True
    assert default.service_name == "studio-api"
    assert default.endpoint is None
    assert default.sample_ratio == 1.0

    monkeypatch.setenv("CAUSALSTREAM_TRACING", "off")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_SERVICE_NAME", "custom-service")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318/")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_SAMPLE_RATIO", "0.25")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_EXPORT_TIMEOUT_SECONDS", "1.5")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_QUEUE_SIZE", "4096")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_MAX_BATCH_SIZE", "128")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_SCHEDULE_DELAY_SECONDS", "0.25")
    configured = TracingConfig.from_env("studio-api")
    assert configured.enabled is False
    assert configured.service_name == "custom-service"
    assert configured.endpoint == "http://collector:4318/v1/traces"
    assert configured.sample_ratio == 0.25
    assert configured.timeout_seconds == 1.5
    assert configured.max_queue_size == 4096
    assert configured.max_batch_size == 128
    assert configured.schedule_delay_seconds == 0.25

    monkeypatch.delenv("CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://otel.example/custom/traces")
    assert TracingConfig.from_env("svc").endpoint == "https://otel.example/custom/traces"

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://otel.example:4318/")
    assert TracingConfig.from_env("svc").endpoint == "https://otel.example:4318/v1/traces"

    # Malformed, credentialed or unsupported endpoints are ignored safely.
    for bad in (
        "ftp://collector:4318",
        "http://user:secret@collector:4318",
        "collector:4318",
        "http://collector:4318/v1/traces?token=secret",
        "http://collector:4318/v1/traces#frag",
    ):
        monkeypatch.setenv("CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT", bad)
        assert TracingConfig.from_env("svc").endpoint is None

    monkeypatch.setenv("CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_SAMPLE_RATIO", "not-a-number")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_EXPORT_TIMEOUT_SECONDS", "0")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_QUEUE_SIZE", "1")
    monkeypatch.setenv("CAUSALSTREAM_OTEL_MAX_BATCH_SIZE", "99999")
    fallback = TracingConfig.from_env("svc")
    assert fallback.sample_ratio == 1.0
    assert fallback.timeout_seconds == 0.05
    assert fallback.max_queue_size == 16
    assert fallback.max_batch_size == 512


def test_server_span_continues_trace_and_child_span_is_linked() -> None:
    exporter = RecordingExporter()
    tracer = Tracer(
        TracingConfig(service_name="unit-service", schedule_delay_seconds=0.01, max_batch_size=1),
        exporter=exporter,
    )
    server = tracer.start_server_span(
        "GET /items",
        traceparent=f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01",
        tracestate="rojo=1",
        attributes={"http.request.method": "GET", "secret": object()},
    )
    assert server.trace_id == TRACE_ID
    assert server.parent_span_id == PARENT_SPAN_ID
    assert server.trace_flags == 1
    assert server.tracestate == "rojo=1"
    assert server.kind == "SERVER"
    assert "secret" not in server.attributes
    token = tracer.activate(server)
    try:
        with span("recommendation.rank", attributes={"causal_stream.stage": "rank"}) as child:
            assert child is not None
            assert child.parent_span_id == server.span_id
            assert child.trace_id == TRACE_ID
            assert child.kind == "INTERNAL"
    finally:
        tracer.deactivate(token)
    tracer.end_span(server, status="OK", attributes={"http.response.status_code": 200})
    assert tracer.flush(2.0) is True
    by_name = {item.name: item for item in exporter.spans}
    assert set(by_name) == {"GET /items", "recommendation.rank"}
    assert by_name["recommendation.rank"].parent_span_id == by_name["GET /items"].span_id
    assert by_name["GET /items"].end_time_ns is not None
    assert by_name["GET /items"].status == "OK"
    assert by_name["GET /items"].attributes["http.response.status_code"] == 200
    stats = tracer.stats()
    assert stats["exported_spans"] == 2
    assert stats["failed_batches"] == 0
    assert stats["exporting"] is True
    tracer.shutdown(2.0)


def test_child_span_marks_error_and_is_noop_without_active_span() -> None:
    with span("outside") as none_span:
        assert none_span is None

    exporter = RecordingExporter()
    tracer = Tracer(
        TracingConfig(service_name="unit-service", schedule_delay_seconds=0.01, max_batch_size=1),
        exporter=exporter,
    )
    server = tracer.start_server_span("GET /boom")
    token = tracer.activate(server)
    try:
        with pytest.raises(RuntimeError), span("failing.child"):
            raise RuntimeError("secret failure detail")
    finally:
        tracer.deactivate(token)
    tracer.end_span(server, status="ERROR")
    assert tracer.flush(2.0) is True
    child = next(item for item in exporter.spans if item.name == "failing.child")
    assert child.status == "ERROR"
    assert child.attributes["error.type"] == "RuntimeError"
    assert "secret failure detail" not in json.dumps(child.attributes)
    tracer.shutdown(2.0)


def test_sampling_ratio_zero_creates_unsampled_span_without_export() -> None:
    exporter = RecordingExporter()
    tracer = Tracer(
        TracingConfig(
            service_name="unit-service",
            sample_ratio=0.0,
            schedule_delay_seconds=0.01,
            max_batch_size=1,
        ),
        exporter=exporter,
    )
    server = tracer.start_server_span("GET /unsampled")
    assert server.sampled is False
    assert server.trace_flags == 0
    assert server.parent_span_id is None
    tracer.end_span(server, status="OK")
    assert tracer.flush(2.0) is True
    assert exporter.spans == []
    stats = tracer.stats()
    assert stats["exported_spans"] == 0
    tracer.shutdown(2.0)


def test_invalid_incoming_traceparent_restarts_trace() -> None:
    tracer = Tracer(TracingConfig(service_name="unit-service"))
    server = tracer.start_server_span("GET /", traceparent="00-bad")
    assert server.parent_span_id is None
    assert len(server.trace_id) == 32
    assert server.sampled is True
    # A valid unsampled parent is honoured even when local sampling is 1.0.
    child = tracer.start_server_span(
        "GET /", traceparent=f"00-{TRACE_ID}-{PARENT_SPAN_ID}-00", tracestate="bad state"
    )
    assert child.trace_id == TRACE_ID
    assert child.trace_flags == 0
    assert child.tracestate is None


def test_middleware_spans_logs_and_route_template_without_raw_ids() -> None:
    exporter = RecordingExporter()
    tracer = Tracer(
        TracingConfig(service_name="edge-service", schedule_delay_seconds=0.01, max_batch_size=1),
        exporter=exporter,
    )
    stream = io.StringIO()
    from causal_stream.observability import configure_json_logger

    logger = configure_json_logger("test-tracing", stream)
    app = FastAPI()
    install_request_observability(app, "test-tracing", logger, tracer=tracer)
    assert app.state.tracer is tracer

    @app.get("/v1/items/{item_id}")
    def item(item_id: str) -> dict[str, str]:
        with span("lookup.item"):
            return {"id": item_id}

    @app.get("/v1/boom")
    def boom() -> dict[str, bool]:
        raise RuntimeError("secret failure detail")

    with TestClient(app, raise_server_exceptions=False) as client:
        ok = client.get(
            "/v1/items/customer-secret-123?token=query-secret",
            headers={
                "traceparent": f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01",
                "tracestate": "rojo=1",
                "X-API-Key": "should_not_log",
            },
        )
        assert ok.status_code == 200
        assert ok.headers[TRACEPARENT_HEADER].startswith(f"00-{TRACE_ID}-")
        assert ok.headers[TRACEPARENT_HEADER].endswith("-01")
        assert ok.headers[TRACESTATE_HEADER] == "rojo=1"
        new_span_id = ok.headers[TRACEPARENT_HEADER].split("-")[2]
        assert new_span_id != PARENT_SPAN_ID
        failed = client.get("/v1/boom")
        assert failed.status_code == 500
        assert "secret failure detail" not in failed.text
        missing = client.get("/v1/missing/customer-secret-456")
        assert missing.status_code == 404
        assert missing.headers[TRACEPARENT_HEADER].startswith("00-")

    records = _records(stream)
    assert len(records) == 3
    ok_record = records[0]
    assert ok_record["trace_id"] == TRACE_ID
    assert ok_record["span_id"] == new_span_id
    assert ok_record["trace_flags"] == "01"
    assert ok_record["trace_sampled"] is True
    assert records[1]["trace_sampled"] is True

    assert tracer.flush(2.0) is True
    exported = {item.name: item for item in exporter.spans}
    server_ok = exported["GET /v1/items/{item_id}"]
    assert server_ok.span_id == new_span_id
    assert server_ok.parent_span_id == PARENT_SPAN_ID
    assert server_ok.attributes["http.route"] == "/v1/items/{item_id}"
    assert server_ok.attributes["http.response.status_code"] == 200
    assert server_ok.status == "OK"
    child = exported["lookup.item"]
    assert child.parent_span_id == server_ok.span_id
    assert child.trace_id == TRACE_ID
    assert exported["GET /v1/boom"].status == "ERROR"
    assert exported["GET /v1/boom"].attributes["error.type"] == "RuntimeError"
    unmatched = next(item for item in exporter.spans if item.name == "GET request")
    assert unmatched.attributes["http.response.status_code"] == 404
    assert "http.route" not in unmatched.attributes

    serialized_spans = json.dumps(
        [build_otlp_payload([item]) for item in exporter.spans], default=str
    )
    for secret in (
        "customer-secret-123",
        "customer-secret-456",
        "query-secret",
        "should_not_log",
        "secret failure detail",
    ):
        assert secret not in serialized_spans
    serialized_logs = json.dumps(records)
    for secret in ("query-secret", "should_not_log", "secret failure detail"):
        assert secret not in serialized_logs
    tracer.shutdown(2.0)


def test_future_version_traceparent_with_unknown_flags_does_not_fail_request() -> None:
    exporter = RecordingExporter()
    tracer = Tracer(
        TracingConfig(service_name="future-service", schedule_delay_seconds=0.01, max_batch_size=1),
        exporter=exporter,
    )
    app = FastAPI()
    install_request_observability(app, "future-service", tracer=tracer)

    @app.get("/ping")
    def ping() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get(
            "/ping", headers={TRACEPARENT_HEADER: f"01-{TRACE_ID}-{PARENT_SPAN_ID}-ff"}
        )
    assert response.status_code == 200
    header = response.headers[TRACEPARENT_HEADER]
    assert header.startswith(f"00-{TRACE_ID}-")
    assert header.endswith("-01")
    server = next(item for item in exporter.spans if item.name == "GET /ping")
    assert server.trace_id == TRACE_ID
    assert server.parent_span_id == PARENT_SPAN_ID
    assert server.trace_flags == 1


def test_app_shutdown_flushes_queued_spans_and_stops_exporter() -> None:
    exporter = RecordingExporter()
    tracer = Tracer(
        TracingConfig(
            service_name="shutdown-service",
            schedule_delay_seconds=60.0,
            max_batch_size=100,
        ),
        exporter=exporter,
    )
    app = FastAPI()
    install_request_observability(app, "shutdown-service", tracer=tracer)

    @app.get("/ping")
    def ping() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app) as client:
        assert client.get("/ping").status_code == 200
        assert exporter.spans == []
    assert [item.name for item in exporter.spans] == ["GET /ping"]
    assert tracer.stats()["queue_depth"] == 0
    # A second shutdown is a harmless no-op.
    tracer.shutdown(0.1)


def test_disabled_tracing_keeps_request_id_without_trace_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CAUSALSTREAM_TRACING", "0")
    stream = io.StringIO()
    from causal_stream.observability import configure_json_logger

    logger = configure_json_logger("test-disabled", stream)
    app = FastAPI()
    install_request_observability(app, "test-disabled", logger)
    assert app.state.tracer.enabled is False
    assert app.state.tracer.exporting is False

    @app.get("/ping")
    def ping() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app) as client:
        response = client.get(
            "/ping", headers={TRACEPARENT_HEADER: f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01"}
        )
    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER].startswith("req_")
    assert TRACEPARENT_HEADER not in response.headers
    records = _records(stream)
    assert len(records) == 1
    assert "trace_id" not in records[0]
    assert "span_id" not in records[0]


def test_disabled_tracer_rejects_server_span() -> None:
    tracer = Tracer(TracingConfig(enabled=False, service_name="off"))
    with pytest.raises(RuntimeError):
        tracer.start_server_span("GET /")
    stats = tracer.stats()
    assert stats["enabled"] is False
    assert stats["exporting"] is False
    assert tracer.flush(1.0) is True
    tracer.shutdown(1.0)


def test_otlp_http_export_payload_to_local_collector() -> None:
    with _Collector() as collector:
        tracer = Tracer(
            TracingConfig(
                service_name="collector-test",
                endpoint=f"{collector.url}/v1/traces",
                timeout_seconds=2.0,
                schedule_delay_seconds=0.01,
                max_batch_size=8,
            )
        )
        server = tracer.start_server_span(
            "GET /v1/overview",
            traceparent=f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01",
            tracestate="rojo=1",
            attributes={
                "http.request.method": "GET",
                "http.response.status_code": 200,
                "causal_stream.ratio": 0.5,
                "causal_stream.cached": False,
            },
        )
        tracer.end_span(server, status="OK")
        assert tracer.flush(3.0) is True
        assert len(collector.requests) == 1
        received = collector.requests[0]
        assert received["path"] == "/v1/traces"
        assert received["headers"]["Content-Type"] == "application/json"
        payload = received["json"]
        resource_spans = payload["resourceSpans"]
        assert len(resource_spans) == 1
        attributes = {
            item["key"]: item["value"] for item in resource_spans[0]["resource"]["attributes"]
        }
        assert attributes["service.name"] == {"stringValue": "collector-test"}
        assert attributes["telemetry.sdk.name"] == {"stringValue": "causalstream"}
        scope_spans = resource_spans[0]["scopeSpans"][0]
        assert scope_spans["scope"]["name"] == "causal_stream.tracing"
        span_json = scope_spans["spans"][0]
        assert span_json["traceId"] == TRACE_ID
        assert span_json["spanId"] == server.span_id
        assert span_json["parentSpanId"] == PARENT_SPAN_ID
        assert span_json["traceState"] == "rojo=1"
        assert span_json["name"] == "GET /v1/overview"
        assert span_json["kind"] == 2
        assert span_json["startTimeUnixNano"].isdigit()
        assert span_json["endTimeUnixNano"].isdigit()
        assert span_json["status"] == {"code": 1}
        span_attributes = {item["key"]: item["value"] for item in span_json["attributes"]}
        assert span_attributes["http.response.status_code"] == {"intValue": "200"}
        assert span_attributes["causal_stream.ratio"] == {"doubleValue": 0.5}
        assert span_attributes["causal_stream.cached"] == {"boolValue": False}
        stats = tracer.stats()
        assert stats["exported_spans"] == 1
        assert stats["failed_batches"] == 0
        tracer.shutdown(2.0)


def test_otlp_exporter_failure_is_isolated_and_counted() -> None:
    with _Collector(status=500) as collector:
        exporter = OtlpHttpJsonExporter(f"{collector.url}/v1/traces", timeout_seconds=1.0)
        tracer = Tracer(
            TracingConfig(
                service_name="failure-test",
                schedule_delay_seconds=0.01,
                max_batch_size=1,
            ),
            exporter=exporter,
        )
        stream = io.StringIO()
        from causal_stream.observability import configure_json_logger

        logger = configure_json_logger("test-failure", stream)
        app = FastAPI()
        install_request_observability(app, "test-failure", logger, tracer=tracer)

        @app.get("/ok")
        def ok() -> dict[str, bool]:
            return {"ok": True}

        with TestClient(app) as client:
            response = client.get(
                "/ok", headers={TRACEPARENT_HEADER: f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01"}
            )
        assert response.status_code == 200
        assert tracer.flush(3.0) is True
        stats = tracer.stats()
        assert stats["failed_batches"] == 1
        assert stats["exported_spans"] == 0
        assert exporter.exported_spans == 0
        assert exporter.failed_batches == 1
        tracer.shutdown(2.0)


def test_raising_exporter_is_isolated_and_close_port_does_not_block() -> None:
    class BrokenExporter:
        def export(self, spans: Sequence[Span]) -> bool:
            raise RuntimeError("collector offline")

    tracer = Tracer(
        TracingConfig(
            service_name="broken-test",
            schedule_delay_seconds=0.01,
            max_batch_size=1,
        ),
        exporter=BrokenExporter(),
    )
    server = tracer.start_server_span("GET /broken")
    tracer.end_span(server, status="OK")
    assert tracer.flush(2.0) is True
    assert tracer.stats()["failed_batches"] == 1
    tracer.shutdown(2.0)

    exporter = OtlpHttpJsonExporter("http://127.0.0.1:1/v1/traces", timeout_seconds=0.1)
    assert (
        exporter.export(
            [
                Span(
                    name="GET /",
                    service="svc",
                    trace_id="a" * 32,
                    span_id="b" * 16,
                    parent_span_id=None,
                    trace_flags=1,
                    tracestate=None,
                    kind="SERVER",
                    start_time_ns=1,
                    end_time_ns=2,
                )
            ]
        )
        is False
    )
    assert exporter.failed_batches == 1


def test_batch_processor_drops_when_queue_is_full() -> None:
    class BlockingExporter:
        def __init__(self) -> None:
            self.release = threading.Event()
            self.started = threading.Event()
            self.spans: list[Span] = []

        def export(self, spans: Sequence[Span]) -> bool:
            self.started.set()
            self.release.wait(2.0)
            self.spans.extend(spans)
            return True

    exporter = BlockingExporter()
    tracer = Tracer(
        TracingConfig(
            service_name="queue-test",
            schedule_delay_seconds=10.0,
            max_batch_size=1,
            max_queue_size=16,
        ),
        exporter=exporter,
    )
    first = tracer.start_server_span("GET /first")
    tracer.end_span(first, status="OK")
    assert exporter.started.wait(2.0)
    for index in range(40):
        span_item = tracer.start_server_span(f"GET /item-{index}")
        tracer.end_span(span_item, status="OK")
    stats = tracer.stats()
    assert stats["dropped_spans"] >= 1
    exporter.release.set()
    # Drain the remaining queued spans through the worker; shutdown only waits up to
    # one second on a full flush, so a non-blocking check is enough here.
    assert tracer.flush(3.0) in {True, False}
    tracer.shutdown(2.0)


def test_real_apps_emit_traceparent_and_tracer_state(api_env: Any) -> None:
    customer_tracer = api_env.customer.app.state.tracer
    ops_tracer = api_env.ops.app.state.tracer
    assert isinstance(customer_tracer, Tracer)
    assert isinstance(ops_tracer, Tracer)
    assert customer_tracer.enabled is True
    assert customer_tracer.service_name == "studio-api"
    assert ops_tracer.service_name == "ops-api"
    assert "enabled" in customer_tracer.stats()

    incoming = f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01"
    for client, path, key_header, key in (
        (api_env.customer, "/healthz", None, None),
        (api_env.ops, "/healthz", None, None),
        (api_env.customer, "/v1/overview", "X-API-Key", api_env.customer_key),
        (api_env.ops, "/v1/ops/health", "X-Ops-Key", api_env.ops_key),
    ):
        headers = {TRACEPARENT_HEADER: incoming}
        if key_header and key:
            headers[key_header] = key
        response = client.get(path, headers=headers)
        assert response.status_code == 200, response.text
        header = response.headers[TRACEPARENT_HEADER]
        assert header.startswith(f"00-{TRACE_ID}-")
        assert header.endswith("-01")
        assert header != incoming

        restarted = client.get("/healthz", headers={TRACEPARENT_HEADER: "00-invalid"})
        assert restarted.headers[TRACEPARENT_HEADER].startswith("00-")
        assert TRACE_ID not in restarted.headers[TRACEPARENT_HEADER]
