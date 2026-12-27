from __future__ import annotations

import io
import json
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from causal_stream.observability import (
    REQUEST_ID_HEADER,
    SECURITY_HEADERS,
    access_log_enabled_from_env,
    configure_json_logger,
    install_request_observability,
    install_security_headers,
    log_event,
    readiness_response,
    resolve_request_id,
    security_headers_for,
)


def _make_app() -> tuple[FastAPI, io.StringIO]:
    stream = io.StringIO()
    logger = configure_json_logger("test-api", stream=stream)
    app = FastAPI()
    install_request_observability(app, "test-api", logger)

    @app.get("/echo")
    def echo() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/missing")
    def missing() -> dict[str, bool]:
        raise HTTPException(status_code=404, detail="not found")

    @app.get("/boom")
    def boom() -> dict[str, bool]:
        raise RuntimeError("secret failure detail")

    return app, stream


def _records(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def test_request_id_resolution_and_logger_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_request_id("trace-abc.1:2") == ("trace-abc.1:2", True)
    valid, was_valid = resolve_request_id("x" * 128)
    assert valid == "x" * 128 and was_valid is True
    generated, was_valid = resolve_request_id("invalid id with spaces")
    assert generated.startswith("req_") and was_valid is False
    generated_newline, was_valid = resolve_request_id("bad\ninjection")
    assert generated_newline.startswith("req_") and was_valid is False
    generated_long, was_valid = resolve_request_id("x" * 129)
    assert generated_long.startswith("req_") and was_valid is False

    stream = io.StringIO()
    logger = configure_json_logger("format-test", stream=stream)
    log_event(logger, "unit_event", request_id="req_1", count=2, level="warning")
    record = _records(stream)[0]
    assert record["service"] == "format-test"
    assert record["event"] == "unit_event"
    assert record["level"] == "WARNING"
    assert record["request_id"] == "req_1"
    assert record["count"] == 2
    assert record["ts"]

    monkeypatch.setenv("CAUSALSTREAM_ACCESS_LOG", "off")
    assert access_log_enabled_from_env() is False
    monkeypatch.setenv("CAUSALSTREAM_ACCESS_LOG", "1")
    assert access_log_enabled_from_env() is True


def test_request_correlation_logs_safe_fields_and_exclusion() -> None:
    app, stream = _make_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get(
            "/echo?token=query-secret",
            headers={
                REQUEST_ID_HEADER: "trace-client-1",
                "X-API-Key": "cs_secret_key_should_not_log",
            },
        )
        assert response.status_code == 200
        assert response.headers[REQUEST_ID_HEADER] == "trace-client-1"
        healthy = client.get("/healthz", headers={REQUEST_ID_HEADER: "trace-health"})
        assert healthy.status_code == 200
        assert healthy.headers[REQUEST_ID_HEADER] == "trace-health"
        not_found = client.get("/missing", headers={REQUEST_ID_HEADER: "bad id"})
        assert not_found.status_code == 404
        assert not_found.headers[REQUEST_ID_HEADER].startswith("req_")
        boom = client.get("/boom", headers={REQUEST_ID_HEADER: "trace-boom"})
        assert boom.status_code == 500
        assert boom.headers[REQUEST_ID_HEADER] == "trace-boom"
        assert "secret failure detail" not in boom.text

    records = _records(stream)
    assert len(records) == 3
    echo_record, missing_record, boom_record = records
    assert echo_record["event"] == "http_request"
    assert echo_record["method"] == "GET"
    assert echo_record["path"] == "/echo"
    assert echo_record["status"] == 200
    assert echo_record["request_id"] == "trace-client-1"
    assert echo_record["incoming_request_id_valid"] is True
    assert echo_record["latency_ms"] >= 0.0
    assert echo_record["peer_hash"] and len(echo_record["peer_hash"]) == 16
    serialized = json.dumps(records)
    assert "query-secret" not in serialized
    assert "should_not_log" not in serialized
    assert "secret failure detail" not in serialized
    assert "/healthz" not in json.dumps(echo_record["path"])

    assert missing_record["status"] == 404
    assert missing_record["incoming_request_id_valid"] is False
    assert missing_record["request_id"].startswith("req_")
    assert boom_record["status"] == 500
    assert boom_record["level"] == "ERROR"
    assert boom_record["error_type"] == "RuntimeError"
    assert boom_record["request_id"] == "trace-boom"
    assert boom_record["path"] == "/boom"


def test_middleware_without_logger_still_sets_header() -> None:
    app = FastAPI()
    install_request_observability(app, "no-log", None, excluded_paths=("/skip",))

    @app.get("/ok")
    def ok() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app) as client:
        response = client.get("/ok", headers={REQUEST_ID_HEADER: "req-no-log"})
        assert response.status_code == 200
        assert response.headers[REQUEST_ID_HEADER] == "req-no-log"


def test_readiness_response_requires_valid_audit_chain() -> None:
    class _GoodState:
        audit_write_errors = 0

        def audit_integrity(self) -> dict[str, Any]:
            return {"valid": True}

    class _BadState:
        audit_write_errors = 0

        def audit_integrity(self) -> dict[str, Any]:
            return {"valid": False}

    class _BrokenState:
        audit_write_errors = 2

        def audit_integrity(self) -> dict[str, Any]:
            raise RuntimeError("storage offline")

    ready = readiness_response(_GoodState(), service="svc", version="1.0")
    assert ready == {"status": "ready", "service": "svc", "version": "1.0"}
    for state in (_BadState(), _BrokenState()):
        response = readiness_response(state, service="svc", version="1.0")
        assert response.status_code == 503
        assert json.loads(bytes(response.body))["status"] == "not_ready"


def test_customer_and_ops_apis_expose_request_id_and_readiness(api_env: Any) -> None:
    customer_health = api_env.customer.get(
        "/healthz", headers={REQUEST_ID_HEADER: "studio-health-1"}
    )
    assert customer_health.status_code == 200
    assert customer_health.headers[REQUEST_ID_HEADER] == "studio-health-1"

    customer_ready = api_env.customer.get("/readyz", headers={REQUEST_ID_HEADER: "studio-ready-1"})
    assert customer_ready.status_code == 200, customer_ready.text
    assert customer_ready.json()["status"] == "ready"
    assert customer_ready.headers[REQUEST_ID_HEADER] == "studio-ready-1"

    ops_health = api_env.ops.get("/healthz", headers={REQUEST_ID_HEADER: "ops-health-1"})
    assert ops_health.status_code == 200
    assert ops_health.headers[REQUEST_ID_HEADER] == "ops-health-1"

    ops_ready = api_env.ops.get("/readyz", headers={REQUEST_ID_HEADER: "ops-ready-1"})
    assert ops_ready.status_code == 200, ops_ready.text
    assert ops_ready.json()["status"] == "ready"
    assert ops_ready.headers[REQUEST_ID_HEADER] == "ops-ready-1"

    unauthorized = api_env.customer.get(
        "/v1/overview", headers={REQUEST_ID_HEADER: "studio-unauth-1"}
    )
    assert unauthorized.status_code == 401
    assert unauthorized.headers[REQUEST_ID_HEADER] == "studio-unauth-1"

    # The access logger is installed on both built apps by default.
    assert api_env.customer.app.state.access_logger is not None
    assert api_env.ops.app.state.access_logger is not None


@pytest.mark.parametrize("enabled", ["0", "false", "NO", "off"])
def test_access_log_disable_values(monkeypatch: pytest.MonkeyPatch, enabled: str) -> None:
    monkeypatch.setenv("CAUSALSTREAM_ACCESS_LOG", enabled)
    assert access_log_enabled_from_env() is False


def test_security_headers_depend_on_content_type_and_path() -> None:
    api_headers = security_headers_for("/v1/overview", "application/json; charset=utf-8")
    for name, value in SECURITY_HEADERS.items():
        assert api_headers[name] == value
    assert "default-src 'none'" in api_headers["Content-Security-Policy"]
    assert api_headers["Cache-Control"] == "no-store"

    docs_headers = security_headers_for("/docs", "text/html; charset=utf-8")
    assert docs_headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in docs_headers["Content-Security-Policy"]
    assert "default-src" not in docs_headers["Content-Security-Policy"]
    assert "Cache-Control" not in docs_headers

    health_headers = security_headers_for("/healthz", "application/json")
    assert "Cache-Control" not in health_headers


def test_security_headers_on_errors_and_unhandled_failures() -> None:
    app = FastAPI()
    install_request_observability(app, "header-test", None)
    install_security_headers(app)

    @app.get("/v1/ok")
    def ok() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/v1/boom")
    def boom() -> dict[str, bool]:
        raise RuntimeError("secret failure detail")

    with TestClient(app, raise_server_exceptions=False) as client:
        ok_response = client.get("/v1/ok")
        missing = client.get("/v1/missing")
        failed = client.get("/v1/boom")
        for response in (ok_response, missing, failed):
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            assert response.headers["X-Frame-Options"] == "DENY"
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]
            assert response.headers["Cache-Control"] == "no-store"
            assert response.headers[REQUEST_ID_HEADER]
        assert missing.status_code == 404
        assert failed.status_code == 500
        assert "secret failure detail" not in failed.text


def test_customer_and_ops_apis_send_security_headers(api_env: Any) -> None:
    cases = (
        (api_env.customer, "/v1/overview", "X-API-Key", api_env.customer_key),
        (api_env.ops, "/v1/ops/health", "X-Ops-Key", api_env.ops_key),
    )
    for client, path, key_header, key in cases:
        authorized = client.get(path, headers={key_header: key})
        assert authorized.status_code == 200
        for name, value in SECURITY_HEADERS.items():
            assert authorized.headers[name] == value
        assert "default-src 'none'" in authorized.headers["Content-Security-Policy"]
        assert authorized.headers["Cache-Control"] == "no-store"
        unauthorized = client.get(path)
        assert unauthorized.status_code == 401
        assert unauthorized.headers["X-Content-Type-Options"] == "nosniff"
        assert unauthorized.headers["X-Frame-Options"] == "DENY"

    docs = api_env.customer.get("/docs")
    assert docs.status_code == 200
    assert docs.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in docs.headers["Content-Security-Policy"]
    assert "default-src" not in docs.headers["Content-Security-Policy"]
