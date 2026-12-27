"""Structured request logging, request correlation and readiness helpers.

Logs are single-line JSON records written without request bodies, query strings,
credentials or user identifiers. Request IDs are accepted only when they match a
bounded safe pattern; otherwise the server generates a new ID.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any, TextIO

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .tracing import (
    TRACEPARENT_HEADER,
    TRACESTATE_HEADER,
    Span,
    Tracer,
    format_traceparent,
)

REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_ACCESS_LOG_DISABLED = {"0", "false", "no", "off"}

# Response hardening applied to every API response. The JSON CSP blocks all
# active content; HTML responses (for example FastAPI's docs pages) only lock
# framing and base URLs so the interactive documentation stays usable.
SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Resource-Policy": "same-origin",
}
JSON_CONTENT_SECURITY_POLICY = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
HTML_CONTENT_SECURITY_POLICY = "frame-ancestors 'none'; base-uri 'none'"


def security_headers_for(path: str, content_type: str | None) -> dict[str, str]:
    """Return response headers for one request path and response content type."""
    headers = dict(SECURITY_HEADERS)
    if content_type and content_type.lower().startswith("application/json"):
        headers["Content-Security-Policy"] = JSON_CONTENT_SECURITY_POLICY
    else:
        headers["Content-Security-Policy"] = HTML_CONTENT_SECURITY_POLICY
    if path.startswith("/v1/"):
        headers["Cache-Control"] = "no-store"
    return headers


def install_security_headers(app: FastAPI) -> None:
    """Add baseline security and no-store headers to every response.

    Register this after other middleware so it wraps them and covers 4xx/5xx
    responses produced by route handlers and earlier middleware.
    """

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        content_type = response.headers.get("content-type")
        for name, value in security_headers_for(request.url.path, content_type).items():
            if name not in response.headers:
                response.headers[name] = value
        return response


def access_log_enabled_from_env() -> bool:
    """Return whether JSON access logging is enabled (default: enabled)."""
    return (
        os.environ.get("CAUSALSTREAM_ACCESS_LOG", "1").strip().lower() not in _ACCESS_LOG_DISABLED
    )


def resolve_request_id(candidate: str | None) -> tuple[str, bool]:
    """Return ``(request_id, incoming_was_valid)`` for an incoming header value."""
    if candidate is not None:
        trimmed = candidate.strip()
        if trimmed and _REQUEST_ID_RE.fullmatch(trimmed):
            return trimmed, True
    return f"req_{uuid.uuid4().hex[:20]}", False


def configure_json_logger(service: str, stream: TextIO | None = None) -> logging.Logger:
    """Return a dedicated logger whose messages are emitted verbatim as JSON lines."""
    logger = logging.getLogger(f"causalstream.{service}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
    handler = logging.StreamHandler(sys.stderr if stream is None else stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.service_name = service  # type: ignore[attr-defined]
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: str = "info",
    **fields: Any,
) -> None:
    """Write one JSON event record with a UTC timestamp."""
    payload: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "service": getattr(logger, "service_name", logger.name),
        "event": event,
    }
    payload.update(fields)
    message = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    getattr(logger, level, logger.info)(message)


def _peer_hash(service: str, peer_host: str | None) -> str | None:
    if not peer_host:
        return None
    return hashlib.sha256(f"{service}:{peer_host}".encode()).hexdigest()[:16]


def _route_template(request: Request) -> str | None:
    """Return the matched route template so spans never use raw request paths."""
    route = request.scope.get("route")
    template = getattr(route, "path_format", None) or getattr(route, "path", None)
    if isinstance(template, str) and template.startswith("/"):
        return template
    return None


def install_request_observability(
    app: FastAPI,
    service: str,
    logger: logging.Logger | None = None,
    *,
    excluded_paths: Iterable[str] = ("/healthz", "/readyz"),
    tracer: Tracer | None = None,
) -> None:
    """Install request correlation, tracing and structured access logging middleware.

    The middleware always sets ``X-Request-ID`` on responses. When tracing is not
    disabled it creates one SERVER span per request, continues a valid W3C
    ``traceparent`` (or starts a new trace), echoes the outgoing ``traceparent``
    and adds trace identifiers to each access-log record. Spans are only exported
    when an OTLP endpoint or an explicit exporter is configured. It logs one JSON
    record per non-excluded request when a logger is supplied. Unhandled errors
    are logged as status 500 and re-raised.
    """
    excluded = set(excluded_paths)
    active_tracer = tracer if tracer is not None else Tracer.from_env(service)
    app.state.tracer = active_tracer
    # Stop the exporter worker on application shutdown after a final flush.
    # FastAPI 0.168+ exposes shutdown handlers through the router.
    app.router.add_event_handler("shutdown", active_tracer.shutdown)

    @app.exception_handler(Exception)
    async def _unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        # The outer server-error handler runs outside user middleware, so read
        # the ID set by the observability middleware and echo it without
        # exposing internal error details.
        request_id = getattr(request.state, "request_id", None)
        if not isinstance(request_id, str) or not request_id:
            request_id, _ = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
        headers = {REQUEST_ID_HEADER: request_id}
        headers.update(security_headers_for(request.url.path, "application/json"))
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error"},
            headers=headers,
        )

    @app.middleware("http")
    async def _request_observability(request: Request, call_next: Any) -> Any:
        request_id, incoming_valid = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        started = time.perf_counter()
        path = request.url.path
        status_code = 500
        error_type: str | None = None
        trace: Span | None = None
        trace_token = None
        if active_tracer.enabled:
            trace = active_tracer.start_server_span(
                f"{request.method} request",
                traceparent=request.headers.get(TRACEPARENT_HEADER),
                tracestate=request.headers.get(TRACESTATE_HEADER),
                attributes={
                    "http.request.method": request.method,
                    "url.scheme": request.url.scheme,
                    "causal_stream.request_id": request_id,
                },
            )
            trace_token = active_tracer.activate(trace)
        try:
            response = await call_next(request)
            status_code = int(response.status_code)
            response.headers[REQUEST_ID_HEADER] = request_id
            if trace is not None:
                response.headers[TRACEPARENT_HEADER] = format_traceparent(
                    trace.trace_id, trace.span_id, trace.trace_flags
                )
                if trace.tracestate:
                    response.headers[TRACESTATE_HEADER] = trace.tracestate
            return response
        except Exception as exc:  # noqa: BLE001 - log and re-raise for FastAPI handling
            error_type = type(exc).__name__
            raise
        finally:
            if trace is not None:
                route_template = _route_template(request)
                if route_template is not None:
                    trace.name = f"{request.method} {route_template}"
                    trace.attributes["http.route"] = route_template
                trace.attributes["http.response.status_code"] = status_code
                if error_type is not None:
                    trace.attributes["error.type"] = error_type
                if trace_token is not None:
                    active_tracer.deactivate(trace_token)
                active_tracer.end_span(
                    trace,
                    status="ERROR" if status_code >= 500 or error_type is not None else "OK",
                )
            if logger is not None and path not in excluded:
                fields: dict[str, Any] = {
                    "request_id": request_id,
                    "incoming_request_id_valid": incoming_valid,
                    "method": request.method,
                    "path": path,
                    "status": status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "peer_hash": _peer_hash(
                        service, request.client.host if request.client else None
                    ),
                }
                if trace is not None:
                    fields["trace_id"] = trace.trace_id
                    fields["span_id"] = trace.span_id
                    fields["trace_flags"] = f"{trace.trace_flags:02x}"
                    fields["trace_sampled"] = trace.sampled
                if error_type is not None:
                    fields["error_type"] = error_type
                log_event(
                    logger,
                    "http_request",
                    level="error" if status_code >= 500 else "info",
                    **fields,
                )


def readiness_response(state: Any, *, service: str, version: str) -> JSONResponse | dict[str, Any]:
    """Return a readiness payload: ready only when audit integrity is valid."""
    try:
        integrity = state.audit_integrity()
        ready = bool(integrity.get("valid")) and int(getattr(state, "audit_write_errors", 0)) == 0
    except Exception:  # noqa: BLE001 - readiness must fail closed without details
        ready = False
    payload = {
        "status": "ready" if ready else "not_ready",
        "service": service,
        "version": version,
    }
    if ready:
        return payload
    return JSONResponse(status_code=503, content=payload)
