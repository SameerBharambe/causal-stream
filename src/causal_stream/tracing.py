"""Zero-dependency tracing bridge with W3C Trace Context and OTLP/HTTP JSON export.

Every HTTP request handled by the observability middleware gets one SERVER span
with a W3C ``traceparent`` that continues a valid incoming trace or starts a new
one. Trace identifiers are written to the structured access log so a log line
can be joined with distributed traces. No third-party package is required.

When ``CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT`` (or the standard
``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` / ``OTEL_EXPORTER_OTLP_ENDPOINT``
variables) is set, sampled spans are batched to an OTLP/HTTP JSON collector
from a bounded background queue. Export is opt-in, best effort and failure
isolated: an unreachable or slow collector never fails a request.

Spans never carry request bodies, query strings, headers, credentials or raw
user identifiers. The default span set is limited to HTTP method, route
template, status code, scheme, request id and error type.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import re
import secrets
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from . import __version__

__all__ = [
    "TRACEPARENT_HEADER",
    "TRACESTATE_HEADER",
    "OtlpHttpJsonExporter",
    "Span",
    "SpanExporter",
    "TraceContext",
    "Tracer",
    "TracingConfig",
    "build_otlp_payload",
    "format_traceparent",
    "parse_traceparent",
    "parse_tracestate",
    "span",
]

TRACEPARENT_HEADER = "traceparent"
TRACESTATE_HEADER = "tracestate"
SCOPE_NAME = "causal_stream.tracing"

SpanStatus = Literal["UNSET", "OK", "ERROR"]
SpanKind = Literal["INTERNAL", "SERVER"]

_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SPAN_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(?:-(.*))?$"
)
_TRACESTATE_KEY_RE = re.compile(
    r"^(?:[a-z][a-z0-9_\-*/]{0,255}|[a-z0-9][a-z0-9_\-*/]{0,240}@[a-z0-9][a-z0-9_\-*/]{0,13})$"
)
_TRACESTATE_VALUE_RE = re.compile(r"^[\x20-\x2b\x2d-\x3c\x3e-\x7e]{0,256}$")

_DISABLED_VALUES = {"0", "false", "no", "off"}
_OTLP_MAX_QUEUE_DEFAULT = 2048
_OTLP_MAX_QUEUE_LIMIT = 65_536
_OTLP_MAX_BATCH_DEFAULT = 64
_OTLP_MAX_BATCH_LIMIT = 512
_OTLP_SCHEDULE_DELAY_DEFAULT = 0.5
_OTLP_TIMEOUT_DEFAULT = 2.0
_OTLP_TIMEOUT_MIN = 0.05
_OTLP_TIMEOUT_MAX = 30.0


@dataclass(frozen=True)
class TraceContext:
    """Validated W3C Trace Context extracted from an incoming request."""

    trace_id: str
    parent_span_id: str
    trace_flags: int
    tracestate: str | None = None

    @property
    def sampled(self) -> bool:
        """Return whether the sampled bit of the trace flags is set."""
        return bool(self.trace_flags & 0x01)


@dataclass
class Span:
    """One finished or in-flight trace span."""

    name: str
    service: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    trace_flags: int
    tracestate: str | None
    kind: SpanKind
    start_time_ns: int
    scope_version: str = __version__
    end_time_ns: int | None = None
    status: SpanStatus = "UNSET"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def sampled(self) -> bool:
        """Return whether this span is sampled for export."""
        return bool(self.trace_flags & 0x01)


class SpanExporter(Protocol):
    """Sink for finished, sampled spans."""

    def export(self, spans: Sequence[Span]) -> bool:
        """Export one batch of spans; return ``True`` when accepted."""
        ...


@dataclass(frozen=True)
class TracingConfig:
    """Resolved tracing configuration."""

    enabled: bool = True
    service_name: str = "causalstream"
    endpoint: str | None = None
    sample_ratio: float = 1.0
    timeout_seconds: float = _OTLP_TIMEOUT_DEFAULT
    max_queue_size: int = _OTLP_MAX_QUEUE_DEFAULT
    max_batch_size: int = _OTLP_MAX_BATCH_DEFAULT
    schedule_delay_seconds: float = _OTLP_SCHEDULE_DELAY_DEFAULT

    @classmethod
    def from_env(cls, service_name: str) -> TracingConfig:
        """Build a configuration from environment variables with safe defaults.

        ``CAUSALSTREAM_TRACING`` in ``{0,false,no,off}`` disables tracing.
        ``CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT`` is a base URL; ``/v1/traces``
        is appended unless it is already present. The standard
        ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` is treated as a full traces URL.
        Unsupported or malformed values fall back to defaults instead of raising.
        """
        enabled_raw = os.environ.get("CAUSALSTREAM_TRACING", "1").strip().lower()
        enabled = enabled_raw not in _DISABLED_VALUES
        resolved_service = (
            os.environ.get("CAUSALSTREAM_OTEL_SERVICE_NAME", "").strip() or service_name
        )
        endpoint = _endpoint_from_env()
        return cls(
            enabled=enabled,
            service_name=resolved_service,
            endpoint=endpoint,
            sample_ratio=_float_env(
                "CAUSALSTREAM_OTEL_SAMPLE_RATIO", 1.0, minimum=0.0, maximum=1.0
            ),
            timeout_seconds=_float_env(
                "CAUSALSTREAM_OTEL_EXPORT_TIMEOUT_SECONDS",
                _OTLP_TIMEOUT_DEFAULT,
                minimum=_OTLP_TIMEOUT_MIN,
                maximum=_OTLP_TIMEOUT_MAX,
            ),
            max_queue_size=_int_env(
                "CAUSALSTREAM_OTEL_QUEUE_SIZE",
                _OTLP_MAX_QUEUE_DEFAULT,
                minimum=16,
                maximum=_OTLP_MAX_QUEUE_LIMIT,
            ),
            max_batch_size=_int_env(
                "CAUSALSTREAM_OTEL_MAX_BATCH_SIZE",
                _OTLP_MAX_BATCH_DEFAULT,
                minimum=1,
                maximum=_OTLP_MAX_BATCH_LIMIT,
            ),
            schedule_delay_seconds=_float_env(
                "CAUSALSTREAM_OTEL_SCHEDULE_DELAY_SECONDS",
                _OTLP_SCHEDULE_DELAY_DEFAULT,
                minimum=0.01,
                maximum=10.0,
            ),
        )


def _float_env(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, minimum), maximum)


def _int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return min(max(value, minimum), maximum)


def _normalize_endpoint(raw: str, *, append_traces_path: bool) -> str | None:
    value = raw.strip()
    if not value or len(value) > 2048:
        return None
    if any(ch.isspace() or ord(ch) < 0x20 for ch in value):
        return None
    parts = urllib.parse.urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return None
    if parts.username is not None or parts.password is not None:
        return None
    if parts.query or parts.fragment:
        return None
    path = parts.path.rstrip("/")
    if append_traces_path and not path.endswith("/v1/traces"):
        path = f"{path}/v1/traces"
    if not path:
        path = "/v1/traces" if append_traces_path else "/"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _endpoint_from_env() -> str | None:
    primary = os.environ.get("CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if primary:
        return _normalize_endpoint(primary, append_traces_path=True)
    traces = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
    if traces:
        return _normalize_endpoint(traces, append_traces_path=False)
    base = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if base:
        return _normalize_endpoint(base, append_traces_path=True)
    return None


def parse_traceparent(value: str | None) -> TraceContext | None:
    """Parse and validate a W3C ``traceparent`` header value.

    Invalid input returns ``None`` so the caller restarts the trace. Version
    ``ff`` is forbidden, version ``00`` must contain exactly four fields with
    only the sampled flag defined, and all-zero trace or parent ids are invalid.
    Future versions may carry any flag byte; unknown flag bits are ignored and
    only the sampled bit is kept, as W3C Trace Context requires.
    """
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    match = _TRACEPARENT_RE.fullmatch(value)
    if match is None:
        return None
    version, trace_id, parent_span_id, flags_hex, extra = match.groups()
    if version == "ff":
        return None
    if version == "00" and extra is not None:
        return None
    if extra is not None and not extra:
        return None
    if trace_id == "0" * 32 or parent_span_id == "0" * 16:
        return None
    trace_flags = int(flags_hex, 16)
    if version == "00":
        if trace_flags not in {0x00, 0x01}:
            return None
    else:
        trace_flags &= 0x01
    return TraceContext(
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        trace_flags=trace_flags,
    )


def parse_tracestate(value: str | None) -> str | None:
    """Validate a W3C ``tracestate`` header value; return ``None`` when invalid."""
    if not isinstance(value, str) or not value:
        return None
    if len(value) > 512 or value != value.strip():
        return None
    if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in value):
        return None
    members = value.split(",")
    if len(members) > 32:
        return None
    seen: set[str] = set()
    for raw_member in members:
        member = raw_member.strip(" \t")
        if not member or "=" not in member:
            return None
        key, member_value = member.split("=", 1)
        if _TRACESTATE_KEY_RE.fullmatch(key) is None:
            return None
        if _TRACESTATE_VALUE_RE.fullmatch(member_value) is None:
            return None
        if member_value.endswith(" ") or key in seen:
            return None
        seen.add(key)
    return ",".join(member.strip(" \t") for member in members)


def format_traceparent(trace_id: str, span_id: str, trace_flags: int) -> str:
    """Format a version ``00`` ``traceparent`` value from validated fields."""
    if not isinstance(trace_id, str) or _TRACE_ID_RE.fullmatch(trace_id) is None:
        raise ValueError("trace_id must be 32 lowercase hex characters")
    if trace_id == "0" * 32:
        raise ValueError("trace_id must not be all zeros")
    if not isinstance(span_id, str) or _SPAN_ID_RE.fullmatch(span_id) is None:
        raise ValueError("span_id must be 16 lowercase hex characters")
    if span_id == "0" * 16:
        raise ValueError("span_id must not be all zeros")
    if isinstance(trace_flags, bool) or not isinstance(trace_flags, int):
        raise ValueError("trace_flags must be an integer")
    if trace_flags < 0 or trace_flags > 0xFF or (trace_flags & ~0x01):
        raise ValueError("trace_flags must be 0 or 1 for version 00")
    return f"00-{trace_id}-{span_id}-{trace_flags:02x}"


def _new_trace_id() -> str:
    while True:
        candidate = secrets.token_hex(16)
        if candidate != "0" * 32:
            return candidate


def _new_span_id() -> str:
    while True:
        candidate = secrets.token_hex(8)
        if candidate != "0" * 16:
            return candidate


def _clean_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if not isinstance(key, str) or not key or len(key) > 128:
            continue
        if isinstance(value, (bool, int)):
            cleaned[key] = value
        elif isinstance(value, float):
            cleaned[key] = value if math.isfinite(value) else str(value)
        elif isinstance(value, str):
            cleaned[key] = value[:512]
    return cleaned


def _otlp_attr_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _otlp_attributes(attributes: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"key": key, "value": _otlp_attr_value(value)} for key, value in sorted(attributes.items())
    ]


def _span_to_otlp(span: Span) -> dict[str, Any]:
    end_time = span.end_time_ns if span.end_time_ns is not None else span.start_time_ns
    item: dict[str, Any] = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": span.name,
        "kind": 2 if span.kind == "SERVER" else 1,
        "startTimeUnixNano": str(span.start_time_ns),
        "endTimeUnixNano": str(end_time),
        "attributes": _otlp_attributes(span.attributes),
        "status": {"code": {"UNSET": 0, "OK": 1, "ERROR": 2}[span.status]},
    }
    if span.parent_span_id:
        item["parentSpanId"] = span.parent_span_id
    if span.tracestate:
        item["traceState"] = span.tracestate
    return item


def build_otlp_payload(spans: Sequence[Span]) -> dict[str, Any]:
    """Serialize spans as an OTLP/HTTP JSON ``ExportTraceServiceRequest``."""
    grouped: dict[tuple[str, str], list[Span]] = {}
    for span in spans:
        grouped.setdefault((span.service, span.scope_version), []).append(span)
    resource_spans: list[dict[str, Any]] = []
    for (service, scope_version), group in grouped.items():
        resource_spans.append(
            {
                "resource": {
                    "attributes": _otlp_attributes(
                        {
                            "service.name": service,
                            "service.version": __version__,
                            "telemetry.sdk.language": "python",
                            "telemetry.sdk.name": "causalstream",
                            "telemetry.sdk.version": __version__,
                        }
                    )
                },
                "scopeSpans": [
                    {
                        "scope": {"name": SCOPE_NAME, "version": scope_version},
                        "spans": [_span_to_otlp(span) for span in group],
                    }
                ],
            }
        )
    return {"resourceSpans": resource_spans}


class OtlpHttpJsonExporter:
    """POST OTLP/HTTP JSON trace batches without raising to the caller."""

    def __init__(self, endpoint: str, *, timeout_seconds: float = _OTLP_TIMEOUT_DEFAULT) -> None:
        normalized = _normalize_endpoint(endpoint, append_traces_path=False)
        if normalized is None:
            raise ValueError("OTLP endpoint must be an http(s) URL without credentials")
        self.endpoint = normalized
        self.timeout_seconds = float(timeout_seconds)
        self.exported_spans = 0
        self.failed_batches = 0
        self._lock = threading.Lock()

    def export(self, spans: Sequence[Span]) -> bool:
        """POST one span batch; return ``False`` on any transport or HTTP error."""
        if not spans:
            return True
        payload = build_otlp_payload(spans)
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "User-Agent": f"causalstream-otel-exporter/{__version__}",
            },
        )
        ok = False
        try:
            # URL scheme http/https was validated at construction.
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:  # nosec B310
                status = int(getattr(response, "status", 0))
            ok = 200 <= status < 300
        except Exception:  # noqa: BLE001 - exporter failure must never reach request handling
            ok = False
        with self._lock:
            if ok:
                self.exported_spans += len(spans)
            else:
                self.failed_batches += 1
        return ok


class _FlushRequest:
    __slots__ = ("event",)

    def __init__(self) -> None:
        self.event = threading.Event()


_STOP = object()


class _BatchSpanProcessor:
    """Bounded in-process queue with one daemon exporter worker."""

    def __init__(
        self,
        exporter: SpanExporter,
        *,
        max_queue_size: int,
        max_batch_size: int,
        schedule_delay_seconds: float,
    ) -> None:
        self._exporter = exporter
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue_size)
        self._max_batch_size = max_batch_size
        self._schedule_delay_seconds = schedule_delay_seconds
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.dropped_spans = 0
        self.exported_spans = 0
        self.failed_batches = 0

    def _ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            thread = threading.Thread(
                target=self._run, name="causalstream-otel-exporter", daemon=True
            )
            self._thread = thread
            thread.start()

    def enqueue(self, span: Span) -> None:
        """Queue a span without blocking; drop it when the queue is full."""
        self._ensure_started()
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            with self._lock:
                self.dropped_spans += 1

    def _export(self, spans: list[Span]) -> list[Span]:
        if not spans:
            return []
        ok = False
        try:
            ok = bool(self._exporter.export(spans))
        except Exception:  # noqa: BLE001 - isolate broken exporters
            ok = False
        with self._lock:
            if ok:
                self.exported_spans += len(spans)
            else:
                self.failed_batches += 1
        return []

    def _run(self) -> None:
        pending: list[Span] = []
        while True:
            try:
                item = self._queue.get(timeout=self._schedule_delay_seconds)
            except queue.Empty:
                pending = self._export(pending)
                continue
            if item is _STOP:
                self._export(pending)
                return
            if isinstance(item, _FlushRequest):
                pending = self._export(pending)
                item.event.set()
                continue
            pending.append(item)
            if len(pending) >= self._max_batch_size:
                pending = self._export(pending)

    def flush(self, timeout: float) -> bool:
        """Wait until spans queued before this call are handled by the worker."""
        thread = self._thread
        if thread is None or not thread.is_alive():
            return True
        request = _FlushRequest()
        try:
            self._queue.put(request, timeout=max(0.01, min(timeout, 1.0)))
        except queue.Full:
            return False
        return bool(request.event.wait(timeout))

    def shutdown(self, timeout: float) -> None:
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        with contextlib.suppress(queue.Full):
            self._queue.put(_STOP, timeout=max(0.01, min(timeout, 1.0)))
        thread.join(timeout)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "queue_depth": self._queue.qsize(),
                "dropped_spans": self.dropped_spans,
                "exported_spans": self.exported_spans,
                "failed_batches": self.failed_batches,
            }


_ACTIVE_SPAN: ContextVar[tuple[Tracer, Span] | None] = ContextVar(
    "causalstream_active_span", default=None
)


class Tracer:
    """Create, activate and export spans for one service."""

    def __init__(
        self,
        config: TracingConfig,
        *,
        exporter: SpanExporter | None = None,
        scope_version: str = __version__,
    ) -> None:
        self.config = config
        self.service_name = config.service_name
        self.scope_version = scope_version
        if exporter is None and config.endpoint:
            exporter = OtlpHttpJsonExporter(config.endpoint, timeout_seconds=config.timeout_seconds)
        self._exporter = exporter
        self._processor: _BatchSpanProcessor | None = None
        if config.enabled and exporter is not None:
            self._processor = _BatchSpanProcessor(
                exporter,
                max_queue_size=config.max_queue_size,
                max_batch_size=config.max_batch_size,
                schedule_delay_seconds=config.schedule_delay_seconds,
            )

    @classmethod
    def from_env(cls, service_name: str) -> Tracer:
        """Build a tracer from environment configuration."""
        return cls(TracingConfig.from_env(service_name))

    @property
    def enabled(self) -> bool:
        """Return whether tracing is enabled."""
        return self.config.enabled

    @property
    def exporting(self) -> bool:
        """Return whether finished sampled spans are sent to an exporter."""
        return self._processor is not None

    def _resolve_trace(
        self, traceparent: str | None, tracestate: str | None
    ) -> tuple[str, str | None, int, str | None]:
        parent = parse_traceparent(traceparent)
        if parent is not None:
            return (
                parent.trace_id,
                parent.parent_span_id,
                parent.trace_flags,
                parse_tracestate(tracestate),
            )
        ratio = self.config.sample_ratio
        if ratio >= 1.0:
            sampled = True
        elif ratio <= 0.0:
            sampled = False
        else:
            sampled = secrets.randbelow(1_000_000) < int(ratio * 1_000_000)
        return _new_trace_id(), None, 1 if sampled else 0, None

    def start_server_span(
        self,
        name: str,
        *,
        traceparent: str | None = None,
        tracestate: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Span:
        """Create a SERVER span, continuing a valid parent or starting a new trace."""
        if not self.config.enabled:
            raise RuntimeError("tracing is disabled")
        trace_id, parent_span_id, trace_flags, state = self._resolve_trace(traceparent, tracestate)
        return Span(
            name=name,
            service=self.service_name,
            trace_id=trace_id,
            span_id=_new_span_id(),
            parent_span_id=parent_span_id,
            trace_flags=trace_flags,
            tracestate=state,
            kind="SERVER",
            start_time_ns=time.time_ns(),
            scope_version=self.scope_version,
            attributes=_clean_attributes(attributes),
        )

    def activate(self, span: Span) -> Token[tuple[Tracer, Span] | None]:
        """Make ``span`` the current span for child spans in this request context."""
        return _ACTIVE_SPAN.set((self, span))

    def deactivate(self, token: Token[tuple[Tracer, Span] | None]) -> None:
        """Restore the previous current span."""
        _ACTIVE_SPAN.reset(token)

    def end_span(
        self,
        span: Span,
        *,
        status: SpanStatus = "UNSET",
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """Finish a span and enqueue it for export when sampled. Idempotent."""
        if span.end_time_ns is not None:
            return
        span.end_time_ns = time.time_ns()
        span.status = status
        if attributes:
            span.attributes.update(_clean_attributes(attributes))
        if span.sampled and self._processor is not None:
            self._processor.enqueue(span)

    def _start_child_span(
        self, parent: Span, name: str, attributes: Mapping[str, Any] | None
    ) -> Span:
        return Span(
            name=name,
            service=self.service_name,
            trace_id=parent.trace_id,
            span_id=_new_span_id(),
            parent_span_id=parent.span_id,
            trace_flags=parent.trace_flags,
            tracestate=parent.tracestate,
            kind="INTERNAL",
            start_time_ns=time.time_ns(),
            scope_version=self.scope_version,
            attributes=_clean_attributes(attributes),
        )

    def flush(self, timeout: float = 5.0) -> bool:
        """Flush pending export batches; returns ``True`` when drained or disabled."""
        if self._processor is None:
            return True
        return self._processor.flush(timeout)

    def shutdown(self, timeout: float = 2.0) -> None:
        """Stop the exporter worker after a final best-effort flush."""
        if self._processor is not None:
            self._processor.shutdown(timeout)

    def stats(self) -> dict[str, Any]:
        """Return configuration and export counters for diagnostics."""
        payload: dict[str, Any] = {
            "enabled": self.config.enabled,
            "service": self.service_name,
            "endpoint_configured": self.config.endpoint is not None,
            "exporting": self.exporting,
            "sample_ratio": self.config.sample_ratio,
        }
        if self._processor is not None:
            payload.update(self._processor.stats())
        return payload


@contextlib.contextmanager
def span(name: str, *, attributes: Mapping[str, Any] | None = None) -> Iterator[Span | None]:
    """Create an INTERNAL child span for the active request span, if any.

    Outside an active span (or when tracing is disabled) this is a no-op that
    yields ``None``. Exceptions mark the span as ``ERROR`` and are re-raised.
    """
    active = _ACTIVE_SPAN.get()
    if active is None:
        yield None
        return
    tracer, parent = active
    child = tracer._start_child_span(parent, name, attributes)
    token = tracer.activate(child)
    status: SpanStatus = "OK"
    try:
        yield child
    except BaseException as exc:
        status = "ERROR"
        child.attributes["error.type"] = type(exc).__name__
        raise
    finally:
        tracer.deactivate(token)
        tracer.end_span(child, status=status)
