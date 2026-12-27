"""OpenTelemetry-compatible telemetry bridge for CausalStream.

The bridge is deliberately thin and optional:

* when the ``opentelemetry-api`` package and a configured SDK/provider are
  present, :func:`start_span` creates real OpenTelemetry spans and
  :func:`add_counter` records real OpenTelemetry counters;
* when only the API package is installed (no SDK/provider) or the package is
  absent, every helper is a safe no-op that never raises and adds no runtime
  dependency requirement.

The module is independent from :mod:`causal_stream.tracing`, which implements
the zero-dependency W3C Trace Context/OTLP span exporter used by the HTTP
middleware. Application code can call both; this bridge carries only
sanitized, bounded attributes.

Attribute safety: values are restricted to scalars, strings are truncated, and
keys that look like credentials, PII or tenant identifiers are dropped. Tenant
or user identifiers may be supplied only as ``tenant_hash`` / ``user_hash``
with a hex digest of at least 8 characters. ``None`` values are omitted so
callers can pass optional metrics without conditionals.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import re
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any

__all__ = [
    "TelemetryStatus",
    "add_counter",
    "instrumented",
    "record_span",
    "set_tracer",
    "start_span",
    "telemetry_status",
]

try:  # pragma: no cover - exercised through _HAS_OTEL monkeypatching in tests
    from opentelemetry import metrics as _otel_metrics
    from opentelemetry import trace as _otel_trace
    from opentelemetry.trace import Status as _OtelStatus
    from opentelemetry.trace import StatusCode as _OtelStatusCode

    _HAS_OTEL = True
    _OTEL_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - optional dependency path
    _otel_metrics = None  # type: ignore[assignment]
    _otel_trace = None  # type: ignore[assignment]
    _OtelStatus = None  # type: ignore[misc, assignment]
    _OtelStatusCode = None  # type: ignore[misc, assignment]
    _HAS_OTEL = False
    _OTEL_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

_SENSITIVE_KEY_PARTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "dsn",
    "email",
)
_IDENTITY_KEYS = {
    "tenant",
    "tenant_id",
    "user",
    "user_id",
    "client_ip",
    "ip",
    "remote_addr",
    "request_body",
}
_HASH_KEYS = {"tenant_hash", "user_hash", "actor_hash", "account_hash"}
_HASH_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{8,64}$")
_ATTR_KEY_RE = re.compile(r"[^A-Za-z0-9_.\-]")
_MAX_STRING_LENGTH = 256
_MAX_ATTRIBUTES = 32
_MAX_KEY_LENGTH = 128

_lock = threading.Lock()
_overrides: dict[str, Any | None] = {"tracer": None, "meter": None}
_counters: dict[str, Any] = {}
_span_counters = {"spans_started": 0, "spans_errored": 0, "counters_recorded": 0}


def set_tracer(tracer: Any | None = None, *, meter: Any | None = None) -> None:
    """Inject an OpenTelemetry-compatible tracer/meter, or clear with ``None``.

    This is intended for embedding applications and tests that configure their
    own provider. The objects must implement the standard OpenTelemetry API
    surface (``start_as_current_span``/``start_span``; ``create_counter``) and
    are used only after attribute sanitization.
    """
    with _lock:
        _overrides["tracer"] = tracer
        _overrides["meter"] = meter
        _counters.clear()
        for key in _span_counters:
            _span_counters[key] = 0


def _import_available() -> bool:
    return bool(_HAS_OTEL)


def _normalize_key(raw: Any) -> str:
    key = _ATTR_KEY_RE.sub("_", str(raw).strip())[:_MAX_KEY_LENGTH]
    if not key:
        return "attribute"
    if not key[0].isalpha():
        key = f"attr_{key}"
    return key


def _key_is_sensitive(lowered: str) -> bool:
    if lowered in _IDENTITY_KEYS:
        return True
    return any(part in lowered for part in _SENSITIVE_KEY_PARTS)


def sanitize_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return bounded, tenant-safe scalar attributes suitable for export."""
    if not attributes:
        return {}
    cleaned: dict[str, Any] = {}
    for raw_key, raw_value in attributes.items():
        if raw_value is None or len(cleaned) >= _MAX_ATTRIBUTES:
            continue
        key = _normalize_key(raw_key)
        lowered = key.lower()
        if _key_is_sensitive(lowered):
            continue
        if lowered in _HASH_KEYS:
            text = str(raw_value).strip()
            if _HASH_RE.fullmatch(text):
                cleaned[lowered] = text
            continue
        if isinstance(raw_value, bool):
            cleaned[key] = raw_value
        elif isinstance(raw_value, (int, float)):
            if raw_value == raw_value and raw_value not in (float("inf"), float("-inf")):
                cleaned[key] = raw_value
        elif isinstance(raw_value, str):
            text = raw_value.strip()
            if len(text) <= _MAX_STRING_LENGTH:
                cleaned[key] = text
            else:
                cleaned[key] = text[:_MAX_STRING_LENGTH]
        # Nested mappings/sequences and other objects are intentionally dropped.
    return cleaned


class _NoopSpan:
    """Minimal span facade used when no OpenTelemetry recorder is available."""

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        return None

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        return None


class TelemetryStatus(dict[str, Any]):
    """Dictionary status payload with attribute access for convenience."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc


def _resolve_tracer() -> Any | None:
    if _overrides["tracer"] is not None:
        return _overrides["tracer"]
    if not _HAS_OTEL or _otel_trace is None:
        return None
    try:
        return _otel_trace.get_tracer("causal_stream", "0.2.0")
    except Exception:  # pragma: no cover - API/provider error isolation
        return None


def _resolve_meter() -> Any | None:
    if _overrides["meter"] is not None:
        return _overrides["meter"]
    if not _HAS_OTEL or _otel_metrics is None:
        return None
    try:
        return _otel_metrics.get_meter("causal_stream", "0.2.0")
    except Exception:  # pragma: no cover - API/provider error isolation
        return None


def _provider_is_recording() -> bool:
    """Return whether the active OpenTelemetry tracer provider can record spans."""
    if _overrides["tracer"] is not None:
        return True
    if not _HAS_OTEL or _otel_trace is None:
        return False
    try:
        provider = _otel_trace.get_tracer_provider()
    except Exception:  # pragma: no cover
        return False
    name = type(provider).__name__
    # ProxyTracerProvider (only API installed) and NoOpTracerProvider do not record.
    return "Proxy" not in name and "NoOp" not in name


def _meter_is_recording() -> bool:
    """Return whether the active OpenTelemetry meter provider can record counters."""
    if _overrides["meter"] is not None:
        return True
    if not _HAS_OTEL or _otel_metrics is None:
        return False
    try:
        provider = _otel_metrics.get_meter_provider()
    except Exception:  # pragma: no cover
        return False
    name = type(provider).__name__
    return "Proxy" not in name and "NoOp" not in name


def _start_with_tracer(tracer: Any, name: str, attributes: dict[str, Any]) -> Any:
    """Start an OpenTelemetry span using the standard API where possible."""
    if hasattr(tracer, "start_as_current_span"):
        return tracer.start_as_current_span(name, attributes=attributes)
    # Tracer-like objects that only expose start_span: activate nothing, return span.
    return tracer.start_span(name, attributes=attributes)


@contextlib.contextmanager
def start_span(
    name: str,
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Start (and activate) a telemetry span; no-op when no recorder exists.

    Exceptions mark the span as errored and are re-raised unchanged. The span
    object supports the OpenTelemetry ``set_attribute``/``add_event`` methods
    (a no-op facade is yielded when telemetry is not configured).
    """
    safe_attributes = sanitize_attributes(attributes)
    tracer = _resolve_tracer()
    if tracer is None or not _provider_is_recording():
        yield _NoopSpan()
        return
    span: Any
    manager: Any = None
    try:
        started = _start_with_tracer(tracer, name, safe_attributes)
        if hasattr(started, "__enter__"):
            manager = started
            span = manager.__enter__()
        else:
            span = started
    except Exception:  # pragma: no cover - provider failure isolation
        yield _NoopSpan()
        return
    with _lock:
        _span_counters["spans_started"] += 1
    status: Any = "OK"
    try:
        yield span
    except BaseException as exc:
        status = "ERROR"
        with _lock:
            _span_counters["spans_errored"] += 1
        with contextlib.suppress(Exception):
            if hasattr(span, "record_exception"):
                span.record_exception(exc)
            # Record only the exception type to avoid leaking messages with PII.
            if hasattr(span, "set_attribute"):
                span.set_attribute("error.type", type(exc).__name__)
            if hasattr(span, "set_status"):
                if _OtelStatus is not None and _OtelStatusCode is not None:
                    span.set_status(_OtelStatus(_OtelStatusCode.ERROR))
                else:
                    span.set_status("ERROR")
        raise
    finally:
        with contextlib.suppress(Exception):
            if (
                _OtelStatus is not None
                and _OtelStatusCode is not None
                and status == "OK"
                and hasattr(span, "set_status")
            ):
                span.set_status(_OtelStatus(_OtelStatusCode.OK))
        if manager is not None:
            with contextlib.suppress(Exception):
                manager.__exit__(None, None, None)
        elif hasattr(span, "end"):
            # Span-only tracer path (no context manager): end the span explicitly.
            with contextlib.suppress(Exception):
                span.end()


record_span = start_span


def add_counter(
    name: str,
    value: float = 1.0,
    attributes: Mapping[str, Any] | None = None,
) -> bool:
    """Add ``value`` to counter ``name``; returns ``True`` only when recorded.

    The counter is created lazily and cached per meter. Non-finite values are
    ignored. No exception escapes into application code.
    """
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return False
    if amount != amount or amount in (float("inf"), float("-inf")):
        return False
    meter = _resolve_meter()
    if meter is None or not _meter_is_recording() or not hasattr(meter, "create_counter"):
        return False
    key = _normalize_key(name)
    safe_attributes = sanitize_attributes(attributes)
    try:
        counter = _counters.get(key)
        if counter is None:
            counter = meter.create_counter(key)
            with _lock:
                _counters[key] = counter
        counter.add(amount, safe_attributes)
    except Exception:  # pragma: no cover - provider failure isolation
        return False
    with _lock:
        _span_counters["counters_recorded"] += 1
    return True


def instrumented(
    name: str | None = None,
    *,
    attributes: Mapping[str, Any] | Callable[..., Mapping[str, Any]] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorate a synchronous callable with a span named ``name`` (default: qualname)."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        span_name = name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            resolved: dict[str, Any] = {}
            if callable(attributes):
                with contextlib.suppress(Exception):
                    resolved = dict(attributes(*args, **kwargs) or {})
            elif attributes is not None:
                resolved = dict(attributes)
            with start_span(span_name, resolved):
                return func(*args, **kwargs)

        # Async functions are wrapped with the async context implementation.
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                resolved: dict[str, Any] = {}
                if callable(attributes):
                    with contextlib.suppress(Exception):
                        resolved = dict(attributes(*args, **kwargs) or {})
                elif attributes is not None:
                    resolved = dict(attributes)
                with start_span(span_name, resolved):
                    return await func(*args, **kwargs)

            return async_wrapper
        return wrapper

    return decorator


def telemetry_status() -> TelemetryStatus:
    """Return honest status of the bridge and whether a recorder is active."""
    tracer_available = _resolve_tracer() is not None
    recording = _provider_is_recording()
    with _lock:
        counters = dict(_span_counters)
        counter_count = len(_counters)
    return TelemetryStatus(
        {
            "otel_api_available": _import_available(),
            "otel_import_error": _OTEL_IMPORT_ERROR,
            "tracer_available": tracer_available,
            "recording": recording,
            "tracer_override": _overrides["tracer"] is not None,
            "meter_override": _overrides["meter"] is not None,
            "registered_counters": counter_count,
            "spans_started": counters["spans_started"],
            "spans_errored": counters["spans_errored"],
            "counters_recorded": counters["counters_recorded"],
        }
    )
