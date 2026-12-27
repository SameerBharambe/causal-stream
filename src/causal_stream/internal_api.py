"""CausalStream Ops internal API with separate auth, optional TOTP MFA and audit export."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import struct
import time
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .evidence import verify_evidence_bundle
from .lineage import (
    OPENLINEAGE_LINEAGE_SCHEMA_VERSION,
    OPENLINEAGE_PRODUCER,
    OPENLINEAGE_SCHEMA_URL,
    OPENLINEAGE_SUBSET_SCHEMA,
    audit_entries_to_openlineage,
)
from .observability import (
    access_log_enabled_from_env,
    configure_json_logger,
    install_request_observability,
    install_security_headers,
    readiness_response,
)
from .rollout import InvalidRolloutTransition, PromotionBlockedError
from .security import (
    BodySizeLimitMiddleware,
    FailedAuthLimiter,
    RateLimitRule,
    SlidingWindowRateLimiter,
    TOTPReplayGuard,
)
from .state import (
    PlatformState,
    StateError,
    audit_log_path_from_env,
    bootstrap_state_from_env,
    extract_client_ip,
    online_store_from_env,
    reset_audit_ip,
    set_audit_ip,
    trust_proxy_headers_from_env,
)


class StrictModel(BaseModel):
    """Base Ops request model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class KillSwitchRequest(StrictModel):
    """Request to engage or release a global or tenant kill switch."""

    tenant_id: str | None = Field(default=None, max_length=40)
    engaged: bool
    reason: str = Field(min_length=1, max_length=500)


class OpsRollbackRequest(StrictModel):
    """Staff reason for forcing a tenant rollout rollback."""

    reason: str = Field(min_length=1, max_length=500)


class OpsIngestionReplayRequest(StrictModel):
    """Staff request to replay durable dead letters for one tenant."""

    tenant_id: str = Field(min_length=1, max_length=40)
    scope: Literal["events", "features", "outcomes"] = "events"
    limit: int | None = Field(default=None, ge=1, le=1000)


class OpsAuditOutboxRetryRequest(StrictModel):
    """Staff request to retry pending or dead-lettered tenant audit mirror rows."""

    tenant_id: str | None = Field(default=None, min_length=1, max_length=40)
    include_dead: bool = False


class OpsTenantCreateRequest(StrictModel):
    """Staff request to create a tenant, quotas, scopes and first admin key."""

    tenant_id: str = Field(min_length=2, max_length=40)
    name: str | None = Field(default=None, max_length=120)
    region: str = Field(default="us-east-1", min_length=2, max_length=40)
    qps_limit: float | None = Field(default=None, gt=0.0, le=1_000_000.0)
    monthly_event_quota: int | None = Field(default=None, ge=0)
    storage_mb: int | None = Field(default=None, ge=0)
    scopes: list[Literal["admin", "read", "rank", "events", "ope", "features"]] | None = None


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value}")


class EvidenceVerifyRequest(StrictModel):
    """Ops request to verify an OPE evidence bundle signature and binding."""

    bundle: dict[str, Any] | None = None
    bundle_json: str | None = None
    require_signature: bool = True
    require_binding: bool = True


# ---------------------------------------------------------------------------
# TOTP (RFC 6238) with standard library only
# ---------------------------------------------------------------------------


def _decode_base32_secret(secret: str) -> bytes:
    normalized = secret.strip().replace(" ", "").upper()
    padding = "=" * ((8 - len(normalized) % 8) % 8)
    return base64.b32decode(normalized + padding, casefold=True)


def generate_totp(
    secret: str, *, timestamp: float | None = None, step_s: int = 30, digits: int = 6
) -> str:
    """Generate a TOTP code from a Base32 secret (for authenticator apps and tests)."""
    if step_s <= 0 or not 1 <= digits <= 10:
        raise ValueError("Invalid TOTP parameters")
    key = _decode_base32_secret(secret)
    counter = int((time.time() if timestamp is None else timestamp) // step_s)
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(code_int % (10**digits)).zfill(digits)


def verify_totp(
    secret: str,
    code: str | None,
    *,
    timestamp: float | None = None,
    step_s: int = 30,
    digits: int = 6,
    valid_window: int = 1,
) -> bool:
    """Verify a TOTP code in constant time across the allowed time window."""
    if not code:
        return False
    candidate = str(code).strip().replace(" ", "")
    if len(candidate) != digits or not candidate.isdigit():
        return False
    now = time.time() if timestamp is None else float(timestamp)
    try:
        for offset in range(-valid_window, valid_window + 1):
            expected = generate_totp(
                secret, timestamp=now + offset * step_s, step_s=step_s, digits=digits
            )
            if hmac.compare_digest(expected, candidate):
                return True
    except (ValueError, TypeError, binascii.Error):
        return False
    return False


def _ops_cors_origins() -> list[str]:
    raw = os.environ.get("CAUSALSTREAM_OPS_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return ["http://localhost:5174", "http://127.0.0.1:5174"]


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def build_ops_app(
    state: PlatformState | None = None,
    *,
    ops_api_key: str | None = None,
    ops_totp_secret: str | None = None,
    bootstrap_env: bool = True,
) -> FastAPI:
    """Build the separate internal Ops API with its own key and optional TOTP."""
    resolved_key = (ops_api_key or os.environ.get("CAUSALSTREAM_OPS_API_KEY", "")).strip()
    if len(resolved_key) < 8:
        raise RuntimeError(
            "CAUSALSTREAM_OPS_API_KEY must be set (at least 8 characters) for the internal ops API"
        )
    resolved_totp = (
        ops_totp_secret
        if ops_totp_secret is not None
        else os.environ.get("CAUSALSTREAM_OPS_TOTP_SECRET", "")
    ).strip()
    if resolved_totp:
        try:
            _decode_base32_secret(resolved_totp)
        except Exception as exc:  # noqa: BLE001 - invalid operator config
            raise RuntimeError("CAUSALSTREAM_OPS_TOTP_SECRET must be valid Base32") from exc

    if state is None:
        state = PlatformState(
            online_store_factory=online_store_from_env(),
            require_computed_refutations=os.environ.get(
                "CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS", ""
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            audit_log_path=audit_log_path_from_env(),
        )
        if bootstrap_env:
            bootstrap_state_from_env(state)
    state.require_serving_tenant_backend()

    app = FastAPI(
        title="CausalStream Ops API",
        version=__version__,
        description="Internal staff operations: tenant controls, stream health, kill switch and audit.",
    )
    app.state.platform = state
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ops_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "X-Ops-Key",
            "Authorization",
            "X-Ops-TOTP",
            "X-Request-ID",
        ],
        expose_headers=["X-Request-ID", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
    )
    ops_max_body_bytes = int(os.environ.get("CAUSALSTREAM_MAX_BODY_BYTES", str(5 * 1024 * 1024)))
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=ops_max_body_bytes,
        exempt_paths={"/healthz", "/readyz"},
    )
    ops_rate_limit = int(os.environ.get("CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE", "600"))
    ops_rate_limiter = (
        SlidingWindowRateLimiter({}, default_rule=RateLimitRule(ops_rate_limit, 60.0))
        if ops_rate_limit > 0
        else None
    )
    ops_failed_auth = FailedAuthLimiter(
        threshold=int(os.environ.get("CAUSALSTREAM_AUTH_FAILURE_THRESHOLD", "5")),
        base_backoff_seconds=float(os.environ.get("CAUSALSTREAM_AUTH_BACKOFF_BASE_SECONDS", "1")),
        max_backoff_seconds=float(os.environ.get("CAUSALSTREAM_AUTH_BACKOFF_MAX_SECONDS", "300")),
    )
    totp_replay_guard = TOTPReplayGuard()
    trust_proxy = trust_proxy_headers_from_env()

    @app.middleware("http")
    async def _apply_ops_rate_limit(request: Request, call_next: Any) -> Any:
        if ops_rate_limiter is not None and request.url.path not in {"/healthz", "/readyz"}:
            # Key on the trusted client address, not the presented secret.
            peer = request.client.host if request.client else None
            client_ip = extract_client_ip(
                peer, request.headers.get("x-forwarded-for"), trust_proxy=trust_proxy
            )
            caller_hash = hashlib.sha256(f"ops-ip:{client_ip}".encode()).hexdigest()[:24]
            decision = ops_rate_limiter.check("ops", caller_hash, route="")
            if not decision.allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Ops API rate limit exceeded"},
                    headers={"Retry-After": str(round(decision.retry_after, 3))},
                )
            response = await call_next(request)
            response.headers["X-RateLimit-Limit"] = str(decision.limit)
            response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
            return response
        return await call_next(request)

    @app.middleware("http")
    async def _bind_audit_ip(request: Request, call_next: Any) -> Any:
        peer = request.client.host if request.client else None
        ip = extract_client_ip(
            peer, request.headers.get("x-forwarded-for"), trust_proxy=trust_proxy
        )
        token = set_audit_ip(ip)
        try:
            return await call_next(request)
        finally:
            reset_audit_ip(token)

    ops_access_logger = configure_json_logger("ops-api") if access_log_enabled_from_env() else None
    app.state.access_logger = ops_access_logger
    install_request_observability(app, "ops-api", ops_access_logger)
    install_security_headers(app)

    @app.exception_handler(StateError)
    async def _state_error_handler(_: Request, exc: StateError) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(PromotionBlockedError)
    async def _gate_error_handler(_: Request, exc: PromotionBlockedError) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InvalidRolloutTransition)
    async def _transition_error_handler(_: Request, exc: InvalidRolloutTransition) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    def ops_auth(
        request: Request,
        x_ops_key: str | None = Header(default=None, alias="X-Ops-Key"),
        authorization: str | None = Header(default=None),
        x_ops_totp: str | None = Header(default=None, alias="X-Ops-TOTP"),
    ) -> str:
        """Validate staff Ops key, optional replay-protected TOTP and auth backoff."""
        supplied = x_ops_key.strip() if x_ops_key else ""
        if not supplied and authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        peer = request.client.host if request.client else None
        client_ip = extract_client_ip(
            peer, request.headers.get("x-forwarded-for"), trust_proxy=trust_proxy
        )
        # Backoff is per client address so rotating invalid keys cannot bypass it.
        limiter_key = hashlib.sha256(f"ops-ip:{client_ip}".encode()).hexdigest()[:24]
        retry_after = ops_failed_auth.check(limiter_key)
        if retry_after > 0.0:
            raise HTTPException(
                status_code=429,
                detail="Too many failed Ops authentication attempts; retry later",
                headers={"Retry-After": str(round(retry_after, 3))},
            )
        if not supplied or not hmac.compare_digest(supplied, resolved_key):
            ops_failed_auth.record_failure(limiter_key)
            state.audit(
                actor="anonymous",
                action="auth.ops_failed",
                detail={"method": "ops_key"},
                persist=False,
            )
            raise HTTPException(status_code=401, detail="Invalid or missing ops key")
        if resolved_totp:
            result = totp_replay_guard.verify("staff_ops", resolved_totp, x_ops_totp or "")
            if not result.valid:
                ops_failed_auth.record_failure(limiter_key)
                state.audit(
                    actor="anonymous",
                    action="auth.ops_failed",
                    detail={"method": "totp", "reason": result.reason},
                    persist=False,
                )
                raise HTTPException(status_code=401, detail="Invalid or missing TOTP code")
        ops_failed_auth.record_success(limiter_key)
        return "staff_ops"

    app.state.ops_auth_configured = {
        "totp_required": bool(resolved_totp),
        "totp_replay_protection": True,
        "failed_auth_backoff": True,
        "rate_limit_per_minute": ops_rate_limit,
        "sso_boundary": "Place the ops app behind your OIDC/SAML identity-aware proxy; "
        "the app still requires its own ops key and optional TOTP code.",
    }

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        """Return Ops API liveness and version without authentication."""
        return {"status": "ok", "service": "causalstream-ops", "version": __version__}

    @app.get("/readyz", response_model=None)
    def readyz() -> JSONResponse | dict[str, Any]:
        """Return Ops API readiness based on audit-chain integrity."""
        return readiness_response(state, service="causalstream-ops", version=__version__)

    @app.get("/v1/ops/health")
    def ops_health(_: str = Depends(ops_auth)) -> dict[str, Any]:
        """Return fleet health, stream ring health, kill-switch and recent alerts."""
        return state.ops_health()

    @app.get("/v1/ops/methods")
    def ops_methods(_: str = Depends(ops_auth)) -> dict[str, Any]:
        """Return the method registry for staff inspection (read-only)."""
        snapshot = state.methods_snapshot()
        snapshot["ops_visibility"] = "registry_read_only"
        return snapshot

    @app.get("/v1/ops/retrieval")
    def ops_retrieval(_: str = Depends(ops_auth)) -> dict[str, Any]:
        """Return sanitized retrieval-index health across tenants."""
        return state.ops_retrieval_status()

    @app.get("/v1/ops/ingestion")
    def ops_ingestion(actor: str = Depends(ops_auth)) -> dict[str, Any]:
        """Return sanitized durable ingestion status across tenants and audit the read."""
        state.audit(
            actor=actor,
            action="ops.ingestion.list",
            resource="ingestion",
            detail={"scope": "cross_tenant_read"},
        )
        return state.ops_ingestion_status()

    @app.get("/v1/ops/ingestion/dead-letters")
    def ops_ingestion_dead_letters(
        tenant_id: str = Query(min_length=1, max_length=40),
        scope: Literal["events", "features", "outcomes"] = "events",
        limit: int = Query(default=100, ge=1, le=1000),
        actor: str = Depends(ops_auth),
    ) -> dict[str, Any]:
        """List one tenant's open dead letters for staff triage; audit only successful reads."""
        result = state.ingestion_dead_letters(tenant_id, scope=scope, limit=limit)
        state.audit(
            actor=actor,
            action="ops.ingestion.dead_letter.list",
            tenant_id=tenant_id,
            resource=f"tenant:{tenant_id}:dead_letters:{scope}",
            detail={"scope": "cross_tenant_read", "limit": limit},
        )
        return result

    @app.post("/v1/ops/ingestion/dead-letters/replay")
    def ops_ingestion_dead_letters_replay(
        req: OpsIngestionReplayRequest, actor: str = Depends(ops_auth)
    ) -> dict[str, Any]:
        """Replay open dead letters for a tenant; the state layer records the audit entry."""
        return state.replay_ingestion_dead_letters(
            req.tenant_id, scope=req.scope, limit=req.limit, actor=actor
        )

    @app.get("/v1/ops/tenants")
    def ops_tenants(actor: str = Depends(ops_auth)) -> dict[str, Any]:
        """List all tenant summaries and record the cross-tenant read in audit."""
        state.audit(
            actor=actor,
            action="ops.tenants.list",
            resource="tenants",
            detail={"scope": "cross_tenant_read"},
        )
        return state.ops_tenants()

    @app.get("/v1/ops/tenants/{tenant_id}")
    def ops_tenant(tenant_id: str, actor: str = Depends(ops_auth)) -> dict[str, Any]:
        """Return one tenant's details and record the access in audit."""
        state.audit(
            actor=actor,
            action="ops.tenant.read",
            tenant_id=tenant_id,
            resource=f"tenant:{tenant_id}",
            detail={"scope": "cross_tenant_read"},
        )
        return state.ops_tenant(tenant_id)

    @app.post("/v1/ops/tenants")
    def ops_create_tenant(
        req: OpsTenantCreateRequest, actor: str = Depends(ops_auth)
    ) -> dict[str, Any]:
        """Create a tenant, its default admin key and return the key secret once."""
        tenant, secret = state.create_tenant(
            req.tenant_id,
            name=req.name,
            scopes=req.scopes,
            region=req.region,
            qps_limit=req.qps_limit,
            monthly_event_quota=req.monthly_event_quota,
            storage_mb=req.storage_mb,
            actor=actor,
        )
        return {
            "tenant": state.ops_tenant(tenant.tenant_id),
            "api_key": secret,
            "warning": "Store this API key now. It is shown once and only its hash is kept.",
        }

    @app.post("/v1/ops/kill-switch")
    def ops_kill_switch(req: KillSwitchRequest, actor: str = Depends(ops_auth)) -> dict[str, Any]:
        """Engage or release the global or tenant kill switch."""
        return state.set_kill_switch(
            tenant_id=req.tenant_id,
            engaged=req.engaged,
            reason=req.reason,
            actor=actor,
        )

    @app.post("/v1/ops/tenants/{tenant_id}/rollback")
    def ops_rollback(
        tenant_id: str, req: OpsRollbackRequest, actor: str = Depends(ops_auth)
    ) -> dict[str, Any]:
        """Force a tenant rollout back to baseline and record the staff action."""
        return state.rollback_rollout(tenant_id, reason=req.reason, actor=actor)

    @app.get("/v1/ops/audit/integrity")
    def ops_audit_integrity(_: str = Depends(ops_auth)) -> dict[str, Any]:
        """Verify the configured append-only audit log or in-memory hash chain."""
        return state.audit_integrity()

    @app.get("/v1/ops/audit/outbox")
    def ops_audit_outbox(
        tenant_id: str | None = Query(default=None, min_length=1, max_length=40),
        limit: int = Query(default=100, ge=1, le=1000),
        actor: str = Depends(ops_auth),
    ) -> dict[str, Any]:
        """Return audit mirror outbox status and dead-letter metadata (no payloads)."""
        result = {
            "outbox": state.audit_outbox_status(tenant_id=tenant_id),
            "dead_letters": state.audit_outbox_dead_letters(tenant_id=tenant_id, limit=limit),
        }
        # Diagnostic reads must not enqueue tenant rows behind a dead letter or
        # make polling grow the tenant backlog: record the staff action globally
        # and name the inspected tenant in the detail only.
        state.audit(
            actor=actor,
            action="ops.audit.outbox.read",
            tenant_id=None,
            resource="audit_outbox",
            detail={
                "scope": "cross_tenant_read",
                "target_tenant_id": tenant_id,
                "limit": limit,
            },
        )
        return result

    @app.post("/v1/ops/audit/outbox/retry")
    def ops_audit_outbox_retry(
        req: OpsAuditOutboxRetryRequest, actor: str = Depends(ops_auth)
    ) -> dict[str, Any]:
        """Retry pending audit mirror rows and optionally replay dead letters."""
        result = state.retry_audit_outbox(tenant_id=req.tenant_id, include_dead=req.include_dead)
        state.audit(
            actor=actor,
            action="ops.audit.outbox.retry",
            tenant_id=None,
            resource="audit_outbox",
            detail={
                "target_tenant_id": req.tenant_id,
                "include_dead": req.include_dead,
                "replayed_dead": result.get("replayed_dead", 0),
                "delivered": result.get("delivered", 0),
                "dead_lettered": result.get("dead_lettered", 0),
                "retried": result.get("retried", 0),
                "deferred": result.get("deferred", 0),
            },
        )
        return result

    @app.get("/v1/ops/audit/lineage")
    def ops_audit_lineage(
        tenant_id: str | None = Query(default=None),
        limit: int = Query(default=500, ge=1, le=5000),
        actor: str = Depends(ops_auth),
    ) -> dict[str, Any]:
        """Export audit entries as an OpenLineage-compatible RunEvent subset."""
        state.audit(
            actor=actor,
            action="ops.audit.lineage_export",
            tenant_id=tenant_id,
            resource="audit",
            detail={
                "limit": limit,
                "scope": "cross_tenant_read" if tenant_id is None else "tenant_scoped",
            },
        )
        entries = state.audit_entries(tenant_id=tenant_id, limit=limit)
        try:
            events = audit_entries_to_openlineage(entries)
        except ValueError as exc:
            raise HTTPException(
                status_code=500,
                detail="Audit entries could not be projected to OpenLineage",
            ) from exc
        return {
            "schema": OPENLINEAGE_SUBSET_SCHEMA,
            "lineage_schema_version": OPENLINEAGE_LINEAGE_SCHEMA_VERSION,
            "producer": OPENLINEAGE_PRODUCER,
            "schema_url": OPENLINEAGE_SCHEMA_URL,
            "count": len(events),
            "events": events,
        }

    @app.post("/v1/ops/evidence/verify")
    def ops_evidence_verify(
        req: EvidenceVerifyRequest, actor: str = Depends(ops_auth)
    ) -> dict[str, Any]:
        """Verify an evidence bundle signature and binding; audit the verification.

        ``bundle_json`` preserves the exact numeric tokens of a downloaded bundle
        (for example ``1.0`` versus ``1`` and ``-0.0`` versus ``0``). Browser
        JSON round-trips otherwise normalize those values and break the HMAC.
        The legacy ``bundle`` object is still accepted for API callers.
        """
        bundle: dict[str, Any]
        if req.bundle_json is not None:
            if len(req.bundle_json.encode("utf-8")) > 5_000_000:
                raise HTTPException(status_code=413, detail="Evidence bundle exceeds 5 MB limit")
            try:
                parsed = json.loads(req.bundle_json, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422, detail="bundle_json must be valid strict JSON"
                ) from exc
            if not isinstance(parsed, dict):
                raise HTTPException(status_code=422, detail="bundle_json must be a JSON object")
            bundle = parsed
        elif req.bundle is not None:
            try:
                payload_size = len(json.dumps(req.bundle, allow_nan=False))
            except (TypeError, ValueError):
                payload_size = 0
            if payload_size > 5_000_000:
                raise HTTPException(status_code=413, detail="Evidence bundle exceeds 5 MB limit")
            bundle = req.bundle
        else:
            raise HTTPException(status_code=422, detail="bundle or bundle_json is required")
        result = verify_evidence_bundle(
            bundle,
            require_signature=req.require_signature,
            require_binding=req.require_binding,
        )
        raw_tenant = bundle.get("tenant_id")
        raw_report = bundle.get("report_id")
        tenant_id = (
            raw_tenant.strip()
            if isinstance(raw_tenant, str) and 0 < len(raw_tenant.strip()) <= 40
            else None
        )
        report_id = (
            raw_report.strip()
            if isinstance(raw_report, str) and 0 < len(raw_report.strip()) <= 80
            else None
        )
        state.audit(
            actor=actor,
            action="ops.evidence.verify",
            tenant_id=tenant_id,
            resource=f"report:{report_id}" if report_id else "evidence",
            detail={
                "valid": result["valid"],
                "signed": result["signed"],
                "signature_valid": result["signature_valid"],
                "key_id": result["key_id"],
                "binding_valid": result["binding"]["valid"],
                "errors": len(result["errors"]),
            },
        )
        return result

    @app.get("/v1/ops/audit")
    def ops_audit(
        fmt: Literal["json", "csv"] = Query(default="json", alias="format"),
        tenant_id: str | None = Query(default=None),
        limit: int = Query(default=500, ge=1, le=5000),
        actor: str = Depends(ops_auth),
    ) -> Any:
        """Export audit entries as JSON or CSV and log the export action."""
        state.audit(
            actor=actor,
            action="ops.audit.export",
            tenant_id=tenant_id,
            resource="audit",
            detail={"format": fmt, "limit": limit, "scope": "cross_tenant_read"},
        )
        content, media_type = state.export_audit(fmt=fmt, tenant_id=tenant_id, limit=limit)
        if fmt == "csv":
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            return Response(
                content=content,
                media_type=media_type,
                headers={
                    "Content-Disposition": f'attachment; filename="causalstream-audit-{stamp}.csv"'
                },
            )
        entries = json.loads(content)
        return {"entries": entries, "count": len(entries), "format": "json"}

    return app


def create_app() -> FastAPI:
    """Factory for ``uvicorn causal_stream.internal_api:create_app --factory``."""
    return build_ops_app()


__all__ = [
    "build_ops_app",
    "create_app",
    "generate_totp",
    "verify_totp",
]
