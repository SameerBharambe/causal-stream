"""Shared multi-tenant platform state for CausalStream Studio and CausalStream Ops."""

from __future__ import annotations

import base64
import contextlib
import contextvars
import copy
import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import __version__
from .bandits import LinUCB, OnlineExplorationLogger, SlateDecision, ThompsonSampling
from .causal_dml import estimate_dml_cate, qini_coefficient, uplift_auuc
from .decision_lifecycle import (
    DECISION_RECORD_SCHEMA_VERSION,
    build_recommendation_decision_record,
)
from .evidence import sign_evidence_bundle_if_configured
from .evidence_explanation import explain_ope_report
from .experimentation import (
    cuped_effect,
    experiment_design,
    experiment_validation_workflow,
    result_to_dict,
    segment_regression_analysis,
    sequential_analysis,
    srm_diagnostic,
    switchback_schedule,
)
from .ingestion import (
    OUTCOME_TYPES,
    DurableDecisionOutcomeLog,
    DurableEventLog,
    DurableFeatureHistory,
    EventSchema,
    IngestionError,
    SchemaRegistry,
    preview_event_identity_digest,
)
from .lakehouse import (
    FeatureContract,
    OnlineCache,
    OnlineStoreUnavailable,
    PointInTimeFeatureStore,
)
from .method_registry import list_methods, registry_summary
from .model_artifact import (
    ModelArtifactError,
    NumPyServingRankerModel,
    export_numpy_serving_ranker,
    load_artifact,
)
from .monitoring import DriftMonitor, LatencyTracker, sample_ratio_mismatch
from .native_ring import NativeEvent, NativeSpscQueueBridge
from .outbox import AuditOutbox, OutboxError
from .persistence import SCHEMA_VERSION as STATE_DB_SCHEMA_VERSION
from .persistence import (
    ControlPlaneStoreProtocol,
    PersistenceConflict,
    PersistenceCorruption,
    PersistenceError,
    open_control_plane_store,
)
from .recommendation import (
    CandidateSourceConfig,
    HardConstraints,
    ObjectiveWeights,
    RecommendationEngine,
    RecommendationExperienceConfig,
    RerankConfig,
    build_experience_config,
)
from .recommendation import list_templates as recommendation_templates
from .recsys_ranker import (
    CausalRefutations,
    GateCheck,
    PromotionGateResult,
    evaluate_ope,
    evaluate_promotion_gate,
)
from .retrieval import TwoTowerRetriever, fit_position_bias_model
from .retrieval_backends import FaissEmbeddingBackend, RetrievalIndexArtifact
from .rollout import (
    PromotionBlockedError,
    RolloutStage,
    RolloutStateMachine,
    RolloutTransition,
)
from .security import neutralize_csv_cell
from .slate_ope import evaluate_slate_ope
from .telemetry import add_counter, instrumented, telemetry_status

ALL_SCOPES: tuple[str, ...] = ("admin", "read", "rank", "events", "ope", "features")
TENANT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{1,39}$")
EVENT_TYPES = {"impression", "click", "conversion", "purchase", "skip"}
POSITIVE_EVENTS = {"click", "conversion", "purchase"}
EXPLORATION_POLICIES = {"greedy", "linucb", "thompson"}


class StateError(Exception):
    """Base API error carrying an HTTP status code."""

    status_code = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class TenantNotFound(StateError):
    """Raised when a tenant id does not exist."""

    status_code = 404


class TenantExists(StateError):
    """Raised when creating a tenant id that already exists."""

    status_code = 409


class ResourceNotFound(StateError):
    """Raised when a requested tenant resource does not exist."""

    status_code = 404


class RateLimited(StateError):
    """Raised when a tenant exceeds its request rate limit."""

    status_code = 429

    def __init__(self, message: str, retry_after_s: float = 1.0) -> None:
        super().__init__(message, 429)
        self.retry_after_s = retry_after_s


class QuotaExceeded(StateError):
    """Raised when a tenant exceeds its usage quota."""

    status_code = 429


class ScopeDenied(StateError):
    """Raised when an API key lacks the required scope."""

    status_code = 403


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def hash_api_key(api_key: str) -> str:
    """Return the SHA-256 hex digest stored in place of a raw API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    """Generate a new opaque customer API key."""
    return f"cs_live_{secrets.token_urlsafe(24)}"


_GENESIS_HASH = "0" * 64
_AUDIT_IP: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "causalstream_audit_ip", default=None
)


def _normalize_ip(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned or len(cleaned) > 64:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    return cleaned


def extract_client_ip(
    peer_host: str | None, forwarded_for: str | None, *, trust_proxy: bool = False
) -> str | None:
    """Resolve the audit client IP, honoring X-Forwarded-For only when trusted."""
    if trust_proxy and forwarded_for:
        return _normalize_ip(forwarded_for.split(",", 1)[0])
    return _normalize_ip(peer_host)


def set_audit_ip(ip: str | None) -> contextvars.Token[str | None]:
    """Bind the request client IP for audit entries created in this context."""
    return _AUDIT_IP.set(_normalize_ip(ip))


def reset_audit_ip(token: contextvars.Token[str | None]) -> None:
    """Restore the previous request client IP context."""
    _AUDIT_IP.reset(token)


def audit_log_path_from_env(env: Mapping[str, str] | None = None) -> str | None:
    """Return the configured append-only audit JSONL path, if any."""
    source = os.environ if env is None else env
    raw = source.get("CAUSALSTREAM_AUDIT_LOG_PATH", "").strip()
    return raw or None


def trust_proxy_headers_from_env(env: Mapping[str, str] | None = None) -> bool:
    """Return whether X-Forwarded-For may be trusted for audit client IP capture."""
    source = os.environ if env is None else env
    return source.get("CAUSALSTREAM_TRUST_PROXY_HEADERS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def policy_approval_required_from_env(env: Mapping[str, str] | None = None) -> bool:
    """Return whether current policy versions must be approved before promotion."""
    source = os.environ if env is None else env
    return source.get("CAUSALSTREAM_REQUIRE_POLICY_APPROVAL", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def state_db_path_from_env(env: Mapping[str, str] | None = None) -> str | None:
    """Return the configured control-plane state location (SQLite path or PostgreSQL DSN)."""
    source = os.environ if env is None else env
    raw = source.get("CAUSALSTREAM_STATE_DB_PATH", "").strip()
    return raw or None


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_artifact_digest(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("artifact_digest must be a SHA-256 hex string")
    raw = value.strip().lower()
    hex_part = raw[7:] if raw.startswith("sha256:") else raw
    if not re.fullmatch(r"[0-9a-f]{64}", hex_part):
        raise ValueError("artifact_digest must be sha256:<64 hex chars> or 64 hex chars")
    return f"sha256:{hex_part}"


def _canonical_audit_hash(entry: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in entry.items() if k != "entry_hash"}
    return _canonical_sha256(payload)


def verify_audit_chain(
    entries: Sequence[Mapping[str, Any]], *, require_genesis: bool = False
) -> dict[str, Any]:
    """Verify hash-chain linkage and entry hashes for an audit sequence."""
    errors: list[str] = []
    previous_hash: str | None = _GENESIS_HASH if require_genesis else None
    for idx, entry in enumerate(entries):
        entry_hash = entry.get("entry_hash")
        prev_hash = entry.get("prev_hash")
        if previous_hash is not None and prev_hash != previous_hash:
            errors.append(f"entry {idx}: prev_hash mismatch")
        if not isinstance(entry_hash, str) or entry_hash != _canonical_audit_hash(entry):
            errors.append(f"entry {idx}: entry_hash mismatch")
        if idx > 0:
            prev_id = entries[idx - 1].get("id")
            if (
                isinstance(prev_id, int)
                and isinstance(entry.get("id"), int)
                and entry["id"] != prev_id + 1
            ):
                errors.append(f"entry {idx}: non-contiguous id")
        previous_hash = str(entry_hash) if entry_hash is not None else ""
    return {"valid": not errors, "checked": len(entries), "errors": errors[:10]}


@dataclass(frozen=True)
class ApiKeyRecord:
    """Metadata for a tenant API key; only the hash is persisted."""

    key_id: str
    tenant_id: str
    name: str
    prefix: str
    last4: str
    key_hash: str
    scopes: tuple[str, ...]
    created_at: float
    revoked_at: float | None = None
    last_used_at: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize key metadata without exposing the hash or secret."""
        return {
            "key_id": self.key_id,
            "tenant_id": self.tenant_id,
            "name": self.name,
            "prefix": self.prefix,
            "last4": self.last4,
            "scopes": list(self.scopes),
            "created_at": self.created_at,
            "revoked_at": self.revoked_at,
            "last_used_at": self.last_used_at,
            "revoked": self.revoked_at is not None,
        }


@dataclass(frozen=True)
class CatalogItem:
    """Immutable catalog item with embedding, optional features and uplift metadata."""

    item_id: int
    embedding: tuple[float, ...]
    features: tuple[float, ...] | None
    uplift: float
    popularity: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Serialize the catalog item for API responses."""
        return {
            "item_id": self.item_id,
            "embedding": list(self.embedding),
            "features": None if self.features is None else list(self.features),
            "uplift": self.uplift,
            "popularity": self.popularity,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PolicyConfig:
    """Reranker weights and retrieval depth for a named policy."""

    name: str
    uplift_lambda: float = 0.35
    mmr_diversity: float = 0.15
    top_k_retrieve: int = 100

    def as_dict(self) -> dict[str, Any]:
        """Serialize the policy configuration for API responses."""
        return {
            "name": self.name,
            "uplift_lambda": self.uplift_lambda,
            "mmr_diversity": self.mmr_diversity,
            "top_k_retrieve": self.top_k_retrieve,
        }


@dataclass(frozen=True)
class PolicyVersion:
    """Immutable policy configuration snapshot with provenance and approval state."""

    version_id: str
    policy_name: str
    role: str
    version_number: int
    config: dict[str, Any]
    config_digest: str
    artifact_digest: str | None
    model_version: str
    notes: str
    created_at: float
    created_by: str
    status: str
    version_digest: str
    approved_at: float | None = None
    approved_by: str | None = None
    approval_note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize the immutable policy version and approval metadata."""
        return {
            "version_id": self.version_id,
            "policy_name": self.policy_name,
            "role": self.role,
            "version_number": self.version_number,
            "config": dict(self.config),
            "config_digest": self.config_digest,
            "artifact_digest": self.artifact_digest,
            "model_version": self.model_version,
            "notes": self.notes,
            "created_at": self.created_at,
            "created_by": self.created_by,
            "status": self.status,
            "version_digest": self.version_digest,
            "approved_at": self.approved_at,
            "approved_by": self.approved_by,
            "approval_note": self.approval_note,
        }


class UsageMeter:
    """Monthly usage counters and billable units (no currency or fabricated pricing)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._period = self._current_period()
        self._counters = self._blank()

    @staticmethod
    def _current_period() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    @staticmethod
    def _blank() -> dict[str, int]:
        return {
            "rank_requests": 0,
            "ranked_items_served": 0,
            "events_ingested": 0,
            "ope_evaluations": 0,
            "feature_writes": 0,
            "fallback_serves": 0,
            "cache_fallbacks": 0,
        }

    def _rollover(self) -> None:
        period = self._current_period()
        if period != self._period:
            self._period = period
            self._counters = self._blank()

    def increment(self, key: str, amount: int = 1) -> None:
        """Increment a named counter under the state lock."""
        with self._lock:
            self._rollover()
            self._counters[key] = self._counters.get(key, 0) + int(amount)

    def snapshot(self, monthly_event_quota: int | None = None) -> dict[str, Any]:
        """Return a thread-safe copy of tenant counters and quotas."""
        with self._lock:
            self._rollover()
            data: dict[str, Any] = dict(self._counters)
        data["period"] = self._period
        data["billable_units"] = (
            data["ranked_items_served"] + data["events_ingested"] + data["ope_evaluations"]
        )
        data["billing_basis"] = "ranked_items_served + events_ingested + ope_evaluations"
        if monthly_event_quota is not None:
            data["monthly_event_quota"] = int(monthly_event_quota)
            data["monthly_event_remaining"] = max(
                0, int(monthly_event_quota) - data["events_ingested"]
            )
        return data


class StreamHealthTracker:
    """Tracks synchronous handoff through the C++20 SPSC ring (or deque fallback)."""

    def __init__(self) -> None:
        self._bridge = NativeSpscQueueBridge()
        self._lock = threading.RLock()
        self.processed = 0
        self.dropped = 0
        self.last_event_ts: float | None = None

    def emit(self, cell_id: int, signal: float = 0.0, uplift: float = 0.0) -> bool:
        """Emit one telemetry cell into the tenant's event stream ring."""
        ev = NativeEvent(
            cell_id=int(cell_id) & ((1 << 64) - 1),
            timestamp_ns=time.time_ns(),
            signal_score=float(signal),
            uplift_weight=float(uplift),
        )
        with self._lock:
            ok_push = self._bridge.try_push(ev)
            if not ok_push:
                self.dropped += 1
                return False
            popped = self._bridge.try_pop()
            if popped is None:
                self.dropped += 1
                return False
            self.processed += 1
            self.last_event_ts = time.time()
            return True

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the tenant's stream ring health."""
        with self._lock:
            native = bool(self._bridge.using_native_cpp)
            total = self.processed + self.dropped
            now = time.time()
            return {
                "native_cpp_loaded": native,
                "engine": "cpp20_lockfree_spsc" if native else "python_deque_fallback",
                "ring_capacity": 4096 if native else 4095,
                "queue_depth": 0,
                "handoff_mode": "synchronous_push_pop",
                "processed_events": self.processed,
                "dropped_events": self.dropped,
                "drop_rate": round(self.dropped / total, 6) if total else 0.0,
                "last_event_ts": self.last_event_ts,
                "lag_s": round(max(0.0, now - self.last_event_ts), 4)
                if self.last_event_ts is not None
                else None,
            }

    def close(self) -> None:
        """Close the tenant's native event-stream bridge."""
        self._bridge.close()


class TenantState:
    """All per-tenant state: keys, catalog, policies, features, stream, rollout and audit."""

    def __init__(
        self,
        *,
        tenant_id: str,
        name: str,
        region: str,
        qps_limit: float,
        monthly_event_quota: int,
        storage_mb: int,
    ) -> None:
        self.tenant_id = tenant_id
        self.name = name
        self.region = region
        self.qps_limit = float(qps_limit)
        self.monthly_event_quota = int(monthly_event_quota)
        self.storage_mb = int(storage_mb)
        self.status = "active"
        self.created_at = time.time()
        self.lock = threading.RLock()
        self.keys: dict[str, ApiKeyRecord] = {}
        self.catalog: dict[int, CatalogItem] = {}
        self.policies: dict[str, PolicyConfig] = {"baseline": PolicyConfig(name="baseline")}
        self.policy_versions: list[PolicyVersion] = []
        self.policy_version_ids: dict[str, str] = {}
        self.role_policy_version_ids: dict[str, str] = {}
        self.rollout = RolloutStateMachine(baseline_policy="baseline", candidate_policy=None)
        self.drift = DriftMonitor()
        self.logger = OnlineExplorationLogger()
        self.bandits: dict[str, LinUCB | ThompsonSampling] = {}
        self.contract: FeatureContract | None = None
        self.feature_store = PointInTimeFeatureStore()
        self.online_store_degraded = False
        self.feature_watermark: float | None = None
        self.last_gate: dict[str, Any] | None = None
        self.ope_reports: deque[dict[str, Any]] = deque(maxlen=50)
        self.traffic_counts: dict[str, int] = {"baseline": 0, "candidate": 0}
        self.alerts: deque[dict[str, Any]] = deque(maxlen=100)
        self.usage = UsageMeter()
        self.event_ids: deque[str] = deque(maxlen=50_000)
        self._event_id_set: set[str] = set()
        self._event_digest_by_id: dict[str, str] = {}
        self.rank_replay_cache: dict[str, dict[str, Any]] = {}
        self.kill_switch = False
        self.kill_switch_reason = ""
        self._rate_tokens = float(qps_limit)
        self._rate_last = time.monotonic()
        self.latency = LatencyTracker()
        self.activity_requests: deque[float] = deque(maxlen=5000)
        self.activity_events: deque[float] = deque(maxlen=5000)
        self.recommendation_experiences: list[dict[str, Any]] = []
        self.recommendation_last_preview: dict[str, Any] | None = None
        self.recommendation_last_evaluation: dict[str, Any] | None = None
        self.interaction_events: deque[dict[str, Any]] = deque(maxlen=50_000)
        self.retrieval_index: RetrievalIndexArtifact | None = None
        self.catalog_revision = 0

    def allow_request(self, now: float | None = None) -> bool:
        """Apply a token-bucket rate limit and return whether this request is allowed."""
        with self.lock:
            current = time.monotonic() if now is None else float(now)
            elapsed = max(0.0, current - self._rate_last)
            self._rate_last = current
            self._rate_tokens = min(self.qps_limit, self._rate_tokens + elapsed * self.qps_limit)
            if self._rate_tokens >= 1.0:
                self._rate_tokens -= 1.0
                return True
            return False

    def retry_after(self) -> float:
        """Seconds until the tenant rate-limit bucket has another token."""
        with self.lock:
            deficit = max(0.0, 1.0 - self._rate_tokens)
            return round(deficit / self.qps_limit, 4) if self.qps_limit > 0 else 1.0

    def has_active_admin_key(self) -> bool:
        """Return whether the tenant has at least one unrevoked admin key."""
        return any(rec.revoked_at is None and "admin" in rec.scopes for rec in self.keys.values())

    def policy(self, name: str) -> PolicyConfig:
        """Resolve a named policy, falling back to the current baseline policy."""
        if name in self.policies:
            return self.policies[name]
        baseline = self.policies.get(self.rollout.baseline_policy)
        if baseline is not None:
            return baseline
        return next(iter(self.policies.values()))

    def overview_alerts(self) -> list[dict[str, Any]]:
        """Return recent alerts for the tenant overview."""
        with self.lock:
            return list(self.alerts)[-20:]


class PlatformState:
    """In-memory control/data plane shared by the customer API and the internal ops API."""

    def __init__(
        self,
        *,
        online_store_factory: Callable[..., OnlineCache] | None = None,
        rank_timeout_ms: float = 20.0,
        default_qps_limit: float = 25.0,
        default_monthly_event_quota: int = 1_000_000,
        default_storage_mb: int = 1024,
        require_computed_refutations: bool = False,
        require_policy_approval: bool = False,
        audit_log_path: str | None = None,
        state_db_path: str | None = None,
        model_artifact_dir: str | None = None,
        ingestion_db_path: str | None = None,
        feature_history_db_path: str | None = None,
        outcome_db_path: str | None = None,
        require_separation_of_duties: bool = False,
        tenant_audit_dsn: str | None = None,
        tenant_audit_store: Any | None = None,
        tenant_data_dsn: str | None = None,
        tenant_data_store: Any | None = None,
        audit_outbox_path: str | None = None,
        audit_outbox_max_attempts: int = 5,
        audit_outbox_base_backoff_s: float = 1.0,
        audit_outbox_retention_rows: int = 10_000,
        audit_outbox_retention_s: float = 7 * 86_400.0,
    ) -> None:
        self._lock = threading.RLock()
        self._tenants: dict[str, TenantState] = {}
        self._key_lookup: dict[str, tuple[str, str]] = {}
        self._audit: deque[dict[str, Any]] = deque(maxlen=20_000)
        self._audit_seq = 0
        self._audit_prev_hash = _GENESIS_HASH
        self.audit_write_errors = 0
        self._audit_lock = threading.RLock()
        # Serializes hash-chain writers (sequence, prev_hash, PG commit) while
        # _audit_lock only guards short in-memory reads and appends. Snapshot
        # flushes therefore never wait behind an in-flight PostgreSQL commit.
        self._audit_commit_lock = threading.RLock()
        self._audit_log_path: str | None = None
        self._audit_file_initialized = False
        self._audit_loaded_from_snapshot = False
        self._tenant_audit_store: Any | None = tenant_audit_store
        self._owns_tenant_audit_store = False
        self._tenant_data_store: Any | None = tenant_data_store
        self._owns_tenant_data_store = False
        # Consecutive failed tenant-data writes; cleared by the next successful write.
        self.tenant_data_write_errors = 0
        self.tenant_audit_write_errors = 0
        self.tenant_audit_delivery_retries = 0
        self._audit_mirror_gaps: dict[int, dict[str, Any]] = {}
        self._direct_mirror_last_id: dict[str, int] = {}
        self._tenant_audit_outbox: AuditOutbox | None = None
        self._owns_audit_outbox = False
        self._tenant_audit_outbox_lock = threading.RLock()
        self.audit_outbox_max_attempts = max(1, int(audit_outbox_max_attempts))
        self.audit_outbox_base_backoff_s = max(0.0, float(audit_outbox_base_backoff_s))
        self.audit_outbox_retention_rows = max(0, int(audit_outbox_retention_rows))
        self.audit_outbox_retention_s = max(0.0, float(audit_outbox_retention_s))
        self.online_store_factory = online_store_factory
        self.rank_timeout_ms = float(rank_timeout_ms)
        self.default_qps_limit = float(default_qps_limit)
        self.default_monthly_event_quota = int(default_monthly_event_quota)
        self.default_storage_mb = int(default_storage_mb)
        self.require_computed_refutations = bool(require_computed_refutations)
        self.require_policy_approval = bool(require_policy_approval)
        self.require_separation_of_duties = bool(
            require_separation_of_duties
            or os.environ.get("CAUSALSTREAM_REQUIRE_SEPARATION_OF_DUTIES", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        resolved_ingestion = (
            ingestion_db_path
            if ingestion_db_path is not None
            else os.environ.get("CAUSALSTREAM_INGESTION_DB_PATH")
        )
        self.ingestion_db_path: str | None = (
            str(resolved_ingestion).strip() if resolved_ingestion else None
        )
        resolved_feature_history = (
            feature_history_db_path
            if feature_history_db_path is not None
            else os.environ.get("CAUSALSTREAM_FEATURE_HISTORY_DB_PATH")
        )
        self.feature_history_db_path: str | None = (
            str(resolved_feature_history).strip() if resolved_feature_history else None
        )
        resolved_outcome_db = (
            outcome_db_path
            if outcome_db_path is not None
            else os.environ.get("CAUSALSTREAM_OUTCOME_DB_PATH")
        )
        self.outcome_db_path: str | None = (
            str(resolved_outcome_db).strip() if resolved_outcome_db else None
        )
        try:
            event_registry = SchemaRegistry()
            event_registry.register(
                EventSchema(
                    name="event",
                    version=1,
                    fields={},
                    allow_unknown=True,
                    description="Default CausalStream interaction event envelope",
                )
            )
            self.durable_events: DurableEventLog | None = (
                DurableEventLog(self.ingestion_db_path, registry=event_registry)
                if self.ingestion_db_path
                else None
            )
            self.durable_feature_history: DurableFeatureHistory | None = (
                DurableFeatureHistory(self.feature_history_db_path)
                if self.feature_history_db_path
                else None
            )
            self.durable_outcomes: DurableDecisionOutcomeLog | None = (
                DurableDecisionOutcomeLog(self.outcome_db_path) if self.outcome_db_path else None
            )
        except (OSError, ValueError, IngestionError) as exc:
            raise ValueError(f"Durable ingestion store failed to open: {exc}") from exc
        resolved_artifact_dir = (
            model_artifact_dir
            if model_artifact_dir is not None
            else os.environ.get("CAUSALSTREAM_MODEL_ARTIFACT_DIR")
        )
        self.model_artifact_dir: str | None = (
            str(resolved_artifact_dir).strip() if resolved_artifact_dir else None
        )
        self._serving_model_cache: dict[int, NumPyServingRankerModel] = {}
        self._recommendation_engine_cache: dict[tuple[Any, ...], RecommendationEngine] = {}
        self.latency = LatencyTracker(maxlen=5000)
        self.stream = StreamHealthTracker()
        self.global_alerts: deque[dict[str, Any]] = deque(maxlen=500)
        self.requests_total = 0
        self.errors_total = 0
        self.global_kill_switch = False
        self.global_kill_switch_reason = ""
        self.started_at = time.time()
        self._persistence_lock = threading.RLock()
        self._persistence_store: ControlPlaneStoreProtocol | None = None
        self._persistence_revision = 0
        self._persistence_pending = False
        self.persistence_write_errors = 0
        self.persistence_enabled = False
        self._persistence_backend: str = "sqlite"
        self._state_db_path: str | None = None
        resolved_db_path = state_db_path if state_db_path is not None else state_db_path_from_env()
        if resolved_db_path:
            try:
                store = open_control_plane_store(str(resolved_db_path))
            except PersistenceError as exc:
                raise ValueError(f"State database failed to open: {exc}") from exc
            try:
                loaded = store.load()
                if loaded is not None:
                    revision, payload = loaded
                    self._restore_control_plane(payload)
                    self._persistence_revision = revision
            except PersistenceError as exc:
                store.close()
                raise ValueError(f"State database failed validation: {exc}") from exc
            self._persistence_store = store
            self._persistence_backend = str(getattr(store, "backend", "sqlite"))
            self._state_db_path = store.path
            self.persistence_enabled = True
        if audit_log_path:
            self._init_audit_log(str(audit_log_path))
        resolved_tenant_audit_dsn = (
            tenant_audit_dsn
            if tenant_audit_dsn is not None
            else os.environ.get("CAUSALSTREAM_TENANT_RLS_DSN")
        )
        if (
            self._tenant_audit_store is None
            and resolved_tenant_audit_dsn is not None
            and str(resolved_tenant_audit_dsn).strip()
        ):
            try:
                from .postgres_store import TenantScopedStore

                require_restricted_role = (
                    os.environ.get("CAUSALSTREAM_ALLOW_OWNER_RLS_ROLE", "").strip() != "1"
                )
                self._tenant_audit_store = TenantScopedStore(
                    str(resolved_tenant_audit_dsn).strip(),
                    require_restricted_role=require_restricted_role,
                )
                self._owns_tenant_audit_store = True
            except Exception as exc:
                raise ValueError(f"Tenant audit RLS store failed to open: {exc}") from exc
        resolved_tenant_data_dsn = (
            tenant_data_dsn
            if tenant_data_dsn is not None
            else os.environ.get("CAUSALSTREAM_TENANT_DATA_DSN")
        )
        if resolved_tenant_data_dsn is None or not str(resolved_tenant_data_dsn).strip():
            resolved_tenant_data_dsn = resolved_tenant_audit_dsn
        if (
            self._tenant_data_store is None
            and resolved_tenant_data_dsn is not None
            and str(resolved_tenant_data_dsn).strip()
        ):
            try:
                from .postgres_store import PostgresTenantDataStore

                require_restricted_role = (
                    os.environ.get("CAUSALSTREAM_ALLOW_OWNER_RLS_ROLE", "").strip() != "1"
                )
                self._tenant_data_store = PostgresTenantDataStore(
                    str(resolved_tenant_data_dsn).strip(),
                    require_restricted_role=require_restricted_role,
                )
                self._owns_tenant_data_store = True
            except Exception as exc:
                raise ValueError(f"Tenant data RLS store failed to open: {exc}") from exc
        if self._tenant_audit_store is not None:
            resolved_outbox = audit_outbox_path
            if resolved_outbox is None:
                resolved_outbox = os.environ.get("CAUSALSTREAM_AUDIT_OUTBOX_DB_PATH")
            if resolved_outbox is not None and str(resolved_outbox).strip():
                resolved_outbox = str(resolved_outbox).strip()
            elif (
                self.persistence_enabled
                and self._persistence_backend == "sqlite"
                and self._state_db_path
            ):
                resolved_outbox = f"{self._state_db_path}.audit_outbox.sqlite3"
            else:
                resolved_outbox = None
            try:
                self._tenant_audit_outbox = AuditOutbox(resolved_outbox)
                self._owns_audit_outbox = True
            except Exception as exc:
                raise ValueError(f"Tenant audit outbox failed to open: {exc}") from exc

    # ------------------------------------------------------------------
    # Optional transactional control-plane persistence
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _tenant_write_scope(self, tenant: TenantState) -> Iterator[None]:
        """Hold a tenant lock and flush any deferred persistence after release."""
        try:
            with tenant.lock:
                yield
        finally:
            self._flush_pending_persistence()

    def _flush_pending_persistence(self) -> None:
        """Persist a snapshot if a deferred audit requested one."""
        if self._persistence_store is None:
            return
        with self._persistence_lock:
            with self._audit_lock:
                pending = self._persistence_pending
                self._persistence_pending = False
            if pending:
                self._persist_snapshot_locked()

    def _persist_snapshot(self) -> None:
        """Commit the current control-plane snapshot when persistence is enabled."""
        if self._persistence_store is None:
            return
        with self._persistence_lock:
            self._persist_snapshot_locked()

    def _persist_snapshot_locked(self) -> None:
        """Build and save one snapshot while holding the persistence lock."""
        store = self._persistence_store
        if store is None:
            return
        payload = self._serialize_control_plane()
        try:
            revision = store.save(payload, expected_revision=self._persistence_revision)
        except PersistenceConflict as exc:
            self.persistence_write_errors += 1
            raise StateError(
                "State persistence conflict: another writer committed a newer revision; reload required",
                409,
            ) from exc
        except PersistenceError as exc:
            self.persistence_write_errors += 1
            raise StateError(f"State persistence write failed: {exc}", 503) from exc
        self._persistence_revision = revision

    def _serialize_control_plane(self) -> dict[str, Any]:
        """Build a deterministic snapshot of durable control-plane state.

        The registry lock only copies the tenant list. It is released before the
        per-tenant locks are taken so that writers never hold ``_lock`` while
        waiting for a tenant lock (which would invert the lock order used by
        tenant-scoped reads such as :meth:`overview`).
        """
        with self._lock:
            tenants = [self._tenants[key] for key in sorted(self._tenants)]
        serialized_tenants: list[dict[str, Any]] = []
        for tenant in tenants:
            with tenant.lock:
                serialized_tenants.append(self._serialize_tenant(tenant))
        with self._audit_lock:
            audit = list(self._audit)
            audit_seq = self._audit_seq
            audit_prev_hash = self._audit_prev_hash
            audit_gaps = [
                {"audit_id": audit_id, **dict(gap)}
                for audit_id, gap in sorted(self._audit_mirror_gaps.items())
            ]
        return {
            "schema_version": STATE_DB_SCHEMA_VERSION,
            "saved_at": time.time(),
            "tenants": serialized_tenants,
            "audit": audit,
            "audit_seq": audit_seq,
            "audit_prev_hash": audit_prev_hash,
            "audit_mirror_gaps": audit_gaps,
            "requests_total": self.requests_total,
            "errors_total": self.errors_total,
            "global_kill_switch": self.global_kill_switch,
            "global_kill_switch_reason": self.global_kill_switch_reason,
            "started_at": self.started_at,
        }

    @staticmethod
    def _serialize_tenant(tenant: TenantState) -> dict[str, Any]:
        """Serialize one tenant's durable governance and operations state."""
        with tenant.lock:
            contract_payload = None
            if tenant.contract is not None:
                contract_payload = {
                    **tenant.contract.canonical_payload(),
                    "max_age_s": tenant.contract.max_age_s,
                }
            usage_payload = {
                "period": tenant.usage._period,
                "counters": dict(tenant.usage._counters),
            }
            rollout = tenant.rollout
            return {
                "tenant_id": tenant.tenant_id,
                "name": tenant.name,
                "region": tenant.region,
                "qps_limit": tenant.qps_limit,
                "monthly_event_quota": tenant.monthly_event_quota,
                "storage_mb": tenant.storage_mb,
                "status": tenant.status,
                "created_at": tenant.created_at,
                "keys": [
                    {
                        "key_id": record.key_id,
                        "tenant_id": record.tenant_id,
                        "name": record.name,
                        "prefix": record.prefix,
                        "last4": record.last4,
                        "key_hash": record.key_hash,
                        "scopes": list(record.scopes),
                        "created_at": record.created_at,
                        "revoked_at": record.revoked_at,
                        "last_used_at": record.last_used_at,
                    }
                    for record in tenant.keys.values()
                ],
                "catalog": [item.as_dict() for item in tenant.catalog.values()],
                "policies": [policy.as_dict() for policy in tenant.policies.values()],
                "policy_versions": [version.as_dict() for version in tenant.policy_versions],
                "policy_version_ids": dict(tenant.policy_version_ids),
                "role_policy_version_ids": dict(tenant.role_policy_version_ids),
                "rollout": {
                    "baseline_policy": rollout.baseline_policy,
                    "candidate_policy": rollout.candidate_policy,
                    "stage": rollout.stage.value,
                    "history": rollout.history(),
                },
                "last_gate": tenant.last_gate,
                "traffic_counts": dict(tenant.traffic_counts),
                "ope_reports": list(tenant.ope_reports),
                "feature_contract": contract_payload,
                "usage": usage_payload,
                "kill_switch": tenant.kill_switch,
                "kill_switch_reason": tenant.kill_switch_reason,
                "recommendation_experiences": [
                    dict(exp) for exp in tenant.recommendation_experiences
                ],
                "retrieval_index": (
                    None
                    if tenant.retrieval_index is None
                    else base64.b64encode(tenant.retrieval_index.to_bytes()).decode("ascii")
                ),
            }

    @staticmethod
    def _restore_policy_version(data: Mapping[str, Any]) -> PolicyVersion:
        """Validate and rebuild one immutable policy version from a snapshot."""
        expected_fields = {
            "version_id",
            "policy_name",
            "role",
            "version_number",
            "config",
            "config_digest",
            "artifact_digest",
            "model_version",
            "notes",
            "created_at",
            "created_by",
            "status",
            "version_digest",
            "approved_at",
            "approved_by",
            "approval_note",
        }
        if set(data) != expected_fields:
            raise PersistenceCorruption("Policy version snapshot has unexpected fields")
        config = data.get("config")
        if not isinstance(config, dict):
            raise PersistenceCorruption("Policy version config is malformed")
        if _canonical_sha256(config) != data.get("config_digest"):
            raise PersistenceCorruption("Policy version config digest mismatch")
        expected_version_digest = _canonical_sha256(
            {
                "policy_name": data.get("policy_name"),
                "role": data.get("role"),
                "version_number": data.get("version_number"),
                "config_digest": data.get("config_digest"),
                "artifact_digest": data.get("artifact_digest"),
                "model_version": data.get("model_version"),
            }
        )
        if expected_version_digest != data.get("version_digest"):
            raise PersistenceCorruption("Policy version digest mismatch")
        if data.get("role") not in {"baseline", "candidate"}:
            raise PersistenceCorruption("Policy version role is invalid")
        if data.get("status") not in {"pending", "approved", "rejected"}:
            raise PersistenceCorruption("Policy version status is invalid")
        try:
            return PolicyVersion(
                version_id=str(data["version_id"]),
                policy_name=str(data["policy_name"]),
                role=str(data["role"]),
                version_number=int(data["version_number"]),
                config=dict(config),
                config_digest=str(data["config_digest"]),
                artifact_digest=data["artifact_digest"],
                model_version=str(data["model_version"]),
                notes=str(data["notes"]),
                created_at=float(data["created_at"]),
                created_by=str(data["created_by"]),
                status=str(data["status"]),
                version_digest=str(data["version_digest"]),
                approved_at=(None if data["approved_at"] is None else float(data["approved_at"])),
                approved_by=(None if data["approved_by"] is None else str(data["approved_by"])),
                approval_note=(
                    None if data["approval_note"] is None else str(data["approval_note"])
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PersistenceCorruption("Policy version snapshot is malformed") from exc

    @classmethod
    def _restore_tenant(cls, data: Mapping[str, Any]) -> TenantState:
        """Validate and rebuild one tenant from a persisted snapshot."""
        required = {
            "tenant_id",
            "name",
            "region",
            "qps_limit",
            "monthly_event_quota",
            "storage_mb",
            "status",
            "created_at",
            "keys",
            "catalog",
            "policies",
            "policy_versions",
            "policy_version_ids",
            "role_policy_version_ids",
            "rollout",
            "last_gate",
            "traffic_counts",
            "ope_reports",
            "feature_contract",
            "usage",
            "kill_switch",
            "kill_switch_reason",
        }
        optional = {"recommendation_experiences", "retrieval_index"}
        if not required.issubset(data) or not set(data).issubset(required | optional):
            raise PersistenceCorruption("Tenant snapshot has unexpected fields")
        try:
            tenant = TenantState(
                tenant_id=str(data["tenant_id"]),
                name=str(data["name"]),
                region=str(data["region"]),
                qps_limit=float(data["qps_limit"]),
                monthly_event_quota=int(data["monthly_event_quota"]),
                storage_mb=int(data["storage_mb"]),
            )
            tenant.status = str(data["status"])
            tenant.created_at = float(data["created_at"])
            keys = data["keys"]
            if not isinstance(keys, list):
                raise PersistenceCorruption("Tenant keys snapshot is malformed")
            key_fields = {
                "key_id",
                "tenant_id",
                "name",
                "prefix",
                "last4",
                "key_hash",
                "scopes",
                "created_at",
                "revoked_at",
                "last_used_at",
            }
            for raw_key in keys:
                if not isinstance(raw_key, dict) or set(raw_key) != key_fields:
                    raise PersistenceCorruption("API key record snapshot is malformed")
                key_hash = str(raw_key["key_hash"])
                if not re.fullmatch(r"[0-9a-f]{64}", key_hash):
                    raise PersistenceCorruption("API key hash snapshot is invalid")
                scopes = raw_key["scopes"]
                if not isinstance(scopes, list) or any(scope not in ALL_SCOPES for scope in scopes):
                    raise PersistenceCorruption("API key scopes snapshot is invalid")
                record = ApiKeyRecord(
                    key_id=str(raw_key["key_id"]),
                    tenant_id=str(raw_key["tenant_id"]),
                    name=str(raw_key["name"]),
                    prefix=str(raw_key["prefix"]),
                    last4=str(raw_key["last4"]),
                    key_hash=key_hash,
                    scopes=tuple(str(scope) for scope in scopes),
                    created_at=float(raw_key["created_at"]),
                    revoked_at=(
                        None if raw_key["revoked_at"] is None else float(raw_key["revoked_at"])
                    ),
                    last_used_at=(
                        None if raw_key["last_used_at"] is None else float(raw_key["last_used_at"])
                    ),
                )
                if record.tenant_id != tenant.tenant_id:
                    raise PersistenceCorruption("API key belongs to another tenant")
                tenant.keys[record.key_id] = record
            catalog = data["catalog"]
            if not isinstance(catalog, list):
                raise PersistenceCorruption("Tenant catalog snapshot is malformed")
            for raw_item in catalog:
                if not isinstance(raw_item, dict):
                    raise PersistenceCorruption("Catalog item snapshot is malformed")
                item_id = int(raw_item["item_id"])
                embedding = tuple(float(v) for v in raw_item["embedding"])
                features_raw = raw_item.get("features")
                features = None if features_raw is None else tuple(float(v) for v in features_raw)
                metadata = raw_item.get("metadata") or {}
                if not isinstance(metadata, dict):
                    raise PersistenceCorruption("Catalog metadata snapshot is malformed")
                if not embedding or not all(np.isfinite(v) for v in embedding):
                    raise PersistenceCorruption("Catalog embedding snapshot is invalid")
                tenant.catalog[item_id] = CatalogItem(
                    item_id=item_id,
                    embedding=embedding,
                    features=features,
                    uplift=float(raw_item["uplift"]),
                    popularity=float(raw_item["popularity"]),
                    metadata=dict(metadata),
                )
            policies_raw = data["policies"]
            if not isinstance(policies_raw, list) or not policies_raw:
                raise PersistenceCorruption("Tenant policies snapshot is malformed")
            tenant.policies = {}
            for raw_policy in policies_raw:
                if not isinstance(raw_policy, dict):
                    raise PersistenceCorruption("Policy snapshot is malformed")
                policy = PolicyConfig(
                    name=str(raw_policy["name"]),
                    uplift_lambda=float(raw_policy["uplift_lambda"]),
                    mmr_diversity=float(raw_policy["mmr_diversity"]),
                    top_k_retrieve=int(raw_policy["top_k_retrieve"]),
                )
                tenant.policies[policy.name] = policy
            versions_raw = data["policy_versions"]
            if not isinstance(versions_raw, list):
                raise PersistenceCorruption("Policy version history snapshot is malformed")
            tenant.policy_versions = [
                cls._restore_policy_version(raw_version)
                for raw_version in versions_raw
                if isinstance(raw_version, dict)
            ]
            if len(tenant.policy_versions) != len(versions_raw):
                raise PersistenceCorruption("Policy version history contains a malformed entry")
            version_ids = set()
            for version in tenant.policy_versions:
                if version.version_id in version_ids:
                    raise PersistenceCorruption("Duplicate policy version id in snapshot")
                version_ids.add(version.version_id)
            policy_version_ids = data["policy_version_ids"]
            role_policy_version_ids = data["role_policy_version_ids"]
            if not isinstance(policy_version_ids, dict) or not isinstance(
                role_policy_version_ids, dict
            ):
                raise PersistenceCorruption("Policy version bindings snapshot is malformed")
            for _name, version_id in policy_version_ids.items():
                if str(version_id) not in version_ids:
                    raise PersistenceCorruption("Policy name binding references a missing version")
            for role, version_id in role_policy_version_ids.items():
                if role not in {"baseline", "candidate"} or str(version_id) not in version_ids:
                    raise PersistenceCorruption("Policy role binding references a missing version")
            tenant.policy_version_ids = {
                str(name): str(version_id) for name, version_id in policy_version_ids.items()
            }
            tenant.role_policy_version_ids = {
                str(role): str(version_id) for role, version_id in role_policy_version_ids.items()
            }
            rollout_data = data["rollout"]
            if not isinstance(rollout_data, dict):
                raise PersistenceCorruption("Rollout snapshot is malformed")
            stage = RolloutStage(str(rollout_data["stage"]))
            rollout = RolloutStateMachine(
                baseline_policy=str(rollout_data["baseline_policy"]),
                candidate_policy=(
                    None
                    if rollout_data.get("candidate_policy") is None
                    else str(rollout_data["candidate_policy"])
                ),
                stage=stage,
            )
            history_raw = rollout_data.get("history") or []
            if not isinstance(history_raw, list):
                raise PersistenceCorruption("Rollout history snapshot is malformed")
            rollout._history = [
                RolloutTransition(
                    from_stage=str(entry["from_stage"]),
                    to_stage=str(entry["to_stage"]),
                    timestamp=float(entry["timestamp"]),
                    reason=str(entry["reason"]),
                    actor=str(entry["actor"]),
                    gate_passed=entry.get("gate_passed"),
                    report_id=entry.get("report_id"),
                    model_version=entry.get("model_version"),
                    serving_artifact_digest=entry.get("serving_artifact_digest"),
                    artifact_role=entry.get("artifact_role"),
                )
                for entry in history_raw
            ]
            if rollout._history and rollout._history[-1].to_stage != stage.value:
                raise PersistenceCorruption("Rollout history does not match snapshot stage")
            if rollout.baseline_policy not in tenant.policies:
                raise PersistenceCorruption("Rollout baseline policy is missing")
            if (
                rollout.candidate_policy is not None
                and rollout.candidate_policy not in tenant.policies
            ):
                raise PersistenceCorruption("Rollout candidate policy is missing")
            tenant.rollout = rollout
            last_gate = data["last_gate"]
            if last_gate is not None and not isinstance(last_gate, dict):
                raise PersistenceCorruption("Last gate snapshot is malformed")
            tenant.last_gate = last_gate
            traffic_counts = data["traffic_counts"]
            if not isinstance(traffic_counts, dict):
                raise PersistenceCorruption("Traffic counts snapshot is malformed")
            tenant.traffic_counts = {
                str(name): int(count) for name, count in traffic_counts.items()
            }
            reports = data["ope_reports"]
            if not isinstance(reports, list) or any(not isinstance(r, dict) for r in reports):
                raise PersistenceCorruption("OPE reports snapshot is malformed")
            tenant.ope_reports = deque(reports[-50:], maxlen=50)
            contract_raw = data["feature_contract"]
            if contract_raw is not None:
                if not isinstance(contract_raw, dict):
                    raise PersistenceCorruption("Feature contract snapshot is malformed")
                contract = FeatureContract(
                    version=str(contract_raw["version"]),
                    schema=dict(contract_raw["schema"]),
                    transform_spec=dict(contract_raw.get("transform_spec") or {}),
                    max_age_s=(
                        None
                        if contract_raw.get("max_age_s") is None
                        else float(contract_raw["max_age_s"])
                    ),
                    name=str(contract_raw.get("name", "features")),
                    dependencies=dict(contract_raw.get("dependencies") or {}),
                    entity=str(contract_raw.get("entity", "entity")),
                    owner=str(contract_raw.get("owner", "")),
                    missing_value_policy=str(contract_raw.get("missing_value_policy", "reject")),
                    description=str(contract_raw.get("description", "")),
                )
                tenant.contract = contract
                tenant.feature_store = PointInTimeFeatureStore(
                    contract, max_age_s=contract.max_age_s
                )
            usage_raw = data["usage"]
            if not isinstance(usage_raw, dict):
                raise PersistenceCorruption("Usage snapshot is malformed")
            with tenant.usage._lock:
                tenant.usage._period = str(usage_raw["period"])
                counters = usage_raw.get("counters")
                if not isinstance(counters, dict):
                    raise PersistenceCorruption("Usage counters snapshot is malformed")
                tenant.usage._counters = {str(key): int(value) for key, value in counters.items()}
            tenant.kill_switch = bool(data["kill_switch"])
            tenant.kill_switch_reason = str(data["kill_switch_reason"])
            experiences_raw = data.get("recommendation_experiences", [])
            if not isinstance(experiences_raw, list):
                raise PersistenceCorruption("Recommendation experiences snapshot is malformed")
            validated_experiences: list[dict[str, Any]] = []
            for record in experiences_raw:
                if not isinstance(record, dict):
                    raise PersistenceCorruption("Recommendation experience snapshot is malformed")
                exp_id = record.get("experience_id")
                config = record.get("config")
                if not isinstance(exp_id, str) or not exp_id.startswith("exp_"):
                    raise PersistenceCorruption("Recommendation experience id is invalid")
                if not isinstance(config, dict):
                    raise PersistenceCorruption("Recommendation experience config is malformed")
                validated_experiences.append(dict(record))
            tenant.recommendation_experiences = validated_experiences[-50:]
            raw_index = data.get("retrieval_index")
            if raw_index is not None:
                if not isinstance(raw_index, str):
                    raise PersistenceCorruption("Retrieval index snapshot is malformed")
                try:
                    decoded = base64.b64decode(raw_index.encode("ascii"), validate=True)
                    tenant.retrieval_index = RetrievalIndexArtifact.from_bytes(decoded)
                except Exception as exc:
                    raise PersistenceCorruption("Retrieval index snapshot is malformed") from exc
                unknown = [
                    item_id
                    for item_id in tenant.retrieval_index.item_ids_list
                    if item_id not in tenant.catalog
                ]
                if unknown:
                    raise PersistenceCorruption(
                        "Retrieval index references item ids outside the tenant catalog"
                    )
            return tenant
        except PersistenceCorruption:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise PersistenceCorruption("Tenant snapshot is malformed") from exc

    def _restore_control_plane(self, payload: Mapping[str, Any]) -> None:
        """Restore the full durable control-plane snapshot after validation."""
        if payload.get("schema_version") != STATE_DB_SCHEMA_VERSION:
            raise PersistenceCorruption("State snapshot schema version mismatch")
        tenants_raw = payload.get("tenants")
        if not isinstance(tenants_raw, list):
            raise PersistenceCorruption("State snapshot tenants are malformed")
        tenants: dict[str, TenantState] = {}
        key_lookup: dict[str, tuple[str, str]] = {}
        for tenant_raw in tenants_raw:
            if not isinstance(tenant_raw, dict):
                raise PersistenceCorruption("Tenant snapshot entry is malformed")
            tenant = self._restore_tenant(tenant_raw)
            if tenant.tenant_id in tenants:
                raise PersistenceCorruption("Duplicate tenant id in state snapshot")
            tenants[tenant.tenant_id] = tenant
            for record in tenant.keys.values():
                if record.key_hash in key_lookup:
                    raise PersistenceCorruption("Duplicate API key hash in state snapshot")
                key_lookup[record.key_hash] = (tenant.tenant_id, record.key_id)
        audit_raw = payload.get("audit")
        if not isinstance(audit_raw, list) or any(not isinstance(e, dict) for e in audit_raw):
            raise PersistenceCorruption("State snapshot audit trail is malformed")
        audit_entries = [dict(entry) for entry in audit_raw]
        if audit_entries:
            requires_genesis = audit_entries[0].get("prev_hash") == _GENESIS_HASH
            chain = verify_audit_chain(audit_entries, require_genesis=requires_genesis)
            if not chain["valid"]:
                raise PersistenceCorruption(
                    "State snapshot audit chain failed verification: " + "; ".join(chain["errors"])
                )
        audit_seq = int(payload.get("audit_seq", 0))
        audit_prev_hash = str(payload.get("audit_prev_hash") or _GENESIS_HASH)
        if audit_entries and audit_seq != int(audit_entries[-1].get("id", 0)):
            raise PersistenceCorruption("State snapshot audit sequence is inconsistent")
        if audit_entries and audit_prev_hash != audit_entries[-1].get("entry_hash"):
            raise PersistenceCorruption("State snapshot audit head hash is inconsistent")
        if not audit_entries and (audit_seq != 0 or audit_prev_hash != _GENESIS_HASH):
            raise PersistenceCorruption("Empty audit trail has non-genesis metadata")
        gaps_raw = payload.get("audit_mirror_gaps", [])
        if not isinstance(gaps_raw, list):
            raise PersistenceCorruption("State snapshot audit mirror gaps are malformed")
        audit_gaps: dict[int, dict[str, Any]] = {}
        for raw_gap in gaps_raw:
            if not isinstance(raw_gap, dict):
                raise PersistenceCorruption("State snapshot audit mirror gap is malformed")
            try:
                gap_id = int(raw_gap["audit_id"])
                gap = {
                    "tenant_id": str(raw_gap["tenant_id"]),
                    "event_key": str(raw_gap["event_key"]),
                    "reason": str(raw_gap["reason"]),
                    "created_at": float(raw_gap["created_at"]),
                }
            except (KeyError, TypeError, ValueError) as exc:
                raise PersistenceCorruption("State snapshot audit mirror gap is malformed") from exc
            if gap_id in audit_gaps or not gap["tenant_id"] or not gap["event_key"]:
                raise PersistenceCorruption("State snapshot audit mirror gap is invalid")
            audit_gaps[gap_id] = gap
        with self._lock:
            self._tenants = tenants
            self._key_lookup = key_lookup
        with self._audit_lock:
            self._audit = deque(audit_entries[-20_000:], maxlen=20_000)
            self._audit_seq = audit_seq
            self._audit_prev_hash = audit_prev_hash
            self._audit_mirror_gaps = audit_gaps
        self._audit_loaded_from_snapshot = bool(audit_entries)
        self.requests_total = int(payload.get("requests_total", 0))
        self.errors_total = int(payload.get("errors_total", 0))
        self.global_kill_switch = bool(payload.get("global_kill_switch", False))
        self.global_kill_switch_reason = str(payload.get("global_kill_switch_reason", ""))
        self.started_at = float(payload.get("started_at", time.time()))

    def _init_audit_log(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(parent):
            raise ValueError(f"Audit log directory does not exist: {parent}")
        self._audit_log_path = path
        if not os.path.exists(path):
            if self._audit_loaded_from_snapshot:
                restored_entries = list(self._audit)
                with open(path, "w", encoding="utf-8") as fh:
                    for entry in restored_entries:
                        fh.write(
                            json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str)
                            + "\n"
                        )
                    fh.flush()
                    os.fsync(fh.fileno())
                self._audit_file_initialized = True
            return
        self._audit_file_initialized = True
        entries: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Existing audit log is not valid JSONL at line {line_no}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(f"Existing audit log entry at line {line_no} is not an object")
                entries.append(parsed)
        if entries:
            integrity = verify_audit_chain(entries, require_genesis=True)
            if not integrity["valid"]:
                raise ValueError(
                    "Existing audit log failed integrity verification: "
                    + "; ".join(integrity["errors"])
                )
            snapshot_entries = list(self._audit) if self._audit_loaded_from_snapshot else []
            if snapshot_entries:
                if (
                    len(entries) < len(snapshot_entries)
                    or entries[-len(snapshot_entries) :] != snapshot_entries
                ):
                    raise ValueError(
                        "Existing audit log is inconsistent with the persisted state snapshot"
                    )
                merged = list(self._audit)
                for entry in entries:
                    if not merged or int(entry.get("id", 0)) > int(merged[-1].get("id", 0)):
                        merged.append(entry)
                self._audit = deque(merged[-20_000:], maxlen=20_000)
            else:
                self._audit = deque(entries[-20_000:], maxlen=20_000)
            self._audit_seq = int(entries[-1]["id"])
            self._audit_prev_hash = str(entries[-1]["entry_hash"])
            if not snapshot_entries:
                self._audit_loaded_from_snapshot = bool(self._audit)

    # ------------------------------------------------------------------
    # Audit, alerts and usage
    # ------------------------------------------------------------------

    def _append_audit_log(self, entry: Mapping[str, Any]) -> None:
        if self._audit_log_path is None:
            return
        line = json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str) + "\n"
        try:
            with open(self._audit_log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            self._audit_file_initialized = True
        except OSError:
            self.audit_write_errors += 1

    def audit(
        self,
        *,
        actor: str,
        action: str,
        tenant_id: str | None = None,
        resource: str | None = None,
        detail: Mapping[str, Any] | str | None = None,
        ip: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Append one hash-chained audit entry and persist it when configured.

        Callers that still hold a tenant lock can pass ``persist=False``; the
        enclosing :meth:`_tenant_write_scope` flushes the snapshot after unlock.
        """
        with self._audit_commit_lock:
            with self._audit_lock:
                self._audit_seq += 1
                resolved_ip = _normalize_ip(ip) if ip is not None else _AUDIT_IP.get()
                entry: dict[str, Any] = {
                    "id": self._audit_seq,
                    "timestamp": time.time(),
                    "time": _utc_iso(),
                    "actor": actor,
                    "action": action,
                    "tenant_id": tenant_id,
                    "resource": resource,
                    "detail": dict(detail) if isinstance(detail, Mapping) else detail,
                    "ip": resolved_ip,
                    "prev_hash": self._audit_prev_hash,
                }
                entry["entry_hash"] = _canonical_audit_hash(entry)
                self._audit_prev_hash = entry["entry_hash"]
                self._audit.append(entry)
            self._append_audit_log(entry)
            outbox_row: dict[str, Any] | None = None
            outbox_status = "none"
            need_fallback = False
            if self._tenant_audit_store is not None and tenant_id is not None:
                outbox_row = {
                    "audit_id": int(entry["id"]),
                    "tenant_id": tenant_id,
                    "event_key": f"audit:{entry['id']}:{str(entry['entry_hash'])[:16]}",
                    "payload": json.dumps(
                        entry, sort_keys=True, separators=(",", ":"), default=str
                    ),
                    "created_at": time.time(),
                }
                outbox = self._tenant_audit_outbox
                if outbox is not None:
                    try:
                        outbox.enqueue([outbox_row])
                        outbox_status = "enqueued"
                    except OutboxError:
                        outbox_status = "failed"
                        need_fallback = True
                else:
                    outbox_status = "failed"
                    need_fallback = True
                if need_fallback:
                    with self._audit_lock:
                        self.tenant_audit_write_errors += 1
        if outbox_status == "enqueued":
            self._deliver_tenant_audit_outbox(tenant_id=tenant_id)
        elif need_fallback and outbox_row is not None and tenant_id is not None:
            self._fallback_tenant_audit_write(
                tenant_id=tenant_id, outbox_row=outbox_row, entry=entry
            )
        if persist:
            self._persist_snapshot()
        else:
            with self._audit_lock:
                self._persistence_pending = True
        return entry

    def _mark_tenant_data_write_success(self) -> None:
        """Clear consecutive tenant-data write errors after a successful write."""
        if self.tenant_data_write_errors:
            self.tenant_data_write_errors = 0

    def _record_pg_decision(
        self,
        tenant: TenantState,
        *,
        decision_id: str,
        user_id: str,
        decision_ts: float,
        policy: str,
        response: Mapping[str, Any],
        action: str,
        execution_status: str,
        client_request_digest: str | None = None,
    ) -> dict[str, Any] | None:
        """Write decision, hash-chained audit and outbox rows in one RLS transaction.

        The in-memory audit chain advances only after the PostgreSQL transaction commits,
        so an injected or real write failure leaves no orphan audit entry behind.
        """
        store = self._tenant_data_store
        if store is None:
            return None
        decision_record = response.get("decision_record")
        record_version = (
            str(decision_record.get("schema_version"))
            if isinstance(decision_record, Mapping) and decision_record.get("schema_version")
            else DECISION_RECORD_SCHEMA_VERSION
        )
        raw_items = response.get("items")
        items = raw_items if isinstance(raw_items, Sequence) else []
        if isinstance(items, (str, bytes)):
            items = []
        with self._audit_commit_lock:
            with self._audit_lock:
                next_seq = self._audit_seq + 1
                entry: dict[str, Any] = {
                    "id": next_seq,
                    "timestamp": time.time(),
                    "time": _utc_iso(),
                    "actor": "customer",
                    "action": action,
                    "tenant_id": tenant.tenant_id,
                    "resource": decision_id,
                    "detail": {
                        "decision_id": decision_id,
                        "user_id": user_id,
                        "execution_status": execution_status,
                        "policy": policy,
                        "decision_record_version": record_version,
                        "item_count": len(items),
                        "backend": "postgresql_rls",
                    },
                    "ip": _AUDIT_IP.get(),
                    "prev_hash": self._audit_prev_hash,
                }
                entry["entry_hash"] = _canonical_audit_hash(entry)
                audit_event_key = f"decision:{decision_id}:{str(entry['entry_hash'])[:16]}"
                decision_payload = {
                    "decision_id": decision_id,
                    "user_id": user_id,
                    "decision_ts": float(decision_ts),
                    "policy": policy,
                    "execution_status": execution_status,
                    "client_request_digest": client_request_digest,
                    "decision_record": decision_record,
                    "response": dict(response),
                }
                outbox_payload = {
                    "decision_id": decision_id,
                    "user_id": user_id,
                    "tenant_id": tenant.tenant_id,
                    "policy": policy,
                    "execution_status": execution_status,
                    "decision_record_version": record_version,
                    "audit_id": next_seq,
                    "audit_event_key": audit_event_key,
                }
            try:
                result = store.record_decision(
                    tenant.tenant_id,
                    decision_payload,
                    audit={"event_key": audit_event_key, "payload": entry},
                    outbox={
                        "event_key": f"decision:{decision_id}",
                        "event_type": "decision.recorded",
                        "payload": outbox_payload,
                    },
                )
            except PersistenceError as exc:
                self.tenant_data_write_errors += 1
                message = str(exc)
                if "conflict" in message.lower():
                    raise StateError(f"Decision conflict: {message}", 409) from exc
                raise StateError(f"Tenant decision persistence failed: {message}", 503) from exc
            except Exception as exc:
                self.tenant_data_write_errors += 1
                raise StateError(f"Tenant decision persistence failed: {exc}", 503) from exc
            self._mark_tenant_data_write_success()
            with self._audit_lock:
                self._audit_seq = next_seq
                self._audit_prev_hash = str(entry["entry_hash"])
                self._audit.append(entry)
                self._persistence_pending = True
            self._append_audit_log(entry)
        return result

    def _persist_rank_decision(
        self,
        tenant: TenantState,
        *,
        request_id: str,
        user_id: str,
        decision_ts: float,
        policy: str,
        response: Mapping[str, Any],
        execution_status: str,
        client_digest: str,
    ) -> None:
        self._record_pg_decision(
            tenant,
            decision_id=request_id,
            user_id=user_id,
            decision_ts=decision_ts,
            policy=policy,
            response=response,
            action="rank.serve",
            execution_status=execution_status,
            client_request_digest=client_digest,
        )

    def _record_pg_outcomes(self, tenant_id: str, outcomes: Sequence[Mapping[str, Any]]) -> None:
        """Write linked outcomes plus outbox rows atomically through the RLS store."""
        store = self._tenant_data_store
        if store is None or not outcomes:
            return
        wrote_outcome = False
        for raw in outcomes:
            decision_id = raw.get("decision_id")
            if decision_id is None or not str(decision_id).strip():
                continue
            outcome_id = str(raw["outcome_id"])
            item_id = raw.get("item_id")
            if isinstance(item_id, bool) or not isinstance(item_id, (int, np.integer)):
                raise StateError(f"Outcome {outcome_id!r} requires an integer item_id", 422)
            user_id = raw.get("user_id")
            if user_id is None or not str(user_id).strip():
                raise StateError(f"Outcome {outcome_id!r} requires a user_id", 422)
            outbox_payload = {
                "outcome_id": outcome_id,
                "decision_id": str(decision_id),
                "tenant_id": tenant_id,
                "item_id": int(item_id),
                "outcome_type": str(raw["outcome_type"]),
                "value": float(raw.get("value", 0.0)),
            }
            outcome_payload = {
                "outcome_id": outcome_id,
                "decision_id": str(decision_id),
                "item_id": int(item_id),
                "user_id": str(user_id),
                "outcome_type": str(raw["outcome_type"]),
                "event_ts": float(raw["event_ts"]),
                "value": float(raw.get("value", 0.0)),
                "payload": {
                    "metadata": dict(raw.get("metadata") or {}),
                    "request_id": raw.get("request_id"),
                    "session_id": raw.get("session_id"),
                },
            }
            try:
                if store.get_decision(tenant_id, str(decision_id)) is None:
                    # Unlinked interaction events remain in the event log only when they
                    # reference no decision persisted by this serving tier.
                    continue
                store.record_outcome(
                    tenant_id,
                    outcome_payload,
                    outbox={
                        "event_key": f"outcome:{outcome_id}",
                        "event_type": "outcome.recorded",
                        "payload": outbox_payload,
                    },
                )
                wrote_outcome = True
            except PersistenceError as exc:
                self.tenant_data_write_errors += 1
                message = str(exc)
                if "conflict" in message.lower():
                    raise StateError(f"Outcome conflict: {message}", 409) from exc
                raise StateError(f"Tenant outcome persistence failed: {message}", 503) from exc
        if wrote_outcome:
            self._mark_tenant_data_write_success()

    def _record_pg_catalog(
        self, tenant_id: str, items: Sequence[tuple[int, Mapping[str, Any]]]
    ) -> None:
        """Upsert catalog payloads into the forced-RLS tenant catalog table."""
        store = self._tenant_data_store
        if store is None or not items:
            return
        try:
            store.put_catalog_items(tenant_id, items)
        except PersistenceError as exc:
            self.tenant_data_write_errors += 1
            raise StateError(f"Tenant catalog persistence failed: {exc}", 503) from exc
        except Exception as exc:
            self.tenant_data_write_errors += 1
            raise StateError(f"Tenant catalog persistence failed: {exc}", 503) from exc
        self._mark_tenant_data_write_success()

    def _record_pg_features(
        self,
        tenant_id: str,
        prepared: Sequence[tuple[str, float, Mapping[str, Any], float | None, float | None]],
        *,
        contract_hash: str | None,
    ) -> None:
        """Append point-in-time feature rows into the forced-RLS tenant feature table."""
        store = self._tenant_data_store
        if store is None or not prepared:
            return
        records: list[dict[str, Any]] = []
        for entity_id, event_ts, features, _ingested_at, available_at in prepared:
            for feature_name, feature_value in features.items():
                records.append(
                    {
                        "entity_id": entity_id,
                        "feature_name": feature_name,
                        "value": float(feature_value),
                        "event_ts": event_ts,
                        "available_at": available_at if available_at is not None else event_ts,
                        "contract_hash": contract_hash,
                    }
                )
        if not records:
            return
        try:
            store.append_features(tenant_id, records)
        except PersistenceError as exc:
            self.tenant_data_write_errors += 1
            raise StateError(f"Tenant feature persistence failed: {exc}", 503) from exc
        except Exception as exc:
            self.tenant_data_write_errors += 1
            raise StateError(f"Tenant feature persistence failed: {exc}", 503) from exc
        self._mark_tenant_data_write_success()

    @staticmethod
    def _pg_interaction_record(interaction: Mapping[str, Any]) -> dict[str, Any]:
        """Map a normalized in-memory interaction to the tenant interaction-event row."""
        event_ts = float(interaction["event_ts"])
        raw_available = interaction.get("available_at")
        available_at = event_ts if raw_available is None else float(raw_available)
        metadata = interaction.get("metadata")
        return {
            "event_id": str(interaction["event_id"]),
            "user_id": str(interaction["user_id"]),
            "item_id": int(interaction.get("item_id") or 0),
            "event_type": str(interaction["event_type"]),
            "event_ts": event_ts,
            "available_at": available_at,
            "payload": {
                "value": float(interaction.get("value", 0.0)),
                "session_id": interaction.get("session_id"),
                "request_id": interaction.get("request_id"),
                "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
            },
        }

    def _record_pg_ingestion(
        self,
        tenant_id: str,
        interactions: Sequence[Mapping[str, Any]],
        outcomes: Sequence[Mapping[str, Any]],
    ) -> None:
        """Mirror interaction events, linked outcomes and outbox in one PG transaction."""
        store = self._tenant_data_store
        if store is None:
            return
        event_records = [self._pg_interaction_record(item) for item in interactions]
        if not event_records and not outcomes:
            return
        append_events = getattr(store, "append_events", None)
        transaction_factory = getattr(store, "transaction", None)
        try:
            tx_context = (
                transaction_factory(tenant_id)
                if transaction_factory is not None
                else contextlib.nullcontext()
            )
            with tx_context:
                if event_records and append_events is not None:
                    append_events(tenant_id, event_records)
                if outcomes:
                    self._record_pg_outcomes(tenant_id, outcomes)
        except StateError:
            raise
        except PersistenceError as exc:
            self.tenant_data_write_errors += 1
            message = str(exc)
            if "conflict" in message.lower():
                raise StateError(f"Event persistence conflict: {message}", 409) from exc
            raise StateError(f"Tenant event persistence failed: {message}", 503) from exc
        except Exception as exc:
            self.tenant_data_write_errors += 1
            raise StateError(f"Tenant event persistence failed: {exc}", 503) from exc
        self._mark_tenant_data_write_success()

    def _record_audit_mirror_gap(
        self, *, tenant_id: str, outbox_row: Mapping[str, Any], reason: str
    ) -> None:
        """Persist a durable fail-closed marker for an audit omitted from the mirror."""
        audit_id = int(outbox_row["audit_id"])
        with self._audit_lock:
            self._audit_mirror_gaps[audit_id] = {
                "tenant_id": tenant_id,
                "event_key": str(outbox_row["event_key"]),
                "reason": reason[:500],
                "created_at": time.time(),
            }

    def _fallback_tenant_audit_write(
        self,
        *,
        tenant_id: str,
        outbox_row: Mapping[str, Any],
        entry: Mapping[str, Any],
    ) -> None:
        """Direct mirror write used only when ordering cannot be violated.

        A direct write is refused when the tenant has dead-lettered or pending
        outbox rows, an older unpersisted gap, or a newer direct write. A refused
        or failed fallback records a durable gap marker so reads stay failed
        closed across restarts.
        """
        audit_id = int(outbox_row["audit_id"])
        store = self._tenant_audit_store
        outbox = self._tenant_audit_outbox
        with self._tenant_audit_outbox_lock:
            blocked_reason: str | None = None
            with self._audit_lock:
                if any(gap["tenant_id"] == tenant_id for gap in self._audit_mirror_gaps.values()):
                    blocked_reason = "older unpersisted tenant audit entry"
                elif audit_id < self._direct_mirror_last_id.get(tenant_id, 0):
                    blocked_reason = "newer direct mirror entry already written"
            if blocked_reason is None and outbox is not None:
                try:
                    if outbox.dead_tenants(tenant_id=tenant_id):
                        blocked_reason = "dead-lettered outbox row blocks ordering"
                    elif outbox.pending(tenant_id=tenant_id):
                        blocked_reason = "pending outbox rows block ordering"
                except OutboxError as exc:
                    blocked_reason = f"outbox state unreadable: {exc}"
            if blocked_reason is not None:
                self._record_audit_mirror_gap(
                    tenant_id=tenant_id, outbox_row=outbox_row, reason=blocked_reason
                )
                return
            try:
                if store is None:
                    raise OutboxError("tenant audit store is not configured")
                store.put(tenant_id, str(outbox_row["event_key"]), entry)
            except Exception:
                self._record_audit_mirror_gap(
                    tenant_id=tenant_id,
                    outbox_row=outbox_row,
                    reason="direct mirror fallback failed",
                )
                return
            with self._audit_lock:
                self._direct_mirror_last_id[tenant_id] = max(
                    self._direct_mirror_last_id.get(tenant_id, 0), audit_id
                )

    @instrumented("causalstream.audit.outbox.deliver")
    def _deliver_tenant_audit_outbox(self, *, tenant_id: str | None = None) -> dict[str, int]:
        """Deliver due outbox rows in audit-id order with idempotent mirror upserts."""
        store = self._tenant_audit_store
        outbox = self._tenant_audit_outbox
        result = {"delivered": 0, "retried": 0, "dead_lettered": 0, "deferred": 0}
        if store is None or outbox is None:
            return result
        with self._tenant_audit_outbox_lock:
            rows = outbox.pending(tenant_id=tenant_id)
            # A dead-lettered row blocks newer rows for the same tenant so the
            # mirror never receives a later audit before an older unresolved
            # one. Explicit dead-letter replay clears the block and drains in
            # audit-id order.
            blocked: set[str] = outbox.dead_tenants(tenant_id=tenant_id)
            now = time.time()
            for row in rows:
                tenant = str(row["tenant_id"])
                if tenant in blocked:
                    continue
                if float(row["next_attempt_at"]) > now:
                    blocked.add(tenant)
                    result["deferred"] += 1
                    continue
                try:
                    payload = json.loads(row["payload"])
                    if not isinstance(payload, dict):
                        raise ValueError("outbox payload is not an object")
                    store.put(tenant, str(row["event_key"]), payload)
                except Exception as exc:
                    attempts = int(row["attempts"]) + 1
                    error = f"{type(exc).__name__}: {exc}"[:500]
                    with self._audit_lock:
                        self.tenant_audit_write_errors += 1
                        self.tenant_audit_delivery_retries += 1
                    if attempts >= self.audit_outbox_max_attempts:
                        outbox.mark_dead(int(row["seq"]), error=error, attempts=attempts)
                        result["dead_lettered"] += 1
                    else:
                        backoff = self.audit_outbox_base_backoff_s * float(
                            2 ** min(attempts - 1, 10)
                        )
                        outbox.mark_retry(
                            int(row["seq"]),
                            error=error,
                            attempts=attempts,
                            next_attempt_at=now + backoff,
                        )
                        result["retried"] += 1
                    blocked.add(tenant)
                    continue
                outbox.mark_delivered([int(row["seq"])], now=now)
                result["delivered"] += 1
        if result["delivered"]:
            add_counter("causalstream.audit.outbox.delivered", result["delivered"])
            with contextlib.suppress(OutboxError):
                outbox.prune_delivered(
                    keep_last=self.audit_outbox_retention_rows,
                    max_age_s=self.audit_outbox_retention_s,
                )
        if result["retried"]:
            add_counter("causalstream.audit.outbox.retried", result["retried"])
        if result["dead_lettered"]:
            add_counter("causalstream.audit.outbox.dead_lettered", result["dead_lettered"])
        return result

    def audit_outbox_status(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        """Return non-sensitive status for the tenant audit mirror outbox."""
        outbox = self._tenant_audit_outbox
        with self._audit_lock:
            unpersisted = sum(
                1
                for gap in self._audit_mirror_gaps.values()
                if tenant_id is None or gap["tenant_id"] == tenant_id
            )
            write_errors = self.tenant_audit_write_errors
            retries = self.tenant_audit_delivery_retries
        if outbox is None:
            return {
                "enabled": False,
                "backend": None,
                "durable": False,
                "path": None,
                "pending": 0,
                "delivered": 0,
                "dead": 0,
                "total": 0,
                "unpersisted": unpersisted,
                "write_errors": write_errors,
                "delivery_retries": retries,
                "tenant_filter": tenant_id,
            }
        counts = outbox.counts(tenant_id=tenant_id)
        return {
            "enabled": True,
            "backend": "sqlite_outbox",
            "durable": outbox.durable,
            "path": outbox.path if outbox.durable else None,
            "pending": counts["pending"],
            "delivered": counts["delivered"],
            "dead": counts["dead"],
            "total": counts["total"],
            "unpersisted": unpersisted,
            "write_errors": write_errors,
            "delivery_retries": retries,
            "tenant_filter": tenant_id,
        }

    def retry_audit_outbox(
        self, *, tenant_id: str | None = None, include_dead: bool = False
    ) -> dict[str, Any]:
        """Retry due/pending mirror deliveries and optionally replay dead letters."""
        if self._tenant_audit_store is None or self._tenant_audit_outbox is None:
            raise StateError("tenant audit outbox is not configured", 409)
        with self._tenant_audit_outbox_lock:
            replayed = 0
            if include_dead:
                replayed = self._tenant_audit_outbox.replay_dead(tenant_id=tenant_id)
            self._tenant_audit_outbox.make_due(tenant_id=tenant_id)
        result: dict[str, Any] = dict(self._deliver_tenant_audit_outbox(tenant_id=tenant_id))
        result["replayed_dead"] = replayed
        result["outbox"] = self.audit_outbox_status(tenant_id=tenant_id)
        return result

    def audit_outbox_dead_letters(
        self, *, tenant_id: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        """Return dead-lettered tenant audit outbox rows without payload bodies."""
        outbox = self._tenant_audit_outbox
        if outbox is None:
            return {"enabled": False, "count": 0, "entries": []}
        rows = outbox.dead_letters(tenant_id=tenant_id, limit=limit)
        return {
            "enabled": True,
            "count": len(rows),
            "entries": [
                {
                    "seq": row["seq"],
                    "audit_id": row["audit_id"],
                    "tenant_id": row["tenant_id"],
                    "event_key": row["event_key"],
                    "attempts": row["attempts"],
                    "last_error": row["last_error"],
                    "created_at": row["created_at"],
                }
                for row in rows
            ],
        }

    def audit_integrity(self) -> dict[str, Any]:
        """Verify the configured JSONL audit file, SQLite snapshot or in-memory chain."""
        self._deliver_tenant_audit_outbox()
        outbox_status = self.audit_outbox_status()
        with self._audit_lock:
            path = self._audit_log_path
            write_errors = self.audit_write_errors
            tenant_write_errors = self.tenant_audit_write_errors
            tenant_audit_ok = not outbox_status["enabled"] or (
                int(outbox_status["pending"]) == 0
                and int(outbox_status["dead"]) == 0
                and int(outbox_status["unpersisted"]) == 0
            )
            tenant_audit_ok = tenant_audit_ok and self.tenant_data_write_errors == 0
            tenant_extra = {
                "tenant_audit_rls_enabled": self._tenant_audit_store is not None,
                "tenant_audit_rls_backend": (
                    "postgresql_rls" if self._tenant_audit_store is not None else None
                ),
                "tenant_audit_write_errors": tenant_write_errors,
                "tenant_audit_outbox_enabled": outbox_status["enabled"],
                "tenant_audit_outbox_durable": outbox_status["durable"],
                "tenant_audit_outbox_pending": outbox_status["pending"],
                "tenant_audit_outbox_dead": outbox_status["dead"],
                "tenant_audit_outbox_delivered": outbox_status["delivered"],
                "tenant_audit_outbox_retries": outbox_status["delivery_retries"],
                "tenant_audit_unpersisted": outbox_status["unpersisted"],
                "tenant_audit_ok": tenant_audit_ok,
            }
            persistence_extra = {
                "state_db": self.persistence_enabled,
                "state_db_revision": (
                    self._persistence_revision if self.persistence_enabled else None
                ),
                "persistence_write_errors": self.persistence_write_errors,
                **tenant_extra,
            }
            if path is not None and not os.path.exists(path) and self._audit_file_initialized:
                result = verify_audit_chain(list(self._audit), require_genesis=False)
                errors = ["configured audit log file is missing"] + list(result["errors"])
                return {
                    "valid": False,
                    "source": "jsonl_file_missing",
                    "persisted": True,
                    "path": path,
                    "checked": 0,
                    "errors": errors[:10],
                    "write_errors": write_errors,
                    "entries_in_memory": len(self._audit),
                    **persistence_extra,
                }
            if path is not None and os.path.exists(path):
                entries: list[dict[str, Any]] = []
                parse_errors: list[str] = []
                try:
                    with open(path, encoding="utf-8") as fh:
                        for line_no, line in enumerate(fh, start=1):
                            if not line.strip():
                                continue
                            try:
                                parsed = json.loads(line)
                            except json.JSONDecodeError:
                                parse_errors.append(f"line {line_no}: invalid JSON")
                                continue
                            if isinstance(parsed, dict):
                                entries.append(parsed)
                            else:
                                parse_errors.append(f"line {line_no}: not an object")
                except OSError as exc:
                    parse_errors.append(f"read error: {exc.__class__.__name__}")
                result = verify_audit_chain(entries, require_genesis=True)
                errors = parse_errors + list(result["errors"])
                valid = (
                    not errors
                    and write_errors == 0
                    and self.persistence_write_errors == 0
                    and tenant_audit_ok
                )
                return {
                    "valid": valid,
                    "source": "jsonl_file",
                    "persisted": True,
                    "path": path,
                    "checked": result["checked"],
                    "errors": errors[:10],
                    "write_errors": write_errors,
                    "entries_in_memory": len(self._audit),
                    **persistence_extra,
                }
            result = verify_audit_chain(list(self._audit), require_genesis=False)
            valid = bool(
                result["valid"]
                and write_errors == 0
                and self.persistence_write_errors == 0
                and tenant_audit_ok
            )
            if not self.persistence_enabled:
                source = "memory"
            elif self._persistence_backend == "postgresql":
                source = "postgres_state"
            else:
                source = "sqlite_state"
            return {
                "valid": valid,
                **{k: v for k, v in result.items() if k != "valid"},
                "source": source,
                "persisted": self.persistence_enabled,
                "path": self._state_db_path if self.persistence_enabled else None,
                "write_errors": write_errors,
                "entries_in_memory": len(self._audit),
                **persistence_extra,
            }

    def audit_entries(
        self, *, tenant_id: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Return the newest audit entries, optionally filtered by tenant."""
        if self._tenant_audit_store is not None and tenant_id is not None:
            self._deliver_tenant_audit_outbox(tenant_id=tenant_id)
            mirror_status = self.audit_outbox_status(tenant_id=tenant_id)
            if (
                int(mirror_status["pending"]) > 0
                or int(mirror_status["dead"]) > 0
                or int(mirror_status["unpersisted"]) > 0
            ):
                raise StateError(
                    "Tenant-scoped audit read unavailable: mirror outbox has "
                    f"{mirror_status['pending']} pending, {mirror_status['dead']} dead-lettered "
                    f"and {mirror_status['unpersisted']} unpersisted entries",
                    503,
                )
            store_limit = min(max(1, int(limit)), 1000)
            try:
                if hasattr(self._tenant_audit_store, "list_recent"):
                    rows = self._tenant_audit_store.list_recent(tenant_id, limit=store_limit)
                else:
                    rows = self._tenant_audit_store.list(tenant_id, limit=store_limit)
            except Exception as exc:
                raise StateError(f"Tenant-scoped audit read failed: {exc}", 503) from exc
            payloads: list[dict[str, Any]] = []
            for row in rows:
                payload = row.get("payload") if isinstance(row, Mapping) else None
                if not isinstance(payload, Mapping):
                    raise StateError("Tenant-scoped audit row is malformed", 503)
                if payload.get("tenant_id") == tenant_id:
                    payloads.append(dict(payload))
            return payloads[-max(1, int(limit)) :]
        with self._audit_lock:
            entries = list(self._audit)
        if tenant_id is not None:
            entries = [e for e in entries if e.get("tenant_id") == tenant_id]
        return entries[-max(1, int(limit)) :]

    def export_audit(
        self, *, fmt: str = "json", tenant_id: str | None = None, limit: int = 1000
    ) -> tuple[str, str]:
        """Export audit entries as JSON or CSV with its media type."""
        entries = self.audit_entries(tenant_id=tenant_id, limit=limit)
        if fmt == "json":
            return json.dumps(entries, indent=2), "application/json"
        if fmt == "csv":
            buf = io.StringIO()
            fields = [
                "id",
                "time",
                "actor",
                "action",
                "tenant_id",
                "resource",
                "detail",
                "ip",
            ]
            writer = csv.DictWriter(buf, fieldnames=fields)
            writer.writeheader()
            for entry in entries:
                row = {k: entry.get(k) for k in fields}
                if isinstance(row["detail"], (dict, list)):
                    row["detail"] = json.dumps(row["detail"], sort_keys=True)
                row = {key: neutralize_csv_cell(value) for key, value in row.items()}
                writer.writerow(row)
            return buf.getvalue(), "text/csv"
        raise StateError("format must be 'json' or 'csv'", 400)

    def _alert(
        self,
        tenant_id: str | None,
        code: str,
        severity: str,
        message: str,
        value: Any = None,
        threshold: Any = None,
    ) -> dict[str, Any]:
        alert = {
            "id": uuid.uuid4().hex[:12],
            "timestamp": time.time(),
            "time": _utc_iso(),
            "tenant_id": tenant_id,
            "code": code,
            "severity": severity,
            "message": message,
            "value": value,
            "threshold": threshold,
        }
        self.global_alerts.append(alert)
        if tenant_id and tenant_id in self._tenants:
            self._tenants[tenant_id].alerts.append(alert)
        return alert

    # ------------------------------------------------------------------
    # Tenant + API key lifecycle
    # ------------------------------------------------------------------

    def create_tenant(
        self,
        tenant_id: str,
        *,
        name: str | None = None,
        api_key: str | None = None,
        scopes: Sequence[str] | None = None,
        region: str = "us-east-1",
        qps_limit: float | None = None,
        monthly_event_quota: int | None = None,
        storage_mb: int | None = None,
        actor: str = "system",
    ) -> tuple[TenantState, str]:
        """Create a tenant, index its first admin key and return the raw secret once."""
        if not TENANT_ID_PATTERN.match(tenant_id):
            raise StateError("tenant_id must be 2-40 lowercase letters, digits, '_' or '-'", 422)
        if qps_limit is not None and (not np.isfinite(qps_limit) or qps_limit <= 0):
            raise StateError("qps_limit must be positive", 422)
        if monthly_event_quota is not None and monthly_event_quota < 0:
            raise StateError("monthly_event_quota must be non-negative", 422)
        if storage_mb is not None and storage_mb < 0:
            raise StateError("storage_mb must be non-negative", 422)
        with self._lock:
            if tenant_id in self._tenants:
                raise TenantExists(f"Tenant {tenant_id!r} already exists")
            tenant = TenantState(
                tenant_id=tenant_id,
                name=name or tenant_id,
                region=region,
                qps_limit=qps_limit if qps_limit is not None else self.default_qps_limit,
                monthly_event_quota=(
                    monthly_event_quota
                    if monthly_event_quota is not None
                    else self.default_monthly_event_quota
                ),
                storage_mb=storage_mb if storage_mb is not None else self.default_storage_mb,
            )
            key_scopes = self._normalize_scopes(scopes, default_all=True)
            secret = api_key if api_key is not None else generate_api_key()
            if len(secret) < 8:
                raise StateError("API keys must contain at least 8 characters", 422)
            record = self._new_key_record(tenant_id, "default", secret, key_scopes)
            tenant.keys[record.key_id] = record
            self._key_lookup[record.key_hash] = (tenant_id, record.key_id)
            self._tenants[tenant_id] = tenant
        self.audit(
            actor=actor,
            action="tenant.create",
            tenant_id=tenant_id,
            resource=f"tenant:{tenant_id}",
            detail={"region": region, "scopes": list(key_scopes), "key_id": record.key_id},
        )
        return tenant, secret

    @staticmethod
    def _normalize_scopes(
        scopes: Sequence[str] | None, *, default_all: bool = False
    ) -> tuple[str, ...]:
        if scopes is None:
            return ALL_SCOPES if default_all else ("read",)
        out: list[str] = []
        for scope in scopes:
            if scope not in ALL_SCOPES:
                raise StateError(f"Unknown scope {scope!r}; allowed={list(ALL_SCOPES)}", 422)
            if scope not in out:
                out.append(scope)
        if not out:
            raise StateError("At least one scope is required", 422)
        return tuple(out)

    @staticmethod
    def _new_key_record(
        tenant_id: str, name: str, secret: str, scopes: tuple[str, ...]
    ) -> ApiKeyRecord:
        return ApiKeyRecord(
            key_id=f"key_{secrets.token_hex(6)}",
            tenant_id=tenant_id,
            name=name,
            prefix=secret[:12],
            last4=secret[-4:],
            key_hash=hash_api_key(secret),
            scopes=scopes,
            created_at=time.time(),
        )

    def _bootstrap_tenant_exists(self, tenant_id: str, api_key: str) -> bool:
        """Return True when env bootstrap targets an existing tenant with the same key."""
        with self._lock:
            tenant = self._tenants.get(tenant_id)
        if tenant is None:
            return False
        key_hash = hash_api_key(api_key)
        with tenant.lock:
            matched = any(
                record.revoked_at is None and hmac.compare_digest(record.key_hash, key_hash)
                for record in tenant.keys.values()
            )
        if matched:
            return True
        raise TenantExists(f"Tenant {tenant_id!r} exists with different bootstrap credentials")

    def get_tenant(self, tenant_id: str) -> TenantState:
        """Return a tenant by id or raise TenantNotFound."""
        with self._lock:
            tenant = self._tenants.get(tenant_id)
        if tenant is None:
            raise TenantNotFound(f"Tenant {tenant_id!r} not found")
        return tenant

    def list_tenants(self) -> list[TenantState]:
        """Return all tenants ordered by tenant id."""
        with self._lock:
            return [self._tenants[k] for k in sorted(self._tenants)]

    def authenticate_customer(self, api_key: str) -> tuple[TenantState, ApiKeyRecord] | None:
        """Resolve an unrevoked API key hash to its tenant and key record."""
        if not api_key:
            return None
        key_hash = hash_api_key(api_key)
        with self._lock:
            ref = self._key_lookup.get(key_hash)
            if ref is None:
                return None
            tenant = self._tenants.get(ref[0])
            if tenant is None:
                return None
            record = tenant.keys.get(ref[1])
        if record is None or record.revoked_at is not None:
            return None
        if not hmac.compare_digest(record.key_hash, key_hash):
            return None
        if tenant.status != "active":
            return None
        return tenant, record

    @staticmethod
    def has_scope(record: ApiKeyRecord, scope: str) -> bool:
        """Return whether an API key grants a scope (admin grants all scopes)."""
        return "admin" in record.scopes or scope in record.scopes

    def create_key(
        self,
        tenant_id: str,
        *,
        name: str,
        scopes: Sequence[str] | None = None,
        actor: str = "tenant",
    ) -> tuple[ApiKeyRecord, str]:
        """Create a scoped tenant API key and return its record and one-time secret."""
        if not name or len(name) > 80:
            raise StateError("Key name must be 1-80 characters", 422)
        scopes_tuple = self._normalize_scopes(scopes, default_all=False)
        tenant = self.get_tenant(tenant_id)
        secret = generate_api_key()
        with self._lock, tenant.lock:
            record = self._new_key_record(tenant_id, name, secret, scopes_tuple)
            tenant.keys[record.key_id] = record
            self._key_lookup[record.key_hash] = (tenant_id, record.key_id)
        self.audit(
            actor=actor,
            action="key.create",
            tenant_id=tenant_id,
            resource=f"key:{record.key_id}",
            detail={"name": name, "scopes": list(scopes_tuple)},
        )
        return record, secret

    def revoke_key(self, tenant_id: str, key_id: str, *, actor: str = "tenant") -> ApiKeyRecord:
        """Mark an API key revoked and record the action in audit."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            record = tenant.keys.get(key_id)
            if record is None:
                raise ResourceNotFound(f"Key {key_id!r} not found")
            if record.revoked_at is not None:
                return record
            if "admin" in record.scopes and tenant.has_active_admin_key():
                admins = [
                    k for k in tenant.keys.values() if k.revoked_at is None and "admin" in k.scopes
                ]
                if len(admins) <= 1:
                    raise StateError("Cannot revoke the last active admin key", 409)
            updated = ApiKeyRecord(**{**record.__dict__, "revoked_at": time.time()})
            tenant.keys[key_id] = updated
        self.audit(
            actor=actor,
            action="key.revoke",
            tenant_id=tenant_id,
            resource=f"key:{key_id}",
        )
        return updated

    def list_keys(self, tenant_id: str) -> list[ApiKeyRecord]:
        """List all API key records for a tenant, including revoked keys."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            return sorted(tenant.keys.values(), key=lambda k: k.created_at)

    # ------------------------------------------------------------------
    # Feature contracts and ingestion
    # ------------------------------------------------------------------

    def _build_online_store(self, tenant_id: str) -> tuple[OnlineCache | None, bool]:
        """Build the tenant-scoped online cache and report whether it was unavailable."""
        if self.online_store_factory is None:
            return None, False
        try:
            try:
                return self.online_store_factory(tenant_id), False
            except TypeError:
                # Backward compatibility for legacy zero-argument factories.
                return self.online_store_factory(), False
        except OnlineStoreUnavailable:
            return None, True

    def set_feature_contract(self, tenant_id: str, contract: FeatureContract) -> dict[str, Any]:
        """Bind an immutable feature contract version for a tenant."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            existing = tenant.contract
            if existing is not None:
                existing.assert_parity(contract)
                return {
                    "contract_hash": existing.contract_hash,
                    "contract_version": existing.version,
                    "changed": False,
                }
            if tenant.feature_store.stats()["records"] > 0:
                raise StateError(
                    "Cannot attach a contract to a legacy store that already contains records",
                    409,
                )
            tenant.contract = contract
            tenant.last_gate = None
            online, unavailable = self._build_online_store(tenant_id)
            tenant.online_store_degraded = unavailable
            tenant.feature_store = PointInTimeFeatureStore(
                contract, online_store=online, max_age_s=contract.max_age_s
            )
        self.audit(
            actor="tenant",
            action="feature_contract.bind",
            tenant_id=tenant_id,
            resource=f"contract:{contract.short_hash}",
            detail={"version": contract.version, "schema": contract.schema},
        )
        return {
            "contract_hash": contract.contract_hash,
            "contract_version": contract.version,
            "changed": True,
        }

    @instrumented("causalstream.data.write_features")
    def write_features(self, tenant_id: str, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Validate and atomically write a batch of point-in-time feature events."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            if tenant.contract is None:
                raise StateError("Bind a feature contract before writing features", 409)
            store = tenant.feature_store
            contract = tenant.contract
            # Validate the full batch first so a bad event never leaves a partial write.
            prepared: list[tuple[str, float, Mapping[str, Any], float | None, float | None]] = []
            for event in events:
                entity_id = event["entity_id"]
                if not entity_id:
                    raise ValueError("entity_id must not be empty")
                event_ts = float(event["event_ts"])
                if not np.isfinite(event_ts):
                    raise ValueError("event_ts must be finite")
                raw_ingested = event.get("ingested_at")
                raw_available = event.get("available_at")
                ingested_at = None if raw_ingested is None else float(raw_ingested)
                available_at = None if raw_available is None else float(raw_available)
                for ts_value in (ingested_at, available_at):
                    if ts_value is not None and not np.isfinite(ts_value):
                        raise ValueError("ingested_at and available_at must be finite")
                if (
                    ingested_at is not None
                    and available_at is not None
                    and available_at < ingested_at - 1e-9
                ):
                    raise ValueError("available_at must be on or after ingested_at")
                contract.validate_features(event["features"])
                prepared.append(
                    (
                        str(entity_id),
                        event_ts,
                        event["features"],
                        ingested_at,
                        available_at,
                    )
                )
            self._record_pg_features(tenant_id, prepared, contract_hash=contract.contract_hash)
            if self.durable_feature_history is not None:
                durable_records: list[dict[str, Any]] = []
                for entity_id, event_ts, features, _ingested_at, available_at in prepared:
                    for feature_name, feature_value in features.items():
                        durable_records.append(
                            {
                                "entity_id": entity_id,
                                "feature_name": feature_name,
                                "value": feature_value,
                                "event_ts": event_ts,
                                "available_at": (
                                    available_at if available_at is not None else event_ts
                                ),
                                "schema_version": 1,
                            }
                        )
                try:
                    self.durable_feature_history.append_features(tenant_id, durable_records)
                except IngestionError as exc:
                    raise StateError(f"Durable feature history write failed: {exc}", 503) from exc
            for entity_id, event_ts, features, ingested_at, available_at in prepared:
                store.write(
                    entity_id,
                    event_ts,
                    features,
                    ingested_at=ingested_at,
                    available_at=available_at,
                )
            if prepared:
                newest = max(ts for _, ts, *_ in prepared)
                tenant.feature_watermark = (
                    newest
                    if tenant.feature_watermark is None
                    else max(tenant.feature_watermark, newest)
                )
            tenant.usage.increment("feature_writes", len(events))
            for _ in events:
                self.stream.emit(
                    cell_id=int(hashlib.sha256(tenant_id.encode()).hexdigest()[:12], 16),
                    signal=float(len(events)),
                    uplift=0.0,
                )
        return {
            "written": len(events),
            "contract_hash": contract.contract_hash,
            "stats": store.stats(),
        }

    def query_feature(
        self,
        tenant_id: str,
        *,
        entity_id: str,
        as_of_ts: float,
        knowledge_ts: float | None = None,
        mode: str = "serving",
    ) -> dict[str, Any]:
        """Query features for one entity in bitemporal training or serving mode."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            if tenant.contract is None:
                raise StateError("Bind a feature contract before querying features", 409)
            if mode == "serving":
                return tenant.feature_store.read_serving(
                    entity_id, as_of_ts, knowledge_ts=knowledge_ts
                ).as_dict()
            if mode == "as_of":
                return tenant.feature_store.read_training(
                    entity_id, as_of_ts, knowledge_ts=knowledge_ts
                ).as_dict()
        raise StateError("mode must be 'serving' or 'as_of'", 422)

    def features_snapshot(self, tenant_id: str) -> dict[str, Any]:
        """Return the feature contract, PIT statistics, watermark lag and leakage audit."""
        tenant = self.get_tenant(tenant_id)
        return self._features_snapshot_locked(tenant)

    def _features_snapshot_locked(self, tenant: TenantState) -> dict[str, Any]:
        """Build a feature snapshot without re-entering the registry lock."""
        tenant_id = tenant.tenant_id
        with tenant.lock:
            contract = tenant.contract
            stats = tenant.feature_store.stats()
            audit = tenant.feature_store.leakage_audit()
            watermark_ts = tenant.feature_watermark
            watermark_lag_s = (
                None if watermark_ts is None else round(max(0.0, time.time() - watermark_ts), 3)
            )
            watermark_max_age_s = contract.max_age_s if contract is not None else None
            watermark_lag_exceeded = bool(
                watermark_lag_s is not None
                and watermark_max_age_s is not None
                and watermark_lag_s > watermark_max_age_s
            )
            return {
                "tenant_id": tenant_id,
                "contract": (
                    None
                    if contract is None
                    else {
                        "name": contract.name,
                        "version": contract.version,
                        "schema": contract.schema,
                        "transform_spec": contract.transform_spec,
                        "dependencies": contract.dependencies,
                        "max_age_s": contract.max_age_s,
                        "entity": contract.entity,
                        "owner": contract.owner or None,
                        "description": contract.description or None,
                        "missing_value_policy": contract.missing_value_policy,
                        "contract_hash": contract.contract_hash,
                        "short_hash": contract.short_hash,
                    }
                ),
                "registry": None if contract is None else contract.definition(),
                "freshness": tenant.feature_store.diagnostics(),
                "stats": stats,
                "leakage_audit": audit,
                "online_store_degraded": (
                    tenant.online_store_degraded or tenant.feature_store.online_store_degraded
                ),
                "watermark": _utc_iso(watermark_ts) if watermark_ts is not None else None,
                "watermark_event_ts": watermark_ts,
                "watermark_lag_s": watermark_lag_s,
                "watermark_lag_exceeded": watermark_lag_exceeded,
                "watermark_max_age_s": watermark_max_age_s,
            }

    # ------------------------------------------------------------------
    # Catalog and policies
    # ------------------------------------------------------------------

    def register_catalog_items(
        self, tenant_id: str, items: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Create or update catalog items with validation and bounded upsert size."""
        tenant = self.get_tenant(tenant_id)
        if not items:
            raise StateError("At least one catalog item is required", 422)
        with tenant.lock:
            existing_dim = (
                len(next(iter(tenant.catalog.values())).embedding) if tenant.catalog else None
            )
            parsed: list[CatalogItem] = []
            for raw in items:
                item_id = int(raw["item_id"])
                if item_id < 0:
                    raise StateError("item_id must be non-negative", 422)
                emb = [float(v) for v in raw["embedding"]]
                if not emb or len(emb) > 512 or not all(np.isfinite(v) for v in emb):
                    raise StateError("embedding must contain 1-512 finite values", 422)
                if existing_dim is not None and len(emb) != existing_dim:
                    raise StateError(
                        f"All catalog embeddings must have dimension {existing_dim}", 422
                    )
                existing_dim = len(emb)
                feats_raw = raw.get("features")
                feats: tuple[float, ...] | None = None
                if feats_raw is not None:
                    feats = tuple(float(v) for v in feats_raw)
                    if len(feats) > 128 or not all(np.isfinite(v) for v in feats):
                        raise StateError("features must contain at most 128 finite values", 422)
                uplift = float(raw.get("uplift", 0.0))
                popularity = float(raw.get("popularity", 0.0))
                if not np.isfinite(uplift) or not np.isfinite(popularity) or popularity < 0.0:
                    raise StateError(
                        "uplift must be finite and popularity finite/non-negative", 422
                    )
                metadata = dict(raw.get("metadata") or {})
                parsed.append(
                    CatalogItem(
                        item_id=item_id,
                        embedding=tuple(emb),
                        features=feats,
                        uplift=uplift,
                        popularity=popularity,
                        metadata=metadata,
                    )
                )
            self._record_pg_catalog(tenant_id, [(item.item_id, item.as_dict()) for item in parsed])
            created = 0
            updated = 0
            for item in parsed:
                if item.item_id in tenant.catalog:
                    updated += 1
                else:
                    created += 1
                tenant.catalog[item.item_id] = item
            # Arm ids are positional, so clear warm bandit state when the catalog shape changes.
            tenant.bandits.clear()
            tenant.last_gate = None
            tenant.catalog_revision += 1
            total = len(tenant.catalog)
        self.audit(
            actor="tenant",
            action="catalog.upsert",
            tenant_id=tenant_id,
            detail={"created": created, "updated": updated, "total": total},
        )
        return {"created": created, "updated": updated, "total": total}

    def list_catalog_items(self, tenant_id: str, limit: int = 100) -> dict[str, Any]:
        """List catalog items sorted by item id."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            ordered = [tenant.catalog[k] for k in sorted(tenant.catalog)]
        return {
            "total": len(ordered),
            "items": [item.as_dict() for item in ordered[: max(1, int(limit))]],
        }

    def _default_serving_model(self, embedding_dim: int) -> NumPyServingRankerModel:
        """Return a cached verified serving artifact for the default model config."""
        cached = self._serving_model_cache.get(embedding_dim)
        if cached is not None:
            return cached
        artifact = export_numpy_serving_ranker(embedding_dim=embedding_dim, model_version="0.2.0")
        cached = NumPyServingRankerModel.from_artifact(
            artifact, expected_model_version="0.2.0", expected_embedding_dim=embedding_dim
        )
        self._serving_model_cache[embedding_dim] = cached
        return cached

    def _verify_serving_artifact(
        self,
        version: PolicyVersion,
        embedding_dim: int | None,
        *,
        status_code: int = 422,
    ) -> NumPyServingRankerModel:
        """Load and verify the serving artifact bound to a policy version."""
        if not version.artifact_digest:
            raise StateError(
                f"Policy version {version.version_id!r} has no serving artifact digest",
                status_code,
            )
        if not self.model_artifact_dir:
            raise StateError(
                "CAUSALSTREAM_MODEL_ARTIFACT_DIR is not configured for artifact verification",
                status_code,
            )
        hex_digest = version.artifact_digest.split(":", 1)[-1]
        path = Path(self.model_artifact_dir) / f"{hex_digest}.csmodel"
        if not path.is_file():
            raise StateError(
                f"Serving artifact for policy version {version.version_id!r} is missing",
                status_code,
            )
        try:
            artifact = load_artifact(
                path,
                expected_model_version=version.model_version,
                expected_artifact_digest=hex_digest,
                expected_model_family="numpy_serving_reranker",
                expected_embedding_dim=embedding_dim,
                required_runtime="numpy",
            )
            return NumPyServingRankerModel.from_artifact(
                artifact,
                expected_model_version=version.model_version,
                expected_embedding_dim=embedding_dim,
            )
        except ModelArtifactError as exc:
            raise StateError(
                f"Serving artifact verification failed for {version.version_id!r}: {exc}",
                status_code,
            ) from exc

    def _serving_model_for_version(
        self, embedding_dim: int, version: PolicyVersion | None
    ) -> NumPyServingRankerModel:
        """Use the exact verified approved artifact when an artifact store is configured."""
        if version is not None and self.model_artifact_dir:
            return self._verify_serving_artifact(version, embedding_dim, status_code=503)
        return self._default_serving_model(embedding_dim)

    @staticmethod
    def _target_serving_role(tenant: TenantState) -> str:
        """Return the rollout role whose artifact the target policy serves."""
        return "candidate" if tenant.rollout.candidate_policy else "baseline"

    def _role_artifact_binding(
        self, tenant: TenantState, role: str, *, verify: bool
    ) -> tuple[str, str | None]:
        """Return the model version and artifact digest for one rollout role.

        With an artifact directory configured and a role version present, this loads and
        verifies that exact artifact (fail-closed 503) when ``verify`` is true; otherwise
        it returns the version's declared metadata. Without an artifact directory it
        returns the built-in verified NumPy serving artifact metadata.
        """
        embedding_dim = (
            len(next(iter(tenant.catalog.values())).embedding) if tenant.catalog else None
        )
        version = self._current_role_policy_version(tenant, role)
        if version is not None and self.model_artifact_dir:
            if verify:
                model = self._verify_serving_artifact(version, embedding_dim, status_code=503)
                return model.artifact.model_version, model.artifact.artifact_digest
            digest = version.artifact_digest
            if digest and ":" in digest:
                digest = digest.split(":", 1)[1]
            return version.model_version, digest
        if embedding_dim is None:
            return "0.2.0", None
        model = self._default_serving_model(embedding_dim)
        return model.artifact.model_version, model.artifact.artifact_digest

    @staticmethod
    def _current_policy_version(
        tenant: TenantState, policy_name: str | None
    ) -> PolicyVersion | None:
        """Return the current immutable version for a policy name, if one is registered."""
        if not policy_name:
            return None
        version_id = tenant.policy_version_ids.get(policy_name)
        if version_id is None:
            return None
        for version in reversed(tenant.policy_versions):
            if version.version_id == version_id:
                return version
        return None

    @staticmethod
    def _current_role_policy_version(tenant: TenantState, role: str) -> PolicyVersion | None:
        """Return the version currently bound to a rollout role (baseline/candidate)."""
        version_id = tenant.role_policy_version_ids.get(role)
        if version_id is not None:
            for version in reversed(tenant.policy_versions):
                if version.version_id == version_id:
                    return version
        policy_name = (
            tenant.rollout.baseline_policy
            if role == "baseline"
            else tenant.rollout.candidate_policy
        )
        return PlatformState._current_policy_version(tenant, policy_name)

    def _policy_versions_snapshot(self, tenant: TenantState) -> dict[str, dict[str, Any] | None]:
        """Return current baseline and candidate policy version records."""
        baseline = self._current_role_policy_version(tenant, "baseline")
        candidate = self._current_role_policy_version(tenant, "candidate")
        return {
            "baseline": baseline.as_dict() if baseline is not None else None,
            "candidate": candidate.as_dict() if candidate is not None else None,
        }

    def _policy_approval_status(self, tenant: TenantState) -> dict[str, Any]:
        """Summarize approval state for the current baseline and candidate versions."""
        baseline = self._current_role_policy_version(tenant, "baseline")
        candidate = self._current_role_policy_version(tenant, "candidate")
        return {
            "required": self.require_policy_approval,
            "baseline_version_id": baseline.version_id if baseline is not None else None,
            "candidate_version_id": candidate.version_id if candidate is not None else None,
            "baseline_status": baseline.status if baseline is not None else "missing",
            "candidate_status": candidate.status if candidate is not None else "missing",
            "baseline_approved": baseline is not None and baseline.status == "approved",
            "candidate_approved": candidate is not None and candidate.status == "approved",
        }

    def register_policy(
        self,
        tenant_id: str,
        *,
        name: str,
        role: str,
        uplift_lambda: float,
        mmr_diversity: float,
        top_k_retrieve: int,
        artifact_digest: str | None = None,
        model_version: str | None = None,
        notes: str = "",
        actor: str = "tenant",
    ) -> dict[str, Any]:
        """Register a baseline or candidate policy as a new immutable version."""
        if role not in {"baseline", "candidate"}:
            raise StateError("role must be 'baseline' or 'candidate'", 422)
        if not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$", name):
            raise StateError("policy name must be 1-40 letters, digits, '_' or '-'", 422)
        if not 0.0 <= uplift_lambda <= 1.0:
            raise StateError("uplift_lambda must be in [0, 1]", 422)
        if not 0.0 <= mmr_diversity <= 1.0:
            raise StateError("mmr_diversity must be in [0, 1]", 422)
        if not 10 <= top_k_retrieve <= 500:
            raise StateError("top_k_retrieve must be in [10, 500]", 422)
        normalized_artifact = _normalize_artifact_digest(artifact_digest)
        resolved_model_version = "0.2.0" if model_version is None else str(model_version).strip()
        if not resolved_model_version or len(resolved_model_version) > 64:
            raise ValueError("model_version must be 1-64 characters")
        notes_clean = "" if notes is None else str(notes).strip()
        if len(notes_clean) > 500:
            raise ValueError("notes must be at most 500 characters")
        actor_clean = actor.strip() if isinstance(actor, str) and actor.strip() else "tenant"
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            if role == "candidate" and name == tenant.rollout.baseline_policy:
                raise StateError("Candidate policy must have a different name from baseline", 422)
            if role == "baseline" and tenant.rollout.stage != RolloutStage.SHADOW:
                raise StateError("Baseline policy is locked after rollout starts", 409)
            if role == "candidate" and tenant.rollout.stage not in {
                RolloutStage.SHADOW,
                RolloutStage.ROLLED_BACK,
            }:
                raise StateError("Candidate policy is locked during canary/prod", 409)
            if role == "baseline" and name == tenant.rollout.candidate_policy:
                raise StateError("Baseline policy must have a different name from candidate", 422)
            cfg = PolicyConfig(
                name=name,
                uplift_lambda=float(uplift_lambda),
                mmr_diversity=float(mmr_diversity),
                top_k_retrieve=int(top_k_retrieve),
            )
            config = cfg.as_dict()
            config_digest = _canonical_sha256(config)
            version_number = 1 + max(
                (v.version_number for v in tenant.policy_versions if v.policy_name == name),
                default=0,
            )
            version_digest = _canonical_sha256(
                {
                    "policy_name": name,
                    "role": role,
                    "version_number": version_number,
                    "config_digest": config_digest,
                    "artifact_digest": normalized_artifact,
                    "model_version": resolved_model_version,
                }
            )
            version = PolicyVersion(
                version_id=f"pv_{uuid.uuid4().hex[:12]}",
                policy_name=name,
                role=role,
                version_number=version_number,
                config=config,
                config_digest=config_digest,
                artifact_digest=normalized_artifact,
                model_version=resolved_model_version,
                notes=notes_clean,
                created_at=time.time(),
                created_by=actor_clean,
                status="pending",
                version_digest=version_digest,
            )
            tenant.policy_versions.append(version)
            tenant.policy_version_ids[name] = version.version_id
            tenant.role_policy_version_ids[role] = version.version_id
            if role == "baseline":
                old_baseline = tenant.rollout.baseline_policy
                if old_baseline != name and old_baseline in tenant.policies:
                    tenant.policies.pop(old_baseline, None)
                tenant.policies[name] = cfg
                tenant.rollout.baseline_policy = name
                tenant.last_gate = None
                tenant.drift.reset()
                tenant.traffic_counts = {"baseline": 0, "candidate": 0}
            else:
                old_candidate = tenant.rollout.candidate_policy
                if old_candidate and old_candidate != name and old_candidate in tenant.policies:
                    tenant.policies.pop(old_candidate, None)
                tenant.policies[name] = cfg
                tenant.rollout.candidate_policy = name
                tenant.rollout.reset_to_shadow(
                    reason=f"Candidate {name} registered", actor=actor_clean
                )
                tenant.last_gate = None
                tenant.drift.reset()
                tenant.traffic_counts = {"baseline": 0, "candidate": 0}
            policies = [p.as_dict() for p in tenant.policies.values()]
            versions = [v.as_dict() for v in tenant.policy_versions]
        self.audit(
            actor=actor_clean,
            action="policy.register",
            tenant_id=tenant_id,
            resource=f"policy:{name}",
            detail={
                "role": role,
                "uplift_lambda": uplift_lambda,
                "mmr_diversity": mmr_diversity,
                "version_id": version.version_id,
                "version_digest": version.version_digest,
                "config_digest": version.config_digest,
                "artifact_digest": version.artifact_digest,
                "model_version": version.model_version,
            },
        )
        return {
            "policy": cfg.as_dict(),
            "policies": policies,
            "rollout": self.rollout_snapshot(tenant_id),
            "version": version.as_dict(),
            "versions": versions,
        }

    def list_policy_versions(self, tenant_id: str, limit: int = 200) -> dict[str, Any]:
        """List immutable policy versions, newest first, with current role bindings."""
        tenant = self.get_tenant(tenant_id)
        cap = max(1, min(int(limit), 1000))
        with tenant.lock:
            all_versions = list(tenant.policy_versions)
            current = self._policy_versions_snapshot(tenant)
        recent = list(reversed(all_versions[-cap:]))
        return {
            "tenant_id": tenant_id,
            "approval_required": self.require_policy_approval,
            "versions": [version.as_dict() for version in recent],
            "total": len(all_versions),
            "current": current,
        }

    def approve_policy_version(
        self,
        tenant_id: str,
        *,
        version_id: str,
        decision: Literal["approve", "reject"],
        actor: str = "tenant",
        note: str | None = None,
    ) -> dict[str, Any]:
        """Approve or reject one pending immutable policy version."""
        if decision not in {"approve", "reject"}:
            raise StateError("decision must be 'approve' or 'reject'", 422)
        if note is not None and len(str(note).strip()) > 500:
            raise StateError("note must be at most 500 characters", 422)
        actor_clean = actor.strip() if isinstance(actor, str) and actor.strip() else "tenant"
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            index = next(
                (
                    i
                    for i, version in enumerate(tenant.policy_versions)
                    if version.version_id == version_id
                ),
                None,
            )
            if index is None:
                raise ResourceNotFound(f"policy version {version_id!r} not found")
            current_version = tenant.policy_versions[index]
            if current_version.status != "pending":
                raise StateError(
                    f"policy version {version_id!r} is already {current_version.status}", 409
                )
            if (
                decision == "approve"
                and self.require_separation_of_duties
                and current_version.created_by.strip() == actor_clean
            ):
                raise StateError(
                    "Separation of duties: the policy registrant cannot approve the same version",
                    409,
                )
            if decision == "approve" and self.model_artifact_dir:
                dim = len(next(iter(tenant.catalog.values())).embedding) if tenant.catalog else None
                self._verify_serving_artifact(current_version, dim, status_code=422)
            updated = replace(
                current_version,
                status="approved" if decision == "approve" else "rejected",
                approved_at=time.time(),
                approved_by=actor_clean,
                approval_note=None if note is None else str(note).strip() or None,
            )
            tenant.policy_versions[index] = updated
            active_version = self._current_policy_version(tenant, updated.policy_name)
        self.audit(
            actor=actor_clean,
            action="policy.approve" if decision == "approve" else "policy.reject",
            tenant_id=tenant_id,
            resource=f"policy_version:{version_id}",
            detail={
                "policy_name": updated.policy_name,
                "role": updated.role,
                "version_id": updated.version_id,
                "version_digest": updated.version_digest,
                "artifact_digest": updated.artifact_digest,
                "decision": decision,
                "note": updated.approval_note,
            },
        )
        return {
            "version": updated.as_dict(),
            "current": active_version.as_dict() if active_version is not None else None,
            "approval_required": self.require_policy_approval,
            "rollout": self.rollout_snapshot(tenant_id),
        }

    def rankers_snapshot(self, tenant_id: str) -> dict[str, Any]:
        """Return the policy catalog, version history and current rollout snapshot."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            versions = [v.as_dict() for v in tenant.policy_versions[-200:]]
            current_versions = self._policy_versions_snapshot(tenant)
            return {
                "tenant_id": tenant_id,
                "policies": [p.as_dict() for p in tenant.policies.values()],
                "baseline_policy": tenant.rollout.baseline_policy,
                "candidate_policy": tenant.rollout.candidate_policy,
                "rollout": tenant.rollout.snapshot(),
                "catalog_size": len(tenant.catalog),
                "embedding_dim": (
                    len(next(iter(tenant.catalog.values())).embedding) if tenant.catalog else None
                ),
                "last_ope": tenant.ope_reports[-1] if tenant.ope_reports else None,
                "approval_required": self.require_policy_approval,
                "policy_versions": versions,
                "current_policy_versions": current_versions,
            }

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------

    @staticmethod
    def _derive_user_embedding(user_id: str, context: Mapping[str, float], dim: int) -> np.ndarray:
        payload = json.dumps(
            {
                "user_id": str(user_id),
                "context": {k: float(v) for k, v in sorted(context.items())},
                "dim": dim,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        seed = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        vec = rng.normal(0.0, 1.0, size=dim)
        norm = float(np.linalg.norm(vec))
        return vec / max(1e-12, norm)

    @staticmethod
    def _fallback_items(tenant: TenantState, k: int) -> list[dict[str, Any]]:
        ordered = sorted(tenant.catalog.values(), key=lambda it: (-it.popularity, it.item_id))[:k]
        return [
            {
                "item_id": item.item_id,
                "score": 0.0,
                "retrieval_score": 0.0,
                "ctr_pred": 0.0,
                "uplift_score": 0.0,
                "propensity": 1.0,
                "position": pos,
                "source": "fallback",
            }
            for pos, item in enumerate(ordered)
        ]

    def _fallback_response(
        self,
        *,
        tenant: TenantState,
        request_id: str,
        k: int,
        status: str,
        reason: str,
        latency_ms: float,
        variant: str = "baseline",
        logging_policy: str = "fallback",
        user_id: str | None = None,
        context_features: Mapping[str, float] | None = None,
        experience_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        items = self._fallback_items(tenant, k)
        tenant.usage.increment("fallback_serves", 1)
        tenant.traffic_counts[variant] = tenant.traffic_counts.get(variant, 0) + 1
        contract_hash = tenant.contract.short_hash if tenant.contract else None
        eligible = sorted(tenant.catalog)
        logging_policy_id = f"fallback:{logging_policy}"
        if items:
            external_ids = [it["item_id"] for it in items]
            zeros = [0.0] * len(external_ids)
            with contextlib.suppress(ValueError):
                tenant.logger.log_decision(
                    request_id,
                    tenant.tenant_id,
                    [0.0],
                    SlateDecision(
                        slate=external_ids,
                        propensities=[1.0] * len(external_ids),
                        scores=[0.0] * len(external_ids),
                        policy=logging_policy,
                    ),
                    metadata={
                        "variant": variant,
                        "policy_name": logging_policy,
                        "logging_policy": logging_policy,
                        "logging_policy_version": 1,
                        "logging_policy_id": logging_policy_id,
                        "policy_config_hash": None,
                        "serving_model": "fallback_popularity",
                        "model_version": "fallback_popularity_v1",
                        "feature_contract_hash": contract_hash,
                        "eligible_candidates": eligible,
                        "predicted_rewards": zeros,
                        "logged_predicted_rewards": list(zeros),
                        "target_predicted_rewards": list(zeros),
                        "target_action_match": list(zeros),
                        "baseline_predicted_rewards": list(zeros),
                        "baseline_logged_predicted_rewards": list(zeros),
                        "baseline_target_predicted_rewards": list(zeros),
                        "baseline_action_match": list(zeros),
                        "serving_artifact_digest": None,
                        "arm_positions": [],
                        "bandit_key": None,
                        "fallback": True,
                    },
                )
        fallback_now = time.time()
        resp: dict[str, Any] = {
            "request_id": request_id,
            "tenant_id": tenant.tenant_id,
            "user_id": user_id,
            "k": k,
            "variant": variant,
            "served_policy": logging_policy,
            "logging_policy": logging_policy,
            "logging_policy_id": logging_policy_id,
            "exploration_policy": "greedy",
            "serving_model": "fallback_popularity",
            "model_version": "fallback_popularity_v1",
            "feature_contract_hash": contract_hash,
            "joint_propensity": 1.0 if items else 0.0,
            "items": items,
            "source_contributions": [
                {
                    "source": "fallback",
                    "candidates": len(items),
                    "selected": len(items),
                    "share": 1.0 if items else 0.0,
                }
            ]
            if items
            else [],
            "retrieval_pool_size": len(items),
            "retrieval_index_version": "fallback_popularity",
            "constraints_applied": ["fallback_popularity"],
            "status": status,
            "degraded": True,
            "degraded_reason": reason,
            "latency_ms": round(latency_ms, 4),
            "rollout_stage": tenant.rollout.stage.value,
            "timestamp": fallback_now,
            "as_of_ts": fallback_now,
        }
        resp["decision_record"] = build_recommendation_decision_record(
            tenant_id=tenant.tenant_id,
            project_id=tenant.tenant_id,
            response=resp,
            experience_config=dict(experience_config or {"serving_policy": logging_policy}),
            feature_contract={
                "feature_contract_hash": (
                    tenant.contract.contract_hash if tenant.contract is not None else None
                ),
                "feature_contract_version": (
                    tenant.contract.version if tenant.contract is not None else None
                ),
            },
            produced_at=fallback_now,
            execution_status="fallback",
            context_features=dict(context_features or {}),
            propensities=(
                [float(item.get("propensity", 0.0)) for item in items] if items else None
            ),
        )
        return resp

    @instrumented("causalstream.ranking.rank")
    def rank(self, tenant: TenantState, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run tenant-guarded retrieval, reranking, OPE logging and timeout fallback."""
        t0 = time.perf_counter()
        claimed = payload.get("tenant_id")
        if claimed is not None and claimed != tenant.tenant_id:
            raise ScopeDenied("tenant_id does not match the authenticated API key")
        if not tenant.allow_request():
            raise RateLimited("Tenant QPS limit exceeded", tenant.retry_after())

        now = time.time()
        request_id = str(payload.get("request_id") or f"req_{uuid.uuid4().hex}")
        user_id = str(payload["user_id"])
        context = {str(k): float(v) for k, v in dict(payload.get("context_features") or {}).items()}
        k = int(payload.get("k", 10))
        if k <= 0 or k > 100:
            raise StateError("k must be in [1, 100]", 422)
        exploration_policy = str(payload.get("exploration_policy", "greedy"))
        if exploration_policy not in EXPLORATION_POLICIES:
            raise StateError(
                f"exploration_policy must be one of {sorted(EXPLORATION_POLICIES)}", 422
            )
        raw_timeout = payload.get("timeout_ms")
        timeout_budget = float(self.rank_timeout_ms if raw_timeout is None else float(raw_timeout))
        if not np.isfinite(timeout_budget) or timeout_budget <= 0.0:
            raise StateError("timeout_ms must be finite and positive", 422)

        explicit_request_id = bool(payload.get("request_id"))
        client_digest = self._rank_client_digest(
            payload,
            request_id=request_id,
            user_id=user_id,
            context=context,
            k=k,
            exploration_policy=exploration_policy,
            timeout_budget=timeout_budget,
        )
        if explicit_request_id:
            cached = tenant.rank_replay_cache.get(request_id)
            if cached is not None:
                if cached["client_request_digest"] != client_digest:
                    raise StateError(
                        "request_id conflicts with a previously recorded decision", 409
                    )
                return copy.deepcopy(cached["response"])
            if self._tenant_data_store is not None:
                try:
                    pg_existing = self._tenant_data_store.get_decision(tenant.tenant_id, request_id)
                except PersistenceError as exc:
                    raise StateError(f"Tenant decision read failed: {exc}", 503) from exc
                if pg_existing is not None:
                    stored_digest = pg_existing.get("client_request_digest")
                    if stored_digest != client_digest:
                        raise StateError(
                            "request_id conflicts with a previously recorded decision", 409
                        )
                    stored_response = pg_existing.get("response")
                    if isinstance(stored_response, dict):
                        self._remember_rank_replay(
                            tenant, request_id, client_digest, stored_response
                        )
                        return copy.deepcopy(stored_response)
            if self.durable_outcomes is not None:
                try:
                    existing_decision = self.durable_outcomes.get_decision(
                        tenant.tenant_id, request_id
                    )
                except IngestionError as exc:
                    raise StateError(f"Durable decision log read failed: {exc}", 503) from exc
                if existing_decision is not None:
                    stored_digest = (existing_decision.get("metadata") or {}).get(
                        "client_request_digest"
                    )
                    if stored_digest != client_digest:
                        raise StateError(
                            "request_id conflicts with a previously recorded decision", 409
                        )
                    stored_response = existing_decision.get("response")
                    if isinstance(stored_response, dict):
                        self._remember_rank_replay(
                            tenant, request_id, client_digest, stored_response
                        )
                        return copy.deepcopy(stored_response)

        tenant.usage.increment("rank_requests", 1)
        tenant.activity_requests.append(now)
        self.requests_total += 1

        with self._tenant_write_scope(tenant):
            stage = tenant.rollout.stage
            chosen_policy_name = tenant.rollout.choose_variant(f"{tenant.tenant_id}:{user_id}")
            variant = (
                "candidate"
                if tenant.rollout.candidate_policy is not None
                and chosen_policy_name == tenant.rollout.candidate_policy
                and chosen_policy_name != tenant.rollout.baseline_policy
                else "baseline"
            )

            if self.global_kill_switch or tenant.kill_switch:
                if self.global_kill_switch:
                    detail = self.global_kill_switch_reason or "no reason recorded"
                    reason = f"global kill switch engaged: {detail}"
                else:
                    detail = tenant.kill_switch_reason or "no reason recorded"
                    reason = f"tenant kill switch engaged: {detail}"
                resp = self._fallback_response(
                    tenant=tenant,
                    request_id=request_id,
                    k=k,
                    status="kill_switch_fallback",
                    reason=reason,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    user_id=user_id,
                    context_features=context,
                    experience_config={
                        "serving_policy": chosen_policy_name,
                        "logging_policy": exploration_policy,
                        "variant": variant,
                    },
                )
                self._persist_rank_decision(
                    tenant,
                    request_id=request_id,
                    user_id=user_id,
                    decision_ts=float(resp.get("timestamp") or resp.get("as_of_ts") or now),
                    policy=exploration_policy,
                    response=resp,
                    execution_status="fallback",
                    client_digest=client_digest,
                )
                self._finish_rank_metrics(tenant, resp["latency_ms"], t0)
                return resp

            if not tenant.catalog:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                empty_now = time.time()
                resp = {
                    "request_id": request_id,
                    "tenant_id": tenant.tenant_id,
                    "user_id": user_id,
                    "k": k,
                    "variant": "baseline",
                    "served_policy": tenant.rollout.baseline_policy,
                    "logging_policy": exploration_policy,
                    "logging_policy_id": None,
                    "exploration_policy": exploration_policy,
                    "serving_model": "none",
                    "model_version": "0.2.0",
                    "feature_contract_hash": (
                        tenant.contract.short_hash if tenant.contract else None
                    ),
                    "joint_propensity": 0.0,
                    "items": [],
                    "source_contributions": [],
                    "retrieval_pool_size": 0,
                    "retrieval_index_version": None,
                    "constraints_applied": ["empty_catalog"],
                    "status": "empty_catalog",
                    "degraded": True,
                    "degraded_reason": "catalog is empty; register items before ranking",
                    "latency_ms": round(latency_ms, 4),
                    "rollout_stage": stage.value,
                    "timestamp": empty_now,
                    "as_of_ts": empty_now,
                }
                resp["decision_record"] = build_recommendation_decision_record(
                    tenant_id=tenant.tenant_id,
                    project_id=tenant.tenant_id,
                    response=resp,
                    experience_config={
                        "serving_policy": tenant.rollout.baseline_policy,
                        "logging_policy": exploration_policy,
                        "variant": "baseline",
                    },
                    feature_contract={
                        "feature_contract_hash": (
                            tenant.contract.contract_hash if tenant.contract is not None else None
                        ),
                        "feature_contract_version": (
                            tenant.contract.version if tenant.contract is not None else None
                        ),
                    },
                    produced_at=empty_now,
                    execution_status="fallback",
                    context_features=context,
                )
                self._persist_rank_decision(
                    tenant,
                    request_id=request_id,
                    user_id=user_id,
                    decision_ts=float(resp.get("as_of_ts") or empty_now),
                    policy=exploration_policy,
                    response=resp,
                    execution_status="fallback",
                    client_digest=client_digest,
                )
                self._finish_rank_metrics(tenant, latency_ms, t0)
                return resp

            policy = tenant.policy(chosen_policy_name)
            catalog = [tenant.catalog[item_id] for item_id in sorted(tenant.catalog)]
            embs = np.asarray([item.embedding for item in catalog], dtype=np.float64)
            uplifts = np.asarray([item.uplift for item in catalog], dtype=np.float64)
            pops = np.asarray([item.popularity for item in catalog], dtype=np.float64)
            external_ids = [item.item_id for item in catalog]
            dim = embs.shape[1]

            raw_embedding = payload.get("user_embedding")
            embedding_source = "request" if raw_embedding is not None else "hashed_fallback"
            if raw_embedding is not None:
                u_emb = np.asarray(raw_embedding, dtype=np.float64).reshape(-1)
                if u_emb.shape[0] != dim:
                    raise StateError(f"user_embedding must have dimension {dim}", 422)
                if not np.all(np.isfinite(u_emb)):
                    raise StateError("user_embedding must contain finite values", 422)
            else:
                u_emb = self._derive_user_embedding(user_id, context, dim)

            exclude_raw = payload.get("exclude_item_ids") or []
            ext_to_pos = {item_id: pos for pos, item_id in enumerate(external_ids)}
            exclude_positions = [
                ext_to_pos[int(item_id)] for item_id in exclude_raw if int(item_id) in ext_to_pos
            ]
            retriever = TwoTowerRetriever(
                embs, item_ids=list(range(len(catalog))), item_popularity=pops
            )
            requested_top_k = payload.get("top_k_retrieve")
            top_k = int(requested_top_k if requested_top_k is not None else policy.top_k_retrieve)
            top_k = max(k, min(500, top_k))
            stage1 = retriever.retrieve(u_emb, k=top_k, exclude_item_ids=exclude_positions)
            if not stage1:
                resp = self._fallback_response(
                    tenant=tenant,
                    request_id=request_id,
                    k=k,
                    status="no_candidates",
                    reason="all catalog items were excluded or retrieval returned no candidates",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    variant=variant,
                    user_id=user_id,
                    context_features=context,
                    experience_config={
                        "serving_policy": chosen_policy_name,
                        "logging_policy": exploration_policy,
                        "variant": variant,
                    },
                )
                self._persist_rank_decision(
                    tenant,
                    request_id=request_id,
                    user_id=user_id,
                    decision_ts=float(resp.get("timestamp") or resp.get("as_of_ts") or now),
                    policy=exploration_policy,
                    response=resp,
                    execution_status="fallback",
                    client_digest=client_digest,
                )
                self._finish_rank_metrics(tenant, resp["latency_ms"], t0)
                return resp

            source_by_pos = {r.item_id: r.source for r in stage1}
            candidate_positions = [r.item_id for r in stage1]
            served_version = self._current_role_policy_version(
                tenant, "candidate" if variant == "candidate" else "baseline"
            )
            serving_model = self._serving_model_for_version(dim, served_version)
            serving_model_version = serving_model.artifact.model_version
            serving_artifact_digest = serving_model.artifact.artifact_digest
            all_ranked = serving_model.rank_candidates(
                embs,
                u_emb,
                candidate_positions,
                uplifts,
                top_n_final=len(candidate_positions),
                uplift_lambda=policy.uplift_lambda,
                mmr_diversity=policy.mmr_diversity,
            )
            ranked_by_pos = {r.item_id: r for r in all_ranked}

            def _rank_for_policy(cfg: PolicyConfig) -> tuple[list[Any], dict[int, Any]]:
                if (
                    cfg.uplift_lambda == policy.uplift_lambda
                    and cfg.mmr_diversity == policy.mmr_diversity
                ):
                    return all_ranked, ranked_by_pos
                ranked = serving_model.rank_candidates(
                    embs,
                    u_emb,
                    candidate_positions,
                    uplifts,
                    top_n_final=len(candidate_positions),
                    uplift_lambda=cfg.uplift_lambda,
                    mmr_diversity=cfg.mmr_diversity,
                )
                return ranked, {r.item_id: r for r in ranked}

            baseline_cfg = tenant.policy(tenant.rollout.baseline_policy)
            target_cfg = (
                tenant.policy(tenant.rollout.candidate_policy)
                if tenant.rollout.candidate_policy
                else baseline_cfg
            )
            target_ranked, target_by_pos = _rank_for_policy(target_cfg)
            baseline_ranked, baseline_by_pos = _rank_for_policy(baseline_cfg)
            target_top = {r.item_id for r in target_ranked[:k]}
            baseline_top = {r.item_id for r in baseline_ranked[:k]}
            target_top_items = target_ranked[:k]
            baseline_top_items = baseline_ranked[:k]
            target_slate_items = [external_ids[r.item_id] for r in target_top_items]
            baseline_slate_items = [external_ids[r.item_id] for r in baseline_top_items]
            target_direct = round(
                float(np.mean([r.ctr_pred for r in target_top_items])) if target_top_items else 0.0,
                6,
            )
            baseline_direct = round(
                float(np.mean([r.ctr_pred for r in baseline_top_items]))
                if baseline_top_items
                else 0.0,
                6,
            )

            context_vec: list[float]
            user_features = payload.get("user_features")
            if user_features is not None:
                context_vec = [float(v) for v in user_features]
                if (
                    not context_vec
                    or len(context_vec) > 128
                    or not np.all(np.isfinite(context_vec))
                ):
                    raise StateError("user_features must contain 1-128 finite values", 422)
            else:
                context_vec = [float(v) for v in u_emb]

            chosen_positions: list[int]
            propensities: list[float]
            bandit_key: str | None = None
            arm_positions_meta: list[int] = []
            effective_p_min = min(0.02, 1.0 / max(1, len(catalog)))
            if exploration_policy == "greedy":
                chosen_positions = [r.item_id for r in all_ranked[:k]]
                propensities = [1.0] * len(chosen_positions)
            else:
                bandit_key = f"{exploration_policy}:{len(context_vec)}"
                bandit = tenant.bandits.get(bandit_key)
                expected_arms = list(range(len(catalog)))
                if (
                    bandit is None
                    or bandit.arm_ids != expected_arms
                    or bandit.context_dim != len(context_vec)
                ):
                    cls = LinUCB if exploration_policy == "linucb" else ThompsonSampling
                    bandit = cls(expected_arms, len(context_vec), p_min=effective_p_min, seed=42)
                    tenant.bandits[bandit_key] = bandit
                decision = bandit.select_slate(context_vec, k=k, available_arms=candidate_positions)
                chosen_positions = [int(p) for p in decision.slate]
                propensities = [float(p) for p in decision.propensities]
                arm_positions_meta = chosen_positions

            items: list[dict[str, Any]] = []
            target_preds: list[float] = []
            target_directs: list[float] = []
            baseline_preds: list[float] = []
            baseline_directs: list[float] = []
            target_matches: list[float] = []
            baseline_matches: list[float] = []
            for pos, (arm_pos, prop) in enumerate(zip(chosen_positions, propensities, strict=True)):
                ranked_item = ranked_by_pos[arm_pos]
                target_item = target_by_pos.get(arm_pos)
                baseline_item = baseline_by_pos.get(arm_pos)
                target_preds.append(
                    round(
                        max(0.0, min(1.0, float(target_item.ctr_pred if target_item else 0.0))), 6
                    )
                )
                baseline_preds.append(
                    round(
                        max(0.0, min(1.0, float(baseline_item.ctr_pred if baseline_item else 0.0))),
                        6,
                    )
                )
                target_directs.append(target_direct)
                baseline_directs.append(baseline_direct)
                target_matches.append(1.0 if arm_pos in target_top else 0.0)
                baseline_matches.append(1.0 if arm_pos in baseline_top else 0.0)
                item_source = source_by_pos.get(arm_pos, "retrieval")
                items.append(
                    {
                        "item_id": external_ids[arm_pos],
                        "score": round(float(ranked_item.combined_score), 6),
                        "retrieval_score": round(float(ranked_item.retrieval_score), 6),
                        "ctr_pred": round(float(ranked_item.ctr_pred), 6),
                        "uplift_score": round(float(ranked_item.uplift_score), 6),
                        "propensity": float(prop),
                        "position": pos,
                        "source": item_source,
                        "explanation": (
                            f"Retrieved by {item_source}; combined score "
                            f"{float(ranked_item.combined_score):.4f} (relevance "
                            f"{float(ranked_item.ctr_pred):.4f}, uplift "
                            f"{float(ranked_item.uplift_score):.4f}, propensity {float(prop):.4f})."
                        ),
                    }
                )

            selected_source_counts: dict[str, int] = {}
            for item in items:
                item_source = str(item["source"])
                selected_source_counts[item_source] = selected_source_counts.get(item_source, 0) + 1
            pool_source_counts: dict[str, int] = {}
            for candidate_pos in candidate_positions:
                pool_source = source_by_pos.get(candidate_pos, "retrieval")
                pool_source_counts[pool_source] = pool_source_counts.get(pool_source, 0) + 1
            selected_total = len(items)
            source_contributions = [
                {
                    "source": pool_source,
                    "candidates": count,
                    "selected": selected_source_counts.get(pool_source, 0),
                    "share": round(selected_source_counts.get(pool_source, 0) / selected_total, 6)
                    if selected_total
                    else 0.0,
                }
                for pool_source, count in sorted(pool_source_counts.items())
            ]

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if latency_ms > timeout_budget:
                resp = self._fallback_response(
                    tenant=tenant,
                    request_id=request_id,
                    k=k,
                    status="timeout_fallback",
                    reason=f"rank latency {latency_ms:.2f}ms exceeded budget {timeout_budget:.2f}ms",
                    latency_ms=latency_ms,
                    variant=variant,
                    user_id=user_id,
                    context_features=context,
                    experience_config={
                        "serving_policy": chosen_policy_name,
                        "logging_policy": exploration_policy,
                        "variant": variant,
                    },
                )
                self._persist_rank_decision(
                    tenant,
                    request_id=request_id,
                    user_id=user_id,
                    decision_ts=float(resp.get("timestamp") or resp.get("as_of_ts") or now),
                    policy=exploration_policy,
                    response=resp,
                    execution_status="fallback",
                    client_digest=client_digest,
                )
                tenant.drift.record_rank(latency_ms, [], variant=variant)
                self._finish_rank_metrics(tenant, latency_ms, t0)
                resp["auto_rollback_triggered"] = self._maybe_auto_rollback(tenant)
                resp["rollout_stage"] = tenant.rollout.stage.value
                return resp

            cold_start = all(it["source"] == "cold_start" for it in items) and bool(items)
            slate_external = [it["item_id"] for it in items]
            policy_config = policy.as_dict()
            policy_config_hash = hashlib.sha256(
                repr(sorted(policy_config.items())).encode("utf-8")
            ).hexdigest()[:12]
            contract_hash = tenant.contract.short_hash if tenant.contract else None
            metadata = {
                "variant": variant,
                "policy_name": policy.name,
                "policy_config_hash": policy_config_hash,
                "logging_policy": exploration_policy,
                "logging_policy_version": 1,
                "logging_policy_id": f"{exploration_policy}:{policy.name}:{policy_config_hash}",
                "arm_positions": arm_positions_meta,
                "eligible_candidates": [external_ids[p] for p in candidate_positions],
                "bandit_key": bandit_key,
                "user_id": user_id,
                "cold_start": cold_start,
                "embedding_source": embedding_source,
                "serving_model": "two_stage_causal_numpy_reranker",
                "model_version": serving_model_version,
                "serving_artifact_digest": serving_artifact_digest,
                "feature_contract_hash": contract_hash,
                "target_policy_name": target_cfg.name,
                "baseline_policy_name": baseline_cfg.name,
                "predicted_rewards": target_preds,
                "logged_predicted_rewards": target_preds,
                "target_predicted_rewards": target_directs,
                "target_action_match": target_matches,
                "target_slate_items": target_slate_items,
                "baseline_predicted_rewards": baseline_preds,
                "baseline_logged_predicted_rewards": baseline_preds,
                "baseline_target_predicted_rewards": baseline_directs,
                "baseline_action_match": baseline_matches,
                "baseline_slate_items": baseline_slate_items,
                "client_request_digest": client_digest,
            }
            existing_log = tenant.logger.get(request_id)
            if existing_log is not None:
                logged_digest = (existing_log.metadata or {}).get("client_request_digest")
                if logged_digest != client_digest:
                    raise StateError("request_id conflicts with a previously logged decision", 409)
                logged = existing_log
            else:
                try:
                    logged = tenant.logger.log_decision(
                        request_id,
                        tenant.tenant_id,
                        context_vec,
                        SlateDecision(
                            slate=slate_external,
                            propensities=propensities,
                            scores=[it["score"] for it in items],
                            policy=exploration_policy,
                        ),
                        p_min=effective_p_min if exploration_policy != "greedy" else None,
                        timestamp=now,
                        metadata=metadata,
                    )
                except ValueError as exc:
                    existing_log = tenant.logger.get(request_id)
                    if existing_log is None:
                        raise
                    logged_digest = (existing_log.metadata or {}).get("client_request_digest")
                    if logged_digest != client_digest:
                        raise StateError(
                            "request_id conflicts with a previously logged decision", 409
                        ) from exc
                    logged = existing_log
            if self.durable_outcomes is not None:
                raw_session = payload.get("session_id")
                try:
                    decision_write = self.durable_outcomes.record_decisions(
                        tenant.tenant_id,
                        [
                            {
                                "decision_id": request_id,
                                "request_id": request_id,
                                "user_id": user_id,
                                "session_id": (
                                    str(raw_session) if raw_session is not None else None
                                ),
                                "decision_ts": now,
                                "policy_id": metadata["logging_policy_id"],
                                "policy_version": "1",
                                "model_version": serving_model_version,
                                "selected_items": slate_external,
                                "propensities": list(propensities),
                                "metadata": {
                                    "variant": variant,
                                    "policy_name": policy.name,
                                    "policy_config_hash": policy_config_hash,
                                    "exploration_policy": exploration_policy,
                                    "cold_start": cold_start,
                                    "embedding_source": embedding_source,
                                    "serving_model": "two_stage_causal_numpy_reranker",
                                    "serving_artifact_digest": serving_artifact_digest,
                                    "feature_contract_hash": contract_hash,
                                    "target_policy_name": target_cfg.name,
                                    "baseline_policy_name": baseline_cfg.name,
                                    "joint_propensity": float(logged.joint_propensity),
                                    "client_request_digest": client_digest,
                                },
                            }
                        ],
                    )
                except IngestionError as exc:
                    raise StateError(f"Durable decision log write failed: {exc}", 503) from exc
                if decision_write["conflicts"]:
                    raise StateError(
                        "request_id conflicts with a previously recorded decision",
                        409,
                    )
                if decision_write["duplicates"] and explicit_request_id:
                    duplicate_decision = self.durable_outcomes.get_decision(
                        tenant.tenant_id, request_id
                    )
                    if duplicate_decision is not None:
                        stored_digest = (duplicate_decision.get("metadata") or {}).get(
                            "client_request_digest"
                        )
                        if stored_digest != client_digest:
                            raise StateError(
                                "request_id conflicts with a previously recorded decision", 409
                            )
                        stored_response = duplicate_decision.get("response")
                        if isinstance(stored_response, dict):
                            self._remember_rank_replay(
                                tenant, request_id, client_digest, stored_response
                            )
                            return copy.deepcopy(stored_response)
            if variant == "candidate":
                for it in items:
                    tenant.drift.record_exposure(
                        request_id, it["item_id"], it["ctr_pred"], variant="candidate"
                    )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            tenant.drift.record_rank(latency_ms, [it["ctr_pred"] for it in items], variant=variant)
            tenant.traffic_counts[variant] = tenant.traffic_counts.get(variant, 0) + 1
            tenant.usage.increment("ranked_items_served", len(items))
            baseline_version = self._current_role_policy_version(tenant, "baseline")
            candidate_version = self._current_role_policy_version(tenant, "candidate")
            constraints_applied: list[str] = []
            if exclude_raw:
                constraints_applied.append("exclude_item_ids")
            if policy.mmr_diversity > 0.0:
                constraints_applied.append("mmr_diversity")
            if policy.uplift_lambda != 0.0:
                constraints_applied.append("uplift_lambda")
            if exploration_policy != "greedy":
                constraints_applied.append(f"exploration_{exploration_policy}")
            policy_approval = (
                {
                    "status": served_version.status,
                    "approved_by": served_version.approved_by,
                    "approved_at": served_version.approved_at,
                }
                if served_version is not None
                else {"status": "unversioned", "approved_by": None, "approved_at": None}
            )
            resp = {
                "request_id": request_id,
                "tenant_id": tenant.tenant_id,
                "user_id": user_id,
                "k": k,
                "as_of_ts": now,
                "variant": variant,
                "served_policy": policy.name,
                "logging_policy": exploration_policy,
                "exploration_policy": exploration_policy,
                "items": items,
                "source_contributions": source_contributions,
                "constraints_applied": constraints_applied,
                "retrieval_pool_size": len(candidate_positions),
                "retrieval_index_version": f"two_tower_catalog:n={len(catalog)}:top_k={top_k}",
                "candidates_considered": len(candidate_positions),
                "status": "ok",
                "degraded": False,
                "degraded_reason": None,
                "latency_ms": round(latency_ms, 4),
                "rollout_stage": stage.value,
                "cold_start": cold_start,
                "embedding_source": embedding_source,
                "serving_model": "two_stage_causal_numpy_reranker",
                "model_version": serving_model_version,
                "serving_artifact_digest": serving_artifact_digest,
                "feature_contract_hash": contract_hash,
                "policy_config": policy_config,
                "policy_config_hash": policy_config_hash,
                "policy_version_id": (
                    served_version.version_id if served_version is not None else None
                ),
                "baseline_policy_version_id": (
                    baseline_version.version_id if baseline_version is not None else None
                ),
                "candidate_policy_version_id": (
                    candidate_version.version_id if candidate_version is not None else None
                ),
                "policy_approval": policy_approval,
                "logging_policy_id": metadata["logging_policy_id"],
                "target_policy_name": target_cfg.name,
                "baseline_policy_name": baseline_cfg.name,
                "joint_propensity": logged.joint_propensity,
                "timestamp": now,
            }
            resp["decision_record"] = build_recommendation_decision_record(
                tenant_id=tenant.tenant_id,
                project_id=tenant.tenant_id,
                response=resp,
                experience_config={
                    **policy_config,
                    "serving_policy": policy.name,
                    "logging_policy": exploration_policy,
                    "policy_config_hash": policy_config_hash,
                    "target_policy_name": target_cfg.name,
                    "baseline_policy_name": baseline_cfg.name,
                    "variant": variant,
                    "policy_version_id": (
                        served_version.version_id if served_version is not None else None
                    ),
                    "baseline_policy_version_id": (
                        baseline_version.version_id if baseline_version is not None else None
                    ),
                    "candidate_policy_version_id": (
                        candidate_version.version_id if candidate_version is not None else None
                    ),
                },
                feature_contract={
                    "feature_contract_hash": (
                        tenant.contract.contract_hash if tenant.contract is not None else None
                    ),
                    "feature_contract_version": (
                        tenant.contract.version if tenant.contract is not None else None
                    ),
                },
                produced_at=now,
                execution_status="served",
                context_features=context,
                propensities=[float(item.get("propensity", 0.0)) for item in items],
            )
            self._finish_rank_metrics(tenant, latency_ms, t0)
            resp["auto_rollback_triggered"] = self._maybe_auto_rollback(tenant)
            resp["rollout_stage"] = tenant.rollout.stage.value
            self._record_pg_decision(
                tenant,
                decision_id=request_id,
                user_id=user_id,
                decision_ts=float(now),
                policy=exploration_policy,
                response=resp,
                action="rank.serve",
                execution_status="served",
                client_request_digest=client_digest,
            )
            if self.durable_outcomes is not None:
                try:
                    self.durable_outcomes.set_decision_response(tenant.tenant_id, request_id, resp)
                except IngestionError as exc:
                    raise StateError(f"Durable decision response write failed: {exc}", 503) from exc
            if explicit_request_id:
                self._remember_rank_replay(tenant, request_id, client_digest, resp)
            return resp

    def _finish_rank_metrics(self, tenant: TenantState, latency_ms: float, t0: float) -> None:
        # ``latency_ms`` is a partial measurement; recompute full handler latency after fallbacks.
        measured = (time.perf_counter() - t0) * 1000.0
        tenant.latency.record(measured)
        self.latency.record(measured)
        cell = int(hashlib.sha256(tenant.tenant_id.encode()).hexdigest()[:12], 16)
        self.stream.emit(cell_id=cell, signal=float(latency_ms), uplift=0.0)

    def _maybe_auto_rollback(self, tenant: TenantState) -> bool:
        if tenant.rollout.stage in {RolloutStage.SHADOW, RolloutStage.ROLLED_BACK}:
            return False
        if tenant.rollout.candidate_policy is None:
            return False
        report = tenant.drift.evaluate()
        if not report.rollback_recommended:
            return False
        critical = [a for a in report.alerts if a.severity == "critical"]
        codes = ",".join(a.code for a in critical)
        transition = tenant.rollout.rollback(
            reason=f"auto-rollback: {codes}", actor="auto_rollback"
        )
        if transition is None:
            return False
        self._alert(
            tenant.tenant_id,
            "auto_rollback",
            "critical",
            f"Candidate rolled back automatically due to {codes}",
            value=codes,
        )
        self.audit(
            actor="auto_rollback",
            action="rollout.auto_rollback",
            tenant_id=tenant.tenant_id,
            detail={"codes": codes, "from_stage": transition.from_stage},
            persist=False,
        )
        return True

    # ------------------------------------------------------------------
    # Events, exploration rewards and OPE
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_interaction_event(
        tenant: TenantState,
        event: Mapping[str, Any],
        rec: Any,
        *,
        reward: float,
        fallback_now: float,
    ) -> dict[str, Any]:
        request_id = event.get("request_id")
        if request_id is None and rec is not None:
            request_id = rec.decision_id
        raw_ts = event.get("event_ts")
        if raw_ts is None:
            raw_ts = event.get("timestamp")
        try:
            event_ts = float(raw_ts) if raw_ts is not None else fallback_now
        except (TypeError, ValueError):
            event_ts = fallback_now
        if not np.isfinite(event_ts) or event_ts < 0:
            event_ts = fallback_now
        raw_available = event.get("available_at")
        try:
            available_at = (
                float(raw_available)
                if raw_available is not None and np.isfinite(float(raw_available))
                else event_ts
            )
        except (TypeError, ValueError):
            available_at = event_ts
        user_id = event.get("user_id")
        if user_id is None and rec is not None:
            user_id = rec.metadata.get("user_id")
        if user_id is None:
            user_id = f"request:{request_id}" if request_id else "anonymous"
        session_id = event.get("session_id")
        if session_id is None and rec is not None:
            session_id = rec.metadata.get("session_id")
        metadata: dict[str, Any] = {}
        raw_meta = event.get("metadata")
        if isinstance(raw_meta, Mapping):
            metadata.update(dict(raw_meta))
        if rec is not None:
            metadata.setdefault("policy_version_id", rec.metadata.get("logging_policy_id"))
            metadata.setdefault("model_version", rec.model_version)
            metadata.setdefault("source", "serving")
        event_id = event.get("event_id") or f"evt_{uuid.uuid4().hex}"
        item_id_raw = event.get("item_id")
        try:
            item_id = int(item_id_raw) if item_id_raw is not None else 0
        except (TypeError, ValueError):
            item_id = 0
        return {
            "event_id": str(event_id),
            "user_id": str(user_id),
            "session_id": str(session_id) if session_id is not None else None,
            "item_id": item_id,
            "event_type": str(event.get("event_type")),
            "event_ts": event_ts,
            "available_at": available_at,
            "request_id": str(request_id) if request_id is not None else None,
            "value": float(reward),
            "metadata": metadata,
            "tenant_id": tenant.tenant_id,
        }

    @staticmethod
    def _durable_outcome_record(
        interaction: Mapping[str, Any],
        event: Mapping[str, Any],
        rec: Any,
        *,
        request_id: Any = None,
    ) -> dict[str, Any] | None:
        """Build an outcome-ledger row from a normalized ingested interaction."""
        outcome_type = str(interaction.get("event_type"))
        if outcome_type not in OUTCOME_TYPES:
            return None
        raw_decision_id = event.get("decision_id")
        raw_request_id = event.get("request_id")
        raw_user_id = event.get("user_id")
        raw_session_id = event.get("session_id")
        decision_id = raw_decision_id if raw_decision_id is not None else raw_request_id
        raw_metadata = event.get("metadata")
        client_metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        # Client-supplied fields only: server enrichment from the in-memory exploration
        # logger disappears on restart and would change the idempotency hash.
        return {
            "outcome_id": str(interaction["event_id"]),
            "decision_id": str(decision_id) if decision_id is not None else None,
            "request_id": str(raw_request_id) if raw_request_id is not None else None,
            "user_id": str(raw_user_id) if raw_user_id is not None else None,
            "session_id": str(raw_session_id) if raw_session_id is not None else None,
            "item_id": interaction.get("item_id"),
            "outcome_type": outcome_type,
            "value": float(interaction.get("value", 0.0)),
            "event_ts": float(interaction["event_ts"]),
            "metadata": client_metadata,
            "_ts_client_supplied": (
                event.get("event_ts") is not None or event.get("timestamp") is not None
            ),
        }

    @staticmethod
    def _durable_event_record(
        interaction: Mapping[str, Any], event: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw_metadata = event.get("metadata")
        client_metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        raw_user_id = event.get("user_id")
        raw_session_id = event.get("session_id")
        raw_request_id = event.get("request_id")
        return {
            "event_id": interaction["event_id"],
            "event_type": interaction["event_type"],
            "event_ts": interaction["event_ts"],
            "available_at": interaction.get("available_at", interaction["event_ts"]),
            "user_id": str(raw_user_id) if raw_user_id is not None else None,
            "session_id": str(raw_session_id) if raw_session_id is not None else None,
            "item_id": interaction.get("item_id"),
            "request_id": str(raw_request_id) if raw_request_id is not None else None,
            "metadata": client_metadata,
            "payload": {"value": interaction.get("value", 0.0)},
            "_ts_client_supplied": (
                event.get("event_ts") is not None or event.get("timestamp") is not None
            ),
        }

    @staticmethod
    def _rank_client_digest(
        payload: Mapping[str, Any],
        *,
        request_id: str,
        user_id: str,
        context: Mapping[str, float],
        k: int,
        exploration_policy: str,
        timeout_budget: float,
    ) -> str:
        """Hash client-controlled ranking inputs for idempotent request replay."""
        material = {
            "request_id": request_id,
            "user_id": user_id,
            "k": k,
            "session_id": payload.get("session_id"),
            "context_features": dict(context),
            "exploration_policy": exploration_policy,
            "timeout_ms": timeout_budget,
            "user_embedding": payload.get("user_embedding"),
            "exclude_item_ids": list(payload.get("exclude_item_ids") or []),
            "top_k_retrieve": payload.get("top_k_retrieve"),
            "user_features": payload.get("user_features"),
        }
        canonical = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _remember_rank_replay(
        tenant: TenantState,
        request_id: str,
        client_digest: str,
        response: Mapping[str, Any],
    ) -> None:
        cache = tenant.rank_replay_cache
        cache[request_id] = {
            "client_request_digest": client_digest,
            "response": copy.deepcopy(dict(response)),
        }
        while len(cache) > 2000:
            cache.pop(next(iter(cache)))

    @staticmethod
    def _recommendation_catalog_items(tenant: TenantState) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for catalog_item in tenant.catalog.values():
            meta = dict(catalog_item.metadata or {})
            row: dict[str, Any] = {
                "item_id": catalog_item.item_id,
                "embedding": list(catalog_item.embedding),
                "popularity": float(catalog_item.popularity),
                "metadata": meta,
                "uplift_score": float(catalog_item.uplift),
            }
            if catalog_item.features:
                row["features"] = list(catalog_item.features)
            for key in (
                "categories",
                "category",
                "seller",
                "price",
                "available",
                "eligible",
                "quality",
                "freshness",
                "created_at",
                "sponsored",
                "tags",
                "ctr_score",
                "conversion_score",
                "purchase_score",
                "revenue_score",
                "engagement_score",
                "retention_score",
                "satisfaction_score",
            ):
                if key in meta:
                    row[key] = meta[key]
            items.append(row)
        return items

    @staticmethod
    def _recommendation_events(
        tenant: TenantState, *, include_logged_impressions: bool = True
    ) -> list[dict[str, Any]]:
        """Return interaction events for recommendation calls.

        Logged serving impressions are synthesized for evaluation and OPE, where the
        complete impression log matters. Live preview and overview calls set
        ``include_logged_impressions=False``: they only need explicit events and
        logged rewards, which keeps per-request cost bounded as the decision log grows.
        """
        explicit: list[dict[str, Any]] = [dict(event) for event in tenant.interaction_events]
        events: list[dict[str, Any]] = list(explicit)
        seen_ids = {str(event.get("event_id")) for event in explicit if event.get("event_id")}
        explicit_impressions: set[tuple[Any, Any]] = set()
        explicit_positives: set[tuple[Any, Any]] = set()
        for event in explicit:
            key = (event.get("request_id"), event.get("item_id"))
            if key[0] is None or key[1] is None:
                continue
            if event.get("event_type") == "impression":
                explicit_impressions.add(key)
            elif event.get("event_type") in POSITIVE_EVENTS:
                explicit_positives.add(key)
        if include_logged_impressions:
            logged_records = tenant.logger.records(tenant_id=tenant.tenant_id)
        else:
            logged_records = tenant.logger.rewarded_records(tenant_id=tenant.tenant_id)
        for rec in logged_records:
            user_id = str(rec.metadata.get("user_id") or f"request:{rec.decision_id}")
            session_id = rec.metadata.get("session_id")
            for item_id in rec.slate:
                item_int = int(item_id)
                key = (rec.decision_id, item_int)
                if include_logged_impressions and key not in explicit_impressions:
                    imp_id = f"logimp:{rec.decision_id}:{item_int}"
                    if imp_id not in seen_ids:
                        seen_ids.add(imp_id)
                        events.append(
                            {
                                "event_id": imp_id,
                                "user_id": user_id,
                                "session_id": session_id,
                                "item_id": item_int,
                                "event_type": "impression",
                                "event_ts": float(rec.timestamp),
                                "available_at": float(rec.timestamp),
                                "request_id": rec.decision_id,
                                "value": 0.0,
                                "metadata": {
                                    "policy_version_id": rec.metadata.get("logging_policy_id"),
                                    "model_version": rec.model_version,
                                    "source": "serving",
                                },
                            }
                        )
                if item_int in rec.rewards and key not in explicit_positives:
                    reward_value = float(rec.rewards[item_int])
                    if reward_value > 0.0:
                        reward_id = f"logrew:{rec.decision_id}:{item_int}"
                        if reward_id not in seen_ids:
                            seen_ids.add(reward_id)
                            events.append(
                                {
                                    "event_id": reward_id,
                                    "user_id": user_id,
                                    "session_id": session_id,
                                    "item_id": item_int,
                                    "event_type": "conversion" if reward_value >= 1.0 else "click",
                                    "event_ts": float(
                                        rec.reward_timestamps.get(item_int, rec.timestamp)
                                    ),
                                    "available_at": float(
                                        rec.reward_timestamps.get(item_int, rec.timestamp)
                                    ),
                                    "request_id": rec.decision_id,
                                    "value": reward_value,
                                    "metadata": {
                                        "policy_version_id": rec.metadata.get("logging_policy_id"),
                                        "model_version": rec.model_version,
                                        "source": "serving",
                                    },
                                }
                            )
        return events

    def _recommendation_model_provenance(self, tenant: TenantState) -> dict[str, Any]:
        role = self._target_serving_role(tenant)
        version = self._current_role_policy_version(tenant, role)
        try:
            model_version, digest = self._role_artifact_binding(tenant, role, verify=False)
        except StateError:
            model_version, digest = "0.2.0", None
        policy_name = (
            tenant.rollout.candidate_policy
            if role == "candidate"
            else tenant.rollout.baseline_policy
        )
        return {
            "version": model_version or "0.2.0",
            "serving_artifact_digest": digest,
            "policy_version_id": version.version_id if version is not None else None,
            "policy_name": policy_name,
        }

    @staticmethod
    def _objective_from_payload(
        payload: Mapping[str, Any], template_objective: ObjectiveWeights | None
    ) -> ObjectiveWeights | None:
        raw = payload.get("objective")
        if raw is None:
            return None
        if isinstance(raw, Mapping) and "weights" in raw:
            raw_weights = raw.get("weights")
        elif isinstance(raw, Mapping):
            raw_weights = raw
        else:
            raise ValueError("objective must be a mapping of weights")
        if not isinstance(raw_weights, Mapping) or not raw_weights:
            raise ValueError("objective.weights must be a non-empty mapping")
        base = (
            template_objective.to_dict()
            if template_objective is not None
            else ObjectiveWeights().to_dict()
        )
        base.pop("custom_weights", None)
        known = set(base)
        # An explicit weights map is authoritative: omitted known objectives default to zero.
        values: dict[str, float] = {key: 0.0 for key in known if key != "diversity"}
        custom: list[tuple[str, float]] = []
        for key, value in raw_weights.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("objective weight names must be non-empty strings")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("objective weights must be numeric") from exc
            if not np.isfinite(number) or number < 0.0:
                raise ValueError("objective weights must be finite and non-negative")
            if key in known:
                values[key] = number
            else:
                custom.append((key.strip(), number))
        if sum(values.values()) + sum(weight for _, weight in custom) <= 1e-12:
            raise ValueError("at least one objective weight must be positive")
        return ObjectiveWeights(**values, custom_weights=tuple(custom))

    @staticmethod
    def _constraints_from_payload(payload: Mapping[str, Any], k: int) -> HardConstraints:
        raw = payload.get("constraints")
        if raw is None:
            return HardConstraints()
        if not isinstance(raw, Mapping):
            raise ValueError("constraints must be a mapping")
        categories = raw.get("exclude_categories", raw.get("blocked_categories", []))
        if not isinstance(categories, (list, tuple)) or any(
            not isinstance(item, str) for item in categories
        ):
            raise ValueError("constraints.exclude_categories must be a list of strings")
        max_sponsored = raw.get("max_sponsored")
        if "sponsored_cap" in raw and raw.get("sponsored_cap") is not None:
            cap = float(raw["sponsored_cap"])
            if not np.isfinite(cap) or not 0.0 <= cap <= 1.0:
                raise ValueError("constraints.sponsored_cap must be in [0, 1]")
            max_sponsored = int(np.floor(cap * k))
        constraints = HardConstraints(
            exclude_item_ids=tuple(int(item) for item in payload.get("exclude_item_ids", [])),
            blocked_categories=tuple(str(item) for item in categories),
            blocked_sellers=tuple(str(item) for item in raw.get("blocked_sellers", [])),
            min_price=None if raw.get("min_price") is None else float(raw["min_price"]),
            max_price=None if raw.get("max_price") is None else float(raw["max_price"]),
            require_available=bool(raw.get("require_available", True)),
            require_eligible=bool(raw.get("require_eligible", True)),
            max_sponsored=int(max_sponsored) if max_sponsored is not None else 0,
            max_per_category=(
                int(raw["max_per_category"]) if raw.get("max_per_category") is not None else None
            ),
            max_per_seller=(
                int(raw["max_per_seller"]) if raw.get("max_per_seller") is not None else None
            ),
            required_attributes=tuple(
                (str(key), value)
                for key, value in dict(raw.get("required_attributes") or {}).items()
            ),
        )
        constraints.validate()
        return constraints

    @staticmethod
    def _rerank_from_payload(payload: Mapping[str, Any], template: Any) -> RerankConfig:
        base = template.rerank.to_dict()
        raw = payload.get("rerank")
        if raw is not None:
            if not isinstance(raw, Mapping):
                raise ValueError("rerank must be a mapping")
            if "diversity_weight" in raw:
                base["diversity_lambda"] = raw["diversity_weight"]
            for key in (
                "diversity_mode",
                "diversity_lambda",
                "novelty_weight",
                "freshness_weight",
                "suppress_repeated",
                "repetition_policy",
                "repetition_window_s",
                "repetition_decay_half_life_s",
                "repetition_penalty",
                "separate_sponsored",
                "sponsored_positions",
                "xquad_redundancy_scale",
            ):
                if key in raw:
                    base[key] = raw[key]
        config = RerankConfig(
            diversity_mode=base["diversity_mode"],
            diversity_lambda=float(base["diversity_lambda"]),
            novelty_weight=float(base["novelty_weight"]),
            freshness_weight=float(base["freshness_weight"]),
            suppress_repeated=bool(base["suppress_repeated"]),
            repetition_policy=base.get("repetition_policy", "suppress_recent"),
            repetition_window_s=(
                None
                if base.get("repetition_window_s") is None
                else float(base["repetition_window_s"])
            ),
            repetition_decay_half_life_s=float(
                base.get("repetition_decay_half_life_s", 30.0 * 86400.0)
            ),
            repetition_penalty=float(base.get("repetition_penalty", 0.25)),
            separate_sponsored=bool(base["separate_sponsored"]),
            sponsored_positions=tuple(int(pos) for pos in base.get("sponsored_positions", [])),
            xquad_redundancy_scale=float(base["xquad_redundancy_scale"]),
        )
        config.validate()
        return config

    def _recommendation_config_from_payload(
        self,
        payload: Mapping[str, Any],
        *,
        experience_id: str,
    ) -> RecommendationExperienceConfig:
        from .recommendation import get_template

        template_id = str(payload.get("template_id") or "homepage_personalization")
        template = get_template(template_id)
        k = int(payload.get("k", template.k))
        if k < 1 or k > 100:
            raise ValueError("k must be in [1, 100]")
        objective = self._objective_from_payload(payload, template.objective)
        constraints = self._constraints_from_payload(payload, k)
        if "exclude_item_ids" in payload:
            constraints = replace(
                constraints,
                exclude_item_ids=tuple(int(item) for item in payload.get("exclude_item_ids", [])),
            )
        rerank = self._rerank_from_payload(payload, template)
        sources: list[CandidateSourceConfig] | None = None
        raw_sources = payload.get("candidate_sources")
        if raw_sources is not None:
            if not isinstance(raw_sources, (list, tuple)):
                raise ValueError("candidate_sources must be a list")
            sources = []
            for raw_source in raw_sources:
                if isinstance(raw_source, Mapping):
                    sources.append(
                        CandidateSourceConfig(
                            source=str(raw_source.get("source", "")),
                            quota=int(raw_source.get("quota", 50)),
                            weight=float(raw_source.get("weight", 1.0)),
                            params=dict(raw_source.get("params") or {}),
                        )
                    )
                else:
                    raise ValueError("candidate_sources entries must be mappings")
        config = build_experience_config(
            template_id,
            name=str(payload.get("name") or template.name),
            experience_id=experience_id,
            k=k,
            top_k_retrieve=(
                int(payload["top_k_retrieve"])
                if payload.get("top_k_retrieve") is not None
                else None
            ),
            objective=objective,
            hard_constraints=constraints,
            rerank=rerank,
            candidate_sources=sources,
            personalization_mode=(
                str(payload["personalization_mode"])
                if payload.get("personalization_mode") is not None
                else None
            ),
            exploration_policy=str(payload.get("exploration_policy") or "greedy"),
            fallback_to_popularity=bool(payload.get("fallback_to_popularity", True)),
        )
        return config

    def _recommendation_config_from_record(
        self, record: Mapping[str, Any]
    ) -> RecommendationExperienceConfig:
        from .recommendation import get_template

        data = record.get("config")
        if not isinstance(data, Mapping):
            raise StateError("Stored recommendation experience config is malformed", 500)
        template = get_template(str(data.get("template_id") or record.get("template_id")))
        obj_raw = dict(data.get("objective") or template.objective.to_dict())
        custom_raw = obj_raw.pop("custom_weights", {}) or {}
        known = set(template.objective.to_dict()) - {"custom_weights"}
        obj_values = {
            key: float(obj_raw.get(key, template.objective.to_dict().get(key, 0.0)))
            for key in known
        }
        custom = tuple((str(key), float(value)) for key, value in dict(custom_raw).items())
        objective = ObjectiveWeights(**obj_values, custom_weights=custom)
        hc_raw = dict(data.get("hard_constraints") or template.hard_constraints.to_dict())
        constraints = HardConstraints(
            exclude_item_ids=tuple(int(v) for v in hc_raw.get("exclude_item_ids", [])),
            blocked_categories=tuple(str(v) for v in hc_raw.get("blocked_categories", [])),
            blocked_sellers=tuple(str(v) for v in hc_raw.get("blocked_sellers", [])),
            min_price=None if hc_raw.get("min_price") is None else float(hc_raw["min_price"]),
            max_price=None if hc_raw.get("max_price") is None else float(hc_raw["max_price"]),
            require_available=bool(hc_raw.get("require_available", True)),
            require_eligible=bool(hc_raw.get("require_eligible", True)),
            max_sponsored=int(hc_raw.get("max_sponsored", 0)),
            max_per_category=(
                None if hc_raw.get("max_per_category") is None else int(hc_raw["max_per_category"])
            ),
            max_per_seller=(
                None if hc_raw.get("max_per_seller") is None else int(hc_raw["max_per_seller"])
            ),
            required_attributes=tuple(
                (str(key), value) for key, value in (hc_raw.get("required_attributes") or [])
            ),
        )
        rerank_raw = dict(data.get("rerank") or template.rerank.to_dict())
        rerank = RerankConfig(
            diversity_mode=rerank_raw.get("diversity_mode", "mmr"),
            diversity_lambda=float(rerank_raw.get("diversity_lambda", 0.2)),
            novelty_weight=float(rerank_raw.get("novelty_weight", 0.0)),
            freshness_weight=float(rerank_raw.get("freshness_weight", 0.0)),
            suppress_repeated=bool(rerank_raw.get("suppress_repeated", True)),
            repetition_policy=rerank_raw.get("repetition_policy", "suppress_recent"),
            repetition_window_s=(
                None
                if rerank_raw.get("repetition_window_s") is None
                else float(rerank_raw["repetition_window_s"])
            ),
            repetition_decay_half_life_s=float(
                rerank_raw.get("repetition_decay_half_life_s", 30.0 * 86400.0)
            ),
            repetition_penalty=float(rerank_raw.get("repetition_penalty", 0.25)),
            separate_sponsored=bool(rerank_raw.get("separate_sponsored", True)),
            sponsored_positions=tuple(int(v) for v in rerank_raw.get("sponsored_positions", [])),
            xquad_redundancy_scale=float(rerank_raw.get("xquad_redundancy_scale", 1.0)),
        )
        raw_sources = data.get("candidate_sources")
        sources: list[CandidateSourceConfig] | None = None
        if isinstance(raw_sources, list):
            sources = [
                CandidateSourceConfig(
                    source=str(source.get("source", "")),
                    quota=int(source.get("quota", 50)),
                    weight=float(source.get("weight", 1.0)),
                    params=dict(source.get("params") or {}),
                )
                for source in raw_sources
                if isinstance(source, Mapping)
            ]
        return build_experience_config(
            str(data.get("template_id") or record.get("template_id")),
            name=str(data.get("name") or record.get("name")),
            experience_id=str(record.get("experience_id") or ""),
            k=int(data.get("k", template.k)),
            top_k_retrieve=int(data.get("top_k_retrieve", template.top_k_retrieve)),
            objective=objective,
            hard_constraints=constraints,
            rerank=rerank,
            candidate_sources=sources,
            personalization_mode=str(data.get("personalization_mode") or "hybrid"),
            exploration_policy=str(data.get("exploration_policy") or "greedy"),
            fallback_to_popularity=bool(data.get("fallback_to_popularity", True)),
        )

    @instrumented("causalstream.data.ingest_events")
    def ingest_events(self, tenant_id: str, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Validate and atomically ingest events, joining rewards to exploration logs."""
        tenant = self.get_tenant(tenant_id)
        accepted = 0
        duplicates = 0
        logged_rewards = 0
        warnings: list[str] = []
        new_events: list[Mapping[str, Any]] = []
        durable_batch: list[dict[str, Any]] = []
        outcome_batch: list[dict[str, Any]] = []
        conflict_durable_batch: list[dict[str, Any]] = []
        conflict_outcome_batch: list[dict[str, Any]] = []
        duplicate_outcome_batch: list[dict[str, Any]] = []
        pg_interaction_batch: list[Mapping[str, Any]] = []
        duplicate_interaction_batch: list[Mapping[str, Any]] = []
        event_now = time.time()
        # Validate all events before mutating IDs, rewards, drift or usage counters.
        for event in events:
            event_type = event.get("event_type") if isinstance(event, Mapping) else None
            if event_type not in EVENT_TYPES:
                raise StateError(f"Unsupported event_type {event_type!r}", 422)
            reward_raw = event.get("reward")
            if reward_raw is not None:
                try:
                    reward_value = float(reward_raw)
                except (TypeError, ValueError) as exc:
                    raise StateError("reward must be finite", 422) from exc
                if not np.isfinite(reward_value):
                    raise StateError("reward must be finite", 422)
        with tenant.lock:
            # Deduplicate by content digest before quota so exact replays never consume quota;
            # same-id/different-content events are routed to the durable DLQ as conflicts.
            staged_events: list[Mapping[str, Any]] = []
            staged_ids: list[str] = []
            seen_in_batch: dict[str, str] = {}
            staged_digests: dict[str, str] = {}
            for event in events:
                event_id = event.get("event_id")
                if event_id is None:
                    staged_events.append(event)
                    continue
                event_key = str(event_id)
                request_id = event.get("request_id")
                rec_probe = tenant.logger.get(str(request_id)) if request_id is not None else None
                event_type = str(event["event_type"])
                if event_type == "impression":
                    probe_value = float(event.get("value") or 0.0)
                else:
                    reward_raw = event.get("reward")
                    if reward_raw is None:
                        probe_reward = 1.0 if event_type in POSITIVE_EVENTS else 0.0
                    else:
                        probe_reward = float(reward_raw)
                    probe_value = (
                        float(event["value"])
                        if event.get("value") is not None
                        else float(probe_reward)
                    )
                probe_interaction = self._normalize_interaction_event(
                    tenant,
                    event,
                    rec_probe,
                    reward=probe_value,
                    fallback_now=event_now,
                )
                probe_durable_event = self._durable_event_record(probe_interaction, event)
                probe_outcome = self._durable_outcome_record(
                    probe_interaction, event, rec_probe, request_id=request_id
                )
                if self.durable_events is not None:
                    status, digest = self.durable_events.classify_event(
                        tenant_id, probe_durable_event
                    )
                else:
                    status = "new"
                    digest = preview_event_identity_digest(probe_durable_event, tenant_id)
                known_digest = (
                    seen_in_batch[event_key]
                    if event_key in seen_in_batch
                    else tenant._event_digest_by_id.get(event_key)
                )
                if status == "duplicate":
                    if probe_outcome is not None:
                        duplicate_outcome_batch.append(probe_outcome)
                    duplicate_interaction_batch.append(probe_interaction)
                    duplicates += 1
                    continue
                if status == "conflict" or (
                    known_digest is not None and digest is not None and known_digest != digest
                ):
                    if self.durable_events is None:
                        raise StateError(
                            f"event_id {event_key!r} conflicts with a previously ingested event",
                            409,
                        )
                    conflict_durable_batch.append(probe_durable_event)
                    if probe_outcome is not None:
                        conflict_outcome_batch.append(probe_outcome)
                    continue
                if digest is not None and known_digest is not None and known_digest == digest:
                    if probe_outcome is not None:
                        duplicate_outcome_batch.append(probe_outcome)
                    duplicate_interaction_batch.append(probe_interaction)
                    duplicates += 1
                    continue
                if digest is not None:
                    seen_in_batch[event_key] = digest
                    staged_digests[event_key] = digest
                staged_ids.append(event_key)
                staged_events.append(event)
            local_duplicates = duplicates
            remaining = tenant.monthly_event_quota - int(tenant.usage.snapshot()["events_ingested"])
            if len(staged_events) > remaining:
                raise QuotaExceeded(f"Monthly event quota exceeded: remaining={max(0, remaining)}")
            for event_id in staged_ids:
                tenant._event_id_set.add(event_id)
                tenant.event_ids.append(event_id)
                maxlen = tenant.event_ids.maxlen
                if maxlen is not None and len(tenant._event_id_set) > maxlen:
                    # Keep the set aligned with the bounded deque.
                    tenant._event_id_set = set(tenant.event_ids)
            tenant._event_digest_by_id.update(staged_digests)
            maxlen = tenant.event_ids.maxlen
            if maxlen is not None and len(tenant._event_digest_by_id) > maxlen:
                retained_ids = set(tenant.event_ids)
                tenant._event_digest_by_id = {
                    key: value
                    for key, value in tenant._event_digest_by_id.items()
                    if key in retained_ids
                }
            for event in staged_events:
                event_type = str(event["event_type"])
                if event_type not in EVENT_TYPES:
                    raise StateError(f"Unsupported event_type {event_type!r}", 422)
                if event_type == "impression":
                    new_events.append(event)
                    tenant.activity_events.append(time.time())
                    request_id = event.get("request_id")
                    rec_imp = tenant.logger.get(str(request_id)) if request_id is not None else None
                    interaction = self._normalize_interaction_event(
                        tenant,
                        event,
                        rec_imp,
                        reward=float(event.get("value") or 0.0),
                        fallback_now=event_now,
                    )
                    tenant.interaction_events.append(interaction)
                    pg_interaction_batch.append(interaction)
                    durable_batch.append(self._durable_event_record(interaction, event))
                    outcome_record = self._durable_outcome_record(
                        interaction, event, rec_imp, request_id=request_id
                    )
                    if outcome_record is not None:
                        outcome_batch.append(outcome_record)
                    accepted += 1
                    continue
                request_id = event.get("request_id")
                item_id = event.get("item_id")
                reward_raw = event.get("reward")
                if reward_raw is None:
                    reward = 1.0 if event_type in POSITIVE_EVENTS else 0.0
                else:
                    reward = float(reward_raw)
                    if not np.isfinite(reward):
                        raise StateError("reward must be finite", 422)
                label = 1 if (event_type in POSITIVE_EVENTS and reward > 0.0) else 0
                if event_type in POSITIVE_EVENTS and reward_raw is None:
                    label = 1
                if event_type == "skip":
                    label = 0
                resolved = False
                if request_id is not None and item_id is not None:
                    rec = tenant.logger.get(str(request_id))
                    if rec is not None:
                        if int(item_id) not in rec.slate:
                            warnings.append(
                                f"item {item_id} not in logged slate for request {request_id}"
                            )
                        else:
                            first_reward = int(item_id) not in rec.rewards
                            resolved = tenant.drift.record_outcome(
                                label=label,
                                variant=str(rec.metadata.get("variant", "baseline")),
                                request_id=str(request_id),
                                item_id=int(item_id),
                            )
                            if first_reward and not rec.metadata.get("fallback", False):
                                bandit_key = rec.metadata.get("bandit_key")
                                arm_positions = rec.metadata.get("arm_positions") or []
                                if bandit_key and bandit_key in tenant.bandits and arm_positions:
                                    idx = rec.slate.index(int(item_id))
                                    pos = arm_positions[idx]
                                    bandit = tenant.bandits[bandit_key]
                                    bandit.update(pos, rec.context, reward)
                            if first_reward:
                                raw_ts = event.get("timestamp")
                                reward_ts = (
                                    float(raw_ts)
                                    if isinstance(raw_ts, (int, float))
                                    and np.isfinite(float(raw_ts))
                                    else None
                                )
                                tenant.logger.log_reward(
                                    str(request_id),
                                    int(item_id),
                                    reward,
                                    timestamp=reward_ts,
                                )
                                logged_rewards += 1
                _ = resolved
                new_events.append(event)
                accepted += 1
                tenant.activity_events.append(time.time())
                rec_norm = tenant.logger.get(str(request_id)) if request_id is not None else None
                reward_for_interaction = (
                    float(event["value"]) if event.get("value") is not None else float(reward)
                )
                interaction = self._normalize_interaction_event(
                    tenant,
                    event,
                    rec_norm,
                    reward=reward_for_interaction,
                    fallback_now=event_now,
                )
                tenant.interaction_events.append(interaction)
                pg_interaction_batch.append(interaction)
                durable_batch.append(self._durable_event_record(interaction, event))
                outcome_record = self._durable_outcome_record(
                    interaction, event, rec_norm, request_id=request_id
                )
                if outcome_record is not None:
                    outcome_batch.append(outcome_record)
            tenant.usage.increment("events_ingested", accepted)
        event_log_result: dict[str, Any] | None = None
        if self.durable_events is not None and conflict_durable_batch:
            durable_batch.extend(conflict_durable_batch)
        if self.durable_events is not None and durable_batch:
            try:
                event_log_result = self.durable_events.append_events(tenant_id, durable_batch)
            except IngestionError as exc:
                raise StateError(f"Durable event log write failed: {exc}", 503) from exc
            event_conflicts = int(event_log_result.get("conflicts", 0))
            if event_conflicts:
                warnings.append(
                    f"{event_conflicts} event(s) dead-lettered as idempotency conflicts"
                )
        if self.durable_outcomes is not None and conflict_outcome_batch:
            outcome_batch.extend(conflict_outcome_batch)
        outcome_log_result: dict[str, Any] | None = None
        if self.durable_outcomes is not None and outcome_batch:
            try:
                outcome_log_result = self.durable_outcomes.record_outcomes(tenant_id, outcome_batch)
            except IngestionError as exc:
                raise StateError(f"Durable outcome log write failed: {exc}", 503) from exc
            conflicts = int(outcome_log_result.get("conflicts", 0))
            if conflicts:
                warnings.append(f"{conflicts} outcome(s) dead-lettered as idempotency conflicts")
        if self._tenant_data_store is not None and (
            pg_interaction_batch
            or duplicate_interaction_batch
            or outcome_batch
            or conflict_outcome_batch
            or duplicate_outcome_batch
        ):
            pg_outcome_batch = (
                list(outcome_batch) + list(conflict_outcome_batch) + list(duplicate_outcome_batch)
            )
            self._record_pg_ingestion(
                tenant_id,
                list(pg_interaction_batch) + list(duplicate_interaction_batch),
                pg_outcome_batch,
            )
        if event_log_result is not None:
            accepted = int(event_log_result.get("accepted", accepted))
            duplicates = local_duplicates + int(event_log_result.get("duplicates", 0))
        for _ in range(accepted):
            self.stream.emit(
                cell_id=int(hashlib.sha256(tenant_id.encode()).hexdigest()[:12], 16),
                signal=1.0,
                uplift=0.0,
            )
        rollback_triggered = False
        if accepted:
            with self._tenant_write_scope(tenant):
                rollback_triggered = self._maybe_auto_rollback(tenant)
        response: dict[str, Any] = {
            "tenant_id": tenant_id,
            "accepted": accepted,
            "duplicates": duplicates,
            "logged_rewards": logged_rewards,
            "warnings": warnings,
            "auto_rollback_triggered": rollback_triggered,
        }
        if event_log_result is not None:
            response["event_log"] = event_log_result
        if outcome_log_result is not None:
            response["outcome_log"] = outcome_log_result
        return response

    def recommendation_templates_snapshot(self) -> list[dict[str, Any]]:
        """Return built-in recommendation experience templates."""
        return recommendation_templates()

    def _recommendation_engine_for(
        self,
        tenant: TenantState,
        config: RecommendationExperienceConfig,
        model: Mapping[str, Any],
    ) -> RecommendationEngine:
        config_key = json.dumps(
            config.to_dict(), sort_keys=True, separators=(",", ":"), default=str
        )
        with tenant.lock:
            retrieval_index = tenant.retrieval_index
            cache_key = (
                tenant.tenant_id,
                config_key,
                str(model.get("version") or "0.2.0"),
                str(model.get("policy_version_id")),
                str(model.get("serving_artifact_digest")),
                tenant.catalog_revision,
                len(tenant.catalog),
                id(retrieval_index),
                getattr(retrieval_index, "version", None),
            )
            cached = self._recommendation_engine_cache.get(cache_key)
            if cached is not None:
                return cached
        engine = RecommendationEngine(
            self._recommendation_catalog_items(tenant),
            default_config=config,
            model_version=str(model.get("version") or "0.2.0"),
            policy_version_id=model.get("policy_version_id"),
            serving_artifact_digest=model.get("serving_artifact_digest"),
            retrieval_index=retrieval_index,
        )
        with tenant.lock:
            if len(self._recommendation_engine_cache) >= 32:
                self._recommendation_engine_cache.pop(
                    next(iter(self._recommendation_engine_cache)), None
                )
            self._recommendation_engine_cache[cache_key] = engine
        return engine

    def _select_recommendation_config(
        self, tenant: TenantState, experience_id: str | None
    ) -> RecommendationExperienceConfig:
        if experience_id:
            for record in reversed(tenant.recommendation_experiences):
                if record.get("experience_id") == experience_id:
                    return self._recommendation_config_from_record(record)
            raise StateError(f"Recommendation experience {experience_id!r} was not found", 404)
        if tenant.recommendation_experiences:
            return self._recommendation_config_from_record(tenant.recommendation_experiences[-1])
        return build_experience_config(
            "homepage_personalization", name="Default homepage personalization"
        )

    def create_recommendation_experience(
        self,
        tenant_id: str,
        payload: Mapping[str, Any],
        *,
        actor: str = "customer",
    ) -> dict[str, Any]:
        """Create and persist a customer-configurable recommendation experience."""
        tenant = self.get_tenant(tenant_id)
        name = str(payload.get("name") or "").strip()
        if not name or len(name) > 80:
            raise StateError("Experience name must be 1-80 characters", 422)
        template_id = str(payload.get("template_id") or "homepage_personalization")
        experience_id = f"exp_{uuid.uuid4().hex[:10]}"
        config = self._recommendation_config_from_payload(
            {**dict(payload), "name": name, "template_id": template_id},
            experience_id=experience_id,
        )
        now = time.time()
        record: dict[str, Any] = {
            "experience_id": experience_id,
            "name": config.name,
            "template_id": config.template_id,
            "status": "active",
            "version": 1,
            "config": config.to_dict(),
            "created_at": now,
            "updated_at": now,
        }
        with self._tenant_write_scope(tenant):
            tenant.recommendation_experiences.append(record)
            if len(tenant.recommendation_experiences) > 50:
                tenant.recommendation_experiences = tenant.recommendation_experiences[-50:]
            self.audit(
                actor=actor,
                action="recommendation.experience_create",
                tenant_id=tenant_id,
                resource=f"recommendation_experience:{experience_id}",
                detail={
                    "experience_id": experience_id,
                    "template_id": config.template_id,
                    "k": config.k,
                    "objective": config.objective.normalized(),
                },
                persist=False,
            )
        return {"experience": dict(record), "count": len(tenant.recommendation_experiences)}

    @instrumented("causalstream.recommendation.preview")
    def preview_recommendation(
        self,
        tenant_id: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run a live recommendation preview using tenant catalog and PIT interaction data."""
        tenant = self.get_tenant(tenant_id)
        user_id = str(payload.get("user_id") or "").strip()
        if not user_id or len(user_id) > 128:
            raise StateError("user_id must be 1-128 characters", 422)
        experience_id = payload.get("experience_id")
        config = self._select_recommendation_config(
            tenant, str(experience_id) if experience_id else None
        )
        k_override = payload.get("k")
        if k_override is not None:
            if isinstance(k_override, bool) or not isinstance(k_override, (int, float)):
                raise StateError("k must be an integer in [1, 100]", 422)
            k_value = int(k_override)
            if k_value < 1 or k_value > 100:
                raise StateError("k must be an integer in [1, 100]", 422)
            config = replace(config, k=k_value, top_k_retrieve=max(config.top_k_retrieve, k_value))
        exclude_ids = payload.get("exclude_item_ids") or []
        if not isinstance(exclude_ids, (list, tuple)) or len(exclude_ids) > 1000:
            raise StateError("exclude_item_ids must be a list of at most 1000 item ids", 422)
        try:
            exclude_clean = [int(item) for item in exclude_ids]
        except (TypeError, ValueError) as exc:
            raise StateError("exclude_item_ids must contain integers", 422) from exc
        if any(item < 0 for item in exclude_clean):
            raise StateError("exclude_item_ids must be non-negative", 422)
        if exclude_clean:
            config = replace(
                config,
                hard_constraints=replace(
                    config.hard_constraints,
                    exclude_item_ids=tuple(
                        sorted(set(config.hard_constraints.exclude_item_ids) | set(exclude_clean))
                    ),
                ),
            )
        context_raw = payload.get("context_features") or {}
        if not isinstance(context_raw, Mapping) or len(context_raw) > 64:
            raise StateError("context_features must be a mapping with at most 64 keys", 422)
        context: dict[str, Any] = {}
        for key, value in context_raw.items():
            if not isinstance(key, str) or not key.strip() or len(key) > 64:
                raise StateError("context_features keys must be non-empty strings", 422)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StateError("context_features values must be finite numbers", 422)
            if not np.isfinite(float(value)):
                raise StateError("context_features values must be finite numbers", 422)
            context[key] = float(value)
        session_id = payload.get("session_id")
        if session_id is not None and (not isinstance(session_id, str) or len(session_id) > 128):
            raise StateError("session_id must be a string of at most 128 characters", 422)
        with tenant.lock:
            model = self._recommendation_model_provenance(tenant)
            catalog = self._recommendation_catalog_items(tenant)
            events = self._recommendation_events(tenant, include_logged_impressions=False)
            contract = tenant.contract
        contract_reference = {
            "feature_contract_hash": contract.contract_hash if contract is not None else None,
            "feature_contract_version": contract.version if contract is not None else None,
        }
        if not catalog:
            now = time.time()
            response: dict[str, Any] = {
                "request_id": f"rec_{uuid.uuid4().hex[:12]}",
                "experience_id": config.experience_id or None,
                "user_id": user_id,
                "k": config.k,
                "items": [],
                "source_contributions": [],
                "funnel": [
                    {"stage": "eligible_catalog", "count": 0},
                    {"stage": "slate", "count": 0},
                ],
                "latency_ms": 0.0,
                "model": model,
                "fallback": True,
                "constraints_applied": ["empty_catalog"],
                "as_of_ts": now,
                "prediction_note": "Catalog is empty; add catalog items before requesting recommendations.",
            }
            response["decision_record"] = build_recommendation_decision_record(
                tenant_id=tenant.tenant_id,
                project_id=tenant.tenant_id,
                response=response,
                experience_config=config.to_dict(),
                feature_contract=contract_reference,
                produced_at=now,
                execution_status="fallback",
                context_features=context,
            )
            with self._tenant_write_scope(tenant):
                tenant.recommendation_last_preview = {
                    "funnel": response["funnel"],
                    "source_contributions": [],
                    "at": now,
                }
                self._record_pg_decision(
                    tenant,
                    decision_id=str(response["request_id"]),
                    user_id=user_id,
                    decision_ts=float(now),
                    policy=str(config.template_id or "preview"),
                    response=response,
                    action="recommendation.preview",
                    execution_status="fallback",
                )
            return response
        engine = self._recommendation_engine_for(tenant, config, model)
        result = engine.recommend(
            user_id,
            events,
            session_id=session_id,
            context_features=context,
            anonymous=user_id.lower() in {"anonymous", "guest", ""},
            config=config,
        )
        result_dict = result.to_dict()
        items = []
        for raw_item in result_dict["items"]:
            items.append(
                {
                    "item_id": raw_item["item_id"],
                    "rank": raw_item["rank"],
                    "score": raw_item["score"],
                    "base_score": raw_item["base_score"],
                    "retrieval_score": raw_item["retrieval_score"],
                    "score_components": raw_item["components"],
                    "contributions": raw_item["contributions"],
                    "source": raw_item["source"],
                    "explanation": raw_item["explanation"],
                    "categories": raw_item["categories"],
                    "seller": raw_item["seller"],
                    "price": raw_item["price"],
                    "sponsored": raw_item["sponsored"],
                    "novelty": raw_item["novelty"],
                    "reasons": raw_item["reasons"],
                }
            )
        funnel = [
            {"stage": str(stage), "count": int(count)}
            for stage, count in result_dict["funnel"].items()
        ]
        source_contributions = [
            {
                "source": str(row.get("source", "unknown")),
                "candidates": int(row.get("candidates", 0)),
                "selected": int(row.get("selected", 0)),
                "share": float(row.get("share", 0.0)),
            }
            for row in result_dict["source_contributions"]
        ]
        response = {
            "request_id": result_dict["request_id"],
            "experience_id": result_dict.get("experience_id") or config.experience_id or None,
            "user_id": result_dict["user_id"],
            "k": config.k,
            "items": items,
            "source_contributions": source_contributions,
            "funnel": funnel,
            "latency_ms": result_dict["latency_ms"],
            "model": model,
            "fallback": bool(result_dict["fallback"]),
            "constraints_applied": list(result_dict["constraints_applied"]),
            "personalization_mode": result_dict["personalization_mode"],
            "cold_start": bool(result_dict["cold_start"]),
            "catalog_size": result_dict["catalog_size"],
            "as_of_ts": result_dict["as_of_ts"],
            "prediction_note": result_dict["prediction_note"],
            "retrieval_pool_size": result_dict.get("retrieval_pool_size"),
            "retrieval_index_version": result_dict.get("retrieval_index_version"),
        }
        response["decision_record"] = build_recommendation_decision_record(
            tenant_id=tenant.tenant_id,
            project_id=tenant.tenant_id,
            response=response,
            experience_config=config.to_dict(),
            feature_contract=contract_reference,
            produced_at=time.time(),
            execution_status="preview_only",
            context_features=context,
        )
        with self._tenant_write_scope(tenant):
            preview_at = time.time()
            tenant.recommendation_last_preview = {
                "funnel": funnel,
                "source_contributions": source_contributions,
                "at": preview_at,
            }
            self._record_pg_decision(
                tenant,
                decision_id=str(response["request_id"]),
                user_id=user_id,
                decision_ts=float(response.get("as_of_ts") or preview_at),
                policy=str(config.template_id or "preview"),
                response=response,
                action="recommendation.preview",
                execution_status="preview_only",
            )
        add_counter("causalstream.recommendation.preview.requests", 1)
        return response

    @staticmethod
    def _adapt_recommendation_evaluation(result: Mapping[str, Any]) -> dict[str, Any]:
        quality_raw = dict(result.get("quality") or {})
        calibration = dict(quality_raw.pop("calibration", {}) or {})
        metrics = dict(quality_raw)
        metrics["calibration_ece"] = calibration.get("ece")
        metrics["log_loss"] = calibration.get("log_loss")
        metrics["brier"] = calibration.get("brier")
        baselines_raw = dict(result.get("baselines") or {})
        popularity = dict(baselines_raw.get("popularity") or {})
        cosine = dict(baselines_raw.get("cosine") or {})
        baselines: dict[str, Any] = {
            "popularity_ndcg_at_k": popularity.get("ndcg_at_k"),
            "cosine_ndcg_at_k": cosine.get("ndcg_at_k"),
            "popularity_mrr": popularity.get("mrr"),
            "cosine_mrr": cosine.get("mrr"),
        }
        business_raw = dict(result.get("business") or {})
        observed = dict(business_raw.get("observed") or {})
        business = {
            "impressions": int(observed.get("impressions", 0)),
            "clicks": int(observed.get("clicks", 0)),
            "conversions": int(observed.get("conversions", 0)),
            "revenue": float(observed.get("revenue", 0.0)),
            "ctr": float(observed.get("ctr", 0.0)),
            "conversion_rate": float(observed.get("conversion_rate", 0.0)),
            "note": (
                "Observed logged outcomes only. Incremental revenue or lift is not identified "
                "from these counts; use causal OPE or a controlled experiment."
            ),
        }
        evaluated = int(result.get("users_evaluated", 0)) > 0
        quality = {
            "evaluated": evaluated,
            "metrics": metrics,
            "baselines": baselines,
            "retrieval": dict(result.get("retrieval") or {}),
            "business": business,
            "users_evaluated": int(result.get("users_evaluated", 0)),
            "users_available": int(result.get("users_available", 0)),
        }
        return {
            "quality": quality,
            "business": business,
            "quality_metrics": metrics,
            "baselines": baselines,
            "retrieval": dict(result.get("retrieval") or {}),
            "assumptions": list(result.get("assumptions") or []),
            "limitations": list(result.get("limitations") or []),
            "evidence_status": str(result.get("evidence_status") or "OBSERVED_OFFLINE"),
            "evaluated": evaluated,
        }

    def _evaluate_recommendations_impl(
        self,
        tenant: TenantState,
        payload: Mapping[str, Any],
        *,
        record_audit: bool,
        actor: str,
    ) -> dict[str, Any]:
        experience_id = payload.get("experience_id")
        config = self._select_recommendation_config(
            tenant, str(experience_id) if experience_id else None
        )
        k_override = payload.get("k")
        if k_override is not None:
            if isinstance(k_override, bool):
                raise StateError("k must be an integer in [1, 50]", 422)
            try:
                k_value = int(k_override)
            except (TypeError, ValueError) as exc:
                raise StateError("k must be an integer in [1, 50]", 422) from exc
            if k_value < 1 or k_value > 50:
                raise StateError("k must be an integer in [1, 50]", 422)
            config = replace(config, k=k_value, top_k_retrieve=max(config.top_k_retrieve, k_value))
        max_users_raw = payload.get("max_users", 100)
        if isinstance(max_users_raw, bool):
            raise StateError("max_users must be an integer in [1, 500]", 422)
        try:
            max_users = int(max_users_raw)
        except (TypeError, ValueError) as exc:
            raise StateError("max_users must be an integer in [1, 500]", 422) from exc
        if max_users < 1 or max_users > 500:
            raise StateError("max_users must be an integer in [1, 500]", 422)
        with tenant.lock:
            catalog = self._recommendation_catalog_items(tenant)
            events = self._recommendation_events(tenant)
            model = self._recommendation_model_provenance(tenant)
        if not catalog:
            raise StateError(
                "Catalog is empty; add catalog items before evaluating recommendations", 422
            )
        engine = self._recommendation_engine_for(tenant, config, model)
        result = engine.evaluate(
            events,
            k=config.k,
            max_users=max_users,
            evidence_status="OBSERVED_OFFLINE" if events else "NO_INTERACTIONS",
            config=config,
        )
        adapted = self._adapt_recommendation_evaluation(result)
        now = time.time()
        report_id = f"rpe_{uuid.uuid4().hex[:12]}"
        report: dict[str, Any] = {
            "report_id": report_id,
            "tenant_id": tenant.tenant_id,
            "experience_id": config.experience_id or None,
            "status": adapted["evidence_status"],
            "quality": adapted["quality"],
            "business": adapted["business"],
            "assumptions": adapted["assumptions"],
            "limitations": adapted["limitations"],
            "k": config.k,
            "users_evaluated": adapted["quality"]["users_evaluated"],
            "users_available": adapted["quality"]["users_available"],
            "model": model,
            "generated_at": now,
        }
        if not report["quality"]["evaluated"]:
            report["limitations"] = [
                "No positive interaction events are available yet; quality metrics are zero "
                "placeholders and must not be interpreted as performance.",
                *report["limitations"],
            ]
        with self._tenant_write_scope(tenant):
            tenant.recommendation_last_evaluation = report
            if record_audit:
                entry = self.audit(
                    actor=actor,
                    action="recommendation.evaluate",
                    tenant_id=tenant.tenant_id,
                    resource=f"recommendation_report:{report_id}",
                    detail={
                        "report_id": report_id,
                        "experience_id": report["experience_id"],
                        "users_evaluated": report["users_evaluated"],
                        "k": config.k,
                        "status": report["status"],
                    },
                    persist=False,
                )
                report["audit_id"] = entry["id"]
        return report

    def evaluate_recommendations(
        self,
        tenant_id: str,
        payload: Mapping[str, Any],
        *,
        actor: str = "customer",
    ) -> dict[str, Any]:
        """Evaluate recommendation quality on temporal holdout interactions."""
        tenant = self.get_tenant(tenant_id)
        return self._evaluate_recommendations_impl(tenant, payload, record_audit=True, actor=actor)

    def recommendations_overview(self, tenant_id: str) -> dict[str, Any]:
        """Return recommendation templates, experiences, onboarding workflow and quality."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            model = self._recommendation_model_provenance(tenant)
            catalog = self._recommendation_catalog_items(tenant)
            events = self._recommendation_events(tenant, include_logged_impressions=False)
            experiences = [dict(record) for record in tenant.recommendation_experiences]
            active = dict(experiences[-1]) if experiences else None
            last_preview = dict(tenant.recommendation_last_preview or {})
            last_eval = tenant.recommendation_last_evaluation
        categories: set[str] = set()
        cold_start_candidates = 0
        for item in catalog:
            meta = item.get("metadata") or {}
            raw_categories = item.get("categories", item.get("category", meta.get("categories")))
            if isinstance(raw_categories, str):
                raw_categories = [raw_categories]
            if isinstance(raw_categories, (list, tuple)):
                categories.update(str(cat) for cat in raw_categories)
            if bool(meta.get("available", True)) and bool(meta.get("eligible", True)):
                cold_start_candidates += 1
        config = (
            self._recommendation_config_from_record(active)
            if active is not None
            else build_experience_config("homepage_personalization")
        )
        if catalog and (not last_preview or time.time() - float(last_preview.get("at", 0)) > 300):
            try:
                engine = self._recommendation_engine_for(tenant, config, model)
                preview = engine.recommend("__overview__", events, anonymous=True, config=config)
                preview_dict = preview.to_dict()
                last_preview = {
                    "funnel": [
                        {"stage": str(stage), "count": int(count)}
                        for stage, count in preview_dict["funnel"].items()
                    ],
                    "source_contributions": [
                        {
                            "source": str(row.get("source", "unknown")),
                            "candidates": int(row.get("candidates", 0)),
                            "selected": int(row.get("selected", 0)),
                            "share": float(row.get("share", 0.0)),
                        }
                        for row in preview_dict["source_contributions"]
                    ],
                }
            except (ValueError, StateError):
                last_preview = {}
        evaluation: dict[str, Any] | None = None
        if catalog and events:
            if last_eval is not None and time.time() - float(last_eval.get("generated_at", 0)) < 30:
                evaluation = last_eval
            else:
                try:
                    evaluation = self._evaluate_recommendations_impl(
                        tenant, {"max_users": 50}, record_audit=False, actor="system"
                    )
                except (ValueError, StateError):
                    evaluation = None
        if evaluation is not None:
            quality = dict(evaluation["quality"])
        else:
            quality = {
                "evaluated": False,
                "metrics": {},
                "baselines": {},
                "retrieval": {},
                "business": {
                    "impressions": 0,
                    "clicks": 0,
                    "conversions": 0,
                    "revenue": 0.0,
                    "ctr": None,
                    "conversion_rate": None,
                    "note": "No observed interactions yet. Incremental impact requires OPE or a controlled experiment.",
                },
            }
        stage = tenant.rollout.stage.value
        current_versions = self._policy_versions_snapshot(tenant)
        approved_roles = [
            role
            for role in ("baseline", "candidate")
            if current_versions.get(role) is not None
            and current_versions[role].get("status") == "approved"  # type: ignore[union-attr]
        ]
        workflow = [
            {
                "step": "catalog",
                "title": "Connect catalog and item understanding",
                "status": "complete" if catalog else "action_required",
                "detail": (
                    f"{len(catalog)} items and {len(categories)} categories are ready."
                    if catalog
                    else "Add catalog items with embeddings and metadata in Features & Streams."
                ),
            },
            {
                "step": "interactions",
                "title": "Capture interaction and feedback data",
                "status": "complete" if events else ("action_required" if catalog else "pending"),
                "detail": (
                    f"{len(events)} point-in-time interaction events are available."
                    if events
                    else "Send rank traffic and impression, click or conversion events."
                ),
            },
            {
                "step": "experience",
                "title": "Define a recommendation experience",
                "status": "complete"
                if experiences
                else ("action_required" if catalog else "pending"),
                "detail": (
                    f"{len(experiences)} saved experience(s); active: {active['name']}."
                    if active is not None
                    else "Choose a template and save objectives, retrieval and constraints."
                ),
            },
            {
                "step": "evaluation",
                "title": "Evaluate quality against baselines",
                "status": "complete"
                if quality.get("evaluated")
                else ("action_required" if events and catalog else "pending"),
                "detail": (
                    "Temporal holdout evaluation is available; review assumptions and limits."
                    if quality.get("evaluated")
                    else "Run an evaluation after interaction events exist."
                ),
            },
            {
                "step": "approval",
                "title": "Approve the serving policy",
                "status": "complete"
                if len(approved_roles) >= 2
                else ("action_required" if experiences else "pending"),
                "detail": (
                    "Baseline and candidate policy versions are approved."
                    if len(approved_roles) >= 2
                    else "Register and approve policy versions in Rankers & Retrieval."
                ),
            },
            {
                "step": "rollout",
                "title": "Deploy and measure outcomes",
                "status": "complete" if stage not in {"shadow", "rolled_back"} else "pending",
                "detail": (
                    f"Rollout stage: {stage}. Compare observed outcomes through OPE or an experiment."
                    if stage not in {"shadow", "rolled_back"}
                    else "Promote with a passing OPE gate after approval; shadow traffic is active."
                ),
            },
        ]
        return {
            "tenant_id": tenant_id,
            "templates": recommendation_templates(),
            "experiences": experiences,
            "active_experience": active,
            "catalog": {
                "items": len(catalog),
                "categories": len(categories),
                "cold_start_candidates": cold_start_candidates,
            },
            "workflow": workflow,
            "quality": quality,
            "funnel": list(last_preview.get("funnel", [])),
            "candidate_sources": list(last_preview.get("source_contributions", [])),
            "personalization_modes": [
                "global",
                "user",
                "session",
                "contextual",
                "item_to_item",
                "similar_user",
                "hybrid",
            ],
            "model": {
                "version": model["version"],
                "serving_artifact_digest": model["serving_artifact_digest"],
                "policy_version_id": model["policy_version_id"],
                "policy_name": model["policy_name"],
            },
            "generated_at": time.time(),
        }

    def analyze_experiment(
        self, tenant_id: str, payload: Mapping[str, Any], *, actor: str = "customer"
    ) -> dict[str, Any]:
        """Run experiment diagnostics and map validation errors to HTTP 422."""
        try:
            return self._analyze_experiment_impl(tenant_id, payload, actor=actor)
        except StateError:
            raise
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            raise StateError(str(exc), 422) from exc

    def _analyze_experiment_impl(
        self, tenant_id: str, payload: Mapping[str, Any], *, actor: str = "customer"
    ) -> dict[str, Any]:
        """Run SRM, sequential, CUPED, segment and switchback diagnostics for an experiment."""
        self.get_tenant(tenant_id)
        experiment_id = str(payload.get("experiment_id") or "experiment")
        if len(experiment_id) > 80:
            raise ValueError("experiment_id must be at most 80 characters")
        arms_raw = payload.get("arms") or {"control": 0.5, "treatment": 0.5}
        arms: dict[str, float]
        if isinstance(arms_raw, Mapping):
            arms = {str(k): float(v) for k, v in arms_raw.items()}
        elif isinstance(arms_raw, (list, tuple)):
            names = [str(v) for v in arms_raw]
            if not names or len(set(names)) != len(names):
                raise ValueError("arms names must be non-empty and unique")
            arms = {name: 1.0 / len(names) for name in names}
        else:
            raise ValueError("arms must be a mapping of weights or a list of names")
        alpha = float(payload.get("alpha", 0.05))
        srm_result: dict[str, Any] | None = None
        if payload.get("observed_counts") is not None:
            observed_raw = payload.get("observed_counts")
            if not isinstance(observed_raw, Mapping):
                raise ValueError("observed_counts must be an arm-to-count mapping")
            observed = {str(k): int(v) for k, v in observed_raw.items()}
            srm_result = result_to_dict(srm_diagnostic(observed, arms, alpha=min(alpha, 0.001)))
        sequential_result: dict[str, Any] | None = None
        missing = object()
        treatment = payload.get("treatment", missing)
        control = payload.get("control", missing)
        if treatment is not missing or control is not missing:
            if treatment is missing or control is missing:
                raise ValueError("treatment and control samples must be supplied together")
            seq_method_raw = str(payload.get("sequential_method") or "empirical_bernstein")
            if seq_method_raw not in {"empirical_bernstein", "msprt"}:
                raise ValueError("sequential_method must be empirical_bernstein or msprt")
            seq_method: Literal["empirical_bernstein", "msprt"] = (
                "empirical_bernstein" if seq_method_raw == "empirical_bernstein" else "msprt"
            )
            sequential_result = result_to_dict(
                sequential_analysis(
                    treatment,
                    control,
                    alpha=alpha,
                    method=seq_method,
                    threshold=float(payload.get("threshold", 0.0)),
                    value_min=float(payload.get("value_min", 0.0)),
                    value_max=float(payload.get("value_max", 1.0)),
                )
            )
        cuped_result: dict[str, Any] | None = None
        if all(
            payload.get(key) is not None
            for key in ("treatment", "control", "treatment_pre", "control_pre")
        ):
            cuped_result = result_to_dict(
                cuped_effect(
                    payload["treatment"],
                    payload["control"],
                    payload["treatment_pre"],
                    payload["control_pre"],
                    alpha=alpha,
                )
            )
        segments_result: dict[str, Any] | None = None
        if payload.get("segments") is not None:
            segments_raw = payload["segments"]
            if not isinstance(segments_raw, Mapping):
                raise ValueError("segments must map segment names to arms")
            correction_raw = str(payload.get("correction") or "holm")
            if correction_raw not in {"holm", "none"}:
                raise ValueError("correction must be holm or none")
            correction: Literal["holm", "none"] = "holm" if correction_raw == "holm" else "none"
            normalized_segments: dict[str, Any] = {}
            for name, value in segments_raw.items():
                if isinstance(value, Mapping):
                    if "treatment" not in value or "control" not in value:
                        raise ValueError(
                            "segment mappings must contain treatment and control samples"
                        )
                    normalized_segments[str(name)] = (value["treatment"], value["control"])
                else:
                    normalized_segments[str(name)] = value
            segments_result = result_to_dict(
                segment_regression_analysis(
                    normalized_segments,
                    alpha=alpha,
                    min_segment_size=int(payload.get("min_segment_size", 30)),
                    max_segment_regression=(
                        None
                        if payload.get("max_segment_regression") is None
                        else float(payload["max_segment_regression"])
                    ),
                    require_significance=bool(payload.get("require_significance", False)),
                    correction=correction,
                )
            )
        switchback_result: dict[str, Any] | None = None
        if payload.get("switchback") is not None:
            sb = payload["switchback"]
            if not isinstance(sb, Mapping):
                raise ValueError("switchback must be a mapping")
            switchback_result = result_to_dict(
                switchback_schedule(
                    experiment_id,
                    arms,
                    float(sb.get("block_size_s", 3600.0)),
                    int(sb.get("n_blocks", 4)),
                    salt=str(sb.get("salt", "")),
                    start_ts=float(sb.get("start_ts", 0.0)),
                )
            )
        design_result: dict[str, Any] | None = None
        if payload.get("baseline_rate") is not None and payload.get("mde_absolute") is not None:
            design = experiment_design(
                experiment_id,
                arms,
                float(payload["baseline_rate"]),
                float(payload["mde_absolute"]),
                alpha=alpha,
                power=float(payload.get("power", 0.8)),
                variance_reduction=float(payload.get("variance_reduction", 0.0)),
            )
            design_result = result_to_dict(design)
            workflow = experiment_validation_workflow(
                design,
                observed_counts=(
                    {str(k): int(v) for k, v in dict(payload["observed_counts"]).items()}
                    if isinstance(payload.get("observed_counts"), Mapping)
                    else None
                ),
            )
            design_result["workflow"] = result_to_dict(workflow)
        result = {
            "experiment_id": experiment_id,
            "srm": srm_result,
            "sequential": sequential_result,
            "cuped": cuped_result,
            "segments": segments_result,
            "switchback": switchback_result,
            "design": design_result,
            "generated_at": time.time(),
        }
        entry = self.audit(
            actor=actor,
            action="experiment.analyze",
            tenant_id=tenant_id,
            resource=f"experiment:{experiment_id}",
            detail={
                "experiment_id": experiment_id,
                "srm_status": srm_result.get("status") if srm_result else None,
                "sequential_decision": (
                    sequential_result.get("decision") if sequential_result else None
                ),
            },
        )
        result["audit_id"] = entry["id"]
        return result

    def ingestion_status(self, tenant_id: str) -> dict[str, Any]:
        """Return durable event log and feature history status for one tenant."""
        self.get_tenant(tenant_id)
        event_status: dict[str, Any] = (
            {"enabled": True, **self.durable_events.status(tenant_id)}
            if self.durable_events is not None
            else {"enabled": False, "reason": "CAUSALSTREAM_INGESTION_DB_PATH is not configured"}
        )
        feature_status: dict[str, Any] = (
            {"enabled": True, **self.durable_feature_history.status(tenant_id)}
            if self.durable_feature_history is not None
            else {
                "enabled": False,
                "reason": "CAUSALSTREAM_FEATURE_HISTORY_DB_PATH is not configured",
            }
        )
        outcome_status: dict[str, Any] = (
            {"enabled": True, **self.durable_outcomes.status(tenant_id)}
            if self.durable_outcomes is not None
            else {"enabled": False, "reason": "CAUSALSTREAM_OUTCOME_DB_PATH is not configured"}
        )
        return {
            "tenant_id": tenant_id,
            "event_log": event_status,
            "feature_history": feature_status,
            "outcome_log": outcome_status,
        }

    def outcome_attribution(
        self,
        tenant_id: str,
        *,
        decision_id: str | None = None,
        outcome_types: Sequence[str] | None = None,
        attribution_window_s: float = 86_400.0,
    ) -> dict[str, Any]:
        """Attribute durable outcomes to logged decisions by event time."""
        self.get_tenant(tenant_id)
        if self.durable_outcomes is None:
            raise StateError("Durable decision/outcome log is not configured", 409)
        if outcome_types is not None:
            unknown = sorted(set(outcome_types) - OUTCOME_TYPES)
            if unknown:
                raise StateError(f"Unsupported outcome_types: {unknown}", 422)
        try:
            return self.durable_outcomes.attribute_outcomes(
                tenant_id,
                decision_id=decision_id,
                outcome_types=outcome_types,
                attribution_window_s=attribution_window_s,
            )
        except (TypeError, ValueError) as exc:
            raise StateError(str(exc), 422) from exc

    def ingestion_dead_letters(
        self, tenant_id: str, *, scope: str = "events", limit: int = 100
    ) -> dict[str, Any]:
        """List durable dead-letter entries for events, features or outcome records."""
        self.get_tenant(tenant_id)
        if limit < 1 or limit > 1000:
            raise StateError("limit must be in [1, 1000]", 422)
        if scope == "events":
            if self.durable_events is None:
                raise StateError("Durable event log is not configured", 409)
            entries = self.durable_events.dead_letters(tenant_id, limit=limit)
        elif scope == "features":
            if self.durable_feature_history is None:
                raise StateError("Durable feature history is not configured", 409)
            entries = self.durable_feature_history.dead_letters(tenant_id, limit=limit)
        elif scope == "outcomes":
            if self.durable_outcomes is None:
                raise StateError("Durable decision/outcome log is not configured", 409)
            entries = self.durable_outcomes.dead_letters(tenant_id, limit=limit)
        else:
            raise StateError("scope must be 'events', 'features' or 'outcomes'", 422)
        return {
            "tenant_id": tenant_id,
            "scope": scope,
            "entries": entries,
            "count": len(entries),
        }

    def replay_ingestion_dead_letters(
        self,
        tenant_id: str,
        *,
        scope: str = "events",
        limit: int | None = None,
        actor: str = "tenant",
    ) -> dict[str, Any]:
        """Retry durable dead-letter entries and audit the operation."""
        self.get_tenant(tenant_id)
        try:
            if scope == "events":
                if self.durable_events is None:
                    raise StateError("Durable event log is not configured", 409)
                result = self.durable_events.replay_dead_letters(tenant_id, limit=limit)
            elif scope == "features":
                if self.durable_feature_history is None:
                    raise StateError("Durable feature history is not configured", 409)
                result = self.durable_feature_history.replay_dead_letters(tenant_id, limit=limit)
            elif scope == "outcomes":
                if self.durable_outcomes is None:
                    raise StateError("Durable decision/outcome log is not configured", 409)
                result = self.durable_outcomes.replay_dead_letters(tenant_id, limit=limit)
            else:
                raise StateError("scope must be 'events', 'features' or 'outcomes'", 422)
        except ValueError as exc:
            raise StateError(str(exc), 422) from exc
        failed = result.get("failed")
        entry = self.audit(
            actor=actor,
            action="ingestion.dead_letters.replay",
            tenant_id=tenant_id,
            resource=f"dead_letters:{scope}",
            detail={
                "scope": scope,
                "replayed": int(result.get("replayed", 0)),
                "failed": len(failed) if isinstance(failed, list) else 0,
                "limit": limit,
            },
        )
        return {
            "tenant_id": tenant_id,
            "scope": scope,
            **result,
            "audit_id": entry["id"],
        }

    def replay_ingested_events(
        self,
        tenant_id: str,
        *,
        consumer: str = "api",
        limit: int = 100,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Replay durable tenant events from a named consumer cursor."""
        self.get_tenant(tenant_id)
        if self.durable_events is None:
            raise StateError("Durable event log is not configured", 409)
        if not consumer or len(consumer) > 80:
            raise StateError("consumer must be 1-80 characters", 422)
        if limit < 1 or limit > 1000:
            raise StateError("limit must be in [1, 1000]", 422)
        events = self.durable_events.replay(tenant_id, consumer, limit=limit, reset=bool(reset))
        return {
            "tenant_id": tenant_id,
            "consumer": consumer,
            "events": events,
            "count": len(events),
        }

    def durable_feature_query(
        self,
        tenant_id: str,
        *,
        entity_id: str,
        as_of_ts: float,
        knowledge_ts: float | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Query durable bitemporal feature history with strict PIT semantics."""
        self.get_tenant(tenant_id)
        if self.durable_feature_history is None:
            raise StateError("Durable feature history is not configured", 409)
        result = self.durable_feature_history.query(
            tenant_id,
            entity_id,
            as_of_ts=float(as_of_ts),
            knowledge_ts=knowledge_ts,
            feature_names=feature_names,
        )
        return result

    @instrumented("causalstream.causal.ope_evaluate")
    def evaluate_ope_for_tenant(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run OPE, causal refutations and the promotion gate for a tenant."""
        tenant = self.get_tenant(tenant_id)
        raw_evidence_source = payload.get("evidence_source", "unspecified")
        if raw_evidence_source not in {
            "synthetic",
            "retrospective",
            "prospective",
            "unspecified",
        }:
            raise StateError(
                "evidence_source must be synthetic, retrospective, prospective or unspecified",
                422,
            )
        evidence_source = str(raw_evidence_source)
        input_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        causal_data = payload.get("causal_data")
        causal_result: dict[str, Any] | None = None
        refutations = payload.get("refutations")
        refutations_source: str | None = "caller" if refutations is not None else None
        if causal_data is not None:
            features = np.asarray(causal_data["features"], dtype=np.float64)
            treatment = np.asarray(causal_data["treatment"], dtype=np.float64)
            outcome = np.asarray(causal_data["outcome"], dtype=np.float64)
            spill = causal_data.get("spillover_treatment")
            raw_clusters = causal_data.get("cluster_ids")
            estimate = estimate_dml_cate(
                features,
                treatment,
                outcome,
                spillover_treatment=(
                    np.asarray(spill, dtype=np.float64) if spill is not None else None
                ),
                seed=int(payload.get("seed", 42)),
                cluster_ids=raw_clusters,
            )
            causal_result = {
                "ate": estimate.ate,
                "ate_se": estimate.ate_se,
                "ate_ci_low": estimate.ate_ci_low,
                "ate_ci_high": estimate.ate_ci_high,
                "n_clusters": estimate.n_clusters,
                "placebo_ate": estimate.placebo_ate,
                "random_common_cause_ate": estimate.random_common_cause_ate,
                "subset_ate": estimate.subset_ate,
                "refutation_passed": estimate.refutation_passed,
                "auuc": uplift_auuc(treatment, outcome, estimate.cate),
                "qini": qini_coefficient(treatment, outcome, estimate.cate),
            }
            # Server-computed refutations always win; caller booleans cannot override causal data.
            refutations = {
                "placebo_passed": abs(estimate.placebo_ate) < max(0.15, 0.25 * abs(estimate.ate)),
                "rcc_passed": abs(estimate.random_common_cause_ate - estimate.ate)
                < max(0.15, 0.25 * abs(estimate.ate)),
                "subset_passed": abs(estimate.subset_ate - estimate.ate)
                < max(0.20, 0.35 * abs(estimate.ate)),
            }
            refutations_source = "computed"
        elif refutations is not None and self.require_computed_refutations:
            # Strict deployments accept causal refutations only from server-computed DML.
            refutations = None
            refutations_source = "rejected_caller"
        n_rows = len(payload["rewards"])
        legacy_predicted = payload.get("predicted_rewards")
        target_explicit = payload.get("target_predicted_rewards")
        logged_explicit = payload.get("logged_predicted_rewards")
        if target_explicit is None and logged_explicit is None and legacy_predicted is None:
            raise StateError(
                "predicted_rewards or both target_predicted_rewards and "
                "logged_predicted_rewards are required",
                422,
            )
        if target_explicit is None and logged_explicit is not None and legacy_predicted is None:
            raise StateError(
                "target_predicted_rewards (or legacy predicted_rewards for the target "
                "direct value) is required with logged_predicted_rewards",
                422,
            )
        if target_explicit is not None and logged_explicit is None and legacy_predicted is None:
            raise StateError(
                "logged_predicted_rewards (or legacy predicted_rewards for the logged-action "
                "value) is required with target_predicted_rewards",
                422,
            )
        if legacy_predicted is None:
            # Both explicit two-model vectors are present; the legacy positional argument
            # is ignored for candidate estimation. Baseline fields are resolved separately.
            legacy_predicted = [0.0] * n_rows
        ope = evaluate_ope(
            rewards=payload["rewards"],
            propensities=payload["propensities"],
            predicted_rewards=legacy_predicted,
            action_match=payload.get("action_match"),
            target_predicted_rewards=payload.get("target_predicted_rewards"),
            logged_predicted_rewards=payload.get("logged_predicted_rewards"),
            baseline_predicted_rewards=payload.get("baseline_predicted_rewards"),
            baseline_target_predicted_rewards=payload.get("baseline_target_predicted_rewards"),
            baseline_logged_predicted_rewards=payload.get("baseline_logged_predicted_rewards"),
            baseline_action_match=payload.get("baseline_action_match"),
            baseline_value=payload.get("baseline_value"),
            clusters=payload.get("clusters"),
            spillover_matrix=payload.get("spillover_matrix"),
            clip_min=float(payload.get("clip_min", 0.05)),
            clip_max=float(payload.get("clip_max", 1.0)),
            shrinkage=float(payload.get("shrinkage", 10.0)),
            n_bootstrap=int(payload.get("n_bootstrap", 500)),
            confidence=float(payload.get("confidence", 0.95)),
            seed=int(payload.get("seed", 42)),
            support_floor=float(payload.get("support_floor", 0.01)),
            n_comparisons=int(payload.get("n_comparisons", 1)),
            switch_threshold=float(payload.get("switch_threshold", 10.0)),
            segments=payload.get("segments"),
            min_segment_size=int(payload.get("min_segment_size", 30)),
            strict_overlap=bool(payload.get("strict_overlap", False)),
            min_ess_fraction=(float(payload.get("min_ess_fraction", 0.0)) or 0.1),
        )
        ref_obj = (
            CausalRefutations(
                bool(refutations.get("placebo_passed", False)),
                bool(refutations.get("rcc_passed", False)),
                bool(refutations.get("subset_passed", False)),
            )
            if refutations is not None
            else None
        )
        pbm_result: dict[str, Any] | None = None
        pbm_payload = payload.get("position_bias")
        if pbm_payload is not None:
            clicks = np.asarray(pbm_payload["clicks_by_position"], dtype=np.float64)
            impressions = np.asarray(pbm_payload["impressions_by_position"], dtype=np.float64)
            pbm_model = fit_position_bias_model(
                clicks, impressions, p_min=float(pbm_payload.get("p_min", 0.05))
            )
            pbm_result = {
                "p_min": pbm_model.p_min,
                "examination": [round(float(v), 6) for v in pbm_model.examination],
                "raw_ctr": [round(float(v), 6) for v in clicks / impressions],
                "debiased_ctr": [
                    round(float(v), 6) for v in pbm_model.debias_clicks(clicks, impressions)
                ],
                "ipw_weights": [
                    round(float(v), 6) for v in pbm_model.ipw_weights(np.arange(pbm_model.length))
                ],
            }
        effective_baseline = payload.get("baseline_value")
        if effective_baseline is None and "dros" in ope.paired:
            effective_baseline = ope.paired["dros"].baseline_value
        with tenant.lock:
            baseline_version = self._current_role_policy_version(tenant, "baseline")
            candidate_version = self._current_role_policy_version(tenant, "candidate")
            policy_versions_snapshot = {
                "baseline": baseline_version.as_dict() if baseline_version is not None else None,
                "candidate": candidate_version.as_dict() if candidate_version is not None else None,
            }
            target_role = self._target_serving_role(tenant)
            serving_model_version, serving_artifact_digest = self._role_artifact_binding(
                tenant, target_role, verify=True
            )
            contract_obj = tenant.contract
            contract_snapshot = (
                {**contract_obj.canonical_payload(), "short_hash": contract_obj.short_hash}
                if contract_obj is not None
                else None
            )
            logs_summary = {
                "logged_decisions": len(tenant.logger),
                "dropped": tenant.logger.dropped,
                "completed_rows": len(tenant.logger.export_rows(tenant_id)),
            }
            evaluation_context = {
                "rollout_stage": tenant.rollout.stage.value,
                "traffic_fraction": tenant.rollout.traffic_fraction,
                "baseline_policy": tenant.rollout.baseline_policy,
                "candidate_policy": tenant.rollout.candidate_policy,
                "feature_contract": contract_snapshot,
                "serving_model": "two_stage_causal_numpy_reranker",
                "model_version": serving_model_version,
                "serving_artifact_digest": serving_artifact_digest,
                "policy_versions": policy_versions_snapshot,
                "approval_required": self.require_policy_approval,
                "exploration_logs": logs_summary,
            }
        gate = evaluate_promotion_gate(
            ope,
            baseline_value=effective_baseline,
            refutations=ref_obj,
            ece=payload.get("ece"),
            ece_threshold=float(payload.get("ece_threshold", 0.15)),
            min_ess=float(payload.get("min_ess", 100.0)),
            min_ci_gain=float(payload.get("min_ci_gain", 0.0)),
            min_practical_gain=(
                float(payload["min_practical_gain"])
                if payload.get("min_practical_gain") is not None
                else None
            ),
            max_support_violation_fraction=float(
                payload.get("max_support_violation_fraction", 0.01)
            ),
            max_weight_threshold=float(payload.get("max_weight_threshold", 100.0)),
            min_overlap_fraction=float(payload.get("min_overlap_fraction", 0.5)),
            min_action_coverage=float(payload.get("min_action_coverage", 0.05)),
            min_ess_fraction=float(payload.get("min_ess_fraction", 0.0)),
            max_segment_regression=(
                float(payload["max_segment_regression"])
                if payload.get("max_segment_regression") is not None
                else None
            ),
        )
        if self.require_policy_approval:
            baseline_ok = baseline_version is not None and baseline_version.status == "approved"
            candidate_ok = candidate_version is not None and candidate_version.status == "approved"
            baseline_detail = (
                f"{baseline_version.version_id} ({baseline_version.status})"
                if baseline_version is not None
                else "missing"
            )
            candidate_detail = (
                f"{candidate_version.version_id} ({candidate_version.status})"
                if candidate_version is not None
                else "missing"
            )
            checks = list(gate.checks) + [
                GateCheck(
                    name="policy_approval",
                    passed=baseline_ok and candidate_ok,
                    detail=f"baseline={baseline_detail}; candidate={candidate_detail}",
                )
            ]
            failed_checks = [check.name for check in checks if not check.passed]
            gate = PromotionGateResult(
                passed=not failed_checks, checks=checks, failed_checks=failed_checks
            )
        policy_version_ids = {
            "baseline": baseline_version.version_id if baseline_version is not None else None,
            "candidate": candidate_version.version_id if candidate_version is not None else None,
        }
        policy_version_digests = {
            "baseline": baseline_version.version_digest if baseline_version is not None else None,
            "candidate": candidate_version.version_digest
            if candidate_version is not None
            else None,
        }
        report_id = f"ope_{uuid.uuid4().hex[:12]}"
        contract_hash = tenant.contract.short_hash if tenant.contract else None
        policy_snapshot = {
            "baseline": tenant.policies[tenant.rollout.baseline_policy].as_dict()
            if tenant.rollout.baseline_policy in tenant.policies
            else None,
            "candidate": tenant.policies[tenant.rollout.candidate_policy].as_dict()
            if tenant.rollout.candidate_policy in tenant.policies
            else None,
        }
        report = {
            "report_id": report_id,
            "tenant_id": tenant_id,
            "timestamp": time.time(),
            "time": _utc_iso(),
            "evidence_source": evidence_source,
            "candidate_policy": tenant.rollout.candidate_policy,
            "baseline_policy": tenant.rollout.baseline_policy,
            "catalog_size": len(tenant.catalog),
            "feature_contract_hash": contract_hash,
            "input_digest": input_digest,
            "evaluator_version": __version__,
            "serving_model": "two_stage_causal_numpy_reranker",
            "model_version": serving_model_version,
            "serving_artifact_digest": serving_artifact_digest,
            "evaluation_context": evaluation_context,
            "rollout_stage": tenant.rollout.stage.value,
            "policy_snapshot": policy_snapshot,
            "policy_versions": policy_versions_snapshot,
            "approval_required": self.require_policy_approval,
            "baseline_value": effective_baseline,
            "min_ess": float(payload.get("min_ess", 100.0)),
            "min_ess_fraction": float(payload.get("min_ess_fraction", 0.0)),
            "max_segment_regression": (
                float(payload["max_segment_regression"])
                if payload.get("max_segment_regression") is not None
                else None
            ),
            "min_segment_size": int(payload.get("min_segment_size", 30)),
            "switch_threshold": float(payload.get("switch_threshold", 10.0)),
            "segments_supplied": payload.get("segments") is not None,
            "min_practical_gain": payload.get("min_practical_gain"),
            "max_support_violation_fraction": float(
                payload.get("max_support_violation_fraction", 0.01)
            ),
            "max_weight_threshold": float(payload.get("max_weight_threshold", 100.0)),
            "min_overlap_fraction": float(payload.get("min_overlap_fraction", 0.5)),
            "min_action_coverage": float(payload.get("min_action_coverage", 0.05)),
            "ece": payload.get("ece"),
            "ece_threshold": float(payload.get("ece_threshold", 0.15)),
            "ope": ope.as_dict(),
            "gate": {
                **gate.as_dict(),
                "model_version": serving_model_version,
                "serving_artifact_digest": serving_artifact_digest,
            },
            "refutations_source": refutations_source,
            "refutations": None
            if ref_obj is None
            else {
                "placebo_passed": ref_obj.placebo_passed,
                "rcc_passed": ref_obj.rcc_passed,
                "subset_passed": ref_obj.subset_passed,
            },
            "position_bias": pbm_result,
            "causal": causal_result,
        }
        report["explanation"] = explain_ope_report(report)
        audit_entry = self.audit(
            actor="tenant",
            action="ope.evaluate",
            tenant_id=tenant_id,
            resource=f"report:{report_id}",
            detail={
                "passed": gate.passed,
                "failed_checks": gate.failed_checks,
                "ess": round(ope.ess, 2),
                "ess_fraction": round(ope.ess_fraction, 4),
                "input_digest": input_digest,
                "segments": len(ope.segments),
            },
            persist=False,
        )
        report["audit_id"] = audit_entry["id"]
        with tenant.lock:
            tenant.ope_reports.append(report)
            tenant.last_gate = {
                "passed": gate.passed,
                "report_id": report_id,
                "timestamp": report["timestamp"],
                "failed_checks": list(gate.failed_checks),
                "candidate_policy": tenant.rollout.candidate_policy,
                "baseline_policy": tenant.rollout.baseline_policy,
                "catalog_size": len(tenant.catalog),
                "feature_contract_hash": contract_hash,
                "input_digest": input_digest,
                "audit_id": audit_entry["id"],
                "policy_version_ids": policy_version_ids,
                "policy_version_digests": policy_version_digests,
                "model_version": serving_model_version,
                "serving_artifact_digest": serving_artifact_digest,
                "approval_required": self.require_policy_approval,
            }
            tenant.usage.increment("ope_evaluations", 1)
        # The audit entry is written before the report/gate update; persist both now.
        self._persist_snapshot()
        return report

    @instrumented("causalstream.causal.slate_ope_evaluate")
    def evaluate_slate_ope_for_tenant(
        self,
        tenant_id: str,
        payload: Mapping[str, Any],
        *,
        actor: str = "tenant",
    ) -> dict[str, Any]:
        """Run advisory slate-level OPE with input provenance and an audit entry.

        Slate OPE uses caller-supplied behavior/target propensities and optional
        direct-method control variates. It does not modify the stored promotion
        gate or authorize rollout advancement.
        """
        tenant = self.get_tenant(tenant_id)
        input_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        result = evaluate_slate_ope(
            slates=payload["slates"],
            rewards=payload["rewards"],
            pscore_item_position=payload.get("pscore_item_position"),
            target_pscore_item_position=payload.get("target_pscore_item_position"),
            pscore_cascade=payload.get("pscore_cascade"),
            target_pscore_cascade=payload.get("target_pscore_cascade"),
            q_hat_observed=payload.get("q_hat_observed"),
            expected_q_hat_target=payload.get("expected_q_hat_target"),
            clip_min=float(payload.get("clip_min", 0.0)),
            clip_max=(float(payload["clip_max"]) if payload.get("clip_max") is not None else None),
            n_bootstrap=int(payload.get("n_bootstrap", 500)),
            confidence=float(payload.get("confidence", 0.95)),
            seed=int(payload.get("seed", 42)),
        )
        with tenant.lock:
            baseline_version = self._current_role_policy_version(tenant, "baseline")
            candidate_version = self._current_role_policy_version(tenant, "candidate")
            policy_versions = {
                "baseline": baseline_version.as_dict() if baseline_version is not None else None,
                "candidate": (
                    candidate_version.as_dict() if candidate_version is not None else None
                ),
            }
        report_id = f"sope_{uuid.uuid4().hex[:12]}"
        timestamp = time.time()
        audit_entry = self.audit(
            actor=actor,
            action="ope.slate_evaluate",
            tenant_id=tenant_id,
            resource=f"slate_report:{report_id}",
            detail={
                "input_digest": input_digest,
                "slate_count": result["slate_count"],
                "slate_length": result["slate_length"],
                "available_estimators": result["available_estimators"],
                "warnings": result["warnings"],
                "advisory_only": True,
            },
        )
        result.update(
            {
                "report_id": report_id,
                "tenant_id": tenant_id,
                "timestamp": timestamp,
                "time": _utc_iso(timestamp),
                "evaluator_version": __version__,
                "input_digest": input_digest,
                "policy_versions": policy_versions,
                "approval_required": self.require_policy_approval,
                "advisory_only": True,
                "audit_id": audit_entry["id"],
            }
        )
        return result

    def ope_evidence_bundle(self, tenant_id: str, report_id: str) -> dict[str, Any]:
        """Return an audit-ready evidence bundle for one stored OPE report.

        The evaluation context (rollout stage, contract, serving model/artifact digest,
        policy versions and log counts) is captured when the report is evaluated and stored
        with it, so repeated reads remain byte-identical after unrelated ranking, logging or
        rollout traffic. Only the scoped audit trail is read live; it grows only when a
        lifecycle event explicitly bound to this report (such as a rollout advance) occurs.
        """
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            report = next(
                (r for r in reversed(tenant.ope_reports) if r.get("report_id") == report_id),
                None,
            )
            if report is None:
                raise ResourceNotFound(f"OPE report {report_id!r} not found")
            stored_context = report.get("evaluation_context")
            if isinstance(stored_context, Mapping):
                evaluation_context = dict(stored_context)
            else:
                # Legacy reports created before evaluation-context freezing: use only
                # immutable report fields (and no live counters) so unrelated activity
                # cannot change the signed digest.
                evaluation_context = {
                    "rollout_stage": report.get("rollout_stage"),
                    "traffic_fraction": None,
                    "baseline_policy": report.get("baseline_policy"),
                    "candidate_policy": report.get("candidate_policy"),
                    "feature_contract": None,
                    "serving_model": report.get("serving_model"),
                    "model_version": report.get("model_version"),
                    "serving_artifact_digest": report.get("serving_artifact_digest"),
                    "policy_versions": report.get("policy_versions"),
                    "approval_required": report.get("approval_required"),
                    "exploration_logs": None,
                    "legacy_report_without_frozen_context": True,
                }
        report_audit_id = report.get("audit_id")
        report_timestamp = float(report.get("timestamp") or 0.0)
        audit_trail: list[dict[str, Any]] = []
        for entry in self.audit_entries(tenant_id=tenant_id, limit=20_000):
            action = entry.get("action")
            detail = entry.get("detail")
            related = (
                (report_audit_id is not None and entry.get("id") == report_audit_id)
                or (action == "ope.evaluate" and entry.get("resource") == f"report:{report_id}")
                or (
                    action
                    in {
                        "policy.register",
                        "policy.approve",
                        "policy.reject",
                        "tenant.create",
                    }
                    and float(entry.get("timestamp") or 0.0) <= report_timestamp + 1.0
                )
                or (
                    action == "rollout.advance"
                    and isinstance(detail, dict)
                    and detail.get("report_id") == report_id
                )
            )
            if related:
                audit_trail.append(entry)
        audit_trail_complete = bool(
            (report_audit_id is None and audit_trail)
            or any(entry.get("id") == report_audit_id for entry in audit_trail)
        )
        bundle = {
            "tenant_id": tenant_id,
            "report_id": report_id,
            "generated_at": time.time(),
            "generated_time": _utc_iso(),
            "report": report,
            "binding": {
                "audit_id": report_audit_id,
                "candidate_policy": report.get("candidate_policy"),
                "baseline_policy": report.get("baseline_policy"),
                "catalog_size": report.get("catalog_size"),
                "feature_contract_hash": report.get("feature_contract_hash"),
                "policy_snapshot": report.get("policy_snapshot"),
                "policy_versions": report.get("policy_versions"),
                "approval_required": report.get("approval_required"),
                "input_digest": report.get("input_digest"),
                "serving_model": report.get("serving_model"),
                "model_version": report.get("model_version"),
                "serving_artifact_digest": report.get("serving_artifact_digest"),
                "evaluator_version": report.get("evaluator_version"),
                "rollout_stage": report.get("rollout_stage"),
            },
            "evaluation_context": evaluation_context,
            "exploration_logs": evaluation_context.get("exploration_logs"),
            "audit_trail": audit_trail,
            "audit_trail_complete": audit_trail_complete,
        }
        return sign_evidence_bundle_if_configured(bundle)

    def exploration_logs(self, tenant_id: str, limit: int = 500) -> dict[str, Any]:
        """Export completed exploration log rows for offline OPE."""
        tenant = self.get_tenant(tenant_id)
        rows = tenant.logger.export_rows(tenant_id)
        if limit > 0:
            rows = rows[-limit:]
        return {
            "tenant_id": tenant_id,
            "rows": rows,
            "count": len(rows),
            "logged_decisions": len(tenant.logger),
            "dropped": tenant.logger.dropped,
        }

    def ope_history(self, tenant_id: str, limit: int = 20) -> dict[str, Any]:
        """Return stored OPE reports and the latest promotion gate state."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            reports = list(tenant.ope_reports)[-max(1, int(limit)) :]
        return {"tenant_id": tenant_id, "reports": reports, "last_gate": tenant.last_gate}

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------

    def _gate_matches_current(self, tenant: TenantState) -> bool:
        """A gate is valid only for the exact policy version, catalog and contract state."""
        gate = tenant.last_gate
        if not isinstance(gate, dict) or gate.get("passed") is not True:
            return False
        contract_hash = tenant.contract.short_hash if tenant.contract else None
        if not (
            gate.get("candidate_policy") == tenant.rollout.candidate_policy
            and gate.get("baseline_policy") == tenant.rollout.baseline_policy
            and gate.get("catalog_size") == len(tenant.catalog)
            and gate.get("feature_contract_hash") == contract_hash
        ):
            return False
        baseline_version = self._current_role_policy_version(tenant, "baseline")
        candidate_version = self._current_role_policy_version(tenant, "candidate")
        if (
            gate.get("policy_version_ids") is not None
            or gate.get("policy_version_digests") is not None
            or self.require_policy_approval
        ):
            current_ids = {
                "baseline": baseline_version.version_id if baseline_version is not None else None,
                "candidate": candidate_version.version_id
                if candidate_version is not None
                else None,
            }
            current_digests = {
                "baseline": (
                    baseline_version.version_digest if baseline_version is not None else None
                ),
                "candidate": (
                    candidate_version.version_digest if candidate_version is not None else None
                ),
            }
            if (
                gate.get("policy_version_ids") != current_ids
                or gate.get("policy_version_digests") != current_digests
            ):
                return False
        if self.require_policy_approval:
            if baseline_version is None or baseline_version.status != "approved":
                return False
            if candidate_version is None or candidate_version.status != "approved":
                return False
        # Gates created by evaluate_ope bind the verified serving artifact actually in use
        # for the target role. Legacy hand-built gates without those keys remain readable;
        # once either key is present both must match the currently verified artifact.
        try:
            expected_version, expected_digest = self._role_artifact_binding(
                tenant, self._target_serving_role(tenant), verify=True
            )
        except StateError:
            return False
        legacy_unbound = "model_version" not in gate and "serving_artifact_digest" not in gate
        return legacy_unbound or (
            gate.get("model_version") == expected_version
            and gate.get("serving_artifact_digest") == expected_digest
        )

    def rollout_snapshot(self, tenant_id: str) -> dict[str, Any]:
        """Return the rollout stage, traffic share, history and gate readiness."""
        tenant = self.get_tenant(tenant_id)
        return self._rollout_snapshot_locked(tenant)

    def _rollout_snapshot_locked(self, tenant: TenantState) -> dict[str, Any]:
        """Build the rollout snapshot without re-entering the registry lock."""
        with tenant.lock:
            snap = tenant.rollout.snapshot()
            counts = dict(tenant.traffic_counts)
            snap["last_gate"] = tenant.last_gate
            snap["rollout_gate_ready"] = self._gate_matches_current(tenant)
            snap["traffic_health"] = {
                **sample_ratio_mismatch(
                    counts.get("baseline", 0),
                    counts.get("candidate", 0),
                    tenant.rollout.traffic_fraction,
                ),
                "assignment": "deterministic_sha256_user_bucket",
            }
            snap["policy_approval"] = self._policy_approval_status(tenant)
            return snap

    @instrumented("causalstream.rollout.advance")
    def advance_rollout(
        self, tenant_id: str, *, reason: str, actor: str = "tenant"
    ) -> dict[str, Any]:
        """Advance one rollout stage after verifying a fresh bound promotion gate."""
        tenant = self.get_tenant(tenant_id)
        if not reason or not reason.strip():
            raise StateError("reason is required", 422)
        with tenant.lock:
            gate = tenant.last_gate
            if gate is None or not self._gate_matches_current(tenant):
                raise PromotionBlockedError(
                    "Run POST /v1/ope/evaluate for the current candidate, baseline, "
                    "catalog and feature contract before advancing"
                )
            report_id = gate.get("report_id")
            transition = tenant.rollout.advance(gate=gate, reason=reason.strip(), actor=actor)
            # Each stage has its own traffic share, so SRM counts start fresh on transition.
            tenant.traffic_counts = {"baseline": 0, "candidate": 0}
            # One passing evaluation authorises one stage; the next stage needs a fresh gate.
            tenant.last_gate = None
        self.audit(
            actor=actor,
            action="rollout.advance",
            tenant_id=tenant_id,
            detail={
                "from": transition.from_stage,
                "to": transition.to_stage,
                "reason": reason.strip(),
                "report_id": report_id,
                "model_version": transition.model_version,
                "serving_artifact_digest": transition.serving_artifact_digest,
                "artifact_role": transition.artifact_role,
            },
        )
        return {
            "transition": transition.as_dict(),
            "rollout": self.rollout_snapshot(tenant_id),
        }

    @instrumented("causalstream.rollout.rollback")
    def rollback_rollout(
        self, tenant_id: str, *, reason: str, actor: str = "tenant"
    ) -> dict[str, Any]:
        """Roll back the candidate and route all traffic to baseline."""
        tenant = self.get_tenant(tenant_id)
        if not reason or not reason.strip():
            raise StateError("reason is required", 422)
        with tenant.lock:
            baseline_model_version, baseline_digest = self._role_artifact_binding(
                tenant, "baseline", verify=False
            )
            transition = tenant.rollout.rollback(
                reason=reason.strip(),
                actor=actor,
                model_version=baseline_model_version,
                serving_artifact_digest=baseline_digest,
            )
            tenant.traffic_counts = {"baseline": 0, "candidate": 0}
        self.audit(
            actor=actor,
            action="rollout.rollback",
            tenant_id=tenant_id,
            detail={
                "reason": reason.strip(),
                "model_version": baseline_model_version,
                "serving_artifact_digest": baseline_digest,
                "artifact_role": "baseline",
            },
        )
        return {
            "transition": None if transition is None else transition.as_dict(),
            "rollout": self.rollout_snapshot(tenant_id),
        }

    def reset_rollout(
        self, tenant_id: str, *, reason: str, actor: str = "tenant"
    ) -> dict[str, Any]:
        """Reset a rolled-back experiment to shadow using the current candidate."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            target_model_version, target_digest = self._role_artifact_binding(
                tenant, self._target_serving_role(tenant), verify=False
            )
            transition = tenant.rollout.reset_to_shadow(
                reason=reason,
                actor=actor,
                model_version=target_model_version,
                serving_artifact_digest=target_digest,
            )
            tenant.last_gate = None
            tenant.drift.reset()
            tenant.traffic_counts = {"baseline": 0, "candidate": 0}
        self.audit(
            actor=actor,
            action="rollout.reset_shadow",
            tenant_id=tenant_id,
            detail={
                "reason": reason,
                "model_version": target_model_version,
                "serving_artifact_digest": target_digest,
                "artifact_role": self._target_serving_role(tenant),
            },
        )
        return {
            "transition": None if transition is None else transition.as_dict(),
            "rollout": self.rollout_snapshot(tenant_id),
        }

    # ------------------------------------------------------------------
    # Overview and ops snapshots
    # ------------------------------------------------------------------

    @staticmethod
    def _activity_series(
        tenant: TenantState, buckets: int = 12, bucket_s: int = 300
    ) -> list[dict[str, Any]]:
        now = time.time()
        end = now
        start = end - buckets * bucket_s
        req_counts = [0] * buckets
        evt_counts = [0] * buckets
        for ts in list(tenant.activity_requests):
            idx = int((ts - start) // bucket_s)
            if 0 <= idx < buckets:
                req_counts[idx] += 1
        for ts in list(tenant.activity_events):
            idx = int((ts - start) // bucket_s)
            if 0 <= idx < buckets:
                evt_counts[idx] += 1
        return [
            {
                "bucket_start": start + i * bucket_s,
                "time": _utc_iso(start + i * bucket_s),
                "requests": req_counts[i],
                "events": evt_counts[i],
            }
            for i in range(buckets)
        ]

    def overview(self, tenant_id: str) -> dict[str, Any]:
        """Return the tenant dashboard snapshot for the Studio overview tab."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            last_report = tenant.ope_reports[-1] if tenant.ope_reports else None
            incremental_lift: float | None = None
            primary_estimator: str | None = None
            if last_report is not None:
                paired = last_report.get("ope", {}).get("paired", {})
                if isinstance(paired, dict) and paired.get("dros", {}).get("paired"):
                    incremental_lift = float(paired["dros"]["difference"])
                    primary_estimator = "dros_paired"
                elif last_report.get("baseline_value") is not None:
                    baseline = float(last_report["baseline_value"])
                    dros = last_report["ope"]["estimators"]["dros"]["value"]
                    incremental_lift = dros - baseline
                    primary_estimator = "dros"
            drift = tenant.drift.evaluate()
            return {
                "tenant_id": tenant.tenant_id,
                "name": tenant.name,
                "region": tenant.region,
                "status": tenant.status,
                "catalog_size": len(tenant.catalog),
                "active_rankers": [p.as_dict() for p in tenant.policies.values()],
                "rollout": self._rollout_snapshot_locked(tenant),
                "usage": tenant.usage.snapshot(tenant.monthly_event_quota),
                "events_total": tenant.usage.snapshot()["events_ingested"],
                "requests_total": tenant.usage.snapshot()["rank_requests"],
                "latency": tenant.latency.snapshot(),
                "series": self._activity_series(tenant),
                "alerts": tenant.overview_alerts(),
                "kill_switch": {
                    "tenant_engaged": tenant.kill_switch,
                    "global_engaged": self.global_kill_switch,
                    "reason": tenant.kill_switch_reason,
                },
                "incremental_lift": None
                if incremental_lift is None
                else round(incremental_lift, 6),
                "incremental_lift_estimator": primary_estimator,
                "incremental_lift_unit": "reward_units",
                "last_ope": last_report,
                "drift": drift.as_dict(),
                "features": self._features_snapshot_locked(tenant),
            }

    def _tenant_summary(self, tenant: TenantState) -> dict[str, Any]:
        usage = tenant.usage.snapshot(tenant.monthly_event_quota)
        with tenant.lock:
            return {
                "tenant_id": tenant.tenant_id,
                "name": tenant.name,
                "region": tenant.region,
                "status": tenant.status,
                "qps_limit": tenant.qps_limit,
                "monthly_event_quota": tenant.monthly_event_quota,
                "storage_mb": tenant.storage_mb,
                "catalog_size": len(tenant.catalog),
                "usage": usage,
                "rollout": tenant.rollout.snapshot(),
                "policy_approval": self._policy_approval_status(tenant),
                "last_gate": tenant.last_gate,
                "kill_switch": tenant.kill_switch,
                "kill_switch_reason": tenant.kill_switch_reason,
                "keys": len(tenant.keys),
                "feature_contract": tenant.contract.short_hash if tenant.contract else None,
                "traffic_health": sample_ratio_mismatch(
                    tenant.traffic_counts.get("baseline", 0),
                    tenant.traffic_counts.get("candidate", 0),
                    tenant.rollout.traffic_fraction,
                ),
                "drift": tenant.drift.evaluate().as_dict(),
            }

    def ops_health(self) -> dict[str, Any]:
        """Return fleet health, stream diagnostics, kill-switch state and recent alerts."""
        tenants = self.list_tenants()
        stage_counts = Counter(t.rollout.stage.value for t in tenants)
        recent_alerts = list(self.global_alerts)[-25:]
        rollouts = [
            {
                "tenant_id": t.tenant_id,
                "stage": t.rollout.stage.value,
                "candidate_policy": t.rollout.candidate_policy,
                "last_gate": t.last_gate,
                "kill_switch": t.kill_switch,
                "traffic_health": sample_ratio_mismatch(
                    t.traffic_counts.get("baseline", 0),
                    t.traffic_counts.get("candidate", 0),
                    t.rollout.traffic_fraction,
                ),
            }
            for t in tenants
        ]
        audit_integrity = self.audit_integrity()
        audit_ok = bool(audit_integrity["valid"] and self.audit_write_errors == 0)
        status = "degraded" if (self.global_kill_switch or recent_alerts or not audit_ok) else "ok"
        stream = self.stream.snapshot()
        return {
            "service": "causalstream-ops",
            "status": status,
            "time": _utc_iso(),
            "uptime_s": round(time.time() - self.started_at, 3),
            "global_kill_switch": {
                "engaged": self.global_kill_switch,
                "reason": self.global_kill_switch_reason,
            },
            "tenants": {
                "total": len(tenants),
                "active": sum(1 for t in tenants if t.status == "active"),
                "suspended": sum(1 for t in tenants if t.status != "active"),
            },
            "rollouts": {
                "by_stage": dict(stage_counts),
                "rows": rollouts,
            },
            "traffic": {
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
            },
            "latency": self.latency.snapshot(),
            "stream": stream,
            "alerts": recent_alerts,
            "audit_entries": len(self._audit),
            "audit_integrity": audit_integrity,
            "persistence": self.persistence_status(),
            "telemetry": telemetry_status(),
            "uptime_note": (
                (
                    "PostgreSQL durable control plane (single-writer snapshot; live feature history, "
                    "bandits and caches are not persisted); use a conflict-safe multi-writer store "
                    "for HA"
                    if self._persistence_backend == "postgresql"
                    else "SQLite durable control plane (single host; live feature history, bandits "
                    "and caches are not persisted); use a shared database for multi-replica production"
                )
                if self.persistence_enabled
                else "in-memory control plane; use durable external stores for multi-replica production"
            ),
        }

    def ops_tenants(self) -> dict[str, Any]:
        """Return summaries for all tenants for the internal Ops console."""
        tenants = self.list_tenants()
        return {"tenants": [self._tenant_summary(t) for t in tenants], "total": len(tenants)}

    def ops_tenant(self, tenant_id: str) -> dict[str, Any]:
        """Return one tenant's operations summary."""
        return self._tenant_summary(self.get_tenant(tenant_id))

    def methods_snapshot(
        self, *, family: str | None = None, status: str | None = None
    ) -> dict[str, Any]:
        """Return the method registry with optional family/status filters."""
        try:
            methods = list_methods(family=family, status=status)
        except ValueError as exc:
            raise StateError(str(exc), 422) from exc
        return {
            "summary": registry_summary(),
            "filters": {"family": family, "status": status},
            "methods": methods,
            "backend_availability": {
                "exact_numpy": True,
                "faiss": FaissEmbeddingBackend.available(),
            },
            "note": (
                "Registry status separates production-approved code from optional adapters, "
                "research-only implementations and external references. External references are not integrated."
            ),
        }

    def set_retrieval_index(
        self, tenant_id: str, retrieval_index: RetrievalIndexArtifact | None
    ) -> dict[str, Any]:
        """Attach or clear one tenant's offline retrieval index and persist control-plane state."""
        tenant = self.get_tenant(tenant_id)
        if retrieval_index is not None and not isinstance(retrieval_index, RetrievalIndexArtifact):
            raise ValueError("retrieval_index must be a RetrievalIndexArtifact or None")
        with tenant.lock:
            if retrieval_index is not None:
                catalog_ids = set(tenant.catalog)
                unknown = [
                    item_id
                    for item_id in retrieval_index.item_ids_list
                    if item_id not in catalog_ids
                ]
                if unknown:
                    raise StateError(
                        "retrieval index contains item ids outside the tenant catalog", 422
                    )
            tenant.retrieval_index = retrieval_index
            version = retrieval_index.version if retrieval_index is not None else None
            n_items = retrieval_index.n_items if retrieval_index is not None else 0
            item_edges = len(retrieval_index.item_indices) if retrieval_index is not None else 0
            transition_edges = (
                len(retrieval_index.transition_indices) if retrieval_index is not None else 0
            )
        self.audit(
            actor="platform",
            action="retrieval_index.set",
            tenant_id=tenant_id,
            resource=f"retrieval_index:{version or 'none'}",
            detail={
                "configured": retrieval_index is not None,
                "version": version,
                "n_items": n_items,
                "item_item_edges": item_edges,
                "transition_edges": transition_edges,
            },
            persist=False,
        )
        self._persist_snapshot()
        return self.recommendation_retrieval_status(tenant_id)

    def load_retrieval_index(self, tenant_id: str, path: str | Path) -> dict[str, Any]:
        """Load a retrieval index NPZ file from disk and attach it to one tenant."""
        self.get_tenant(tenant_id)
        artifact = RetrievalIndexArtifact.load(Path(path))
        return self.set_retrieval_index(tenant_id, artifact)

    def recommendation_retrieval_status(self, tenant_id: str) -> dict[str, Any]:
        """Return retrieval-backend and index diagnostics for one tenant (no fabricated metrics)."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            catalog = self._recommendation_catalog_items(tenant)
            index = tenant.retrieval_index
        dims = [
            len(item["embedding"])
            for item in catalog
            if isinstance(item.get("embedding"), (list, tuple)) and item["embedding"]
        ]
        embedding_dim = dims[0] if dims and len(set(dims)) == 1 else None
        index_health = index.health() if index is not None else None
        return {
            "tenant_id": tenant_id,
            "catalog_items": len(catalog),
            "embedding_dim": embedding_dim,
            "configured_backend": "exact_numpy" if embedding_dim else "popularity_only",
            "faiss_available": FaissEmbeddingBackend.available(),
            "retrieval_index_configured": index_health is not None,
            "retrieval_index": index_health,
            "repetition_policies": ["suppress_recent", "suppress_consumed", "decay", "allow"],
            "note": (
                "Index health is reported only from a loaded artifact; when none is configured the "
                "engine uses catalog embeddings with exact NumPy search or popularity-only retrieval."
            ),
        }

    def ops_retrieval_status(self) -> dict[str, Any]:
        """Return sanitized retrieval-index status across tenants for Ops."""
        rows: list[dict[str, Any]] = []
        for tenant in self.list_tenants():
            status = self.recommendation_retrieval_status(tenant.tenant_id)
            health = status["retrieval_index"] or {}
            rows.append(
                {
                    "tenant_id": tenant.tenant_id,
                    "catalog_items": status["catalog_items"],
                    "configured_backend": status["configured_backend"],
                    "retrieval_index_configured": status["retrieval_index_configured"],
                    "index_version": health.get("version"),
                    "index_backend": health.get("backend"),
                    "age_seconds": health.get("age_seconds"),
                    "item_item_edges": health.get("item_item_edges"),
                }
            )
        return {
            "tenants": rows,
            "total": len(rows),
            "faiss_available": FaissEmbeddingBackend.available(),
            "indexes_configured": sum(1 for row in rows if row["retrieval_index_configured"]),
            "note": (
                "Clients without a loaded retrieval-index artifact use exact NumPy catalog-embedding "
                "search or popularity-only retrieval; no latency values are fabricated."
            ),
        }

    def ops_ingestion_status(self) -> dict[str, Any]:
        """Return sanitized durable ingestion status across tenants for Ops."""
        rows: list[dict[str, Any]] = []
        for tenant in self.list_tenants():
            status = self.ingestion_status(tenant.tenant_id)
            events = status["event_log"]
            features = status["feature_history"]
            outcomes = status["outcome_log"]
            cursors = events.get("cursors")
            rows.append(
                {
                    "tenant_id": tenant.tenant_id,
                    "event_log_enabled": bool(events.get("enabled")),
                    "event_log_reason": events.get("reason"),
                    "event_count": events.get("event_count"),
                    "queue_depth": events.get("queue_depth"),
                    "accepted_total": events.get("accepted_total"),
                    "duplicates_total": events.get("duplicates_total"),
                    "dead_lettered_total": events.get("dead_lettered_total"),
                    "late_total": events.get("late_total"),
                    "dead_letters_open": events.get("dead_letters_open"),
                    "watermark_ts": events.get("watermark_ts"),
                    "watermark_lag_s": events.get("watermark_lag_s"),
                    "consumers": len(cursors) if isinstance(cursors, list) else 0,
                    "feature_history_enabled": bool(features.get("enabled")),
                    "feature_history_reason": features.get("reason"),
                    "feature_records": features.get("record_count"),
                    "feature_entities": features.get("entity_count"),
                    "feature_names": features.get("feature_count"),
                    "feature_dead_letters_open": features.get("dead_letters_open"),
                    "feature_watermark_lag_s": features.get("watermark_lag_s"),
                    "outcome_log_enabled": bool(outcomes.get("enabled")),
                    "outcome_log_reason": outcomes.get("reason"),
                    "decision_count": outcomes.get("decision_count"),
                    "outcome_count": outcomes.get("outcome_count"),
                    "outcome_dead_letters_open": outcomes.get("dead_letters_open"),
                    "decisions_accepted_total": outcomes.get("decisions_accepted_total"),
                    "outcomes_accepted_total": outcomes.get("outcomes_accepted_total"),
                }
            )
        return {
            "tenants": rows,
            "total": len(rows),
            "durable_event_log_configured": self.durable_events is not None,
            "durable_feature_history_configured": self.durable_feature_history is not None,
            "outcome_log_configured": self.durable_outcomes is not None,
            "totals": {
                "events_stored": sum(int(row["event_count"] or 0) for row in rows),
                "dead_letters_open": sum(
                    int(row["dead_letters_open"] or 0)
                    + int(row["feature_dead_letters_open"] or 0)
                    + int(row["outcome_dead_letters_open"] or 0)
                    for row in rows
                ),
                "feature_records": sum(int(row["feature_records"] or 0) for row in rows),
                "decisions_stored": sum(int(row["decision_count"] or 0) for row in rows),
                "outcomes_stored": sum(int(row["outcome_count"] or 0) for row in rows),
            },
            "note": (
                "Live per-tenant counts from the durable SQLite logs. No background ingestion "
                "worker or queue daemon runs in this deployment; dead-letter replay is an "
                "explicit API or operator action."
            ),
        }

    def set_kill_switch(
        self,
        *,
        tenant_id: str | None,
        engaged: bool,
        reason: str,
        actor: str = "ops",
    ) -> dict[str, Any]:
        """Engage or release the global or tenant kill switch and audit the action."""
        if not reason or not reason.strip():
            raise StateError("reason is required", 422)
        if tenant_id is None:
            self.global_kill_switch = bool(engaged)
            self.global_kill_switch_reason = reason.strip() if engaged else ""
            target = "global"
        else:
            tenant = self.get_tenant(tenant_id)
            with tenant.lock:
                tenant.kill_switch = bool(engaged)
                tenant.kill_switch_reason = reason.strip() if engaged else ""
            target = tenant_id
        if engaged:
            self._alert(
                tenant_id,
                "kill_switch",
                "critical",
                f"Kill switch engaged for {target}: {reason.strip()}",
            )
        self.audit(
            actor=actor,
            action="ops.kill_switch",
            tenant_id=tenant_id,
            resource=f"kill_switch:{target}",
            detail={"engaged": bool(engaged), "reason": reason.strip()},
        )
        return {
            "target": target,
            "engaged": bool(engaged),
            "reason": reason.strip() if engaged else "",
            "global_kill_switch": {
                "engaged": self.global_kill_switch,
                "reason": self.global_kill_switch_reason,
            },
        }

    def close(self) -> None:
        """Close the shared stream ring, tenant online stores and state database."""
        self.stream.close()
        for tenant in self.list_tenants():
            store = tenant.feature_store.online_store
            if store is not None:
                with contextlib.suppress(Exception):  # best-effort shutdown
                    store.close()
        for durable_store in (
            self.durable_events,
            self.durable_feature_history,
            self.durable_outcomes,
        ):
            if durable_store is not None:
                with contextlib.suppress(Exception):  # best-effort shutdown
                    durable_store.close()
        with self._persistence_lock:
            db_store = self._persistence_store
            self._persistence_store = None
            self.persistence_enabled = False
            if db_store is not None:
                db_store.close()
        tenant_data_store = self._tenant_data_store
        self._tenant_data_store = None
        if tenant_data_store is not None and self._owns_tenant_data_store:
            with contextlib.suppress(Exception):
                tenant_data_store.close()
        tenant_store = self._tenant_audit_store
        self._tenant_audit_store = None
        if tenant_store is not None and self._owns_tenant_audit_store:
            with contextlib.suppress(Exception):
                tenant_store.close()
        outbox = self._tenant_audit_outbox
        self._tenant_audit_outbox = None
        if outbox is not None and self._owns_audit_outbox:
            with contextlib.suppress(Exception):
                outbox.close()

    def tenant_data_status(self) -> dict[str, Any]:
        """Return a read-only summary of the PostgreSQL tenant business-data tier."""
        store = self._tenant_data_store
        return {
            "enabled": store is not None,
            "backend": "postgresql_rls" if store is not None else None,
            "path": getattr(store, "path", None) if store is not None else None,
            "write_errors": self.tenant_data_write_errors,
            "pool": (
                store.pool_status() if store is not None and hasattr(store, "pool_status") else None
            ),
        }

    def require_serving_tenant_backend(self) -> None:
        """Fail closed when PostgreSQL control-plane serving has no restricted tenant store."""
        if (
            self.persistence_status().get("backend") == "postgresql"
            and self._tenant_data_store is None
        ):
            raise ValueError(
                "PostgreSQL serving requires a restricted tenant data store; "
                "set CAUSALSTREAM_TENANT_DATA_DSN or CAUSALSTREAM_TENANT_RLS_DSN"
            )

    def persistence_status(self) -> dict[str, Any]:
        """Return a read-only summary of optional control-plane persistence."""
        scope = (
            "control-plane snapshot (PostgreSQL; feature history/bandits excluded)"
            if self._persistence_backend == "postgresql"
            else "control-plane snapshot (single-host SQLite; feature history/bandits excluded)"
        )
        return {
            "enabled": self.persistence_enabled,
            "path": self._state_db_path,
            "revision": self._persistence_revision,
            "write_errors": self.persistence_write_errors,
            "scope": scope,
            "backend": self._persistence_backend if self.persistence_enabled else None,
        }


def bootstrap_state_from_env(
    state: PlatformState, env: Mapping[str, str] | None = None
) -> PlatformState:
    """Create initial tenants from environment variables (no secrets are stored in source)."""
    source = os.environ if env is None else env
    tenants_json = source.get("CAUSALSTREAM_TENANTS_JSON", "").strip()
    if tenants_json:
        try:
            entries = json.loads(tenants_json)
        except json.JSONDecodeError as exc:
            raise StateError("CAUSALSTREAM_TENANTS_JSON is not valid JSON", 500) from exc
        if not isinstance(entries, list):
            raise StateError("CAUSALSTREAM_TENANTS_JSON must be a JSON list", 500)
        for entry in entries:
            if not isinstance(entry, dict) or "tenant_id" not in entry or "api_key" not in entry:
                raise StateError("Each tenant entry needs tenant_id and api_key", 500)
            tenant_id = str(entry["tenant_id"])
            api_key = str(entry["api_key"])
            if state._bootstrap_tenant_exists(tenant_id, api_key):
                continue
            state.create_tenant(
                tenant_id,
                name=entry.get("name"),
                api_key=api_key,
                scopes=entry.get("scopes"),
                region=str(entry.get("region", "us-east-1")),
                qps_limit=entry.get("qps_limit"),
                monthly_event_quota=entry.get("monthly_event_quota"),
                storage_mb=entry.get("storage_mb"),
                actor="env_bootstrap",
            )
        return state
    keys = source.get("CAUSALSTREAM_API_KEYS", "").strip()
    if keys:
        for entry in keys.split(","):
            if not entry.strip():
                continue
            if ":" not in entry:
                raise StateError("CAUSALSTREAM_API_KEYS must use tenant_id:key pairs", 500)
            tenant_id, api_key = entry.split(":", 1)
            tenant_id = tenant_id.strip()
            api_key = api_key.strip()
            if state._bootstrap_tenant_exists(tenant_id, api_key):
                continue
            state.create_tenant(tenant_id, api_key=api_key, actor="env_bootstrap")
    return state


def online_store_from_env(
    env: Mapping[str, str] | None = None,
) -> Callable[[str], OnlineCache] | None:
    """Return a Redis online-store factory when CAUSALSTREAM_REDIS_URL is configured."""
    source = os.environ if env is None else env
    url = source.get("CAUSALSTREAM_REDIS_URL", "").strip()
    if not url:
        return None

    def _factory(tenant_id: str) -> OnlineCache:
        from .lakehouse import RedisOnlineStore

        safe_tenant = re.sub(r"[^A-Za-z0-9_-]", "_", tenant_id)
        # Tenant-scoped prefix prevents entity IDs from colliding across tenants in Redis.
        return RedisOnlineStore(url=url, prefix=f"causalstream:features:{safe_tenant}:")

    return _factory
