"""CausalStream Studio customer API: tenant-scoped ranking, events, features and OPE."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import __version__
from .lakehouse import (
    FeatureContract,
    FeatureContractError,
    FeatureContractMismatch,
    StaleFeatureError,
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
    JWKSCache,
    JWTError,
    OIDCConfig,
    OIDCTokenVerifier,
    RateLimitRule,
    SlidingWindowRateLimiter,
    effective_scopes,
)
from .state import (
    ALL_SCOPES,
    ApiKeyRecord,
    PlatformState,
    StateError,
    TenantState,
    audit_log_path_from_env,
    bootstrap_state_from_env,
    extract_client_ip,
    online_store_from_env,
    policy_approval_required_from_env,
    reset_audit_ip,
    set_audit_ip,
    trust_proxy_headers_from_env,
)
from .tracing import span as trace_span


class StrictModel(BaseModel):
    """Base request model that rejects unknown fields and trims string whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _check_finite(values: list[float], name: str) -> list[float]:
    if any(not math.isfinite(float(v)) for v in values):
        raise ValueError(f"{name} must contain only finite values")
    return [float(v) for v in values]


@dataclass(frozen=True)
class AuthContext:
    """Authenticated tenant and API key metadata attached to each request."""

    tenant: TenantState
    key: ApiKeyRecord


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class RankRequest(StrictModel):
    """Request to retrieve, rerank and optionally explore a ranked slate."""

    tenant_id: str | None = Field(default=None, max_length=40)
    request_id: str | None = Field(default=None, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    context_features: dict[str, float] = Field(default_factory=dict, max_length=64)
    user_embedding: list[float] | None = Field(default=None, min_length=1, max_length=512)
    user_features: list[float] | None = Field(default=None, min_length=1, max_length=128)
    k: int = Field(default=10, ge=1, le=100)
    top_k_retrieve: int | None = Field(default=None, ge=10, le=500)
    exploration_policy: Literal["greedy", "linucb", "thompson"] = "greedy"
    exclude_item_ids: list[int] = Field(default_factory=list, max_length=1000)
    timeout_ms: float | None = Field(default=None, gt=0.0, le=10_000.0)

    @field_validator("context_features")
    @classmethod
    def _finite_context(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(float(v)) for v in value.values()):
            raise ValueError("context_features must contain only finite values")
        return value

    @field_validator("user_embedding", "user_features")
    @classmethod
    def _finite_optional_vector(cls, value: list[float] | None) -> list[float] | None:
        return None if value is None else _check_finite(value, "vector")


class CatalogItemIn(StrictModel):
    """Catalog item input with embedding, optional features and uplift metadata."""

    item_id: int = Field(ge=0)
    embedding: list[float] = Field(min_length=1, max_length=512)
    features: list[float] | None = Field(default=None, max_length=128)
    uplift: float = 0.0
    popularity: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("embedding", "features")
    @classmethod
    def _finite_catalog_vector(cls, value: list[float] | None) -> list[float] | None:
        return None if value is None else _check_finite(value, "catalog vector")

    @field_validator("uplift")
    @classmethod
    def _finite_uplift(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("uplift must be finite")
        return value


class CatalogUpsertRequest(StrictModel):
    """Batch of catalog items to create or update."""

    tenant_id: str | None = Field(default=None, max_length=40)
    items: list[CatalogItemIn] = Field(min_length=1, max_length=1000)


class EventIn(StrictModel):
    """One impression, click, conversion, purchase or skip event."""

    event_id: str | None = Field(default=None, max_length=128)
    request_id: str | None = Field(default=None, max_length=128)
    decision_id: str | None = Field(default=None, max_length=128)
    item_id: int | None = Field(default=None, ge=0)
    event_type: Literal["impression", "click", "conversion", "purchase", "skip"]
    reward: float | None = None
    value: float | None = None
    timestamp: float | None = None
    event_ts: float | None = None
    available_at: float | None = None
    user_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict, max_length=64)

    @field_validator("reward", "value", "timestamp", "event_ts", "available_at")
    @classmethod
    def _finite_optional(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("numeric event fields must be finite")
        return value


class EventBatchRequest(StrictModel):
    """Batch of engagement events to ingest atomically."""

    tenant_id: str | None = Field(default=None, max_length=40)
    events: list[EventIn] = Field(min_length=1, max_length=1000)


class OutcomeAttributionRequest(StrictModel):
    """Query durable outcome-to-decision attribution by event time."""

    tenant_id: str | None = Field(default=None, max_length=40)
    decision_id: str | None = Field(default=None, max_length=128)
    outcome_types: (
        list[
            Literal[
                "impression",
                "click",
                "conversion",
                "purchase",
                "skip",
                "dwell",
                "dismiss",
                "not_interested",
            ]
        ]
        | None
    ) = Field(default=None, max_length=10)
    attribution_window_s: float = Field(default=86_400.0, ge=0.0, le=31_536_000.0)


class FeatureContractRequest(StrictModel):
    """Versioned feature contract schema and staleness TTL."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, populate_by_name=True)

    tenant_id: str | None = Field(default=None, max_length=40)
    version: str = Field(min_length=1, max_length=64)
    name: str = Field(default="features", min_length=1, max_length=64)
    schema_definition: dict[str, Literal["float", "int", "bool", "str"]] = Field(
        alias="schema", min_length=1, max_length=128
    )
    transform_spec: dict[str, Any] = Field(default_factory=dict)
    dependencies: dict[str, Any] = Field(default_factory=dict)
    max_age_s: float | None = Field(default=None, ge=0.0, le=31_536_000.0)
    entity: str = Field(default="entity", min_length=1, max_length=64)
    owner: str = Field(default="", max_length=128)
    description: str = Field(default="", max_length=512)
    missing_value_policy: Literal["reject", "fill_zero"] = "reject"


class FeatureEventIn(StrictModel):
    """One bitemporal point-in-time feature event for an entity."""

    entity_id: str = Field(min_length=1, max_length=128)
    event_ts: float
    features: dict[str, Any] = Field(min_length=1, max_length=256)
    ingested_at: float | None = None
    available_at: float | None = None

    @field_validator("event_ts", "ingested_at", "available_at")
    @classmethod
    def _finite_ts(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("timestamps must be finite")
        return value


class FeatureWriteRequest(StrictModel):
    """Batch of point-in-time feature events to validate and write."""

    tenant_id: str | None = Field(default=None, max_length=40)
    events: list[FeatureEventIn] = Field(min_length=1, max_length=1000)


class FeatureQueryRequest(StrictModel):
    """Bitemporal as-of feature query for one entity in training or serving mode."""

    tenant_id: str | None = Field(default=None, max_length=40)
    entity_id: str = Field(min_length=1, max_length=128)
    as_of_ts: float
    knowledge_ts: float | None = None
    mode: Literal["serving", "as_of"] = "serving"

    @field_validator("knowledge_ts")
    @classmethod
    def _finite_knowledge_ts(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("knowledge_ts must be finite")
        return value

    @field_validator("as_of_ts")
    @classmethod
    def _finite_as_of(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("as_of_ts must be finite")
        return value


class PolicyRequest(StrictModel):
    """Baseline or candidate reranking policy configuration."""

    tenant_id: str | None = Field(default=None, max_length=40)
    name: str = Field(min_length=1, max_length=40)
    role: Literal["baseline", "candidate"]
    uplift_lambda: float = Field(default=0.35, ge=0.0, le=1.0)
    mmr_diversity: float = Field(default=0.15, ge=0.0, le=1.0)
    top_k_retrieve: int = Field(default=100, ge=10, le=500)
    artifact_digest: str | None = Field(default=None, max_length=128)
    model_version: str | None = Field(default=None, max_length=64)
    notes: str = Field(default="", max_length=500)


class PolicyApprovalRequest(StrictModel):
    """Approve or reject one immutable policy version."""

    tenant_id: str | None = Field(default=None, max_length=40)
    version_id: str = Field(min_length=1, max_length=80)
    decision: Literal["approve", "reject"]
    note: str | None = Field(default=None, max_length=500)


class KeyCreateRequest(StrictModel):
    """Request to create a scoped tenant API key."""

    tenant_id: str | None = Field(default=None, max_length=40)
    name: str = Field(min_length=1, max_length=80)
    scopes: list[Literal["admin", "read", "rank", "events", "ope", "features"]] | None = None


class RolloutReasonRequest(StrictModel):
    """Reason supplied for a rollout advance, rollback or reset."""

    tenant_id: str | None = Field(default=None, max_length=40)
    reason: str = Field(min_length=1, max_length=500)


class OPERefutationsIn(StrictModel):
    """Caller-supplied causal refutation results for trusted attestation paths."""

    placebo_passed: bool
    rcc_passed: bool
    subset_passed: bool


class OPECausalDataIn(StrictModel):
    """Observational data enabling server-computed DML refutations."""

    features: list[list[float]] = Field(min_length=5, max_length=50_000)
    treatment: list[float] = Field(min_length=5, max_length=50_000)
    outcome: list[float] = Field(min_length=5, max_length=50_000)
    spillover_treatment: list[float] | None = Field(default=None, max_length=50_000)

    @field_validator("features", mode="before")
    @classmethod
    def _bound_features(cls, value: Any) -> Any:
        if not isinstance(value, list) or not 5 <= len(value) <= 50_000:
            raise ValueError("features must contain 5-50,000 rows")
        width: int | None = None
        total_values = 0
        for row in value:
            if not isinstance(row, list) or not 1 <= len(row) <= 128:
                raise ValueError("features rows must each contain 1-128 values")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("features must be a non-empty rectangular matrix")
            total_values += len(row)
            if total_values > 1_000_000:
                raise ValueError("features must contain at most 1,000,000 values")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for v in row
            ):
                raise ValueError("features must contain only finite numeric values")
        return value

    @model_validator(mode="after")
    def _shapes(self) -> OPECausalDataIn:
        n = len(self.features)
        if len(self.treatment) != n or len(self.outcome) != n:
            raise ValueError("features, treatment and outcome must have equal lengths")
        if self.spillover_treatment is not None and len(self.spillover_treatment) != n:
            raise ValueError("spillover_treatment must match the sample count")
        _check_finite(self.treatment, "treatment")
        _check_finite(self.outcome, "outcome")
        if self.spillover_treatment is not None:
            _check_finite(self.spillover_treatment, "spillover_treatment")
        return self


class OPEPositionBiasIn(StrictModel):
    """Optional examination propensities for a position-bias diagnostic report."""

    clicks_by_position: list[float] = Field(min_length=1, max_length=500)
    impressions_by_position: list[float] = Field(min_length=1, max_length=500)
    p_min: float = Field(default=0.05, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _shapes(self) -> OPEPositionBiasIn:
        n = len(self.clicks_by_position)
        if len(self.impressions_by_position) != n:
            raise ValueError(
                "clicks_by_position and impressions_by_position must have equal lengths"
            )
        _check_finite(self.clicks_by_position, "clicks_by_position")
        _check_finite(self.impressions_by_position, "impressions_by_position")
        if any(c < 0.0 for c in self.clicks_by_position):
            raise ValueError("clicks_by_position must be non-negative")
        if any(i <= 0.0 for i in self.impressions_by_position):
            raise ValueError("impressions_by_position must be positive")
        if any(
            c > i
            for c, i in zip(self.clicks_by_position, self.impressions_by_position, strict=True)
        ):
            raise ValueError("clicks_by_position must not exceed impressions_by_position")
        if not math.isfinite(self.p_min):
            raise ValueError("p_min must be finite")
        return self


class OPEEvaluateRequest(StrictModel):
    """Off-policy evaluation request with target policy, estimator and gate options."""

    tenant_id: str | None = Field(default=None, max_length=40)
    rewards: list[float] = Field(min_length=1, max_length=50_000)
    propensities: list[float] = Field(min_length=1, max_length=50_000)
    predicted_rewards: list[float] | None = Field(default=None, max_length=50_000)
    action_match: list[float] | None = Field(default=None, max_length=50_000)
    target_predicted_rewards: list[float] | None = Field(default=None, max_length=50_000)
    logged_predicted_rewards: list[float] | None = Field(default=None, max_length=50_000)
    baseline_predicted_rewards: list[float] | None = Field(default=None, max_length=50_000)
    baseline_target_predicted_rewards: list[float] | None = Field(default=None, max_length=50_000)
    baseline_logged_predicted_rewards: list[float] | None = Field(default=None, max_length=50_000)
    baseline_action_match: list[float] | None = Field(default=None, max_length=50_000)
    baseline_value: float | None = None
    ece: float | None = Field(default=None, ge=0.0, le=1.0)
    ece_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    clusters: list[str | int] | None = Field(default=None, max_length=50_000)
    spillover_matrix: list[list[float]] | None = None
    clip_min: float = Field(default=0.05, gt=0.0, le=1.0)
    clip_max: float = Field(default=1.0, gt=0.0, le=1.0)
    shrinkage: float = Field(default=10.0, ge=0.0, le=1e9)
    n_bootstrap: int = Field(default=500, ge=2, le=5000)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    seed: int = 42
    support_floor: float = Field(default=0.01, gt=0.0, le=1.0)
    n_comparisons: int = Field(default=1, ge=1, le=100)
    switch_threshold: float = Field(default=10.0, ge=0.0, le=1e12)
    segments: list[str | int] | None = Field(default=None, max_length=50_000)
    min_segment_size: int = Field(default=30, ge=1, le=50_000)
    min_ess_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    strict_overlap: bool = False
    evidence_source: Literal["synthetic", "retrospective", "prospective", "unspecified"] = (
        "unspecified"
    )
    max_segment_regression: float | None = Field(default=None, ge=0.0, le=1e12)
    min_ess: float = Field(default=100.0, gt=0.0)
    min_ci_gain: float = Field(default=0.0, ge=0.0)
    min_practical_gain: float | None = Field(default=None, ge=0.0)
    max_support_violation_fraction: float = Field(default=0.01, ge=0.0, le=1.0)
    max_weight_threshold: float = Field(default=100.0, gt=0.0)
    min_overlap_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    min_action_coverage: float = Field(default=0.05, ge=0.0, le=1.0)
    refutations: OPERefutationsIn | None = None
    causal_data: OPECausalDataIn | None = None
    position_bias: OPEPositionBiasIn | None = None

    @field_validator(
        "rewards",
        "propensities",
        "predicted_rewards",
        "action_match",
        "target_predicted_rewards",
        "logged_predicted_rewards",
        "baseline_predicted_rewards",
        "baseline_target_predicted_rewards",
        "baseline_logged_predicted_rewards",
        "baseline_action_match",
    )
    @classmethod
    def _finite_arrays(cls, value: list[float] | None) -> list[float] | None:
        return None if value is None else _check_finite(value, "OPE array")

    @field_validator("baseline_value")
    @classmethod
    def _finite_baseline(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("baseline_value must be finite")
        return value

    @field_validator("spillover_matrix", mode="before")
    @classmethod
    def _bound_spillover_matrix(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, list) or len(value) > 2000:
            raise ValueError("spillover_matrix must be at most 2000 x 2000")
        width: int | None = None
        for row in value:
            if not isinstance(row, list) or len(row) > 2000:
                raise ValueError("spillover_matrix must be at most 2000 x 2000")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("spillover_matrix must be a rectangular matrix")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                or float(v) < 0.0
                for v in row
            ):
                raise ValueError("spillover_matrix entries must be finite and non-negative")
        return value

    @model_validator(mode="after")
    def _cross_field(self) -> OPEEvaluateRequest:
        n = len(self.rewards)
        if len(self.propensities) != n:
            raise ValueError("rewards and propensities must have equal lengths")
        if self.predicted_rewards is None:
            if self.target_predicted_rewards is None and self.logged_predicted_rewards is None:
                raise ValueError(
                    "predicted_rewards or both target_predicted_rewards and "
                    "logged_predicted_rewards are required"
                )
            if (self.target_predicted_rewards is None) != (self.logged_predicted_rewards is None):
                raise ValueError(
                    "target_predicted_rewards and logged_predicted_rewards must both be "
                    "supplied when predicted_rewards is omitted"
                )
        for field_name in (
            "predicted_rewards",
            "action_match",
            "target_predicted_rewards",
            "logged_predicted_rewards",
            "baseline_predicted_rewards",
            "baseline_target_predicted_rewards",
            "baseline_logged_predicted_rewards",
            "baseline_action_match",
        ):
            values = getattr(self, field_name)
            if values is not None and len(values) != n:
                raise ValueError(f"{field_name} must match rewards length")
        if self.action_match is not None and any(not 0.0 <= v <= 1.0 for v in self.action_match):
            raise ValueError("action_match values must be in [0, 1]")
        if self.baseline_action_match is not None and any(
            not 0.0 <= v <= 1.0 for v in self.baseline_action_match
        ):
            raise ValueError("baseline_action_match values must be in [0, 1]")
        if any(not 0.0 < p <= 1.0 for p in self.propensities):
            raise ValueError("propensities must be in (0, 1]")
        if self.clip_min > self.clip_max:
            raise ValueError("clip_min must be <= clip_max")
        if self.clusters is not None and len(self.clusters) != n:
            raise ValueError("clusters must match rewards length")
        if self.segments is not None and len(self.segments) != n:
            raise ValueError("segments must match rewards length")
        if self.spillover_matrix is not None and (
            len(self.spillover_matrix) != n or any(len(row) != n for row in self.spillover_matrix)
        ):
            raise ValueError("spillover_matrix must be an n x n matrix")
        return self


def _validate_slate_matrix_input(value: Any, name: str, *, integer: bool = False) -> Any:
    """Validate bounded rectangular matrix input before coercion or numeric work."""
    if not isinstance(value, list) or not 1 <= len(value) <= 2000:
        raise ValueError(f"{name} must be a non-empty matrix with at most 2000 rows")
    width: int | None = None
    for row in value:
        if not isinstance(row, list) or not 1 <= len(row) <= 20:
            raise ValueError(f"{name} rows must each contain 1-20 values")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{name} must be rectangular")
        if integer:
            if any(isinstance(v, bool) or not isinstance(v, int) for v in row):
                raise ValueError(f"{name} must contain only integer action ids")
            if any(v < 0 for v in row):
                raise ValueError(f"{name} action ids must be non-negative")
        else:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in row):
                raise ValueError(f"{name} must contain only numeric values")
            _check_finite([float(v) for v in row], name)
    return value


class SlateOPEEvaluateRequest(StrictModel):
    """Advisory slate-level OPE request with explicit behavior/target propensities."""

    tenant_id: str | None = Field(default=None, max_length=40)
    slates: list[list[int]] = Field(min_length=1, max_length=2000)
    rewards: list[list[float]] = Field(min_length=1, max_length=2000)
    pscore_item_position: list[list[float]] | None = None
    target_pscore_item_position: list[list[float]] | None = None
    pscore_cascade: list[list[float]] | None = None
    target_pscore_cascade: list[list[float]] | None = None
    q_hat_observed: list[list[float]] | None = None
    expected_q_hat_target: list[list[float]] | None = None
    clip_min: float = Field(default=0.0, ge=0.0, le=1_000_000.0)
    clip_max: float | None = Field(default=None, gt=0.0, le=1_000_000_000.0)
    n_bootstrap: int = Field(default=500, ge=2, le=5000)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    seed: int = 42

    @field_validator("slates", mode="before")
    @classmethod
    def _validate_slates(cls, value: Any) -> Any:
        return _validate_slate_matrix_input(value, "slates", integer=True)

    @field_validator("rewards", mode="before")
    @classmethod
    def _validate_rewards(cls, value: Any) -> Any:
        return _validate_slate_matrix_input(value, "rewards")

    @field_validator(
        "pscore_item_position",
        "target_pscore_item_position",
        "pscore_cascade",
        "target_pscore_cascade",
        "q_hat_observed",
        "expected_q_hat_target",
        mode="before",
    )
    @classmethod
    def _validate_optional_matrix(cls, value: Any) -> Any:
        if value is None:
            return None
        return _validate_slate_matrix_input(value, "slate OPE matrix")


class RecommendationExperienceRequest(StrictModel):
    """Create a customer-configurable recommendation experience."""

    tenant_id: str | None = Field(default=None, max_length=40)
    name: str = Field(min_length=1, max_length=80)
    template_id: str = Field(default="homepage_personalization", max_length=64)
    k: int = Field(default=10, ge=1, le=100)
    top_k_retrieve: int | None = Field(default=None, ge=10, le=500)
    objective: dict[str, Any] | None = None
    constraints: dict[str, Any] | None = None
    rerank: dict[str, Any] | None = None
    candidate_sources: list[dict[str, Any]] | None = Field(default=None, max_length=16)
    personalization_mode: str | None = Field(default=None, max_length=32)
    exploration_policy: str = Field(default="greedy", max_length=32)
    fallback_to_popularity: bool = True


class RecommendationPreviewRequest(StrictModel):
    """Request a live personalized recommendation preview."""

    tenant_id: str | None = Field(default=None, max_length=40)
    experience_id: str | None = Field(default=None, max_length=64)
    user_id: str = Field(min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    context_features: dict[str, float] = Field(default_factory=dict, max_length=64)
    k: int | None = Field(default=None, ge=1, le=100)
    exclude_item_ids: list[int] = Field(default_factory=list, max_length=1000)

    @field_validator("context_features")
    @classmethod
    def _finite_context(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(float(v)) for v in value.values()):
            raise ValueError("context_features must contain only finite values")
        return value


class RecommendationEvaluateRequest(StrictModel):
    """Evaluate recommendation quality on temporal holdout interactions."""

    tenant_id: str | None = Field(default=None, max_length=40)
    experience_id: str | None = Field(default=None, max_length=64)
    k: int | None = Field(default=None, ge=1, le=50)
    max_users: int = Field(default=100, ge=1, le=500)


class ExperimentAnalyzeRequest(StrictModel):
    """Request SRM, sequential, CUPED, segment or switchback diagnostics."""

    tenant_id: str | None = Field(default=None, max_length=40)
    experiment_id: str = Field(default="experiment", min_length=1, max_length=80)
    arms: dict[str, float] | list[str] | None = None
    observed_counts: dict[str, int] | None = None
    treatment: list[float] | None = None
    control: list[float] | None = None
    treatment_pre: list[float] | None = None
    control_pre: list[float] | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    sequential_method: Literal["empirical_bernstein", "msprt"] = "empirical_bernstein"
    threshold: float = 0.0
    value_min: float = 0.0
    value_max: float = 1.0
    segments: dict[str, Any] | None = None
    min_segment_size: int = Field(default=30, ge=2, le=1_000_000)
    max_segment_regression: float | None = Field(default=None, ge=0.0)
    require_significance: bool = False
    correction: Literal["holm", "none"] = "holm"
    switchback: dict[str, Any] | None = None
    baseline_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mde_absolute: float | None = Field(default=None, gt=0.0, le=1.0)
    power: float = Field(default=0.8, gt=0.0, lt=1.0)
    variance_reduction: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("arms")
    @classmethod
    def _finite_arms(cls, value: dict[str, float] | list[str] | None) -> Any:
        if isinstance(value, dict) and any(
            not math.isfinite(float(weight)) or weight < 0 for weight in value.values()
        ):
            raise ValueError("arms weights must be finite and non-negative")
        return value


class FeatureHistoryQueryRequest(StrictModel):
    """Query durable bitemporal feature history."""

    tenant_id: str | None = Field(default=None, max_length=40)
    entity_id: str = Field(min_length=1, max_length=128)
    as_of_ts: float
    knowledge_ts: float | None = None
    feature_names: list[str] | None = Field(default=None, max_length=256)

    @field_validator("as_of_ts", "knowledge_ts")
    @classmethod
    def _finite_ts(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("timestamps must be finite")
        return value


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def _resolve_cors_origins(default_ports: tuple[int, ...]) -> list[str]:
    raw = os.environ.get("CAUSALSTREAM_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    origins: list[str] = []
    for port in default_ports:
        origins.extend([f"http://localhost:{port}", f"http://127.0.0.1:{port}"])
    return origins


def _resolve_timeout(default: float = 20.0) -> float:
    raw = os.environ.get("CAUSALSTREAM_RANK_TIMEOUT_MS", "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def _oidc_verifier_from_env() -> OIDCTokenVerifier | None:
    """Build an optional local OIDC/JWT verifier from environment configuration."""
    issuer = os.environ.get("CAUSALSTREAM_OIDC_ISSUER", "").strip()
    audience_raw = os.environ.get("CAUSALSTREAM_OIDC_AUDIENCE", "").strip()
    if not issuer and not audience_raw:
        return None
    if not issuer or not audience_raw:
        raise ValueError(
            "CAUSALSTREAM_OIDC_ISSUER and CAUSALSTREAM_OIDC_AUDIENCE must be set together"
        )
    audiences = [item.strip() for item in audience_raw.split(",") if item.strip()]
    audience: str | list[str] = audiences[0] if len(audiences) == 1 else audiences
    jwks = None
    jwks_json = os.environ.get("CAUSALSTREAM_OIDC_JWKS_JSON", "").strip()
    if jwks_json:
        jwks = json.loads(jwks_json)
    jwks_url = os.environ.get("CAUSALSTREAM_OIDC_JWKS_URL", "").strip()
    jwks_cache = None
    if jwks_url:
        jwks_cache = JWKSCache(
            jwks_url,
            allow_insecure_http=os.environ.get("CAUSALSTREAM_OIDC_ALLOW_INSECURE_HTTP", "")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
        )
    hmac_secret = os.environ.get("CAUSALSTREAM_OIDC_HMAC_SECRET", "").strip() or None
    if jwks is None and jwks_cache is None and hmac_secret is None:
        raise ValueError(
            "OIDC requires CAUSALSTREAM_OIDC_JWKS_JSON, CAUSALSTREAM_OIDC_JWKS_URL "
            "or CAUSALSTREAM_OIDC_HMAC_SECRET"
        )
    config = OIDCConfig(
        issuer=issuer,
        audience=audience,
        jwks=jwks,
        hmac_secret=hmac_secret,
        leeway_seconds=float(os.environ.get("CAUSALSTREAM_OIDC_LEEWAY_SECONDS", "30")),
        tenant_claim=os.environ.get("CAUSALSTREAM_OIDC_TENANT_CLAIM", "tenant_id"),
        roles_claim=os.environ.get("CAUSALSTREAM_OIDC_ROLES_CLAIM", "roles"),
        scopes_claim=os.environ.get("CAUSALSTREAM_OIDC_SCOPES_CLAIM", "scope"),
    )
    return OIDCTokenVerifier(config, jwks_cache=jwks_cache)


def build_customer_app(
    state: PlatformState | None = None,
    *,
    bootstrap_env: bool = True,
) -> FastAPI:
    """Build the tenant-scoped customer API, optionally bootstrapping tenants from env."""
    if state is None:
        try:
            store_factory = online_store_from_env()
        except Exception:  # noqa: BLE001 - keep startup available if optional cache config is bad
            store_factory = None
        state = PlatformState(
            online_store_factory=store_factory,
            rank_timeout_ms=_resolve_timeout(),
            require_computed_refutations=os.environ.get(
                "CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS", ""
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            require_policy_approval=policy_approval_required_from_env(),
            audit_log_path=audit_log_path_from_env(),
        )
        if bootstrap_env:
            bootstrap_state_from_env(state)
    state.require_serving_tenant_backend()

    app = FastAPI(
        title="CausalStream Studio API",
        version=__version__,
        description=(
            "Tenant-scoped ranking, point-in-time features, exploration logging, causal OPE "
            "and shadow-first rollout."
        ),
    )
    app.state.platform = state
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins((5173,)),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"],
        expose_headers=["X-Request-ID", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
    )
    max_body_bytes = int(os.environ.get("CAUSALSTREAM_MAX_BODY_BYTES", str(5 * 1024 * 1024)))
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=max_body_bytes,
        exempt_paths={"/healthz", "/readyz"},
    )
    api_rate_limit = int(os.environ.get("CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE", "600"))
    rate_limiter = (
        SlidingWindowRateLimiter({}, default_rule=RateLimitRule(api_rate_limit, 60.0))
        if api_rate_limit > 0
        else None
    )
    failed_auth_limiter = FailedAuthLimiter(
        failure_window_seconds=float(
            os.environ.get("CAUSALSTREAM_AUTH_FAILURE_WINDOW_SECONDS", "300")
        ),
        base_backoff_seconds=float(os.environ.get("CAUSALSTREAM_AUTH_BACKOFF_BASE_SECONDS", "1")),
        max_backoff_seconds=float(os.environ.get("CAUSALSTREAM_AUTH_BACKOFF_MAX_SECONDS", "300")),
        threshold=int(os.environ.get("CAUSALSTREAM_AUTH_FAILURE_THRESHOLD", "5")),
    )
    oidc_verifier = _oidc_verifier_from_env()
    app.state.security = {
        "max_body_bytes": max_body_bytes,
        "rate_limit_per_minute": api_rate_limit,
        "failed_auth_threshold": failed_auth_limiter.threshold,
        "oidc_enabled": oidc_verifier is not None,
    }
    trust_proxy = trust_proxy_headers_from_env()

    @app.middleware("http")
    async def _apply_generic_rate_limit(request: Request, call_next: Any) -> Any:
        if rate_limiter is not None and request.url.path not in {"/healthz", "/readyz"}:
            # Key on the trusted peer/proxy-derived client address, never on the
            # presented credential: rotating invalid keys must not bypass limits.
            peer = request.client.host if request.client else None
            client_ip = extract_client_ip(
                peer, request.headers.get("x-forwarded-for"), trust_proxy=trust_proxy
            )
            caller_hash = hashlib.sha256(f"api-ip:{client_ip}".encode()).hexdigest()[:24]
            decision = rate_limiter.check("api", caller_hash, route="")
            if not decision.allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "API rate limit exceeded"},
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

    access_logger = configure_json_logger("studio-api") if access_log_enabled_from_env() else None
    app.state.access_logger = access_logger
    install_request_observability(app, "studio-api", access_logger)
    install_security_headers(app)

    @app.exception_handler(StateError)
    async def _state_error_handler(_: Request, exc: StateError) -> JSONResponse:
        state.errors_total += 1
        headers = {}
        if hasattr(exc, "retry_after_s"):
            headers["Retry-After"] = str(exc.retry_after_s)
        return JSONResponse(
            status_code=exc.status_code, content={"detail": str(exc)}, headers=headers
        )

    @app.exception_handler(PromotionBlockedError)
    async def _gate_error_handler(_: Request, exc: PromotionBlockedError) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InvalidRolloutTransition)
    async def _transition_error_handler(_: Request, exc: InvalidRolloutTransition) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(FeatureContractMismatch)
    async def _contract_mismatch_handler(_: Request, exc: FeatureContractMismatch) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(FeatureContractError)
    async def _contract_error_handler(_: Request, exc: FeatureContractError) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(StaleFeatureError)
    async def _stale_error_handler(_: Request, exc: StaleFeatureError) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
        state.errors_total += 1
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    def _extract_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None),
    ) -> str:
        if x_api_key:
            return x_api_key.strip()
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        raise HTTPException(status_code=401, detail="Missing API key")

    def authenticate(request: Request, api_key: str = Depends(_extract_api_key)) -> AuthContext:
        """Resolve an API key or OIDC bearer token and enforce auth backoff."""
        peer = request.client.host if request.client else None
        client_ip = extract_client_ip(
            peer, request.headers.get("x-forwarded-for"), trust_proxy=trust_proxy
        )
        # Limit failed authentication per client address so rotating invalid
        # credentials cannot bypass backoff. The audit fingerprint still
        # identifies the attempted credential without storing its value.
        limiter_key = hashlib.sha256(f"api-ip:{client_ip}".encode()).hexdigest()[:24]
        key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:24]
        retry_after = failed_auth_limiter.check(limiter_key)
        if retry_after > 0.0:
            raise HTTPException(
                status_code=429,
                detail="Too many failed authentication attempts; retry later",
                headers={"Retry-After": str(round(retry_after, 3))},
            )
        if oidc_verifier is not None and api_key.count(".") == 2:
            try:
                principal = oidc_verifier.verify(api_key)
            except JWTError as exc:
                delay = failed_auth_limiter.record_failure(limiter_key)
                state.audit(
                    actor="anonymous",
                    action="auth.failed",
                    detail={
                        "method": "oidc",
                        "key_hash_prefix": key_fingerprint[:12],
                        "retry_after_s": round(delay, 3),
                    },
                    persist=False,
                )
                raise HTTPException(status_code=401, detail=f"Invalid OIDC token: {exc}") from exc
            tenant_id = principal.tenant_id
            if not tenant_id:
                raise HTTPException(status_code=403, detail="OIDC token has no tenant claim")
            try:
                tenant = state.get_tenant(tenant_id)
            except (KeyError, StateError) as exc:
                raise HTTPException(
                    status_code=401, detail="OIDC tenant is not provisioned"
                ) from exc
            scopes = tuple(
                sorted(scope for scope in effective_scopes(principal) if scope in ALL_SCOPES)
            )
            record = ApiKeyRecord(
                key_id=f"oidc:{principal.subject}"[:80],
                tenant_id=tenant_id,
                name=(principal.email or principal.subject)[:80],
                prefix="oidc",
                last4="",
                key_hash=hashlib.sha256(api_key.encode("utf-8")).hexdigest(),
                scopes=scopes,
                created_at=time.time(),
                revoked_at=None,
                last_used_at=time.time(),
            )
            failed_auth_limiter.record_success(limiter_key)
            return AuthContext(tenant=tenant, key=record)
        result = state.authenticate_customer(api_key)
        if result is None:
            delay = failed_auth_limiter.record_failure(limiter_key)
            state.audit(
                actor="anonymous",
                action="auth.failed",
                detail={
                    "method": "api_key",
                    "key_hash_prefix": key_fingerprint[:12],
                    "retry_after_s": round(delay, 3),
                },
                persist=False,
            )
            raise HTTPException(status_code=401, detail="Invalid or revoked API key")
        failed_auth_limiter.record_success(limiter_key)
        tenant, record = result
        with tenant.lock:
            # Re-read under the tenant lock: a concurrent revoke must not be overwritten
            # by a stale copy of the pre-revoke key record.
            current = tenant.keys.get(record.key_id)
            if current is None or current.revoked_at is not None:
                raise HTTPException(status_code=401, detail="Invalid or revoked API key")
            record = dataclasses.replace(current, last_used_at=time.time())
            tenant.keys[current.key_id] = record
        return AuthContext(tenant=tenant, key=record)

    def require_scope(scope: str):
        """Build a dependency that enforces one API key scope."""

        def _dependency(ctx: AuthContext = Depends(authenticate)) -> AuthContext:
            if not PlatformState.has_scope(ctx.key, scope):
                raise HTTPException(
                    status_code=403,
                    detail=f"API key is missing required scope {scope!r}",
                )
            return ctx

        return _dependency

    def _check_claim(ctx: AuthContext, claimed: str | None) -> None:
        if claimed is not None and claimed != ctx.tenant.tenant_id:
            raise HTTPException(
                status_code=403, detail="tenant_id does not match the authenticated API key"
            )

    # -- Health -------------------------------------------------------------

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        """Return customer API liveness and version."""
        return {
            "status": "ok",
            "service": "causalstream-studio",
            "version": __version__,
            "time": time.time(),
        }

    @app.get("/readyz", response_model=None)
    def readyz() -> JSONResponse | dict[str, Any]:
        """Return readiness based on audit-chain integrity and audit write health."""
        return readiness_response(state, service="causalstream-studio", version=__version__)

    # -- Overview -----------------------------------------------------------

    @app.get("/v1/overview")
    def overview(ctx: AuthContext = Depends(require_scope("read"))) -> dict[str, Any]:
        """Return the tenant KPI strip, activity, rollout, drift and alert summary."""
        overview = state.overview(ctx.tenant.tenant_id)
        overview["caller"] = {
            "key_id": ctx.key.key_id,
            "scopes": list(ctx.key.scopes),
            "can_admin": state.has_scope(ctx.key, "admin"),
            "can_ope": state.has_scope(ctx.key, "ope"),
        }
        return overview

    # -- Features & Streams -------------------------------------------------

    @app.get("/v1/features")
    def features(ctx: AuthContext = Depends(require_scope("read"))) -> dict[str, Any]:
        """Return the feature contract, PIT statistics, leakage audit and watermark lag."""
        return state.features_snapshot(ctx.tenant.tenant_id)

    @app.post("/v1/features/contract")
    def bind_contract(
        req: FeatureContractRequest, ctx: AuthContext = Depends(require_scope("features"))
    ) -> dict[str, Any]:
        """Bind the tenant's versioned feature contract once and return its hash."""
        _check_claim(ctx, req.tenant_id)
        contract = FeatureContract(
            version=req.version,
            name=req.name,
            schema=dict(req.schema_definition),
            transform_spec=dict(req.transform_spec),
            dependencies=dict(req.dependencies),
            max_age_s=req.max_age_s,
            entity=req.entity,
            owner=req.owner,
            missing_value_policy=req.missing_value_policy,
            description=req.description,
        )
        result = state.set_feature_contract(ctx.tenant.tenant_id, contract)
        result.update(state.features_snapshot(ctx.tenant.tenant_id))
        return result

    @app.post("/v1/features/events")
    def write_features(
        req: FeatureWriteRequest, ctx: AuthContext = Depends(require_scope("features"))
    ) -> dict[str, Any]:
        """Atomically validate and write a batch of point-in-time feature events."""
        _check_claim(ctx, req.tenant_id)
        payload = [event.model_dump() for event in req.events]
        return state.write_features(ctx.tenant.tenant_id, payload)

    @app.post("/v1/features/query")
    def query_feature(
        req: FeatureQueryRequest, ctx: AuthContext = Depends(require_scope("read"))
    ) -> dict[str, Any]:
        """Read features as of a timestamp using training (as_of) or serving mode."""
        _check_claim(ctx, req.tenant_id)
        return state.query_feature(
            ctx.tenant.tenant_id,
            entity_id=req.entity_id,
            as_of_ts=req.as_of_ts,
            knowledge_ts=req.knowledge_ts,
            mode=req.mode,
        )

    # -- Catalog & rankers --------------------------------------------------

    @app.get("/v1/catalog/items")
    def catalog_items(
        limit: int = 100, ctx: AuthContext = Depends(require_scope("read"))
    ) -> dict[str, Any]:
        """List catalog items sorted by item id."""
        if limit < 1 or limit > 1000:
            raise HTTPException(status_code=422, detail="limit must be in [1, 1000]")
        return state.list_catalog_items(ctx.tenant.tenant_id, limit=limit)

    @app.post("/v1/catalog/items")
    def upsert_catalog(
        req: CatalogUpsertRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Create or update catalog items with embeddings, uplift and popularity."""
        _check_claim(ctx, req.tenant_id)
        payload = [item.model_dump() for item in req.items]
        return state.register_catalog_items(ctx.tenant.tenant_id, payload)

    @app.get("/v1/methods")
    def methods(
        family: str | None = None,
        status: str | None = None,
        _: AuthContext = Depends(require_scope("read")),
    ) -> dict[str, Any]:
        """Return the unified method registry with optional family and status filters."""
        return state.methods_snapshot(family=family, status=status)

    @app.get("/v1/recommendations/retrieval/status")
    def recommendation_retrieval_status(
        ctx: AuthContext = Depends(require_scope("read")),
    ) -> dict[str, Any]:
        """Return retrieval-backend and retrieval-index diagnostics for the caller's tenant."""
        return state.recommendation_retrieval_status(ctx.tenant.tenant_id)

    @app.get("/v1/rankers")
    def rankers(ctx: AuthContext = Depends(require_scope("read"))) -> dict[str, Any]:
        """Return baseline and candidate policies with the rollout snapshot."""
        return state.rankers_snapshot(ctx.tenant.tenant_id)

    @app.post("/v1/rankers")
    def register_ranker(
        req: PolicyRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Register a baseline or candidate reranking policy."""
        _check_claim(ctx, req.tenant_id)
        return state.register_policy(
            ctx.tenant.tenant_id,
            name=req.name,
            role=req.role,
            uplift_lambda=req.uplift_lambda,
            mmr_diversity=req.mmr_diversity,
            top_k_retrieve=req.top_k_retrieve,
            artifact_digest=req.artifact_digest,
            model_version=req.model_version,
            notes=req.notes,
            actor=f"customer:{ctx.key.key_id}",
        )

    @app.get("/v1/rankers/versions")
    def list_ranker_versions(
        limit: int = 200, ctx: AuthContext = Depends(require_scope("read"))
    ) -> dict[str, Any]:
        """List immutable policy versions, newest first, with current role bindings."""
        if limit < 1 or limit > 1000:
            raise HTTPException(status_code=422, detail="limit must be in [1, 1000]")
        return state.list_policy_versions(ctx.tenant.tenant_id, limit=limit)

    @app.post("/v1/rankers/approve")
    def approve_ranker_version(
        req: PolicyApprovalRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Approve or reject one pending immutable policy version."""
        _check_claim(ctx, req.tenant_id)
        return state.approve_policy_version(
            ctx.tenant.tenant_id,
            version_id=req.version_id,
            decision=req.decision,
            actor=f"customer:{ctx.key.key_id}",
            note=req.note,
        )

    # -- Rank & events ------------------------------------------------------

    @app.post("/v1/rank")
    def rank(req: RankRequest, ctx: AuthContext = Depends(require_scope("rank"))) -> dict[str, Any]:
        """Retrieve, rerank and optionally explore a slate with logged propensities."""
        _check_claim(ctx, req.tenant_id)
        with trace_span("recommendation.rank"):
            return state.rank(ctx.tenant, req.model_dump(exclude_none=True))

    @app.post("/v1/events")
    def events(
        req: EventBatchRequest, ctx: AuthContext = Depends(require_scope("events"))
    ) -> dict[str, Any]:
        """Ingest exposure, click, conversion, purchase or skip events and join rewards."""
        _check_claim(ctx, req.tenant_id)
        payload = []
        for event in req.events:
            data = event.model_dump()
            if data.get("reward") is None and event.value is not None:
                data["reward"] = event.value
            payload.append(data)
        return state.ingest_events(ctx.tenant.tenant_id, payload)

    # -- Experiments & OPE --------------------------------------------------

    @app.post("/v1/ope/evaluate")
    def ope_evaluate(
        req: OPEEvaluateRequest, ctx: AuthContext = Depends(require_scope("ope"))
    ) -> dict[str, Any]:
        """Evaluate IPS/SNIPS/DR/DRos/Switch-DR, diagnostics and the promotion gate."""
        _check_claim(ctx, req.tenant_id)
        return state.evaluate_ope_for_tenant(
            ctx.tenant.tenant_id, req.model_dump(exclude_none=True)
        )

    @app.post("/v1/ope/slate/evaluate")
    def ope_slate_evaluate(
        req: SlateOPEEvaluateRequest, ctx: AuthContext = Depends(require_scope("ope"))
    ) -> dict[str, Any]:
        """Evaluate advisory slate-level IIPS, RIPS and Cascade-DR estimators."""
        _check_claim(ctx, req.tenant_id)
        return state.evaluate_slate_ope_for_tenant(
            ctx.tenant.tenant_id,
            req.model_dump(exclude_none=True),
            actor=f"customer:{ctx.key.key_id}",
        )

    @app.get("/v1/ope/reports/{report_id}/evidence")
    def ope_evidence(
        report_id: str, ctx: AuthContext = Depends(require_scope("ope"))
    ) -> dict[str, Any]:
        """Return an audit-ready evidence bundle for one stored OPE report."""
        return state.ope_evidence_bundle(ctx.tenant.tenant_id, report_id)

    @app.get("/v1/ope/logs")
    def ope_logs(
        limit: int = 500, ctx: AuthContext = Depends(require_scope("ope"))
    ) -> dict[str, Any]:
        """Export completed exploration log rows for offline OPE."""
        if limit < 1 or limit > 5000:
            raise HTTPException(status_code=422, detail="limit must be in [1, 5000]")
        return state.exploration_logs(ctx.tenant.tenant_id, limit=limit)

    @app.get("/v1/ope/history")
    def ope_history(
        limit: int = 20, ctx: AuthContext = Depends(require_scope("ope"))
    ) -> dict[str, Any]:
        """List stored OPE reports and the latest gate state."""
        if limit < 1 or limit > 100:
            raise HTTPException(status_code=422, detail="limit must be in [1, 100]")
        return state.ope_history(ctx.tenant.tenant_id, limit=limit)

    # -- Recommendation experiences -----------------------------------------

    @app.get("/v1/recommendations/overview")
    def recommendations_overview(
        ctx: AuthContext = Depends(require_scope("read")),
    ) -> dict[str, Any]:
        """Return recommendation templates, experiences, workflow and quality."""
        return state.recommendations_overview(ctx.tenant.tenant_id)

    @app.post("/v1/recommendations/experiences")
    def create_recommendation_experience(
        req: RecommendationExperienceRequest,
        ctx: AuthContext = Depends(require_scope("admin")),
    ) -> dict[str, Any]:
        """Create a customer-configurable recommendation experience."""
        _check_claim(ctx, req.tenant_id)
        return state.create_recommendation_experience(
            ctx.tenant.tenant_id,
            req.model_dump(exclude_none=True),
            actor=f"customer:{ctx.key.key_id}",
        )

    @app.post("/v1/recommendations/preview")
    def preview_recommendation(
        req: RecommendationPreviewRequest,
        ctx: AuthContext = Depends(require_scope("read")),
    ) -> dict[str, Any]:
        """Return a personalized recommendation preview with provenance and explanations."""
        _check_claim(ctx, req.tenant_id)
        with trace_span("recommendation.preview"):
            return state.preview_recommendation(
                ctx.tenant.tenant_id, req.model_dump(exclude_none=True)
            )

    @app.post("/v1/recommendations/evaluate")
    def evaluate_recommendations(
        req: RecommendationEvaluateRequest,
        ctx: AuthContext = Depends(require_scope("ope")),
    ) -> dict[str, Any]:
        """Evaluate recommendation quality on temporal holdout interactions."""
        _check_claim(ctx, req.tenant_id)
        return state.evaluate_recommendations(
            ctx.tenant.tenant_id,
            req.model_dump(exclude_none=True),
            actor=f"customer:{ctx.key.key_id}",
        )

    # -- Experiment diagnostics --------------------------------------------

    @app.post("/v1/experiments/analyze")
    def analyze_experiment(
        req: ExperimentAnalyzeRequest,
        ctx: AuthContext = Depends(require_scope("ope")),
    ) -> dict[str, Any]:
        """Run SRM, sequential, CUPED, segment and switchback diagnostics."""
        _check_claim(ctx, req.tenant_id)
        return state.analyze_experiment(
            ctx.tenant.tenant_id,
            req.model_dump(exclude_none=True),
            actor=f"customer:{ctx.key.key_id}",
        )

    # -- Durable ingestion and feature history ------------------------------

    @app.get("/v1/ingestion/status")
    def ingestion_status(
        ctx: AuthContext = Depends(require_scope("read")),
    ) -> dict[str, Any]:
        """Return durable event log and bitemporal feature history status."""
        return state.ingestion_status(ctx.tenant.tenant_id)

    @app.post("/v1/ingestion/outcomes/attribution")
    def outcome_attribution(
        req: OutcomeAttributionRequest,
        ctx: AuthContext = Depends(require_scope("ope")),
    ) -> dict[str, Any]:
        """Attribute durable outcomes to logged decisions within an event-time window."""
        _check_claim(ctx, req.tenant_id)
        return state.outcome_attribution(
            ctx.tenant.tenant_id,
            decision_id=req.decision_id,
            outcome_types=req.outcome_types,
            attribution_window_s=req.attribution_window_s,
        )

    @app.get("/v1/ingestion/dead-letters")
    def ingestion_dead_letters(
        scope: Literal["events", "features", "outcomes"] = "events",
        limit: int = 100,
        ctx: AuthContext = Depends(require_scope("events")),
    ) -> dict[str, Any]:
        """List durable dead-letter entries for events, features or outcome records."""
        return state.ingestion_dead_letters(ctx.tenant.tenant_id, scope=scope, limit=limit)

    @app.post("/v1/ingestion/dead-letters/replay")
    def replay_ingestion_dead_letters(
        scope: Literal["events", "features", "outcomes"] = "events",
        limit: int | None = None,
        ctx: AuthContext = Depends(require_scope("events")),
    ) -> dict[str, Any]:
        """Retry durable dead-letter entries for events, features or outcome records."""
        return state.replay_ingestion_dead_letters(
            ctx.tenant.tenant_id,
            scope=scope,
            limit=limit,
            actor=f"customer:{ctx.key.key_id}",
        )

    @app.get("/v1/ingestion/replay")
    def replay_ingested_events(
        consumer: str = "api",
        limit: int = 100,
        reset: bool = False,
        ctx: AuthContext = Depends(require_scope("events")),
    ) -> dict[str, Any]:
        """Replay durable tenant events from a named consumer cursor."""
        return state.replay_ingested_events(
            ctx.tenant.tenant_id, consumer=consumer, limit=limit, reset=reset
        )

    @app.post("/v1/features/history/query")
    def query_durable_feature_history(
        req: FeatureHistoryQueryRequest,
        ctx: AuthContext = Depends(require_scope("read")),
    ) -> dict[str, Any]:
        """Query durable bitemporal feature history with strict PIT semantics."""
        _check_claim(ctx, req.tenant_id)
        return state.durable_feature_query(
            ctx.tenant.tenant_id,
            entity_id=req.entity_id,
            as_of_ts=req.as_of_ts,
            knowledge_ts=req.knowledge_ts,
            feature_names=req.feature_names,
        )

    # -- Rollout & keys -----------------------------------------------------

    @app.get("/v1/rollout")
    def rollout(ctx: AuthContext = Depends(require_scope("read"))) -> dict[str, Any]:
        """Return rollout stage, traffic share, history and gate readiness."""
        return state.rollout_snapshot(ctx.tenant.tenant_id)

    @app.post("/v1/rollout/advance")
    def rollout_advance(
        req: RolloutReasonRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Advance one rollout stage after validating a fresh bound gate."""
        _check_claim(ctx, req.tenant_id)
        return state.advance_rollout(
            ctx.tenant.tenant_id, reason=req.reason, actor=f"customer:{ctx.key.key_id}"
        )

    @app.post("/v1/rollout/rollback")
    def rollout_rollback(
        req: RolloutReasonRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Immediately roll back the candidate and route all traffic to baseline."""
        _check_claim(ctx, req.tenant_id)
        return state.rollback_rollout(
            ctx.tenant.tenant_id, reason=req.reason, actor=f"customer:{ctx.key.key_id}"
        )

    @app.post("/v1/rollout/reset")
    def rollout_reset(
        req: RolloutReasonRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Reset a rolled-back experiment to shadow with the current candidate."""
        _check_claim(ctx, req.tenant_id)
        return state.reset_rollout(
            ctx.tenant.tenant_id, reason=req.reason, actor=f"customer:{ctx.key.key_id}"
        )

    @app.get("/v1/keys")
    def list_keys(ctx: AuthContext = Depends(require_scope("admin"))) -> dict[str, Any]:
        """List tenant API key metadata without secrets."""
        records = state.list_keys(ctx.tenant.tenant_id)
        return {"keys": [r.as_dict() for r in records], "count": len(records)}

    @app.post("/v1/keys")
    def create_key(
        req: KeyCreateRequest, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Create a scoped API key and return its secret exactly once."""
        _check_claim(ctx, req.tenant_id)
        record, secret = state.create_key(
            ctx.tenant.tenant_id,
            name=req.name,
            scopes=req.scopes,
            actor=f"customer:{ctx.key.key_id}",
        )
        return {
            "key": record.as_dict(),
            "secret": secret,
            "warning": "Store this secret now. It is shown once and only its hash is kept.",
        }

    @app.delete("/v1/keys/{key_id}")
    def delete_key(
        key_id: str, ctx: AuthContext = Depends(require_scope("admin"))
    ) -> dict[str, Any]:
        """Revoke a tenant API key without deleting its audit trail."""
        record = state.revoke_key(ctx.tenant.tenant_id, key_id, actor=f"customer:{ctx.key.key_id}")
        return {"key": record.as_dict()}

    return app


# Expose all scope names for documentation/tests without duplicating constants elsewhere.
__all__ = ["ALL_SCOPES", "AuthContext", "build_customer_app", "app"]

app = build_customer_app()
