"""Typed decision-lifecycle contract, provenance record and verification.

One decision record captures what a customer-facing decision used and produced:
tenant/project identity, decision type, point-in-time context, scored candidates,
policy/constraint versions, model/artifact versions, propensity status, execution
state, outcome linkage, evaluation eligibility and immutable evidence references.

The record is a strict-JSON document with a canonical SHA-256 ``record_digest``.
The digest proves integrity of the record itself. It does not prove that a policy
is correct, approved or causally effective; those are separate lifecycle gates.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

DECISION_RECORD_SCHEMA_VERSION = "causalstream.decision-record.v1"
DECISION_TYPES = frozenset({"recommendation"})
EXECUTION_STATUSES = frozenset({"preview_only", "served", "fallback"})
REQUIRED_SECTIONS: tuple[str, ...] = (
    "schema_version",
    "decision_id",
    "tenant_id",
    "project_id",
    "decision_type",
    "produced_at",
    "as_of_ts",
    "context",
    "candidates",
    "policy",
    "model",
    "propensity",
    "provenance",
    "execution",
    "outcome_linkage",
    "evaluation_eligibility",
    "immutable_evidence_refs",
    "answers",
    "record_digest",
)


class DecisionRecordError(ValueError):
    """Raised when a decision record is malformed or fails digest verification."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strict_json(value: Any, name: str) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise DecisionRecordError(f"{name} must be strict-JSON serializable") from exc


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DecisionRecordError(f"{name} must be a non-empty string")
    return value.strip()


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionRecordError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise DecisionRecordError(f"{name} must be finite")
    return result


def _optional_finite(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _finite_number(value, name)


def decision_record_digest(payload: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 digest of a decision record without its digest field.

    ``answers.reproduce.record_digest`` is a copy of the digest, so it is normalized
    before hashing. The verifier still checks that the copy matches after the digest
    check.
    """
    body = {key: value for key, value in payload.items() if key != "record_digest"}
    answers = body.get("answers")
    if isinstance(answers, Mapping):
        reproduce = answers.get("reproduce")
        if isinstance(reproduce, Mapping) and "record_digest" in reproduce:
            body = dict(body)
            body["answers"] = dict(answers)
            body["answers"]["reproduce"] = {**reproduce, "record_digest": None}
    return "sha256:" + hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _candidate_rows(
    items: Any, propensities: Sequence[float] | None
) -> tuple[list[dict[str, Any]], list[float] | None]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise DecisionRecordError("response.items must be a list")
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(items):
        if not isinstance(raw, Mapping):
            raise DecisionRecordError("response items must be mappings")
        item_id = raw.get("item_id")
        if isinstance(item_id, bool) or not isinstance(item_id, (int, str)):
            raise DecisionRecordError("response item_id must be an integer or string")
        rank = raw.get("rank", index + 1)
        if isinstance(rank, bool) or not isinstance(rank, (int, float)):
            raise DecisionRecordError("candidate rank must be numeric")
        row: dict[str, Any] = {
            "item_id": item_id,
            "rank": int(rank),
            "source": str(raw.get("source") or "unknown"),
            "score": _finite_number(raw.get("score", 0.0), "candidate.score"),
        }
        for key in (
            "retrieval_score",
            "ctr_pred",
            "uplift_score",
            "propensity",
            "base_score",
            "rerank_adjustment",
            "novelty",
        ):
            if key in raw and raw[key] is not None:
                row[key] = _finite_number(raw[key], f"candidate.{key}")
        raw_categories = raw.get("categories")
        if isinstance(raw_categories, Sequence) and not isinstance(raw_categories, (str, bytes)):
            row["categories"] = [str(value) for value in raw_categories]
        for source_key in ("score_components", "components"):
            value = raw.get(source_key)
            if isinstance(value, Mapping):
                row["components"] = {
                    str(key): _finite_number(number, f"candidate.components.{key}")
                    for key, number in value.items()
                }
                break
        contributions = raw.get("contributions")
        if isinstance(contributions, Mapping):
            row["contributions"] = {
                str(key): _finite_number(number, f"candidate.contributions.{key}")
                for key, number in contributions.items()
            }
        explanation = raw.get("explanation")
        if isinstance(explanation, str) and explanation.strip():
            row["explanation"] = explanation.strip()
        reasons = raw.get("reasons")
        if isinstance(reasons, Sequence) and not isinstance(reasons, (str, bytes)):
            row["reasons"] = [str(value) for value in reasons]
        rows.append(row)
    resolved: list[float] | None = None
    if propensities is not None:
        resolved = [_finite_number(value, "propensity") for value in propensities]
        if len(resolved) != len(rows):
            raise DecisionRecordError("propensities length must match candidate count")
        if any(value <= 0.0 or value > 1.0 for value in resolved):
            raise DecisionRecordError("propensities must be in (0, 1]")
        for row, value in zip(rows, resolved, strict=True):
            row["propensity"] = value
    elif rows and all("propensity" in row for row in rows):
        collected = [float(row["propensity"]) for row in rows]
        if all(0.0 < value <= 1.0 for value in collected):
            resolved = collected
    if not rows:
        resolved = None
    return rows, resolved


def _safe_bool(value: Any) -> bool:
    return bool(value) if isinstance(value, (bool, int)) else False


def build_recommendation_decision_record(
    *,
    tenant_id: str,
    project_id: str | None,
    response: Mapping[str, Any],
    experience_config: Mapping[str, Any] | None = None,
    feature_contract: Mapping[str, Any] | None = None,
    produced_at: float | None = None,
    execution_status: str = "preview_only",
    context_features: Mapping[str, Any] | None = None,
    propensities: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build a strict-JSON provenance record from a recommendation response.

    ``response`` may be either a preview response or a served rank response. The
    builder never invents propensities, outcomes, approvals or causal evidence;
    absent information is recorded explicitly as absent.
    """
    if not isinstance(response, Mapping):
        raise DecisionRecordError("response must be a mapping")
    if execution_status not in EXECUTION_STATUSES:
        raise DecisionRecordError(f"unsupported execution status {execution_status!r}")
    decision_id = _required_text(response.get("request_id"), "response.request_id")
    tenant = _required_text(tenant_id, "tenant_id")
    project = _required_text(project_id or tenant, "project_id")
    as_of_ts = _optional_finite(response.get("as_of_ts"), "response.as_of_ts")
    if as_of_ts is None:
        as_of_ts = _optional_finite(response.get("timestamp"), "response.timestamp")
    if as_of_ts is None:
        raise DecisionRecordError("response must carry as_of_ts or timestamp")
    produced = time.time() if produced_at is None else _finite_number(produced_at, "produced_at")
    rows, resolved_props = _candidate_rows(response.get("items", []), propensities)

    config_copy = _strict_json(dict(experience_config or {}), "experience_config")
    config_digest = (
        "sha256:" + hashlib.sha256(_canonical_json(config_copy).encode("utf-8")).hexdigest()
    )
    contract_copy = _strict_json(dict(feature_contract or {}), "feature_contract")
    contract_hash = contract_copy.get("feature_contract_hash") or contract_copy.get("contract_hash")
    contract_version = contract_copy.get("feature_contract_version") or contract_copy.get("version")
    raw_model = response.get("model")
    if isinstance(raw_model, Mapping):
        model = _strict_json(dict(raw_model), "response.model")
    else:
        model = {
            "model_version": response.get("model_version")
            or response.get("serving_model")
            or "unknown",
            "serving_artifact_digest": response.get("serving_artifact_digest"),
        }
    funnel_raw = response.get("funnel")
    funnel = _strict_json(funnel_raw if funnel_raw is not None else [], "response.funnel")
    contributions_raw = response.get("source_contributions")
    source_contributions = _strict_json(
        contributions_raw if contributions_raw is not None else [], "response.source_contributions"
    )
    constraints_raw = response.get("constraints_applied")
    constraints = (
        [str(value) for value in constraints_raw]
        if isinstance(constraints_raw, Sequence) and not isinstance(constraints_raw, (str, bytes))
        else []
    )
    context_map = _strict_json(dict(context_features or {}), "context_features")
    context: dict[str, Any] = {
        "as_of_ts": as_of_ts,
        "cold_start": _safe_bool(response.get("cold_start")),
        "personalization_mode": response.get("personalization_mode"),
        "catalog_size": response.get("catalog_size"),
        "funnel": funnel,
        "feature_contract_hash": contract_hash,
        "feature_contract_version": contract_version,
        "context_features": context_map,
    }
    approval_raw = response.get("policy_approval")
    approval = (
        _strict_json(dict(approval_raw), "response.policy_approval")
        if isinstance(approval_raw, Mapping)
        else {}
    )
    approved_by = (
        approval.get("approved_by") if isinstance(approval.get("approved_by"), str) else None
    )
    if approved_by is None and isinstance(response.get("approved_by"), str):
        approved_by = str(response.get("approved_by"))
    approved_at = _optional_finite(approval.get("approved_at"), "policy_approval.approved_at")
    policy: dict[str, Any] = {
        "experience_id": response.get("experience_id"),
        "policy_version_id": response.get("policy_version_id"),
        "served_policy": response.get("served_policy"),
        "logging_policy": response.get("logging_policy"),
        "target_policy_name": response.get("target_policy_name"),
        "baseline_policy_name": response.get("baseline_policy_name"),
        "baseline_policy_version_id": response.get("baseline_policy_version_id"),
        "candidate_policy_version_id": response.get("candidate_policy_version_id"),
        "policy_config_hash": response.get("policy_config_hash"),
        "approval_status": approval.get("status")
        if isinstance(approval.get("status"), str)
        else None,
        "approved_by": approved_by,
        "approved_at": approved_at,
        "constraints_applied": constraints,
        "experience_config_digest": config_digest,
    }
    propensity_block: dict[str, Any] = {
        "available": resolved_props is not None,
        "values": resolved_props,
        "note": (
            "Logged behavior propensities for OPE."
            if resolved_props is not None
            else "No logged propensities are attached to this decision record."
        ),
    }
    provenance: dict[str, Any] = {
        "request_id": decision_id,
        "config_digest": config_digest,
        "source_contributions": source_contributions,
        "retrieval_pool_size": response.get("retrieval_pool_size")
        or (funnel.get("ranked_candidates") if isinstance(funnel, Mapping) else None),
        "retrieval_index_version": response.get("retrieval_index_version"),
        "feature_contract_hash": contract_hash,
        "model": model,
        "funnel": funnel,
    }
    execution: dict[str, Any] = {
        "status": execution_status,
        "slate_item_ids": [row["item_id"] for row in rows],
        "latency_ms": _optional_finite(response.get("latency_ms"), "response.latency_ms"),
    }
    reasons: list[str] = []
    if execution_status == "preview_only":
        reasons.append("preview responses are not logged as exposures")
    elif execution_status == "fallback":
        reasons.append("fallback or degraded responses are not eligible for policy OPE")
    if resolved_props is None:
        reasons.append("no logged propensities are attached")
    evaluation_eligibility: dict[str, Any] = {
        "eligible_for_ope": not reasons,
        "requires_logged_exposure": True,
        "requires_logged_propensity": True,
        "reasons": reasons,
    }
    evidence_refs = [f"decision:{tenant}:{decision_id}"]
    if contract_hash:
        evidence_refs.append(f"feature_contract:{contract_hash}")
    model_version = model.get("model_version") if isinstance(model, Mapping) else None
    evidence_refs.append(f"model:{model_version or 'unknown'}")
    policy_ref = policy.get("policy_version_id") or policy.get("experience_id") or "default-policy"
    evidence_refs.append(f"policy:{policy_ref}")
    top = rows[0] if rows else None
    top_sources = list(
        dict.fromkeys(str(row["source"]) for row in rows if row.get("source") != "unknown")
    )
    answers: dict[str, Any] = {
        "why": (
            str(top.get("explanation") or f"Ranked by source {top['source']}.")
            if top is not None
            else "No candidates were returned."
        ),
        "alternatives": {
            "candidate_sources": top_sources,
            "source_contributions": source_contributions,
            "retrieval_pool_size": provenance["retrieval_pool_size"],
            "candidates_considered": (
                funnel.get("deduped_candidates")
                if isinstance(funnel, Mapping)
                else response.get("candidates_considered")
            ),
        },
        "evidence": {
            "references": evidence_refs,
            "model": model,
            "feature_contract_hash": contract_hash,
            "measurement_note": (
                "This record explains a ranking decision. It is not causal evidence of "
                "incremental impact; attach an OPE report or controlled experiment for that."
            ),
        },
        "risks_and_assumptions": [
            "Scores are predicted ranking signals, not measured incremental outcomes.",
            "The record digest proves integrity of this record, not correctness of the policy.",
            "Outcome and rollout results are not attached unless separately linked.",
        ],
        "approved_by": approved_by,
        "after_rollout": (
            "No outcome or rollout result is attached to this decision record. "
            "Link outcomes by decision_id/request_id through exposure and outcome logging."
        ),
        "reproduce": {
            "request_id": decision_id,
            "as_of_ts": as_of_ts,
            "config_digest": config_digest,
            "config": config_copy,
            "feature_contract_hash": contract_hash,
            "user_id": response.get("user_id"),
            "k": response.get("k"),
            "context_features": context_map,
            "record_digest": None,
        },
    }
    payload: dict[str, Any] = {
        "schema_version": DECISION_RECORD_SCHEMA_VERSION,
        "decision_id": decision_id,
        "tenant_id": tenant,
        "project_id": project,
        "decision_type": "recommendation",
        "produced_at": produced,
        "as_of_ts": as_of_ts,
        "context": context,
        "candidates": rows,
        "policy": policy,
        "model": model,
        "propensity": propensity_block,
        "provenance": provenance,
        "execution": execution,
        "outcome_linkage": {
            "linked": False,
            "decision_id": decision_id,
            "note": "Link outcomes by decision_id/request_id through exposure and outcome logging.",
        },
        "evaluation_eligibility": evaluation_eligibility,
        "immutable_evidence_refs": evidence_refs,
        "answers": answers,
    }
    strict_payload = _strict_json(payload, "decision record")
    digest = decision_record_digest(strict_payload)
    strict_payload["answers"]["reproduce"]["record_digest"] = digest
    strict_payload["record_digest"] = digest
    return _strict_json(strict_payload, "decision record")


def verify_decision_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Verify shape, strict JSON, candidate ranks and the canonical record digest."""
    if not isinstance(record, Mapping):
        raise DecisionRecordError("decision record must be a mapping")
    copied = _strict_json(dict(record), "decision record")
    missing = [key for key in REQUIRED_SECTIONS if key not in copied]
    if missing:
        raise DecisionRecordError(f"decision record is missing sections: {missing}")
    if copied["schema_version"] != DECISION_RECORD_SCHEMA_VERSION:
        raise DecisionRecordError("unsupported decision record schema version")
    _required_text(copied["decision_id"], "decision_id")
    _required_text(copied["tenant_id"], "tenant_id")
    _required_text(copied["project_id"], "project_id")
    if copied["decision_type"] not in DECISION_TYPES:
        raise DecisionRecordError("unsupported decision_type")
    _finite_number(copied["produced_at"], "produced_at")
    _finite_number(copied["as_of_ts"], "as_of_ts")
    candidates = copied["candidates"]
    if not isinstance(candidates, list):
        raise DecisionRecordError("candidates must be a list")
    ranks: list[int] = []
    for row in candidates:
        if not isinstance(row, Mapping):
            raise DecisionRecordError("candidate entries must be mappings")
        if isinstance(row.get("item_id"), bool) or not isinstance(row.get("item_id"), (int, str)):
            raise DecisionRecordError("candidate item_id must be an integer or string")
        rank = row.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise DecisionRecordError("candidate rank must be an integer")
        ranks.append(rank)
        _finite_number(row.get("score"), "candidate.score")
    if ranks != list(range(1, len(ranks) + 1)):
        raise DecisionRecordError("candidate ranks must be contiguous from 1")
    expected = decision_record_digest(copied)
    if copied.get("record_digest") != expected:
        raise DecisionRecordError("decision record digest does not match its content")
    reproduce = copied["answers"].get("reproduce") if isinstance(copied["answers"], Mapping) else {}
    if not isinstance(reproduce, Mapping) or reproduce.get("record_digest") != expected:
        raise DecisionRecordError("answers.reproduce.record_digest must match the record digest")
    return {
        "valid": True,
        "decision_id": copied["decision_id"],
        "record_digest": expected,
        "candidate_count": len(candidates),
    }
