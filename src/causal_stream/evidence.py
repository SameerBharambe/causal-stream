"""Evidence-bundle canonicalization, optional HMAC signing and verification.

The OPE evidence bundle returned by the customer API is an unsigned JSON document
containing a report copy, immutable binding fields, the frozen evaluation context
and a scoped audit trail. This module adds an optional, dependency-free integrity layer:

* The signed payload is the canonical strict JSON of the bundle after removing
  ``signature`` and the volatile top-level ``generated_at``/``generated_time``
  fields. The same evaluation therefore has a stable ``content_digest`` across
  repeated reads.
* Signing uses HMAC-SHA256 with a key from ``CAUSALSTREAM_EVIDENCE_SIGNING_KEY``.
  The signature metadata records algorithm, schema version, key id, content
  digest and signing time. A key id defaults to a non-secret fingerprint of the
  key; ``CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID`` can set an explicit id.
* Key rotation is supported with ``CAUSALSTREAM_EVIDENCE_VERIFY_KEYS``, a JSON
  object of ``{"key_id": "secret", ...}``. The active signing key is always
  accepted for verification; old keys remain valid until removed from the JSON
  keyring. Secrets must be at least 16 characters for signing/verification.
* Binding verification checks that the bundle's report, tenant, audit id, input
  digest, policy snapshot/versions, model/evaluator versions and audit trail
  agree with the embedded report.

This is symmetric signing with an application-managed key. It is not KMS-backed
asymmetric signing, does not provide external timestamping, and does not replace
an immutable external evidence store. Those limits are documented in
``docs/LINEAGE_EVIDENCE_REPORT.md``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import time
from collections.abc import Mapping
from typing import Any

EVIDENCE_SIGNING_KEY_ENV = "CAUSALSTREAM_EVIDENCE_SIGNING_KEY"
EVIDENCE_SIGNING_KEY_ID_ENV = "CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID"
EVIDENCE_VERIFY_KEYS_ENV = "CAUSALSTREAM_EVIDENCE_VERIFY_KEYS"
EVIDENCE_SIGNATURE_ALGORITHM = "HMAC-SHA256"
EVIDENCE_SIGNATURE_SCHEMA_VERSION = "causalstream-evidence-signature-v1"
EVIDENCE_VOLATILE_FIELDS = ("generated_at", "generated_time")
_MIN_SECRET_LENGTH = 16
_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class EvidenceError(ValueError):
    """Base error for malformed evidence bundles or signing configuration."""


class EvidenceKeyError(EvidenceError):
    """Raised when a signing or verification key is missing or invalid."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_key_id(key_id: Any) -> str:
    if not isinstance(key_id, str) or not _KEY_ID_PATTERN.fullmatch(key_id):
        raise EvidenceError(
            "key_id must be 1-64 characters using letters, digits, dot, underscore or hyphen"
        )
    return key_id


def _validate_secret(secret: Any) -> str:
    if not isinstance(secret, str):
        raise EvidenceKeyError("evidence signing key must be a string")
    if len(secret) < _MIN_SECRET_LENGTH:
        raise EvidenceKeyError(
            f"evidence signing key must be at least {_MIN_SECRET_LENGTH} characters"
        )
    return secret


def _fingerprint_key(secret: str) -> str:
    return "key-" + hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]


def _validate_signature_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise EvidenceError("evidence signature must be a mapping")
    algorithm = metadata.get("algorithm")
    schema_version = metadata.get("schema_version")
    key_id = metadata.get("key_id")
    content_digest = metadata.get("content_digest")
    signed_at = metadata.get("signed_at")
    signature = metadata.get("signature")
    if algorithm != EVIDENCE_SIGNATURE_ALGORITHM:
        raise EvidenceError(f"unsupported evidence signature algorithm: {algorithm!r}")
    if schema_version != EVIDENCE_SIGNATURE_SCHEMA_VERSION:
        raise EvidenceError(f"unsupported evidence signature schema: {schema_version!r}")
    _validate_key_id(key_id)
    if not isinstance(content_digest, str) or not content_digest.startswith("sha256:"):
        raise EvidenceError("evidence content_digest must be 'sha256:<64 hex>'")
    if not _HEX64_PATTERN.fullmatch(content_digest[7:]):
        raise EvidenceError("evidence content_digest must contain 64 hex characters")
    if (
        isinstance(signed_at, bool)
        or not isinstance(signed_at, (int, float))
        or not math.isfinite(float(signed_at))
    ):
        raise EvidenceError("evidence signed_at must be a finite number")
    if not isinstance(signature, str) or not _HEX64_PATTERN.fullmatch(signature):
        raise EvidenceError("evidence signature must be 64 lowercase hex characters")
    return {
        "algorithm": algorithm,
        "schema_version": schema_version,
        "key_id": key_id,
        "content_digest": content_digest,
        "signed_at": float(signed_at),
        "signature": signature,
    }


def _strict_bundle_copy(bundle: Any) -> dict[str, Any]:
    if not isinstance(bundle, Mapping):
        raise EvidenceError("evidence bundle must be a JSON object")
    try:
        copied = json.loads(json.dumps(dict(bundle), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise EvidenceError("evidence bundle must be strict-JSON serializable") from exc
    if not isinstance(copied, dict):  # pragma: no cover - defensive, dict() above
        raise EvidenceError("evidence bundle must be a JSON object")
    return copied


def _validate_bundle_shape(bundle: Mapping[str, Any]) -> None:
    if not isinstance(bundle.get("report_id"), str) or not bundle["report_id"].strip():
        raise EvidenceError("evidence bundle report_id is required")
    if not isinstance(bundle.get("tenant_id"), str) or not bundle["tenant_id"].strip():
        raise EvidenceError("evidence bundle tenant_id is required")
    if not isinstance(bundle.get("report"), Mapping):
        raise EvidenceError("evidence bundle report must be a mapping")
    if not isinstance(bundle.get("binding"), Mapping):
        raise EvidenceError("evidence bundle binding must be a mapping")
    if "audit_trail" in bundle and not isinstance(bundle["audit_trail"], list):
        raise EvidenceError("evidence bundle audit_trail must be a list")


def canonical_evidence_payload(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Return the deterministic signed payload of an evidence bundle.

    Removes ``signature`` and the volatile top-level ``generated_at`` and
    ``generated_time`` metadata. All report, binding, context and audit-trail data
    remain covered by the digest.
    """
    copied = _strict_bundle_copy(bundle)
    _validate_bundle_shape(copied)
    copied.pop("signature", None)
    for field_name in EVIDENCE_VOLATILE_FIELDS:
        copied.pop(field_name, None)
    return copied


def evidence_content_digest(bundle: Mapping[str, Any]) -> str:
    """Return ``sha256:<hex>`` over the canonical evidence payload."""
    payload = canonical_evidence_payload(bundle)
    return "sha256:" + hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _load_env_keyring(env: Mapping[str, str] | None) -> tuple[dict[str, str], str | None, str]:
    source = os.environ if env is None else env
    keys: dict[str, str] = {}
    raw = source.get(EVIDENCE_VERIFY_KEYS_ENV, "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EvidenceKeyError(
                f"{EVIDENCE_VERIFY_KEYS_ENV} must be a JSON object of key_id to secret"
            ) from exc
        if not isinstance(parsed, dict):
            raise EvidenceKeyError(
                f"{EVIDENCE_VERIFY_KEYS_ENV} must be a JSON object of key_id to secret"
            )
        for raw_key_id, raw_secret in parsed.items():
            key_id = _validate_key_id(raw_key_id)
            keys[key_id] = _validate_secret(raw_secret)
    signing_secret = source.get(EVIDENCE_SIGNING_KEY_ENV, "").strip()
    explicit_id = source.get(EVIDENCE_SIGNING_KEY_ID_ENV, "").strip()
    if explicit_id:
        _validate_key_id(explicit_id)
    if signing_secret:
        _validate_secret(signing_secret)
        key_id = explicit_id or _fingerprint_key(signing_secret)
        if key_id in keys and keys[key_id] != signing_secret:
            raise EvidenceKeyError(
                f"{EVIDENCE_SIGNING_KEY_ENV} conflicts with {EVIDENCE_VERIFY_KEYS_ENV} for key_id"
            )
        keys[key_id] = signing_secret
        return keys, signing_secret, key_id
    return keys, None, explicit_id


def resolve_signing_key(
    *,
    key: str | None = None,
    key_id: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve the active signing secret and key id, validating both."""
    source = os.environ if env is None else env
    if key is None:
        secret = source.get(EVIDENCE_SIGNING_KEY_ENV, "").strip()
        if not secret:
            raise EvidenceKeyError(f"{EVIDENCE_SIGNING_KEY_ENV} is not configured")
        resolved_key_id = key_id or source.get(EVIDENCE_SIGNING_KEY_ID_ENV, "").strip()
    else:
        secret = key
        resolved_key_id = key_id or ""
    secret = _validate_secret(secret)
    resolved_key_id = _validate_key_id(resolved_key_id or _fingerprint_key(secret))
    return secret, resolved_key_id


def _signature_message(payload: Mapping[str, Any], metadata: Mapping[str, Any]) -> bytes:
    signing_input = {
        "payload": payload,
        "signature_metadata": {
            "algorithm": metadata["algorithm"],
            "schema_version": metadata["schema_version"],
            "key_id": metadata["key_id"],
            "content_digest": metadata["content_digest"],
            "signed_at": metadata["signed_at"],
        },
    }
    return _canonical_json(signing_input).encode("utf-8")


def sign_evidence_bundle(
    bundle: Mapping[str, Any],
    *,
    key: str | None = None,
    key_id: str | None = None,
    signed_at: float | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return a copy of an evidence bundle with an HMAC-SHA256 signature.

    Raises:
        EvidenceError: if the bundle is malformed or the key id is invalid.
        EvidenceKeyError: if no valid signing key is configured or supplied.
    """
    secret, resolved_key_id = resolve_signing_key(key=key, key_id=key_id, env=env)
    payload = canonical_evidence_payload(bundle)
    digest = "sha256:" + hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    resolved_signed_at = time.time() if signed_at is None else signed_at
    if (
        isinstance(resolved_signed_at, bool)
        or not isinstance(resolved_signed_at, (int, float))
        or not math.isfinite(float(resolved_signed_at))
    ):
        raise EvidenceError("signed_at must be a finite number")
    metadata: dict[str, Any] = {
        "algorithm": EVIDENCE_SIGNATURE_ALGORITHM,
        "schema_version": EVIDENCE_SIGNATURE_SCHEMA_VERSION,
        "key_id": resolved_key_id,
        "content_digest": digest,
        "signed_at": float(resolved_signed_at),
    }
    signature = hmac.new(
        secret.encode("utf-8"), _signature_message(payload, metadata), hashlib.sha256
    ).hexdigest()
    signed_bundle = _strict_bundle_copy(bundle)
    signed_bundle["signature"] = {**metadata, "signature": signature}
    return signed_bundle


def sign_evidence_bundle_if_configured(
    bundle: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Sign a bundle when the signing-key env var is set; otherwise return a copy.

    Configured but invalid signing settings fail closed with ``EvidenceError``
    rather than silently returning an unsigned bundle.
    """
    source = os.environ if env is None else env
    copied = _strict_bundle_copy(bundle)
    _validate_bundle_shape(copied)
    raw = source.get(EVIDENCE_SIGNING_KEY_ENV, "").strip()
    if not raw:
        return copied
    return sign_evidence_bundle(copied, env=source)


def _safe_equal(left: Any, right: Any) -> bool:
    return _canonical_json(left) == _canonical_json(right)


def verify_evidence_binding(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify internal consistency of report, binding, policy/model versions and audit trail."""
    checks: dict[str, bool] = {}
    errors: list[str] = []
    details: dict[str, Any] = {}
    try:
        copied = _strict_bundle_copy(bundle)
        _validate_bundle_shape(copied)
    except EvidenceError as exc:
        return {"valid": False, "checks": {}, "errors": [str(exc)], "details": {}}
    report = copied["report"]
    binding = copied["binding"]
    report_id = copied["report_id"]

    def _check(name: str, condition: bool, message: str) -> None:
        checks[name] = bool(condition)
        if not condition:
            errors.append(message)

    _check(
        "report_id_matches",
        binding.get("report_id", report_id) == report_id and report.get("report_id") == report_id,
        "bundle report_id does not match the embedded report",
    )
    _check(
        "tenant_id_matches",
        copied["tenant_id"] == report.get("tenant_id")
        and (binding.get("tenant_id", copied["tenant_id"]) == copied["tenant_id"]),
        "bundle tenant_id does not match the embedded report",
    )
    _check(
        "audit_id_matches",
        binding.get("audit_id") == report.get("audit_id"),
        "binding audit_id does not match the embedded report",
    )
    _check(
        "input_digest_matches",
        binding.get("input_digest") == report.get("input_digest"),
        "binding input_digest does not match the embedded report",
    )
    for field_name in (
        "candidate_policy",
        "baseline_policy",
        "catalog_size",
        "feature_contract_hash",
        "policy_snapshot",
        "policy_versions",
        "approval_required",
        "serving_model",
        "model_version",
        "serving_artifact_digest",
        "evaluator_version",
        "rollout_stage",
    ):
        _check(
            f"{field_name}_matches",
            _safe_equal(binding.get(field_name), report.get(field_name)),
            f"binding {field_name} does not match the embedded report",
        )
    audit_trail = copied.get("audit_trail", [])
    trail_complete = copied.get("audit_trail_complete") is True
    _check(
        "audit_trail_complete",
        trail_complete and isinstance(audit_trail, list),
        "evidence audit trail is missing or incomplete",
    )
    audit_id = report.get("audit_id")
    matching_audit = (
        isinstance(audit_id, int)
        and not isinstance(audit_id, bool)
        and any(
            isinstance(entry, Mapping)
            and entry.get("id") == audit_id
            and entry.get("action") == "ope.evaluate"
            and entry.get("resource") == f"report:{report_id}"
            for entry in audit_trail
        )
    )
    _check(
        "audit_reference_matches",
        matching_audit,
        "evaluation audit entry is missing from the evidence audit trail",
    )
    policy_versions = report.get("policy_versions")
    if isinstance(policy_versions, Mapping):
        details["policy_versions"] = {
            role: {
                "version_id": version.get("version_id") if isinstance(version, Mapping) else None,
                "version_digest": version.get("version_digest")
                if isinstance(version, Mapping)
                else None,
                "artifact_digest": version.get("artifact_digest")
                if isinstance(version, Mapping)
                else None,
                "model_version": version.get("model_version")
                if isinstance(version, Mapping)
                else None,
                "status": version.get("status") if isinstance(version, Mapping) else None,
            }
            for role, version in policy_versions.items()
            if role in {"baseline", "candidate"}
        }
    details["report_id"] = report.get("report_id")
    details["audit_id"] = audit_id
    details["input_digest"] = report.get("input_digest")
    details["serving_model"] = report.get("serving_model")
    details["model_version"] = report.get("model_version")
    details["evaluator_version"] = report.get("evaluator_version")
    return {"valid": not errors, "checks": checks, "errors": errors, "details": details}


def verify_evidence_bundle(
    bundle: Mapping[str, Any],
    *,
    keys: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
    require_signature: bool = True,
    require_binding: bool = True,
) -> dict[str, Any]:
    """Verify signature and binding of an evidence bundle; never raises on bad input."""
    errors: list[str] = []
    signed = False
    signature_valid = False
    key_id: str | None = None
    algorithm: str | None = None
    content_digest: str | None = None
    binding_result = verify_evidence_binding(bundle)
    if not isinstance(bundle, Mapping):
        return {
            "valid": False,
            "signed": False,
            "signature_valid": False,
            "key_id": None,
            "algorithm": None,
            "content_digest": None,
            "require_signature": require_signature,
            "require_binding": require_binding,
            "binding": binding_result,
            "errors": ["evidence bundle must be a JSON object"],
        }
    try:
        payload = canonical_evidence_payload(bundle)
        digest = "sha256:" + hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        content_digest = digest
    except EvidenceError as exc:
        payload = None
        errors.append(str(exc))
    raw_signature = bundle.get("signature")
    if raw_signature is None:
        if require_signature:
            errors.append("evidence bundle is not signed")
    else:
        signed = True
        try:
            metadata = _validate_signature_metadata(raw_signature)
            key_id = metadata["key_id"]
            algorithm = metadata["algorithm"]
            signed_at = metadata["signed_at"]
            if content_digest is not None and metadata["content_digest"] != content_digest:
                errors.append("signed content_digest does not match the bundle content")
            keyring: dict[str, str]
            if keys is not None:
                if not isinstance(keys, Mapping):
                    raise EvidenceKeyError("verification keys must be a mapping")
                keyring = {}
                for raw_key, raw_secret in keys.items():
                    kid = _validate_key_id(raw_key)
                    keyring[kid] = _validate_secret(raw_secret)
            else:
                keyring, _, _ = _load_env_keyring(env)
            secret = keyring.get(key_id)
            if secret is None:
                errors.append(f"no verification key is available for key_id {key_id!r}")
            elif payload is not None:
                message_metadata = {**metadata, "signed_at": signed_at}
                expected = hmac.new(
                    secret.encode("utf-8"),
                    _signature_message(payload, message_metadata),
                    hashlib.sha256,
                ).hexdigest()
                signature_valid = hmac.compare_digest(expected, metadata["signature"])
                if not signature_valid:
                    errors.append("evidence signature is invalid")
        except EvidenceError as exc:
            errors.append(str(exc))
    if require_binding and not binding_result["valid"]:
        errors.extend(f"binding: {error}" for error in binding_result["errors"])
    valid = not errors and signature_valid if require_signature else not errors
    if signed and not signature_valid and require_signature:
        valid = False
    if require_binding:
        valid = valid and bool(binding_result["valid"])
    if not require_signature:
        valid = not errors and (bool(binding_result["valid"]) if require_binding else True)
    return {
        "valid": bool(valid),
        "signed": signed,
        "signature_valid": signature_valid,
        "key_id": key_id,
        "algorithm": algorithm,
        "content_digest": content_digest,
        "require_signature": require_signature,
        "require_binding": require_binding,
        "binding": binding_result,
        "errors": errors,
    }


__all__ = [
    "EVIDENCE_SIGNATURE_ALGORITHM",
    "EVIDENCE_SIGNATURE_SCHEMA_VERSION",
    "EVIDENCE_SIGNING_KEY_ENV",
    "EVIDENCE_SIGNING_KEY_ID_ENV",
    "EVIDENCE_VERIFY_KEYS_ENV",
    "EVIDENCE_VOLATILE_FIELDS",
    "EvidenceError",
    "EvidenceKeyError",
    "canonical_evidence_payload",
    "evidence_content_digest",
    "resolve_signing_key",
    "sign_evidence_bundle",
    "sign_evidence_bundle_if_configured",
    "verify_evidence_binding",
    "verify_evidence_bundle",
]
