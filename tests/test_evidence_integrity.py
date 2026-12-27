from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from conftest import ApiEnv

from causal_stream.evidence import (
    EVIDENCE_SIGNATURE_SCHEMA_VERSION,
    EVIDENCE_SIGNING_KEY_ENV,
    EVIDENCE_SIGNING_KEY_ID_ENV,
    EVIDENCE_VERIFY_KEYS_ENV,
    EvidenceError,
    EvidenceKeyError,
    canonical_evidence_payload,
    evidence_content_digest,
    resolve_signing_key,
    sign_evidence_bundle,
    sign_evidence_bundle_if_configured,
    verify_evidence_binding,
    verify_evidence_bundle,
)

SECRET_OLD = "old-evidence-signing-secret-0123456789"
SECRET_NEW = "new-evidence-signing-secret-0123456789"


def _headers(env: ApiEnv) -> dict[str, str]:
    return {"X-API-Key": env.customer_key}


def _passing_ope_payload() -> dict[str, Any]:
    n = 200
    return {
        "rewards": [1.0, 1.0, 0.0, 1.0] * (n // 4),
        "propensities": [0.5] * n,
        "predicted_rewards": [0.7] * n,
        "action_match": [1.0] * n,
        "baseline_predicted_rewards": [0.3] * n,
        "baseline_action_match": [0.2] * n,
        "baseline_value": 0.5,
        "ece": 0.05,
        "ece_threshold": 0.15,
        "min_ess": 100.0,
        "n_bootstrap": 60,
        "refutations": {
            "placebo_passed": True,
            "rcc_passed": True,
            "subset_passed": True,
        },
    }


def _policy_version(role: str, version_id: str, version_digest: str) -> dict[str, Any]:
    return {
        "version_id": version_id,
        "policy_name": "candidate_v2" if role == "candidate" else "baseline",
        "role": role,
        "version_number": 1,
        "version_digest": version_digest,
        "config_digest": "c" * 64,
        "artifact_digest": "sha256:" + "a" * 64,
        "model_version": "0.2.0",
        "status": "approved",
        "notes": "test",
        "created_at": 1_700_000_000.0,
        "created_by": "tenant",
        "approved_at": 1_700_000_001.0,
        "approved_by": "tenant",
        "approval_note": "ok",
    }


def _sample_bundle() -> dict[str, Any]:
    report_id = "ope_abc123"
    audit_id = 7
    policy_versions = {
        "baseline": _policy_version("baseline", "pv_base", "b" * 64),
        "candidate": _policy_version("candidate", "pv_cand", "d" * 64),
    }
    report: dict[str, Any] = {
        "report_id": report_id,
        "tenant_id": "acme",
        "timestamp": 1_700_000_000.0,
        "time": "2023-11-14T22:13:20Z",
        "candidate_policy": "candidate_v2",
        "baseline_policy": "baseline",
        "catalog_size": 12,
        "feature_contract_hash": "f" * 16,
        "input_digest": "i" * 64,
        "evaluator_version": "0.2.0",
        "serving_model": "two_stage_causal_numpy_reranker",
        "model_version": "0.2.0",
        "rollout_stage": "shadow",
        "policy_snapshot": {
            "baseline": {"name": "baseline", "uplift_lambda": 0.35},
            "candidate": {"name": "candidate_v2", "uplift_lambda": 0.5},
        },
        "policy_versions": policy_versions,
        "approval_required": True,
        "audit_id": audit_id,
        "gate": {"passed": True, "checks": [], "failed_checks": []},
        "ope": {"ess": 150.0, "estimators": {"dr": {"value": 1.0}}},
    }
    binding = {
        "audit_id": audit_id,
        "candidate_policy": report["candidate_policy"],
        "baseline_policy": report["baseline_policy"],
        "catalog_size": report["catalog_size"],
        "feature_contract_hash": report["feature_contract_hash"],
        "policy_snapshot": copy.deepcopy(report["policy_snapshot"]),
        "policy_versions": copy.deepcopy(policy_versions),
        "approval_required": report["approval_required"],
        "input_digest": report["input_digest"],
        "serving_model": report["serving_model"],
        "model_version": report["model_version"],
        "evaluator_version": report["evaluator_version"],
        "rollout_stage": report["rollout_stage"],
    }
    audit_entry = {
        "id": audit_id,
        "timestamp": 1_700_000_000.0,
        "actor": "tenant",
        "action": "ope.evaluate",
        "tenant_id": "acme",
        "resource": f"report:{report_id}",
        "detail": {"input_digest": report["input_digest"]},
        "ip": "127.0.0.1",
        "prev_hash": "0" * 64,
        "entry_hash": "1" * 64,
    }
    return {
        "tenant_id": "acme",
        "report_id": report_id,
        "generated_at": 1_700_000_002.0,
        "generated_time": "2023-11-14T22:13:22Z",
        "report": report,
        "binding": binding,
        "current_context": {"gate_matches_current": True, "report_is_latest": True},
        "exploration_logs": {"logged_decisions": 10, "dropped": 0, "completed_rows": 8},
        "audit_trail": [audit_entry],
        "audit_trail_complete": True,
    }


def _real_bundle(api_env: ApiEnv) -> dict[str, Any]:
    registered = api_env.customer.post(
        "/v1/rankers",
        headers=_headers(api_env),
        json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
    )
    assert registered.status_code == 200, registered.text
    evaluated = api_env.customer.post(
        "/v1/ope/evaluate",
        headers=_headers(api_env),
        json=_passing_ope_payload(),
    )
    assert evaluated.status_code == 200, evaluated.text
    report = evaluated.json()
    response = api_env.customer.get(
        f"/v1/ope/reports/{report['report_id']}/evidence",
        headers=_headers(api_env),
    )
    assert response.status_code == 200, response.text
    bundle: dict[str, Any] = response.json()
    return bundle


def test_canonical_digest_is_reproducible_and_ignores_volatile_fields() -> None:
    bundle = _sample_bundle()
    digest = evidence_content_digest(bundle)
    assert digest.startswith("sha256:")
    assert len(digest) == 71
    changed_volatile = copy.deepcopy(bundle)
    changed_volatile["generated_at"] = 1_900_000_000.0
    changed_volatile["generated_time"] = "2030-01-01T00:00:00Z"
    changed_volatile["signature"] = {"ignored": True}
    assert evidence_content_digest(changed_volatile) == digest
    payload = canonical_evidence_payload(changed_volatile)
    assert "signature" not in payload
    assert "generated_at" not in payload
    assert "generated_time" not in payload
    assert payload["report"]["input_digest"] == "i" * 64
    changed = copy.deepcopy(bundle)
    changed["report"]["input_digest"] = "x" * 64
    assert evidence_content_digest(changed) != digest


def test_sign_verify_determinism_tamper_and_malformed_cases() -> None:
    bundle = _sample_bundle()
    env = {
        EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW,
        EVIDENCE_SIGNING_KEY_ID_ENV: "primary-2026",
    }
    first = sign_evidence_bundle(bundle, env=env, signed_at=1_700_000_010.0)
    second = sign_evidence_bundle(bundle, env=env, signed_at=1_700_000_010.0)
    assert first == second
    assert "signature" not in bundle
    signature = first["signature"]
    assert signature["algorithm"] == "HMAC-SHA256"
    assert signature["schema_version"] == EVIDENCE_SIGNATURE_SCHEMA_VERSION
    assert signature["key_id"] == "primary-2026"
    assert signature["content_digest"] == evidence_content_digest(bundle)
    assert len(signature["signature"]) == 64
    assert SECRET_NEW not in json.dumps(first)

    verified = verify_evidence_bundle(first, env=env)
    assert verified["valid"] is True
    assert verified["signed"] is True
    assert verified["signature_valid"] is True
    assert verified["key_id"] == "primary-2026"
    assert verified["binding"]["valid"] is True
    assert verified["binding"]["details"]["policy_versions"]["candidate"]["version_id"] == (
        "pv_cand"
    )
    assert verified["binding"]["details"]["policy_versions"]["baseline"]["version_id"] == (
        "pv_base"
    )
    assert verified["binding"]["details"]["model_version"] == "0.2.0"
    assert verified["binding"]["details"]["evaluator_version"] == "0.2.0"

    assert (
        verify_evidence_bundle(
            first,
            keys={"primary-2026": SECRET_NEW},
            require_binding=True,
        )["valid"]
        is True
    )

    tampered_report = copy.deepcopy(first)
    tampered_report["report"]["gate"]["passed"] = False
    tampered_result = verify_evidence_bundle(tampered_report, env=env)
    assert tampered_result["valid"] is False
    assert tampered_result["signature_valid"] is False
    assert any("signature is invalid" in error for error in tampered_result["errors"])

    tampered_signature = copy.deepcopy(first)
    tampered_signature["signature"]["signature"] = "0" * 64
    assert verify_evidence_bundle(tampered_signature, env=env)["valid"] is False

    unsigned_result = verify_evidence_bundle(bundle, env=env)
    assert unsigned_result["valid"] is False
    assert unsigned_result["signed"] is False
    assert "evidence bundle is not signed" in unsigned_result["errors"]
    unsigned_ok = verify_evidence_bundle(bundle, env=env, require_signature=False)
    assert unsigned_ok["valid"] is True
    unsigned_bad_binding = copy.deepcopy(bundle)
    unsigned_bad_binding["binding"]["input_digest"] = "z" * 64
    assert (
        verify_evidence_bundle(unsigned_bad_binding, env=env, require_signature=False)["valid"]
        is False
    )
    assert (
        verify_evidence_bundle(unsigned_bad_binding, env=env, require_binding=False)["valid"]
        is False
    )

    malformed_signature = copy.deepcopy(first)
    malformed_signature["signature"] = {"algorithm": "HMAC-SHA256"}
    bad_sig_result = verify_evidence_bundle(malformed_signature, env=env)
    assert bad_sig_result["valid"] is False
    assert any("schema" in error for error in bad_sig_result["errors"])

    assert verify_evidence_bundle(["not", "a", "bundle"], env=env)["valid"] is False  # type: ignore[arg-type]
    with pytest.raises(EvidenceError):
        sign_evidence_bundle(["not", "a", "bundle"], env=env)  # type: ignore[arg-type]
    with pytest.raises(EvidenceError):
        sign_evidence_bundle({"report_id": "x"}, env=env)
    with pytest.raises(EvidenceKeyError):
        sign_evidence_bundle(bundle, env={})
    with pytest.raises(EvidenceKeyError):
        resolve_signing_key(key="short", env={})
    with pytest.raises(EvidenceError):
        resolve_signing_key(key=SECRET_NEW, key_id="bad key id!", env={})
    with pytest.raises(EvidenceError):
        sign_evidence_bundle(bundle, env=env, signed_at=float("nan"))
    with pytest.raises(EvidenceError):
        evidence_content_digest(
            {
                "report_id": "x",
                "tenant_id": "acme",
                "report": {},
                "binding": {},
                "bad": float("nan"),
            }
        )


def test_key_rotation_and_optional_signing_configuration() -> None:
    bundle = _sample_bundle()
    old_env = {
        EVIDENCE_SIGNING_KEY_ENV: SECRET_OLD,
        EVIDENCE_SIGNING_KEY_ID_ENV: "old-key",
    }
    signed_old = sign_evidence_bundle(bundle, env=old_env, signed_at=100.0)
    assert signed_old["signature"]["key_id"] == "old-key"

    rotation_env = {
        EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW,
        EVIDENCE_SIGNING_KEY_ID_ENV: "new-key",
        EVIDENCE_VERIFY_KEYS_ENV: json.dumps({"old-key": SECRET_OLD}),
    }
    assert verify_evidence_bundle(signed_old, env=rotation_env)["valid"] is True
    signed_new = sign_evidence_bundle(bundle, env=rotation_env, signed_at=200.0)
    assert signed_new["signature"]["key_id"] == "new-key"
    assert verify_evidence_bundle(signed_new, env=rotation_env)["valid"] is True
    new_only_env = {
        EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW,
        EVIDENCE_SIGNING_KEY_ID_ENV: "new-key",
    }
    old_after_rotation = verify_evidence_bundle(signed_old, env=new_only_env)
    assert old_after_rotation["valid"] is False
    assert any("no verification key" in error for error in old_after_rotation["errors"])

    with pytest.raises(EvidenceKeyError):
        sign_evidence_bundle(bundle, env={EVIDENCE_VERIFY_KEYS_ENV: "{bad-json"})
    bad_keyring = verify_evidence_bundle(signed_old, env={EVIDENCE_VERIFY_KEYS_ENV: "{bad-json"})
    assert bad_keyring["valid"] is False
    assert any("JSON object" in error for error in bad_keyring["errors"])
    conflict_env = {
        EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW,
        EVIDENCE_SIGNING_KEY_ID_ENV: "shared",
        EVIDENCE_VERIFY_KEYS_ENV: json.dumps({"shared": SECRET_OLD}),
    }
    conflict = verify_evidence_bundle(signed_old, env=conflict_env)
    assert conflict["valid"] is False
    assert any("conflicts" in error for error in conflict["errors"])
    short_env = {EVIDENCE_SIGNING_KEY_ENV: "too-short"}
    with pytest.raises(EvidenceKeyError):
        sign_evidence_bundle_if_configured(bundle, env=short_env)
    unsigned_copy = sign_evidence_bundle_if_configured(bundle, env={})
    assert "signature" not in unsigned_copy
    assert unsigned_copy == bundle
    assert unsigned_copy is not bundle
    fingerprint_env = {EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW}
    fp_signed = sign_evidence_bundle(bundle, env=fingerprint_env, signed_at=1.0)
    assert fp_signed["signature"]["key_id"].startswith("key-")
    assert verify_evidence_bundle(fp_signed, env=fingerprint_env)["valid"] is True


def test_binding_verification_detects_version_model_and_audit_mismatches() -> None:
    bundle = _sample_bundle()
    assert verify_evidence_binding(bundle)["valid"] is True

    mutations = [
        lambda b: b["binding"].__setitem__("policy_versions", {}),
        lambda b: b["report"]["policy_versions"]["candidate"].__setitem__("version_id", "pv_other"),
        lambda b: b["binding"].__setitem__("model_version", "9.9.9"),
        lambda b: b["report"].__setitem__("evaluator_version", "9.9.9"),
        lambda b: b["binding"].__setitem__("input_digest", "u" * 64),
        lambda b: b["binding"].__setitem__("audit_id", 999),
        lambda b: b.__setitem__("tenant_id", "other"),
        lambda b: b.__setitem__("report_id", "ope_other"),
        lambda b: b.__setitem__("audit_trail", []),
        lambda b: b.__setitem__("audit_trail_complete", False),
        lambda b: b["audit_trail"][0].__setitem__("action", "policy.register"),
    ]
    for mutate in mutations:
        changed = copy.deepcopy(bundle)
        mutate(changed)
        result = verify_evidence_binding(changed)
        assert result["valid"] is False, result
    assert verify_evidence_binding({"report_id": "x"})["valid"] is False  # type: ignore[arg-type]

    env = {EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW}
    signed = sign_evidence_bundle(bundle, env=env, signed_at=123.0)
    stale = copy.deepcopy(signed)
    stale["binding"]["model_version"] = "9.9.9"
    stale_result = verify_evidence_bundle(stale, env=env)
    assert stale_result["valid"] is False
    assert stale_result["signature_valid"] is False
    assert any(error.startswith("binding:") for error in stale_result["errors"])
    stale_without_binding = verify_evidence_bundle(stale, env=env, require_binding=False)
    assert stale_without_binding["valid"] is False
    assert stale_without_binding["binding"]["valid"] is False

    valid_signed_different_context = copy.deepcopy(signed)
    valid_signed_different_context["current_context"]["gate_matches_current"] = False
    assert verify_evidence_bundle(valid_signed_different_context, env=env)["valid"] is False

    signed_with_evaluation_context = copy.deepcopy(signed)
    signed_with_evaluation_context.pop("current_context", None)
    signed_with_evaluation_context["evaluation_context"] = {"rollout_stage": "shadow"}
    assert verify_evidence_bundle(signed_with_evaluation_context, env=env)["valid"] is False


def test_real_state_evidence_is_reproducible_and_bound_to_versions(api_env: ApiEnv) -> None:
    first = _real_bundle(api_env)
    second = api_env.customer.get(
        f"/v1/ope/reports/{first['report_id']}/evidence",
        headers=_headers(api_env),
    ).json()
    assert first["report_id"] == second["report_id"]
    assert first["binding"]["audit_id"] == second["binding"]["audit_id"]
    assert evidence_content_digest(first) == evidence_content_digest(second)
    assert first["report"]["policy_versions"]["candidate"]["version_id"]
    assert (
        first["binding"]["policy_versions"]["candidate"]["version_id"]
        == (first["report"]["policy_versions"]["candidate"]["version_id"])
    )
    assert (
        first["binding"]["policy_versions"]["candidate"]["version_digest"]
        == (first["report"]["policy_versions"]["candidate"]["version_digest"])
    )
    assert first["binding"]["model_version"] == first["report"]["model_version"]
    assert first["binding"]["evaluator_version"] == first["report"]["evaluator_version"]
    binding = verify_evidence_binding(first)
    assert binding["valid"] is True, binding["errors"]
    env = {EVIDENCE_SIGNING_KEY_ENV: SECRET_NEW, EVIDENCE_SIGNING_KEY_ID_ENV: "local-test"}
    signed = sign_evidence_bundle(first, env=env, signed_at=1_700_000_100.0)
    result = verify_evidence_bundle(signed, env=env)
    assert result["valid"] is True, result["errors"]
    tampered = copy.deepcopy(signed)
    tampered["report"]["policy_versions"]["candidate"]["artifact_digest"] = "sha256:" + "0" * 64
    tampered_result = verify_evidence_bundle(tampered, env=env)
    assert tampered_result["valid"] is False
    assert tampered_result["signature_valid"] is False
    assert tampered_result["binding"]["valid"] is False


def test_ops_evidence_verify_endpoint_auth_signature_binding_and_audit(
    api_env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _real_bundle(api_env)
    monkeypatch.setenv(EVIDENCE_SIGNING_KEY_ENV, SECRET_NEW)
    monkeypatch.setenv(EVIDENCE_SIGNING_KEY_ID_ENV, "ops-verify-key")
    signed = sign_evidence_bundle(bundle, signed_at=1_700_000_200.0)
    headers = {"X-Ops-Key": api_env.ops_key}

    assert api_env.ops.post("/v1/ops/evidence/verify", json={"bundle": signed}).status_code == 401
    assert (
        api_env.ops.post(
            "/v1/ops/evidence/verify",
            headers=headers,
            json={"bundle": ["not", "an", "object"]},
        ).status_code
        == 422
    )
    response = api_env.ops.post("/v1/ops/evidence/verify", headers=headers, json={"bundle": signed})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["valid"] is True
    assert body["signed"] is True
    assert body["signature_valid"] is True
    assert body["key_id"] == "ops-verify-key"
    assert body["binding"]["valid"] is True

    unsigned = api_env.ops.post(
        "/v1/ops/evidence/verify",
        headers=headers,
        json={"bundle": bundle, "require_signature": False},
    )
    assert unsigned.status_code == 200, unsigned.text
    assert unsigned.json()["valid"] is True
    assert unsigned.json()["signed"] is False

    tampered = copy.deepcopy(signed)
    tampered["report"]["gate"]["passed"] = not tampered["report"]["gate"]["passed"]
    tampered_response = api_env.ops.post(
        "/v1/ops/evidence/verify", headers=headers, json={"bundle": tampered}
    )
    assert tampered_response.status_code == 200, tampered_response.text
    assert tampered_response.json()["valid"] is False
    assert tampered_response.json()["signature_valid"] is False

    malformed = {"report_id": bundle["report_id"], "tenant_id": bundle["tenant_id"]}
    malformed_response = api_env.ops.post(
        "/v1/ops/evidence/verify", headers=headers, json={"bundle": malformed}
    )
    assert malformed_response.status_code == 200, malformed_response.text
    assert malformed_response.json()["valid"] is False

    entries = [
        entry
        for entry in api_env.platform.audit_entries(limit=500)
        if entry["action"] == "ops.evidence.verify"
    ]
    assert len(entries) == 4
    assert entries[0]["resource"] == f"report:{bundle['report_id']}"
    assert entries[0]["tenant_id"] == api_env.tenant_id
    assert entries[0]["detail"]["valid"] is True
    assert entries[1]["detail"]["signed"] is False
    assert entries[2]["detail"]["valid"] is False
    assert entries[3]["detail"]["valid"] is False
    assert api_env.platform.audit_integrity()["valid"] is True


def test_ops_verify_raw_bundle_json_preserves_numeric_tokens(
    api_env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _real_bundle(api_env)
    monkeypatch.setenv(EVIDENCE_SIGNING_KEY_ENV, SECRET_NEW)
    monkeypatch.setenv(EVIDENCE_SIGNING_KEY_ID_ENV, "raw-json-key")
    signed = sign_evidence_bundle(bundle, signed_at=1_700_000_300.0)
    headers = {"X-Ops-Key": api_env.ops_key}
    raw_text = json.dumps(signed, allow_nan=False)

    raw_response = api_env.ops.post(
        "/v1/ops/evidence/verify", headers=headers, json={"bundle_json": raw_text}
    )
    assert raw_response.status_code == 200, raw_response.text
    assert raw_response.json()["valid"] is True

    # Simulate a browser JSON.parse -> JSON.stringify round-trip: integral
    # floats become ints and -0.0 becomes 0, which breaks the canonical digest.
    def js_normalize(value: Any) -> Any:
        if isinstance(value, bool) or value is None or isinstance(value, str):
            return value
        if isinstance(value, float):
            return int(value) if value.is_integer() else value
        if isinstance(value, list):
            return [js_normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: js_normalize(item) for key, item in value.items()}
        return value

    normalized = js_normalize(json.loads(raw_text))
    assert evidence_content_digest(normalized) != evidence_content_digest(signed)
    normalized_response = api_env.ops.post(
        "/v1/ops/evidence/verify",
        headers=headers,
        json={"bundle_json": json.dumps(normalized, allow_nan=False)},
    )
    assert normalized_response.status_code == 200, normalized_response.text
    assert normalized_response.json()["valid"] is False
    assert normalized_response.json()["signature_valid"] is False

    assert (
        api_env.ops.post(
            "/v1/ops/evidence/verify", headers=headers, json={"bundle_json": "{bad"}
        ).status_code
        == 422
    )
    assert api_env.ops.post("/v1/ops/evidence/verify", headers=headers, json={}).status_code == 422
    assert (
        api_env.ops.post(
            "/v1/ops/evidence/verify",
            headers=headers,
            json={"bundle_json": json.dumps(["not", "an", "object"])},
        ).status_code
        == 422
    )
