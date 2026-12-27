from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.state import (
    PlatformState,
    PolicyVersion,
    policy_approval_required_from_env,
)


@dataclass
class RegistryEnv:
    platform: PlatformState
    customer: TestClient
    customer_key: str
    tenant_id: str


@pytest.fixture
def registry_env() -> RegistryEnv:
    platform = PlatformState(rank_timeout_ms=1000.0, require_policy_approval=True)
    _, key = platform.create_tenant("acme", api_key="cs_test_registry_key_12345")
    app = build_customer_app(platform, bootstrap_env=False)
    with TestClient(app) as client:
        yield RegistryEnv(
            platform=platform,
            customer=client,
            customer_key=key,
            tenant_id="acme",
        )
    platform.close()


def _headers(env: RegistryEnv, key: str | None = None) -> dict[str, str]:
    return {"X-API-Key": key or env.customer_key}


def _passing_ope_payload(**overrides: Any) -> dict[str, Any]:
    n = 200
    payload: dict[str, Any] = {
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
    payload.update(overrides)
    return payload


def _register(
    env: RegistryEnv,
    *,
    name: str,
    role: str,
    uplift_lambda: float = 0.5,
    mmr_diversity: float = 0.1,
    top_k_retrieve: int = 100,
    **extra: Any,
) -> dict[str, Any]:
    resp = env.customer.post(
        "/v1/rankers",
        headers=_headers(env),
        json={
            "name": name,
            "role": role,
            "uplift_lambda": uplift_lambda,
            "mmr_diversity": mmr_diversity,
            "top_k_retrieve": top_k_retrieve,
            **extra,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _approve(env: RegistryEnv, version_id: str, decision: str = "approve", note: str = "") -> Any:
    return env.customer.post(
        "/v1/rankers/approve",
        headers=_headers(env),
        json={"version_id": version_id, "decision": decision, "note": note},
    )


def _register_and_approve_both(env: RegistryEnv) -> tuple[dict[str, Any], dict[str, Any]]:
    baseline = _register(env, name="baseline", role="baseline")
    assert (
        _approve(env, baseline["version"]["version_id"], note="baseline approved").status_code
        == 200
    )
    candidate = _register(env, name="candidate_v2", role="candidate")
    assert (
        _approve(env, candidate["version"]["version_id"], note="candidate approved").status_code
        == 200
    )
    return baseline, candidate


def test_version_numbering_digests_and_immutability(registry_env: RegistryEnv) -> None:
    state = registry_env.platform
    hex_digest = "a" * 64
    first = state.register_policy(
        "acme",
        name="baseline",
        role="baseline",
        uplift_lambda=0.35,
        mmr_diversity=0.15,
        top_k_retrieve=100,
        artifact_digest=hex_digest,
        model_version="ranker-1.2.3",
        notes="initial baseline",
        actor="alice",
    )
    version1 = first["version"]
    assert isinstance(state.get_tenant("acme").policy_versions[0], PolicyVersion)
    assert version1["version_number"] == 1
    assert version1["status"] == "pending"
    assert version1["artifact_digest"] == f"sha256:{hex_digest}"
    assert version1["model_version"] == "ranker-1.2.3"
    assert version1["notes"] == "initial baseline"
    assert version1["created_by"] == "alice"
    assert len(version1["config_digest"]) == 64
    assert len(version1["version_digest"]) == 64
    assert first["policies"][0]["name"] == "baseline"
    assert len(first["versions"]) == 1

    stored_first = state.get_tenant("acme").policy_versions[0].as_dict()
    second = state.register_policy(
        "acme",
        name="baseline",
        role="baseline",
        uplift_lambda=0.45,
        mmr_diversity=0.15,
        top_k_retrieve=100,
        artifact_digest=f"sha256:{hex_digest}",
        model_version="ranker-1.2.3",
        actor="bob",
    )
    version2 = second["version"]
    assert version2["version_number"] == 2
    assert version2["version_id"] != version1["version_id"]
    assert version2["config_digest"] != version1["config_digest"]
    assert version2["version_digest"] != version1["version_digest"]
    assert version2["artifact_digest"] == version1["artifact_digest"]
    assert state.get_tenant("acme").policy_versions[0].as_dict() == stored_first
    assert state.get_tenant("acme").policy_version_ids["baseline"] == version2["version_id"]

    third = state.register_policy(
        "acme",
        name="baseline",
        role="baseline",
        uplift_lambda=0.45,
        mmr_diversity=0.15,
        top_k_retrieve=100,
        artifact_digest=f"sha256:{hex_digest}",
        model_version="ranker-1.2.3",
        actor="bob",
    )
    version3 = third["version"]
    assert version3["version_number"] == 3
    assert version3["version_id"] not in {version1["version_id"], version2["version_id"]}
    assert version3["config_digest"] == version2["config_digest"]
    assert version3["version_digest"] != version2["version_digest"]
    assert len(third["versions"]) == 3

    artifact_change = state.register_policy(
        "acme",
        name="candidate",
        role="candidate",
        uplift_lambda=0.4,
        mmr_diversity=0.2,
        top_k_retrieve=80,
        artifact_digest="b" * 64,
        model_version="ranker-1.2.3",
    )
    assert artifact_change["version"]["version_number"] == 1
    assert artifact_change["version"]["artifact_digest"] == f"sha256:{'b' * 64}"
    artifact_change2 = state.register_policy(
        "acme",
        name="candidate",
        role="candidate",
        uplift_lambda=0.4,
        mmr_diversity=0.2,
        top_k_retrieve=80,
        artifact_digest="c" * 64,
        model_version="ranker-1.2.3",
    )
    assert (
        artifact_change2["version"]["config_digest"] == artifact_change["version"]["config_digest"]
    )
    assert (
        artifact_change2["version"]["version_digest"]
        != artifact_change["version"]["version_digest"]
    )


def test_artifact_digest_and_model_version_validation(registry_env: RegistryEnv) -> None:
    state = registry_env.platform
    with pytest.raises(ValueError, match="artifact_digest"):
        state.register_policy(
            "acme",
            name="candidate",
            role="candidate",
            uplift_lambda=0.4,
            mmr_diversity=0.1,
            top_k_retrieve=100,
            artifact_digest="not-a-digest",
        )
    with pytest.raises(ValueError, match="model_version"):
        state.register_policy(
            "acme",
            name="candidate",
            role="candidate",
            uplift_lambda=0.4,
            mmr_diversity=0.1,
            top_k_retrieve=100,
            model_version="",
        )
    with pytest.raises(ValueError, match="model_version"):
        state.register_policy(
            "acme",
            name="candidate",
            role="candidate",
            uplift_lambda=0.4,
            mmr_diversity=0.1,
            top_k_retrieve=100,
            model_version="x" * 65,
        )
    with pytest.raises(ValueError, match="notes"):
        state.register_policy(
            "acme",
            name="candidate",
            role="candidate",
            uplift_lambda=0.4,
            mmr_diversity=0.1,
            top_k_retrieve=100,
            notes="n" * 501,
        )
    assert state.get_tenant("acme").policy_versions == []

    bad = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={
            "name": "candidate",
            "role": "candidate",
            "uplift_lambda": 0.4,
            "artifact_digest": "xyz",
        },
    )
    assert bad.status_code == 422
    empty_model = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={
            "name": "candidate",
            "role": "candidate",
            "uplift_lambda": 0.4,
            "model_version": "",
        },
    )
    assert empty_model.status_code == 422
    long_notes = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={"name": "candidate", "role": "candidate", "notes": "n" * 501},
    )
    assert long_notes.status_code == 422
    assert state.get_tenant("acme").policy_versions == []

    good = _register(
        registry_env,
        name="candidate",
        role="candidate",
        artifact_digest="sha256:" + "d" * 64,
        model_version="ranker-2.0.0",
        notes="with artifact",
    )
    assert good["version"]["artifact_digest"] == f"sha256:{'d' * 64}"
    assert good["version"]["model_version"] == "ranker-2.0.0"


def test_registration_during_canary_creates_no_version(registry_env: RegistryEnv) -> None:
    _register_and_approve_both(registry_env)
    state = registry_env.platform
    ope = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    )
    assert ope.status_code == 200, ope.text
    assert ope.json()["gate"]["passed"] is True
    advanced = registry_env.customer.post(
        "/v1/rollout/advance", headers=_headers(registry_env), json={"reason": "go canary"}
    )
    assert advanced.status_code == 200, advanced.text
    tenant = state.get_tenant("acme")
    versions_before = [v.as_dict() for v in tenant.policy_versions]
    candidate_before = tenant.rollout.candidate_policy
    policies_before = {name: cfg.as_dict() for name, cfg in tenant.policies.items()}
    mapping_before = dict(tenant.policy_version_ids)

    blocked = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={"name": "candidate_v3", "role": "candidate", "uplift_lambda": 0.6},
    )
    assert blocked.status_code == 409
    baseline_blocked = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={"name": "baseline", "role": "baseline", "uplift_lambda": 0.2},
    )
    assert baseline_blocked.status_code == 409
    assert [v.as_dict() for v in tenant.policy_versions] == versions_before
    assert tenant.rollout.candidate_policy == candidate_before
    assert {name: cfg.as_dict() for name, cfg in tenant.policies.items()} == policies_before
    assert tenant.policy_version_ids == mapping_before


def test_gate_requires_both_approved_versions_when_enabled(registry_env: RegistryEnv) -> None:
    baseline = _register(registry_env, name="baseline", role="baseline")
    candidate = _register(registry_env, name="candidate_v2", role="candidate")
    baseline_id = baseline["version"]["version_id"]
    candidate_id = candidate["version"]["version_id"]

    pending_eval = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    )
    assert pending_eval.status_code == 200, pending_eval.text
    pending_report = pending_eval.json()
    assert pending_report["approval_required"] is True
    assert pending_report["gate"]["passed"] is False
    checks = {check["name"]: check for check in pending_report["gate"]["checks"]}
    assert "policy_approval" in checks
    assert checks["policy_approval"]["passed"] is False
    assert baseline_id in checks["policy_approval"]["detail"]
    assert candidate_id in checks["policy_approval"]["detail"]
    assert "policy_approval" in pending_report["gate"]["failed_checks"]
    assert pending_report["policy_versions"]["baseline"]["status"] == "pending"
    assert pending_report["policy_versions"]["candidate"]["status"] == "pending"

    rollout = registry_env.customer.get("/v1/rollout", headers=_headers(registry_env)).json()
    assert rollout["policy_approval"]["required"] is True
    assert rollout["policy_approval"]["baseline_approved"] is False
    assert rollout["policy_approval"]["candidate_approved"] is False
    assert rollout["rollout_gate_ready"] is False
    assert (
        registry_env.customer.post(
            "/v1/rollout/advance", headers=_headers(registry_env), json={"reason": "too early"}
        ).status_code
        == 409
    )

    approved_baseline = _approve(registry_env, baseline_id, note="baseline ok")
    assert approved_baseline.status_code == 200, approved_baseline.text
    assert approved_baseline.json()["version"]["status"] == "approved"
    assert approved_baseline.json()["version"]["approved_by"].startswith("customer:")
    assert approved_baseline.json()["version"]["approval_note"] == "baseline ok"
    still_pending = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    ).json()
    assert still_pending["gate"]["passed"] is False
    checks = {check["name"]: check for check in still_pending["gate"]["checks"]}
    assert checks["policy_approval"]["passed"] is False
    assert "approved" in checks["policy_approval"]["detail"]
    assert "pending" in checks["policy_approval"]["detail"]

    approved_candidate = _approve(registry_env, candidate_id, note="candidate ok")
    assert approved_candidate.status_code == 200, approved_candidate.text
    assert approved_candidate.json()["current"]["status"] == "approved"

    passing = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    )
    assert passing.status_code == 200, passing.text
    report = passing.json()
    assert report["gate"]["passed"] is True
    checks = {check["name"]: check for check in report["gate"]["checks"]}
    assert checks["policy_approval"]["passed"] is True
    assert "baseline" in checks["policy_approval"]["detail"]
    assert "approved" in checks["policy_approval"]["detail"]
    assert report["policy_versions"]["baseline"]["status"] == "approved"
    assert report["policy_versions"]["candidate"]["status"] == "approved"

    rankers = registry_env.customer.get("/v1/rankers", headers=_headers(registry_env)).json()
    assert rankers["approval_required"] is True
    assert rankers["current_policy_versions"]["baseline"]["version_id"] == baseline_id
    assert rankers["current_policy_versions"]["candidate"]["status"] == "approved"
    assert len(rankers["policy_versions"]) == 2

    versions = registry_env.customer.get(
        "/v1/rankers/versions", headers=_headers(registry_env)
    ).json()
    assert versions["approval_required"] is True
    assert versions["total"] == 2
    assert [v["version_id"] for v in versions["versions"]] == [candidate_id, baseline_id]
    assert versions["current"]["candidate"]["status"] == "approved"
    assert (
        registry_env.customer.get(
            "/v1/rankers/versions?limit=1", headers=_headers(registry_env)
        ).json()["versions"][0]["version_id"]
        == candidate_id
    )
    assert (
        registry_env.customer.get(
            "/v1/rankers/versions?limit=0", headers=_headers(registry_env)
        ).status_code
        == 422
    )

    evidence = registry_env.customer.get(
        f"/v1/ope/reports/{report['report_id']}/evidence", headers=_headers(registry_env)
    )
    assert evidence.status_code == 200, evidence.text
    bundle = evidence.json()
    assert bundle["binding"]["policy_versions"]["candidate"]["version_id"] == candidate_id
    assert bundle["binding"]["policy_versions"]["candidate"]["status"] == "approved"
    assert bundle["binding"]["approval_required"] is True
    assert bundle["evaluation_context"]["policy_versions"]["baseline"]["status"] == "approved"
    assert (
        bundle["evaluation_context"]["policy_versions"]["candidate"]["version_id"] == candidate_id
    )
    assert bundle["evaluation_context"]["approval_required"] is True
    rollout = registry_env.customer.get("/v1/rollout", headers=_headers(registry_env)).json()
    assert rollout["rollout_gate_ready"] is True
    actions = {entry["action"] for entry in bundle["audit_trail"]}
    assert "policy.approve" in actions
    assert "policy.register" in actions

    advanced = registry_env.customer.post(
        "/v1/rollout/advance", headers=_headers(registry_env), json={"reason": "approved"}
    )
    assert advanced.status_code == 200, advanced.text
    assert advanced.json()["rollout"]["stage"] == "canary_5"


def test_approval_permissions_pending_only_and_rejection(registry_env: RegistryEnv) -> None:
    baseline = _register(registry_env, name="baseline", role="baseline")
    candidate = _register(registry_env, name="candidate_v2", role="candidate")
    version_id = baseline["version"]["version_id"]
    read_key = registry_env.customer.post(
        "/v1/keys",
        headers=_headers(registry_env),
        json={"name": "reader", "scopes": ["read"]},
    )
    assert read_key.status_code == 200, read_key.text
    reader_secret = read_key.json()["secret"]
    forbidden = registry_env.customer.post(
        "/v1/rankers/approve",
        headers=_headers(registry_env, reader_secret),
        json={"version_id": version_id, "decision": "approve"},
    )
    assert forbidden.status_code == 403
    assert (
        registry_env.customer.get(
            "/v1/rankers/versions", headers=_headers(registry_env, reader_secret)
        ).status_code
        == 200
    )
    missing = _approve(registry_env, "pv_missing", note="nope")
    assert missing.status_code == 404
    invalid = _approve(registry_env, version_id, decision="maybe")
    assert invalid.status_code == 422
    long_note = _approve(registry_env, version_id, note="x" * 501)
    assert long_note.status_code == 422

    approved = _approve(registry_env, version_id, note="first")
    assert approved.status_code == 200
    duplicate = _approve(registry_env, version_id, note="second")
    assert duplicate.status_code == 409
    flip = _approve(registry_env, version_id, decision="reject")
    assert flip.status_code == 409
    assert registry_env.platform.get_tenant("acme").policy_versions[0].status == "approved"
    assert registry_env.platform.get_tenant("acme").policy_versions[0].approval_note == "first"

    reject = _approve(
        registry_env, candidate["version"]["version_id"], decision="reject", note="bad"
    )
    assert reject.status_code == 200, reject.text
    assert reject.json()["version"]["status"] == "rejected"
    assert reject.json()["version"]["approval_note"] == "bad"
    approve_rejected = _approve(registry_env, candidate["version"]["version_id"])
    assert approve_rejected.status_code == 409
    failed_eval = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    ).json()
    check = {c["name"]: c for c in failed_eval["gate"]["checks"]}["policy_approval"]
    assert check["passed"] is False
    assert "rejected" in check["detail"]
    actions = [
        entry["action"]
        for entry in registry_env.platform.audit_entries(tenant_id="acme", limit=100)
    ]
    assert "policy.approve" in actions
    assert "policy.reject" in actions


def test_policy_change_creates_pending_version_and_invalidates_gate(
    registry_env: RegistryEnv,
) -> None:
    _register_and_approve_both(registry_env)
    first_eval = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    ).json()
    assert first_eval["gate"]["passed"] is True
    old_gate = dict(registry_env.platform.get_tenant("acme").last_gate or {})
    old_candidate_version = first_eval["policy_versions"]["candidate"]["version_id"]
    assert old_gate["policy_version_ids"]["candidate"] == old_candidate_version
    assert registry_env.platform.get_tenant("acme").last_gate is not None

    changed = _register(
        registry_env, name="candidate_v2", role="candidate", uplift_lambda=0.75, mmr_diversity=0.3
    )
    new_version = changed["version"]
    assert new_version["version_number"] == 2
    assert new_version["status"] == "pending"
    tenant = registry_env.platform.get_tenant("acme")
    assert tenant.last_gate is None
    assert tenant.policy_version_ids["candidate_v2"] == new_version["version_id"]
    assert (
        tenant.policy_versions[0].status == "approved"
    )  # immutable prior version remains approved
    rollout = registry_env.customer.get("/v1/rollout", headers=_headers(registry_env)).json()
    assert rollout["rollout_gate_ready"] is False
    assert rollout["policy_approval"]["candidate_status"] == "pending"

    pending_eval = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    ).json()
    assert pending_eval["gate"]["passed"] is False
    assert "policy_approval" in pending_eval["gate"]["failed_checks"]

    # Even after approving the new version, an old gate bound to version 1 must stay invalid.
    assert _approve(registry_env, new_version["version_id"]).status_code == 200
    tenant.last_gate = old_gate
    snapshot = registry_env.customer.get("/v1/rollout", headers=_headers(registry_env)).json()
    assert snapshot["rollout_gate_ready"] is False
    blocked = registry_env.customer.post(
        "/v1/rollout/advance", headers=_headers(registry_env), json={"reason": "stale gate"}
    )
    assert blocked.status_code == 409
    assert registry_env.platform.get_tenant("acme").rollout.stage.value == "shadow"

    old_evidence = registry_env.customer.get(
        f"/v1/ope/reports/{first_eval['report_id']}/evidence",
        headers=_headers(registry_env),
    ).json()
    # Evaluation context is frozen at evaluation time; the current gate is invalidated
    # separately in rollout state and points to the new version.
    assert (
        old_evidence["evaluation_context"]["policy_versions"]["candidate"]["version_id"]
        == old_candidate_version
    )
    assert (
        old_evidence["evaluation_context"]["policy_versions"]["candidate"]["status"] == "approved"
    )
    current_rollout = registry_env.customer.get(
        "/v1/rollout", headers=_headers(registry_env)
    ).json()
    assert current_rollout["rollout_gate_ready"] is False
    assert (
        registry_env.platform.get_tenant("acme").policy_version_ids["candidate_v2"]
        == new_version["version_id"]
    )
    assert (
        old_evidence["binding"]["policy_versions"]["candidate"]["version_id"]
        == old_candidate_version
    )


def test_default_approval_disabled_and_env_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    assert policy_approval_required_from_env({}) is False
    for value in ("1", "true", "YES", "on"):
        assert (
            policy_approval_required_from_env({"CAUSALSTREAM_REQUIRE_POLICY_APPROVAL": value})
            is True
        )
    for value in ("", "0", "false", "off", "random"):
        assert (
            policy_approval_required_from_env({"CAUSALSTREAM_REQUIRE_POLICY_APPROVAL": value})
            is False
        )

    state = PlatformState(rank_timeout_ms=1000.0)
    assert state.require_policy_approval is False
    _, key = state.create_tenant("acme", api_key="cs_test_registry_default_12345")
    app = build_customer_app(state, bootstrap_env=False)
    with TestClient(app) as client:
        headers = {"X-API-Key": key}
        baseline = client.post(
            "/v1/rankers",
            headers=headers,
            json={"name": "baseline", "role": "baseline", "uplift_lambda": 0.35},
        )
        candidate = client.post(
            "/v1/rankers",
            headers=headers,
            json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
        )
        assert baseline.status_code == 200
        assert candidate.status_code == 200
        ope = client.post("/v1/ope/evaluate", headers=headers, json=_passing_ope_payload())
        assert ope.status_code == 200, ope.text
        report = ope.json()
        assert report["approval_required"] is False
        assert report["gate"]["passed"] is True
        assert "policy_approval" not in {c["name"] for c in report["gate"]["checks"]}
        assert report["policy_versions"]["baseline"]["status"] == "pending"
        assert report["policy_versions"]["candidate"]["status"] == "pending"
        rollout = client.get("/v1/rollout", headers=headers).json()
        assert rollout["policy_approval"]["required"] is False
        assert rollout["rollout_gate_ready"] is True
    state.close()

    monkeypatch.setenv("CAUSALSTREAM_REQUIRE_POLICY_APPROVAL", "true")
    env_app = build_customer_app(bootstrap_env=False)
    try:
        assert env_app.state.platform.require_policy_approval is True
    finally:
        env_app.state.platform.close()


def test_policy_role_names_must_differ_and_versions_bind_by_role(
    registry_env: RegistryEnv,
) -> None:
    candidate = _register(registry_env, name="shared_name", role="candidate")
    tenant = registry_env.platform.get_tenant("acme")
    versions_before = len(tenant.policy_versions)
    collision = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={"name": "shared_name", "role": "baseline"},
    )
    assert collision.status_code == 422, collision.text
    assert len(tenant.policy_versions) == versions_before
    assert tenant.rollout.candidate_policy == "shared_name"

    baseline = _register(registry_env, name="base", role="baseline")
    reverse_collision = registry_env.customer.post(
        "/v1/rankers",
        headers=_headers(registry_env),
        json={"name": "base", "role": "candidate"},
    )
    assert reverse_collision.status_code == 422, reverse_collision.text

    # Approving the candidate version must not approve the distinct baseline version.
    approved = _approve(registry_env, candidate["version"]["version_id"])
    assert approved.status_code == 200, approved.text
    rollout = registry_env.customer.get("/v1/rollout", headers=_headers(registry_env)).json()
    approval = rollout["policy_approval"]
    assert approval["candidate_version_id"] == candidate["version"]["version_id"]
    assert approval["baseline_version_id"] == baseline["version"]["version_id"]
    assert approval["candidate_approved"] is True
    assert approval["baseline_approved"] is False
    assert rollout["rollout_gate_ready"] is False

    ope = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    )
    assert ope.status_code == 200, ope.text
    report = ope.json()
    assert report["gate"]["passed"] is False
    assert "policy_approval" in report["gate"]["failed_checks"]
    assert report["policy_versions"]["candidate"]["status"] == "approved"
    assert report["policy_versions"]["baseline"]["status"] == "pending"

    baseline_approved = _approve(registry_env, baseline["version"]["version_id"])
    assert baseline_approved.status_code == 200, baseline_approved.text
    passed = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=_passing_ope_payload()
    )
    assert passed.status_code == 200, passed.text
    assert passed.json()["gate"]["passed"] is True


def test_ope_route_strict_overlap_fails_closed_on_weak_overlap(registry_env: RegistryEnv) -> None:
    payload = _passing_ope_payload(
        propensities=[0.001] + [0.5] * 199,
        action_match=[1.0] * 200,
        support_floor=0.05,
        strict_overlap=True,
        n_bootstrap=10,
    )
    response = registry_env.customer.post(
        "/v1/ope/evaluate", headers=_headers(registry_env), json=payload
    )
    assert response.status_code == 422, response.text
    assert "inadequate overlap" in response.json()["detail"]
