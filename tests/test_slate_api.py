from __future__ import annotations

from typing import Any

import pytest

from causal_stream.slate_ope import evaluate_slate_ope


def _headers(env) -> dict[str, str]:
    return {"X-API-Key": env.customer_key}


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "slates": [[10, 11], [10, 12], [13, 11], [13, 12]],
        "rewards": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
        "pscore_item_position": [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        "target_pscore_item_position": [[0.6, 0.4], [0.6, 0.4], [0.4, 0.6], [0.4, 0.6]],
        "pscore_cascade": [[0.5, 0.25], [0.5, 0.25], [0.5, 0.25], [0.5, 0.25]],
        "target_pscore_cascade": [[0.6, 0.24], [0.6, 0.24], [0.4, 0.24], [0.4, 0.24]],
        "q_hat_observed": [[0.8, 0.2], [0.3, 0.7], [0.5, 0.6], [0.1, 0.2]],
        "expected_q_hat_target": [[0.7, 0.3], [0.7, 0.3], [0.6, 0.4], [0.6, 0.4]],
        "n_bootstrap": 40,
        "seed": 7,
    }
    payload.update(overrides)
    return payload


def test_slate_ope_api_requires_auth_and_ope_scope(api_env) -> None:
    assert api_env.customer.post("/v1/ope/slate/evaluate", json=_payload()).status_code == 401
    _, read_key = api_env.platform.create_key(api_env.tenant_id, name="reader", scopes=["read"])
    denied = api_env.customer.post(
        "/v1/ope/slate/evaluate",
        headers={"X-API-Key": read_key},
        json=_payload(),
    )
    assert denied.status_code == 403


def test_slate_ope_api_returns_estimators_and_audit(api_env) -> None:
    payload = _payload()
    response = api_env.customer.post(
        "/v1/ope/slate/evaluate", headers=_headers(api_env), json=payload
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["advisory_only"] is True
    assert body["report_id"].startswith("sope_")
    assert body["tenant_id"] == api_env.tenant_id
    assert body["available_estimators"] == ["iips", "rips", "cascade_dr"]
    assert body["slate_count"] == 4
    assert body["slate_length"] == 2
    assert body["input_digest"] and len(body["input_digest"]) == 64
    expected = evaluate_slate_ope(
        slates=payload["slates"],
        rewards=payload["rewards"],
        pscore_item_position=payload["pscore_item_position"],
        target_pscore_item_position=payload["target_pscore_item_position"],
        pscore_cascade=payload["pscore_cascade"],
        target_pscore_cascade=payload["target_pscore_cascade"],
        q_hat_observed=payload["q_hat_observed"],
        expected_q_hat_target=payload["expected_q_hat_target"],
        n_bootstrap=40,
        seed=7,
    )
    for name, estimator in expected["estimators"].items():
        assert body["estimators"][name]["value"] == pytest.approx(estimator["value"])
        assert body["estimators"][name]["ci_lower"] == pytest.approx(estimator["ci_lower"])
        assert body["estimators"][name]["ci_upper"] == pytest.approx(estimator["ci_upper"])
    assert body["policy_versions"] == {"baseline": None, "candidate": None}
    assert body["audit_id"] > 0
    entries = api_env.platform.audit_entries(tenant_id=api_env.tenant_id)
    slate_audits = [e for e in entries if e["action"] == "ope.slate_evaluate"]
    assert len(slate_audits) == 1
    assert slate_audits[0]["detail"]["input_digest"] == body["input_digest"]
    assert slate_audits[0]["detail"]["advisory_only"] is True
    assert api_env.platform.audit_integrity()["valid"] is True


def test_slate_ope_api_partial_inputs_and_registered_policy_versions(api_env) -> None:
    reg = api_env.customer.post(
        "/v1/rankers",
        headers=_headers(api_env),
        json={"name": "baseline", "role": "baseline", "artifact_digest": "a" * 64},
    )
    assert reg.status_code == 200, reg.text
    payload = _payload()
    for key in (
        "pscore_cascade",
        "target_pscore_cascade",
        "q_hat_observed",
        "expected_q_hat_target",
    ):
        payload.pop(key)
    response = api_env.customer.post(
        "/v1/ope/slate/evaluate", headers=_headers(api_env), json=payload
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available_estimators"] == ["iips"]
    assert "rips" not in body["estimators"]
    assert body["policy_versions"]["baseline"]["version_id"] == reg.json()["version"]["version_id"]
    assert body["policy_versions"]["candidate"] is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(slates=[[1, 2], [1]]),
        lambda p: p.update(rewards=[[1.0, 0.0]]),
        lambda p: p.update(pscore_item_position=[[0.0, 0.5]] * 4),
        lambda p: p.update(target_pscore_item_position=[[1.5, 0.5]] * 4),
        lambda p: p.update(pscore_cascade=[[0.5, 0.25]] * 3),
        lambda p: p.update(clip_min=10.0, clip_max=5.0),
        lambda p: p.update(slates=[[-1, 11], [10, 12], [13, 11], [13, 12]]),
        lambda p: p.update(slates=[[True, 11], [10, 12], [13, 11], [13, 12]]),
        lambda p: p.update(slates=[[1] * 21], rewards=[[0.1] * 21]),
        lambda p: p.update(rewards=[[1e308, 1e308]] * 4),
        lambda p: p.update(
            pscore_item_position=None,
            target_pscore_item_position=None,
            pscore_cascade=None,
            target_pscore_cascade=None,
            q_hat_observed=None,
            expected_q_hat_target=None,
        ),
    ],
)
def test_slate_ope_api_rejects_invalid_payloads(api_env, mutate) -> None:
    payload = _payload()
    mutate(payload)
    response = api_env.customer.post(
        "/v1/ope/slate/evaluate", headers=_headers(api_env), json=payload
    )
    assert response.status_code == 422, response.text


def test_slate_ope_api_rejects_tenant_claim_mismatch(api_env) -> None:
    response = api_env.customer.post(
        "/v1/ope/slate/evaluate",
        headers=_headers(api_env),
        json=_payload(tenant_id="other-tenant"),
    )
    assert response.status_code == 403
