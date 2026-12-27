from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.evidence import evidence_content_digest, verify_evidence_bundle
from causal_stream.model_artifact import export_numpy_serving_ranker, save_artifact
from causal_stream.state import PlatformState


def _catalog(n: int = 12, dim: int = 4) -> list[dict[str, Any]]:
    items = []
    for i in range(n):
        items.append(
            {
                "item_id": 1000 + i,
                "embedding": [float(i + 1), float((i % 4) + 1), float((i % 3) + 1), 0.5]
                if dim == 4
                else [1.0] * dim,
                "uplift": round(0.1 + 0.06 * i, 4),
                "popularity": float(n - i),
                "metadata": {"slot": i % 4},
            }
        )
    return items


def _two_model_payload(n: int = 200, **overrides: Any) -> dict[str, Any]:
    rewards = [1.0, 1.0, 0.0, 1.0] * (n // 4)
    payload: dict[str, Any] = {
        "rewards": rewards,
        "propensities": [0.5] * n,
        "predicted_rewards": [0.7] * n,
        "logged_predicted_rewards": [0.7] * n,
        "target_predicted_rewards": [0.7] * n,
        "action_match": [1.0] * n,
        "baseline_predicted_rewards": [0.3] * n,
        "baseline_logged_predicted_rewards": [0.3] * n,
        "baseline_target_predicted_rewards": [0.3] * n,
        "baseline_action_match": [0.2] * n,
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


def test_rank_logs_two_model_inputs_and_ope_accepts_them() -> None:
    platform = PlatformState(rank_timeout_ms=1000.0)
    _, key = platform.create_tenant("acme", api_key="cs_integration_rank_key_123")
    app = build_customer_app(platform, bootstrap_env=False)
    headers = {"X-API-Key": key}
    try:
        with TestClient(app) as client:
            assert (
                client.post(
                    "/v1/catalog/items", headers=headers, json={"items": _catalog()}
                ).status_code
                == 200
            )
            assert (
                client.post(
                    "/v1/rankers",
                    headers=headers,
                    json={"name": "candidate_v2", "role": "candidate", "uplift_lambda": 0.5},
                ).status_code
                == 200
            )
            ranked = client.post("/v1/rank", headers=headers, json={"user_id": "u1", "k": 3})
            assert ranked.status_code == 200, ranked.text
            body = ranked.json()
            assert body["serving_model"] == "two_stage_causal_numpy_reranker"
            assert body["model_version"] == "0.2.0"
            assert len(body["serving_artifact_digest"]) == 64
            events = []
            for index, item in enumerate(body["items"]):
                events.append(
                    {
                        "event_id": f"evt-{index}",
                        "request_id": body["request_id"],
                        "item_id": item["item_id"],
                        "event_type": "click",
                        "reward": 1.0,
                    }
                )
            click = client.post("/v1/events", headers=headers, json={"events": events})
            assert click.status_code == 200, click.text
            logs = client.get("/v1/ope/logs", headers=headers).json()
            rows = logs["rows"]
            assert len(rows) == 3
            for row in rows:
                assert row["logged_predicted_reward"] is not None
                assert row["target_predicted_reward"] is not None
                assert row["baseline_logged_predicted_reward"] is not None
                assert row["baseline_target_predicted_reward"] is not None
            n = len(rows)
            payload = {
                "rewards": [row["reward"] for row in rows],
                "propensities": [row["propensity"] for row in rows],
                "predicted_rewards": [row["predicted_reward"] for row in rows],
                "logged_predicted_rewards": [row["logged_predicted_reward"] for row in rows],
                "target_predicted_rewards": [row["target_predicted_reward"] for row in rows],
                "action_match": [row["action_match"] for row in rows],
                "baseline_predicted_rewards": [row["baseline_predicted_reward"] for row in rows],
                "baseline_logged_predicted_rewards": [
                    row["baseline_logged_predicted_reward"] for row in rows
                ],
                "baseline_target_predicted_rewards": [
                    row["baseline_target_predicted_reward"] for row in rows
                ],
                "baseline_action_match": [row["baseline_action_match"] for row in rows],
                "ece": 0.05,
                "min_ess": 1.0,
                "n_bootstrap": 20,
                "refutations": {
                    "placebo_passed": True,
                    "rcc_passed": True,
                    "subset_passed": True,
                },
            }
            assert n == 3
            report = client.post("/v1/ope/evaluate", headers=headers, json=payload)
            assert report.status_code == 200, report.text
            ope = report.json()["ope"]
            assert ope["input_contract"] == "two_model"
            assert not any("legacy" in warning for warning in ope["warnings"])
    finally:
        platform.close()


def test_state_evidence_bundle_is_signed_when_configured(
    monkeypatch,
) -> None:
    monkeypatch.setenv("CAUSALSTREAM_EVIDENCE_SIGNING_KEY", "integration-signing-key-123456")
    monkeypatch.setenv("CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID", "integration-key")
    platform = PlatformState(rank_timeout_ms=1000.0)
    try:
        platform.create_tenant("acme", api_key="cs_integration_evidence_key")
        report = platform.evaluate_ope_for_tenant("acme", _two_model_payload())
        bundle = platform.ope_evidence_bundle("acme", report["report_id"])
        assert "signature" in bundle
        assert bundle["signature"]["key_id"] == "integration-key"
        verified = verify_evidence_bundle(bundle)
        assert verified["valid"] is True, verified
        assert verified["binding"]["valid"] is True
        assert verified["signature_valid"] is True
        tampered = {**bundle, "report": {**bundle["report"], "catalog_size": 999}}
        assert verify_evidence_bundle(tampered)["valid"] is False
    finally:
        platform.close()


def test_serving_artifact_verification_rollback_and_fail_closed(
    tmp_path: Path,
) -> None:
    baseline_artifact = export_numpy_serving_ranker(
        embedding_dim=4, model_version="ranker-1.0", feature_names=[f"e{i}" for i in range(4)]
    )
    baseline_path = save_artifact(
        baseline_artifact, tmp_path / f"{baseline_artifact.artifact_digest}.csmodel"
    )
    candidate_artifact = export_numpy_serving_ranker(
        embedding_dim=4, model_version="ranker-2.0", feature_names=[f"e{i}" for i in range(4)]
    )
    candidate_path = save_artifact(
        candidate_artifact, tmp_path / f"{candidate_artifact.artifact_digest}.csmodel"
    )
    platform = PlatformState(
        rank_timeout_ms=1000.0,
        require_policy_approval=True,
        model_artifact_dir=str(tmp_path),
    )
    _, key = platform.create_tenant("acme", api_key="cs_integration_artifact_key")
    app = build_customer_app(platform, bootstrap_env=False)
    headers = {"X-API-Key": key}
    try:
        with TestClient(app) as client:
            assert (
                client.post(
                    "/v1/catalog/items", headers=headers, json={"items": _catalog()}
                ).status_code
                == 200
            )
            base = client.post(
                "/v1/rankers",
                headers=headers,
                json={
                    "name": "baseline",
                    "role": "baseline",
                    "artifact_digest": baseline_artifact.artifact_digest,
                    "model_version": "ranker-1.0",
                },
            )
            assert base.status_code == 200, base.text
            base_version = base.json()["version"]["version_id"]
            assert (
                client.post(
                    "/v1/rankers/approve",
                    headers=headers,
                    json={"version_id": base_version, "decision": "approve"},
                ).status_code
                == 200
            )
            cand = client.post(
                "/v1/rankers",
                headers=headers,
                json={
                    "name": "candidate_v2",
                    "role": "candidate",
                    "artifact_digest": candidate_artifact.artifact_digest,
                    "model_version": "ranker-2.0",
                },
            )
            assert cand.status_code == 200, cand.text
            cand_version = cand.json()["version"]["version_id"]
            assert (
                client.post(
                    "/v1/rankers/approve",
                    headers=headers,
                    json={"version_id": cand_version, "decision": "approve"},
                ).status_code
                == 200
            )

            ranked = client.post(
                "/v1/rank", headers=headers, json={"user_id": "u-baseline", "k": 2}
            )
            assert ranked.status_code == 200, ranked.text
            assert ranked.json()["variant"] == "baseline"
            assert ranked.json()["model_version"] == "ranker-1.0"
            assert ranked.json()["serving_artifact_digest"] == baseline_artifact.artifact_digest

            ope = client.post("/v1/ope/evaluate", headers=headers, json=_two_model_payload())
            assert ope.status_code == 200, ope.text
            report_body = ope.json()
            assert report_body["gate"]["passed"] is True, report_body["gate"]
            # Reports, evidence and gates must bind the candidate artifact actually served,
            # not the default built-in model metadata.
            assert report_body["model_version"] == "ranker-2.0"
            assert report_body["serving_artifact_digest"] == candidate_artifact.artifact_digest
            assert report_body["gate"]["model_version"] == "ranker-2.0"
            assert (
                report_body["gate"]["serving_artifact_digest"] == candidate_artifact.artifact_digest
            )
            assert (
                report_body["evaluation_context"]["serving_artifact_digest"]
                == candidate_artifact.artifact_digest
            )
            evidence = client.get(
                f"/v1/ope/reports/{report_body['report_id']}/evidence", headers=headers
            )
            assert evidence.status_code == 200, evidence.text
            bundle = evidence.json()
            assert bundle["binding"]["model_version"] == "ranker-2.0"
            assert (
                bundle["binding"]["serving_artifact_digest"] == candidate_artifact.artifact_digest
            )
            assert (
                bundle["evaluation_context"]["serving_artifact_digest"]
                == candidate_artifact.artifact_digest
            )
            advanced = client.post(
                "/v1/rollout/advance",
                headers=headers,
                json={"reason": "hardening test"},
            )
            assert advanced.status_code == 200, advanced.text
            advance_body = advanced.json()
            transition = advance_body["transition"]
            assert transition["report_id"] == report_body["report_id"]
            assert transition["model_version"] == "ranker-2.0"
            assert transition["serving_artifact_digest"] == candidate_artifact.artifact_digest
            assert transition["artifact_role"] == "candidate"
            advance_audit = [
                entry
                for entry in platform.audit_entries(limit=500)
                if entry["action"] == "rollout.advance"
            ][-1]
            assert advance_audit["detail"]["model_version"] == "ranker-2.0"
            assert (
                advance_audit["detail"]["serving_artifact_digest"]
                == candidate_artifact.artifact_digest
            )

            candidate_user = None
            candidate_body = None
            for index in range(60):
                response = client.post(
                    "/v1/rank", headers=headers, json={"user_id": f"u-{index}", "k": 1}
                )
                assert response.status_code == 200, response.text
                if response.json()["variant"] == "candidate":
                    candidate_user = f"u-{index}"
                    candidate_body = response.json()
                    break
            if candidate_user is None:
                # The canary share can be zero for small catalog/hash choices; use a
                # direct state check for the candidate version artifact instead.
                tenant = platform.get_tenant("acme")
                candidate_version = platform._current_role_policy_version(tenant, "candidate")
                assert candidate_version is not None
                model = platform._verify_serving_artifact(candidate_version, 4)
                assert model.artifact.model_version == "ranker-2.0"
            else:
                assert candidate_body is not None
                assert candidate_body["model_version"] == "ranker-2.0"
                assert (
                    candidate_body["serving_artifact_digest"] == candidate_artifact.artifact_digest
                )

            # Rollback records and restores the exact baseline artifact binding.
            rolled = client.post(
                "/v1/rollout/rollback",
                headers=headers,
                json={"reason": "artifact failure test"},
            )
            assert rolled.status_code == 200, rolled.text
            rollback_transition = rolled.json()["transition"]
            assert rollback_transition["to_stage"] == "rolled_back"
            assert rollback_transition["artifact_role"] == "baseline"
            assert rollback_transition["model_version"] == "ranker-1.0"
            assert (
                rollback_transition["serving_artifact_digest"] == baseline_artifact.artifact_digest
            )
            baseline_serve = client.post(
                "/v1/rank", headers=headers, json={"user_id": "u-after-rollback", "k": 1}
            )
            assert baseline_serve.status_code == 200, baseline_serve.text
            assert baseline_serve.json()["variant"] == "baseline"
            assert baseline_serve.json()["model_version"] == "ranker-1.0"
            assert (
                baseline_serve.json()["serving_artifact_digest"]
                == baseline_artifact.artifact_digest
            )

            # Missing approved artifact must fail closed rather than silently serving a
            # different model under the approved policy version.
            baseline_path.unlink()
            failed = client.post("/v1/rank", headers=headers, json={"user_id": "u-fail", "k": 1})
            assert failed.status_code == 503
            assert "artifact" in failed.json()["detail"].lower()
            save_artifact(baseline_artifact, baseline_path)
            restored = client.post("/v1/rank", headers=headers, json={"user_id": "u-fail", "k": 1})
            assert restored.status_code == 200, restored.text
            assert restored.json()["variant"] == "baseline"
            assert restored.json()["model_version"] == "ranker-1.0"
            assert restored.json()["serving_artifact_digest"] == baseline_artifact.artifact_digest
            assert candidate_path.exists()
    finally:
        platform.close()


def test_runtime_stochastic_logs_use_exact_slate_contract_and_are_unbiased() -> None:
    platform = PlatformState(rank_timeout_ms=1000.0)
    _, key = platform.create_tenant(
        "acme", api_key="cs_integration_stochastic_key", qps_limit=1000.0
    )
    app = build_customer_app(platform, bootstrap_env=False)
    headers = {"X-API-Key": key}
    catalog = [
        {
            "item_id": 1000 + index,
            "embedding": [1.0, 1.0, 1.0, 0.5],
            "uplift": 0.1,
            "popularity": 2.0 - index,
            "metadata": {},
        }
        for index in range(2)
    ]
    try:
        with TestClient(app) as client:
            seeded = client.post("/v1/catalog/items", headers=headers, json={"items": catalog})
            assert seeded.status_code == 200, seeded.text
            greedy = client.post(
                "/v1/rank", headers=headers, json={"user_id": "target-order", "k": 2}
            )
            assert greedy.status_code == 200, greedy.text
            target_order = [item["item_id"] for item in greedy.json()["items"]]
            assert set(target_order) == {1000, 1001}
            rewards_by_item = {target_order[0]: 1.0, target_order[1]: 0.0}

            for index in range(120):
                ranked = client.post(
                    "/v1/rank",
                    headers=headers,
                    json={
                        "user_id": "bandit-user",
                        "k": 2,
                        "exploration_policy": "linucb",
                        "user_features": [0.2, -0.3],
                        "timeout_ms": 1000,
                    },
                )
                assert ranked.status_code == 200, ranked.text
                body = ranked.json()
                events = [
                    {
                        "event_id": f"stoch-{index}-{position}",
                        "request_id": body["request_id"],
                        "item_id": item["item_id"],
                        "event_type": "click",
                        "reward": rewards_by_item[item["item_id"]],
                    }
                    for position, item in enumerate(body["items"])
                ]
                ingested = client.post("/v1/events", headers=headers, json={"events": events})
                assert ingested.status_code == 200, ingested.text
                assert ingested.json()["logged_rewards"] == 2

            logs = client.get("/v1/ope/logs", headers=headers, params={"limit": 5000}).json()
            rows = logs["rows"]
            assert len(rows) == 240
            for row in rows:
                assert row["slate_reward_complete"] is True
                assert row["ope_eligible"] is True
                assert row["propensity"] == row["joint_propensity"]
                assert 0.0 < row["position_propensity"] <= 1.0
                assert row["action_match"] in {0.0, 1.0}
                assert row["target_predicted_reward"] is not None
                assert row["logged_predicted_reward"] is not None
            # The matched ordered slates carry the inverse joint propensity; unmatched
            # slates carry zero weight instead of an inflated conditional-position weight.
            assert any(row["action_match"] == 1.0 for row in rows)
            payload = {
                "rewards": [row["reward"] for row in rows],
                "propensities": [row["propensity"] for row in rows],
                "predicted_rewards": [row["predicted_reward"] for row in rows],
                "logged_predicted_rewards": [row["logged_predicted_reward"] for row in rows],
                "target_predicted_rewards": [row["target_predicted_reward"] for row in rows],
                "action_match": [row["action_match"] for row in rows],
                "baseline_predicted_rewards": [row["baseline_predicted_reward"] for row in rows],
                "baseline_logged_predicted_rewards": [
                    row["baseline_logged_predicted_reward"] for row in rows
                ],
                "baseline_target_predicted_rewards": [
                    row["baseline_target_predicted_reward"] for row in rows
                ],
                "baseline_action_match": [row["baseline_action_match"] for row in rows],
                "ece": 0.05,
                "min_ess": 1.0,
                "n_bootstrap": 40,
                "refutations": {
                    "placebo_passed": True,
                    "rcc_passed": True,
                    "subset_passed": True,
                },
            }
            report = client.post("/v1/ope/evaluate", headers=headers, json=payload)
            assert report.status_code == 200, report.text
            ope = report.json()["ope"]
            assert ope["input_contract"] == "two_model"
            for name in ("ips", "dr", "dros"):
                assert abs(ope["estimators"][name]["value"] - 0.5) < 0.15, (name, ope)
    finally:
        platform.close()


def test_evidence_evaluation_context_is_frozen_against_unrelated_activity() -> None:
    platform = PlatformState(rank_timeout_ms=1000.0)
    _, key = platform.create_tenant("acme", api_key="cs_integration_frozen_key")
    app = build_customer_app(platform, bootstrap_env=False)
    headers = {"X-API-Key": key}
    try:
        with TestClient(app) as client:
            assert (
                client.post(
                    "/v1/catalog/items", headers=headers, json={"items": _catalog()}
                ).status_code
                == 200
            )
            evaluated = client.post("/v1/ope/evaluate", headers=headers, json=_two_model_payload())
            assert evaluated.status_code == 200, evaluated.text
            report_id = evaluated.json()["report_id"]
            first = client.get(f"/v1/ope/reports/{report_id}/evidence", headers=headers).json()
            first_digest = evidence_content_digest(first)
            first_context = first["evaluation_context"]

            ranked = client.post("/v1/rank", headers=headers, json={"user_id": "unrelated", "k": 3})
            assert ranked.status_code == 200, ranked.text
            body = ranked.json()
            events = [
                {
                    "event_id": f"unrelated-{index}",
                    "request_id": body["request_id"],
                    "item_id": item["item_id"],
                    "event_type": "click",
                    "reward": 1.0,
                }
                for index, item in enumerate(body["items"])
            ]
            assert (
                client.post("/v1/events", headers=headers, json={"events": events}).status_code
                == 200
            )
            second = client.get(f"/v1/ope/reports/{report_id}/evidence", headers=headers).json()
            assert evidence_content_digest(second) == first_digest
            assert second["evaluation_context"] == first_context
            assert second["evaluation_context"]["exploration_logs"]["logged_decisions"] == 0
            assert second["exploration_logs"] == first_context["exploration_logs"]
            # The live tenant now has logs and traffic, proving the frozen context does not
            # silently follow later unrelated activity.
            assert len(platform.get_tenant("acme").logger) == 1
            assert platform.get_tenant("acme").traffic_counts.get("baseline", 0) == 1
    finally:
        platform.close()


def test_one_sided_two_model_payloads_are_rejected() -> None:
    platform = PlatformState(rank_timeout_ms=1000.0)
    _, key = platform.create_tenant("acme", api_key="cs_integration_onesided_key")
    app = build_customer_app(platform, bootstrap_env=False)
    headers = {"X-API-Key": key}
    base_keys = (
        "predicted_rewards",
        "logged_predicted_rewards",
        "target_predicted_rewards",
        "baseline_predicted_rewards",
        "baseline_logged_predicted_rewards",
        "baseline_target_predicted_rewards",
        "baseline_action_match",
    )

    def payload(**overrides: Any) -> dict[str, Any]:
        data = _two_model_payload(n=40)
        for name in base_keys:
            data.pop(name, None)
        data["min_ess"] = 1.0
        data.update(overrides)
        return data

    try:
        with TestClient(app) as client:
            n = 40
            only_target = payload(
                target_predicted_rewards=[0.7] * n,
                action_match=[1.0] * n,
            )
            only_logged = payload(
                logged_predicted_rewards=[0.7] * n,
                action_match=[1.0] * n,
            )
            neither = payload(action_match=[1.0] * n)
            for bad in (only_target, only_logged, neither):
                response = client.post("/v1/ope/evaluate", headers=headers, json=bad)
                assert response.status_code == 422, response.text

            # A legacy vector may supply the other side explicitly; both remain valid
            # two-model contracts and are labelled as such.
            target_with_legacy = payload(
                predicted_rewards=[0.7] * n,
                target_predicted_rewards=[0.8] * n,
                action_match=[1.0] * n,
            )
            logged_with_legacy = payload(
                predicted_rewards=[0.7] * n,
                logged_predicted_rewards=[0.6] * n,
                action_match=[1.0] * n,
            )
            for valid in (target_with_legacy, logged_with_legacy):
                response = client.post("/v1/ope/evaluate", headers=headers, json=valid)
                assert response.status_code == 200, response.text
                assert response.json()["ope"]["input_contract"] == "two_model"
    finally:
        platform.close()
