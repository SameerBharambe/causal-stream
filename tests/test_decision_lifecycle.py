from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.decision_lifecycle import (
    DECISION_RECORD_SCHEMA_VERSION,
    DecisionRecordError,
    build_recommendation_decision_record,
    decision_record_digest,
    verify_decision_record,
)
from causal_stream.state import PlatformState


def _preview_response() -> dict[str, Any]:
    return {
        "request_id": "rec_test_0001",
        "experience_id": "exp_1",
        "user_id": "u1",
        "items": [
            {
                "item_id": 10,
                "rank": 1,
                "score": 0.81,
                "retrieval_score": 0.72,
                "source": "item_item",
                "score_components": {"relevance": 0.9, "collaborative": 0.7},
                "contributions": {"relevance": 0.54, "collaborative": 0.14},
                "explanation": "Recommended by item_item.",
                "reasons": ["source:item_item"],
            },
            {
                "item_id": 11,
                "rank": 2,
                "score": 0.5,
                "retrieval_score": 0.4,
                "source": "popularity",
                "score_components": {"relevance": 0.4},
                "contributions": {"relevance": 0.21},
                "explanation": "Recommended by popularity.",
            },
        ],
        "source_contributions": [
            {"source": "item_item", "candidates": 5, "selected": 1, "share": 0.5},
            {"source": "popularity", "candidates": 5, "selected": 1, "share": 0.5},
        ],
        "funnel": [{"stage": "deduped_candidates", "count": 8}, {"stage": "slate", "count": 2}],
        "latency_ms": 4.2,
        "model": {"model_version": "0.2.0", "serving_artifact_digest": "sha256:abc"},
        "cold_start": False,
        "personalization_mode": "hybrid",
        "catalog_size": 12,
        "constraints_applied": ["repetition_suppression"],
        "as_of_ts": 1000.0,
        "retrieval_pool_size": 8,
        "retrieval_index_version": "idx-v1",
    }


def test_decision_record_builder_verifier_and_tamper_detection() -> None:
    record = build_recommendation_decision_record(
        tenant_id="acme",
        project_id="acme",
        response=_preview_response(),
        experience_config={"name": "Homepage", "k": 2},
        feature_contract={"feature_contract_hash": "contract-hash", "version": "v1"},
        produced_at=1001.0,
        execution_status="preview_only",
    )
    assert record["schema_version"] == DECISION_RECORD_SCHEMA_VERSION
    assert record["decision_id"] == "rec_test_0001"
    assert record["tenant_id"] == "acme"
    assert record["project_id"] == "acme"
    assert record["decision_type"] == "recommendation"
    assert record["context"]["as_of_ts"] == 1000.0
    assert record["context"]["feature_contract_hash"] == "contract-hash"
    assert [row["item_id"] for row in record["candidates"]] == [10, 11]
    assert record["candidates"][0]["components"]["relevance"] == pytest.approx(0.9)
    assert record["model"]["model_version"] == "0.2.0"
    assert record["policy"]["experience_id"] == "exp_1"
    assert record["policy"]["constraints_applied"] == ["repetition_suppression"]
    assert record["propensity"]["available"] is False
    assert record["evaluation_eligibility"]["eligible_for_ope"] is False
    assert any("preview" in reason for reason in record["evaluation_eligibility"]["reasons"])
    assert record["execution"]["status"] == "preview_only"
    assert record["execution"]["slate_item_ids"] == [10, 11]
    assert record["outcome_linkage"]["linked"] is False
    assert record["immutable_evidence_refs"]
    assert record["answers"]["why"] == "Recommended by item_item."
    assert record["answers"]["approved_by"] is None
    assert record["answers"]["reproduce"]["record_digest"] == record["record_digest"]
    assert verify_decision_record(record) == {
        "valid": True,
        "decision_id": "rec_test_0001",
        "record_digest": record["record_digest"],
        "candidate_count": 2,
    }

    tampered = dict(record)
    tampered["candidates"] = [dict(record["candidates"][0], score=0.99), record["candidates"][1]]
    with pytest.raises(DecisionRecordError, match="digest"):
        verify_decision_record(tampered)

    missing = dict(record)
    missing.pop("outcome_linkage")
    with pytest.raises(DecisionRecordError, match="missing sections"):
        verify_decision_record(missing)

    # Recomputing the digest still cannot hide a malformed candidate rank.
    bad_rank = dict(record)
    bad_rank["candidates"] = [dict(record["candidates"][0], rank=2), record["candidates"][1]]
    bad_rank["record_digest"] = decision_record_digest(bad_rank)
    with pytest.raises(DecisionRecordError, match="contiguous"):
        verify_decision_record(bad_rank)


def test_decision_record_propensities_and_strict_json() -> None:
    response = _preview_response()
    response["items"] = [
        {"item_id": 1, "rank": 1, "score": 0.7, "source": "item_item", "propensity": 0.4},
        {"item_id": 2, "rank": 2, "score": 0.6, "source": "popularity", "propensity": 0.6},
    ]
    record = build_recommendation_decision_record(
        tenant_id="acme",
        project_id=None,
        response=response,
        execution_status="served",
        propensities=[0.4, 0.6],
    )
    assert record["project_id"] == "acme"
    assert record["propensity"] == {
        "available": True,
        "values": [0.4, 0.6],
        "note": "Logged behavior propensities for OPE.",
    }
    assert record["evaluation_eligibility"]["eligible_for_ope"] is True
    assert record["evaluation_eligibility"]["reasons"] == []

    with pytest.raises(DecisionRecordError, match="propensities length"):
        build_recommendation_decision_record(
            tenant_id="acme",
            project_id="acme",
            response=response,
            propensities=[0.5],
        )
    with pytest.raises(DecisionRecordError, match="propensities must be in"):
        build_recommendation_decision_record(
            tenant_id="acme",
            project_id="acme",
            response=response,
            propensities=[0.0, 1.0],
        )
    response["items"][0]["score"] = float("nan")
    with pytest.raises(DecisionRecordError, match="finite"):
        build_recommendation_decision_record(tenant_id="acme", project_id="acme", response=response)


def test_preview_and_rank_responses_embed_verified_decision_records(api_env: Any) -> None:
    headers = {"X-API-Key": api_env.customer_key}
    catalog = api_env.customer.post(
        "/v1/catalog/items",
        headers=headers,
        json={
            "items": [
                {
                    "item_id": 10 + i,
                    "embedding": [1.0 if i == 0 else 0.1 * i, 0.2, 0.1, 0.0],
                    "popularity": float(10 - i),
                    "metadata": {
                        "categories": [f"cat{i % 2}"],
                        "available": True,
                        "eligible": True,
                    },
                }
                for i in range(6)
            ]
        },
    )
    assert catalog.status_code == 200, catalog.text
    preview = api_env.customer.post(
        "/v1/recommendations/preview",
        headers=headers,
        json={"user_id": "u-new", "k": 3},
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    record = body["decision_record"]
    assert verify_decision_record(record)["valid"] is True
    assert record["decision_id"] == body["request_id"]
    assert record["tenant_id"] == api_env.tenant_id
    assert record["execution"]["status"] == "preview_only"
    assert record["candidates"]
    assert record["propensity"]["available"] is False
    assert len(record["immutable_evidence_refs"]) >= 3

    ranked = api_env.customer.post(
        "/v1/rank", headers=headers, json={"user_id": "u-1", "k": 2, "request_id": "req-dl-1"}
    )
    assert ranked.status_code == 200, ranked.text
    ranked_body = ranked.json()
    rank_record = ranked_body["decision_record"]
    assert verify_decision_record(rank_record)["valid"] is True
    assert rank_record["decision_id"] == "req-dl-1"
    assert rank_record["execution"]["status"] == "served"
    assert rank_record["propensity"]["available"] is True
    assert len(rank_record["propensity"]["values"]) == len(ranked_body["items"])
    assert rank_record["evaluation_eligibility"]["eligible_for_ope"] is True
    assert rank_record["policy"]["policy_version_id"] == ranked_body["policy_version_id"]
    assert rank_record["policy"]["policy_config_hash"] == ranked_body["policy_config_hash"]
    assert rank_record["policy"]["constraints_applied"]
    assert rank_record["provenance"]["source_contributions"] == ranked_body["source_contributions"]
    assert rank_record["provenance"]["retrieval_pool_size"] == ranked_body["retrieval_pool_size"]
    assert (
        rank_record["provenance"]["retrieval_index_version"]
        == (ranked_body["retrieval_index_version"])
    )
    assert rank_record["answers"]["why"] != "Ranked by source retrieval."
    assert rank_record["candidates"][0]["explanation"] == ranked_body["items"][0]["explanation"]
    reproduce = rank_record["answers"]["reproduce"]
    assert reproduce["user_id"] == "u-1"
    assert reproduce["k"] == 2
    assert reproduce["config"]["serving_policy"] == ranked_body["served_policy"]
    assert reproduce["as_of_ts"] == rank_record["as_of_ts"]


def test_rank_empty_catalog_and_timeout_fallback_embed_ineligible_decision_records(
    tmp_path: Any,
) -> None:
    platform = PlatformState(
        state_db_path=str(tmp_path / "state.sqlite3"),
        rank_timeout_ms=1000.0,
    )
    try:
        _, key = platform.create_tenant("acme", api_key="cs_test_decision_fallback_12345")
        app = build_customer_app(platform, bootstrap_env=False)
        with TestClient(app) as client:
            headers = {"X-API-Key": key}
            empty = client.post(
                "/v1/rank",
                headers=headers,
                json={
                    "user_id": "u1",
                    "k": 3,
                    "request_id": "req-empty-cat",
                    "context_features": {"day": 2.0},
                },
            )
            assert empty.status_code == 200, empty.text
            empty_body = empty.json()
            assert empty_body["status"] == "empty_catalog"
            empty_record = empty_body["decision_record"]
            assert verify_decision_record(empty_record)["valid"] is True
            assert empty_record["execution"]["status"] == "fallback"
            assert empty_record["evaluation_eligibility"]["eligible_for_ope"] is False
            assert any(
                "fallback" in reason for reason in empty_record["evaluation_eligibility"]["reasons"]
            )
            assert empty_record["answers"]["reproduce"]["context_features"] == {"day": 2.0}
            assert empty_record["answers"]["reproduce"]["k"] == 3

            created = client.post(
                "/v1/catalog/items",
                headers=headers,
                json={
                    "items": [
                        {
                            "item_id": i,
                            "embedding": [1.0, 0.1 * i, 0.0, 0.0],
                            "popularity": float(10 - i),
                            "metadata": {"categories": [f"cat{i % 2}"]},
                        }
                        for i in range(4)
                    ]
                },
            )
            assert created.status_code == 200, created.text
            timed_out = client.post(
                "/v1/rank",
                headers=headers,
                json={
                    "user_id": "u1",
                    "k": 2,
                    "request_id": "req-timeout-fb",
                    "timeout_ms": 0.0001,
                    "context_features": {"day": 3.0},
                },
            )
            assert timed_out.status_code == 200, timed_out.text
            timeout_body = timed_out.json()
            assert timeout_body["degraded"] is True
            assert timeout_body["status"] == "timeout_fallback"
            timeout_record = timeout_body["decision_record"]
            assert verify_decision_record(timeout_record)["valid"] is True
            assert timeout_record["execution"]["status"] == "fallback"
            assert timeout_record["evaluation_eligibility"]["eligible_for_ope"] is False
            assert timeout_record["propensity"]["values"] == [1.0 for _ in timeout_body["items"]]
            assert timeout_record["answers"]["reproduce"]["user_id"] == "u1"
    finally:
        platform.close()


def test_decision_record_state_replay_keeps_identical_record(tmp_path: Any) -> None:
    platform = PlatformState(
        state_db_path=str(tmp_path / "state.sqlite3"),
        rank_timeout_ms=1000.0,
    )
    try:
        _, key = platform.create_tenant("acme", api_key="cs_test_decision_replay_12345")
        app = build_customer_app(platform, bootstrap_env=False)
        with TestClient(app) as client:
            headers = {"X-API-Key": key}
            assert (
                client.post(
                    "/v1/catalog/items",
                    headers=headers,
                    json={
                        "items": [
                            {
                                "item_id": i,
                                "embedding": [1.0, 0.1 * i, 0.0, 0.0],
                                "popularity": float(10 - i),
                                "metadata": {"categories": [f"cat{i % 2}"]},
                            }
                            for i in range(5)
                        ]
                    },
                ).status_code
                == 200
            )
            first = client.post(
                "/v1/rank", headers=headers, json={"user_id": "u1", "k": 2, "request_id": "req-rep"}
            )
            second = client.post(
                "/v1/rank", headers=headers, json={"user_id": "u1", "k": 2, "request_id": "req-rep"}
            )
            assert first.status_code == 200 and second.status_code == 200
            assert first.json()["decision_record"] == second.json()["decision_record"]
            assert verify_decision_record(first.json()["decision_record"])["valid"] is True
    finally:
        platform.close()


def test_decision_record_empty_slate_marks_propensities_unavailable() -> None:
    record = build_recommendation_decision_record(
        tenant_id="acme",
        project_id="acme",
        response={
            "request_id": "rec_empty_0001",
            "items": [],
            "funnel": [{"stage": "eligible_catalog", "count": 0}],
            "source_contributions": [],
            "as_of_ts": 1000.0,
        },
        execution_status="fallback",
        propensities=[],
    )
    assert record["propensity"]["available"] is False
    assert record["propensity"]["values"] is None
    assert record["evaluation_eligibility"]["eligible_for_ope"] is False
    reasons = record["evaluation_eligibility"]["reasons"]
    assert "fallback or degraded responses are not eligible for policy OPE" in reasons
    assert "no logged propensities are attached" in reasons
    assert record["execution"]["slate_item_ids"] == []
    assert verify_decision_record(record)["valid"] is True
