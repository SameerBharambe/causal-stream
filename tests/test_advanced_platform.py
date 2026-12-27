"""Tests for the method registry, retrieval index/backends, repetition policies and API."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from causal_stream.method_registry import (
    STATUS_DEFINITIONS,
    get_method,
    list_methods,
    registry_summary,
)
from causal_stream.recommendation import (
    CandidateSourceConfig,
    ObjectiveWeights,
    RecommendationEngine,
    RecommendationExperienceConfig,
    RerankConfig,
)
from causal_stream.retrieval_backends import (
    ExactEmbeddingBackend,
    FaissEmbeddingBackend,
    RetrievalIndexArtifact,
    reciprocal_rank_fusion,
)


def _small_artifact(version: str = "test-v1") -> RetrievalIndexArtifact:
    # Items 10, 20, 30, 40. Item 10 -> 20 (0.8), 30 (0.2); 20 -> 10 (0.8), 40 (0.5).
    # Transitions: 10 -> 30 (3), 10 -> 20 (1); 20 -> 40 (2).
    return RetrievalIndexArtifact(
        item_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        popularity=np.array([1.0, 4.0, 3.0, 2.0]),
        time_popularity=np.array([2.0, 1.0, 4.0, 3.0]),
        item_indptr=np.array([0, 2, 4, 4, 4], dtype=np.int64),
        item_indices=np.array([1, 2, 0, 3], dtype=np.int64),
        item_data=np.array([0.8, 0.2, 0.8, 0.5]),
        transition_indptr=np.array([0, 2, 3, 3, 3], dtype=np.int64),
        transition_indices=np.array([2, 1, 3], dtype=np.int64),
        transition_data=np.array([3.0, 1.0, 2.0]),
        version=version,
        built_at=1000.0,
        metadata={"protocol": "unit-test"},
    )


def test_registry_filters_and_truthfulness() -> None:
    summary = registry_summary()
    assert summary["total"] == len(list_methods())
    assert summary["total"] >= 30
    assert set(summary["by_status"]) <= set(STATUS_DEFINITIONS)
    assert summary["by_status"]["production_approved"] >= 10
    assert summary["by_status"]["external_reference"] >= 12
    external = list_methods(status="external_reference")
    assert {row["id"] for row in external} >= {
        "ext.recbole",
        "ext.torchrec",
        "ext.feast",
        "ext.obp",
    }
    assert all(row["reproduction_status"] == "not_integrated" for row in external)
    retrieval = list_methods(family="retrieval")
    assert any(row["id"] == "cs.retrieval.faiss_adapter" for row in retrieval)
    entry = get_method("research.lambda_mart")
    assert entry["license"].startswith("MIT")
    assert "lightgbm" in " ".join(entry["dependencies"])
    assert get_method("ext.autoresearch")["reproduction_status"] == "not_integrated"
    with pytest.raises(KeyError):
        get_method("missing.method")
    with pytest.raises(ValueError):
        list_methods(status="bogus")
    for row in list_methods():
        assert row["status"] in STATUS_DEFINITIONS
        assert row["id"] and row["name"] and row["family"]
        assert row["evaluation_protocol"]
        # External references must carry non-integrated reproduction status and a stated limitation.
        if row["status"] == "external_reference":
            assert row["reproduction_status"] == "not_integrated"
            assert len(row["limitations"]) > 10


def test_index_artifact_roundtrip_search_and_validation(tmp_path) -> None:
    artifact = _small_artifact()
    assert artifact.n_items == 4
    assert artifact.item_neighbors(10) == [(20, 0.8), (30, 0.2)]
    assert artifact.transition_neighbors(10) == [(30, 3.0), (20, 1.0)]
    assert artifact.position(30) == 2
    assert artifact.position(999) is None
    ranked = artifact.ranked_popularity()
    assert [item for item, _ in ranked] == [20, 30, 40, 10]
    time_ranked = artifact.ranked_popularity(time_aware=True, eligible_ids={10, 30, 40})
    assert [item for item, _ in time_ranked] == [30, 40, 10]
    # Seeds are excluded; eligibility filters candidates.
    scored = artifact.score_from_seeds({10: 1.0}, eligible_ids={10, 20, 30, 40})
    assert scored == [(20, 0.8), (30, 0.2)]
    assert artifact.score_from_seeds({10: 1.0}, eligible_ids={30}) == [(30, 0.2)]
    assert artifact.score_from_seeds({10: 1.0}, kind="transition") == [(30, 3.0), (20, 1.0)]
    assert artifact.score_from_seeds({999: 1.0}) == []
    with pytest.raises(ValueError):
        artifact.score_from_seeds({10: 1.0}, kind="bad")

    path = artifact.save(tmp_path / "index.npz")
    loaded = RetrievalIndexArtifact.load(path)
    assert loaded.version == "test-v1"
    assert loaded.health(now=1600.0)["age_seconds"] == 600.0
    assert loaded.metadata == {"protocol": "unit-test"}
    assert np.array_equal(loaded.item_indices, artifact.item_indices)

    with pytest.raises(ValueError):
        RetrievalIndexArtifact(
            item_ids=np.array([1, 1]),
            popularity=np.array([1.0, 1.0]),
            time_popularity=np.array([1.0, 1.0]),
            item_indptr=np.array([0, 0, 0]),
            item_indices=np.array([], dtype=np.int64),
            item_data=np.array([]),
            transition_indptr=np.array([0, 0, 0]),
            transition_indices=np.array([], dtype=np.int64),
            transition_data=np.array([]),
        )
    with pytest.raises(ValueError):
        RetrievalIndexArtifact(
            item_ids=np.array([1, 2]),
            popularity=np.array([1.0, -1.0]),
            time_popularity=np.array([1.0, 1.0]),
            item_indptr=np.array([0, 0, 0]),
            item_indices=np.array([], dtype=np.int64),
            item_data=np.array([]),
            transition_indptr=np.array([0, 0, 0]),
            transition_indices=np.array([], dtype=np.int64),
            transition_data=np.array([]),
        )


def test_embedding_backends_and_faiss_parity() -> None:
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(12, 6))
    ids = list(range(100, 112))
    exact = ExactEmbeddingBackend(ids, embeddings)
    query = embeddings[3] + 0.01 * rng.normal(size=6)
    hits = exact.search(query, 3)
    assert hits[0][0] == 103
    assert len(hits) == 3
    filtered = exact.search(query, 5, eligible_ids=[100, 105, 107])
    assert {item for item, _ in filtered} <= {100, 105, 107}
    assert exact.search(np.zeros(6), 3) == []
    assert exact.search(query, 0) == []
    with pytest.raises(ValueError):
        exact.search(np.ones(2), 3)
    assert exact.health()["exact"] is True

    if not FaissEmbeddingBackend.available():
        pytest.skip("faiss-cpu is an optional research dependency")
    for index_type in ("flat", "hnsw", "ivf"):
        backend = FaissEmbeddingBackend(ids, embeddings, index_type=index_type, nlist=2)
        top = backend.search(query, 3)
        assert top[0][0] == 103
        allowed = backend.search(query, 2, eligible_ids=[100, 105, 107])
        assert {item for item, _ in allowed} <= {100, 105, 107}
        assert len(allowed) == 2
        assert backend.health()["backend"] == f"faiss:{index_type}"
    with pytest.raises(ValueError):
        FaissEmbeddingBackend(ids, embeddings, index_type="bad")


def test_rrf_fusion_and_dedup() -> None:
    fused = reciprocal_rank_fusion(
        {"a": [1, 2, 3], "b": [2, 4]}, weights={"a": 1.0, "b": 2.0}, k=10, limit=3
    )
    assert [row["item_id"] for row in fused] == [2, 4, 1]
    assert set(fused[0]["sources"]) == {"a", "b"}
    assert fused[0]["sources"]["b"] == pytest.approx(2.0 / 11.0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": [1]}, k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": [1]}, weights={"a": -1.0})


def test_engine_uses_retrieval_index_and_reports_version() -> None:
    catalog = [
        {
            "item_id": i,
            "category": f"c{i}",
            "popularity": float(i),
            "quality": 0.5,
            "freshness": 0.5,
        }
        for i in [10, 20, 30, 40]
    ]
    artifact = _small_artifact("idx-2026-12")
    engine = RecommendationEngine(catalog, retrieval_index=artifact)
    config = RecommendationExperienceConfig(
        name="indexed",
        objective=ObjectiveWeights(
            relevance=1.0,
            ctr=0,
            conversion=0,
            purchase=0,
            revenue=0,
            engagement=0,
            retention=0,
            satisfaction=0,
            quality=0,
            uplift=0,
            freshness=0,
            popularity=0,
            diversity=0,
        ),
        candidate_sources=(
            CandidateSourceConfig("item_item", quota=10),
            CandidateSourceConfig("session", quota=10),
            CandidateSourceConfig("popularity", quota=10, params={"time_aware": True}),
        ),
        rerank=RerankConfig(
            diversity_lambda=0.0, suppress_repeated=True, repetition_policy="suppress_consumed"
        ),
        k=3,
        top_k_retrieve=10,
    )
    events = [
        {
            "event_id": "e1",
            "user_id": "u",
            "item_id": 10,
            "event_type": "view",
            "event_ts": 10.0,
            "session_id": "s",
        },
        {
            "event_id": "e2",
            "user_id": "u",
            "item_id": 20,
            "event_type": "view",
            "event_ts": 20.0,
            "session_id": "s",
        },
    ]
    result = engine.recommend("u", events, as_of_ts=100.0, config=config)
    assert result.retrieval_index_version == "idx-2026-12"
    assert result.to_dict()["retrieval_index_version"] == "idx-2026-12"
    sources = {row["source"] for row in result.source_contributions}
    assert {"item_item", "session", "popularity"} <= sources
    # Consumed items 10 and 20 are suppressed; remaining catalog items are candidates.
    assert {item.item_id for item in result.items} <= {30, 40}
    assert result.items[0].item_id == 30  # time-aware popularity favors 30
    assert "repetition_suppression" in result.constraints_applied

    with pytest.raises(ValueError):
        RecommendationEngine(
            [{"item_id": 1}],
            retrieval_index=RetrievalIndexArtifact(
                item_ids=np.array([2]),
                popularity=np.array([1.0]),
                time_popularity=np.array([1.0]),
                item_indptr=np.array([0, 0]),
                item_indices=np.array([], dtype=np.int64),
                item_data=np.array([]),
                transition_indptr=np.array([0, 0]),
                transition_indices=np.array([], dtype=np.int64),
                transition_data=np.array([]),
            ),
        )
    with pytest.raises(ValueError):
        RecommendationEngine([{"item_id": 1}], retrieval_index="not-an-index")  # type: ignore[arg-type]


def _repetition_engine() -> RecommendationEngine:
    catalog = [
        {
            "item_id": i,
            "category": "c",
            "popularity": float(10 - i),
            "quality": 0.5,
            "freshness": 0.5,
        }
        for i in range(6)
    ]
    return RecommendationEngine(catalog)


def _repetition_config(**rerank: object) -> RecommendationExperienceConfig:
    weights = ObjectiveWeights(
        relevance=0.0,
        ctr=0.0,
        conversion=0.0,
        purchase=0.0,
        revenue=0.0,
        engagement=0.0,
        retention=0.0,
        satisfaction=0.0,
        quality=0.0,
        uplift=0.0,
        freshness=0.0,
        popularity=1.0,
        diversity=0.0,
    )
    return RecommendationExperienceConfig(
        name="rep",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        rerank=RerankConfig(diversity_lambda=0.0, **rerank),  # type: ignore[arg-type]
        k=4,
        top_k_retrieve=10,
    )


def test_repetition_policies_window_decay_and_allow() -> None:
    engine = _repetition_engine()
    events = [
        {"event_id": "old", "user_id": "u", "item_id": 0, "event_type": "view", "event_ts": 100.0},
        {"event_id": "new", "user_id": "u", "item_id": 1, "event_type": "view", "event_ts": 1900.0},
        {
            "event_id": "imp",
            "user_id": "u",
            "item_id": 2,
            "event_type": "impression",
            "event_ts": 1950.0,
        },
    ]
    cutoff = 2000.0
    # suppress_consumed with a 500s window hides recent item 1 but allows older item 0 and impression item 2.
    windowed = engine.recommend(
        "u",
        events,
        as_of_ts=cutoff,
        config=_repetition_config(repetition_policy="suppress_consumed", repetition_window_s=500.0),
    )
    ids = [item.item_id for item in windowed.items]
    assert 1 not in ids
    assert 0 in ids and 2 in ids
    assert "repetition_suppression" in windowed.constraints_applied

    # suppress_consumed without a window suppresses all positive history, but not impressions.
    all_consumed = engine.recommend(
        "u",
        events,
        as_of_ts=cutoff,
        config=_repetition_config(repetition_policy="suppress_consumed"),
    )
    assert {item.item_id for item in all_consumed.items}.isdisjoint({0, 1})
    assert 2 in [item.item_id for item in all_consumed.items]

    # decay never hides consumed items; it applies a larger penalty to the recent item.
    catalog = [
        {"item_id": 0, "category": "c", "popularity": 1.0, "quality": 0.5, "freshness": 0.5},
        {"item_id": 1, "category": "c", "popularity": 5.0, "quality": 0.5, "freshness": 0.5},
        {"item_id": 2, "category": "c", "popularity": 0.5, "quality": 0.5, "freshness": 0.5},
    ]
    decay_engine = RecommendationEngine(catalog)
    decayed = decay_engine.recommend(
        "u",
        events,
        as_of_ts=cutoff,
        config=_repetition_config(
            repetition_policy="decay",
            repetition_window_s=500.0,
            repetition_decay_half_life_s=500.0,
            repetition_penalty=10.0,
        ),
    )
    decay_ids = [item.item_id for item in decayed.items]
    assert 1 in decay_ids  # not hidden
    assert decay_ids.index(0) < decay_ids.index(1)  # item 1 is penalized below item 0
    item_one = next(item for item in decayed.items if item.item_id == 1)
    assert any(reason.startswith("repetition_penalty:") for reason in item_one.reasons)
    assert "repetition_decay" in decayed.constraints_applied

    # allow leaves consumed items untouched and applies no suppression.
    allowed = engine.recommend(
        "u", events, as_of_ts=cutoff, config=_repetition_config(repetition_policy="allow")
    )
    assert 0 in [item.item_id for item in allowed.items] and 1 in [
        item.item_id for item in allowed.items
    ]
    assert "repetition_allowed" in allowed.constraints_applied

    # Disabling suppress_repeated bypasses every policy.
    disabled = engine.recommend(
        "u",
        events,
        as_of_ts=cutoff,
        config=_repetition_config(suppress_repeated=False, repetition_policy="suppress_consumed"),
    )
    assert 0 in [item.item_id for item in disabled.items] and 1 in [
        item.item_id for item in disabled.items
    ]
    assert not any(name.startswith("repetition") for name in disabled.constraints_applied)

    # All candidates consumed falls back to repeats with an explicit reason.
    exhausted_events = [
        {
            "event_id": f"v{i}",
            "user_id": "u",
            "item_id": i,
            "event_type": "click",
            "event_ts": 10.0 + i,
        }
        for i in range(6)
    ]
    exhausted = engine.recommend(
        "u",
        exhausted_events,
        as_of_ts=cutoff,
        config=_repetition_config(repetition_policy="suppress_consumed"),
    )
    assert exhausted.fallback is True
    assert any("repetition_fallback" in item.reasons for item in exhausted.items)

    with pytest.raises(ValueError):
        _repetition_config(repetition_policy="bogus").validate()
    with pytest.raises(ValueError):
        _repetition_config(repetition_policy="decay", repetition_window_s=0.0).validate()


def test_rrf_dedupes_duplicate_ids_within_one_source() -> None:
    fused = reciprocal_rank_fusion({"a": [1, 1, 2], "b": [3]}, weights={"a": 1.0, "b": 1.0}, k=60)
    by_id = {row["item_id"]: row for row in fused}
    assert by_id[1]["score"] == pytest.approx(1.0 / 61.0)
    assert by_id[2]["score"] == pytest.approx(1.0 / 62.0)
    assert by_id[1]["sources"] == {"a": pytest.approx(1.0 / 61.0)}
    assert by_id[3]["score"] == pytest.approx(1.0 / 61.0)


def test_methods_api_retrieval_status_and_experience_roundtrip(api_env, tmp_path) -> None:
    headers = {"X-API-Key": api_env.customer_key}
    response = api_env.customer.get("/v1/methods", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total"] == len(body["methods"])
    assert body["backend_availability"]["exact_numpy"] is True
    filtered = api_env.customer.get(
        "/v1/methods?family=ranking&status=production_approved", headers=headers
    )
    assert filtered.status_code == 200
    assert all(row["family"] == "ranking" for row in filtered.json()["methods"])
    bad = api_env.customer.get("/v1/methods?status=nope", headers=headers)
    assert bad.status_code == 422
    assert api_env.customer.get("/v1/methods").status_code == 401

    status = api_env.customer.get("/v1/recommendations/retrieval/status", headers=headers)
    assert status.status_code == 200
    payload = status.json()
    assert payload["tenant_id"] == api_env.tenant_id
    assert payload["retrieval_index_configured"] is False
    assert payload["retrieval_index"] is None
    assert "decay" in payload["repetition_policies"]

    # Register the artifact item ids in the tenant catalog, then attach the index.
    api_env.platform.register_catalog_items(
        api_env.tenant_id,
        [
            {
                "item_id": item_id,
                "title": f"Item {item_id}",
                "category": "books",
                "description": "d",
                "price": 1.0,
                "popularity": 1.0,
                "quality": 0.5,
                "freshness": 0.5,
                "embedding": [1.0, 0.0],
            }
            for item_id in (10, 20, 30, 40)
        ],
    )
    configured = api_env.platform.set_retrieval_index(api_env.tenant_id, _small_artifact("api-v1"))
    assert configured["retrieval_index_configured"] is True
    assert configured["retrieval_index"]["version"] == "api-v1"
    assert configured["retrieval_index"]["n_items"] == 4
    status_configured = api_env.customer.get(
        "/v1/recommendations/retrieval/status", headers=headers
    )
    assert status_configured.status_code == 200
    assert status_configured.json()["retrieval_index_configured"] is True
    assert status_configured.json()["retrieval_index"]["version"] == "api-v1"

    # The index round-trips through the tenant snapshot serializer.
    restored = api_env.platform._restore_tenant(
        api_env.platform._serialize_tenant(api_env.platform.get_tenant(api_env.tenant_id))
    )
    assert restored.retrieval_index is not None
    assert restored.retrieval_index.version == "api-v1"
    assert restored.retrieval_index.to_bytes() == _small_artifact("api-v1").to_bytes()

    # Loading from an NPZ file works and replaces the attached index.
    saved_path = _small_artifact("api-v2").save(tmp_path / "retrieval-index.npz")
    loaded_status = api_env.platform.load_retrieval_index(api_env.tenant_id, saved_path)
    assert loaded_status["retrieval_index"]["version"] == "api-v2"

    # Indexes that reference items outside the tenant catalog are rejected.
    with pytest.raises(Exception) as excinfo:
        foreign = RetrievalIndexArtifact(
            item_ids=np.array([10, 20, 30, 999], dtype=np.int64),
            popularity=np.array([1.0, 1.0, 1.0, 1.0]),
            time_popularity=np.array([1.0, 1.0, 1.0, 1.0]),
            item_indptr=np.array([0, 0, 0, 0, 0], dtype=np.int64),
            item_indices=np.array([], dtype=np.int64),
            item_data=np.array([], dtype=float),
            transition_indptr=np.array([0, 0, 0, 0, 0], dtype=np.int64),
            transition_indices=np.array([], dtype=np.int64),
            transition_data=np.array([], dtype=float),
        )
        api_env.platform.set_retrieval_index(api_env.tenant_id, foreign)
    assert getattr(excinfo.value, "status_code", None) == 422

    ops_headers = {"X-Ops-Key": api_env.ops_key}
    ops_methods = api_env.ops.get("/v1/ops/methods", headers=ops_headers)
    assert ops_methods.status_code == 200
    assert ops_methods.json()["ops_visibility"] == "registry_read_only"
    ops_retrieval = api_env.ops.get("/v1/ops/retrieval", headers=ops_headers)
    assert ops_retrieval.status_code == 200
    ops_body = ops_retrieval.json()
    assert ops_body["total"] == 1 and ops_body["indexes_configured"] == 1
    assert ops_body["tenants"][0]["tenant_id"] == api_env.tenant_id
    assert ops_body["tenants"][0]["retrieval_index_configured"] is True
    assert ops_body["tenants"][0]["index_version"] == "api-v2"

    created = api_env.platform.create_recommendation_experience(
        api_env.tenant_id,
        {
            "name": "decay test",
            "template_id": "homepage_personalization",
            "rerank": {
                "repetition_policy": "decay",
                "repetition_window_s": 86400.0,
                "repetition_penalty": 0.4,
                "repetition_decay_half_life_s": 43200.0,
            },
        },
        actor="test",
    )
    config = created["experience"]["config"]["rerank"]
    assert config["repetition_policy"] == "decay"
    assert config["repetition_window_s"] == 86400.0
    assert config["repetition_penalty"] == 0.4
    with pytest.raises(ValueError):
        api_env.platform.create_recommendation_experience(
            api_env.tenant_id,
            {"name": "bad policy", "rerank": {"repetition_policy": "bogus"}},
            actor="test",
        )


def test_recommendation_experience_rerank_controls_via_http(api_env: Any) -> None:
    headers = {"X-API-Key": api_env.customer_key}
    created = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=headers,
        json={
            "name": "http decay",
            "template_id": "homepage_personalization",
            "rerank": {
                "diversity_weight": 0.2,
                "freshness_weight": 0.1,
                "repetition_policy": "decay",
                "repetition_penalty": 0.35,
                "repetition_decay_half_life_s": 2592000.0,
            },
        },
    )
    assert created.status_code == 200, created.text
    rerank = created.json()["experience"]["config"]["rerank"]
    assert rerank["repetition_policy"] == "decay"
    assert rerank["repetition_penalty"] == 0.35
    assert rerank["repetition_decay_half_life_s"] == 2592000.0
    assert rerank["freshness_weight"] == 0.1
    assert rerank["diversity_lambda"] == 0.2

    bad_policy = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=headers,
        json={"name": "bad policy", "rerank": {"repetition_policy": "bogus"}},
    )
    assert bad_policy.status_code == 422
    bad_penalty = api_env.customer.post(
        "/v1/recommendations/experiences",
        headers=headers,
        json={"name": "bad penalty", "rerank": {"repetition_penalty": -0.5}},
    )
    assert bad_penalty.status_code == 422
