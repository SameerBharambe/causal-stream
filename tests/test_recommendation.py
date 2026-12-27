"""Tests for the standalone recommendation and personalization engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from causal_stream.recommendation import (
    CandidateSourceConfig,
    CatalogItem,
    HardConstraints,
    ObjectiveWeights,
    RecommendationEngine,
    RecommendationExperienceConfig,
    RerankConfig,
    auc_score,
    average_precision_at_k,
    brier_score,
    build_experience_config,
    build_user_profile,
    candidate_coverage,
    catalog_item_from_mapping,
    expected_calibration_error,
    get_template,
    hit_rate_at_k,
    intra_list_diversity,
    list_templates,
    log_loss,
    long_tail_exposure,
    mrr_at_k,
    ndcg_at_k,
    novelty_score,
    popularity_bias,
    precision_at_k,
    recall_at_k,
    retrieval_precision_at_k,
    retrieval_recall_at_k,
    serendipity_score,
    summarize_feedback,
)


def _catalog() -> list[dict[str, Any]]:
    """Return a deterministic mixed catalog with embeddings, categories and prices."""
    return [
        {
            "item_id": 0,
            "embedding": [1.0, 0.0, 0.0],
            "category": "books",
            "seller": "s1",
            "price": 10.0,
            "popularity": 10.0,
            "quality": 0.9,
            "freshness": 0.8,
            "ctr_score": 0.8,
            "conversion_score": 0.4,
            "uplift_score": 0.2,
            "tags": ["classic"],
        },
        {
            "item_id": 1,
            "embedding": [0.95, 0.05, 0.0],
            "category": "books",
            "seller": "s2",
            "price": 20.0,
            "popularity": 8.0,
            "quality": 0.8,
            "freshness": 0.7,
            "ctr_score": 0.7,
            "tags": ["new"],
        },
        {
            "item_id": 2,
            "embedding": [0.0, 1.0, 0.0],
            "category": "toys",
            "seller": "s1",
            "price": 30.0,
            "popularity": 4.0,
            "quality": 0.6,
            "freshness": 0.6,
            "ctr_score": 0.5,
            "sponsored": True,
        },
        {
            "item_id": 3,
            "embedding": [0.0, 0.0, 1.0],
            "category": "games",
            "seller": "s3",
            "price": 40.0,
            "popularity": 2.0,
            "quality": 0.5,
            "freshness": 0.5,
            "metadata": {"available": True, "edition": "standard"},
        },
        {
            "item_id": 4,
            "embedding": [0.0, 0.0, -1.0],
            "category": "toys",
            "seller": "s2",
            "price": 50.0,
            "popularity": 1.0,
            "quality": 0.4,
            "freshness": 0.4,
            "metadata": {"available": False},
            "sponsored": True,
        },
        {
            "item_id": 5,
            "embedding": [0.7, 0.7, 0.0],
            "category": "books",
            "seller": "s3",
            "price": 15.0,
            "popularity": 0.0,
            "quality": 0.9,
            "freshness": 1.0,
            "tags": ["classic", "new"],
            "metadata": {"available": True, "edition": "deluxe"},
            "custom_scores": {"satisfaction": 0.8, "loyalty": 0.9},
        },
    ]


def _events() -> list[dict[str, Any]]:
    """Return visible interaction history for several users and sessions."""
    rows: list[dict[str, Any]] = []
    # User u1: clicked items 0 and 1, then viewed 2 in a session; skipped 3.
    rows.extend(
        [
            {
                "event_id": "u1-1",
                "user_id": "u1",
                "item_id": 0,
                "event_type": "click",
                "event_ts": 100.0,
                "session_id": "sess-u1",
            },
            {
                "event_id": "u1-2",
                "user_id": "u1",
                "item_id": 1,
                "event_type": "click",
                "event_ts": 110.0,
                "session_id": "sess-u1",
            },
            {
                "event_id": "u1-3",
                "user_id": "u1",
                "item_id": 2,
                "event_type": "view",
                "event_ts": 115.0,
                "session_id": "sess-u1",
            },
            {
                "event_id": "u1-4",
                "user_id": "u1",
                "item_id": 3,
                "event_type": "skip",
                "event_ts": 116.0,
                "session_id": "sess-u1",
            },
        ]
    )
    # User u2: bought 0 and 1 and clicked 5, creating item-item co-occurrence.
    rows.extend(
        [
            {
                "event_id": "u2-1",
                "user_id": "u2",
                "item_id": 0,
                "event_type": "purchase",
                "event_ts": 101.0,
                "value": 12.5,
                "session_id": "sess-u2",
            },
            {
                "event_id": "u2-2",
                "user_id": "u2",
                "item_id": 1,
                "event_type": "click",
                "event_ts": 102.0,
                "session_id": "sess-u2",
            },
            {
                "event_id": "u2-3",
                "user_id": "u2",
                "item_id": 5,
                "event_type": "click",
                "event_ts": 103.0,
                "session_id": "sess-u2",
            },
        ]
    )
    # User u3: clicked 0 and 5, giving similar-user overlap with u1/u2.
    rows.extend(
        [
            {
                "event_id": "u3-1",
                "user_id": "u3",
                "item_id": 0,
                "event_type": "click",
                "event_ts": 104.0,
                "session_id": "sess-u3",
            },
            {
                "event_id": "u3-2",
                "user_id": "u3",
                "item_id": 5,
                "event_type": "click",
                "event_ts": 105.0,
                "session_id": "sess-u3",
            },
        ]
    )
    return rows


def test_templates_and_config_builder_cover_required_domains() -> None:
    templates = list_templates()
    ids = {row["template_id"] for row in templates}
    assert len(templates) >= 10
    assert {
        "homepage_personalization",
        "related_products",
        "frequently_bought_together",
        "similar_items",
        "personalized_feed",
        "search_ranking",
        "trending_now",
        "next_best_action",
        "content_recommendations",
        "cross_sell_upsell",
        "sponsored_ranking",
        "notifications",
    } <= ids
    for row in templates:
        assert row["name"]
        assert row["description"]
        assert row["use_case"]
        assert row["candidate_sources"]
        assert row["advanced_settings"]
        assert row["objective"]
    assert get_template("trending_now").personalization_mode == "global"
    config = build_experience_config(
        "sponsored_ranking",
        name="My sponsored slot",
        experience_id="exp_1",
        k=5,
        top_k_retrieve=50,
        exploration_policy="linucb",
    )
    assert config.name == "My sponsored slot"
    assert config.k == 5
    assert config.top_k_retrieve == 50
    assert config.hard_constraints.max_sponsored == 2
    payload = config.to_dict()
    assert payload["experience_id"] == "exp_1"
    assert payload["exploration_policy"] == "linucb"
    with pytest.raises(ValueError, match="unknown recommendation template"):
        get_template("not-a-template")
    with pytest.raises(ValueError):
        build_experience_config("not-a-template")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"k": 0}, "k must be"),
        ({"k": 101}, "k must be"),
        ({"k": 10, "top_k_retrieve": 5}, "top_k_retrieve"),
        ({"name": ""}, "experience name"),
        ({"personalization_mode": "weird"}, "personalization_mode"),
        ({"exploration_policy": ""}, "exploration_policy"),
        ({"objective": ObjectiveWeights(relevance=-1.0)}, "non-negative"),
        (
            {
                "objective": ObjectiveWeights(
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
                    popularity=0.0,
                    diversity=0.0,
                )
            },
            "at least one",
        ),
        ({"hard_constraints": HardConstraints(min_price=10, max_price=5)}, "must not exceed"),
        ({"hard_constraints": HardConstraints(max_sponsored=-1)}, "max_sponsored"),
        ({"hard_constraints": HardConstraints(min_price=-1)}, "min_price"),
        ({"rerank": RerankConfig(diversity_lambda=-0.1)}, "diversity_lambda"),
        ({"rerank": RerankConfig(diversity_mode="bad")}, "diversity_mode"),  # type: ignore[arg-type]
        ({"rerank": RerankConfig(sponsored_positions=(-1,))}, "sponsored_positions"),
        (
            {"candidate_sources": (CandidateSourceConfig("bad-source"),)},
            "unknown candidate source",
        ),
        (
            {
                "candidate_sources": (
                    CandidateSourceConfig("popularity"),
                    CandidateSourceConfig("popularity"),
                )
            },
            "duplicate candidate source",
        ),
    ],
)
def test_experience_config_validation(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_experience_config("homepage_personalization", **kwargs)


def test_catalog_coercion_and_validation() -> None:
    item = catalog_item_from_mapping(
        {
            "item_id": 7,
            "embedding": [1, 0],
            "metadata": {
                "category": "books",
                "categories": ["books", "classics"],
                "seller": "s1",
                "price": 9.5,
                "popularity": 3,
                "quality": 0.7,
                "freshness": 0.6,
                "sponsored": True,
                "tags": ["a", "a", "b"],
                "eval_ok": True,
                "available": False,
                "eligible": True,
            },
            "ctr_score": 0.4,
        }
    )
    assert item.categories == ("books", "classics")
    assert item.tags == ("a", "b")
    assert item.available is False
    assert item.sponsored is True
    assert item.ctr_score == 0.4
    assert item.metadata["eval_ok"] is True
    assert item.price == 9.5
    with pytest.raises(ValueError, match="item_id"):
        catalog_item_from_mapping({"item_id": -1})
    with pytest.raises(ValueError, match="embedding"):
        catalog_item_from_mapping({"item_id": 1, "embedding": [1.0, float("nan")]})
    with pytest.raises(ValueError, match="metadata"):
        catalog_item_from_mapping({"item_id": 1, "metadata": []})
    with pytest.raises(ValueError, match="available"):
        catalog_item_from_mapping({"item_id": 1, "available": "yes"})
    with pytest.raises(ValueError, match="quality"):
        catalog_item_from_mapping({"item_id": 1, "quality": 1.5})
    with pytest.raises(ValueError, match="price"):
        catalog_item_from_mapping({"item_id": 1, "price": -2})
    with pytest.raises(ValueError, match="custom_scores"):
        catalog_item_from_mapping({"item_id": 1, "custom_scores": []})
    direct = CatalogItem(item_id=1, embedding=np.array([1.0, 0.0]), categories=("x",))
    engine = RecommendationEngine([direct])
    assert engine.catalog_size == 1
    assert engine.embedding_dim == 2
    with pytest.raises(ValueError, match="duplicate"):
        RecommendationEngine([direct, direct])
    with pytest.raises(ValueError, match="all or no"):
        RecommendationEngine(
            [CatalogItem(item_id=1, embedding=np.array([1.0])), CatalogItem(item_id=2)]
        )
    with pytest.raises(ValueError, match="same dimension"):
        RecommendationEngine(
            [
                CatalogItem(item_id=1, embedding=np.array([1.0, 0.0])),
                CatalogItem(item_id=2, embedding=np.array([1.0, 0.0, 0.0])),
            ]
        )
    with pytest.raises(ValueError, match="finite"):
        RecommendationEngine([CatalogItem(item_id=1, popularity=float("inf"))])


# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------


def test_ranking_metrics_known_values() -> None:
    assert ndcg_at_k([0.0, 0.0, 0.0], k=3) == 0.0
    assert ndcg_at_k([3.0, 2.0, 0.0], k=3) == pytest.approx(1.0)
    expected_dcg = 3.0 / np.log2(3) + 2.0 / 2.0
    expected_idcg = 3.0 + 2.0 / np.log2(3)
    assert ndcg_at_k([0.0, 3.0, 2.0], k=3) == pytest.approx(expected_dcg / expected_idcg)
    assert ndcg_at_k([1.0, 0.0, 0.0], k=2) == pytest.approx(1.0)
    assert mrr_at_k([0.0, 0.0, 1.0, 1.0], k=5) == pytest.approx(1.0 / 3.0)
    assert mrr_at_k([0.0, 0.0], k=2) == 0.0
    assert precision_at_k([1.0, 0.0, 2.0, 0.0], k=4) == pytest.approx(0.5)
    assert precision_at_k([1.0, 1.0], k=4) == pytest.approx(0.5)
    assert recall_at_k([1.0, 0.0, 1.0, 1.0], k=2) == pytest.approx(1.0 / 3.0)
    assert recall_at_k([0.0, 0.0], k=2) == 0.0
    # AP@3: one hit at rank 1 and one at rank 3, two total relevant, denominator min(2, 3)=2.
    assert average_precision_at_k([1.0, 0.0, 1.0], k=3) == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert average_precision_at_k([1.0, 0.0], k=2, total_relevant=4) == pytest.approx(1.0 / 2.0)
    assert average_precision_at_k([0.0, 0.0], k=2) == 0.0
    with pytest.raises(ValueError):
        ndcg_at_k([1.0], k=0)
    with pytest.raises(ValueError):
        ndcg_at_k([-1.0], k=2)
    with pytest.raises(ValueError):
        average_precision_at_k([1.0], k=2, total_relevant=-1)


def test_probability_and_auc_metrics() -> None:
    assert auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert auc_score([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert auc_score([1, 1], [0.2, 0.8]) is None
    assert auc_score([0, 1], [0.2, 0.8]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        auc_score([0, 1], [0.5])
    with pytest.raises(ValueError, match="binary"):
        auc_score([0, 2], [0.2, 0.8])
    assert brier_score([1, 0], [0.9, 0.1]) == pytest.approx(0.01)
    assert brier_score([], []) is None
    assert log_loss([1, 0], [0.9, 0.1]) == pytest.approx(-np.log(0.9) * 0.5 - np.log(0.9) * 0.5)
    assert log_loss([0.0], [1.0]) > 20.0
    assert log_loss([], []) is None
    assert expected_calibration_error([0.0, 1.0], [0, 1]) == pytest.approx(0.0)
    assert expected_calibration_error([0.1, 0.9], [0, 1]) == pytest.approx(0.1)
    assert expected_calibration_error([0.2, 0.8], [1, 0]) == pytest.approx(0.8)
    assert expected_calibration_error([0.1, 0.9], [0, 0], n_bins=1) == pytest.approx(0.5)
    assert expected_calibration_error([], []) is None
    with pytest.raises(ValueError):
        brier_score([0.5], [0.5])
    with pytest.raises(ValueError):
        log_loss([0], [1.5])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [0.5], n_bins=5)
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [0], n_bins=0)


def test_retrieval_and_quality_metrics_known_values() -> None:
    assert retrieval_recall_at_k([1, 2, 3], [2, 4], k=3) == pytest.approx(0.5)
    assert retrieval_precision_at_k([1, 2, 3], [2, 4], k=3) == pytest.approx(1.0 / 3.0)
    assert hit_rate_at_k([1, 2, 3], [4], k=3) == 0.0
    assert hit_rate_at_k([1, 2, 3], [3], k=1) == 0.0
    assert candidate_coverage([[1, 2], [2, 3]], 4) == pytest.approx(0.75)
    assert candidate_coverage([], 0) == 0.0
    with pytest.raises(ValueError):
        retrieval_recall_at_k([1], [1], k=0)
    catalog = {item.item_id: item for item in RecommendationEngine(_catalog()).catalog.values()}
    # Similarity between item 0 and item 1 is near 0.998; item 0 and 2 are orthogonal.
    diverse = intra_list_diversity([0, 2], catalog)
    similar = intra_list_diversity([0, 1], catalog)
    assert diverse > similar
    assert intra_list_diversity([0], catalog) == 0.0
    # Popularity normalized by max (10): item 0 -> 0, item 5 -> 1.
    assert novelty_score([0, 5], catalog) == pytest.approx(0.5)
    assert popularity_bias([0, 5], catalog) == pytest.approx(0.5)
    # Bottom 50% of 6 items = 3 lowest popularity items (ids 5,4,3).
    assert long_tail_exposure([3, 4, 5, 0], catalog) == pytest.approx(0.75)
    assert long_tail_exposure([], catalog) == 0.0
    # Item 5 has zero popularity -> novelty 1; relevance 1 -> serendipity 1/len.
    assert serendipity_score([5, 0], {5: 1.0, 0: 1.0}, catalog) == pytest.approx(0.5)
    assert serendipity_score([0], {}, catalog) == 0.0
    no_emb = {
        0: CatalogItem(item_id=0, categories=("a",), tags=("x",)),
        1: CatalogItem(item_id=1, categories=("a",), tags=("x",)),
    }
    assert intra_list_diversity([0, 1], no_emb) == 0.0
    no_emb2 = {
        0: CatalogItem(item_id=0, categories=("a",)),
        1: CatalogItem(item_id=1, categories=("b",)),
    }
    assert intra_list_diversity([0, 1], no_emb2) == 1.0


# ---------------------------------------------------------------------------
# Point-in-time profile and feedback attribution
# ---------------------------------------------------------------------------


def test_user_profile_is_point_in_time_and_handles_cold_start() -> None:
    catalog = RecommendationEngine(_catalog()).catalog
    events: list[dict[str, Any]] = [
        {
            "event_id": "e1",
            "user_id": "p1",
            "item_id": 0,
            "event_type": "click",
            "event_ts": 100.0,
            "available_at": 100.0,
        },
        {
            "event_id": "e2",
            "user_id": "p1",
            "item_id": 1,
            "event_type": "click",
            "event_ts": 110.0,
            "available_at": 150.0,
        },
        {
            "event_id": "e3",
            "user_id": "p1",
            "item_id": 4,
            "event_type": "click",
            "event_ts": 200.0,
            "available_at": 200.0,
        },
        {
            "event_id": "e4",
            "user_id": "p1",
            "item_id": 5,
            "event_type": "impression",
            "event_ts": 90.0,
            "available_at": 90.0,
        },
        {"event_id": "e5", "user_id": "p1", "item_id": 2, "event_type": "click", "event_ts": 105.0},
        {"event_id": "e5", "user_id": "p1", "item_id": 2, "event_type": "click", "event_ts": 105.0},
    ]
    early = build_user_profile(
        events, "p1", 120.0, knowledge_ts=120.0, catalog=catalog, half_life_s=100.0
    )
    assert early.seen_items == frozenset({0, 5, 2})
    assert 1 not in early.seen_items
    assert 4 not in early.seen_items
    assert 4 not in early.recent_items
    assert set(early.recent_items) == {0, 2}
    assert "books" in early.category_affinity
    assert early.embedding is not None
    assert early.is_cold_start is False
    assert early.authenticated is True
    assert early.last_active_ts == 105.0
    assert early.interaction_count == 3  # two clicks plus one impression
    later = build_user_profile(
        events, "p1", 250.0, knowledge_ts=250.0, catalog=catalog, half_life_s=100.0
    )
    assert 4 in later.recent_items
    assert 1 in later.recent_items
    assert later.category_affinity["books"] > 0.0
    cold = build_user_profile(events, "new-user", 120.0, catalog=catalog)
    assert cold.is_cold_start is True
    assert cold.embedding is None
    assert cold.recent_items == ()
    anon = build_user_profile(
        [],
        "anon-visitor-1",
        120.0,
        catalog=catalog,
        context_features={
            "preferred_categories": ["games"],
            "excluded_categories": ["toys"],
            "blocked_categories": ["books"],
            "exclude_item_ids": [4],
            "user_embedding": [0.0, 0.0, 1.0],
        },
        explicit_preferences="games",
    )
    assert anon.authenticated is False
    assert anon.is_cold_start is False
    assert anon.category_affinity["games"] >= 1.0
    assert anon.excluded_categories == ("toys", "books")
    assert anon.excluded_items == frozenset({4})
    neg_events = events + [
        {
            "event_id": "neg",
            "user_id": "p1",
            "item_id": 0,
            "event_type": "dislike",
            "event_ts": 130.0,
        }
    ]
    neg = build_user_profile(neg_events, "p1", 140.0, catalog=catalog)
    assert 0 in neg.excluded_items
    assert 0 in neg.negative_items
    reengaged = neg_events + [
        {
            "event_id": "pos2",
            "user_id": "p1",
            "item_id": 0,
            "event_type": "click",
            "event_ts": 135.0,
        }
    ]
    assert 0 not in build_user_profile(reengaged, "p1", 140.0, catalog=catalog).excluded_items
    with pytest.raises(ValueError, match="user_id"):
        build_user_profile(events, "", 120.0)
    with pytest.raises(ValueError, match="as_of_ts"):
        build_user_profile(events, "p1", -1.0)
    with pytest.raises(ValueError, match="half_life_s"):
        build_user_profile(events, "p1", 120.0, half_life_s=0.0)
    with pytest.raises(ValueError, match="history_limit"):
        build_user_profile(events, "p1", 120.0, history_limit=0)
    with pytest.raises(ValueError, match="context_features"):
        build_user_profile(events, "p1", 120.0, context_features=[])


def test_event_validation_and_dedupe() -> None:
    good = {"event_id": "e1", "user_id": "u", "item_id": 0, "event_type": "click", "event_ts": 1.0}
    eng = RecommendationEngine(_catalog())
    result = eng.recommend("u", [good, good], as_of_ts=2.0)
    assert result.user_id == "u"
    with pytest.raises(ValueError, match="event_id"):
        eng.recommend("u", [dict(good, event_id="")], as_of_ts=2.0)
    with pytest.raises(ValueError, match="event_type"):
        eng.recommend("u", [dict(good, event_type="bogus")], as_of_ts=2.0)
    with pytest.raises(ValueError, match="item_id"):
        eng.recommend("u", [dict(good, item_id=-1)], as_of_ts=2.0)
    with pytest.raises(ValueError, match="event_ts"):
        eng.recommend("u", [dict(good, event_ts=float("nan"))], as_of_ts=2.0)
    with pytest.raises(ValueError, match="metadata"):
        eng.recommend("u", [dict(good, metadata=[])], as_of_ts=2.0)
    with pytest.raises(ValueError, match="session_id"):
        eng.recommend("u", [dict(good, session_id="")], as_of_ts=2.0)
    with pytest.raises(ValueError, match="request_id"):
        eng.recommend("u", [good], as_of_ts=2.0, request_id="")
    with pytest.raises(ValueError, match="mapping"):
        eng.recommend("u", [good], as_of_ts=2.0, context_features=[])
    with pytest.raises(ValueError, match="sequence"):
        eng.recommend("u", "nope", as_of_ts=2.0)
    with pytest.raises(ValueError, match="embedding dimension"):
        eng.recommend(
            "u",
            [],
            as_of_ts=2.0,
            context_features={"user_embedding": [1.0, 2.0]},
        )


def test_summarize_feedback_attribution_windows_dedupe_and_dimensions() -> None:
    events: list[dict[str, Any]] = [
        {
            "event_id": "imp1",
            "user_id": "u",
            "item_id": 1,
            "event_type": "impression",
            "event_ts": 100.0,
            "request_id": "r1",
            "metadata": {
                "policy_version_id": "pv1",
                "model_version": "m1",
                "source": "two_tower",
                "recommended": True,
                "displayed": True,
            },
        },
        {
            "event_id": "click1",
            "user_id": "u",
            "item_id": 1,
            "event_type": "click",
            "event_ts": 110.0,
            "request_id": "r1",
        },
        {
            "event_id": "click1",
            "user_id": "u",
            "item_id": 1,
            "event_type": "click",
            "event_ts": 111.0,
            "request_id": "r1",
        },
        {
            "event_id": "conv1",
            "user_id": "u",
            "item_id": 1,
            "event_type": "conversion",
            "event_ts": 119.0,
            "value": 25.0,
            "request_id": "r1",
        },
        {
            "event_id": "purchase1",
            "user_id": "u",
            "item_id": 1,
            "event_type": "purchase",
            "event_ts": 200.0,
            "value": 50.0,
            "request_id": "r1",
        },
        {
            "event_id": "imp2",
            "user_id": "u2",
            "item_id": 2,
            "event_type": "impression",
            "event_ts": 105.0,
            "request_id": "r2",
            "metadata": {
                "policy_version_id": "pv2",
                "model_version": "m2",
                "source": "popularity",
                "recommended": True,
                "displayed": False,
            },
        },
        {
            "event_id": "click2",
            "user_id": "u2",
            "item_id": 2,
            "event_type": "click",
            "event_ts": 106.0,
            "request_id": "r2",
        },
        {
            "event_id": "click3",
            "user_id": "u3",
            "item_id": 3,
            "event_type": "click",
            "event_ts": 107.0,
            "request_id": "r3",
        },
        {
            "event_id": "imp3",
            "user_id": "u4",
            "item_id": 4,
            "event_type": "impression",
            "event_ts": 108.0,
        },
        {
            "event_id": "late",
            "user_id": "u4",
            "item_id": 4,
            "event_type": "click",
            "event_ts": 50.0,
        },
    ]
    summary = summarize_feedback(events, attribution_window_s=20.0)
    assert summary["events_total"] == len(events)
    assert summary["duplicates_removed"] == 1
    assert summary["out_of_order_events"] == 2
    assert summary["impressions"] == 3
    assert summary["recommended_items"] == 3
    assert summary["displayed_items"] == 2
    assert summary["clicks"] == 4
    assert summary["conversions"] == 1
    assert summary["purchases"] == 1
    assert summary["revenue"] == pytest.approx(75.0)
    assert summary["attributed_clicks"] == 2
    assert summary["attributed_conversions"] == 1
    assert summary["attributed_purchases"] == 0
    assert summary["attributed_revenue"] == pytest.approx(25.0)
    assert summary["delayed_outcomes"] == 1
    assert summary["unattributed_outcomes"] == 2
    assert summary["ctr"] == pytest.approx(1.0)
    assert summary["conversion_rate"] == pytest.approx(0.5)
    assert summary["by_policy"]["pv1"]["clicks"] == 1.0
    assert summary["by_policy"]["pv1"]["conversions"] == 1.0
    assert summary["by_policy"]["pv1"]["revenue"] == pytest.approx(25.0)
    assert summary["by_policy"]["pv2"]["clicks"] == 1.0
    assert summary["by_model"]["m1"]["clicks"] == 1.0
    assert summary["by_model"]["m2"]["clicks"] == 1.0
    assert summary["by_source"]["two_tower"]["conversions"] == 1.0
    assert summary["by_source"]["popularity"]["clicks"] == 1.0
    assert "incremental" in summary["attribution_note"].lower()
    filtered = summarize_feedback(events, attribution_window_s=20.0, as_of_ts=109.0)
    assert filtered["clicks"] == 3
    assert filtered["delayed_outcomes"] == 0
    assert summarize_feedback([], attribution_window_s=20.0)["events_total"] == 0
    assert summarize_feedback([], attribution_window_s=20.0)["ctr"] == 0.0
    with pytest.raises(ValueError, match="attribution_window_s"):
        summarize_feedback(events, attribution_window_s=-1.0)
    with pytest.raises(ValueError, match="as_of_ts"):
        summarize_feedback(events, as_of_ts=-1.0)


# ---------------------------------------------------------------------------
# Candidate generation, constraints, ranking and re-ranking
# ---------------------------------------------------------------------------


def test_candidate_generation_sources_quotas_dedupe_and_custom_index() -> None:
    engine = RecommendationEngine(_catalog())
    events = _events()
    config = RecommendationExperienceConfig(
        name="all sources",
        experience_id="exp_all",
        candidate_sources=(
            CandidateSourceConfig("two_tower", quota=3),
            CandidateSourceConfig("item_item", quota=3),
            CandidateSourceConfig("content", quota=3),
            CandidateSourceConfig("session", quota=3),
            CandidateSourceConfig("similar_user", quota=3),
            CandidateSourceConfig("popularity", quota=2),
            CandidateSourceConfig("trending", quota=3, params={"window_s": 100.0}),
            CandidateSourceConfig("cold_start", quota=2),
        ),
        k=4,
        top_k_retrieve=30,
        rerank=RerankConfig(suppress_repeated=False),
    )
    result = engine.generate_candidates("u1", events, as_of_ts=120.0, config=config)
    assert result.funnel["catalog"] == 6
    # item 3 is excluded by negative feedback, item 4 is unavailable, item 2 is sponsored
    # and the default hard constraint caps sponsored items at zero.
    assert result.funnel["eligible_catalog"] == 3
    assert result.funnel["constraints_removed"] == 3
    assert result.funnel["source_candidates"] == sum(result.source_counts.values())
    assert result.funnel["deduped_candidates"] == len(result.candidates)
    assert len({c.item_id for c in result.candidates}) == len(result.candidates)
    assert {c.item_id for c in result.candidates} <= {0, 1, 5}
    assert any(c.item_id == 5 for c in result.candidates)
    assert result.source_counts["popularity"] <= 2
    assert result.source_counts["two_tower"] <= 3
    assert result.generated_counts["popularity"] >= result.source_counts["popularity"]
    for source in ("two_tower", "item_item", "content", "similar_user", "popularity", "trending"):
        assert source in result.source_counts
        assert result.source_counts[source] > 0
    assert result.profile.is_cold_start is False
    assert result.profile.recent_items
    assert result.profile.session_items
    assert result.fallback_used is False
    ordered = [c.normalized_score for c in result.candidates]
    assert ordered == sorted(ordered, reverse=True)

    # All sources disabled: automatic popularity fallback is labelled cold_start.
    disabled = RecommendationExperienceConfig(
        name="fallback",
        candidate_sources=(CandidateSourceConfig("two_tower", quota=0),),
        k=3,
        top_k_retrieve=10,
    )
    fallback = engine.generate_candidates("u1", events, as_of_ts=120.0, config=disabled)
    assert fallback.fallback_used is True
    assert fallback.candidates
    assert all(c.source == "cold_start" for c in fallback.candidates)
    assert [c.item_id for c in fallback.candidates][:2] == [0, 1]
    no_fallback = RecommendationExperienceConfig(
        name="no fallback",
        candidate_sources=(CandidateSourceConfig("two_tower", quota=0),),
        k=3,
        top_k_retrieve=10,
        fallback_to_popularity=False,
    )
    assert (
        engine.generate_candidates("u1", events, as_of_ts=120.0, config=no_fallback).candidates
        == ()
    )

    class StubIndex:
        def search(
            self, query_embedding: np.ndarray, k: int, eligible_item_ids: Any = None
        ) -> list[tuple[int, float]]:
            assert query_embedding.shape == (3,)
            assert k == 5
            return [(5, 0.9), (99, 0.8), (0, 0.1)]

    indexed = RecommendationEngine(_catalog(), candidate_index=StubIndex())
    only_tt = RecommendationExperienceConfig(
        name="tt",
        candidate_sources=(CandidateSourceConfig("two_tower", quota=5),),
        k=3,
        top_k_retrieve=10,
    )
    hits = indexed.generate_candidates("u1", events, as_of_ts=120.0, config=only_tt)
    assert [c.item_id for c in hits.candidates] == [5, 0]
    assert all(c.source == "two_tower" for c in hits.candidates)

    class BadIndex:
        def search(
            self, query_embedding: np.ndarray, k: int, eligible_item_ids: Any = None
        ) -> list[Any]:
            return [("bad", 0.5)]

    bad = RecommendationEngine(_catalog(), candidate_index=BadIndex())
    with pytest.raises(ValueError, match="item ids must be integers"):
        bad.generate_candidates("u1", events, as_of_ts=120.0, config=only_tt)


def test_seed_item_and_item_to_item_templates() -> None:
    engine = RecommendationEngine(_catalog())
    events = _events()
    for template_id in ("related_products", "similar_items", "frequently_bought_together"):
        config = build_experience_config(template_id, k=4, top_k_retrieve=20)
        result = engine.recommend("u1", events, as_of_ts=120.0, seed_item_id=0, config=config)
        assert result.items
        assert all(item.item_id != 0 for item in result.items)
        assert {item.source for item in result.items} <= {
            "content",
            "item_item",
            "popularity",
            "two_tower",
            "cold_start",
        }
    with pytest.raises(ValueError, match="seed_item_id"):
        engine.recommend("u1", events, as_of_ts=120.0, seed_item_id=99)


def test_hard_constraints_override_learned_scores() -> None:
    items: list[dict[str, Any]] = [
        {
            "item_id": 0,
            "category": "books",
            "seller": "ok",
            "price": 10.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 1.0,
        },
        {
            "item_id": 1,
            "category": "books",
            "seller": "ok",
            "price": 10.0,
            "metadata": {"edition": "deluxe"},
            "available": False,
            "popularity": 100.0,
        },
        {
            "item_id": 2,
            "category": "books",
            "seller": "ok",
            "price": 10.0,
            "metadata": {"edition": "deluxe"},
            "eligible": False,
            "popularity": 100.0,
        },
        {
            "item_id": 3,
            "category": "blocked",
            "seller": "ok",
            "price": 10.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 100.0,
        },
        {
            "item_id": 4,
            "category": "books",
            "seller": "bad",
            "price": 10.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 100.0,
        },
        {
            "item_id": 5,
            "category": "books",
            "seller": "ok",
            "price": 100.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 100.0,
        },
        {
            "item_id": 6,
            "category": "books",
            "seller": "ok",
            "price": 10.0,
            "metadata": {"edition": "standard"},
            "popularity": 100.0,
        },
        {
            "item_id": 7,
            "category": "books",
            "seller": "ok",
            "price": 20.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 50.0,
            "sponsored": True,
        },
        {
            "item_id": 8,
            "category": "books",
            "seller": "ok",
            "price": 30.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 40.0,
            "sponsored": True,
        },
        {
            "item_id": 9,
            "category": "books",
            "seller": "ok",
            "price": 10.0,
            "metadata": {"edition": "deluxe"},
            "popularity": 100.0,
        },
    ]
    engine = RecommendationEngine(
        items,
        default_config=RecommendationExperienceConfig(
            name="constraints",
            objective=ObjectiveWeights(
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
            ),
            hard_constraints=HardConstraints(
                exclude_item_ids=(9,),
                blocked_categories=("blocked",),
                blocked_sellers=("bad",),
                min_price=5.0,
                max_price=50.0,
                max_sponsored=1,
                required_attributes=(("edition", "deluxe"),),
            ),
            candidate_sources=(CandidateSourceConfig("popularity", quota=50),),
            k=10,
            top_k_retrieve=50,
        ),
    )
    result = engine.recommend("u", [], as_of_ts=100.0)
    ids = [item.item_id for item in result.items]
    assert set(ids) <= {0, 7, 8}
    assert 0 in ids
    assert sum(1 for item in result.items if item.sponsored) <= 1
    assert result.funnel["eligible_catalog"] == 3
    assert result.funnel["constraints_removed"] == 7
    assert "excluded_items" in result.constraints_applied
    assert "blocked_categories" in result.constraints_applied
    assert "blocked_sellers" in result.constraints_applied
    assert "price_range" in result.constraints_applied
    assert "required_attributes" in result.constraints_applied
    assert "max_sponsored" in result.constraints_applied
    # Zero sponsored cap removes sponsored items before scoring.
    zero_sponsored = RecommendationExperienceConfig(
        name="no sponsor",
        objective=engine._default_config.objective,
        hard_constraints=HardConstraints(
            exclude_item_ids=(9,),
            blocked_categories=("blocked",),
            blocked_sellers=("bad",),
            min_price=5.0,
            max_price=50.0,
            max_sponsored=0,
            required_attributes=(("edition", "deluxe"),),
        ),
        candidate_sources=(CandidateSourceConfig("popularity", quota=50),),
        k=10,
        top_k_retrieve=50,
    )
    zero = engine.recommend("u", [], as_of_ts=100.0, config=zero_sponsored)
    assert [item.item_id for item in zero.items] == [0]
    # Category and seller caps are hard selection constraints.
    duplicate_catalog = [
        {
            "item_id": i,
            "category": "books" if i < 3 else "toys",
            "seller": "s1" if i < 2 else f"s{i}",
            "popularity": 10.0 - i,
        }
        for i in range(5)
    ]
    capped_engine = RecommendationEngine(duplicate_catalog)
    capped = RecommendationExperienceConfig(
        name="caps",
        objective=ObjectiveWeights(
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
        ),
        hard_constraints=HardConstraints(max_per_category=1, max_per_seller=1),
        candidate_sources=(CandidateSourceConfig("popularity", quota=20),),
        k=5,
        top_k_retrieve=20,
    )
    assert capped is not None
    capped_result = capped_engine.recommend("u", [], as_of_ts=100.0, config=capped)
    books = [i for i in capped_result.items if "books" in i.categories]
    assert len(books) <= 1
    sellers = [i.seller for i in capped_result.items]
    assert len(sellers) == len(set(sellers))


def test_diversity_xquad_novelty_freshness_and_sponsored_slots() -> None:
    catalog = [
        {
            "item_id": 0,
            "embedding": [1.0, 0.0, 0.0],
            "category": "a",
            "tags": ["x"],
            "popularity": 5.0,
            "ctr_score": 0.8,
            "freshness": 0.2,
        },
        {
            "item_id": 1,
            "embedding": [0.99, 0.01, 0.0],
            "category": "a",
            "tags": ["x"],
            "popularity": 4.0,
            "ctr_score": 0.8,
            "freshness": 0.9,
        },
        {
            "item_id": 2,
            "embedding": [0.0, 1.0, 0.0],
            "category": "b",
            "tags": ["y"],
            "popularity": 3.0,
            "ctr_score": 0.8,
            "freshness": 0.5,
        },
        {
            "item_id": 3,
            "embedding": [0.98, 0.0, 0.2],
            "category": "c",
            "tags": ["z"],
            "popularity": 2.0,
            "ctr_score": 0.8,
            "freshness": 0.5,
        },
    ]
    weights = ObjectiveWeights(
        relevance=0.0,
        ctr=1.0,
        conversion=0.0,
        purchase=0.0,
        revenue=0.0,
        engagement=0.0,
        retention=0.0,
        satisfaction=0.0,
        quality=0.0,
        uplift=0.0,
        freshness=0.0,
        popularity=0.0,
        diversity=0.0,
    )
    base = dict(
        name="div",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=20),),
        hard_constraints=HardConstraints(max_sponsored=0),
        k=3,
        top_k_retrieve=20,
    )
    engine = RecommendationEngine(catalog)
    no_div = engine.recommend(
        "u",
        [],
        as_of_ts=100.0,
        config=RecommendationExperienceConfig(
            **base, rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False)
        ),
    )
    assert [i.item_id for i in no_div.items] == [0, 1, 2]
    mmr = engine.recommend(
        "u",
        [],
        as_of_ts=100.0,
        config=RecommendationExperienceConfig(
            **base, rerank=RerankConfig(diversity_lambda=0.9, suppress_repeated=False)
        ),
    )
    assert [i.item_id for i in mmr.items][:2] == [0, 2]
    assert intra_list_diversity(
        [i.item_id for i in mmr.items], engine.catalog
    ) >= intra_list_diversity([i.item_id for i in no_div.items], engine.catalog)
    xquad = engine.recommend(
        "u",
        [],
        as_of_ts=100.0,
        config=RecommendationExperienceConfig(
            **base,
            rerank=RerankConfig(
                diversity_mode="xquad", diversity_lambda=0.9, suppress_repeated=False
            ),
        ),
    )
    assert [i.item_id for i in xquad.items][:2] == [0, 2]
    # Freshness bonus breaks a tie between otherwise equal items.
    tie_catalog = [
        {"item_id": 0, "category": "a", "ctr_score": 0.5, "freshness": 0.1, "popularity": 1.0},
        {"item_id": 1, "category": "a", "ctr_score": 0.5, "freshness": 0.9, "popularity": 1.0},
    ]
    tie_engine = RecommendationEngine(tie_catalog)
    fresh_cfg = RecommendationExperienceConfig(
        name="fresh",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        rerank=RerankConfig(diversity_lambda=0.0, freshness_weight=1.0, suppress_repeated=False),
        k=2,
        top_k_retrieve=10,
    )
    fresh = tie_engine.recommend("u", [], as_of_ts=100.0, config=fresh_cfg)
    assert fresh.items[0].item_id == 1
    assert fresh.items[0].rerank_adjustment == pytest.approx(0.9)
    # Repetition suppression removes positively consumed items, not mere impressions.
    # An impression is an offer; hiding every impressed item would block delayed clicks.
    impression_events = [
        {
            "event_id": f"i-{i}",
            "user_id": "u",
            "item_id": i,
            "event_type": "impression",
            "event_ts": 10.0 + i,
        }
        for i in range(len(catalog))
    ]
    rep_cfg = RecommendationExperienceConfig(
        **{**base, "rerank": RerankConfig(suppress_repeated=True)}
    )
    impressed_only = engine.recommend("u", impression_events, as_of_ts=100.0, config=rep_cfg)
    no_events = engine.recommend("u", [], as_of_ts=100.0, config=rep_cfg)
    assert impressed_only.items
    assert impressed_only.fallback is False
    assert [i.item_id for i in impressed_only.items] == [i.item_id for i in no_events.items]
    consumed_events = [
        {
            "event_id": f"clk-{i}",
            "user_id": "u",
            "item_id": i,
            "event_type": "click",
            "event_ts": 11.0 + i,
        }
        for i in range(len(catalog))
    ]
    partial_events = [
        {
            "event_id": "click-0",
            "user_id": "u",
            "item_id": 0,
            "event_type": "click",
            "event_ts": 11.0,
        }
    ]
    repeated = engine.recommend("u", partial_events, as_of_ts=100.0, config=rep_cfg)
    assert 0 not in [i.item_id for i in repeated.items]
    all_consumed = engine.recommend("u", consumed_events, as_of_ts=100.0, config=rep_cfg)
    assert all_consumed.items
    assert all_consumed.fallback is True
    assert any("repetition_fallback" in item.reasons for item in all_consumed.items)
    # Sponsored items only appear in designated 0-based slots and within the cap.
    sponsor_catalog = [
        {"item_id": i, "category": f"c{i}", "popularity": 10.0 - i, "sponsored": i in {2, 3}}
        for i in range(5)
    ]
    sponsor_engine = RecommendationEngine(sponsor_catalog)
    sponsor_cfg = RecommendationExperienceConfig(
        name="sponsor",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        hard_constraints=HardConstraints(max_sponsored=1),
        rerank=RerankConfig(
            diversity_lambda=0.0,
            separate_sponsored=True,
            sponsored_positions=(1,),
            suppress_repeated=False,
        ),
        k=4,
        top_k_retrieve=10,
    )
    sponsor_result = sponsor_engine.recommend("u", [], as_of_ts=100.0, config=sponsor_cfg)
    assert sum(1 for item in sponsor_result.items if item.sponsored) <= 1
    for position, item in enumerate(sponsor_result.items):
        if item.sponsored:
            assert position in (1,)


def test_missing_objective_signals_do_not_dilute_available_weights() -> None:
    catalog = [
        {"item_id": 0, "embedding": [1.0, 0.0], "category": "a", "ctr_score": 0.0},
        {"item_id": 1, "embedding": [1.0, 0.0], "category": "a", "ctr_score": 1.0},
    ]
    engine = RecommendationEngine(catalog)
    # conversion has 70% of the configured weight but no item supplies a score.
    weights = ObjectiveWeights(
        relevance=0.30,
        ctr=0.15,
        conversion=0.70,
        purchase=0.0,
        revenue=0.0,
        engagement=0.0,
        retention=0.0,
        satisfaction=0.0,
        quality=0.0,
        uplift=0.0,
        freshness=0.0,
        popularity=0.0,
        diversity=0.0,
    )
    cfg = RecommendationExperienceConfig(
        name="available-signals",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False),
        k=2,
        top_k_retrieve=10,
    )
    result = engine.recommend(
        "u",
        [],
        as_of_ts=100.0,
        config=cfg,
        context_features={"user_embedding": [1.0, 0.0]},
    )
    assert [item.item_id for item in result.items] == [1, 0]
    top = result.items[0]
    # Available weights renormalize to relevance 2/3 and ctr 1/3.
    assert top.contributions["relevance"] == pytest.approx(2.0 / 3.0)
    assert top.contributions["ctr"] == pytest.approx(1.0 / 3.0)
    assert top.contributions["conversion"] == pytest.approx(0.0)
    assert top.score == pytest.approx(1.0)
    assert result.items[1].score == pytest.approx(2.0 / 3.0)


def test_all_unavailable_objective_weights_fall_back_to_relevance() -> None:
    catalog = [
        {"item_id": 0, "embedding": [1.0, 0.0], "category": "a"},
        {"item_id": 1, "embedding": [0.0, 1.0], "category": "a"},
    ]
    engine = RecommendationEngine(catalog)
    weights = ObjectiveWeights(
        relevance=0.0,
        ctr=0.0,
        conversion=1.0,
        purchase=0.0,
        revenue=0.0,
        engagement=0.0,
        retention=0.0,
        satisfaction=0.0,
        quality=0.0,
        uplift=0.0,
        freshness=0.0,
        popularity=0.0,
        diversity=0.0,
    )
    cfg = RecommendationExperienceConfig(
        name="all-unavailable",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False),
        k=2,
        top_k_retrieve=10,
    )
    result = engine.recommend(
        "u",
        [],
        as_of_ts=100.0,
        config=cfg,
        context_features={"user_embedding": [1.0, 0.0]},
    )
    assert [item.item_id for item in result.items] == [0, 1]
    assert result.items[0].score > result.items[1].score
    assert result.items[0].contributions["relevance"] > 0.0


def test_ndcg_from_truth_uses_full_ground_truth_ideal() -> None:
    import math

    from causal_stream.recommendation import ndcg_at_k_from_truth

    # Slate has one relevant item at rank 1, but ground truth has two relevant items.
    # The old slate-only IDCG would have returned 1.0 here; the true NDCG@3 is lower.
    expected = 1.0 / (1.0 + 1.0 / math.log2(3.0))
    assert ndcg_at_k_from_truth([1.0, 0.0, 0.0], [1.0, 1.0], k=3) == pytest.approx(expected)
    assert ndcg_at_k_from_truth([1.0, 1.0, 0.0], [1.0, 1.0], k=3) == pytest.approx(1.0)
    assert ndcg_at_k_from_truth([0.0, 0.0], [1.0, 1.0], k=2) == pytest.approx(0.0)
    # Graded ground truth is sorted for IDCG exactly as supplied for DCG.
    assert ndcg_at_k_from_truth([2.0, 1.0], [3.0, 1.0], k=2) == pytest.approx(
        (2.0 + 1.0 / math.log2(3.0)) / (3.0 + 1.0 / math.log2(3.0))
    )
    assert ndcg_at_k_from_truth([], [1.0], k=3) == 0.0


def test_custom_objective_weights_and_serialization() -> None:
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
        popularity=0.0,
        diversity=0.0,
        custom_weights=(("loyalty", 1.0),),
    )
    engine = RecommendationEngine(_catalog())
    cfg = RecommendationExperienceConfig(
        name="custom",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=20),),
        rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False),
        k=3,
        top_k_retrieve=20,
    )
    result = engine.recommend("u", [], as_of_ts=100.0, config=cfg, request_id="req-fixed")
    assert result.items[0].item_id == 5
    assert result.items[0].components["loyalty"] == pytest.approx(0.9)
    assert result.items[0].contributions["loyalty"] == pytest.approx(0.9)
    payload = result.to_dict()
    assert payload["request_id"] == "req-fixed"
    assert payload["prediction_note"] == result.prediction_note
    assert "not a measured incremental outcome" in payload["items"][0]["explanation"]
    assert payload["items"][0]["rank"] == 1
    assert isinstance(payload["source_contributions"][0]["share"], float)
    again = engine.recommend("u", [], as_of_ts=100.0, config=cfg, request_id="req-fixed")
    assert again.to_dict()["items"] == payload["items"]
    assert again.to_dict()["funnel"] == payload["funnel"]


# ---------------------------------------------------------------------------
# Offline evaluation, baselines, empty states
# ---------------------------------------------------------------------------


def test_evaluate_offline_quality_baselines_business_and_calibration() -> None:
    catalog = [
        {
            "item_id": 0,
            "embedding": [1.0, 0.0],
            "category": "books",
            "popularity": 4.0,
            "ctr_score": 0.2,
        },
        {
            "item_id": 1,
            "embedding": [1.0, 0.0],
            "category": "books",
            "popularity": 3.0,
            "ctr_score": 0.4,
        },
        {
            "item_id": 2,
            "embedding": [1.0, 0.0],
            "category": "books",
            "popularity": 2.0,
            "ctr_score": 0.6,
        },
        {
            "item_id": 3,
            "embedding": [1.0, 0.0],
            "category": "books",
            "popularity": 1.0,
            "ctr_score": 0.8,
        },
        {
            "item_id": 4,
            "embedding": [0.0, 1.0],
            "category": "toys",
            "popularity": 8.0,
            "ctr_score": 0.3,
        },
        {
            "item_id": 5,
            "embedding": [0.0, 1.0],
            "category": "toys",
            "popularity": 7.0,
            "ctr_score": 0.3,
        },
        {
            "item_id": 6,
            "embedding": [0.0, 1.0],
            "category": "toys",
            "popularity": 6.0,
            "ctr_score": 0.3,
        },
        {
            "item_id": 7,
            "embedding": [0.0, 1.0],
            "category": "toys",
            "popularity": 5.0,
            "ctr_score": 0.3,
        },
    ]
    events: list[dict[str, Any]] = []
    for user_idx in range(5):
        base = 100.0 + user_idx * 20.0
        for pos, item_id in enumerate((0, 1, 2)):
            events.append(
                {
                    "event_id": f"u{user_idx}-pos-{pos}",
                    "user_id": f"u{user_idx}",
                    "item_id": item_id,
                    "event_type": "click",
                    "event_ts": base + pos * 10.0,
                }
            )
            events.append(
                {
                    "event_id": f"u{user_idx}-imp-{pos}",
                    "user_id": f"u{user_idx}",
                    "item_id": item_id,
                    "event_type": "impression",
                    "event_ts": base + pos * 10.0,
                    "request_id": f"req-{user_idx}-{pos}",
                }
            )
        events.append(
            {
                "event_id": f"u{user_idx}-holdout",
                "user_id": f"u{user_idx}",
                "item_id": 3,
                "event_type": "click",
                "event_ts": base + 30.0,
            }
        )
    # Future event and future knowledge event must not leak into metrics.
    events.append(
        {
            "event_id": "future",
            "user_id": "u0",
            "item_id": 4,
            "event_type": "click",
            "event_ts": 500.0,
        }
    )
    events.append(
        {
            "event_id": "late-avail",
            "user_id": "u1",
            "item_id": 4,
            "event_type": "click",
            "event_ts": 150.0,
            "available_at": 400.0,
        }
    )
    engine = RecommendationEngine(catalog)
    config = build_experience_config(
        "homepage_personalization", k=4, top_k_retrieve=8, experience_id="exp_eval"
    )
    result = engine.evaluate(
        events,
        as_of_ts=200.0,
        knowledge_ts=200.0,
        k=4,
        retrieval_k=8,
        holdout_fraction=0.25,
        evidence_status="SYNTHETIC",
        attribution_window_s=10.0,
        config=config,
    )
    assert result["evidence_status"] == "SYNTHETIC"
    assert result["users_evaluated"] == 5
    assert result["users_available"] == 5
    assert result["k"] == 4
    assert result["retrieval_k"] == 8
    assert result["catalog_size"] == 8
    quality = result["quality"]
    assert quality["ndcg_at_k"] > 0.0
    assert quality["ndcg_at_k"] >= result["baselines"]["popularity"]["ndcg_at_k"]
    assert quality["precision_at_k"] > 0.0
    assert quality["recall_at_k"] > 0.0
    assert quality["map"] > 0.0
    assert quality["mrr"] > 0.0
    assert 0.0 <= quality["diversity"] <= 1.0
    assert 0.0 <= quality["novelty"] <= 1.0
    assert 0.0 <= quality["popularity_bias"] <= 1.0
    assert 0.0 <= quality["long_tail_exposure"] <= 1.0
    assert 0.0 <= quality["repetition"] <= 1.0
    assert quality["catalog_coverage"] > 0.0
    assert quality["user_coverage"] == pytest.approx(1.0)
    assert quality["auc"] is not None and 0.0 <= quality["auc"] <= 1.0
    assert quality["calibration"]["samples"] > 0
    assert quality["calibration"]["log_loss"] is not None
    assert quality["calibration"]["brier"] is not None
    assert quality["calibration"]["ece"] is not None
    retrieval = result["retrieval"]
    assert retrieval["recall_at_k"] > 0.0
    assert retrieval["precision_at_k"] > 0.0
    assert retrieval["hit_rate_at_k"] == pytest.approx(1.0)
    assert retrieval["candidate_coverage"] > 0.0
    for baseline_name in ("popularity", "cosine"):
        baseline = result["baselines"][baseline_name]
        assert set(baseline) == {
            "ndcg_at_k",
            "mrr",
            "map",
            "precision_at_k",
            "recall_at_k",
            "relevance",
        }
        assert 0.0 <= baseline["ndcg_at_k"] <= 1.0
    business = result["business"]
    assert business["observed"]["impressions"] == 15
    # Four users have holdout clicks before the cutoff: 5 * 3 + 4 = 19; future and
    # late-available events are excluded.
    assert business["observed"]["clicks"] == 19
    assert business["observed"]["purchases"] == 0
    assert business["feedback"]["events_total"] == 34
    assert "incremental" in business["note"].lower()
    assert result["assumptions"]
    assert result["limitations"]
    import json

    json.dumps(result)  # result must be JSON-serializable
    repeat = engine.evaluate(
        events,
        as_of_ts=200.0,
        knowledge_ts=200.0,
        k=4,
        retrieval_k=8,
        holdout_fraction=0.25,
        evidence_status="SYNTHETIC",
        attribution_window_s=10.0,
        config=config,
    )
    assert repeat == result
    limited = engine.evaluate(events, as_of_ts=200.0, max_users=2, config=config)
    assert limited["users_evaluated"] == 2
    assert limited["users_available"] == 5
    override = engine.evaluate(
        events,
        as_of_ts=200.0,
        k=4,
        retrieval_k=8,
        relevance={"u0": {3: 2.0, 4: 0.5}},
        config=config,
    )
    assert override["users_evaluated"] == 5
    assert override["quality"]["relevance"] >= 0.0


def test_evaluate_validation_and_empty_data() -> None:
    engine = RecommendationEngine(_catalog())
    events = _events()
    empty = engine.evaluate([], as_of_ts=100.0)
    assert empty["users_evaluated"] == 0
    assert empty["quality"]["ndcg_at_k"] == 0.0
    assert empty["quality"]["auc"] is None
    assert empty["quality"]["calibration"]["samples"] == 0
    assert empty["quality"]["calibration"]["log_loss"] is None
    assert empty["retrieval"]["recall_at_k"] == 0.0
    assert empty["baselines"]["popularity"]["ndcg_at_k"] == 0.0
    assert empty["business"]["observed"]["clicks"] == 0
    single = engine.evaluate(events, as_of_ts=120.0, max_users=1)
    assert single["users_evaluated"] == 1
    assert single["users_available"] >= 1
    with pytest.raises(ValueError, match="k must be"):
        engine.evaluate(events, k=0)
    with pytest.raises(ValueError, match="retrieval_k"):
        engine.evaluate(events, k=10, retrieval_k=5)
    with pytest.raises(ValueError, match="max_users"):
        engine.evaluate(events, max_users=0)
    with pytest.raises(ValueError, match="holdout_fraction"):
        engine.evaluate(events, holdout_fraction=1.0)
    with pytest.raises(ValueError, match="evidence_status"):
        engine.evaluate(events, evidence_status="")
    with pytest.raises(ValueError, match="relevance"):
        engine.evaluate(events, relevance=[])
    with pytest.raises(ValueError, match="relevance maps"):
        engine.evaluate(events, relevance={"u": []})
    with pytest.raises(ValueError, match="relevance"):
        engine.evaluate(events, relevance={"u": {"bad": 1}})


def test_empty_catalog_and_cold_start_anonymous_flow() -> None:
    empty_engine = RecommendationEngine([])
    result = empty_engine.recommend("u", [], as_of_ts=10.0)
    assert result.items == ()
    assert result.funnel["catalog"] == 0
    assert result.catalog_size == 0
    assert empty_engine.evaluate([], as_of_ts=10.0)["users_evaluated"] == 0
    engine = RecommendationEngine(_catalog())
    cold = engine.recommend("new-user", [], as_of_ts=100.0)
    assert cold.cold_start is True
    assert cold.fallback is True
    assert cold.items
    assert all(item.source == "cold_start" for item in cold.items)
    assert cold.items[0].item_id == 0
    assert "popularity_fallback" in cold.items[0].reasons
    trending = build_experience_config("trending_now", k=4, top_k_retrieve=20)
    anon = engine.recommend("anon-1", [], as_of_ts=100.0, config=trending, anonymous=True)
    assert anon.cold_start is True
    assert anon.items
    assert anon.personalization_mode == "global"
    no_fallback = RecommendationExperienceConfig(
        name="empty",
        candidate_sources=(CandidateSourceConfig("popularity", quota=0),),
        fallback_to_popularity=False,
        k=3,
        top_k_retrieve=10,
    )
    blank = engine.recommend("new-user", [], as_of_ts=100.0, config=no_fallback)
    assert blank.items == ()
    assert blank.funnel["slate"] == 0


def test_repetition_filter_is_user_scoped_and_homepage_template_suppresses_consumed() -> None:
    engine = RecommendationEngine(_catalog())
    events = [
        {
            "event_id": "alice-click-0",
            "user_id": "alice",
            "item_id": 0,
            "event_type": "click",
            "event_ts": 10.0,
        },
        {
            "event_id": "bob-click-1",
            "user_id": "bob",
            "item_id": 1,
            "event_type": "click",
            "event_ts": 10.0,
        },
    ]
    config = RecommendationExperienceConfig(
        name="consumed suppression",
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        rerank=RerankConfig(suppress_repeated=True, repetition_policy="suppress_consumed"),
        k=3,
        top_k_retrieve=10,
    )
    bob = engine.recommend("bob", events, as_of_ts=20.0, config=config)
    assert all(item.item_id != 1 for item in bob.items)
    assert bob.items and bob.items[0].item_id == 0
    template = build_experience_config("homepage_personalization")
    assert template.rerank.repetition_policy == "suppress_consumed"
    assert template.objective.collaborative > 0.0
    popularity = next(
        source for source in template.candidate_sources if source.source == "popularity"
    )
    assert popularity.params.get("time_aware") is True


def test_warm_profile_skips_cold_start_source_and_collaborative_boost_is_transparent() -> None:
    from causal_stream.retrieval_backends import build_retrieval_index

    catalog = [{"item_id": i, "category": "books", "popularity": float(10 - i)} for i in range(6)]
    index = build_retrieval_index(
        n_items=6,
        user_ids=np.asarray([0, 0, 0, 1, 1, 1]),
        item_ids=np.asarray([0, 2, 3, 4, 2, 5]),
        timestamps=np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        window=1,
        top_k=3,
    )
    engine = RecommendationEngine(catalog, retrieval_index=index)
    events = [
        {
            "event_id": "seed",
            "user_id": "u1",
            "item_id": 0,
            "event_type": "view",
            "event_ts": 10.0,
        }
    ]
    sources = (
        CandidateSourceConfig("two_tower", quota=10),
        CandidateSourceConfig("item_item", quota=10),
        CandidateSourceConfig("popularity", quota=10, params={"time_aware": True}),
        CandidateSourceConfig("cold_start", quota=10),
    )
    warm = RecommendationExperienceConfig(
        name="warm",
        candidate_sources=sources,
        objective=ObjectiveWeights(
            relevance=0.0, quality=0.0, freshness=0.0, popularity=0.0, collaborative=1.0
        ),
        rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False),
        k=3,
        top_k_retrieve=10,
    )
    generated = engine.generate_candidates("u1", events, as_of_ts=20.0, config=warm)
    assert "cold_start" not in generated.source_counts
    assert generated.profile.is_cold_start is False
    result = engine.recommend("u1", events, as_of_ts=20.0, config=warm)
    assert result.items
    assert result.items[0].components["collaborative"] > 0.0
    assert "collaborative" in result.items[0].contributions
    assert result.items[0].contributions["collaborative"] > 0.0
    cold = engine.recommend("new-user", [], as_of_ts=20.0, config=warm)
    assert cold.cold_start is True
    assert cold.fallback is True
    assert cold.items


def test_item_item_seed_window_validation_and_retrieval_diagnostics() -> None:
    engine = RecommendationEngine(_catalog())
    events = _events()
    for bad_window in (0, 201, True, "10", 5.5):
        bad = RecommendationExperienceConfig(
            name="bad window",
            experience_id="exp_bad_window",
            candidate_sources=(
                CandidateSourceConfig("item_item", quota=5, params={"seed_window": bad_window}),
            ),
            k=3,
            top_k_retrieve=10,
        )
        with pytest.raises(ValueError, match="seed_window"):
            engine.generate_candidates("u1", events, as_of_ts=120.0, config=bad)

    config = RecommendationExperienceConfig(
        name="diagnostics",
        experience_id="exp_diag",
        candidate_sources=(
            CandidateSourceConfig("two_tower", quota=3),
            CandidateSourceConfig("item_item", quota=5, params={"seed_window": 20}),
            CandidateSourceConfig("popularity", quota=3, params={"time_aware": True}),
        ),
        k=4,
        top_k_retrieve=20,
        rerank=RerankConfig(suppress_repeated=False),
    )
    result = engine.generate_candidates("u1", events, as_of_ts=120.0, config=config)
    assert result.source_top_scores.keys() == result.source_counts.keys()
    assert result.source_timings_ms.keys() == result.source_counts.keys()
    for source, rows in result.source_top_scores.items():
        assert len(rows) == result.source_counts[source]
        assert rows == tuple(sorted(rows, key=lambda row: (-row[1], row[0])))
        assert result.source_timings_ms[source] >= 0.0
    assert "item_item" in result.source_top_scores
    # Cold-start fallback also exposes diagnostics through the same fields.
    disabled = RecommendationExperienceConfig(
        name="fallback diag",
        experience_id="exp_fallback_diag",
        candidate_sources=(CandidateSourceConfig("two_tower", quota=0),),
        k=2,
        top_k_retrieve=5,
    )
    fallback = engine.generate_candidates("u1", events, as_of_ts=120.0, config=disabled)
    assert "cold_start" in fallback.source_top_scores
    assert fallback.source_timings_ms["cold_start"] == 0.0


def test_cold_start_anonymous_routes_to_time_aware_popularity() -> None:
    from causal_stream.retrieval_backends import RetrievalIndexArtifact

    catalog = [
        catalog_item_from_mapping({"item_id": i, "category": "c", "popularity": float(4 - i)})
        for i in range(4)
    ]
    index = RetrievalIndexArtifact(
        item_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        popularity=np.array([4.0, 3.0, 2.0, 1.0]),
        time_popularity=np.array([1.0, 2.0, 3.0, 4.0]),
        item_indptr=np.zeros(5, dtype=np.int64),
        item_indices=np.zeros(0, dtype=np.int64),
        item_data=np.zeros(0, dtype=np.float64),
        transition_indptr=np.zeros(5, dtype=np.int64),
        transition_indices=np.zeros(0, dtype=np.int64),
        transition_data=np.zeros(0, dtype=np.float64),
        version="cold-route-test",
        built_at=100.0,
    )
    config = build_experience_config(
        "homepage_personalization",
        k=3,
        top_k_retrieve=4,
        hard_constraints=HardConstraints(max_sponsored=0),
    )
    engine = RecommendationEngine(catalog, default_config=config, retrieval_index=index)
    anonymous = engine.recommend("anon", [], as_of_ts=100.0, config=config, anonymous=True)
    assert [item.item_id for item in anonymous.items] == [3, 2, 1]
    assert all("adaptive_route:time_popularity" in item.reasons for item in anonymous.items)
    warm = engine.recommend(
        "u1",
        [{"event_id": "e1", "user_id": "u1", "item_id": 0, "event_type": "view", "event_ts": 90.0}],
        as_of_ts=100.0,
        config=config,
    )
    assert warm.items
    assert all("adaptive_route:time_popularity" not in item.reasons for item in warm.items)

    # Cold-start slate comes from the full eligible index popularity list, not
    # from whatever quota the configured sources happened to emit.
    tiny_config = build_experience_config(
        "homepage_personalization",
        k=3,
        top_k_retrieve=4,
        hard_constraints=HardConstraints(max_sponsored=0),
        candidate_sources=(CandidateSourceConfig("content", quota=1),),
    )
    cold_direct = engine.recommend("anon", [], as_of_ts=100.0, config=tiny_config, anonymous=True)
    assert [item.item_id for item in cold_direct.items] == [3, 2, 1]
    assert all("adaptive_route:time_popularity" in item.reasons for item in cold_direct.items)


def test_long_tail_candidate_source_parameters_and_coverage() -> None:
    items = [
        {
            "item_id": 0,
            "embedding": [1.0, 0.0],
            "category": "seed",
            "popularity": 100.0,
            "seller": "s0",
        },
        {
            "item_id": 1,
            "embedding": [0.8, 0.6],
            "category": "tail",
            "popularity": 1.0,
            "seller": "s1",
        },
        {
            "item_id": 2,
            "embedding": [1.0, 0.1],
            "category": "tail",
            "popularity": 2.0,
            "seller": "s2",
        },
        {
            "item_id": 3,
            "embedding": [1.0, 0.0],
            "category": "tail",
            "popularity": 3.0,
            "seller": "s3",
        },
        {
            "item_id": 4,
            "embedding": [0.0, 1.0],
            "category": "head",
            "popularity": 50.0,
            "seller": "s4",
        },
    ]
    engine = RecommendationEngine(items)
    events = [
        {
            "event_id": "lt-1",
            "user_id": "u1",
            "item_id": 0,
            "event_type": "click",
            "event_ts": 100.0,
        }
    ]
    config = RecommendationExperienceConfig(
        name="long_tail_probe",
        candidate_sources=(
            CandidateSourceConfig(
                "long_tail",
                quota=10,
                params={"tail_fraction": 0.4, "exploration_weight": 0.0},
            ),
        ),
        k=3,
        top_k_retrieve=10,
        fallback_to_popularity=False,
        rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False),
    )
    result = engine.recommend("u1", events, as_of_ts=120.0, seed_item_id=0, config=config)
    assert [item.item_id for item in result.items] == [2, 1]
    assert all(item.source == "long_tail" for item in result.items)
    assert all(item.item_id not in {0, 3, 4} for item in result.items)
    funnel_stages = {row["stage"]: row["count"] for row in result.funnel if "stage" in row}
    assert funnel_stages.get("source:long_tail", funnel_stages.get("long_tail", 2)) >= 2

    # Empty/anonymous users keep the cold-start popularity route, not the tail source.
    cold = engine.recommend("brand-new", [], as_of_ts=120.0, config=config)
    assert all(item.source != "long_tail" for item in cold.items)

    for bad_params, message in (
        ({"tail_fraction": 0.0}, "tail_fraction"),
        ({"tail_fraction": 1.0}, "tail_fraction"),
        ({"exploration_weight": -0.1}, "exploration_weight"),
        ({"exploration_weight": "x"}, "numeric"),
    ):
        bad_config = RecommendationExperienceConfig(
            name="bad_tail",
            candidate_sources=(CandidateSourceConfig("long_tail", quota=5, params=bad_params),),
            k=2,
            top_k_retrieve=5,
        )
        with pytest.raises(ValueError, match=message):
            engine.generate_candidates(
                "u1", events, as_of_ts=120.0, seed_item_id=0, config=bad_config
            )


def test_long_tail_objective_weight_is_serialized_and_scored() -> None:
    weights = ObjectiveWeights(long_tail=0.5)
    payload = weights.to_dict()
    assert payload["long_tail"] == 0.5
    assert weights.normalized()["long_tail"] == pytest.approx(0.5 / sum(weights.to_dict().values()))
    only_tail = ObjectiveWeights(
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
        popularity=0.0,
        diversity=0.0,
        long_tail=1.0,
    )
    config = RecommendationExperienceConfig(
        name="tail_objective",
        objective=only_tail,
        candidate_sources=(CandidateSourceConfig("popularity", quota=10),),
        k=2,
        top_k_retrieve=10,
        fallback_to_popularity=False,
        rerank=RerankConfig(diversity_lambda=0.0, suppress_repeated=False),
    )
    engine = RecommendationEngine(_catalog())
    result = engine.recommend("u1", _events(), as_of_ts=120.0, config=config)
    assert result.items
    assert all("long_tail" in item.components for item in result.items)
    assert all("long_tail" in item.contributions for item in result.items)
    assert (
        result.items[0].components["long_tail"] >= result.items[-1].components["long_tail"]
        or len(result.items) == 1
    )


def test_item_item_seed_window_widens_profile_history_beyond_twenty() -> None:
    catalog = [
        catalog_item_from_mapping({"item_id": i, "category": "c", "popularity": 1.0})
        for i in [*range(1, 31), 54, 55]
    ]
    events: list[dict[str, Any]] = [
        {
            "event_id": f"u-{i}",
            "user_id": "u",
            "item_id": i,
            "event_type": "click",
            "event_ts": 50.0,
        }
        for i in range(1, 31)
    ]
    events.extend(
        [
            {
                "event_id": "peer-1",
                "user_id": "peer",
                "item_id": 30,
                "event_type": "click",
                "event_ts": 100.0,
            },
            {
                "event_id": "peer-2",
                "user_id": "peer",
                "item_id": 55,
                "event_type": "click",
                "event_ts": 100.1,
            },
            {
                "event_id": "peer-3",
                "user_id": "peer",
                "item_id": 54,
                "event_type": "click",
                "event_ts": 100.2,
            },
        ]
    )
    engine = RecommendationEngine(catalog)

    def _candidates(window: int):
        config = RecommendationExperienceConfig(
            name=f"w{window}",
            experience_id=f"exp_w{window}",
            candidate_sources=(
                CandidateSourceConfig("item_item", quota=10, params={"seed_window": window}),
            ),
            k=5,
            top_k_retrieve=10,
            fallback_to_popularity=False,
        )
        return engine.generate_candidates("u", events, as_of_ts=120.0, config=config)

    w20 = _candidates(20)
    w50 = _candidates(50)
    # Input history count must differ: w20 is capped at 20, w50 receives all 30 items.
    assert len(w20.profile.recent_items) == 20
    assert len(w50.profile.recent_items) == 30
    assert 30 not in w20.profile.recent_items
    assert 30 in w50.profile.recent_items
    # The 30th recent item is a co-occurrence seed only when the window is 50.
    assert 55 not in {candidate.item_id for candidate in w20.candidates}
    assert 55 in {candidate.item_id for candidate in w50.candidates}


def test_mmr_diversity_reranking_preserves_hard_constraints() -> None:
    catalog = [
        {
            "item_id": 0,
            "embedding": [1.0, 0.0, 0.0],
            "category": "a",
            "tags": ["x"],
            "popularity": 5.0,
            "ctr_score": 0.9,
            "sponsored": True,
        },
        {
            "item_id": 1,
            "embedding": [0.99, 0.01, 0.0],
            "category": "a",
            "tags": ["x"],
            "popularity": 4.0,
            "ctr_score": 1.0,
        },
        {
            "item_id": 2,
            "embedding": [0.0, 1.0, 0.0],
            "category": "b",
            "tags": ["y"],
            "popularity": 3.0,
            "ctr_score": 0.8,
        },
        {
            "item_id": 3,
            "embedding": [0.0, 0.0, 1.0],
            "category": "c",
            "tags": ["z"],
            "popularity": 2.0,
            "ctr_score": 0.8,
        },
    ]
    weights = ObjectiveWeights(
        relevance=0.0,
        ctr=1.0,
        conversion=0.0,
        purchase=0.0,
        revenue=0.0,
        engagement=0.0,
        retention=0.0,
        satisfaction=0.0,
        quality=0.0,
        uplift=0.0,
        freshness=0.0,
        popularity=0.0,
        diversity=0.0,
    )
    engine = RecommendationEngine(catalog)
    config = RecommendationExperienceConfig(
        name="mmr-hard-constraints",
        objective=weights,
        candidate_sources=(CandidateSourceConfig("popularity", quota=20),),
        hard_constraints=HardConstraints(
            exclude_item_ids=(1,),
            blocked_categories=("c",),
            max_sponsored=0,
        ),
        rerank=RerankConfig(diversity_mode="mmr", diversity_lambda=0.9, suppress_repeated=False),
        k=3,
        top_k_retrieve=20,
    )
    result = engine.recommend("u", [], as_of_ts=100.0, config=config)
    returned = [item.item_id for item in result.items]
    assert returned
    assert 1 not in returned  # excluded item id
    assert 0 not in returned  # sponsored item blocked by max_sponsored=0
    assert all("c" not in item.categories for item in result.items)  # blocked category
    assert all(item.item_id in {0, 2, 3} for item in result.items)
