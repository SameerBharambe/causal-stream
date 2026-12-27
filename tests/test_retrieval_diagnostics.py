"""Tests for source-level retrieval diagnostics."""

from __future__ import annotations

import pytest

from causal_stream.retrieval_diagnostics import (
    RetrievalUserDiagnostic,
    bootstrap_mean_ci,
    evaluate_retrieval_sources,
    normalized_score_fusion,
    recall_at_k,
)


def _records() -> list[RetrievalUserDiagnostic]:
    return [
        RetrievalUserDiagnostic(
            user_id="u1",
            history_len=1,
            relevant=frozenset({10, 11}),
            sources={
                "item_item": [10, 20, 21],
                "popularity": [11, 20, 22],
                "empty": [],
            },
            timings_ms={"item_item": 1.0, "popularity": 2.0},
        ),
        RetrievalUserDiagnostic(
            user_id="u2",
            history_len=10,
            relevant=frozenset({30}),
            sources={
                "item_item": [30, 31],
                "popularity": [40, 41],
                "empty": [],
            },
            is_cold_start=False,
            timings_ms={"item_item": 3.0, "popularity": 4.0},
        ),
        RetrievalUserDiagnostic(
            user_id="u3",
            history_len=0,
            relevant=frozenset({50}),
            sources={"item_item": [50], "popularity": [50], "empty": []},
            is_cold_start=True,
        ),
    ]


def test_recall_at_k_and_bootstrap() -> None:
    assert recall_at_k([1, 2, 3], frozenset({2, 9}), 1) == 0.0
    assert recall_at_k([1, 2, 3], frozenset({2, 9}), 2) == pytest.approx(0.5)
    assert recall_at_k([1], frozenset(), 1) == 0.0
    with pytest.raises(ValueError, match="k"):
        recall_at_k([1], frozenset({1}), 0)
    ci = bootstrap_mean_ci([0.0, 1.0, 1.0, 0.0, 1.0], n_resamples=100, seed=4)
    assert 0.0 <= ci["low"] <= ci["mean"] <= ci["high"] <= 1.0
    assert ci["mean"] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_mean_ci([])
    with pytest.raises(ValueError, match="finite"):
        bootstrap_mean_ci([float("nan")])
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_mean_ci([1.0], n_resamples=1)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_mean_ci([1.0], confidence=1.0)


def test_normalized_score_fusion() -> None:
    fused = normalized_score_fusion(
        {
            "a": [(1, 10.0), (2, 5.0), (1, 9.0), (3, float("nan"))],
            "b": [(2, 1.0), (4, 3.0)],
            "zero": [(1, 1.0)],
        },
        weights={"b": 2.0, "zero": 0.0},
        exclude={4},
    )
    assert [item for item, _ in fused] == [2, 1]
    assert fused[0][1] == pytest.approx(0.0 + 2.0)
    assert fused[1][1] == pytest.approx(1.0)
    limited = normalized_score_fusion({"a": [(1, 1.0), (2, 0.5)]}, quota=1)
    assert [item for item, _ in limited] == [1]
    with pytest.raises(ValueError, match="quota"):
        normalized_score_fusion({"a": [(1, 1.0)]}, quota=0)
    with pytest.raises(ValueError, match="weight"):
        normalized_score_fusion({"a": [(1, 1.0)]}, weights={"a": -1.0})


def test_evaluate_retrieval_sources_reports_cohorts_overlap_and_timings() -> None:
    popularity = [0.0] * 60
    for item, value in {10: 10.0, 11: 8.0, 20: 5.0, 30: 4.0, 40: 2.0, 50: 1.0}.items():
        popularity[item] = value
    categories = ["a" if index % 2 == 0 else "b" for index in range(60)]
    report = evaluate_retrieval_sources(
        _records(),
        k_values=(1, 2, 500),
        catalog_size=60,
        item_popularity=popularity,
        item_categories=categories,
    )
    assert report["users"] == 3
    assert report["k_values"] == [1, 2, 500]
    item_item = report["sources"]["item_item"]
    # item_item recall: u1 sees 10 (half), u2 sees 30 (all), u3 sees 50 (all).
    assert item_item["recall"]["500"] == pytest.approx(3.0 / 4.0)
    assert item_item["recall"]["1"] == pytest.approx(3.0 / 4.0)
    assert item_item["users_with_any_hit"] == 3
    assert item_item["novelty"] > 0.0
    assert item_item["category_diversity"] > 0.0
    assert item_item["by_activity_cohort"]["cold"]["500"] == 1.0
    assert "light" in item_item["by_activity_cohort"]
    assert item_item["by_popularity_cohort"]["3"]["500"] >= 0.0
    assert report["sources"]["empty"]["duplication_rate"] == 0.0
    assert report["sources"]["empty"]["mean_pool_size"] == 0.0
    assert report["source_overlap"]["item_item|popularity"]["jaccard_at_k"] > 0.0
    assert report["source_contribution_at_50"]["item_item"]["relevant_hits_at_50"] == 3
    assert report["source_contribution_at_50"]["item_item"]["exclusive_relevant_hits_at_50"] == 2
    assert report["source_contribution_at_50"]["item_item"]["exclusive_hit_share_at_50"] > 0.0
    assert report["source_timings"]["item_item"]["mean_ms"] == pytest.approx(2.0)
    assert set(report["bootstrap_seeds"]) == {7, 13, 42, 101, 2026}
    assert len(report["confidence_intervals"]["item_item"]["500"]) == 5
    # Confidence intervals use the same micro-averaged ratio as the headline recall.
    ci = report["confidence_intervals"]["item_item"]["500"]["seed_7"]
    assert 0.0 <= ci["low"] <= ci["high"] <= 1.0
    assert ci["mean"] == pytest.approx(item_item["recall"]["500"], abs=0.1)
    # Cohort metrics are macro conditional means over users with cohort truth.
    assert item_item["by_activity_cohort"]["cold"]["500"] == pytest.approx(1.0)


def test_evaluate_retrieval_sources_validates_inputs() -> None:
    with pytest.raises(ValueError, match="at least one user"):
        evaluate_retrieval_sources([], catalog_size=2)
    with pytest.raises(ValueError, match="k_values"):
        evaluate_retrieval_sources(_records(), k_values=(0,), catalog_size=2)
    with pytest.raises(ValueError, match="catalog_size"):
        evaluate_retrieval_sources(_records(), catalog_size=0)
    with pytest.raises(ValueError, match="at least one retrieval source"):
        evaluate_retrieval_sources(
            [RetrievalUserDiagnostic("u", 1, frozenset({0}), {})], catalog_size=1
        )
    with pytest.raises(ValueError, match="item_categories"):
        evaluate_retrieval_sources(_records(), catalog_size=60, item_categories=["a"])
    with pytest.raises(ValueError, match="item_popularity"):
        evaluate_retrieval_sources(_records(), catalog_size=60, item_popularity=[1.0])
    no_pop = evaluate_retrieval_sources(_records(), catalog_size=60)
    assert no_pop["sources"]["item_item"]["novelty"] == 0.0
    assert no_pop["sources"]["item_item"]["by_popularity_cohort"] == {}
    all_zero_pop = evaluate_retrieval_sources(
        _records(), catalog_size=60, item_popularity=[0.0] * 60
    )
    assert all_zero_pop["sources"]["item_item"]["novelty"] == 0.0
