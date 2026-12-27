"""Tests for the versioned ranking contract and ranking models."""

from __future__ import annotations

import numpy as np
import pytest

from causal_stream.ranking import (
    RANKING_FEATURE_NAMES,
    LightGBMRanker,
    LogisticRanker,
    Ranker,
    RankingCandidate,
    RankingFeatureSpec,
    build_ranking_features,
    evaluate_ranker,
)


def _features() -> np.ndarray:
    candidates = [
        RankingCandidate(0, {"item_item": 0.1, "pop": 1.0}),
        RankingCandidate(1, {"item_item": 0.9, "transition": 0.5, "two_tower": 0.8}),
    ]
    return build_ranking_features(
        candidates,
        item_popularity=[10.0, 2.0],
        item_time_popularity=[5.0, 1.0],
        item_degrees=[3, 9],
        history_len=4,
    )


def test_feature_builder_schema_values_and_validation() -> None:
    features = _features()
    assert features.shape == (2, len(RANKING_FEATURE_NAMES))
    assert features[0, 0] == pytest.approx(np.log1p(10.0))
    assert features[0, 6] == 1.0
    assert features[0, 7] == 0.0
    assert features[1, 6] == 1.0 and features[1, 7] == 1.0 and features[1, 8] == 1.0
    assert features[0, 10] == 2.0 and features[1, 10] == 3.0
    empty = build_ranking_features(
        [],
        item_popularity=[1.0],
        item_time_popularity=[1.0],
        item_degrees=[0],
        history_len=0,
    )
    assert empty.shape == (0, len(RANKING_FEATURE_NAMES))
    spec = RankingFeatureSpec()
    assert spec.to_dict()["feature_names"] == list(RANKING_FEATURE_NAMES)
    with pytest.raises(ValueError, match="unsupported"):
        build_ranking_features(
            [RankingCandidate(0)],
            item_popularity=[1.0],
            item_time_popularity=[1.0],
            item_degrees=[0],
            history_len=1,
            spec=RankingFeatureSpec(name="other"),
        )
    with pytest.raises(ValueError, match="catalog size"):
        build_ranking_features(
            [RankingCandidate(0)],
            item_popularity=[1.0],
            item_time_popularity=[1.0, 2.0],
            item_degrees=[0],
            history_len=1,
        )
    with pytest.raises(ValueError, match="non-negative"):
        build_ranking_features(
            [RankingCandidate(0)],
            item_popularity=[-1.0],
            item_time_popularity=[1.0],
            item_degrees=[0],
            history_len=1,
        )
    with pytest.raises(ValueError, match="item_id"):
        build_ranking_features(
            [RankingCandidate(2)],
            item_popularity=[1.0, 1.0],
            item_time_popularity=[1.0, 1.0],
            item_degrees=[0, 0],
            history_len=1,
        )
    with pytest.raises(ValueError, match="finite"):
        build_ranking_features(
            [RankingCandidate(0, {"item_item": float("nan")})],
            item_popularity=[1.0],
            item_time_popularity=[1.0],
            item_degrees=[0],
            history_len=1,
        )
    with pytest.raises(ValueError, match="history_len"):
        build_ranking_features(
            [RankingCandidate(0)],
            item_popularity=[1.0],
            item_time_popularity=[1.0],
            item_degrees=[0],
            history_len=-1,
        )


def test_logistic_ranker_fit_serialization_and_metrics() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, len(RANKING_FEATURE_NAMES)))
    signal = 1.8 * x[:, 2] - 0.7 * x[:, 0]
    labels = (rng.random(300) < 1.0 / (1.0 + np.exp(-signal))).astype(float)
    ranker = LogisticRanker.fit(x, labels, l2=0.5)
    assert isinstance(ranker, Ranker)
    assert ranker.name == "logistic" and ranker.version == "logistic-ranker-v1"
    scores = ranker.score(x)
    assert scores.shape == (300,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    positive_mean = scores[labels == 1].mean()
    negative_mean = scores[labels == 0].mean()
    assert positive_mean > negative_mean
    restored = LogisticRanker.from_dict(ranker.to_dict())
    assert np.allclose(restored.score(x), scores)
    metrics = evaluate_ranker(
        ranker,
        [x[:5]],
        [[0, 1, 2, 3, 4]],
        [{2: 1.0}],
        k=3,
    )
    assert 0.0 <= metrics["ndcg@3"] <= 1.0
    assert metrics["hit_rate@3"] in {0.0, 1.0}
    assert metrics["mrr@3"] > 0.0

    ideal = LogisticRanker.fit(
        np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        [1.0, 0.0],
        feature_names=RANKING_FEATURE_NAMES[:2],
    )
    perfect = evaluate_ranker(
        ideal,
        [np.asarray([[1.0, 0.0], [0.0, 1.0]])],
        [[7, 8]],
        [{7: 1.0}],
        k=2,
    )
    assert perfect["ndcg@2"] == pytest.approx(1.0)
    assert perfect["mrr@2"] == pytest.approx(1.0)
    assert perfect["recall@2"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="labels"):
        LogisticRanker.fit(x[:2], [0.0], feature_names=RANKING_FEATURE_NAMES)
    with pytest.raises(ValueError, match="finite"):
        LogisticRanker.fit(np.asarray([[np.nan] * len(RANKING_FEATURE_NAMES)]), [1.0])
    with pytest.raises(ValueError, match="kind"):
        LogisticRanker.from_dict({"kind": "other"})
    with pytest.raises(ValueError, match="feature"):
        LogisticRanker.from_dict({"kind": "logistic", "feature_version": "old"})
    with pytest.raises(ValueError, match="weights"):
        LogisticRanker.from_dict(
            {
                "kind": "logistic",
                "feature_version": ranker.to_dict()["feature_version"],
                "feature_names": list(RANKING_FEATURE_NAMES),
                "weights": [1.0],
                "means": list(ranker.means),
                "scales": list(ranker.scales),
                "bias": 0.0,
            }
        )


def test_lightgbm_ranker_fit_roundtrip_and_errors() -> None:
    lightgbm = pytest.importorskip("lightgbm")
    assert lightgbm is not None
    rng = np.random.default_rng(11)
    groups = 20
    rows_per_group = 6
    n_rows = groups * rows_per_group
    x = rng.normal(size=(n_rows, len(RANKING_FEATURE_NAMES)))
    labels = np.zeros(n_rows, dtype=np.float64)
    for group in range(groups):
        base = group * rows_per_group
        labels[base + (group % rows_per_group)] = 1.0
        x[base : base + rows_per_group, 2] += np.linspace(0.0, 1.0, rows_per_group)
    group_sizes = np.full(groups, rows_per_group, dtype=np.int64)
    ranker = LightGBMRanker.fit(
        x,
        labels,
        group_sizes,
        n_estimators=15,
        num_leaves=7,
        seed=3,
    )
    assert isinstance(ranker, Ranker)
    assert ranker.name == "lightgbm_lambdarank"
    scores = ranker.score(x[:rows_per_group])
    assert scores.shape == (rows_per_group,)
    assert np.all(np.isfinite(scores))
    restored = LightGBMRanker.from_dict(ranker.to_dict())
    assert np.allclose(restored.score(x[:rows_per_group]), scores)
    assert ranker.score(np.zeros((0, len(RANKING_FEATURE_NAMES)))).shape == (0,)
    metrics = evaluate_ranker(
        ranker,
        [x[:rows_per_group]],
        [list(range(rows_per_group))],
        [{int(np.argmax(labels[:rows_per_group])): 1.0}],
        k=3,
    )
    assert 0.0 <= metrics["ndcg@3"] <= 1.0
    with pytest.raises(ValueError, match="group_sizes"):
        LightGBMRanker.fit(x[:2], labels[:2], [1], n_estimators=2)
    with pytest.raises(ValueError, match="labels"):
        LightGBMRanker.fit(x[:2], [-1.0, 1.0], [2], n_estimators=2)
    with pytest.raises(ValueError, match="kind"):
        LightGBMRanker.from_dict({"kind": "logistic"})
    with pytest.raises(ValueError, match="model_str"):
        LightGBMRanker.from_dict(
            {
                "kind": "lightgbm_lambdarank",
                "feature_version": ranker.to_dict()["feature_version"],
                "feature_names": list(RANKING_FEATURE_NAMES),
                "model_str": "",
            }
        )


def test_evaluate_ranker_rejects_bad_groups() -> None:
    model = LogisticRanker.fit(
        np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        [1.0, 0.0],
        feature_names=RANKING_FEATURE_NAMES[:2],
    )
    with pytest.raises(ValueError, match="aligned"):
        evaluate_ranker(model, [np.zeros((1, 2))], [], [{}])
    with pytest.raises(ValueError, match="at least one"):
        evaluate_ranker(model, [], [], [])
    with pytest.raises(ValueError, match="unique"):
        evaluate_ranker(
            model,
            [np.zeros((2, 2))],
            [[1, 1]],
            [{1: 1.0}],
        )


def test_xgboost_ranker_hist_fit_serialization_and_validation() -> None:
    pytest.importorskip("xgboost")
    from causal_stream.ranking import XGBRanker

    rng = np.random.default_rng(7)
    features = rng.normal(size=(60, len(RANKING_FEATURE_NAMES)))
    labels = np.zeros(60, dtype=np.float64)
    labels[::6] = 1.0
    groups = [15, 15, 15, 15]
    ranker = XGBRanker.fit(
        features,
        labels,
        groups,
        n_estimators=12,
        max_depth=2,
        min_child_weight=2.0,
        reg_lambda=1.5,
        seed=11,
    )
    assert ranker.params["tree_method"] == "hist"
    assert ranker.params["objective"] == "rank:ndcg"
    scores = ranker.score(features)
    assert scores.shape == (60,)
    assert np.all(np.isfinite(scores))
    assert ranker.score(np.zeros((0, features.shape[1]))).shape == (0,)

    restored = XGBRanker.from_dict(ranker.to_dict())
    assert restored.feature_names == RANKING_FEATURE_NAMES
    assert np.allclose(restored.score(features), scores)
    again = XGBRanker.fit(
        features,
        labels,
        groups,
        n_estimators=12,
        max_depth=2,
        min_child_weight=2.0,
        reg_lambda=1.5,
        seed=11,
    )
    assert np.allclose(again.score(features), scores)

    with pytest.raises(ValueError, match="tree_method='hist'"):
        XGBRanker.fit(features, labels, groups, n_estimators=2, tree_method="exact")
    with pytest.raises(ValueError, match="group_sizes"):
        XGBRanker.fit(features, labels, [10, 10], n_estimators=2)
    with pytest.raises(ValueError, match="labels"):
        XGBRanker.fit(features, -labels, groups, n_estimators=2)
    tampered = ranker.to_dict()
    tampered["feature_version"] = "causalstream.ranking_features.v0"
    with pytest.raises(ValueError, match="feature version"):
        XGBRanker.from_dict(tampered)
    tampered = ranker.to_dict()
    tampered["feature_names"] = list(RANKING_FEATURE_NAMES[:-1])
    with pytest.raises(ValueError, match="feature names"):
        XGBRanker.from_dict(tampered)


def test_boost_rankers_roundtrip_extended_feature_schema() -> None:
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    from causal_stream.ranking import XGBRanker

    names = RANKING_FEATURE_NAMES + ("als_model_score", "two_tower_cosine")
    rng = np.random.default_rng(13)
    features = rng.normal(size=(60, len(names)))
    labels = np.zeros(60, dtype=np.float64)
    labels[::6] = 1.0
    groups = [15, 15, 15, 15]
    lgb = LightGBMRanker.fit(
        features,
        labels,
        groups,
        feature_names=names,
        n_estimators=10,
        num_leaves=7,
        seed=3,
    )
    lgb_payload = lgb.to_dict()
    assert lgb_payload["feature_version"] == "custom-feature-schema"
    assert lgb_payload["feature_names"] == list(names)
    lgb_restored = LightGBMRanker.from_dict(lgb_payload)
    assert lgb_restored.feature_names == names
    assert np.allclose(lgb_restored.score(features), lgb.score(features))
    xgb = XGBRanker.fit(
        features,
        labels,
        groups,
        feature_names=names,
        n_estimators=10,
        max_depth=2,
        seed=3,
    )
    xgb_payload = xgb.to_dict()
    assert xgb_payload["feature_version"] == "custom-feature-schema"
    assert xgb_payload["feature_names"] == list(names)
    xgb_restored = XGBRanker.from_dict(xgb_payload)
    assert xgb_restored.feature_names == names
    assert np.allclose(xgb_restored.score(features), xgb.score(features))
    # Unknown feature-schema versions are still rejected.
    with pytest.raises(ValueError, match="feature version"):
        LightGBMRanker.from_dict(
            {**lgb_payload, "feature_version": "causalstream.ranking_features.v0"}
        )
