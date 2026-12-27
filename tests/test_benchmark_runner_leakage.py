"""Standalone temporal-leakage tests for the competitive-uplift runner (audit L2).

The runner receives pre-cutoff histories, builds per-user prefix training
arrays, fits sequential transitions only from those arrays, and builds stage-2
features only from the prefix indices/channel lists. These tests assert those
boundaries directly so a future change cannot silently let post-boundary or
validation events into features, transitions or labels.
"""

from __future__ import annotations

import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

import run_competitive_uplift as runner  # noqa: E402


def test_compact_arrays_prefix_excludes_boundary_and_later_events() -> None:
    items = np.arange(10, dtype=np.int64)
    times = np.arange(1.0, 11.0, dtype=np.float64)
    histories = {0: (items, times), 1: (items + 100, times + 0.5)}
    cohort = np.array([0, 1], dtype=np.int64)
    comp = runner._compact_arrays(
        histories,
        cohort,
        200,
        cap=200,
        cutoff_ref=20.0,
        half_life_s=86400.0,
        prefix_fraction=0.8,
    )
    # k = int(0.8 * 10) = 8: items 0..7 (ts 1..8) are prefix; ts[8] = 9 is the boundary.
    assert comp["prefix_meta"][0] == (8, 9.0)
    assert comp["prefix_meta"][1] == (8, 9.5)
    prefix_items = set(comp["pi"].tolist())
    assert prefix_items == set(range(8)) | {100 + i for i in range(8)}
    assert 8 not in prefix_items and 9 not in prefix_items
    assert float(comp["pt"].max()) < 9.0
    # Every user row in the compact arrays ends before that user's own boundary.
    for user_pos in (0, 1):
        user_ts = comp["pt"][comp["pu"] == user_pos]
        assert float(user_ts.max()) < float(comp["prefix_meta"][user_pos][1])

    # Without a prefix cut the whole (already pre-cutoff) training band is used.
    full = runner._compact_arrays(
        histories,
        cohort,
        200,
        cap=200,
        cutoff_ref=20.0,
        half_life_s=86400.0,
    )
    assert float(full["pt"].max()) == 10.5
    assert len(full["pi"]) == 20


def test_prefix_transition_matrix_ignores_post_boundary_events() -> None:
    # Items 0..4 are the 50% prefix; repeated 8/9 events sit after the boundary.
    items = np.array([0, 1, 2, 3, 4, 8, 9, 8, 9, 8], dtype=np.int64)
    times = np.arange(1.0, 11.0, dtype=np.float64)
    histories = {7: (items, times)}
    cohort = np.array([7], dtype=np.int64)
    comp = runner._compact_arrays(
        histories,
        cohort,
        20,
        cap=200,
        cutoff_ref=20.0,
        half_life_s=86400.0,
        prefix_fraction=0.5,
    )
    assert comp["prefix_meta"][7] == (5, 6.0)
    assert comp["active_ids"].tolist() == [0, 1, 2, 3, 4]
    assert float(comp["pt"].max()) == 5.0
    transition = runner._fit_asymknn_transition(comp, cutoff_ref=20.0, half_life_s=86400.0)
    assert transition.shape == (5, 5)
    # The matrix contains only prefix items; post-boundary ids 8/9 never appear.
    assert set(comp["active_ids"].tolist()).isdisjoint({8, 9})
    assert set(transition.nonzero()[0].tolist()).issubset({0, 1, 2, 3, 4})
    assert set(transition.nonzero()[1].tolist()).issubset({0, 1, 2, 3, 4})
    # Consecutive prefix transitions exist in the directed direction (0 -> 1).
    assert transition[0, 1] > 0.0
    # Post-prefix-only items would create edges if leaked; a leaked fit has shape 7.
    leaked = runner._compact_arrays(
        histories,
        cohort,
        20,
        cap=200,
        cutoff_ref=20.0,
        half_life_s=86400.0,
    )
    assert leaked["active_ids"].tolist() == [0, 1, 2, 3, 4, 8, 9]
    assert runner._fit_asymknn_transition(leaked, cutoff_ref=20.0, half_life_s=86400.0).shape == (
        7,
        7,
    )


def test_stage2_training_split_separates_prefix_fit_and_label_windows() -> None:
    items = np.arange(10, dtype=np.int64)
    times = np.arange(1.0, 11.0, dtype=np.float64)
    split = runner._stage2_training_split(items, times, prefix_fraction=0.8)
    assert split is not None
    prefix_items, prefix_ts, post_items, post_ts = split
    assert prefix_items.tolist() == list(range(8))
    assert prefix_ts.tolist() == [float(value) for value in range(1, 9)]
    assert post_items.tolist() == [8, 9]
    assert post_ts.tolist() == [9.0, 10.0]
    assert float(prefix_ts.max()) < float(post_ts.min())
    # Disjoint: the label window starts exactly at the boundary and never overlaps.
    assert set(prefix_items.tolist()).isdisjoint(post_items.tolist())
    # Too-short histories cannot form a prefix/label split.
    assert runner._stage2_training_split(items[:2], times[:2], prefix_fraction=0.8) is None


def test_stage2_feature_matrix_uses_only_prefix_channels_and_history() -> None:
    signature = inspect.signature(runner._feature_matrix)
    assert "truth" not in signature.parameters
    assert "truths" not in signature.parameters
    assert "labels" not in signature.parameters
    bundle = SimpleNamespace(
        remap=np.arange(7, dtype=np.int64),
        counts=np.ones(7, dtype=np.float64),
        degree=np.ones(7, dtype=np.float64),
        time_pop=np.ones(7, dtype=np.float64),
        half_life_s=86400.0,
    )
    history_items = np.array([0, 1, 2], dtype=np.int64)
    history_ts = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    cutoff = 40.0
    channels = {
        "itemknn_w50": [(3, 0.9), (4, 0.5)],
        "sequential_asymknn": [(4, 0.8), (5, 0.1)],
    }
    pool = [3, 4, 5, 6]
    matrix = runner._feature_matrix(bundle, 0, history_items, history_ts, cutoff, channels, pool)
    assert matrix.shape == (4, len(runner.FEATURE_NAMES))
    assert np.isfinite(matrix).all()
    col = {name: idx for idx, name in enumerate(runner.FEATURE_NAMES)}
    # Recency and user activity come from the supplied prefix history only.
    assert matrix[0, col["user_activity"]] == math.log1p(3)
    assert matrix[0, col["recency"]] == math.exp(-math.log(2.0) * (cutoff - 30.0) / 86400.0)
    # Item 5 is only in the sequential channel (rank 2); item 6 is in no channel.
    assert matrix[2, col["channel_hit_count"]] == 1.0
    assert matrix[2, col["min_rank"]] == 2.0
    assert matrix[2, col["rrf_score"]] == 1.0 / (runner.RRF_KAPPA + 2)
    assert matrix[2, col["recip_sequential"]] == 1.0 / (runner.RRF_KAPPA + 2)
    assert matrix[2, col["recip_itemknn_w50"]] == 0.0
    assert matrix[3, col["channel_hit_count"]] == 0.0
    assert matrix[3, col["min_rank"]] == float(runner.MAX_EVAL_K + 1)
    # RRF/reciprocal-rank features are derived from channel positions, not truth.
    assert matrix[0, col["rrf_score"]] == 1.0 / (runner.RRF_KAPPA + 1)
    assert matrix[0, col["recip_itemknn_w50"]] == 1.0 / (runner.RRF_KAPPA + 1)
    assert matrix[3, col["recip_itemknn_w50"]] == 0.0


def test_item_first_seen_reads_only_pre_cutoff_events() -> None:
    items = np.array([0, 1, 2, 0, 3, 1, 2], dtype=np.int64)
    timestamps = np.array([5.0, 6.0, 10.0, 4.0, 7.0, 12.0, 9.0], dtype=np.float64)
    first_seen = runner._item_first_seen(items, timestamps, cutoff=10.0, n_items=4)
    assert first_seen[0] == 4.0
    assert first_seen[1] == 6.0  # later post-cutoff event at 12.0 is ignored
    assert first_seen[2] == 9.0  # event exactly at the cutoff (10.0) is ignored
    assert first_seen[3] == 7.0
    # An item with only post-cutoff events gets NaN (no leak).
    only_future = runner._item_first_seen(
        np.array([0, 1]), np.array([10.0, 11.0]), cutoff=10.0, n_items=2
    )
    assert np.isnan(only_future).all()


def test_example_age_is_zero_at_serving_and_uses_training_lookup() -> None:
    first_seen = np.array([0.0, 86400.0, np.nan, 10 * 86400.0], dtype=np.float64)
    pool = [0, 1, 2, 3]
    serving = runner._example_age_feature(first_seen, pool, None)
    assert serving.shape == (4, 1)
    assert serving.tolist() == [[0.0], [0.0], [0.0], [0.0]]
    training = runner._example_age_feature(first_seen, pool, 5 * 86400.0)
    # Known pre-cutoff items use (example_ts - first_seen) in days; an unseen item
    # and an item first seen after the example time are clamped to 0.
    assert training[:, 0].tolist() == [5.0, 4.0, 0.0, 0.0]


def test_rank_metrics_reports_five_rival_comparable_metrics() -> None:
    ranked = [5, 1, 2, 9, 3, 4, 6, 10, 8, 11]
    truth = {1, 7}
    result = runner._rank_metrics(ranked, truth)
    assert set(result) == {"ndcg@10", "hr@10", "mrr@10", "precision@10", "recall@10"}
    assert result["hr@10"] == 1.0
    assert result["mrr@10"] == pytest.approx(0.5)  # item 1 sits at rank 2
    assert result["precision@10"] == pytest.approx(0.1)  # 1 hit in 10 slots
    assert result["recall@10"] == pytest.approx(0.5)  # 1 of 2 truth items
    expected_ndcg = (1.0 / math.log2(3.0)) / (1.0 + 1.0 / math.log2(3.0))
    assert result["ndcg@10"] == pytest.approx(expected_ndcg)
    miss = runner._rank_metrics(list(range(20, 30)), truth)
    assert miss["hr@10"] == 0.0
    assert miss["mrr@10"] == 0.0
    assert miss["precision@10"] == 0.0
    assert miss["recall@10"] == 0.0
    assert miss["ndcg@10"] == 0.0


def test_example_age_schema_matches_train_and_serving_ranker_inputs() -> None:
    assert len(runner.EXAMPLE_AGE_FEATURE_NAMES) == len(runner.FEATURE_NAMES) + 1
    assert runner.EXAMPLE_AGE_FEATURE_NAMES[-1] == runner.EXAMPLE_AGE_FEATURE
    base = np.ones((4, len(runner.FEATURE_NAMES)), dtype=np.float64)
    first_seen = np.array([0.0, 0.0, np.nan, 0.0], dtype=np.float64)
    pool = [0, 1, 2, 3]
    train_age = runner._example_age_feature(first_seen, pool, 5 * 86400.0)
    train_matrix = np.hstack((base, train_age))
    assert train_matrix.shape == (4, len(runner.FEATURE_NAMES) + 1)
    model = runner.LogisticRanker.fit(
        train_matrix,
        np.array([1.0, 0.0, 0.0, 0.0]),
        feature_names=runner.EXAMPLE_AGE_FEATURE_NAMES,
        l2=1.0,
    )
    serve_age = runner._example_age_feature(first_seen, pool, None)
    assert np.all(serve_age == 0.0)
    serve_matrix = np.hstack((base, serve_age))
    assert serve_matrix.shape == train_matrix.shape
    scores = model.score(serve_matrix)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()


def test_load_dataset_rejects_first_seen_at_or_after_cutoff(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "kuairec.npz",
        cohort=np.array([0], dtype=np.int64),
        hist_items=np.array([0], dtype=np.int64),
        hist_ts=np.array([1.0], dtype=np.float64),
        hist_off=np.array([0, 1], dtype=np.int64),
        truth_items=np.array([1], dtype=np.int64),
        truth_off=np.array([0, 1], dtype=np.int64),
        cutoffs=np.array([10.0], dtype=np.float64),
        item_first_seen_ts=np.array([5.0, 10.0], dtype=np.float64),
    )
    (tmp_path / "kuairec_meta.json").write_text(
        json.dumps({"n_items": 2, "n_users": 1, "content_path": "unused.npz"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="strictly before the training cutoff"):
        runner.load_dataset("kuairec", tmp_path)


def test_recency_affinity_excludes_boundary_and_future_events() -> None:
    content = np.eye(6, dtype=np.float64)
    as_of = 1000.0
    half_life = 100.0
    # Item 0 at as_of - half_life (weight 0.5); item 1 exactly at as_of (excluded);
    # item 2 after as_of (excluded).
    history_items = np.array([0, 1, 2], dtype=np.int64)
    history_ts = np.array([as_of - half_life, as_of, as_of + 50.0], dtype=np.float64)
    affinity = runner._recency_decay_affinity(
        content, history_items, history_ts, as_of, half_life, [0, 1, 2]
    )
    assert affinity.shape == (3, 1)
    assert affinity[:, 0].tolist() == pytest.approx([1.0, 0.0, 0.0])
    # Two equal-weight items give an L2-normalized averaged profile.
    equal = runner._recency_decay_affinity(
        content,
        np.array([0, 1], dtype=np.int64),
        np.array([as_of - half_life, as_of - half_life], dtype=np.float64),
        as_of,
        half_life,
        [0, 1, 2],
    )
    assert equal[:, 0].tolist() == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2), 0.0])
    # No valid pre-boundary history yields zeros, never NaN or a leak.
    only_future = runner._recency_decay_affinity(
        content, np.array([0]), np.array([as_of + 1.0]), as_of, half_life, [0, 1]
    )
    assert only_future[:, 0].tolist() == [0.0, 0.0]
    empty = runner._recency_decay_affinity(
        content, np.zeros(0, dtype=np.int64), np.zeros(0), as_of, half_life, [0]
    )
    assert empty[:, 0].tolist() == [0.0]


def test_recency_affinity_uses_only_most_recent_window() -> None:
    content = np.eye(6, dtype=np.float64)
    history_items = np.array([0] * 10 + [1] * 50, dtype=np.int64)
    history_ts = np.full(60, 900.0, dtype=np.float64)
    affinity = runner._recency_decay_affinity(
        content, history_items, history_ts, 1000.0, 100.0, [0, 1]
    )
    # The last 50 events are all item 1; the older item 0 events fall out of the window.
    assert affinity[:, 0].tolist() == pytest.approx([0.0, 1.0])
    assert runner.RECENCY_AFFINITY_HISTORY == 50
    assert runner.RECENCY_FEATURE_NAMES[-1] == runner.RECENCY_AFFINITY_FEATURE
    assert runner.SIGNAL_FEATURE_NAMES[-2:] == (
        runner.EXAMPLE_AGE_FEATURE,
        runner.RECENCY_AFFINITY_FEATURE,
    )


def test_sasrec_evaluate_seed_scores_recall500_and_pool_metrics() -> None:
    active_ids = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    remap = np.full(15, -1, dtype=np.int64)
    remap[active_ids] = np.arange(len(active_ids), dtype=np.int64)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float64)
    result, recall500 = runner._sasrec_evaluate_seed(
        [scores],
        active_ids,
        remap,
        [0],
        [[10, 11, 12]],
        [{11}],
        {0: {0}},
    )
    # Seen compact id 0 (item 10) is excluded from the full-catalog top-500.
    assert recall500.tolist() == [1.0]
    assert set(result) == {"ndcg@10", "hr@10", "mrr@10", "precision@10", "recall@10"}
    assert result["hr@10"][0] == 1.0
    assert result["mrr@10"][0] == pytest.approx(0.5)
    assert result["precision@10"][0] == pytest.approx(0.1)
    assert result["recall@10"][0] == 1.0
    assert result["ndcg@10"][0] == pytest.approx(1.0 / math.log2(3.0))
    with pytest.raises(ValueError, match="score count"):
        runner._sasrec_evaluate_seed(
            [scores, scores], active_ids, remap, [0], [[10, 11, 12]], [{11}], {0: set()}
        )


def test_clustered_mean_ci_and_paired_all_metrics_are_consistent() -> None:
    values = np.array([0.0] * 10 + [1.0] * 10, dtype=np.float64)
    clusters = [i for i in range(10) for _ in range(2)]
    ci = runner._clustered_mean_ci(values, clusters, n_resamples=200)
    assert 0.0 <= ci["ci_low"] <= 0.5 <= ci["ci_high"] <= 1.0
    assert ci["cluster"] == "user"
    candidate = {name: [np.ones(4, dtype=np.float64)] for name in runner.RANK_METRIC_KEYS}
    baseline = {name: [np.zeros(4, dtype=np.float64)] for name in runner.RANK_METRIC_KEYS}
    paired = runner._paired_bootstrap_all_metrics(
        candidate, baseline, [0, 1, 0, 1], n_resamples=200
    )
    assert set(paired) == set(runner.RANK_METRIC_KEYS)
    for result in paired.values():
        assert result["delta"] == pytest.approx(1.0)
        assert result["ci_low"] > 0.0
        assert result["excludes_zero"] is True
