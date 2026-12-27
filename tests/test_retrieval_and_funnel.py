from __future__ import annotations

import numpy as np
import pytest

from causal_stream.neural_ranker import (
    TwoStageFunnel,
    TwoTowerMMoERanker,
    apply_temperature_scaling,
    fit_temperature_scaling,
)
from causal_stream.recsys_ranker import expected_calibration_error
from causal_stream.retrieval import (
    TwoTowerRetriever,
    fit_position_bias_model,
    logq_softmax_loss,
    mrr_at_k,
    project_probabilities_with_floor,
    recall_at_k,
)
from causal_stream.retrieval_backends import build_retrieval_index


def test_retriever_cosine_exact_topk_and_metrics() -> None:
    items = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.7, 0.7]])
    retriever = TwoTowerRetriever(
        items, item_ids=[10, 20, 30, 40], item_popularity=[1.0, 5.0, 2.0, 3.0]
    )
    result = retriever.retrieve(np.asarray([1.0, 0.0]), k=2)
    assert [r.item_id for r in result] == [10, 40]
    assert result[0].score > result[1].score > 0.0
    assert result[0].source == "retrieval"
    norm = np.linalg.norm(retriever.normalized_item_embeddings, axis=1)
    assert np.allclose(norm, 1.0)

    assert recall_at_k([10, 40, 20], {10, 20}, 2) == 0.5
    assert recall_at_k([10, 40, 20], {10, 20}, 3) == 1.0
    assert recall_at_k([10], set(), 2) == 0.0
    assert mrr_at_k([30, 10, 40], {10}, 2) == 0.5
    assert mrr_at_k([30, 40, 10], {10}, 2) == 0.0
    assert mrr_at_k([40, 10], {10}, 5) == 0.5
    with pytest.raises(ValueError):
        retriever.retrieve(np.asarray([1.0, 0.0, 0.0]), k=1)


def test_cold_start_fallback_is_deterministic_and_popularity_ranked() -> None:
    items = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.7, 0.7]])
    retriever = TwoTowerRetriever(
        items, item_ids=[10, 20, 30, 40], item_popularity=[1.0, 5.0, 2.0, 3.0]
    )
    fallback = retriever.retrieve(None, k=3, exclude_item_ids=[20])
    assert [r.item_id for r in fallback] == [40, 30, 10]
    assert all(r.source == "cold_start" and r.score == 0.0 for r in fallback)

    unknown_user = retriever.retrieve_for_user(999, k=2)
    assert [r.item_id for r in unknown_user] == [20, 40]
    zero_vector = retriever.retrieve(np.zeros(2), k=2)
    assert [r.item_id for r in zero_vector] == [20, 40]
    assert retriever.retrieve(None, k=10) == retriever.retrieve(None, k=10)


def test_logq_correction_penalizes_popular_negatives() -> None:
    pos_scores = np.asarray([1.0])
    neg_scores = np.asarray([[1.0, 1.0, 1.0]])
    pos_log_q = np.asarray([0.0])
    neg_log_q = np.asarray([[6.0, 6.0, 6.0]])  # all negatives are very popular
    loss_raw, g_pos_raw, g_neg_raw = logq_softmax_loss(
        pos_scores, neg_scores, pos_log_q, neg_log_q, alpha=0.0
    )
    loss_corrected, g_pos_corr, g_neg_corr = logq_softmax_loss(
        pos_scores, neg_scores, pos_log_q, neg_log_q, alpha=1.0
    )
    assert loss_corrected < loss_raw
    assert abs(g_pos_corr[0]) < abs(g_pos_raw[0])
    assert np.all(np.abs(g_neg_corr) < np.abs(g_neg_raw))
    # Gradients of the positive class sum against the negatives.
    assert abs((g_pos_corr[0] + g_neg_corr.sum()) - 0.0) < 1e-12
    with pytest.raises(ValueError):
        logq_softmax_loss(pos_scores, neg_scores, pos_log_q, neg_log_q, alpha=1.5)


def test_retriever_fit_is_deterministic_and_reduces_loss() -> None:
    interactions = []
    for user in range(20):
        interactions.append((user, (2 * user) % 40))
        interactions.append((user, (2 * user + 1) % 40))
    retriever_a, losses_a = TwoTowerRetriever.fit(
        interactions,
        n_users=20,
        n_items=40,
        emb_dim=8,
        epochs=30,
        batch_size=16,
        negatives=8,
        lr=0.1,
        logq_alpha=0.5,
        seed=7,
    )
    retriever_b, losses_b = TwoTowerRetriever.fit(
        interactions,
        n_users=20,
        n_items=40,
        emb_dim=8,
        epochs=30,
        batch_size=16,
        negatives=8,
        lr=0.1,
        logq_alpha=0.5,
        seed=7,
    )
    assert losses_a[-1] < losses_a[0]
    assert losses_a == losses_b
    assert np.allclose(retriever_a.raw_item_embeddings, retriever_b.raw_item_embeddings)
    assert retriever_a.raw_user_embeddings is not None
    assert retriever_a.catalog_size == 40
    # Trained user embedding should retrieve one of their two positive items near the top.
    retrieved = [r.item_id for r in retriever_a.retrieve_for_user(0, k=5)]
    assert {0, 1} & set(retrieved)
    with pytest.raises(ValueError):
        TwoTowerRetriever.fit([])


def test_stage1_top100_feeds_stage2_mmoe_funnel() -> None:
    torch = pytest.importorskip("torch")  # noqa: F841
    rng = np.random.default_rng(3)
    n_items, dim = 60, 8
    retriever = TwoTowerRetriever(
        rng.normal(size=(n_items, dim)),
        item_ids=[100 + i for i in range(n_items)],
        item_popularity=np.linspace(1.0, 2.0, n_items),
    )
    ranker = TwoTowerMMoERanker(feat_dim=dim, emb_dim=8, n_experts=3)
    item_features = rng.normal(size=(n_items, dim)).astype(np.float32)
    funnel = TwoStageFunnel(retriever, ranker, item_features, temperature=1.2)
    user_x = rng.normal(size=dim).astype(np.float32)
    uplifts = np.linspace(0.0, 1.0, n_items)
    ranked = funnel.rank(
        9999,  # unknown user -> deterministic cold-start candidates
        user_x,
        item_uplifts=uplifts,
        top_k_retrieve=20,
        top_n=5,
    )
    assert len(ranked) == 5
    assert all(item.source == "cold_start" for item in ranked)
    assert all(0.0 <= item.ctr_pred <= 1.0 for item in ranked)
    assert all(100 <= item.item_id < 160 for item in ranked)
    assert [r.item_id for r in ranked] == [
        r.item_id
        for r in funnel.rank(9999, user_x, item_uplifts=uplifts, top_k_retrieve=20, top_n=5)
    ]
    assert funnel.rank(9999, user_x, top_k_retrieve=20, top_n=0) == []
    with pytest.raises(ValueError):
        TwoStageFunnel(retriever, ranker, rng.normal(size=(n_items, dim + 1)))
    with pytest.raises(ValueError):
        funnel.rank(9999, np.zeros(dim + 1), top_k_retrieve=5, top_n=3)
    with pytest.raises(ValueError):
        funnel.rank(9999, user_x, top_k_retrieve=5, top_n=3, uplift_lambda=1.5)


def test_position_bias_model_debiases_clicks_and_ipw() -> None:
    pbm = fit_position_bias_model(
        clicks_by_position=[10.0, 5.0, 2.5], impressions_by_position=[100.0, 100.0, 100.0]
    )
    assert pbm.length == 3
    assert pbm.examination[0] >= pbm.examination[1] >= pbm.examination[2] >= pbm.p_min
    assert np.allclose(pbm.propensity([0, 1]), pbm.examination[[0, 1]])
    assert np.all(pbm.ipw_weights([0, 1, 2]) >= 1.0)
    raw = np.asarray([0.10, 0.05, 0.025])
    debiased = pbm.debias_clicks([10.0, 5.0, 2.5], [100.0, 100.0, 100.0])
    assert np.allclose(debiased, raw / pbm.examination)
    assert np.all(debiased[1:] > raw[1:])
    adjusted = pbm.adjusted_ndcg([1.0, 0.5, 0.0], positions=[0, 1, 2], k=3)
    assert 0.0 <= adjusted <= 1.0
    with pytest.raises(ValueError):
        pbm.propensity([3])
    with pytest.raises(ValueError):
        pbm.debias_clicks([1.0], [10.0, 5.0, 2.0])
    with pytest.raises(ValueError):
        fit_position_bias_model([11.0, 1.0], [10.0, 10.0])


def test_probability_floor_projection_and_temperature_scaling() -> None:
    probs = project_probabilities_with_floor(np.asarray([0.98, 0.01, 0.01]), 0.1)
    assert abs(float(probs.sum()) - 1.0) < 1e-9
    assert np.all(probs >= 0.1 - 1e-9)
    uniform = project_probabilities_with_floor(np.asarray([0.95, 0.05]), 0.8)
    assert np.allclose(uniform, [0.5, 0.5])

    pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    true_logits = rng.normal(0.0, 1.5, size=3000)
    true_prob = 1.0 / (1.0 + np.exp(-true_logits))
    labels = rng.binomial(1, true_prob)
    overconfident_logits = true_logits * 4.0
    temp = fit_temperature_scaling(overconfident_logits, labels, max_iter=200, lr=0.1)
    raw = apply_temperature_scaling(overconfident_logits, 1.0)
    calibrated = apply_temperature_scaling(overconfident_logits, temp)
    ece_before = expected_calibration_error(raw.tolist(), labels.tolist())
    ece_after = expected_calibration_error(calibrated.tolist(), labels.tolist())
    assert temp > 1.5
    assert ece_after < ece_before
    with pytest.raises(ValueError):
        fit_temperature_scaling([1.0, 2.0], [1])


def test_retrieval_index_builder_builds_csr_time_popularity_and_roundtrips() -> None:
    users = np.asarray([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    items = np.asarray([0, 1, 2, 0, 1, 3, 2, 3], dtype=np.int64)
    times = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    index = build_retrieval_index(
        n_items=4,
        user_ids=users,
        item_ids=items,
        timestamps=times,
        cutoff=10.0,
        half_life_s=5.0,
        window=1,
        top_k=2,
        version="unit-v1",
    )
    assert index.n_items == 4
    assert index.time_popularity[3] > index.time_popularity[0] > 0.0
    # item 0 transitions to 1 twice; item 2 transitions to 3 once.
    assert index.item_neighbors(0)[0] == (1, 2.0)
    assert index.transition_neighbors(0)[0] == (1, 2.0)
    assert index.transition_neighbors(2)[0] == (3, 1.0)
    assert all(neighbor != item for item in range(4) for neighbor, _ in index.item_neighbors(item))
    assert all(
        neighbor != item for item in range(4) for neighbor, _ in index.transition_neighbors(item)
    )
    restored = type(index).from_bytes(index.to_bytes())
    assert restored.health(now=20.0)["n_items"] == 4
    assert restored.item_neighbors(0) == index.item_neighbors(0)
    assert restored.metadata["builder"].endswith("build_retrieval_index")
    # Without pair dedupe the repeated user/item contributes a second transition.
    raw = build_retrieval_index(
        n_items=4,
        user_ids=np.asarray([0, 0, 0, 0]),
        item_ids=np.asarray([0, 1, 2, 1]),
        timestamps=np.asarray([1.0, 2.0, 3.0, 4.0]),
        window=1,
        top_k=2,
        deduplicate_pairs=False,
    )
    assert (1, 1.0) in raw.transition_neighbors(0)
    deduped = build_retrieval_index(
        n_items=4,
        user_ids=np.asarray([0, 0, 0, 0]),
        item_ids=np.asarray([0, 1, 2, 1]),
        timestamps=np.asarray([1.0, 2.0, 3.0, 4.0]),
        window=1,
        top_k=2,
        deduplicate_pairs=True,
    )
    assert (2, 1.0) in deduped.transition_neighbors(0)
    assert (1, 1.0) not in deduped.transition_neighbors(0)
    empty = build_retrieval_index(
        n_items=3,
        user_ids=np.zeros(0, dtype=np.int64),
        item_ids=np.zeros(0, dtype=np.int64),
        timestamps=np.zeros(0),
    )
    assert empty.item_neighbors(0) == []
    with pytest.raises(ValueError, match="item_ids"):
        build_retrieval_index(
            n_items=2,
            user_ids=np.asarray([0]),
            item_ids=np.asarray([2]),
            timestamps=np.asarray([1.0]),
        )
    with pytest.raises(ValueError, match="window"):
        build_retrieval_index(
            n_items=2,
            user_ids=np.asarray([0]),
            item_ids=np.asarray([1]),
            timestamps=np.asarray([1.0]),
            window=0,
        )
    with pytest.raises(ValueError, match="cutoff"):
        build_retrieval_index(
            n_items=2,
            user_ids=np.asarray([0, 0]),
            item_ids=np.asarray([0, 1]),
            timestamps=np.asarray([10.0, 1000.0]),
            cutoff=100.0,
        )
    mapped = build_retrieval_index(
        n_items=1,
        user_ids=np.asarray([0, 1, 1]),
        item_ids=np.asarray([0, 0, 0]),
        timestamps=np.asarray([1.0, 2.0, 3.0]),
        item_catalog_ids=np.asarray([42]),
        cutoff=10.0,
    )
    assert mapped.item_ids.tolist() == [42]
    assert mapped.ranked_popularity()[0][0] == 42
