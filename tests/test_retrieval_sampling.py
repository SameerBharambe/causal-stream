from __future__ import annotations

import numpy as np
import pytest

from causal_stream.retrieval import logq_softmax_loss
from causal_stream.retrieval_sampling import (
    _mixed_log_q,
    _semi_hard_window,
    fit_two_tower_mixed,
    sample_negative_mix,
)


def test_semi_hard_window_respects_rank_band_and_masks_forbidden() -> None:
    rng = np.random.default_rng(0)
    n_items, dim = 600, 4
    items = rng.normal(size=(n_items, dim))
    user = rng.normal(size=dim)
    item_norm = items / np.linalg.norm(items, axis=1, keepdims=True)
    user_norm = user / np.linalg.norm(user)
    scores = item_norm @ user_norm
    expected = sorted(range(n_items), key=lambda i: (-float(scores[i]), i))
    window = _semi_hard_window(user, items, {expected[100]})
    assert expected[100] not in window
    assert window == [idx for idx in expected[99:500] if idx != expected[100]]
    assert not _semi_hard_window(user, items[:50], set())


def test_mixed_negative_sampling_masks_known_positives_and_duplicates() -> None:
    rng = np.random.default_rng(11)
    n_items, n_rows, dim = 650, 40, 8
    users = rng.normal(size=(n_rows, dim))
    items = rng.normal(size=(n_items, dim))
    positives = np.arange(n_rows, dtype=np.int64)
    forbidden = [{n_rows + i, n_rows + 50 + i} for i in range(n_rows)]
    negative_ids, counts = sample_negative_mix(
        users, positives, items, forbidden, 10, np.random.default_rng(5)
    )
    assert negative_ids.shape == (n_rows, 10)
    for row in range(n_rows):
        ids = negative_ids[row].tolist()
        assert len(ids) == len(set(ids))
        assert int(positives[row]) not in ids
        assert not (set(ids) & forbidden[row])
        assert all(0 <= item_id < n_items for item_id in ids)
    assert counts["in_batch"] > 0
    assert counts["uniform"] > 0
    assert counts["semi_hard"] > 0
    assert counts["requested"] == n_rows * 10
    assert counts["in_batch"] + counts["uniform"] + counts["semi_hard"] == n_rows * 10


def test_mixed_sampling_backfills_from_allowed_catalog_when_channels_empty() -> None:
    n_items = 20
    allowed = {10, 11, 12, 13}
    users = np.eye(4)
    items = np.eye(20)[:, :4] + 0.01
    positives = np.arange(4, dtype=np.int64)
    forbidden = [set(range(n_items)) - allowed for _ in range(4)]
    negative_ids, counts = sample_negative_mix(
        users, positives, items, forbidden, 3, np.random.default_rng(3)
    )
    assert negative_ids.shape == (4, 3)
    assert counts["in_batch"] == 0 and counts["semi_hard"] == 0
    assert counts["uniform"] == 12
    assert counts["masked_forbidden"] > 0
    for row in negative_ids.tolist():
        assert set(row) <= allowed
        assert len(row) == len(set(row))


def test_fit_uses_mixed_negative_channels_and_serving_has_no_logq() -> None:
    interactions = [(user, (user * 13 + offset) % 650) for user in range(30) for offset in range(2)]
    retriever, losses = fit_two_tower_mixed(
        interactions,
        n_users=30,
        n_items=650,
        emb_dim=8,
        epochs=2,
        batch_size=64,
        negatives=5,
        lr=0.05,
        logq_alpha=0.5,
        seed=7,
    )
    counts = retriever.training_sampling_counts  # type: ignore[attr-defined]
    assert len(losses) == 2 and all(np.isfinite(loss) for loss in losses)
    assert counts["requested"] == 2 * 30 * 2 * 5
    assert counts["in_batch"] > 0
    assert counts["uniform"] > 0
    assert counts["semi_hard"] > 0
    assert counts["in_batch"] + counts["uniform"] + counts["semi_hard"] == counts["requested"]
    assert retriever.raw_user_embeddings is not None
    assert np.allclose(np.linalg.norm(retriever.normalized_item_embeddings, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(retriever.normalized_user_embeddings, axis=1), 1.0)
    # Serving scores are pure cosine similarity: no logQ subtraction at retrieval.
    user_vec = retriever.normalized_user_embeddings[0]
    item_norm = retriever.normalized_item_embeddings
    cosines = item_norm @ user_vec
    expected = sorted(range(650), key=lambda i: (-float(cosines[i]), i))[:5]
    retrieved = retriever.retrieve_for_user(0, k=5)
    assert [item.item_id for item in retrieved] == expected
    for item in retrieved:
        assert item.score == pytest.approx(round(float(cosines[item.item_id]), 6))


def test_logq_loss_still_training_only_and_validates_alpha() -> None:
    pos_scores = np.asarray([1.0])
    neg_scores = np.asarray([[1.0, 1.0]])
    pos_log_q = np.asarray([0.0])
    neg_log_q = np.asarray([[6.0, 6.0]])
    loss_raw, _, _ = logq_softmax_loss(pos_scores, neg_scores, pos_log_q, neg_log_q, alpha=0.0)
    loss_corrected, _, _ = logq_softmax_loss(
        pos_scores, neg_scores, pos_log_q, neg_log_q, alpha=1.0
    )
    assert loss_corrected < loss_raw
    with pytest.raises(ValueError, match="alpha"):
        logq_softmax_loss(pos_scores, neg_scores, pos_log_q, neg_log_q, alpha=1.5)


def test_mixed_logq_matches_channel_proposal_mixture() -> None:
    popularity = np.asarray([0.0, 0.0, 4.0, 4.0], dtype=np.float64)
    q = np.exp(_mixed_log_q(popularity, 4))
    expected = 0.45 * np.asarray([0.0, 0.0, 0.5, 0.5]) + 0.55 / 4.0
    assert np.allclose(q, expected)
    assert np.isclose(q.sum(), 1.0)
    with pytest.raises(ValueError, match="popularity"):
        _mixed_log_q(np.asarray([0.0, 0.0]), 2)
    with pytest.raises(ValueError, match="n_items"):
        _mixed_log_q(popularity, 0)


def test_mixed_two_tower_gradient_scaling_learns_positives() -> None:
    """Batch-mean gradient dilution must not cancel the requested learning rate."""
    interactions = [
        (user, (user * 7 + offset * 13) % 200) for user in range(20) for offset in range(3)
    ]
    retriever, losses = fit_two_tower_mixed(
        interactions,
        n_users=20,
        n_items=200,
        emb_dim=8,
        epochs=6,
        batch_size=64,
        negatives=4,
        lr=0.1,
        logq_alpha=0.5,
        seed=3,
    )
    assert losses[-1] < losses[0] * 0.85
    assert retriever.raw_user_embeddings is not None
    assert retriever.normalized_user_embeddings is not None
    user_vec = retriever.normalized_user_embeddings[0]
    cosines = retriever.normalized_item_embeddings @ user_vec
    positives = [item for user, item in interactions if user == 0]
    assert float(np.mean([cosines[item] for item in positives])) > float(np.mean(cosines)) + 0.1
