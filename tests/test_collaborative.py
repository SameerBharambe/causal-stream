"""Tests for the deterministic collaborative baselines (ALS and UserKNN)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from causal_stream.collaborative import ImplicitALS, UserKNNIndex


def _block_pairs() -> tuple[np.ndarray, np.ndarray, int, int]:
    """Three disjoint user blocks each consuming all four items of one block."""
    users: list[int] = []
    items: list[int] = []
    for block in range(3):
        for user in range(4):
            for item in range(4):
                users.append(block * 4 + user)
                items.append(block * 4 + item)
    return np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64), 12, 12


def test_als_recovers_block_structure_and_is_deterministic() -> None:
    users, items, n_users, n_items = _block_pairs()
    started = time.perf_counter()
    first = ImplicitALS.fit(
        users,
        items,
        n_users,
        n_items,
        factors=4,
        iterations=20,
        alpha=20.0,
        regularization=0.01,
        seed=7,
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0
    second = ImplicitALS.fit(
        users,
        items,
        n_users,
        n_items,
        factors=4,
        iterations=20,
        alpha=20.0,
        regularization=0.01,
        seed=7,
    )
    assert np.array_equal(first.user_factors, second.user_factors)
    assert np.array_equal(first.item_factors, second.item_factors)

    # Fold-in from two items in block 0 ranks the remaining block-0 items first.
    ranked = first.recommend(history_items=[0, 1], k=4)
    assert [item for item, _ in ranked[:2]] == [2, 3]
    assert all(item not in {0, 1} for item, _ in ranked)
    assert ranked == first.recommend(history_items=[0, 1], exclude_ids=[0, 1], k=4)
    assert all(0 <= item < 12 for item, _ in ranked)
    # Fitted user factors score the same block.
    fitted = first.recommend(user_id=0, k=4)
    assert {item for item, _ in fitted} == {0, 1, 2, 3}
    excluded = first.recommend(user_id=0, exclude_ids=[0, 1, 2, 3], k=4)
    assert len(excluded) == 4
    assert all(item not in {0, 1, 2, 3} for item, _ in excluded)
    # Scores are finite and shaped per item.
    scores = first.score_user(user_id=0)
    assert scores.shape == (n_items,)
    assert np.all(np.isfinite(scores))
    # A different seed is deterministic too (and valid) without changing structure.
    other = ImplicitALS.fit(
        users,
        items,
        n_users,
        n_items,
        factors=4,
        iterations=20,
        alpha=20.0,
        regularization=0.01,
        seed=99,
    )
    assert [item for item, _ in other.recommend(history_items=[0, 1], exclude_ids=[0, 1], k=2)] == [
        2,
        3,
    ]


def test_als_handles_duplicates_empty_rows_and_weights() -> None:
    users, items, n_users, n_items = _block_pairs()
    duplicate_users = np.concatenate([users, users[:4]])
    duplicate_items = np.concatenate([items, items[:4]])
    model = ImplicitALS.fit(
        duplicate_users,
        duplicate_items,
        n_users,
        n_items,
        factors=3,
        iterations=5,
        alpha=2.0,
        regularization=0.1,
        seed=3,
    )
    assert np.all(np.isfinite(model.user_factors))
    assert model.n_users == n_users and model.n_items == n_items

    empty = ImplicitALS.fit(
        [], [], n_users, n_items, factors=3, iterations=4, alpha=1.0, regularization=0.1, seed=1
    )
    assert np.all(empty.user_factors == 0.0)
    assert np.all(empty.item_factors == 0.0)
    assert empty.recommend(history_items=[], k=3) == []

    weighted = model.score_user(history_items=[0, 1], weights=[2.0, 1.0])
    unweighted = model.score_user(history_items=[0, 1])
    assert weighted.shape == (n_items,)
    assert not np.array_equal(weighted, unweighted)
    with pytest.raises(ValueError):
        model.score_user(history_items=[0, 1], weights=[1.0])
    with pytest.raises(ValueError):
        model.score_user(history_items=[0, 1], weights=[1.0, -1.0])


def test_als_exclusions_tie_break_and_validation() -> None:
    users, items, n_users, n_items = _block_pairs()
    model = ImplicitALS.fit(
        users, items, n_users, n_items, factors=2, iterations=3, alpha=1.0, regularization=0.1
    )
    # Zero iterations keeps identical zero scores -> ascending item id tie break.
    tie = ImplicitALS(np.zeros((2, 2)), np.zeros((4, 2)))
    ranked = tie.recommend(user_id=0, exclude_ids=[1, 3], k=5)
    assert [item for item, _ in ranked] == [0, 2]
    assert ranked == tie.recommend(user_id=0, exclude_ids=[1, 3], k=5)

    with pytest.raises(ValueError):
        ImplicitALS.fit(users, items, 0, n_items)
    with pytest.raises(ValueError):
        ImplicitALS.fit(users, items, n_users, n_items, factors=0)
    with pytest.raises(ValueError):
        ImplicitALS.fit(users, items, n_users, n_items, iterations=-1)
    with pytest.raises(ValueError):
        ImplicitALS.fit(users, items, n_users, n_items, alpha=float("nan"))
    with pytest.raises(ValueError):
        ImplicitALS.fit(users, items, n_users, n_items, regularization=-0.1)
    with pytest.raises(ValueError):
        ImplicitALS.fit([0, 1], [0], n_users, n_items)
    with pytest.raises(ValueError):
        ImplicitALS.fit([0, n_users], [0, 0], n_users, n_items)
    with pytest.raises(ValueError):
        ImplicitALS.fit([0, 0], [0, n_items], n_users, n_items)
    with pytest.raises(ValueError):
        ImplicitALS.fit([0.5], [0], n_users, n_items)
    with pytest.raises(ValueError):
        model.score_user()
    with pytest.raises(ValueError):
        model.score_user(user_id=-1)
    with pytest.raises(ValueError):
        model.score_user(user_id=n_users)
    with pytest.raises(ValueError):
        model.score_user(user_id=0, weights=[1.0])
    with pytest.raises(ValueError):
        model.recommend(user_id=0, k=0)
    with pytest.raises(ValueError):
        model.recommend(user_id=0, exclude_ids=[n_items], k=1)
    with pytest.raises(ValueError):
        ImplicitALS(np.zeros((2, 2)), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        ImplicitALS(np.asarray([[1.0, np.inf]]), np.zeros((2, 2)))


def test_als_serialization_round_trip_and_tamper_checks() -> None:
    users, items, n_users, n_items = _block_pairs()
    model = ImplicitALS.fit(
        users,
        items,
        n_users,
        n_items,
        factors=4,
        iterations=6,
        alpha=3.0,
        regularization=0.05,
        seed=11,
    )
    expected = model.score_user(user_id=5)

    from_dict = ImplicitALS.from_dict(model.to_dict())
    assert np.array_equal(from_dict.user_factors, model.user_factors)
    assert np.array_equal(from_dict.item_factors, model.item_factors)
    assert from_dict.alpha == model.alpha
    assert from_dict.regularization == model.regularization
    assert from_dict.iterations == model.iterations
    assert from_dict.seed == model.seed
    assert np.array_equal(from_dict.score_user(user_id=5), expected)

    from_bytes = ImplicitALS.from_bytes(model.to_bytes())
    assert np.array_equal(from_bytes.user_factors, model.user_factors)
    assert np.array_equal(from_bytes.score_user(user_id=5), expected)

    bad_format = model.to_dict()
    bad_format["format"] = "other"
    with pytest.raises(ValueError):
        ImplicitALS.from_dict(bad_format)
    bad_shape = model.to_dict()
    bad_shape["n_users"] += 1
    with pytest.raises(ValueError):
        ImplicitALS.from_dict(bad_shape)
    with pytest.raises(ValueError):
        ImplicitALS.from_dict({"format": "causalstream.implicit_als.v1"})
    with pytest.raises(ValueError):
        ImplicitALS.from_bytes(b"not a payload")
    with pytest.raises(ValueError):
        ImplicitALS.from_bytes(b"")
    with pytest.raises(ValueError):
        ImplicitALS.from_bytes(b"PK\x03\x04" + b"not a real zip" * 4)
    bad_header = model.to_dict()
    bad_header["n_users"] = None
    with pytest.raises(ValueError, match="header"):
        ImplicitALS.from_dict(bad_header)
    bad_iterations = model.to_dict()
    bad_iterations["iterations"] = None
    with pytest.raises(ValueError):
        ImplicitALS.from_dict(bad_iterations)


@pytest.mark.parametrize("similarity", ["cosine", "jaccard", "tfidf"])
def test_user_knn_recovers_block_structure(similarity: str) -> None:
    users, items, n_users, n_items = _block_pairs()
    index = UserKNNIndex.fit(users, items, n_users, n_items, similarity=similarity)
    scores = index.score_user([0, 1])
    assert scores.shape == (n_items,)
    assert np.all(np.isfinite(scores))
    # Same-block items 2,3 have positive evidence; other blocks have zero.
    assert scores[2] > 0.0 and scores[3] > 0.0
    assert np.all(scores[[4, 5, 6, 7, 8, 9, 10, 11]] == 0.0)
    ranked = index.recommend([0, 1], exclude_ids=[0, 1], k=5)
    assert {item for item, _ in ranked[:2]} == {2, 3}
    assert all(item not in {0, 1} for item, _ in ranked)
    assert ranked == index.recommend([0, 1], exclude_ids=[0, 1], k=5)
    # Seen items are excluded by default; other blocks have no evidence.
    assert all(item not in {0, 1} for item, _ in ranked)
    assert index.recommend([], k=3) == []
    assert [item for item, _ in index.recommend([10], k=3)] == [8, 9, 11]


def test_user_knn_tie_break_duplicates_exclusions_and_validation() -> None:
    # Two users share item 0; user 1 also has item 2, user 2 also has item 3.
    # Query [0] gives equal similarity to both users -> items 2 and 3 tie -> id order.
    users = np.asarray([1, 1, 2, 2], dtype=np.int64)
    items = np.asarray([0, 2, 0, 3], dtype=np.int64)
    index = UserKNNIndex.fit(users, items, 4, 5, similarity="cosine")
    assert index.recommend([0], k=5) == index.recommend([0, 0, 0], k=5)
    ranked = index.recommend([0], k=5)
    assert [item for item, _ in ranked] == [2, 3]
    assert [item for item, _ in index.recommend([0], exclude_ids=[2], k=5)] == [3]
    # History items are excluded automatically; explicit exclusions stack.
    assert [item for item, _ in index.recommend([0], exclude_ids=[2, 3], k=5)] == []
    assert index.recommend([1], k=5) == []
    assert np.all(index.score_user([]) == 0.0)
    assert not index.has_scipy_acceleration or isinstance(index.has_scipy_acceleration, bool)

    with pytest.raises(ValueError):
        UserKNNIndex.fit(users, items, 2, 5)
    with pytest.raises(ValueError):
        UserKNNIndex.fit(users, items, 4, 3)
    with pytest.raises(ValueError):
        UserKNNIndex.fit(users, items, 4, 5, similarity="euclidean")
    with pytest.raises(ValueError):
        UserKNNIndex.fit([0, 1], [0], 4, 5)
    with pytest.raises(ValueError):
        UserKNNIndex.fit([-1], [0], 4, 5)
    with pytest.raises(ValueError):
        UserKNNIndex.fit([0], [0.5], 4, 5)
    with pytest.raises(ValueError):
        index.score_user([5])
    with pytest.raises(ValueError):
        index.score_user([-1])
    with pytest.raises(ValueError):
        index.recommend([0], k=0)
    with pytest.raises(ValueError):
        index.recommend([0], exclude_ids=[5], k=1)
    with pytest.raises(ValueError):
        index.recommend([0], exclude_ids="0", k=1)
    empty = UserKNNIndex.fit([], [], 3, 4)
    assert empty.n_interactions == 0
    assert empty.recommend([0, 1], k=2) == []
    assert np.all(empty.score_user([0, 1]) == 0.0)


def test_user_knn_pure_numpy_fallback_matches_optional_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    users, items, n_users, n_items = _block_pairs()
    scipy_index = UserKNNIndex.fit(users, items, n_users, n_items, similarity="cosine")
    tfidf_scipy = UserKNNIndex.fit(users, items, n_users, n_items, similarity="tfidf")
    jaccard_scipy = UserKNNIndex.fit(users, items, n_users, n_items, similarity="jaccard")

    def _no_scipy() -> None:
        return None

    monkeypatch.setattr("causal_stream.collaborative._load_scipy_sparse", _no_scipy)
    numpy_index = UserKNNIndex.fit(users, items, n_users, n_items, similarity="cosine")
    assert numpy_index.has_scipy_acceleration is False
    query = [0, 1, 2]
    assert np.allclose(scipy_index.score_user(query), numpy_index.score_user(query), atol=1e-12)
    assert scipy_index.recommend(query, exclude_ids=[0, 1], k=6) == numpy_index.recommend(
        query, exclude_ids=[0, 1], k=6
    )
    tfidf_numpy = UserKNNIndex.fit(users, items, n_users, n_items, similarity="tfidf")
    assert np.allclose(tfidf_scipy.score_user(query), tfidf_numpy.score_user(query), atol=1e-12)
    assert tfidf_scipy.recommend(query, exclude_ids=[0, 1], k=6) == tfidf_numpy.recommend(
        query, exclude_ids=[0, 1], k=6
    )
    jaccard_numpy = UserKNNIndex.fit(users, items, n_users, n_items, similarity="jaccard")
    assert np.allclose(jaccard_scipy.score_user(query), jaccard_numpy.score_user(query), atol=1e-12)
    assert jaccard_scipy.recommend(query, exclude_ids=[0, 1], k=6) == jaccard_numpy.recommend(
        query, exclude_ids=[0, 1], k=6
    )
