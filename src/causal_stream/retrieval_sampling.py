"""Mixed negative sampling utilities for two-tower retrieval training.

The historical canonical-v1 manifest pins ``src/causal_stream/retrieval.py`` by
SHA-256, so the existing ``TwoTowerRetriever`` implementation stays unchanged to
keep the frozen evaluation reproducible. This module provides the mixed-channel
negative sampler and an opt-in training entry point that returns the same
``TwoTowerRetriever`` type.

Channels: in-batch observed positives (~45%), uniform catalog negatives (~35%),
and semi-hard negatives from ranks 100-500 (~20%). Known positives, duplicates,
and the anchor positive are masked before the LogQ-corrected sampled-softmax
loss. LogQ is used only during training; ``TwoTowerRetriever.retrieve`` and
``retrieve_for_user`` remain pure cosine similarity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .retrieval import TwoTowerRetriever, _normalize_rows, logq_softmax_loss

__all__ = [
    "MixedNegativeTwoTowerRetriever",
    "fit_two_tower_mixed",
    "sample_negative_mix",
]


class MixedNegativeTwoTowerRetriever(TwoTowerRetriever):
    """Two-tower retriever carrying diagnostics from mixed-negative training."""

    training_sampling_counts: dict[str, int]


# Mixed-negative defaults recommended for two-tower training. In-batch negatives
# give cheap hard negatives from observed positives, uniform negatives keep
# catalog coverage, and semi-hard negatives target the rank 100-500 band where
# false negatives are rare. All three channels are masked against the user's
# known positives before they reach the loss.
_IN_BATCH_FRACTION = 0.45
_UNIFORM_FRACTION = 0.35
_SEMI_HARD_MIN_RANK = 100
_SEMI_HARD_MAX_RANK = 500


def _mixed_log_q(popularity: np.ndarray, n_items: int) -> np.ndarray:
    """Return log proposal probabilities for the mixed-negative sampler.

    In-batch negatives follow empirical positive popularity. Uniform negatives
    follow ``1 / n_items``. Semi-hard negatives depend on the current embeddings'
    rank window, so the proposal approximates that channel as uniform over its
    rank band; this makes ``Q(y)`` match the sampler mixture rather than treating
    every negative as popularity-sampled.
    """
    if isinstance(n_items, bool) or int(n_items) < 1:
        raise ValueError("n_items must be >= 1")
    counts = np.asarray(popularity, dtype=np.float64)
    if counts.shape != (int(n_items),) or np.any(counts < 0.0) or counts.sum() <= 0.0:
        raise ValueError("popularity must be a non-negative vector with positive total")
    pop_probability = counts / counts.sum()
    proposal = _IN_BATCH_FRACTION * pop_probability + (1.0 - _IN_BATCH_FRACTION) / float(n_items)
    return np.log(proposal)


def _channel_targets(
    negatives: int, in_batch_fraction: float, uniform_fraction: float
) -> tuple[int, int, int]:
    """Split ``negatives`` slots across in-batch, uniform and semi-hard channels.

    Uses largest-remainder rounding so the integer counts always sum to
    ``negatives``. The return order is ``(in_batch, uniform, semi_hard)``.
    """
    if isinstance(negatives, bool) or int(negatives) < 1:
        raise ValueError("negatives must be >= 1")
    if not 0.0 <= float(in_batch_fraction) <= 1.0:
        raise ValueError("in_batch_fraction must be in [0, 1]")
    if not 0.0 <= float(uniform_fraction) <= 1.0:
        raise ValueError("uniform_fraction must be in [0, 1]")
    if float(in_batch_fraction) + float(uniform_fraction) > 1.0 + 1e-12:
        raise ValueError("in_batch_fraction + uniform_fraction must be <= 1")
    semi_fraction = max(0.0, 1.0 - float(in_batch_fraction) - float(uniform_fraction))
    raw = [
        negatives * float(in_batch_fraction),
        negatives * float(uniform_fraction),
        negatives * semi_fraction,
    ]
    counts = [int(np.floor(value)) for value in raw]
    remaining = negatives - sum(counts)
    if remaining > 0:
        order = sorted(range(3), key=lambda index: (-(raw[index] - counts[index]), index))
        for index in order[:remaining]:
            counts[index] += 1
    return counts[0], counts[1], counts[2]


def _semi_hard_window(
    user_vector: np.ndarray,
    item_vectors: np.ndarray,
    forbidden: set[int],
    min_rank: int = _SEMI_HARD_MIN_RANK,
    max_rank: int = _SEMI_HARD_MAX_RANK,
    *,
    normalize: bool = True,
) -> list[int]:
    """Return non-forbidden item indices ranked in ``[min_rank, max_rank]`` (1-based)."""
    if min_rank < 1 or max_rank < min_rank:
        raise ValueError("semi-hard rank window must satisfy 1 <= min_rank <= max_rank")
    items = (
        _normalize_rows(item_vectors) if normalize else np.asarray(item_vectors, dtype=np.float64)
    )
    user = np.asarray(user_vector, dtype=np.float64).reshape(-1)
    if user.shape[0] != items.shape[1]:
        raise ValueError("user_vector dimension must match item_vectors")
    if normalize:
        user = user / max(1e-12, float(np.linalg.norm(user)))
    n_items = items.shape[0]
    lower = min(min_rank - 1, n_items)
    upper = min(max_rank, n_items)
    if lower >= upper:
        return []
    scores = items @ user
    if upper < n_items:
        top = np.argpartition(-scores, upper - 1)[:upper]
    else:
        top = np.arange(n_items, dtype=np.int64)
    # Deterministic tie-breaking by item index.
    order = np.lexsort((top, -scores[top]))
    ranked = top[order]
    return [int(index) for index in ranked[lower:upper] if int(index) not in forbidden]


def _sample_in_batch_indices(
    batch_positives: Sequence[int],
    row: int,
    forbidden: set[int],
    chosen: set[int],
    need: int,
    rng: np.random.Generator,
    counts: dict[str, int],
) -> list[int]:
    """Take up to ``need`` valid positives from other rows in the batch."""
    batch_len = len(batch_positives)
    if batch_len <= 1 or need <= 0:
        return []
    start = int(rng.integers(0, batch_len - 1))
    out: list[int] = []
    for step in range(batch_len - 1):
        offset = (start + step) % (batch_len - 1)
        j = (row + 1 + offset) % batch_len
        if j == row:
            continue
        candidate = int(batch_positives[j])
        if candidate in forbidden:
            counts["masked_forbidden"] += 1
            continue
        if candidate in chosen:
            counts["masked_duplicate"] += 1
            continue
        chosen.add(candidate)
        out.append(candidate)
        counts["in_batch"] += 1
        if len(out) >= need:
            break
    return out


def _sample_semi_hard_indices(
    pool: Sequence[int],
    forbidden: set[int],
    chosen: set[int],
    need: int,
    rng: np.random.Generator,
    counts: dict[str, int],
) -> list[int]:
    """Choose up to ``need`` valid semi-hard candidates without replacement."""
    if need <= 0 or not pool:
        return []
    available: list[int] = []
    seen: set[int] = set()
    for raw_candidate in pool:
        candidate = int(raw_candidate)
        if candidate in seen:
            counts["masked_duplicate"] += 1
            continue
        seen.add(candidate)
        if candidate in forbidden:
            counts["masked_forbidden"] += 1
            continue
        if candidate in chosen:
            counts["masked_duplicate"] += 1
            continue
        available.append(candidate)
    take = min(need, len(available))
    if take <= 0:
        return []
    picked = rng.choice(np.asarray(available, dtype=np.int64), size=take, replace=False)
    out = [int(x) for x in np.atleast_1d(picked)]
    for candidate in out:
        chosen.add(candidate)
        counts["semi_hard"] += 1
    return out


def _sample_uniform_indices(
    forbidden: set[int],
    chosen: set[int],
    n_items: int,
    need: int,
    rng: np.random.Generator,
    counts: dict[str, int],
) -> list[int]:
    """Draw up to ``need`` distinct uniform catalog negatives avoiding forbidden items."""
    if need <= 0:
        return []
    out: list[int] = []
    attempts = 0
    max_attempts = max(64, need * 32 + min(n_items, len(forbidden)) * 2)
    while len(out) < need and attempts < max_attempts:
        attempts += 1
        candidate = int(rng.integers(0, n_items))
        if candidate in forbidden:
            counts["masked_forbidden"] += 1
            continue
        if candidate in chosen:
            counts["masked_duplicate"] += 1
            continue
        chosen.add(candidate)
        out.append(candidate)
        counts["uniform"] += 1
    if len(out) < need:
        allowed = [
            index for index in range(n_items) if index not in forbidden and index not in chosen
        ]
        remaining = min(need - len(out), len(allowed))
        if remaining > 0:
            picked = rng.choice(np.asarray(allowed, dtype=np.int64), size=remaining, replace=False)
            for candidate in (int(x) for x in np.atleast_1d(picked)):
                chosen.add(candidate)
                out.append(candidate)
                counts["uniform"] += 1
    return out


def _resolve_semi_pool(
    row: int,
    user_norm: np.ndarray,
    item_norm: np.ndarray,
    semi_hard_candidates: Sequence[Sequence[int]] | None,
    forbidden: set[int],
    *,
    inputs_normalized: bool,
    min_rank: int,
    max_rank: int,
) -> Sequence[int]:
    if semi_hard_candidates is not None:
        return semi_hard_candidates[row]
    return _semi_hard_window(
        user_norm[row],
        item_norm,
        forbidden,
        min_rank,
        max_rank,
        normalize=not inputs_normalized,
    )


def sample_negative_mix(
    user_vectors: np.ndarray,
    positive_items: np.ndarray,
    item_vectors: np.ndarray,
    forbidden_per_row: Sequence[set[int]],
    negatives: int,
    rng: np.random.Generator,
    *,
    semi_hard_candidates: Sequence[Sequence[int]] | None = None,
    in_batch_fraction: float = _IN_BATCH_FRACTION,
    uniform_fraction: float = _UNIFORM_FRACTION,
    semi_hard_min_rank: int = _SEMI_HARD_MIN_RANK,
    semi_hard_max_rank: int = _SEMI_HARD_MAX_RANK,
    inputs_normalized: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    """Sample mixed negatives with false-negative and duplicate masking.

    Every row receives up to ``negatives`` items from in-batch positives,
    uniform catalog draws and semi-hard ranks. Known positives (including the
    anchor's own positive) are never returned and item IDs are unique per row.
    If a channel has too few valid candidates, the remaining slots are filled
    from the other valid channels. ``semi_hard_candidates`` may supply an
    epoch-level mined pool per row to avoid recomputing catalog scores for every
    batch; otherwise the pool is mined from the current normalized embeddings.
    """
    users = np.asarray(user_vectors, dtype=np.float64)
    items = np.asarray(item_vectors, dtype=np.float64)
    positives = np.asarray(positive_items, dtype=np.int64)
    if users.ndim != 2 or users.shape[0] == 0 or items.ndim != 2 or items.shape[0] == 0:
        raise ValueError("user_vectors and item_vectors must be non-empty 2-D arrays")
    if users.shape[1] != items.shape[1]:
        raise ValueError("user_vectors and item_vectors must have the same dimension")
    if positives.ndim != 1 or positives.shape[0] != users.shape[0]:
        raise ValueError("positive_items must match the number of user rows")
    if len(forbidden_per_row) != users.shape[0]:
        raise ValueError("forbidden_per_row must match the number of user rows")
    if semi_hard_candidates is not None and len(semi_hard_candidates) != users.shape[0]:
        raise ValueError("semi_hard_candidates must match the number of user rows")
    n_in_batch, n_uniform, n_semi_hard = _channel_targets(
        negatives, in_batch_fraction, uniform_fraction
    )
    user_norm = users if inputs_normalized else _normalize_rows(users)
    item_norm = items if inputs_normalized else _normalize_rows(items)
    n_items = item_norm.shape[0]
    batch_positives = [int(item) for item in positives]
    counts: dict[str, int] = {
        "in_batch": 0,
        "uniform": 0,
        "semi_hard": 0,
        "masked_forbidden": 0,
        "masked_duplicate": 0,
        "requested": users.shape[0] * int(negatives),
    }
    sampled = np.empty((users.shape[0], int(negatives)), dtype=np.int64)
    for row in range(users.shape[0]):
        forbidden = set(forbidden_per_row[row]) | {batch_positives[row]}
        chosen: set[int] = set()
        selected: list[int] = []

        for target_need, channel in (
            (n_in_batch, "in_batch"),
            (n_semi_hard, "semi_hard"),
            (n_uniform, "uniform"),
        ):
            if channel == "in_batch":
                selected.extend(
                    _sample_in_batch_indices(
                        batch_positives, row, forbidden, chosen, target_need, rng, counts
                    )
                )
            elif channel == "semi_hard":
                selected.extend(
                    _sample_semi_hard_indices(
                        _resolve_semi_pool(
                            row,
                            user_norm,
                            item_norm,
                            semi_hard_candidates,
                            forbidden,
                            inputs_normalized=inputs_normalized,
                            min_rank=semi_hard_min_rank,
                            max_rank=semi_hard_max_rank,
                        ),
                        forbidden,
                        chosen,
                        target_need,
                        rng,
                        counts,
                    )
                )
            else:
                selected.extend(
                    _sample_uniform_indices(forbidden, chosen, n_items, target_need, rng, counts)
                )
        while len(selected) < int(negatives):
            remaining = int(negatives) - len(selected)
            before = len(selected)
            selected.extend(
                _sample_in_batch_indices(
                    batch_positives, row, forbidden, chosen, remaining, rng, counts
                )
            )
            if len(selected) < int(negatives):
                selected.extend(
                    _sample_semi_hard_indices(
                        _resolve_semi_pool(
                            row,
                            user_norm,
                            item_norm,
                            semi_hard_candidates,
                            forbidden,
                            inputs_normalized=inputs_normalized,
                            min_rank=semi_hard_min_rank,
                            max_rank=semi_hard_max_rank,
                        ),
                        forbidden,
                        chosen,
                        int(negatives) - len(selected),
                        rng,
                        counts,
                    )
                )
            if len(selected) < int(negatives):
                selected.extend(
                    _sample_uniform_indices(
                        forbidden,
                        chosen,
                        n_items,
                        int(negatives) - len(selected),
                        rng,
                        counts,
                    )
                )
            if len(selected) == before:
                break
        if len(selected) != int(negatives):
            raise ValueError(
                "not enough eligible negative items for row "
                f"{row}: need {negatives}, filled {len(selected)}, "
                f"catalog {n_items}, forbidden {len(forbidden)}"
            )
        sampled[row] = np.asarray(selected, dtype=np.int64)
    return sampled, counts


def fit_two_tower_mixed(
    interactions: Sequence[tuple[int, int]],
    *,
    n_users: int | None = None,
    n_items: int | None = None,
    emb_dim: int = 32,
    epochs: int = 8,
    batch_size: int = 256,
    negatives: int = 4,
    lr: float = 0.05,
    logq_alpha: float = 1.0,
    seed: int = 42,
) -> tuple[MixedNegativeTwoTowerRetriever, list[float]]:
    """Train two-tower ID embeddings with mixed masked negatives and LogQ loss.

    Same arguments and return type as ``TwoTowerRetriever.fit``; the returned
    retriever additionally carries ``training_sampling_counts`` describing the
    negative channels and masked counts. Semi-hard candidates are mined at epoch
    start from the current normalized embeddings and cached per user per epoch.
    """
    pairs = [(int(u), int(i)) for u, i in interactions]
    if not pairs:
        raise ValueError("interactions must not be empty")
    if logq_alpha < 0.0 or logq_alpha > 1.0:
        raise ValueError("logq_alpha must be in [0, 1]")
    max_u = max(u for u, _ in pairs)
    max_i = max(i for _, i in pairs)
    n_u = max(1, (max_u + 1) if n_users is None else int(n_users))
    n_i = max(1, (max_i + 1) if n_items is None else int(n_items))
    if max_u >= n_u or max_i >= n_i:
        raise ValueError("interactions contain ids outside n_users/n_items")

    rng = np.random.default_rng(seed)
    user_raw = rng.normal(0.0, 0.12, size=(n_u, emb_dim))
    item_raw = rng.normal(0.0, 0.12, size=(n_i, emb_dim))
    popularity = np.bincount([i for _, i in pairs], minlength=n_i).astype(np.float64)
    # Match Q(y) to the actual mixed proposal: in-batch follows empirical
    # popularity, while uniform and semi-hard channels are approximated as uniform
    # over the catalog/rank band respectively.
    log_q = _mixed_log_q(popularity, n_i)

    known_positives: list[set[int]] = [set() for _ in range(n_u)]
    for user, item in pairs:
        known_positives[user].add(item)

    users_arr = np.asarray([u for u, _ in pairs], dtype=np.int64)
    items_arr = np.asarray([i for _, i in pairs], dtype=np.int64)
    losses: list[float] = []
    n_pairs = len(pairs)
    sampling_counts: dict[str, int] = {
        "in_batch": 0,
        "uniform": 0,
        "semi_hard": 0,
        "masked_forbidden": 0,
        "masked_duplicate": 0,
        "requested": 0,
    }

    for _ in range(max(1, epochs)):
        perm = rng.permutation(n_pairs)
        epoch_loss = 0.0
        # Mine the semi-hard window once per user per epoch to keep catalog
        # scoring bounded for large item catalogs. The epoch-start item
        # embeddings are already L2-normalized, matching training scores.
        epoch_item_norm = item_raw / np.maximum(
            1e-12, np.linalg.norm(item_raw, axis=1, keepdims=True)
        )
        epoch_semi_hard: dict[int, list[int]] = {}
        for start in range(0, n_pairs, batch_size):
            batch_idx = perm[start : start + batch_size]
            bu = users_arr[batch_idx]
            bi = items_arr[batch_idx]
            b = len(bu)
            u_norm = user_raw[bu] / np.maximum(
                1e-12, np.linalg.norm(user_raw[bu], axis=1, keepdims=True)
            )
            semi_hard_candidates: list[list[int]] | None = None
            if n_i > _SEMI_HARD_MIN_RANK:
                semi_hard_candidates = []
                for row, uid in enumerate(bu):
                    user_key = int(uid)
                    cached = epoch_semi_hard.get(user_key)
                    if cached is None:
                        cached = _semi_hard_window(
                            u_norm[row],
                            epoch_item_norm,
                            known_positives[user_key],
                            _SEMI_HARD_MIN_RANK,
                            _SEMI_HARD_MAX_RANK,
                            normalize=False,
                        )
                        epoch_semi_hard[user_key] = cached
                    semi_hard_candidates.append(cached)
            forbidden_batch = [known_positives[int(uid)] for uid in bu]
            neg, batch_counts = sample_negative_mix(
                u_norm,
                bi,
                epoch_item_norm,
                forbidden_batch,
                negatives,
                rng,
                semi_hard_candidates=semi_hard_candidates,
                semi_hard_min_rank=_SEMI_HARD_MIN_RANK,
                semi_hard_max_rank=_SEMI_HARD_MAX_RANK,
                inputs_normalized=True,
            )
            for key, value in batch_counts.items():
                sampling_counts[key] = sampling_counts.get(key, 0) + int(value)

            pos_norm = item_raw[bi] / np.maximum(
                1e-12, np.linalg.norm(item_raw[bi], axis=1, keepdims=True)
            )
            neg_norm = item_raw[neg] / np.maximum(
                1e-12, np.linalg.norm(item_raw[neg], axis=2, keepdims=True)
            )
            pos_scores = np.sum(u_norm * pos_norm, axis=1)
            neg_scores = np.einsum("bd,bsd->bs", u_norm, neg_norm)

            loss, g_pos, g_neg = logq_softmax_loss(
                pos_scores, neg_scores, log_q[bi], log_q[neg], alpha=logq_alpha
            )
            epoch_loss += loss * b

            grad_u = g_pos[:, None] * pos_norm + np.einsum("bs,bsd->bd", g_neg, neg_norm)
            # Root-cause fix: ``logq_softmax_loss`` returns the batch-mean gradient
            # (it divides by batch length). Scale by the batch length here so the
            # requested learning rate is the per-example sampled-softmax step and
            # embeddings are not diluted by the batch size (1024x on our benchmarks).
            # Gradient descent: logits are score - alpha*log_q, so dL/dscore = dL/dlogit.
            scale = float(lr) * b
            np.add.at(user_raw, bu, -scale * grad_u)
            np.add.at(item_raw, bi, -scale * (g_pos[:, None] * u_norm))
            neg_item_grad = g_neg[:, :, None] * u_norm[:, None, :]
            np.add.at(item_raw, neg.reshape(-1), -scale * neg_item_grad.reshape(-1, emb_dim))

        losses.append(round(epoch_loss / n_pairs, 6))

    retriever = MixedNegativeTwoTowerRetriever(
        item_raw,
        item_ids=list(range(n_i)),
        item_popularity=popularity,
        user_embeddings=user_raw,
        user_ids=list(range(n_u)),
        cold_start_k=min(20, n_i),
    )
    retriever.training_sampling_counts = sampling_counts
    return retriever, losses
