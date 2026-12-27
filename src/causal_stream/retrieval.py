"""Stage-1 Two-Tower retrieval with LogQ popularity correction, cold-start fallback and PBM debiasing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .recsys_ranker import ndcg_at_k


@dataclass(frozen=True)
class RetrievedItem:
    """One two-tower retrieval candidate with cosine score."""

    item_id: int
    score: float
    source: str = "retrieval"


@dataclass(frozen=True)
class RetrievalMetrics:
    """Recall, MRR and latency summary for a retrieval run."""

    recall_at_50: float
    recall_at_100: float
    mrr_at_k: float
    users_evaluated: int
    catalog_size: int
    cold_start_fallbacks: int


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Embeddings must be a 2-D array")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(1e-12, norms)


def _as_float_matrix(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Embeddings must be a non-empty 2-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embeddings must contain finite values")
    return arr


def project_probabilities_with_floor(probs: np.ndarray, p_min: float) -> np.ndarray:
    """Project probabilities onto the simplex while keeping every entry >= p_min when feasible."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("probs must be a non-empty 1-D array")
    n = len(p)
    floor = min(max(float(p_min), 0.0), 1.0 / n)
    clipped = np.clip(p, 0.0, 1.0)
    total = float(clipped.sum())
    if total <= 1e-15:
        return np.full(n, 1.0 / n, dtype=np.float64)
    clipped = clipped / total
    raised = np.maximum(clipped, floor)
    excess = float(raised.sum()) - 1.0
    if excess <= 1e-12:
        return raised / raised.sum()
    active = raised > floor + 1e-15
    above_floor = float((raised[active] - floor).sum())
    if above_floor <= 1e-15:
        return np.full(n, 1.0 / n, dtype=np.float64)
    scale = (above_floor - excess) / above_floor
    out = raised.copy()
    out[active] = floor + (raised[active] - floor) * max(0.0, scale)
    out = out / out.sum()
    # Numerical guard; projection is exact in real arithmetic.
    if np.any(out < floor - 1e-12):
        out = np.maximum(out, floor)
        out = out / out.sum()
    return out


def logq_softmax_loss(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    positive_log_q: np.ndarray,
    negative_log_q: np.ndarray,
    alpha: float = 0.5,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Sampled-softmax loss with LogQ popularity correction.

    ``positive_scores`` has shape (B,), ``negative_scores`` has shape (B, S).
    Logits are ``score - alpha * log_q(item)`` so popular negatives do not dominate the denominator.
    Returns ``(mean_loss, grad_positive_scores, grad_negative_scores)``.
    """
    pos = np.asarray(positive_scores, dtype=np.float64)
    neg = np.asarray(negative_scores, dtype=np.float64)
    if pos.ndim != 1 or neg.ndim != 2 or neg.shape[0] != pos.shape[0]:
        raise ValueError("Scores must have shapes (B,) and (B, S)")
    pos_log_q = np.asarray(positive_log_q, dtype=np.float64)
    neg_log_q = np.asarray(negative_log_q, dtype=np.float64)
    if pos_log_q.shape != pos.shape or neg_log_q.shape != neg.shape:
        raise ValueError("LogQ arrays must match score shapes")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    pos_logits = pos - alpha * pos_log_q  # (B,)
    neg_logits = neg - alpha * neg_log_q  # (B, S)
    logits = np.concatenate([pos_logits[:, None], neg_logits], axis=1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = float(-np.mean(shifted[:, 0] - np.log(exp.sum(axis=1))))
    grad = probs
    grad[:, 0] -= 1.0
    grad /= len(pos)
    return loss, grad[:, 0], grad[:, 1:]


class TwoTowerRetriever:
    """Stage-1 exact cosine retriever with normalized embeddings and deterministic cold-start fallback."""

    def __init__(
        self,
        item_embeddings: np.ndarray,
        item_ids: Sequence[int] | None = None,
        item_popularity: Sequence[float] | np.ndarray | None = None,
        *,
        user_embeddings: np.ndarray | None = None,
        user_ids: Sequence[int] | None = None,
        cold_start_k: int = 20,
    ) -> None:
        raw_items = _as_float_matrix(item_embeddings)
        self.normalized_item_embeddings = _normalize_rows(raw_items)
        self.item_embeddings = raw_items
        self.raw_item_embeddings = raw_items
        n_items = raw_items.shape[0]
        self.item_ids = [int(i) for i in item_ids] if item_ids is not None else list(range(n_items))
        if len(self.item_ids) != n_items:
            raise ValueError("item_ids length must match item_embeddings rows")
        if len(set(self.item_ids)) != n_items:
            raise ValueError("item_ids must be unique")
        pop = (
            np.asarray(item_popularity, dtype=np.float64)
            if item_popularity is not None
            else np.ones(n_items, dtype=np.float64)
        )
        if pop.shape != (n_items,) or not np.all(np.isfinite(pop)) or np.any(pop < 0):
            raise ValueError("item_popularity must be finite, non-negative and match catalog size")
        self.item_popularity = pop
        self.cold_start_k = max(1, min(int(cold_start_k), n_items))
        self._item_index = {item_id: i for i, item_id in enumerate(self.item_ids)}

        self.raw_user_embeddings: np.ndarray | None = None
        self.normalized_user_embeddings: np.ndarray | None = None
        self.user_ids: list[int] = []
        self._user_index: dict[int, int] = {}
        if user_embeddings is not None:
            raw_users = _as_float_matrix(user_embeddings)
            if raw_users.shape[1] != raw_items.shape[1]:
                raise ValueError("User and item embedding dimensions must match")
            self.raw_user_embeddings = raw_users
            self.normalized_user_embeddings = _normalize_rows(raw_users)
            self.user_ids = (
                [int(u) for u in user_ids]
                if user_ids is not None
                else list(range(raw_users.shape[0]))
            )
            if len(self.user_ids) != raw_users.shape[0] or len(set(self.user_ids)) != len(
                self.user_ids
            ):
                raise ValueError("user_ids must be unique and match user_embeddings rows")
            self._user_index = {uid: i for i, uid in enumerate(self.user_ids)}

    @property
    def catalog_size(self) -> int:
        """Return the number of indexed catalog items."""
        return len(self.item_ids)

    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension of the index."""
        return int(self.normalized_item_embeddings.shape[1])

    def index_of(self, item_id: int) -> int:
        """Return the internal index position of a catalog item."""
        if item_id not in self._item_index:
            raise KeyError(f"Unknown item_id {item_id}")
        return self._item_index[item_id]

    def _cold_start_indices(self, limit: int) -> list[int]:
        # Popularity descending, then item id ascending for deterministic tie-breaking.
        order = sorted(
            range(self.catalog_size),
            key=lambda i: (-float(self.item_popularity[i]), self.item_ids[i]),
        )
        return order[:limit]

    def retrieve(
        self,
        user_embedding: np.ndarray | None,
        k: int = 100,
        exclude_item_ids: Iterable[int] | None = None,
    ) -> list[RetrievedItem]:
        """Retrieve top-k candidates by cosine similarity with cold-start fallback."""
        if k <= 0:
            return []
        excluded = set(exclude_item_ids or ())
        k_eff = min(int(k), self.catalog_size)

        if user_embedding is None:
            return self._fallback(excluded, k_eff)
        u = np.asarray(user_embedding, dtype=np.float64).reshape(-1)
        if u.shape[0] != self.embedding_dim:
            raise ValueError(f"user_embedding must have dimension {self.embedding_dim}")
        if not np.all(np.isfinite(u)) or float(np.linalg.norm(u)) <= 1e-12:
            return self._fallback(excluded, k_eff)

        u = u / float(np.linalg.norm(u))
        sims = self.normalized_item_embeddings @ u
        order = np.argsort(-sims, kind="stable")
        results: list[RetrievedItem] = []
        for idx in order:
            item_id = self.item_ids[int(idx)]
            if item_id in excluded:
                continue
            results.append(RetrievedItem(item_id=item_id, score=round(float(sims[int(idx)]), 6)))
            if len(results) >= k_eff:
                break
        if len(results) < k_eff:
            seen = {r.item_id for r in results}
            for idx in self._cold_start_indices(self.catalog_size):
                item_id = self.item_ids[idx]
                if item_id in excluded or item_id in seen:
                    continue
                results.append(RetrievedItem(item_id=item_id, score=0.0, source="cold_start"))
                if len(results) >= k_eff:
                    break
        return results

    def _fallback(self, excluded: set[int], k: int) -> list[RetrievedItem]:
        out: list[RetrievedItem] = []
        for idx in self._cold_start_indices(self.catalog_size):
            item_id = self.item_ids[idx]
            if item_id in excluded:
                continue
            out.append(RetrievedItem(item_id=item_id, score=0.0, source="cold_start"))
            if len(out) >= k:
                break
        return out

    def retrieve_for_user(
        self,
        user_id: int,
        k: int = 100,
        exclude_item_ids: Iterable[int] | None = None,
    ) -> list[RetrievedItem]:
        """Retrieve candidates for a known user, using cold-start fallback if unseen."""
        if self.normalized_user_embeddings is None or user_id not in self._user_index:
            return self.retrieve(None, k=k, exclude_item_ids=exclude_item_ids)
        return self.retrieve(
            self.normalized_user_embeddings[self._user_index[user_id]],
            k=k,
            exclude_item_ids=exclude_item_ids,
        )

    @classmethod
    def fit(
        cls,
        interactions: Sequence[tuple[int, int]],
        *,
        n_users: int | None = None,
        n_items: int | None = None,
        emb_dim: int = 32,
        epochs: int = 8,
        batch_size: int = 256,
        negatives: int = 4,
        lr: float = 0.05,
        logq_alpha: float = 0.5,
        seed: int = 42,
    ) -> tuple[TwoTowerRetriever, list[float]]:
        """Train ID embeddings with sampled softmax and LogQ popularity correction."""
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
        # Popularity-proposal distribution with a small uniform floor; positives are not excluded
        # from the proposal because LogQ correction handles their frequency.
        proposal = (popularity + 1.0) / float((popularity + 1.0).sum())
        log_q = np.log(proposal)

        users_arr = np.asarray([u for u, _ in pairs], dtype=np.int64)
        items_arr = np.asarray([i for _, i in pairs], dtype=np.int64)
        losses: list[float] = []
        n_pairs = len(pairs)

        for _ in range(max(1, epochs)):
            perm = rng.permutation(n_pairs)
            epoch_loss = 0.0
            for start in range(0, n_pairs, batch_size):
                batch_idx = perm[start : start + batch_size]
                bu = users_arr[batch_idx]
                bi = items_arr[batch_idx]
                b = len(bu)
                neg = rng.choice(n_i, size=(b, negatives), p=proposal)

                u_norm = user_raw[bu] / np.maximum(
                    1e-12, np.linalg.norm(user_raw[bu], axis=1, keepdims=True)
                )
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
                # Gradient descent: logits are score - alpha*log_q, so dL/dscore = dL/dlogit.
                np.add.at(user_raw, bu, -lr * grad_u)
                np.add.at(item_raw, bi, -lr * (g_pos[:, None] * u_norm))
                neg_item_grad = g_neg[:, :, None] * u_norm[:, None, :]
                np.add.at(item_raw, neg.reshape(-1), -lr * neg_item_grad.reshape(-1, emb_dim))

            losses.append(round(epoch_loss / n_pairs, 6))

        retriever = cls(
            item_raw,
            item_ids=list(range(n_i)),
            item_popularity=popularity,
            user_embeddings=user_raw,
            user_ids=list(range(n_u)),
            cold_start_k=min(20, n_i),
        )
        return retriever, losses


def recall_at_k(retrieved_ids: Sequence[int], relevant_ids: Iterable[int], k: int) -> float:
    """Return the fraction of relevant items found in the first k results."""
    if k <= 0:
        return 0.0
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant)
    return hits / len(relevant)


def mrr_at_k(retrieved_ids: Sequence[int], relevant_ids: Iterable[int], k: int) -> float:
    """Return reciprocal rank of the first relevant item within k."""
    relevant = set(relevant_ids)
    if not relevant or k <= 0:
        return 0.0
    for rank, item_id in enumerate(retrieved_ids[:k], start=1):
        if item_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    retriever: TwoTowerRetriever,
    ground_truth: dict[int, set[int]],
    *,
    k_values: Sequence[int] = (50, 100),
) -> RetrievalMetrics:
    """Mean Recall@K and MRR@K over users. Unknown users exercise the cold-start fallback."""
    if not ground_truth:
        raise ValueError("ground_truth must contain at least one user")
    recalls: dict[int, list[float]] = {int(k): [] for k in k_values}
    mrrs: list[float] = []
    fallbacks = 0
    max_k = max(int(k) for k in k_values)
    for user_id, relevant in ground_truth.items():
        retrieved = retriever.retrieve_for_user(int(user_id), k=max_k)
        if retrieved and all(r.source == "cold_start" for r in retrieved):
            fallbacks += 1
        ids = [r.item_id for r in retrieved]
        for k in k_values:
            recalls[int(k)].append(recall_at_k(ids, relevant, int(k)))
        mrrs.append(mrr_at_k(ids, relevant, max_k))
    recall_50 = float(np.mean(recalls.get(50, [0.0])))
    recall_100 = float(np.mean(recalls.get(100, [0.0])))
    return RetrievalMetrics(
        recall_at_50=round(recall_50, 6),
        recall_at_100=round(recall_100, 6),
        mrr_at_k=round(float(np.mean(mrrs)), 6),
        users_evaluated=len(ground_truth),
        catalog_size=retriever.catalog_size,
        cold_start_fallbacks=fallbacks,
    )


@dataclass(frozen=True)
class PositionBiasModel:
    """Position-Based Model (PBM) examination propensities eta[position] in [p_min, 1]."""

    examination: np.ndarray
    p_min: float = 0.05

    def __post_init__(self) -> None:
        exam = np.asarray(self.examination, dtype=np.float64)
        if exam.ndim != 1 or len(exam) == 0 or not np.all(np.isfinite(exam)):
            raise ValueError("examination must be a non-empty finite 1-D array")
        if np.any(exam <= 0.0) or np.any(exam > 1.0 + 1e-12):
            raise ValueError("examination propensities must be in (0, 1]")
        if not 0.0 < self.p_min <= 1.0:
            raise ValueError("p_min must be in (0, 1]")
        object.__setattr__(self, "examination", np.clip(exam, self.p_min, 1.0))

    @property
    def length(self) -> int:
        """Return the number of rank positions in the examination kernel."""
        return int(len(self.examination))

    def propensity(self, positions: Sequence[int] | np.ndarray) -> np.ndarray:
        """Return examination propensities for the given rank positions."""
        pos = np.asarray(positions, dtype=np.int64)
        if np.any(pos < 0) or np.any(pos >= self.length):
            raise ValueError("position index outside examination model range")
        return self.examination[pos]

    def ipw_weights(self, positions: Sequence[int] | np.ndarray) -> np.ndarray:
        """Inverse examination propensities for position-debiased click/CTR labels."""
        return 1.0 / self.propensity(positions)

    def debias_clicks(
        self,
        clicks_by_position: Sequence[float] | np.ndarray,
        impressions_by_position: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Unbiased per-position CTR: clicks / (impressions * examination_probability)."""
        clicks = np.asarray(clicks_by_position, dtype=np.float64)
        impressions = np.asarray(impressions_by_position, dtype=np.float64)
        if clicks.shape != impressions.shape or clicks.shape != self.examination.shape:
            raise ValueError("clicks, impressions and examination must have equal lengths")
        if np.any(clicks < 0) or np.any(impressions <= 0):
            raise ValueError("clicks must be >= 0 and impressions must be > 0")
        return (clicks / impressions) / self.examination

    def adjusted_ndcg(
        self,
        relevances_by_position: Sequence[float] | np.ndarray,
        positions: Sequence[int] | np.ndarray,
        k: int = 10,
    ) -> float:
        """Position-debiased NDCG proxy: relevance weighted by 1/examination at logged positions."""
        rel = np.asarray(relevances_by_position, dtype=np.float64)
        pos = np.asarray(positions, dtype=np.int64)
        if rel.shape != pos.shape:
            raise ValueError("relevances and positions must have equal lengths")
        weights = self.ipw_weights(pos)
        # Reorder by debiased relevance for a stable top-k estimate.
        order = np.argsort(-(rel * weights))
        return ndcg_at_k((rel * weights)[order].tolist(), k=k)


def fit_position_bias_model(
    clicks_by_position: Sequence[float] | np.ndarray,
    impressions_by_position: Sequence[float] | np.ndarray,
    *,
    p_min: float = 0.05,
    smoothing: float = 1.0,
) -> PositionBiasModel:
    """Estimate relative examination propensity from aggregate position CTRs."""
    clicks = np.asarray(clicks_by_position, dtype=np.float64)
    impressions = np.asarray(impressions_by_position, dtype=np.float64)
    if clicks.ndim != 1 or clicks.shape != impressions.shape or len(clicks) == 0:
        raise ValueError("clicks and impressions must be equal-length 1-D arrays")
    if np.any(clicks < 0) or np.any(clicks > impressions) or np.any(impressions <= 0):
        raise ValueError("Require 0 <= clicks <= impressions and impressions > 0")
    ctr = (clicks + smoothing) / (impressions + smoothing)
    normalized = ctr / max(1e-12, float(np.max(ctr)))
    return PositionBiasModel(examination=np.clip(normalized, p_min, 1.0), p_min=p_min)
