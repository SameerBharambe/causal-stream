"""Deterministic collaborative-filtering baselines for offline evaluation.

Two research/offline baselines implement the comparison methods requested by
the release-readiness programme:

* :class:`ImplicitALS` — implicit-feedback alternating least squares following
  Hu, Koren & Volinsky (2008), with confidence ``c = 1 + alpha * x`` and L2
  regularization. It supports fitted user factors, fold-in scoring from a
  history vector, item/user factor serialization and deterministic seeds.
* :class:`UserKNNIndex` — sparse user-based k-nearest-neighbour scoring over a
  binary user-item matrix with cosine, Jaccard or IDF-weighted cosine
  similarity and deterministic top-k tie breaking.

Leakage and scope rules
-----------------------
Both classes consume **training interactions only**. They never accept labels,
held-out truth or timestamps, so the caller owns temporal splitting, cutoff
enforcement (``event_ts <= as_of_ts``) and item-id mapping. They are offline
baseline contracts for the advanced uplift runner, not a promoted production
serving path; no runtime dependency beyond NumPy is required (SciPy sparse is
used only as an optional accelerator when it is already installed).
"""

from __future__ import annotations

import importlib
import io
import json
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["ImplicitALS", "UserKNNIndex"]

_ALS_FORMAT = "causalstream.implicit_als.v1"
_SIMILARITIES = ("cosine", "jaccard", "tfidf")
_MAX_FACTORS = 512
_MAX_ITERATIONS = 500


def _positive_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} must be >= 1")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _non_negative_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _finite_float(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not np.isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return number


def _index_array(values: Any, name: str, *, upper: int | None = None) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1-D sequence")
    if raw.size == 0:
        array = np.zeros(0, dtype=np.int64)
    elif raw.dtype.kind in {"i", "u"}:
        array = raw.astype(np.int64, copy=False)
    elif raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)) or not np.all(np.equal(raw, np.floor(raw))):
            raise ValueError(f"{name} must contain integer-valued indices")
        array = raw.astype(np.int64)
    else:
        raise ValueError(f"{name} must contain integer-valued indices")
    if array.size and bool(np.any(array < 0)):
        raise ValueError(f"{name} must be non-negative")
    if upper is not None and array.size and bool(np.any(array >= upper)):
        raise ValueError(f"{name} must be in [0, {upper})")
    return array


def _pair_statistics(
    user_indices: Any,
    item_indices: Any,
    n_users: int,
    n_items: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted unique user ids, item ids and duplicate counts."""
    users = _index_array(user_indices, "user_indices", upper=n_users)
    items = _index_array(item_indices, "item_indices", upper=n_items)
    if len(users) != len(items):
        raise ValueError("user_indices and item_indices must have equal length")
    if len(users) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=np.int64)
    keys = users * np.int64(n_items) + items
    unique_keys, counts = np.unique(keys, return_counts=True)
    return unique_keys // n_items, unique_keys % n_items, counts.astype(np.int64)


def _group_rows(keys: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Return CSR-style indptr and the stable sort order grouping ``keys``."""
    counts = np.bincount(keys, minlength=n_rows) if len(keys) else np.zeros(n_rows, dtype=int)
    indptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    order = np.argsort(keys, kind="stable") if len(keys) else np.zeros(0, dtype=np.int64)
    return indptr.astype(np.int64), order.astype(np.int64)


def _factor_matrix(value: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 2-D array") from exc
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if array.shape[1] > _MAX_FACTORS:
        raise ValueError(f"{name} must have at most {_MAX_FACTORS} factors")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _solve_user_factor(
    item_factors: np.ndarray,
    item_ids: np.ndarray,
    confidences: np.ndarray,
    *,
    regularization: float,
    item_gram: np.ndarray | None = None,
) -> np.ndarray:
    """Solve one ALS user subproblem for unique item ids and confidences."""
    factors = int(item_factors.shape[1])
    if len(item_ids) == 0:
        return np.zeros(factors, dtype=np.float64)
    gram = item_factors.T @ item_factors if item_gram is None else item_gram
    rows = item_factors[item_ids]
    delta = confidences - 1.0
    matrix = gram + (rows.T * delta) @ rows + regularization * np.eye(factors)
    rhs = (rows * confidences[:, None]).sum(axis=0)
    try:
        return np.asarray(np.linalg.solve(matrix, rhs), dtype=np.float64).reshape(factors)
    except np.linalg.LinAlgError:  # pragma: no cover - only singular edge cases
        solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
        return np.asarray(solution, dtype=np.float64).reshape(factors)


def _top_recommendations(
    scores: np.ndarray,
    *,
    exclude_ids: Iterable[int] | None,
    k: int,
    positive_only: bool,
) -> list[tuple[int, float]]:
    if exclude_ids is None:
        excluded = np.zeros(0, dtype=np.int64)
    else:
        if isinstance(exclude_ids, (str, bytes)):
            raise ValueError("exclude_ids must be an iterable of item ids")
        try:
            excluded = _index_array(list(exclude_ids), "exclude_ids")
        except TypeError as exc:
            raise ValueError("exclude_ids must be an iterable of item ids") from exc
        if excluded.size and bool(np.any(excluded >= len(scores))):
            raise ValueError("exclude_ids must be inside the item range")
    adjusted = np.asarray(scores, dtype=np.float64).copy()
    if excluded.size:
        adjusted[excluded] = -np.inf
    mask = np.isfinite(adjusted)
    if positive_only:
        mask &= adjusted > 0.0
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        return []
    order = np.lexsort((candidates, -adjusted[candidates]))[:k]
    return [(int(candidates[index]), float(adjusted[candidates[index]])) for index in order]


def _merge_history(
    history_items: Any,
    weights: Sequence[float] | np.ndarray | None,
    n_items: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unique history item ids and non-negative weights (duplicates summed)."""
    items = _index_array(history_items, "history_items", upper=n_items)
    if weights is None:
        unique, counts = np.unique(items, return_counts=True)
        return unique.astype(np.int64), counts.astype(np.float64)
    raw_weights = np.asarray(weights, dtype=np.float64)
    if raw_weights.ndim != 1 or len(raw_weights) != len(items):
        raise ValueError("weights must be a 1-D sequence matching history_items")
    if not np.all(np.isfinite(raw_weights)) or bool(np.any(raw_weights < 0.0)):
        raise ValueError("weights must be finite and non-negative")
    if len(items) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    unique, inverse = np.unique(items, return_inverse=True)
    aggregated = np.bincount(inverse, weights=raw_weights, minlength=len(unique)).astype(np.float64)
    return unique.astype(np.int64), aggregated


class ImplicitALS:
    """Deterministic implicit-feedback ALS with confidence weighting.

    Preference ``x_ui`` is binary for observed training pairs (duplicate pairs
    increase confidence via ``c = 1 + alpha * count``). Each alternating step
    solves ``(Y^T Y + Y_I^T (C_u - I) Y_I + lambda I) x_u = Y_I^T C_u 1`` and the
    symmetric item update. ``score_user`` returns a dense item score vector;
    ``recommend`` resolves exclusions and deterministic ``(-score, item_id)``
    ties. No held-out label or timestamp is accepted by this class.
    """

    def __init__(
        self,
        user_factors: Any,
        item_factors: Any,
        *,
        alpha: float = 1.0,
        regularization: float = 0.1,
        iterations: int = 0,
        seed: int = 0,
    ) -> None:
        users = _factor_matrix(user_factors, "user_factors")
        items = _factor_matrix(item_factors, "item_factors")
        if users.shape[1] != items.shape[1]:
            raise ValueError("user_factors and item_factors must have the same factor count")
        self.user_factors = users
        self.item_factors = items
        self.factors = int(users.shape[1])
        self.alpha = _finite_float(alpha, "alpha")
        self.regularization = _finite_float(regularization, "regularization")
        self.iterations = _non_negative_int(iterations, "iterations", maximum=_MAX_ITERATIONS)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        self.seed = int(seed)

    @property
    def n_users(self) -> int:
        return int(self.user_factors.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.item_factors.shape[0])

    @classmethod
    def fit(
        cls,
        user_indices: Any,
        item_indices: Any,
        n_users: int,
        n_items: int,
        *,
        factors: int = 16,
        iterations: int = 8,
        alpha: float = 1.0,
        regularization: float = 0.1,
        seed: int = 42,
    ) -> ImplicitALS:
        """Fit factors from training interactions only (no labels or timestamps)."""
        n_u = _positive_int(n_users, "n_users")
        n_i = _positive_int(n_items, "n_items")
        dim = _positive_int(factors, "factors", maximum=_MAX_FACTORS)
        steps = _non_negative_int(iterations, "iterations", maximum=_MAX_ITERATIONS)
        alpha_value = _finite_float(alpha, "alpha")
        reg = _finite_float(regularization, "regularization")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        users, items, counts = _pair_statistics(user_indices, item_indices, n_u, n_i)
        user_indptr, user_order = _group_rows(users, n_u)
        user_items = items[user_order]
        user_conf = 1.0 + alpha_value * counts[user_order].astype(np.float64)
        item_indptr, item_order = _group_rows(items, n_i)
        item_users = users[item_order]
        item_conf = 1.0 + alpha_value * counts[item_order].astype(np.float64)

        rng = np.random.default_rng(int(seed))
        user_factors = rng.normal(0.0, 0.1, size=(n_u, dim)).astype(np.float64)
        item_factors = rng.normal(0.0, 0.1, size=(n_i, dim)).astype(np.float64)
        for _ in range(steps):
            item_gram = item_factors.T @ item_factors
            for user in range(n_u):
                start, stop = int(user_indptr[user]), int(user_indptr[user + 1])
                if start == stop:
                    user_factors[user] = 0.0
                    continue
                user_factors[user] = _solve_user_factor(
                    item_factors,
                    user_items[start:stop],
                    user_conf[start:stop],
                    regularization=reg,
                    item_gram=item_gram,
                )
            user_gram = user_factors.T @ user_factors
            for item in range(n_i):
                start, stop = int(item_indptr[item]), int(item_indptr[item + 1])
                if start == stop:
                    item_factors[item] = 0.0
                    continue
                item_factors[item] = _solve_user_factor(
                    user_factors,
                    item_users[start:stop],
                    item_conf[start:stop],
                    regularization=reg,
                    item_gram=user_gram,
                )
        return cls(
            user_factors,
            item_factors,
            alpha=alpha_value,
            regularization=reg,
            iterations=steps,
            seed=int(seed),
        )

    def _fold_in_factor(
        self,
        history_items: Any,
        weights: Sequence[float] | np.ndarray | None,
    ) -> np.ndarray:
        unique_items, aggregated = _merge_history(history_items, weights, self.n_items)
        if len(unique_items) == 0:
            return np.zeros(self.factors, dtype=np.float64)
        confidences = 1.0 + self.alpha * aggregated
        return _solve_user_factor(
            self.item_factors,
            unique_items,
            confidences,
            regularization=self.regularization,
        )

    def score_user(
        self,
        *,
        user_id: int | None = None,
        history_items: Any | None = None,
        weights: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return dense item scores from a fitted user factor or fold-in history."""
        if history_items is not None:
            factor = self._fold_in_factor(history_items, weights)
            return np.asarray(factor @ self.item_factors.T, dtype=np.float64).reshape(self.n_items)
        if weights is not None:
            raise ValueError("weights requires history_items")
        if user_id is None:
            raise ValueError("user_id or history_items is required")
        if isinstance(user_id, bool) or not isinstance(user_id, (int, np.integer)):
            raise ValueError("user_id must be an integer")
        index = int(user_id)
        if index < 0 or index >= self.n_users:
            raise ValueError(f"user_id must be in [0, {self.n_users})")
        return np.asarray(self.user_factors[index] @ self.item_factors.T, dtype=np.float64).reshape(
            self.n_items
        )

    def recommend(
        self,
        *,
        user_id: int | None = None,
        history_items: Any | None = None,
        weights: Sequence[float] | np.ndarray | None = None,
        exclude_ids: Iterable[int] | None = None,
        k: int = 10,
    ) -> list[tuple[int, float]]:
        """Return the top-k non-excluded items ordered by score then item id."""
        top_k = _positive_int(k, "k")
        excluded: set[int] = set()
        if exclude_ids is not None:
            if isinstance(exclude_ids, (str, bytes)):
                raise ValueError("exclude_ids must be an iterable of item ids")
            try:
                excluded.update(
                    int(item) for item in _index_array(list(exclude_ids), "exclude_ids").tolist()
                )
            except TypeError as exc:
                raise ValueError("exclude_ids must be an iterable of item ids") from exc
        if history_items is not None:
            seen = _index_array(history_items, "history_items", upper=self.n_items)
            if user_id is None:
                unique_items, _ = _merge_history(history_items, weights, self.n_items)
                if len(unique_items) == 0:
                    return []
            excluded.update(int(item) for item in seen.tolist())
        elif user_id is None:
            raise ValueError("user_id or history_items is required")
        scores = self.score_user(user_id=user_id, history_items=history_items, weights=weights)
        return _top_recommendations(
            scores,
            exclude_ids=excluded if excluded else None,
            k=top_k,
            positive_only=False,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation (use ``to_bytes`` for large models)."""
        return {
            "format": _ALS_FORMAT,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "factors": self.factors,
            "alpha": self.alpha,
            "regularization": self.regularization,
            "iterations": self.iterations,
            "seed": self.seed,
            "user_factors": self.user_factors.tolist(),
            "item_factors": self.item_factors.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ImplicitALS:
        """Rebuild a model from ``to_dict`` output after validating the header."""
        if not isinstance(payload, Mapping):
            raise ValueError("ALS payload must be a mapping")
        if payload.get("format") != _ALS_FORMAT:
            raise ValueError("unsupported ALS model format")
        user_factors = _factor_matrix(payload.get("user_factors"), "user_factors")
        item_factors = _factor_matrix(payload.get("item_factors"), "item_factors")
        try:
            header_matches = (
                int(payload.get("n_users", -1)) == user_factors.shape[0]
                and int(payload.get("n_items", -1)) == item_factors.shape[0]
                and int(payload.get("factors", -1)) == user_factors.shape[1]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("ALS payload header is invalid") from exc
        if not header_matches:
            raise ValueError("ALS payload header does not match factor shapes")
        return cls(
            user_factors,
            item_factors,
            alpha=payload.get("alpha", 1.0),
            regularization=payload.get("regularization", 0.1),
            iterations=payload.get("iterations", 0),
            seed=payload.get("seed", 0),
        )

    def to_bytes(self) -> bytes:
        """Serialize the model to a compressed NPZ payload with a JSON header."""
        header = {
            "format": _ALS_FORMAT,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "factors": self.factors,
            "alpha": self.alpha,
            "regularization": self.regularization,
            "iterations": self.iterations,
            "seed": self.seed,
        }
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            header=np.asarray(json.dumps(header, sort_keys=True)),
            user_factors=self.user_factors,
            item_factors=self.item_factors,
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, payload: bytes) -> ImplicitALS:
        """Rebuild and validate a model from ``to_bytes`` output."""
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise ValueError("ALS payload must be non-empty bytes")
        try:
            with np.load(io.BytesIO(bytes(payload)), allow_pickle=False) as data:
                header_raw = data["header"]
                header = json.loads(str(np.asarray(header_raw).item()))
                user_factors = data["user_factors"]
                item_factors = data["item_factors"]
        except (
            KeyError,
            OSError,
            ValueError,
            TypeError,
            EOFError,
            zipfile.BadZipFile,
        ) as exc:
            raise ValueError(f"invalid ALS payload: {exc}") from exc
        if not isinstance(header, dict) or header.get("format") != _ALS_FORMAT:
            raise ValueError("unsupported ALS model format")
        users = _factor_matrix(user_factors, "user_factors")
        items = _factor_matrix(item_factors, "item_factors")
        try:
            header_matches = (
                int(header.get("n_users", -1)) == users.shape[0]
                and int(header.get("n_items", -1)) == items.shape[0]
                and int(header.get("factors", -1)) == users.shape[1]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("ALS payload header is invalid") from exc
        if not header_matches:
            raise ValueError("ALS payload header does not match factor shapes")
        return cls(
            users,
            items,
            alpha=header.get("alpha", 1.0),
            regularization=header.get("regularization", 0.1),
            iterations=header.get("iterations", 0),
            seed=header.get("seed", 0),
        )


def _load_scipy_sparse() -> Any:
    """Import SciPy sparse lazily; return ``None`` when it is not installed."""
    try:
        return importlib.import_module("scipy.sparse")
    except Exception:  # pragma: no cover - exercised only without SciPy
        return None


class UserKNNIndex:
    """Sparse user-based k-nearest-neighbour retrieval index.

    Training pairs form a binary user-item matrix (duplicate pairs are
    deduplicated). ``similarity`` is one of:

    * ``cosine`` — ``|I_u ∩ I_q| / (|I_u|^0.5 |I_q|^0.5)`` over unique items;
    * ``jaccard`` — ``|I_u ∩ I_q| / |I_u ∪ I_q|``;
    * ``tfidf`` — cosine similarity over IDF-weighted binary item vectors
      (``idf = log((1 + n_users) / (1 + df)) + 1``).

    Candidate item scores sum neighbour similarity over training users who
    interacted with the item (no labels used). ``recommend`` returns only items
    with strictly positive evidence after exclusion. SciPy sparse accelerates
    scoring when installed; an equivalent pure-NumPy path is always available.
    """

    def __init__(
        self,
        *,
        n_users: int,
        n_items: int,
        similarity: str,
        user_indptr: np.ndarray,
        user_items: np.ndarray,
        user_data: np.ndarray,
        item_indptr: np.ndarray,
        item_users: np.ndarray,
        item_data: np.ndarray,
        user_norm: np.ndarray,
    ) -> None:
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.similarity = similarity
        self._user_indptr = user_indptr
        self._user_items = user_items
        self._user_data = user_data
        self._item_indptr = item_indptr
        self._item_users = item_users
        self._item_data = item_data
        self._user_norm = user_norm
        self.n_interactions = int(len(user_items))
        self._csr: Any = None
        sparse = _load_scipy_sparse()
        self._sparse: Any = sparse
        if sparse is not None:
            self._csr = sparse.csr_matrix(
                (user_data, user_items, user_indptr),
                shape=(self.n_users, self.n_items),
                dtype=np.float64,
            )
            self._csr.sum_duplicates()

    @property
    def has_scipy_acceleration(self) -> bool:
        """Return whether scoring uses the optional SciPy sparse accelerator."""
        return self._csr is not None

    @classmethod
    def fit(
        cls,
        user_indices: Any,
        item_indices: Any,
        n_users: int,
        n_items: int,
        *,
        similarity: str = "cosine",
    ) -> UserKNNIndex:
        """Build a deterministic user-kNN index from training pairs only."""
        n_u = _positive_int(n_users, "n_users")
        n_i = _positive_int(n_items, "n_items")
        mode = str(similarity).strip().lower()
        if mode not in _SIMILARITIES:
            raise ValueError(f"similarity must be one of {_SIMILARITIES}")
        users, items, _counts = _pair_statistics(user_indices, item_indices, n_u, n_i)
        if mode == "tfidf":
            df = np.bincount(items, minlength=n_i).astype(np.float64)
            idf = np.log((1.0 + n_u) / (1.0 + df)) + 1.0
            weights = idf[items]
        else:
            weights = np.ones(len(items), dtype=np.float64)
        user_indptr, _ = _group_rows(users, n_u)
        item_indptr, item_order = _group_rows(items, n_i)
        if mode == "jaccard":
            user_norm = np.bincount(users, minlength=n_u).astype(np.float64)
        else:
            user_norm = np.sqrt(
                np.bincount(users, weights=weights * weights, minlength=n_u)
            ).astype(np.float64)
        return cls(
            n_users=n_u,
            n_items=n_i,
            similarity=mode,
            user_indptr=user_indptr,
            user_items=items,
            user_data=weights,
            item_indptr=item_indptr,
            item_users=users[item_order],
            item_data=weights[item_order],
            user_norm=user_norm,
        )

    def _similarities(self, query_items: np.ndarray, query_weights: np.ndarray) -> np.ndarray:
        similarities = np.zeros(self.n_users, dtype=np.float64)
        if len(query_items) == 0 or self.n_interactions == 0:
            return similarities
        if self._csr is not None:
            sparse = self._sparse
            query = sparse.csr_matrix(
                (query_weights, (np.zeros(len(query_items), dtype=np.int64), query_items)),
                shape=(1, self.n_items),
                dtype=np.float64,
            )
            dot = np.asarray((self._csr @ query.T).todense()).reshape(self.n_users)
            if self.similarity == "jaccard":
                denominator = self._user_norm + len(query_items) - dot
                return np.divide(dot, denominator, out=similarities, where=denominator > 0.0)
            query_norm = float(np.sqrt(np.sum(query_weights * query_weights)))
            denominator = self._user_norm * query_norm
            return np.divide(dot, denominator, out=similarities, where=denominator > 1e-12)
        dot_map: dict[int, float] = {}
        for item, weight in zip(query_items.tolist(), query_weights.tolist(), strict=True):
            start, stop = int(self._item_indptr[item]), int(self._item_indptr[item + 1])
            for user, user_weight in zip(
                self._item_users[start:stop].tolist(),
                self._item_data[start:stop].tolist(),
                strict=True,
            ):
                dot_map[user] = dot_map.get(user, 0.0) + float(weight) * float(user_weight)
        query_norm = float(np.sqrt(np.sum(query_weights * query_weights)))
        for user, overlap in dot_map.items():
            if self.similarity == "jaccard":
                denominator = float(self._user_norm[user]) + len(query_items) - overlap
                similarities[user] = overlap / denominator if denominator > 0.0 else 0.0
            else:
                denominator = float(self._user_norm[user]) * query_norm
                similarities[user] = overlap / denominator if denominator > 1e-12 else 0.0
        return similarities

    def score_user(self, history_items: Any) -> np.ndarray:
        """Return dense item scores from a user's history items (labels not used)."""
        query_items, _aggregated = _merge_history(history_items, None, self.n_items)
        if len(query_items) == 0 or self.n_interactions == 0:
            return np.zeros(self.n_items, dtype=np.float64)
        if self.similarity == "tfidf":
            df = np.bincount(self._item_users, minlength=self.n_items).astype(np.float64)
            idf = np.log((1.0 + self.n_users) / (1.0 + df)) + 1.0
            query_weights = idf[query_items]
        else:
            query_weights = np.ones(len(query_items), dtype=np.float64)
        similarities = self._similarities(query_items, query_weights)
        if not np.any(similarities > 0.0):
            return np.zeros(self.n_items, dtype=np.float64)
        if self._csr is not None:
            scores = np.asarray(self._csr.T @ similarities, dtype=np.float64).reshape(self.n_items)
            return scores
        scores = np.zeros(self.n_items, dtype=np.float64)
        for user in np.flatnonzero(similarities > 0.0).tolist():
            similarity = float(similarities[user])
            start, stop = int(self._user_indptr[user]), int(self._user_indptr[user + 1])
            for item, weight in zip(
                self._user_items[start:stop].tolist(),
                self._user_data[start:stop].tolist(),
                strict=True,
            ):
                scores[item] += similarity * float(weight)
        return scores

    def recommend(
        self,
        history_items: Any,
        *,
        exclude_ids: Iterable[int] | None = None,
        k: int = 10,
    ) -> list[tuple[int, float]]:
        """Return top-k items with positive neighbour evidence, tie-broken by item id."""
        top_k = _positive_int(k, "k")
        excluded: set[int] = set()
        if exclude_ids is not None:
            if isinstance(exclude_ids, (str, bytes)):
                raise ValueError("exclude_ids must be an iterable of item ids")
            try:
                excluded.update(
                    int(item) for item in _index_array(list(exclude_ids), "exclude_ids").tolist()
                )
            except TypeError as exc:
                raise ValueError("exclude_ids must be an iterable of item ids") from exc
        seen = _index_array(history_items, "history_items", upper=self.n_items)
        excluded.update(int(item) for item in seen.tolist())
        scores = self.score_user(history_items)
        return _top_recommendations(
            scores,
            exclude_ids=excluded if excluded else None,
            k=top_k,
            positive_only=True,
        )
