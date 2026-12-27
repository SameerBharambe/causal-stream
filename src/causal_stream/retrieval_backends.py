"""Pluggable retrieval backends and versioned offline retrieval-index artifacts.

Production core depends only on NumPy. FAISS is an optional backend: it is
imported lazily and never required for the default exact backend. Offline
builders (research harness) create ``RetrievalIndexArtifact`` files; serving
loads them read-only and exposes version/freshness metadata for diagnostics.
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "EmbeddingBackend",
    "ExactEmbeddingBackend",
    "FaissEmbeddingBackend",
    "RetrievalIndexArtifact",
    "build_retrieval_index",
    "reciprocal_rank_fusion",
]

INDEX_FORMAT = "causalstream.retrieval_index.v1"


def _as_1d(array: Any, name: str, *, dtype: Any = np.float64) -> np.ndarray:
    arr = np.asarray(array, dtype=dtype)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    return arr


def _validate_csr(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, n_rows: int, name: str
) -> None:
    if len(indptr) != n_rows + 1:
        raise ValueError(f"{name} indptr length must equal n_items + 1")
    if indptr[0] != 0 or indptr[-1] != len(indices) or indptr[-1] != len(data):
        raise ValueError(f"{name} CSR arrays are inconsistent")
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= n_rows):
        raise ValueError(f"{name} neighbor index outside [0, n_items)")
    if len(data) and (not np.all(np.isfinite(data)) or np.any(data < 0.0)):
        raise ValueError(f"{name} weights must be finite and non-negative")
    if np.any(np.diff(indptr) < 0):
        raise ValueError(f"{name} indptr must be non-decreasing")


@dataclass(frozen=True)
class RetrievalIndexArtifact:
    """Content-addressed offline retrieval index consumed by ``RecommendationEngine``.

    Scores are only built from training-stage data by the offline builder.
    ``item_*`` stores symmetric item-item similarity rows; ``transition_*``
    stores directed sequential transition weights.
    """

    item_ids: np.ndarray
    popularity: np.ndarray
    time_popularity: np.ndarray
    item_indptr: np.ndarray
    item_indices: np.ndarray
    item_data: np.ndarray
    transition_indptr: np.ndarray
    transition_indices: np.ndarray
    transition_data: np.ndarray
    version: str = "unversioned"
    backend: str = "numpy_csr"
    built_at: float = 0.0
    source_sha256: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    _id_to_pos: dict[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        item_ids = _as_1d(self.item_ids, "item_ids", dtype=np.int64)
        n = len(item_ids)
        if n == 0:
            raise ValueError("retrieval index must contain at least one item")
        if int(item_ids.min()) < 0 or len(np.unique(item_ids)) != n:
            raise ValueError("item_ids must be unique non-negative integers")
        pop = _as_1d(self.popularity, "popularity")
        tpop = _as_1d(self.time_popularity, "time_popularity")
        if len(pop) != n or len(tpop) != n:
            raise ValueError("popularity arrays must match item_ids length")
        for name, arr in (("popularity", pop), ("time_popularity", tpop)):
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        indptr = _as_1d(self.item_indptr, "item_indptr", dtype=np.int64)
        indices = _as_1d(self.item_indices, "item_indices", dtype=np.int64)
        data = _as_1d(self.item_data, "item_data")
        _validate_csr(indptr, indices, data, n, "item")
        t_indptr = _as_1d(self.transition_indptr, "transition_indptr", dtype=np.int64)
        t_indices = _as_1d(self.transition_indices, "transition_indices", dtype=np.int64)
        t_data = _as_1d(self.transition_data, "transition_data")
        _validate_csr(t_indptr, t_indices, t_data, n, "transition")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string")
        if self.built_at < 0.0 or not np.isfinite(self.built_at):
            raise ValueError("built_at must be finite and non-negative")
        object.__setattr__(self, "item_ids", item_ids)
        object.__setattr__(self, "popularity", pop)
        object.__setattr__(self, "time_popularity", tpop)
        object.__setattr__(self, "item_indptr", indptr)
        object.__setattr__(self, "item_indices", indices)
        object.__setattr__(self, "item_data", data)
        object.__setattr__(self, "transition_indptr", t_indptr)
        object.__setattr__(self, "transition_indices", t_indices)
        object.__setattr__(self, "transition_data", t_data)
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(
            self, "_id_to_pos", {int(item): pos for pos, item in enumerate(item_ids.tolist())}
        )

    @property
    def n_items(self) -> int:
        return int(len(self.item_ids))

    @property
    def item_ids_list(self) -> list[int]:
        return [int(x) for x in self.item_ids.tolist()]

    def position(self, item_id: int) -> int | None:
        return self._id_to_pos.get(int(item_id))

    def health(self, *, now: float | None = None) -> dict[str, Any]:
        """Return index identity and freshness diagnostics (no fabricated values)."""
        current = time.time() if now is None else float(now)
        age = max(0.0, current - self.built_at) if self.built_at > 0.0 else None
        return {
            "format": INDEX_FORMAT,
            "version": self.version,
            "backend": self.backend,
            "n_items": self.n_items,
            "item_item_edges": int(len(self.item_indices)),
            "transition_edges": int(len(self.transition_indices)),
            "built_at": self.built_at if self.built_at > 0.0 else None,
            "age_seconds": age,
            "source_sha256": self.source_sha256,
            "metadata": dict(self.metadata),
        }

    def _row(
        self, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, item_id: int
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = self._id_to_pos.get(int(item_id))
        if pos is None:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        start, stop = int(indptr[pos]), int(indptr[pos + 1])
        return indices[start:stop], data[start:stop]

    def item_neighbors(self, item_id: int) -> list[tuple[int, float]]:
        """Return similar item ids and weights for one item id."""
        idx, weights = self._row(self.item_indptr, self.item_indices, self.item_data, item_id)
        return [(int(self.item_ids[int(i)]), float(w)) for i, w in zip(idx, weights, strict=True)]

    def transition_neighbors(self, item_id: int) -> list[tuple[int, float]]:
        """Return next-item transition targets and weights for one item id."""
        idx, weights = self._row(
            self.transition_indptr, self.transition_indices, self.transition_data, item_id
        )
        return [(int(self.item_ids[int(i)]), float(w)) for i, w in zip(idx, weights, strict=True)]

    def ranked_popularity(
        self, *, time_aware: bool = False, eligible_ids: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        """Return items ordered by (time-aware) popularity, ties broken by item id."""
        values = self.time_popularity if time_aware else self.popularity
        if eligible_ids is None:
            mask = np.ones(self.n_items, dtype=bool)
        else:
            allowed = {int(x) for x in eligible_ids}
            mask = np.fromiter(
                (int(item) in allowed for item in self.item_ids.tolist()),
                dtype=bool,
                count=self.n_items,
            )
        positions = np.flatnonzero(mask)
        order = sorted(positions.tolist(), key=lambda p: (-float(values[p]), int(self.item_ids[p])))
        return [(int(self.item_ids[p]), float(values[p])) for p in order]

    def score_from_seeds(
        self,
        seed_weights: Mapping[int, float],
        *,
        eligible_ids: Iterable[int] | None = None,
        kind: str = "item",
        exclude_seeds: bool = True,
    ) -> list[tuple[int, float]]:
        """Accumulate neighbour or transition weights from weighted seed items."""
        if kind not in {"item", "transition"}:
            raise ValueError("kind must be 'item' or 'transition'")
        if kind == "item":
            indptr, indices, data = self.item_indptr, self.item_indices, self.item_data
        else:
            indptr, indices, data = (
                self.transition_indptr,
                self.transition_indices,
                self.transition_data,
            )
        allowed: set[int] | None = None if eligible_ids is None else {int(x) for x in eligible_ids}
        scores: dict[int, float] = {}
        seeds = {int(k) for k in seed_weights}
        for seed, weight in seed_weights.items():
            if not np.isfinite(weight) or float(weight) <= 0.0:
                continue
            pos = self._id_to_pos.get(int(seed))
            if pos is None:
                continue
            start, stop = int(indptr[pos]), int(indptr[pos + 1])
            for col, value in zip(
                indices[start:stop].tolist(), data[start:stop].tolist(), strict=True
            ):
                item_id = int(self.item_ids[col])
                if exclude_seeds and item_id in seeds:
                    continue
                if allowed is not None and item_id not in allowed:
                    continue
                scores[item_id] = scores.get(item_id, 0.0) + float(weight) * float(value)
        return sorted(
            ((item, score) for item, score in scores.items() if score > 0.0),
            key=lambda row: (-row[1], row[0]),
        )

    def to_bytes(self) -> bytes:
        """Return the compressed NPZ payload (header plus arrays) for persistence."""
        header = {
            "format": INDEX_FORMAT,
            "version": self.version,
            "backend": self.backend,
            "built_at": self.built_at,
            "source_sha256": self.source_sha256,
            "metadata": dict(self.metadata),
        }
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            header=np.asarray(json.dumps(header, sort_keys=True)),
            item_ids=self.item_ids,
            popularity=self.popularity,
            time_popularity=self.time_popularity,
            item_indptr=self.item_indptr,
            item_indices=self.item_indices,
            item_data=self.item_data,
            transition_indptr=self.transition_indptr,
            transition_indices=self.transition_indices,
            transition_data=self.transition_data,
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, payload: bytes) -> RetrievalIndexArtifact:
        """Rebuild and validate an artifact from a compressed NPZ payload."""
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            header = json.loads(str(data["header"].item()))
            if header.get("format") != INDEX_FORMAT:
                raise ValueError(f"unsupported retrieval index format {header.get('format')!r}")
            return cls(
                item_ids=data["item_ids"],
                popularity=data["popularity"],
                time_popularity=data["time_popularity"],
                item_indptr=data["item_indptr"],
                item_indices=data["item_indices"],
                item_data=data["item_data"],
                transition_indptr=data["transition_indptr"],
                transition_indices=data["transition_indices"],
                transition_data=data["transition_data"],
                version=str(header["version"]),
                backend=str(header.get("backend", "numpy_csr")),
                built_at=float(header.get("built_at", 0.0)),
                source_sha256=header.get("source_sha256"),
                metadata=header.get("metadata", {}),
            )

    def save(self, path: Path | str) -> Path:
        """Persist the index as a compressed NPZ plus embedded JSON metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.to_bytes())
        return target

    @classmethod
    def load(cls, path: Path | str) -> RetrievalIndexArtifact:
        """Load a saved retrieval index artifact and validate its arrays."""
        return cls.from_bytes(Path(path).read_bytes())


def _topk_csr(
    n_items: int,
    row_positions: np.ndarray,
    col_positions: np.ndarray,
    weights: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a deterministic CSR matrix keeping the top_k weighted neighbours per row."""
    if len(row_positions) == 0:
        empty_i = np.zeros(n_items + 1, dtype=np.int64)
        return empty_i, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    # Primary key row, then descending weight, then ascending neighbour id for deterministic ties.
    order = np.lexsort((col_positions, -weights, row_positions))
    rows = row_positions[order]
    cols = col_positions[order]
    vals = weights[order]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(rows)]
    rank = np.arange(len(rows)) - np.repeat(starts, ends - starts)
    keep = rank < int(top_k)
    rows = rows[keep]
    cols = cols[keep]
    vals = vals[keep]
    counts = np.bincount(rows, minlength=n_items)
    indptr = np.zeros(n_items + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)
    return indptr, cols.astype(np.int64), vals.astype(np.float64)


def build_retrieval_index(
    *,
    n_items: int,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    timestamps: np.ndarray,
    item_catalog_ids: Sequence[int] | None = None,
    cutoff: float | None = None,
    half_life_s: float = 30.0 * 86400.0,
    window: int = 1,
    top_k: int = 50,
    deduplicate_pairs: bool = True,
    version: str = "unversioned",
    source_sha256: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RetrievalIndexArtifact:
    """Build a leakage-free retrieval artifact from training interactions only.

    The artifact contains (a) count popularity, (b) half-life time-aware popularity
    relative to ``cutoff``, (c) a directed top-k sequential transition graph and
    (d) a symmetric top-k co-visitation graph for the ``item_item`` source. Pairs
    are built from each user's training history only; held-out truth must never be
    passed here. The artifact is read-only once built and round-trips through the
    existing versioned NPZ format.
    """
    if isinstance(n_items, bool) or int(n_items) < 1:
        raise ValueError("n_items must be a positive integer")
    n = int(n_items)
    if isinstance(window, bool) or int(window) < 1 or int(window) > 20:
        raise ValueError("window must be an integer in [1, 20]")
    if isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError("top_k must be a positive integer")
    if not np.isfinite(half_life_s) or float(half_life_s) <= 0.0:
        raise ValueError("half_life_s must be positive and finite")
    users = np.asarray(user_ids, dtype=np.int64).reshape(-1)
    items = np.asarray(item_ids, dtype=np.int64).reshape(-1)
    times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if not (len(users) == len(items) == len(times)):
        raise ValueError("user_ids, item_ids and timestamps must have equal length")
    if len(items) and (int(items.min()) < 0 or int(items.max()) >= n):
        raise ValueError("item_ids must be in [0, n_items)")
    if len(users) and bool(np.any(users < 0)):
        raise ValueError("user_ids must be non-negative")
    if not np.all(np.isfinite(times)):
        raise ValueError("timestamps must be finite")
    if cutoff is not None:
        if not np.isfinite(cutoff) or float(cutoff) < 0.0:
            raise ValueError("cutoff must be a finite non-negative timestamp")
        if len(times) and bool(np.any(times > float(cutoff))):
            raise ValueError("timestamps must be on or before cutoff")
    catalog_ids = (
        np.arange(n, dtype=np.int64)
        if item_catalog_ids is None
        else np.asarray(item_catalog_ids, dtype=np.int64).reshape(-1)
    )
    if (
        len(catalog_ids) != n
        or len(np.unique(catalog_ids)) != n
        or (len(catalog_ids) > 0 and bool(np.any(catalog_ids < 0)))
    ):
        raise ValueError("item_catalog_ids must contain n_items unique non-negative ids")
    counts = np.bincount(items, minlength=n).astype(np.float64) if len(items) else np.zeros(n)
    end = float(times.max()) if len(times) and cutoff is None else float(cutoff or 0.0)
    if not np.isfinite(end) or end < 0.0:
        raise ValueError("cutoff must be a finite non-negative timestamp")
    if len(items):
        decay = np.exp(-np.log(2.0) * np.maximum(0.0, end - times) / float(half_life_s))
        time_pop = np.bincount(items, weights=decay, minlength=n).astype(np.float64)
    else:
        time_pop = np.zeros(n, dtype=np.float64)
    # Group by (user, item), keep latest interaction, then order chronologically per user.
    if len(items):
        if deduplicate_pairs:
            order = np.lexsort((times, items, users))
            u_s, i_s, t_s = users[order], items[order], times[order]
            keep = np.ones(len(u_s), dtype=bool)
            keep[:-1] = (u_s[:-1] != u_s[1:]) | (i_s[:-1] != i_s[1:])
            u_s, i_s, t_s = u_s[keep], i_s[keep], t_s[keep]
            chrono = np.lexsort((i_s, t_s, u_s))
            u_s, i_s = u_s[chrono], i_s[chrono]
        else:
            chrono = np.lexsort((items, times, users))
            u_s, i_s = users[chrono], items[chrono]
        prev_parts: list[np.ndarray] = []
        next_parts: list[np.ndarray] = []
        for step in range(1, int(window) + 1):
            if len(u_s) <= step:
                break
            same_user = u_s[:-step] == u_s[step:]
            prev = i_s[:-step][same_user]
            nxt = i_s[step:][same_user]
            different = prev != nxt
            prev_parts.append(prev[different])
            next_parts.append(nxt[different])
        if prev_parts:
            prev_all = np.concatenate(prev_parts)
            next_all = np.concatenate(next_parts)
            # Inputs are positions in [0, n); CSR columns store positions and the
            # artifact maps positions to catalog ids via ``item_ids``.
            prev_pos, next_pos = prev_all, next_all
            dkey = prev_pos * n + next_pos
            d_unique, d_counts = np.unique(dkey, return_counts=True)
            t_indptr, t_indices, t_data = _topk_csr(
                n, d_unique // n, d_unique % n, d_counts.astype(np.float64), int(top_k)
            )
            lo = np.minimum(prev_pos, next_pos)
            hi = np.maximum(prev_pos, next_pos)
            ukey = lo * n + hi
            u_unique, u_counts = np.unique(ukey, return_counts=True)
            a, b = u_unique // n, u_unique % n
            u_counts_f = u_counts.astype(np.float64)
            rows_u = np.concatenate([a, b])
            cols_u = np.concatenate([b, a])
            vals_u = np.concatenate([u_counts_f, u_counts_f])
            i_indptr, i_indices, i_data = _topk_csr(n, rows_u, cols_u, vals_u, int(top_k))
        else:
            i_indptr, i_indices, i_data = _topk_csr(
                n, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), int(top_k)
            )
            t_indptr, t_indices, t_data = _topk_csr(
                n, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), int(top_k)
            )
    else:
        i_indptr, i_indices, i_data = _topk_csr(
            n, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), int(top_k)
        )
        t_indptr, t_indices, t_data = _topk_csr(
            n, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), int(top_k)
        )
    meta = {
        "builder": "causal_stream.retrieval_backends.build_retrieval_index",
        "trained_on": "training interactions only (pass held-out truth never)",
        "n_interactions": int(len(items)),
        "window": int(window),
        "top_k": int(top_k),
        "half_life_s": float(half_life_s),
        "cutoff": end,
        "deduplicated_pairs": bool(deduplicate_pairs),
    }
    if metadata:
        meta.update(dict(metadata))
    return RetrievalIndexArtifact(
        item_ids=catalog_ids,
        popularity=counts,
        time_popularity=time_pop,
        item_indptr=i_indptr,
        item_indices=i_indices,
        item_data=i_data,
        transition_indptr=t_indptr,
        transition_indices=t_indices,
        transition_data=t_data,
        version=version,
        backend="numpy_csr",
        built_at=end,
        source_sha256=source_sha256,
        metadata=meta,
    )


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Common interface for exact and approximate embedding search backends."""

    @property
    def name(self) -> str: ...

    @property
    def n_items(self) -> int: ...

    def search(
        self, query: np.ndarray, k: int, eligible_ids: Iterable[int] | None = None
    ) -> list[tuple[int, float]]: ...

    def health(self) -> dict[str, Any]: ...


def _normalize(matrix: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(1e-12, norms)


class ExactEmbeddingBackend:
    """Exact cosine search over normalized item embeddings (NumPy)."""

    def __init__(self, item_ids: Sequence[int], embeddings: np.ndarray) -> None:
        self._item_ids = np.asarray([int(x) for x in item_ids], dtype=np.int64)
        matrix = _normalize(embeddings, "embeddings")
        if len(self._item_ids) != matrix.shape[0]:
            raise ValueError("item_ids length must match embeddings rows")
        if len(np.unique(self._item_ids)) != len(self._item_ids):
            raise ValueError("item_ids must be unique")
        self._matrix = matrix
        self._positions = {int(item): pos for pos, item in enumerate(self._item_ids.tolist())}
        self._norms = np.linalg.norm(np.asarray(embeddings, dtype=np.float64), axis=1)

    @property
    def name(self) -> str:
        return "exact_numpy"

    @property
    def n_items(self) -> int:
        return int(len(self._item_ids))

    @property
    def dim(self) -> int:
        return int(self._matrix.shape[1])

    def search(
        self, query: np.ndarray, k: int, eligible_ids: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        if k <= 0 or self.n_items == 0:
            return []
        vec = np.asarray(query, dtype=np.float64).reshape(-1)
        if vec.shape[0] != self.dim:
            raise ValueError(f"query must have dimension {self.dim}")
        norm = float(np.linalg.norm(vec))
        if not np.all(np.isfinite(vec)) or norm <= 1e-12:
            return []
        sims = self._matrix @ (vec / norm)
        if eligible_ids is None:
            positions = np.arange(self.n_items)
            candidate_scores = sims
        else:
            allowed = {int(x) for x in eligible_ids}
            positions = np.asarray(
                sorted(self._positions[x] for x in allowed if x in self._positions), dtype=np.int64
            )
            if positions.size == 0:
                return []
            candidate_scores = sims[positions]
        k_eff = min(int(k), len(positions))
        if k_eff <= 0:
            return []
        if k_eff < len(positions):
            selected = np.argpartition(-candidate_scores, kth=k_eff - 1)[:k_eff]
        else:
            selected = np.arange(len(positions))
        order = sorted(
            selected.tolist(),
            key=lambda idx: (-float(candidate_scores[idx]), int(self._item_ids[positions[idx]])),
        )
        return [
            (int(self._item_ids[positions[idx]]), round(float(candidate_scores[idx]), 6))
            for idx in order
        ]

    def health(self) -> dict[str, Any]:
        return {"backend": self.name, "n_items": self.n_items, "dim": self.dim, "exact": True}


class FaissEmbeddingBackend:
    """Optional FAISS cosine (inner-product on normalized vectors) backend.

    ``index_type`` is one of ``flat``, ``ivf`` or ``hnsw``. Eligibility
    filtering is applied after retrieval with progressive over-fetch and an
    exact NumPy fallback when filters are selective.
    """

    def __init__(
        self,
        item_ids: Sequence[int],
        embeddings: np.ndarray,
        *,
        index_type: str = "flat",
        nlist: int = 64,
        hnsw_m: int = 16,
        seed: int = 42,
    ) -> None:
        try:
            import faiss
        except Exception as exc:  # pragma: no cover - exercised only without faiss
            raise RuntimeError("FAISS backend requires the optional 'faiss-cpu' package") from exc
        self._faiss = faiss
        self._item_ids = np.asarray([int(x) for x in item_ids], dtype=np.int64)
        if index_type not in {"flat", "ivf", "hnsw"}:
            raise ValueError("index_type must be 'flat', 'ivf' or 'hnsw'")
        raw = np.asarray(embeddings, dtype=np.float32)
        matrix = np.ascontiguousarray(_normalize(raw, "embeddings").astype(np.float32))
        if len(self._item_ids) != matrix.shape[0]:
            raise ValueError("item_ids length must match embeddings rows")
        if len(np.unique(self._item_ids)) != len(self._item_ids):
            raise ValueError("item_ids must be unique")
        dim = int(matrix.shape[1])
        index: Any
        if index_type == "flat":
            index = faiss.IndexFlatIP(dim)
        elif index_type == "ivf":
            lists = max(1, min(int(nlist), self.n_items))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, lists, faiss.METRIC_INNER_PRODUCT)
            index.train(matrix)
            index.nprobe = min(lists, 8)
        else:
            index = faiss.IndexHNSWFlat(dim, int(hnsw_m), faiss.METRIC_INNER_PRODUCT)
        index.add(matrix)
        self._index = index
        self._index_type = index_type
        self._dim = dim
        self._positions = {int(item): pos for pos, item in enumerate(self._item_ids.tolist())}
        self._exact = ExactEmbeddingBackend(item_ids, matrix)

    @classmethod
    def available(cls) -> bool:
        try:
            import faiss  # noqa: F401
        except Exception:
            return False
        return True

    @property
    def name(self) -> str:
        return f"faiss:{self._index_type}"

    @property
    def n_items(self) -> int:
        return int(len(self._item_ids))

    @property
    def dim(self) -> int:
        return self._dim

    def search(
        self, query: np.ndarray, k: int, eligible_ids: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        if k <= 0 or self.n_items == 0:
            return []
        vec = np.asarray(query, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self._dim:
            raise ValueError(f"query must have dimension {self._dim}")
        norm = float(np.linalg.norm(vec))
        if not np.all(np.isfinite(vec)) or norm <= 1e-12:
            return []
        vec = np.ascontiguousarray((vec / norm).reshape(1, -1))
        allowed = None if eligible_ids is None else {int(x) for x in eligible_ids}
        if allowed is not None and not allowed:
            return []
        target = min(int(k), self.n_items)
        if allowed is None or len(allowed) > self.n_items // 2:
            fetch = min(self.n_items, max(target * 4, target + 32))
        else:
            fetch = self.n_items
        fetch = min(self.n_items, fetch)
        distances, indices = self._index.search(vec, fetch)
        out: list[tuple[int, float]] = []
        seen: set[int] = set()
        for pos, score in zip(indices[0].tolist(), distances[0].tolist(), strict=True):
            if pos < 0:
                continue
            item_id = int(self._item_ids[pos])
            if item_id in seen:
                continue
            if allowed is not None and item_id not in allowed:
                continue
            seen.add(item_id)
            out.append((item_id, round(float(score), 6)))
            if len(out) >= target:
                return out
        if allowed is not None and len(out) < target and fetch < self.n_items:
            # Rare selective filter on ANN: exact fallback preserves eligibility guarantees.
            return self._exact.search(query, k, eligible_ids)
        return out

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "n_items": self.n_items,
            "dim": self.dim,
            "exact": self._index_type == "flat",
            "faiss_version": getattr(self._faiss, "__version__", "unknown"),
        }


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[int]],
    *,
    weights: Mapping[str, float] | None = None,
    k: int = 60,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Weighted reciprocal-rank fusion with source attribution per candidate."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[int, float] = {}
    sources: dict[int, dict[str, float]] = {}
    for source, items in ranked_lists.items():
        weight = 1.0 if weights is None else float(weights.get(source, 1.0))
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError("fusion weights must be finite and non-negative")
        seen: set[int] = set()
        unique_rank = 0
        for item in items:
            item_id = int(item)
            if item_id in seen:
                continue
            seen.add(item_id)
            unique_rank += 1
            contribution = weight / (k + unique_rank)
            scores[item_id] = scores.get(item_id, 0.0) + contribution
            sources.setdefault(item_id, {})[source] = (
                sources.setdefault(item_id, {}).get(source, 0.0) + contribution
            )
    ordered = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    if limit is not None:
        ordered = ordered[: max(0, int(limit))]
    return [
        {"item_id": item_id, "score": float(score), "sources": sources[item_id]}
        for item_id, score in ordered
    ]
