"""Cold-start item embedding pipeline with strict contract parity and tenant isolation.

Architecture (offline-online parity + pluggable provider seam):

1. **Contract parity (:class:`EmbeddingContract`)**: Every vector carries a deterministic
   SHA-256 ``contract_hash`` over ``(provider, model_id, dimension, metric, normalized)``.
   Mixing vectors from incompatible contracts raises :class:`EmbeddingContractMismatch`
   instead of silently degrading ANN recall.
2. **Pluggable providers (:class:`EmbeddingProvider`)**:
   * :class:`HashedTextEmbedder` — deterministic, zero-dependency baseline for offline/CI.
   * :class:`OpenAICompatibleEmbedder` — optional BYOK HTTP client for any OpenAI-compatible
     ``/embeddings`` endpoint (OpenAI, Gemini, Alibaba DashScope Qwen, OpenRouter, vLLM,
     Ollama) configured via ``CAUSALSTREAM_EMBED_URL``, ``CAUSALSTREAM_EMBED_MODEL``, and
     optional ``CAUSALSTREAM_EMBED_API_KEY``.
3. **Content-addressed cache + tenant isolation (:class:`ColdStartItemIndex`)**:
   Caches embeddings per ``(tenant_id, item_id, sha256(text))`` to avoid redundant API
   calls, validates finiteness and unit norm, isolates similarity search per tenant, and
   exports rows ready for ``tenant_embedding_items`` (``pgvector`` HNSW).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

__all__ = [
    "ColdStartItemIndex",
    "EmbeddingContract",
    "EmbeddingContractMismatch",
    "EmbeddingProvider",
    "HashedTextEmbedder",
    "OpenAICompatibleEmbedder",
    "build_cold_start_embedder",
]

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


class EmbeddingContractMismatch(ValueError):
    """Raised when vectors from incompatible embedding contracts are mixed."""


@dataclass(frozen=True)
class EmbeddingContract:
    """Immutable identity for an embedding space (prevents silent ANN space skew)."""

    provider: str
    model_id: str
    dimension: int
    metric: str = "cosine"
    normalized: bool = True

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("provider must be non-empty")
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        if isinstance(self.dimension, bool) or self.dimension < 1:
            raise ValueError("dimension must be a positive integer")
        if self.metric != "cosine":
            raise ValueError(f"Unsupported metric {self.metric!r}; expected 'cosine'")

    @property
    def contract_hash(self) -> str:
        payload = json.dumps(
            {
                "provider": self.provider.strip(),
                "model_id": self.model_id.strip(),
                "dimension": int(self.dimension),
                "metric": self.metric,
                "normalized": bool(self.normalized),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class EmbeddingProvider(Protocol):
    """Protocol implemented by local and remote cold-start item embedders."""

    @property
    def contract(self) -> EmbeddingContract: ...

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2_normalize_matrix(mat: np.ndarray, expected_dim: int) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(
            f"Expected embedding matrix of shape (N, {expected_dim}), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding matrix contains NaN or Inf values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe_norms


class HashedTextEmbedder:
    """Deterministic zero-dependency text embedder (signed token/bigram/4-gram hashing)."""

    def __init__(self, dimension: int = 128) -> None:
        self._contract = EmbeddingContract(
            provider="local_hashed",
            model_id="causalstream-hash-v1",
            dimension=dimension,
        )

    @property
    def contract(self) -> EmbeddingContract:
        return self._contract

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        dim = self._contract.dimension
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(str(text).lower())
            feats: list[tuple[str, float]] = [(tok, 2.0) for tok in tokens]
            feats.extend((f"{tokens[i]}_{tokens[i + 1]}", 1.5) for i in range(len(tokens) - 1))
            for tok in tokens:
                if len(tok) >= 4:
                    feats.extend((tok[j : j + 4], 1.0) for j in range(len(tok) - 3))
            for feat, weight in feats:
                digest = hashlib.sha256(feat.encode()).digest()
                idx = int.from_bytes(digest[:4], "big") % dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                out[row_idx, idx] += sign * weight
        return _l2_normalize_matrix(out, dim)


def _normalize_embeddings_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("CAUSALSTREAM_EMBED_URL must be an http:// or https:// URL")
    if cleaned.endswith("/embeddings"):
        return cleaned
    return f"{cleaned}/embeddings"


class OpenAICompatibleEmbedder:
    """Optional BYOK client for any OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        dimension: int,
        api_key: str | None = None,
        provider_name: str = "openai_compatible",
        timeout_s: float = 10.0,
    ) -> None:
        self.endpoint = _normalize_embeddings_url(base_url)
        self._api_key = (api_key or "").strip() or None
        self.timeout_s = max(0.5, float(timeout_s))
        self._contract = EmbeddingContract(
            provider=provider_name,
            model_id=model_id,
            dimension=dimension,
        )

    @property
    def contract(self) -> EmbeddingContract:
        return self._contract

    def __repr__(self) -> str:
        parsed = urllib.parse.urlparse(self.endpoint)
        host = parsed.hostname or "unknown"
        return (
            f"OpenAICompatibleEmbedder(host={host!r}, model_id={self._contract.model_id!r}, "
            f"dimension={self._contract.dimension}, api_key_set={self._api_key is not None})"
        )

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._contract.dimension), dtype=np.float32)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = json.dumps(
            {
                "model": self._contract.model_id,
                "input": [str(t) for t in texts],
            }
        ).encode()
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310  # nosec B310
            payload = json.loads(resp.read().decode("utf-8"))
        rows = sorted(payload.get("data", []), key=lambda r: int(r.get("index", 0)))
        if len(rows) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, received {len(rows)}")
        mat = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        return _l2_normalize_matrix(mat, self._contract.dimension)


def build_cold_start_embedder(
    env: Mapping[str, str] | None = None,
    *,
    fallback_dim: int = 128,
) -> tuple[EmbeddingProvider, str]:
    """Build configured remote embedder or fall back cleanly to :class:`HashedTextEmbedder`."""
    source = os.environ if env is None else env
    url = source.get("CAUSALSTREAM_EMBED_URL", "").strip()
    model = source.get("CAUSALSTREAM_EMBED_MODEL", "").strip()
    if url and model:
        dim_raw = source.get("CAUSALSTREAM_EMBED_DIM", "").strip()
        if not dim_raw.isdigit() or int(dim_raw) < 1:
            raise ValueError("CAUSALSTREAM_EMBED_DIM must be a positive integer")
        embedder = OpenAICompatibleEmbedder(
            base_url=url,
            model_id=model,
            dimension=int(dim_raw),
            api_key=source.get("CAUSALSTREAM_EMBED_API_KEY") or None,
            provider_name=source.get("CAUSALSTREAM_EMBED_PROVIDER", "openai_compatible").strip()
            or "openai_compatible",
        )
        return embedder, "remote_openai_compatible"
    return HashedTextEmbedder(dimension=fallback_dim), "local_hashed_fallback"


@dataclass(frozen=True)
class _CachedItemVector:
    item_id: int
    text_sha256: str
    contract_hash: str
    vector: np.ndarray


class ColdStartItemIndex:
    """Tenant-isolated cold-start item index with content-hash caching."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider
        self._lock = threading.RLock()
        self._tenants: dict[str, dict[int, _CachedItemVector]] = {}

    @property
    def contract(self) -> EmbeddingContract:
        return self._provider.contract

    @staticmethod
    def _require_tenant(tenant_id: str) -> str:
        tid = tenant_id.strip()
        if not tid:
            raise ValueError("tenant_id is required for cold-start index isolation")
        return tid

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def upsert_items(self, tenant_id: str, items: Mapping[int, str]) -> dict[str, int]:
        """Embed only new or modified item texts; return ``{embedded, cache_hits}``."""
        tid = self._require_tenant(tenant_id)
        if not items:
            return {"embedded": 0, "cache_hits": 0}
        c_hash = self._provider.contract.contract_hash
        to_embed_ids: list[int] = []
        to_embed_texts: list[str] = []
        to_embed_hashes: list[str] = []
        cache_hits = 0

        with self._lock:
            bucket = self._tenants.setdefault(tid, {})
            for raw_id, text in items.items():
                iid = int(raw_id)
                t_hash = self._text_hash(str(text))
                cached = bucket.get(iid)
                if (
                    cached is not None
                    and cached.text_sha256 == t_hash
                    and cached.contract_hash == c_hash
                ):
                    cache_hits += 1
                    continue
                to_embed_ids.append(iid)
                to_embed_texts.append(str(text))
                to_embed_hashes.append(t_hash)

        if to_embed_texts:
            vectors = self._provider.embed_batch(to_embed_texts)
            if vectors.shape != (len(to_embed_ids), self._provider.contract.dimension):
                raise EmbeddingContractMismatch(
                    f"Provider returned shape {vectors.shape}, expected "
                    f"({len(to_embed_ids)}, {self._provider.contract.dimension})"
                )
            with self._lock:
                bucket = self._tenants.setdefault(tid, {})
                for idx, iid in enumerate(to_embed_ids):
                    bucket[iid] = _CachedItemVector(
                        item_id=iid,
                        text_sha256=to_embed_hashes[idx],
                        contract_hash=c_hash,
                        vector=vectors[idx],
                    )
        return {"embedded": len(to_embed_ids), "cache_hits": cache_hits}

    def query_similar(
        self,
        tenant_id: str,
        query_text: str,
        *,
        k: int = 10,
        exclude_item_ids: Sequence[int] = (),
    ) -> list[tuple[int, float]]:
        """Return top-``k`` ``(item_id, cosine_score)`` strictly within ``tenant_id``."""
        tid = self._require_tenant(tenant_id)
        if k <= 0:
            return []
        excluded = {int(i) for i in exclude_item_ids}
        c_hash = self._provider.contract.contract_hash
        with self._lock:
            bucket = self._tenants.get(tid, {})
            entries = [e for e in bucket.values() if e.item_id not in excluded]
        if not entries:
            return []
        for entry in entries:
            if entry.contract_hash != c_hash:
                raise EmbeddingContractMismatch("Stored item vector contract hash mismatch")
        q_vec = self._provider.embed_batch([query_text])[0]
        mat = np.stack([e.vector for e in entries], axis=0)
        scores = mat @ q_vec
        order = np.argsort(-scores)[:k]
        return [(entries[int(pos)].item_id, float(scores[int(pos)])) for pos in order]

    def to_pgvector_rows(self, tenant_id: str) -> list[dict[str, Any]]:
        """Export tenant-scoped rows ready for ``tenant_embedding_items`` (pgvector HNSW)."""
        tid = self._require_tenant(tenant_id)
        with self._lock:
            bucket = self._tenants.get(tid, {})
            return [
                {
                    "tenant_id": tid,
                    "item_id": entry.item_id,
                    "contract_hash": entry.contract_hash,
                    "embedding": entry.vector.tolist(),
                }
                for entry in sorted(bucket.values(), key=lambda e: e.item_id)
            ]
