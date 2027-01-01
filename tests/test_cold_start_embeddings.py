"""Unit tests for the cold-start item embedding pipeline."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import numpy as np
import pytest

from causal_stream.cold_start_embeddings import (
    ColdStartItemIndex,
    EmbeddingContract,
    EmbeddingContractMismatch,
    HashedTextEmbedder,
    OpenAICompatibleEmbedder,
    build_cold_start_embedder,
)


def test_embedding_contract_hash_is_deterministic_and_sensitive() -> None:
    c1 = EmbeddingContract(provider="dashscope", model_id="text-embedding-v4", dimension=1024)
    c2 = EmbeddingContract(provider="dashscope", model_id="text-embedding-v4", dimension=1024)
    c3 = EmbeddingContract(provider="dashscope", model_id="text-embedding-v4", dimension=512)
    assert c1.contract_hash == c2.contract_hash
    assert c1.contract_hash != c3.contract_hash


def test_hashed_embedder_normalizes_and_ranks_similar_items_higher() -> None:
    embedder = HashedTextEmbedder(dimension=128)
    index = ColdStartItemIndex(embedder)
    stats1 = index.upsert_items(
        "tenant_a",
        {
            1: "wireless noise cancelling bluetooth headphones",
            2: "running marathon shoes cushioned sole",
        },
    )
    assert stats1 == {"embedded": 2, "cache_hits": 0}

    # Re-upserting identical text hits cache without re-embedding.
    stats2 = index.upsert_items(
        "tenant_a",
        {1: "wireless noise cancelling bluetooth headphones"},
    )
    assert stats2 == {"embedded": 0, "cache_hits": 1}

    # Strict tenant isolation: tenant_b sees nothing from tenant_a.
    assert index.query_similar("tenant_b", "headphones", k=5) == []
    with pytest.raises(ValueError, match="tenant_id is required"):
        index.query_similar("  ", "headphones")

    hits = index.query_similar("tenant_a", "bluetooth wireless headphones", k=2)
    assert hits[0][0] == 1
    assert hits[0][1] > hits[1][1]

    rows = index.to_pgvector_rows("tenant_a")
    assert len(rows) == 2
    assert len(rows[0]["embedding"]) == 128
    assert rows[0]["contract_hash"] == embedder.contract.contract_hash


def test_openai_compatible_embedder_validates_and_redacts_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeResp:
        def read(self) -> bytes:
            return json.dumps(
                {
                    "data": [
                        {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                        {"index": 0, "embedding": [3.0, 4.0, 0.0]},
                    ]
                }
            ).encode()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
        captured["url"] = req.full_url
        captured["auth"] = req.headers.get("Authorization")
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    emb = OpenAICompatibleEmbedder(
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        model_id="text-embedding-v4",
        dimension=3,
        api_key="sk-secret-do-not-leak",
    )
    assert "sk-secret-do-not-leak" not in repr(emb)
    mat = emb.embed_batch(["first", "second"])
    assert captured["url"].endswith("/embeddings")
    assert captured["auth"] == "Bearer sk-secret-do-not-leak"
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0)
    assert np.allclose(mat[0], [0.6, 0.8, 0.0])


def test_contract_mismatch_and_factory_fallback() -> None:
    emb, mode = build_cold_start_embedder({})
    assert mode == "local_hashed_fallback"
    assert isinstance(emb, HashedTextEmbedder)

    class _WrongShapeProvider:
        contract = EmbeddingContract(provider="bad", model_id="m1", dimension=4)

        def embed_batch(self, texts: list[str]) -> np.ndarray:
            return np.zeros((len(texts), 2), dtype=np.float32)

    idx = ColdStartItemIndex(_WrongShapeProvider())
    with pytest.raises(EmbeddingContractMismatch):
        idx.upsert_items("t1", {1: "hello"})
