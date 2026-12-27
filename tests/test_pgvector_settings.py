from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from causal_stream.pgvector import (
    FILTERED_VECTOR_SEARCH_SQL,
    apply_filtered_hnsw_settings,
    filtered_vector_search,
)


class _FakeConnection:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.calls: list[tuple[str, tuple[Any, ...] | None]] = []
        self._rows = rows or []

    def execute(self, query: str, params: tuple[Any, ...] | None = None) -> _FakeConnection:
        self.calls.append((query, params))
        return self

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


def test_filtered_hnsw_settings_issue_required_local_statements() -> None:
    connection = _FakeConnection()
    statements = apply_filtered_hnsw_settings(connection)
    assert statements == (
        "SET LOCAL hnsw.iterative_scan = relaxed_order",
        "SET LOCAL hnsw.ef_search = 100",
        "SET LOCAL hnsw.max_scan_tuples = 20000",
    )
    assert connection.calls == [(statement, None) for statement in statements]

    strict = _FakeConnection()
    strict_statements = apply_filtered_hnsw_settings(
        strict, iterative_scan="strict_order", ef_search=80, max_scan_tuples=5000
    )
    assert strict_statements[0] == "SET LOCAL hnsw.iterative_scan = strict_order"
    assert strict_statements[1] == "SET LOCAL hnsw.ef_search = 80"
    assert strict_statements[2] == "SET LOCAL hnsw.max_scan_tuples = 5000"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"iterative_scan": "fast"}, "iterative_scan"),
        ({"iterative_scan": "relaxed_order; DROP TABLE x"}, "iterative_scan"),
        ({"ef_search": 0}, "ef_search"),
        ({"ef_search": 1001}, "ef_search"),
        ({"ef_search": True}, "ef_search"),
        ({"max_scan_tuples": 0}, "max_scan_tuples"),
        ({"max_scan_tuples": 1_000_001}, "max_scan_tuples"),
    ],
)
def test_filtered_hnsw_settings_reject_invalid_values(kwargs: dict[str, Any], message: str) -> None:
    connection = _FakeConnection()
    with pytest.raises(ValueError, match=message):
        apply_filtered_hnsw_settings(connection, **kwargs)
    assert connection.calls == []


def test_filtered_vector_search_sets_tenant_and_settings_before_query() -> None:
    connection = _FakeConnection(rows=[(7, 0.91), (9, 0.5)])
    results = filtered_vector_search(connection, [1, 0.0, -0.5], limit=2, tenant_id="tenant_a")
    assert results == [(7, 0.91), (9, 0.5)]
    queries = [query for query, _params in connection.calls]
    assert queries[0] == "SELECT set_config('app.tenant_id', %s, true)"
    assert connection.calls[0][1] == ("tenant_a",)
    assert queries[1:4] == [
        "SET LOCAL hnsw.iterative_scan = relaxed_order",
        "SET LOCAL hnsw.ef_search = 100",
        "SET LOCAL hnsw.max_scan_tuples = 20000",
    ]
    assert queries[4] == FILTERED_VECTOR_SEARCH_SQL
    vector = "[1.0,0.0,-0.5]"
    assert connection.calls[4][1] == (vector, vector, 2)
    assert "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')" in queries[4]
    assert "ORDER BY embedding <=> %s::vector" in queries[4]
    assert "hnsw.max_scan_tuples = 20000" not in queries[4]
    assert "LIMIT %s" in queries[4]


def test_filtered_vector_search_validates_inputs() -> None:
    connection = _FakeConnection()
    with pytest.raises(ValueError, match="embedding"):
        filtered_vector_search(connection, [])
    with pytest.raises(ValueError, match="embedding"):
        filtered_vector_search(connection, [1.0, float("nan")])
    with pytest.raises(ValueError, match="embedding"):
        filtered_vector_search(connection, ["1.0"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="limit"):
        filtered_vector_search(connection, [1.0], limit=0)
    with pytest.raises(ValueError, match="limit"):
        filtered_vector_search(connection, [1.0], limit=True)
    with pytest.raises(ValueError, match="tenant_id"):
        filtered_vector_search(connection, [1.0], tenant_id="  ")
    with pytest.raises(ValueError, match="tenant_id"):
        filtered_vector_search(connection, [1.0], tenant_id=None)
    with pytest.raises(ValueError, match="tenant_id"):
        filtered_vector_search(connection, [1.0])
    assert connection.calls == []


def test_pgvector_ddl_has_tenant_btree_index_and_forced_rls() -> None:
    ddl_path = (
        Path(__file__).resolve().parents[1]
        / "deploy"
        / "postgres"
        / "pgvector"
        / "0001_tenant_embeddings.sql"
    )
    ddl = ddl_path.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in ddl
    assert "CREATE TABLE IF NOT EXISTS tenant_embedding_items" in ddl
    assert (
        "CREATE INDEX IF NOT EXISTS tenant_embedding_items_tenant_idx\n"
        "    ON tenant_embedding_items (tenant_id);" in ddl
    )
    assert "USING hnsw (embedding vector_cosine_ops)" in ddl
    assert "ALTER TABLE tenant_embedding_items ENABLE ROW LEVEL SECURITY;" in ddl
    assert "ALTER TABLE tenant_embedding_items FORCE ROW LEVEL SECURITY;" in ddl
    assert "CREATE POLICY tenant_isolation ON tenant_embedding_items" in ddl
    assert (
        "GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_embedding_items TO causalstream_app" in ddl
    )
