"""Guarded pgvector filtered-query helpers (pgvector >= 0.8).

Filtered HNSW searches with a tenant predicate need iterative index scans so a
selective ``tenant_id`` filter does not return fewer than ``LIMIT`` rows. Inside
the caller's transaction, call :func:`apply_filtered_hnsw_settings` before the
query; it issues transaction-local ``SET LOCAL`` statements with validated values:

* ``SET LOCAL hnsw.iterative_scan = relaxed_order`` (or ``strict_order``)
* ``SET LOCAL hnsw.ef_search = 100``
* ``SET LOCAL hnsw.max_scan_tuples = 20000``

The companion DDL in ``deploy/postgres/pgvector/0001_tenant_embeddings.sql`` creates
``tenant_embedding_items`` with a B-tree index on ``(tenant_id)`` and forced RLS.
The extension is optional and is not auto-applied by ``apply_migrations``. The
real extension/HNSW integration test
``tests/test_postgres_store.py::test_pgvector_iterative_scan_relaxed_order_recall_and_rls``
skips unless the server has pgvector >= 0.8.0; for the embedded pgserver test
install, ``deploy/postgres/pgvector/build_embedded_pgvector.sh`` builds 0.8.7
from source.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

ITERATIVE_SCAN_MODES = ("relaxed_order", "strict_order")
DEFAULT_ITERATIVE_SCAN = "relaxed_order"
DEFAULT_EF_SEARCH = 100
DEFAULT_MAX_SCAN_TUPLES = 20000

# Kept as a literal query so the tenant filter always matches the RLS predicate
# and the planner can use tenant_embedding_items_tenant_idx before the HNSW scan.
FILTERED_VECTOR_SEARCH_SQL = (
    "SELECT item_id, 1 - (embedding <=> %s::vector) AS score "
    "FROM tenant_embedding_items "
    "WHERE tenant_id = NULLIF(current_setting('app.tenant_id', true), '') "
    "ORDER BY embedding <=> %s::vector "
    "LIMIT %s"
)


def _validate_int(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


def apply_filtered_hnsw_settings(
    connection: Any,
    *,
    iterative_scan: str = DEFAULT_ITERATIVE_SCAN,
    ef_search: int = DEFAULT_EF_SEARCH,
    max_scan_tuples: int = DEFAULT_MAX_SCAN_TUPLES,
) -> tuple[str, ...]:
    """Issue validated transaction-local pgvector HNSW settings on ``connection``.

    Must run inside an open transaction so ``SET LOCAL`` lasts for the filtered
    query and is cleared before the connection returns to a pool.
    """
    if iterative_scan not in ITERATIVE_SCAN_MODES:
        raise ValueError("iterative_scan must be 'relaxed_order' or 'strict_order'")
    ef = _validate_int(ef_search, "ef_search", minimum=1, maximum=1000)
    scan_tuples = _validate_int(max_scan_tuples, "max_scan_tuples", minimum=1, maximum=1_000_000)
    statements = (
        f"SET LOCAL hnsw.iterative_scan = {iterative_scan}",
        f"SET LOCAL hnsw.ef_search = {ef}",
        f"SET LOCAL hnsw.max_scan_tuples = {scan_tuples}",
    )
    for statement in statements:
        connection.execute(statement)
    return statements


def _vector_literal(values: Sequence[float]) -> str:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("embedding must be a non-empty sequence of finite numbers")
    if not values:
        raise ValueError("embedding must be a non-empty sequence of finite numbers")
    parts: list[str] = []
    for raw in values:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("embedding must contain finite numbers")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError("embedding must contain finite numbers")
        parts.append(repr(number))
    return "[" + ",".join(parts) + "]"


def filtered_vector_search(
    connection: Any,
    query_embedding: Sequence[float],
    *,
    limit: int = 100,
    tenant_id: str | None = None,
    iterative_scan: str = DEFAULT_ITERATIVE_SCAN,
    ef_search: int = DEFAULT_EF_SEARCH,
    max_scan_tuples: int = DEFAULT_MAX_SCAN_TUPLES,
) -> list[tuple[int, float]]:
    """Run one tenant-filtered cosine search with pgvector iterative scan settings.

    Requires an explicit non-empty ``tenant_id`` so the search never silently
    inherits a session tenant. Sets ``app.tenant_id`` transaction-locally, then
    applies the HNSW settings, then executes :data:`FILTERED_VECTOR_SEARCH_SQL`.
    Callers must already be inside a transaction on a restricted, non-BYPASSRLS
    role, and the table must carry forced RLS plus the tenant_id B-tree index.
    """
    bound_limit = _validate_int(limit, "limit", minimum=1, maximum=10_000)
    vector = _vector_literal(query_embedding)
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be an explicit non-empty string")
    connection.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
    apply_filtered_hnsw_settings(
        connection,
        iterative_scan=iterative_scan,
        ef_search=ef_search,
        max_scan_tuples=max_scan_tuples,
    )
    rows = connection.execute(FILTERED_VECTOR_SEARCH_SQL, (vector, vector, bound_limit)).fetchall()
    return [(int(row[0]), float(row[1])) for row in rows]


__all__ = [
    "DEFAULT_EF_SEARCH",
    "DEFAULT_ITERATIVE_SCAN",
    "DEFAULT_MAX_SCAN_TUPLES",
    "FILTERED_VECTOR_SEARCH_SQL",
    "ITERATIVE_SCAN_MODES",
    "apply_filtered_hnsw_settings",
    "filtered_vector_search",
]
