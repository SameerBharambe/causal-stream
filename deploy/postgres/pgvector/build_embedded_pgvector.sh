#!/usr/bin/env bash
# Build and install pgvector 0.8.7 into the test-only embedded PostgreSQL that
# pgserver ships (pgserver 0.1.4 -> PostgreSQL 16.2). This makes the real
# `hnsw.iterative_scan` integration test (BLK-31) runnable without Docker.
#
# It modifies only the local virtualenv's pgserver install. It never touches
# the repository, production hosts or the network beyond the pinned GitHub
# tarball. Requires gcc and make.
#
# Usage:
#   bash deploy/postgres/pgvector/build_embedded_pgvector.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
PGVECTOR_VERSION="${PGVECTOR_VERSION:-0.8.7}"
TARBALL_SHA256="cac0b10c360f05b2d521200105ba3697e773d4cd3731f5a915a7e37ebe0bea85"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

PG_CONFIG="$("$PYTHON" -c 'import pathlib, pgserver; print(pathlib.Path(pgserver.__file__).parent / "pginstall" / "bin" / "pg_config")')"
if [ ! -x "$PG_CONFIG" ]; then
    echo "pgserver pg_config not found at $PG_CONFIG; install pgserver first" >&2
    exit 1
fi
echo "pg_config: $PG_CONFIG ($("$PG_CONFIG" --version))"

URL="https://github.com/pgvector/pgvector/archive/refs/tags/v${PGVECTOR_VERSION}.tar.gz"
curl -sSL -o "$WORKDIR/pgvector.tar.gz" "$URL"
echo "${TARBALL_SHA256}  $WORKDIR/pgvector.tar.gz" | sha256sum -c -
tar -xzf "$WORKDIR/pgvector.tar.gz" -C "$WORKDIR"
make -C "$WORKDIR/pgvector-${PGVECTOR_VERSION}" PG_CONFIG="$PG_CONFIG" -j"$(nproc)" >/dev/null
make -C "$WORKDIR/pgvector-${PGVECTOR_VERSION}" PG_CONFIG="$PG_CONFIG" install >/dev/null
echo "Installed pgvector ${PGVECTOR_VERSION} into $("$PG_CONFIG" --pkglibdir)"
