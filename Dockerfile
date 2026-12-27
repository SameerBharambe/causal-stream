# syntax=docker/dockerfile:1
# CausalStream API image (customer API + internal Ops API share this image).
# Base image digest and uv version are pinned; dependencies install from uv.lock.
# Build: docker build -t causalstream:0.2.0 .
# The React frontends are static SPAs: build them with `npm run build` in
# frontend/ and frontend-ops/ and host dist/ on your static host / CDN.

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS native-build
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ make cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY cpp_engine ./cpp_engine
RUN cmake -S cpp_engine -B build-rel -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build-rel -j

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    CAUSAL_RING_LIB_PATH=/opt/causalstream/lib/libcausal_ring_c.so \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN groupadd --system causalstream \
    && useradd --system --gid causalstream --home /app --shell /usr/sbin/nologin causalstream
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY deploy/postgres/migrations ./deploy/postgres/migrations
COPY --from=native-build /src/build-rel/libcausal_ring_c.so /opt/causalstream/lib/libcausal_ring_c.so
RUN pip install --no-cache-dir uv==0.14.0 \
    && uv sync --frozen --no-dev --extra postgres --no-cache \
    && pip uninstall -y uv \
    && chown -R causalstream:causalstream /app \
    && chmod -R a+rX /opt/causalstream
USER causalstream
EXPOSE 8000 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('CAUSALSTREAM_HEALTHCHECK_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3)"
# Customer API:  uvicorn causal_stream.api:app --host 0.0.0.0 --port 8000
# Internal Ops:  uvicorn causal_stream.internal_api:create_app --factory --host 0.0.0.0 --port 8001
CMD ["sh", "-c", "uvicorn causal_stream.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
