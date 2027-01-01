# Scaling Topology — CausalStream

CausalStream ships as a **modular monolith with explicit extraction seams**: atomic tenant isolation and zero dual-write drift in Stage 1, with a drop-in polyglot scale stack (`deploy/docker-compose.scale.yml`, `deploy/helm/`, `deploy/terraform/`) when load, corpus size, or replica count crosses quantified thresholds.

## 3-Stage Scaling Ladder

| Stage | Target Load | Architecture |
|---|---|---|
| **Stage 1 — Live Launch** (`render.yaml`) | `< 100 QPS`, `< 1M` vectors | Single-region API + C++20 native ring + Neon Postgres (forced RLS, transactional outbox) + optional `pgvector` HNSW |
| **Stage 2 — Growth Scale** (`deploy/docker-compose.scale.yml` / Helm) | `100–5,000 QPS`, `1M–15M` vectors, `2+` replicas | Horizontal API pods + **Postgres 16 / `pgvector >= 0.8`** (`hnsw.iterative_scan`) + **Valkey/Redis** (token-bucket rate limits & L2 cache) + **Redpanda/Kafka** (CDC from `outbox.py`) + **FAISS** read-only shards + optional **ClickHouse** OLAP (`--profile olap`) |
| **Stage 3 — Hyper-Scale** | `50k+ QPS`, `100M+` vectors, multi-region | Cell-based tenant isolation + sharded OLTP + **Qdrant / Milvus / ScaNN** ANN shards + **Kafka** partitioned log + **Iceberg / Parquet + ClickHouse** lakehouse |

## Extraction Seams in Code

| Subsystem | Module | Stage 2 / 3 Target | Switch Trigger |
|---|---|---|---|
| Control plane & RLS | `src/causal_stream/postgres_store.py`, `state.py` | PgBouncer + read replicas / cell sharding | Connection saturation or multi-region active-active |
| Vector / ANN retrieval | `src/causal_stream/pgvector.py`, `retrieval_backends.py` | `FaissEmbeddingBackend` / Qdrant / Milvus | `> 10M` vectors or tight `< 10 ms` p99 ANN |
| Event fan-out | `src/causal_stream/outbox.py`, `src/causal_stream/scale_connectors.py` (`KafkaOutboxProducer`) | Redpanda / Kafka CDC relay | `> 5k` events/s or `3+` independent consumers |
| Hot path & rate limits | `src/causal_stream/native_ring.py`, `src/causal_stream/lakehouse.py` (`RedisOnlineStore` via `CAUSALSTREAM_REDIS_URL`) | Valkey / Redis shared feature cache & token bucket | `>= 2` API replicas |
| Analytics / OPE | `src/causal_stream/lakehouse.py`, `src/causal_stream/scale_connectors.py` (`ClickHouseSink`) | Parquet / Iceberg + ClickHouse | `> 100M` impression / attribution rows |
| Cold-start item embeddings | `src/causal_stream/cold_start_embeddings.py` (`EmbeddingContract`, `OpenAICompatibleEmbedder`, `ColdStartItemIndex`) | BYOK `/embeddings` (Qwen/OpenAI/Gemini/vLLM) → `pgvector` HNSW | Catalog with new zero-interaction items |

## Running the Stage 2 Stack Locally

```bash
export POSTGRES_PASSWORD="change-me-local"
export CAUSALSTREAM_API_KEYS="tenant_demo:change-me-local-key"
docker compose -f deploy/docker-compose.scale.yml up -d
# Include ClickHouse OLAP sink:
docker compose -f deploy/docker-compose.scale.yml --profile olap up -d
```

See `deploy/helm/` and `deploy/terraform/` for Kubernetes and infrastructure-as-code definitions.
