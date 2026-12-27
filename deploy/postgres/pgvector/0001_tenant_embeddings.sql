-- 0001_tenant_embeddings.sql: optional pgvector >= 0.8 tenant embedding table.
-- Not part of the core migration registry: apply only on PostgreSQL instances
-- with the vector extension installed. Review the vector dimension before use.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS tenant_embedding_items (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    item_id BIGINT NOT NULL CHECK (item_id >= 0),
    embedding vector(64) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, item_id)
);

-- B-tree tenant_id index used by filtered queries and RLS predicates.
CREATE INDEX IF NOT EXISTS tenant_embedding_items_tenant_idx
    ON tenant_embedding_items (tenant_id);
CREATE INDEX IF NOT EXISTS tenant_embedding_items_embedding_hnsw_idx
    ON tenant_embedding_items USING hnsw (embedding vector_cosine_ops);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
END
$$;

ALTER TABLE tenant_embedding_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_embedding_items FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON tenant_embedding_items;
CREATE POLICY tenant_isolation ON tenant_embedding_items
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_embedding_items TO causalstream_app;
