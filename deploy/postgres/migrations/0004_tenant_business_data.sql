-- 0004_tenant_business_data.sql: tenant-owned business data tables with forced
-- row-level security: interaction events, feature history, decisions, outcomes
-- and catalog items. Every table is tenant-scoped by a composite key or unique
-- constraint and a tenant_id B-tree index.
CREATE TABLE IF NOT EXISTS tenant_interaction_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_id TEXT NOT NULL CHECK (length(event_id) > 0),
    user_id TEXT NOT NULL CHECK (length(user_id) > 0),
    item_id BIGINT NOT NULL CHECK (item_id >= 0),
    event_type TEXT NOT NULL CHECK (length(event_type) > 0),
    event_ts DOUBLE PRECISION NOT NULL,
    available_at DOUBLE PRECISION,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, event_id)
);

CREATE TABLE IF NOT EXISTS tenant_feature_records (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    entity_id TEXT NOT NULL CHECK (length(entity_id) > 0),
    feature_name TEXT NOT NULL CHECK (length(feature_name) > 0),
    event_ts DOUBLE PRECISION NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    contract_hash TEXT,
    available_at DOUBLE PRECISION,
    ingested_at DOUBLE PRECISION NOT NULL DEFAULT extract(epoch FROM now()),
    UNIQUE (tenant_id, entity_id, feature_name, event_ts)
);

CREATE TABLE IF NOT EXISTS tenant_decisions (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    decision_id TEXT NOT NULL CHECK (length(decision_id) > 0),
    user_id TEXT NOT NULL CHECK (length(user_id) > 0),
    decision_ts DOUBLE PRECISION NOT NULL,
    policy TEXT,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, decision_id)
);

CREATE TABLE IF NOT EXISTS tenant_outcomes (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    outcome_id TEXT NOT NULL CHECK (length(outcome_id) > 0),
    decision_id TEXT NOT NULL CHECK (length(decision_id) > 0),
    item_id BIGINT NOT NULL,
    user_id TEXT NOT NULL CHECK (length(user_id) > 0),
    outcome_type TEXT NOT NULL CHECK (length(outcome_type) > 0),
    event_ts DOUBLE PRECISION NOT NULL,
    value DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, outcome_id),
    FOREIGN KEY (tenant_id, decision_id)
        REFERENCES tenant_decisions (tenant_id, decision_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tenant_catalog_items (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    item_id BIGINT NOT NULL CHECK (item_id >= 0),
    payload JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, item_id)
);

CREATE INDEX IF NOT EXISTS tenant_interaction_events_tenant_idx
    ON tenant_interaction_events (tenant_id, user_id, event_ts);
CREATE INDEX IF NOT EXISTS tenant_feature_records_tenant_idx
    ON tenant_feature_records (tenant_id, entity_id, feature_name, event_ts);
CREATE INDEX IF NOT EXISTS tenant_decisions_tenant_idx
    ON tenant_decisions (tenant_id, user_id, decision_ts);
CREATE INDEX IF NOT EXISTS tenant_outcomes_tenant_idx
    ON tenant_outcomes (tenant_id, decision_id, item_id);
CREATE INDEX IF NOT EXISTS tenant_catalog_items_tenant_idx
    ON tenant_catalog_items (tenant_id, item_id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
END
$$;

ALTER TABLE tenant_interaction_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_interaction_events FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_feature_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_feature_records FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_decisions FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_outcomes ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_outcomes FORCE ROW LEVEL SECURITY;
ALTER TABLE tenant_catalog_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_catalog_items FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON tenant_interaction_events;
CREATE POLICY tenant_isolation ON tenant_interaction_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_feature_records;
CREATE POLICY tenant_isolation ON tenant_feature_records
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_decisions;
CREATE POLICY tenant_isolation ON tenant_decisions
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_outcomes;
CREATE POLICY tenant_isolation ON tenant_outcomes
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON tenant_catalog_items;
CREATE POLICY tenant_isolation ON tenant_catalog_items
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_interaction_events TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_feature_records TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_decisions TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_outcomes TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_catalog_items TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE tenant_interaction_events_id_seq TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE tenant_feature_records_id_seq TO causalstream_app;

INSERT INTO schema_migrations (version) VALUES ('0004_tenant_business_data')
    ON CONFLICT (version) DO NOTHING;
