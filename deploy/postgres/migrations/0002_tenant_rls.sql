-- 0002_tenant_rls.sql: tenant-scoped table with forced row-level security.
CREATE TABLE IF NOT EXISTS tenant_audit_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, event_key)
);
CREATE INDEX IF NOT EXISTS tenant_audit_events_tenant_idx
    ON tenant_audit_events (tenant_id, id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
END
$$;

ALTER TABLE tenant_audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_audit_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON tenant_audit_events;
CREATE POLICY tenant_isolation ON tenant_audit_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT USAGE ON SCHEMA public TO causalstream_app;
GRANT SELECT, INSERT, UPDATE ON control_plane_snapshot TO causalstream_app;
GRANT SELECT ON schema_migrations TO causalstream_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenant_audit_events TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE tenant_audit_events_id_seq TO causalstream_app;

INSERT INTO schema_migrations (version) VALUES ('0002_tenant_rls')
    ON CONFLICT (version) DO NOTHING;
