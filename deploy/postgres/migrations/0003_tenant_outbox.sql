-- 0003_tenant_outbox.sql: tenant-owned transactional outbox, inbox, idempotency
-- keys and dead-letter events with forced row-level security.
CREATE TABLE IF NOT EXISTS outbox_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    event_type TEXT NOT NULL CHECK (length(event_type) > 0),
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'delivered', 'dead_letter')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    delivered_at TIMESTAMPTZ,
    last_error TEXT,
    UNIQUE (tenant_id, event_key)
);

CREATE TABLE IF NOT EXISTS inbox_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    consumer TEXT NOT NULL CHECK (length(consumer) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    payload JSONB NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, consumer, idempotency_key)
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    scope TEXT NOT NULL CHECK (length(scope) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    response JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, scope, idempotency_key)
);

CREATE TABLE IF NOT EXISTS dead_letter_events (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    event_key TEXT NOT NULL CHECK (length(event_key) > 0),
    event_type TEXT NOT NULL CHECK (length(event_type) > 0),
    payload JSONB NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    trace_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    replayed_at TIMESTAMPTZ,
    replay_count INTEGER NOT NULL DEFAULT 0 CHECK (replay_count >= 0)
);

CREATE INDEX IF NOT EXISTS outbox_events_claim_idx
    ON outbox_events (status, available_at, id);
CREATE INDEX IF NOT EXISTS outbox_events_tenant_idx
    ON outbox_events (tenant_id, id);
CREATE INDEX IF NOT EXISTS inbox_events_tenant_idx
    ON inbox_events (tenant_id, consumer, id);
CREATE INDEX IF NOT EXISTS idempotency_keys_tenant_idx
    ON idempotency_keys (tenant_id, scope, created_at);
CREATE INDEX IF NOT EXISTS dead_letter_events_tenant_idx
    ON dead_letter_events (tenant_id, replayed_at, id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_app') THEN
        CREATE ROLE causalstream_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOBYPASSRLS;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'causalstream_outbox_dispatcher') THEN
        CREATE ROLE causalstream_outbox_dispatcher NOLOGIN NOSUPERUSER NOCREATEDB
            NOCREATEROLE NOINHERIT NOBYPASSRLS;
    END IF;
    IF EXISTS (
        SELECT 1
        FROM pg_auth_members m
        JOIN pg_roles r ON r.oid = m.roleid
        JOIN pg_roles u ON u.oid = m.member
        WHERE r.rolname = 'causalstream_outbox_dispatcher'
          AND u.rolname = 'causalstream_app'
    ) THEN
        REVOKE causalstream_outbox_dispatcher FROM causalstream_app;
    END IF;
    IF EXISTS (
        SELECT 1
        FROM pg_auth_members m
        JOIN pg_roles r ON r.oid = m.roleid
        JOIN pg_roles u ON u.oid = m.member
        WHERE r.rolname = 'causalstream_app'
          AND u.rolname = 'causalstream_outbox_dispatcher'
    ) THEN
        REVOKE causalstream_app FROM causalstream_outbox_dispatcher;
    END IF;
END
$$;

ALTER TABLE outbox_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE outbox_events FORCE ROW LEVEL SECURITY;
ALTER TABLE inbox_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE inbox_events FORCE ROW LEVEL SECURITY;
ALTER TABLE idempotency_keys ENABLE ROW LEVEL SECURITY;
ALTER TABLE idempotency_keys FORCE ROW LEVEL SECURITY;
ALTER TABLE dead_letter_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE dead_letter_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON outbox_events;
CREATE POLICY tenant_isolation ON outbox_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON inbox_events;
CREATE POLICY tenant_isolation ON inbox_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON idempotency_keys;
CREATE POLICY tenant_isolation ON idempotency_keys
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

DROP POLICY IF EXISTS tenant_isolation ON dead_letter_events;
CREATE POLICY tenant_isolation ON dead_letter_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- The dispatcher role is the only global cross-tenant worker. It can read and
-- update only outbox_events, and can INSERT dead-letter records for events it
-- claims; it cannot read/update/delete inbox, idempotency or dead-letter rows
-- and cannot update outbox tenant_id, payload or event data.
DROP POLICY IF EXISTS outbox_dispatcher_global ON outbox_events;
CREATE POLICY outbox_dispatcher_global ON outbox_events
    FOR ALL TO causalstream_outbox_dispatcher
    USING (true)
    WITH CHECK (true);

DROP POLICY IF EXISTS dead_letter_dispatcher_insert ON dead_letter_events;
CREATE POLICY dead_letter_dispatcher_insert ON dead_letter_events
    FOR INSERT TO causalstream_outbox_dispatcher
    WITH CHECK (true);

REVOKE ALL PRIVILEGES ON outbox_events, inbox_events, idempotency_keys, dead_letter_events
    FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO causalstream_app;
GRANT USAGE ON SCHEMA public TO causalstream_outbox_dispatcher;
GRANT SELECT, INSERT, UPDATE, DELETE ON outbox_events, inbox_events, idempotency_keys,
    dead_letter_events TO causalstream_app;
GRANT USAGE, SELECT ON SEQUENCE outbox_events_id_seq, inbox_events_id_seq,
    dead_letter_events_id_seq TO causalstream_app;
GRANT SELECT ON outbox_events TO causalstream_outbox_dispatcher;
GRANT UPDATE (status, attempts, available_at, delivered_at, last_error)
    ON outbox_events TO causalstream_outbox_dispatcher;
GRANT INSERT ON dead_letter_events TO causalstream_outbox_dispatcher;
GRANT USAGE, SELECT ON SEQUENCE dead_letter_events_id_seq
    TO causalstream_outbox_dispatcher;

INSERT INTO schema_migrations (version) VALUES ('0003_tenant_outbox')
    ON CONFLICT (version) DO NOTHING;
