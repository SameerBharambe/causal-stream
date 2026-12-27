-- 0001_control_plane.sql: global control-plane snapshot with revision guard.
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS control_plane_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision BIGINT NOT NULL CHECK (revision >= 0),
    schema_version INTEGER NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    checksum TEXT NOT NULL,
    payload TEXT NOT NULL
);
INSERT INTO schema_migrations (version) VALUES ('0001_control_plane')
    ON CONFLICT (version) DO NOTHING;
