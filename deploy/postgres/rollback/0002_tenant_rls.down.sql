-- 0002_tenant_rls.down.sql: rollback for 0002_tenant_rls.
-- Drops the tenant audit table (which also drops its forced RLS policy),
-- revokes the application role's privileges on the non-audit objects created by
-- 0001/0002 (control_plane_snapshot, schema_migrations), and removes the
-- migration record. It intentionally leaves schema usage and 0003 outbox grants
-- untouched so a later 0003 migration remains usable if 0002 is rolled back.
-- The cluster-global causalstream_app role is intentionally retained because
-- roles are shared across databases in a cluster and cannot be dropped while
-- other databases depend on them. Review pg_shdepend / role grants and drop
-- the role manually only when no database still uses it.
DROP TABLE IF EXISTS tenant_audit_events CASCADE;
REVOKE ALL PRIVILEGES ON TABLE control_plane_snapshot, schema_migrations
    FROM causalstream_app;
DELETE FROM schema_migrations WHERE version = '0002_tenant_rls';
