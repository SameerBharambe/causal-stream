-- 0003_tenant_outbox.down.sql: rollback for 0003_tenant_outbox.
-- Drops the tenant outbox, inbox, idempotency and dead-letter tables (which also
-- drops their forced RLS policies), revokes the dispatcher role's privileges on
-- objects created by 0003 and removes the migration record.
-- Like causalstream_app, the cluster-global causalstream_outbox_dispatcher role
-- is intentionally retained because roles are shared across databases in a
-- cluster. Review pg_shdepend / role grants and drop it manually only when no
-- database still uses it.
DROP TABLE IF EXISTS dead_letter_events CASCADE;
DROP TABLE IF EXISTS idempotency_keys CASCADE;
DROP TABLE IF EXISTS inbox_events CASCADE;
DROP TABLE IF EXISTS outbox_events CASCADE;
REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM causalstream_outbox_dispatcher;
REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public FROM causalstream_outbox_dispatcher;
REVOKE USAGE ON SCHEMA public FROM causalstream_outbox_dispatcher;
DELETE FROM schema_migrations WHERE version = '0003_tenant_outbox';
