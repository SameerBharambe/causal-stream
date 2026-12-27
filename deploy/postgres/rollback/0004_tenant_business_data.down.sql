-- 0004_tenant_business_data.down.sql: rollback for 0004_tenant_business_data.
-- Drops tenant-owned business data tables (and their forced RLS policies and
-- tenant_id indexes) and removes the migration record. Back up tenant data
-- before running this rollback; it is destructive.
DROP TABLE IF EXISTS tenant_outcomes CASCADE;
DROP TABLE IF EXISTS tenant_decisions CASCADE;
DROP TABLE IF EXISTS tenant_interaction_events CASCADE;
DROP TABLE IF EXISTS tenant_feature_records CASCADE;
DROP TABLE IF EXISTS tenant_catalog_items CASCADE;
DELETE FROM schema_migrations WHERE version = '0004_tenant_business_data';
