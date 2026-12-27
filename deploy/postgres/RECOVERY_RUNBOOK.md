# CausalStream PostgreSQL Recovery Runbook

Status: **local drills passed on embedded PostgreSQL 16.2** (logical backup,
AES-256-CBC + HMAC-SHA256 encryption, restore into a separate clean cluster,
WAL archiving and point-in-time recovery, migration rollback/forward recovery).
**Not tested or certified:** HA/failover, streaming standby promotion with
Patroni, off-site object storage/KMS, pgBackRest, pgAudit and scheduled
cron/automation on a production host. No production RPO/RTO is certified.
Values below are design targets, not measured SLAs.

## 1. Scope and architecture

- **Logical backup** (`causal_stream.pg_recovery.create_encrypted_backup`):
  `pg_dump --format=custom --no-owner --no-privileges` of the whole database
  (control-plane snapshot, schema migrations, tenant audit rows and any future
  tenant tables), compressed by pg_dump. The dump is encrypted with
  AES-256-CBC using OpenSSL, key material derived by PBKDF2-HMAC-SHA256
  (200,000 iterations by default) from a passphrase supplied through the
  environment or a file. An HMAC-SHA256 tag over the complete ciphertext
  provides encrypt-then-MAC authentication. Keys are passed to OpenSSL on
  stdin, never in argv.
- **Manifest** (`manifest.json`): format `causalstream.pg_backup.v1`,
  ciphertext/plaintext SHA-256 and sizes, cipher/KDF/iteration/salt/MAC,
  redacted source DSN, public table row counts, `pg_dump`/OpenSSL versions and
  UTC timestamp. The plaintext dump exists only in a private temporary
  directory during backup/restore and is removed in `finally`.
- **Verification** authenticates the HMAC and checks ciphertext hash, size,
  OpenSSL salt, KDF bounds and manifest safety **before** decrypting or touching
  the target. Wrong passphrase, tampered byte, truncation and malformed
  manifest are refused with `CiphertextError`.
- **Restore** decrypts to a private temporary file and runs
  `pg_restore --single-transaction --exit-on-error --no-owner --no-privileges`.
  On success it compares row counts of every manifest table with the target;
  mismatches raise `RecoveryError` (the restore transaction already rolled
  back on SQL errors; a count mismatch indicates a corrupted/wrong manifest or
  unexpected target objects and must be investigated).
- **WAL archiving/PITR**: PostgreSQL primary runs with `wal_level=replica`,
  `archive_mode=on` and `archive_command` copying completed WAL segments to an
  archive directory. A `pg_basebackup -X stream` baseline plus archived WAL is
  restored into a separate directory with `recovery.signal`,
  `restore_command`, `recovery_target_time` and
  `recovery_target_action='promote'`. The drill proves pre-target rows survive
  and post-target rows are absent.
- **Migration rollback**: `deploy/postgres/rollback/0002_tenant_rls.down.sql`
  drops `tenant_audit_events` (and its policy), revokes `causalstream_app`
  grants and removes the `schema_migrations` row. The cluster-global
  `causalstream_app` role is intentionally retained because roles are shared
  across databases; drop it manually after checking dependencies. Re-running
  `apply_migrations` is the forward-recovery path and recreates the table,
  forced RLS policy and grants.

## 2. Prerequisites

- PostgreSQL client/server binaries (`pg_dump`, `pg_restore`, `pg_basebackup`,
  `pg_ctl`, `initdb`, `psql`, `pg_isready`). Set `CAUSALSTREAM_PG_BIN` or use
  the bundled `pgserver` binaries. The drills used PostgreSQL 16.2.
- OpenSSL CLI (3.0.13 used in drills).
- `psycopg` (the optional `postgres` extra) for Python connections.
- Backup passphrase of at least 12 characters. Store it in a secret manager
  and inject it as `CAUSALSTREAM_BACKUP_PASSPHRASE` or a 0600 file; never put it
  in shell history, argv, manifests, logs or source control.

## 3. Commands

### 3.1 Encrypted logical backup

```bash
export CAUSALSTREAM_BACKUP_PASSPHRASE="$(cat /run/secrets/causalstream-backup-passphrase)"
python -m causal_stream.pg_recovery backup \
  --dsn "$CAUSALSTREAM_PG_ADMIN_DSN" \
  --output "/var/backups/causalstream/$(date -u +%Y%m%dT%H%M%SZ)"
```

The target directory must be new/empty. Copy the resulting directory
(`manifest.json` + `database.dump.enc`) to encrypted off-site storage with
immutable retention. The tooling does **not** upload, schedule or rotate
backups; that remains an operator/platform responsibility.

### 3.2 Verify a backup

```bash
python -m causal_stream.pg_recovery verify --backup-dir "$BACKUP_DIR"
```

Run verification after copy to off-site storage and before every restore.

### 3.3 Restore into a fresh database

Create an empty target database (never restore over a live database without a
tested maintenance procedure) and run:

```bash
python -m causal_stream.pg_recovery restore \
  --backup-dir "$BACKUP_DIR" \
  --target-dsn "$RESTORE_TARGET_DSN"
```

The command verifies the MAC/hash, restores in one transaction and compares
row counts with the manifest.

### 3.4 Scheduled restore drill

At least monthly (design target; not automated in this repository):

1. Provision a clean isolated PostgreSQL instance/cluster (separate host or
   container).
2. Restore the latest verified backup into a fresh database with the command
   above.
3. Verify expected table counts, `schema_migrations` versions
   (`0001_control_plane`, `0002_tenant_rls`), the audit hash chain in the
   control-plane snapshot/JSONL log and an application smoke request.
4. Record duration, backup timestamp, manifest hash and operator in the drill
   log; delete the restored instance after verification.

### 3.5 Point-in-time recovery (PITR)

Production prerequisites: `archive_mode=on`, an `archive_command` or
`archive_library` that ships WAL to durable storage and retries failures, a
matching `pg_basebackup` retained with its WAL, and monitoring for archiving
failures (`pg_stat_archiver.failed_count`). Our tested archive command is a
local copy for the drill only:

```ini
wal_level = replica
archive_mode = on
archive_command = 'cp "%p" "/var/lib/causalstream/wal_archive/%f"'
```

Recovery steps (run on a clean isolated instance):

1. Restore the latest base backup into an empty `PGDATA` directory (owner
   `postgres`, mode 0700).
2. Add to `postgresql.conf` (or `postgresql.auto.conf`):
   `restore_command = 'cp "/var/lib/causalstream/wal_archive/%f" "%p"'`,
   `recovery_target_time = '<UTC timestamp>'`,
   `recovery_target_action = 'promote'`.
3. Create an empty `recovery.signal` file in `PGDATA`.
4. Start PostgreSQL with `pg_ctl start`; wait until
   `SELECT pg_is_in_recovery()` returns `false` (the drill observed that
   `pg_ctl` accepts connections while recovery is still replaying WAL).
5. Validate data at the target time, run application checks, then repoint
   traffic. Keep the original primary stopped/isolated until validation is
   complete.
6. After promotion, take a fresh base backup before resuming WAL archiving
   from the new timeline.

Run the automated embedded drill (creates and deletes temporary clusters):

```bash
python -m causal_stream.pg_recovery pitr-drill --out /tmp/pitr-drill.json
```

The drill applies real migrations, writes rows before/after the target time,
arches WAL with `pg_switch_wal()`, performs `pg_basebackup`, recovers into a
clean directory and asserts pre-target rows are present and post-target rows
absent. Result from the verification run is stored in
`docs/acceptance/release-readiness-20261225/pg_pitr_drill.json`.

### 3.6 Migration rollback and forward recovery

```bash
python -m causal_stream.pg_recovery rollback --dsn "$PG_ADMIN_DSN" --version 0002_tenant_rls
```

- Down script: `deploy/postgres/rollback/0002_tenant_rls.down.sql`. It is kept
  outside `deploy/postgres/migrations/` so the forward-migration registry and
  its exact-file test stay unchanged.
- It drops `tenant_audit_events CASCADE` (removing the policy and index),
  revokes the application role's privileges on public tables/sequences/schema
  and removes the `0002_tenant_rls` row.
- Forward recovery: run `apply_migrations(dsn)` again (or re-apply
  `0002_tenant_rls.sql`); both migrations are idempotent and the test verifies
  the table, policy, grants and registry row return.
- **Warning:** rolling back 0002 deletes tenant audit mirror rows. Export them
  first if they are still needed. There is no down script for 0001 (control
  plane snapshot); forward-fix is the supported path for 0001.

### 3.7 Application database (RLS) recovery considerations

- `tenant_audit_events` is protected by enabled and forced RLS. Restores run
  as the admin/owner role; re-apply migrations and verify the policy, role
  flags (`NOSUPERUSER NOBYPASSRLS`, not a member of a privileged role) and
  table privileges after any restore.
- The restricted runtime login role (`causalstream_app` membership, login,
  password) is provisioned per environment and is not stored in backups.
  Re-provision credentials from the secret manager after restoring to a new
  cluster; never restore a production password into a test cluster.
- `pg_dump --no-owner --no-privileges` does not dump role definitions or
  ownership. Provision roles before starting the application.

## 4. Design targets (not certified)

| Objective | Design target | Current evidence |
|---|---|---|
| RPO (logical backup path) | ≤ 24 h (daily backup) with ≤ 1 h restore time for the current small datasets | Not certified; embedded drill restores in ~0.2–1 s on tiny test data |
| RPO (PITR path) | ≤ 5 min WAL shipping interval; near-zero data loss when archiving is healthy | WAL archiving/PITR drill passed locally; no continuous archiving or off-site shipping deployed |
| RTO | ≤ 1 h on a prepared replica/clean host | Not certified; no staging/production host drill, no HA failover |
| Backup retention | 35 daily, 12 weekly, 12 monthly encrypted copies off-site; restore tested monthly | Not automated; no off-site storage configured |
| Deletion | Tenant deletion/export tooling is not implemented in this pass; audit retention handled through admin maintenance | Open blocker |

RPO/RTO must be validated on the actual deployment topology before any
production/private-alpha claim. Current classification remains **Internal
development ready**; see the release blocker register.

## 5. Drill results and limitations

- `tests/test_pg_recovery.py` (embedded PostgreSQL 16.2, OpenSSL 3.0.13):
  logical backup → encrypted manifest → wrong-key/tamper/truncation refusal →
  restore into a **separate clean cluster** with row-count and content checks →
  manifest-tamper refusal → PITR drill → migration rollback and forward
  recovery. Log: `docs/acceptance/release-readiness-20261225/pg_recovery_pytest.log`.
- PITR drill output: `docs/acceptance/release-readiness-20261225/pg_pitr_drill.json`.
- Combined evidence summary: `docs/acceptance/release-readiness-20261225/pg_recovery_evidence.json`.
- Not tested/available: Patroni/etcd failover, streaming standby promotion,
  pgBackRest/pgAudit extensions, KMS-managed keys, S3/object-lock off-site
  storage, network-failure injection during backup/restore, multi-TB restore
  timing, cron scheduling and alerting. These remain blocked by the absence of
  a production-like environment and must not be claimed as delivered.
