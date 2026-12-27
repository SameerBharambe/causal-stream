"""Recovery drills for PostgreSQL: encrypted backup/restore, PITR and rollback.

These tests use real PostgreSQL 16 binaries bundled with the optional
``pgserver`` package and the OpenSSL CLI. They skip cleanly when either tool is
not installed. They never touch a production server or an external DSN.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from causal_stream.pg_recovery import (
    BACKUP_FORMAT,
    MANIFEST_NAME,
    CiphertextError,
    EmbeddedPostgresCluster,
    RecoveryError,
    create_encrypted_backup,
    decrypt_backup_file,
    find_pg_binaries,
    restore_encrypted_backup,
    rollback_migration,
    run_pitr_drill,
    verify_encrypted_backup,
)

PASSPHRASE = "correct-horse-battery-staple-2026"
WRONG_PASSPHRASE = "wrong-horse-battery-staple-2026"


@pytest.fixture(scope="module")
def pg_binaries() -> dict[str, str]:
    try:
        return find_pg_binaries()
    except RecoveryError as exc:
        pytest.skip(f"PostgreSQL binaries unavailable: {exc}")


@pytest.fixture
def psycopg_module() -> Any:
    return pytest.importorskip("psycopg")


@contextlib.contextmanager
def _cluster(
    root: Path, name: str, *, pg_bin_dir: str | None = None
) -> Iterator[EmbeddedPostgresCluster]:
    cluster = EmbeddedPostgresCluster(root / name, pg_bin_dir=pg_bin_dir, start=True)
    try:
        yield cluster
    finally:
        cluster.cleanup()


def _create_database(cluster: EmbeddedPostgresCluster, name: str) -> str:
    import psycopg

    with psycopg.connect(cluster.dsn(), autocommit=True) as connection:
        connection.execute(f'CREATE DATABASE "{name}"')
    return cluster.dsn(name)


def test_find_pg_binaries_returns_required_tools() -> None:
    try:
        binaries = find_pg_binaries()
    except RecoveryError:
        pytest.skip("PostgreSQL binaries unavailable")
    for name in (
        "initdb",
        "pg_basebackup",
        "pg_ctl",
        "pg_dump",
        "pg_isready",
        "pg_restore",
        "psql",
    ):
        assert Path(binaries[name]).is_file()


def test_encrypted_backup_file_refuses_tamper_truncation_and_wrong_key(tmp_path: Path) -> None:
    if shutil.which("openssl") is None:
        pytest.skip("OpenSSL CLI unavailable")
    from causal_stream.pg_recovery import _openssl_encrypt

    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"causalstream backup payload\n" * 1000)
    cipher_dir = tmp_path / "cipher"
    cipher_dir.mkdir()
    cipher = cipher_dir / "database.dump.enc"
    _openssl_encrypt(plain, cipher, PASSPHRASE, 100_000)
    salt = cipher.read_bytes()[8:16]
    from causal_stream.pg_recovery import _ciphertext_mac, _sha256_file

    mac = _ciphertext_mac(cipher, PASSPHRASE, salt, 100_000)
    manifest = {
        "format": BACKUP_FORMAT,
        "ciphertext": {
            "file": "database.dump.enc",
            "sha256": _sha256_file(cipher),
            "bytes": cipher.stat().st_size,
            "cipher": "aes-256-cbc",
            "kdf": "pbkdf2-hmac-sha256",
            "iterations": 100_000,
            "salt_hex": salt.hex(),
            "mac": "hmac-sha256",
            "mac_hex": mac,
        },
        "dump": {
            "file": "database.dump.enc",
            "plaintext_sha256": _sha256_file(plain),
            "plaintext_bytes": plain.stat().st_size,
        },
    }
    (cipher_dir / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    verified = verify_encrypted_backup(cipher_dir, PASSPHRASE)
    assert verified["valid"] is True

    decrypted = tmp_path / "decrypted.bin"
    decrypt_backup_file(cipher_dir, decrypted, PASSPHRASE)
    assert decrypted.read_bytes() == plain.read_bytes()
    assert decrypted.stat().st_mode & 0o077 == 0

    with pytest.raises(CiphertextError, match="authentication failed"):
        verify_encrypted_backup(cipher_dir, WRONG_PASSPHRASE)

    original = cipher.read_bytes()
    tampered = bytearray(original)
    tampered[-1] ^= 0x01
    cipher.write_bytes(bytes(tampered))
    with pytest.raises(CiphertextError):
        verify_encrypted_backup(cipher_dir, PASSPHRASE)

    cipher.write_bytes(original)
    cipher.write_bytes(original[:-5])
    with pytest.raises(CiphertextError):
        verify_encrypted_backup(cipher_dir, PASSPHRASE)

    cipher.write_bytes(original)
    manifest["ciphertext"]["iterations"] = 1
    (cipher_dir / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CiphertextError, match="iterations"):
        verify_encrypted_backup(cipher_dir, PASSPHRASE)


def test_encrypted_logical_backup_restores_into_separate_clean_cluster(
    tmp_path: Path, pg_binaries: dict[str, str], psycopg_module: Any
) -> None:
    if shutil.which("openssl") is None:
        pytest.skip("OpenSSL CLI unavailable")
    from causal_stream.postgres_store import apply_migrations

    source_root = tmp_path / "source-cluster"
    target_root = tmp_path / "target-cluster"
    with _cluster(source_root, "pg", pg_bin_dir=pg_binaries["pg_bin_dir"]) as source:
        source_dsn = _create_database(source, "causalstream_source")
        assert apply_migrations(source_dsn) == [
            "0001_control_plane",
            "0002_tenant_rls",
            "0003_tenant_outbox",
            "0004_tenant_business_data",
        ]
        with psycopg_module.connect(source_dsn, autocommit=True) as connection:
            connection.execute(
                "INSERT INTO control_plane_snapshot "
                "(id, revision, schema_version, updated_at, checksum, payload) "
                "VALUES (1, 7, 1, 1700000000.0, 'checksum', '{\"tenant_count\": 2}')"
            )
            connection.execute(
                "INSERT INTO tenant_audit_events (tenant_id, event_key, payload) VALUES "
                "('alpha', 'audit:1', '{\"action\": \"key.create\"}'), "
                "('alpha', 'audit:2', '{\"action\": \"catalog.upsert\"}'), "
                "('beta', 'audit:3', '{\"action\": \"key.create\"}')"
            )
        backup_dir = tmp_path / "backup-20261225"
        created = create_encrypted_backup(
            source_dsn, backup_dir, PASSPHRASE, pg_bin_dir=pg_binaries["pg_bin_dir"]
        )
        manifest = created["manifest"]
        assert manifest["format"] == BACKUP_FORMAT
        assert manifest["tables"] == {
            "control_plane_snapshot": 1,
            "dead_letter_events": 0,
            "idempotency_keys": 0,
            "inbox_events": 0,
            "outbox_events": 0,
            "schema_migrations": 4,
            "tenant_audit_events": 3,
            "tenant_catalog_items": 0,
            "tenant_decisions": 0,
            "tenant_feature_records": 0,
            "tenant_interaction_events": 0,
            "tenant_outcomes": 0,
        }
        assert "password" not in manifest["source_dsn_redacted"].lower()
        assert (backup_dir / "database.dump.enc").is_file()
        verified = verify_encrypted_backup(backup_dir, PASSPHRASE)
        assert verified["valid"] is True
        assert verified["ciphertext_sha256"] == manifest["ciphertext"]["sha256"]

        with _cluster(target_root, "pg", pg_bin_dir=pg_binaries["pg_bin_dir"]) as target:
            target_dsn = _create_database(target, "causalstream_restored")
            # Wrong key and tampered ciphertext must not modify the empty target.
            with pytest.raises(CiphertextError):
                restore_encrypted_backup(backup_dir, target_dsn, WRONG_PASSPHRASE)
            with psycopg_module.connect(target_dsn) as connection:
                tables = connection.execute(
                    "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
                ).fetchall()
            assert tables == []

            restored = restore_encrypted_backup(backup_dir, target_dsn, PASSPHRASE)
            assert restored["restored"] is True
            assert restored["tables"] == manifest["tables"]
            assert restored["target_dsn_redacted"].startswith("postgresql://postgres@")
            with psycopg_module.connect(target_dsn) as connection:
                rows = connection.execute(
                    "SELECT tenant_id, event_key FROM tenant_audit_events ORDER BY id"
                ).fetchall()
                snapshot = connection.execute(
                    "SELECT revision, payload FROM control_plane_snapshot WHERE id = 1"
                ).fetchone()
            assert rows == [("alpha", "audit:1"), ("alpha", "audit:2"), ("beta", "audit:3")]
            assert snapshot == (7, '{"tenant_count": 2}')

            # Restoring into a non-empty target without clean=True is refused.
            with pytest.raises(RecoveryError, match="target database is not empty"):
                restore_encrypted_backup(backup_dir, target_dsn, PASSPHRASE)

            tampered_manifest = dict(manifest)
            tampered_manifest["tables"] = {**manifest["tables"], "tenant_audit_events": 999}
            tampered_dir = tmp_path / "backup-tampered-manifest"
            shutil.copytree(backup_dir, tampered_dir)
            (tampered_dir / MANIFEST_NAME).write_text(
                json.dumps(tampered_manifest), encoding="utf-8"
            )
            with pytest.raises(RecoveryError, match="row counts do not match"):
                restore_encrypted_backup(tampered_dir, target_dsn, PASSPHRASE, clean=True)


def test_pitr_drill_recovers_pre_target_and_excludes_post_target(
    tmp_path: Path, pg_binaries: dict[str, str]
) -> None:
    pytest.importorskip("psycopg")
    result = run_pitr_drill(tmp_path / "pitr", pg_bin_dir=pg_binaries["pg_bin_dir"])
    assert result["verified"] is True
    assert result["pre_target_rows"] == 2
    assert result["post_target_rows"] == 0
    assert result["in_recovery_after_promote"] is False
    assert [row["id"] for row in result["recovered_rows"]] == [1, 2]
    assert result["migration_versions"] == [
        "0001_control_plane",
        "0002_tenant_rls",
        "0003_tenant_outbox",
        "0004_tenant_business_data",
    ]
    assert result["archived_segments"] >= 1
    assert result["wal_segment_archived"].startswith("00000001")
    assert result["total_s"] > 0
    # The drill removes its temporary clusters unless artifacts are requested.
    assert not (tmp_path / "pitr").exists()


def test_migration_down_and_forward_recovery(
    tmp_path: Path, pg_binaries: dict[str, str], psycopg_module: Any
) -> None:
    from causal_stream.postgres_store import apply_migrations

    with _cluster(tmp_path / "rollback", "pg", pg_bin_dir=pg_binaries["pg_bin_dir"]) as cluster:
        dsn = _create_database(cluster, "causalstream_rollback")
        assert apply_migrations(dsn) == [
            "0001_control_plane",
            "0002_tenant_rls",
            "0003_tenant_outbox",
            "0004_tenant_business_data",
        ]
        rollback = rollback_migration(dsn, "0002_tenant_rls")
        assert rollback["rolled_back"] == "0002_tenant_rls"
        with psycopg_module.connect(dsn) as connection:
            assert connection.execute("SELECT to_regclass('tenant_audit_events')").fetchone() == (
                None,
            )
            assert connection.execute(
                "SELECT to_regclass('control_plane_snapshot')"
            ).fetchone() == ("control_plane_snapshot",)
            versions = connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
            grants = connection.execute(
                "SELECT has_table_privilege('causalstream_app', 'control_plane_snapshot', 'SELECT')"
            ).fetchone()
            outbox_grants = connection.execute(
                "SELECT has_table_privilege('causalstream_app', 'outbox_events', 'SELECT'), "
                "has_table_privilege('causalstream_app', 'outbox_events', 'INSERT'), "
                "has_table_privilege('causalstream_app', 'dead_letter_events', 'SELECT')"
            ).fetchone()
        assert versions == [
            ("0001_control_plane",),
            ("0003_tenant_outbox",),
            ("0004_tenant_business_data",),
        ]
        assert grants == (False,)
        assert outbox_grants == (True, True, True)
        with pytest.raises(RecoveryError, match="not found"):
            rollback_migration(dsn, "9999_missing")
        # Forward recovery: re-applying migrations recreates the table and policy.
        assert apply_migrations(dsn) == [
            "0001_control_plane",
            "0002_tenant_rls",
            "0003_tenant_outbox",
            "0004_tenant_business_data",
        ]
        with psycopg_module.connect(dsn) as connection:
            assert connection.execute("SELECT to_regclass('tenant_audit_events')").fetchone() == (
                "tenant_audit_events",
            )
            policy = connection.execute(
                "SELECT policyname FROM pg_policies WHERE tablename = 'tenant_audit_events'"
            ).fetchall()
            versions = connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
        assert policy == [("tenant_isolation",)]
        assert versions == [
            ("0001_control_plane",),
            ("0002_tenant_rls",),
            ("0003_tenant_outbox",),
            ("0004_tenant_business_data",),
        ]
