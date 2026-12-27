"""PostgreSQL logical backup, encryption, restore, PITR and rollback drills.

This module complements the SQLite :mod:`causal_stream.backup` tooling with a
production-shaped PostgreSQL recovery path:

* custom-format ``pg_dump`` backups encrypted with AES-256-CBC (PBKDF2-HMAC-
  SHA-256 key derivation through the OpenSSL CLI) and authenticated with an
  encrypt-then-MAC HMAC-SHA256 tag;
* a manifest with ciphertext/plaintext hashes, row counts for every public
  table and a redacted source DSN;
* verification that refuses tampered, truncated, re-keyed or wrong-key
  backups before any restore starts;
* restore into a target database with post-restore row-count verification;
* a real WAL archiving and point-in-time recovery (PITR) drill using embedded
  PostgreSQL 16 binaries, plus a migration rollback procedure.

Only the Python standard library, ``psycopg`` (already the optional PostgreSQL
extra) and the OpenSSL/PostgreSQL command-line tools are used. No new runtime
dependency is introduced. HA/failover, offsite storage, KMS and scheduled
scheduling are operational concerns documented in
``deploy/postgres/RECOVERY_RUNBOOK.md``; none of them are claimed here.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .postgres_store import apply_migrations, redact_dsn

__all__ = [
    "BACKUP_FORMAT",
    "CiphertextError",
    "EmbeddedPostgresCluster",
    "RecoveryError",
    "create_encrypted_backup",
    "decrypt_backup_file",
    "find_pg_binaries",
    "rollback_migration",
    "run_pitr_drill",
    "restore_encrypted_backup",
    "verify_encrypted_backup",
]

BACKUP_FORMAT = "causalstream.pg_backup.v1"
MANIFEST_NAME = "manifest.json"
CIPHERTEXT_NAME = "database.dump.enc"
KDF_NAME = "pbkdf2-hmac-sha256"
CIPHER_NAME = "aes-256-cbc"
MAC_NAME = "hmac-sha256"
MIN_KDF_ITERATIONS = 100_000
DEFAULT_KDF_ITERATIONS = 200_000
MAX_KDF_ITERATIONS = 5_000_000
MIN_PASSPHRASE_LENGTH = 12
_PG_BINARY_NAMES = (
    "initdb",
    "pg_basebackup",
    "pg_ctl",
    "pg_dump",
    "pg_isready",
    "pg_restore",
    "psql",
)
_ROLLBACK_DIR = Path(__file__).resolve().parents[2] / "deploy" / "postgres" / "rollback"


class RecoveryError(RuntimeError):
    """Raised when a backup, restore, rollback or drill operation fails."""


class CiphertextError(RecoveryError):
    """Raised when encrypted backup integrity or authentication fails."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_passphrase(passphrase: str) -> str:
    if not isinstance(passphrase, str) or len(passphrase) < MIN_PASSPHRASE_LENGTH:
        raise ValueError(f"backup passphrase must be at least {MIN_PASSPHRASE_LENGTH} characters")
    return passphrase


def find_pg_binaries(pg_bin_dir: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Locate PostgreSQL client/server binaries.

    Search order: explicit argument, ``CAUSALSTREAM_PG_BIN``, the ``pgserver``
    package's bundled ``pginstall/bin`` directory, then ``PATH``.
    """
    candidates: list[Path] = []
    if pg_bin_dir is not None:
        candidates.append(Path(pg_bin_dir))
    env_dir = os.environ.get("CAUSALSTREAM_PG_BIN", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        import pgserver

        candidates.append(Path(pgserver.__file__).resolve().parent / "pginstall" / "bin")
    except Exception:  # pragma: no cover - pgserver is an optional test dependency
        pass
    path_lookup = shutil.which("postgres")
    if path_lookup:
        candidates.append(Path(path_lookup).resolve().parent)
    for directory in candidates:
        resolved: dict[str, str] = {}
        for name in _PG_BINARY_NAMES:
            candidate = directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved[name] = str(candidate)
        if len(resolved) == len(_PG_BINARY_NAMES):
            resolved["pg_bin_dir"] = str(directory)
            return resolved
    raise RecoveryError(
        "PostgreSQL binaries were not found; set CAUSALSTREAM_PG_BIN or install pgserver"
    )


def _openssl_binary() -> str:
    binary = shutil.which("openssl")
    if not binary:
        raise RecoveryError("OpenSSL CLI is required for encrypted PostgreSQL backups")
    return binary


def _openssl_version() -> str:
    try:
        result = subprocess.run(
            [_openssl_binary(), "version"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - environment guard
        return "unknown"
    return result.stdout.strip()


def _mac_key(passphrase: str, salt: bytes, iterations: int) -> bytes:
    material = (passphrase.encode("utf-8"), b"causalstream-pgbackup-mac:" + salt)
    return hashlib.pbkdf2_hmac("sha256", material[0], material[1], iterations, dklen=32)


def _ciphertext_mac(ciphertext_path: Path, passphrase: str, salt: bytes, iterations: int) -> str:
    digest = hmac.new(_mac_key(passphrase, salt, iterations), digestmod=hashlib.sha256)
    with ciphertext_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_openssl_salt(ciphertext_path: Path) -> bytes:
    with ciphertext_path.open("rb") as handle:
        header = handle.read(16)
    if len(header) != 16 or header[:8] != b"Salted__":
        raise CiphertextError("ciphertext does not have an OpenSSL salted header")
    return header[8:16]


def _openssl_encrypt(plain_path: Path, cipher_path: Path, passphrase: str, iterations: int) -> None:
    command = [
        _openssl_binary(),
        "enc",
        "-aes-256-cbc",
        "-pbkdf2",
        "-iter",
        str(iterations),
        "-salt",
        "-pass",
        "stdin",
        "-in",
        str(plain_path),
        "-out",
        str(cipher_path),
    ]
    result = subprocess.run(
        command, check=False, input=(passphrase + "\n").encode("utf-8"), capture_output=True
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise RecoveryError(f"OpenSSL encryption failed: {detail}")


def _openssl_decrypt(cipher_path: Path, plain_path: Path, passphrase: str, iterations: int) -> None:
    command = [
        _openssl_binary(),
        "enc",
        "-d",
        "-aes-256-cbc",
        "-pbkdf2",
        "-iter",
        str(iterations),
        "-pass",
        "stdin",
        "-in",
        str(cipher_path),
        "-out",
        str(plain_path),
    ]
    result = subprocess.run(
        command, check=False, input=(passphrase + "\n").encode("utf-8"), capture_output=True
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise CiphertextError(f"OpenSSL decryption failed: {detail}")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".{path.name}.tmp-{secrets.token_hex(4)}")
    temporary.write_text(raw, encoding="utf-8")
    os.replace(temporary, path)


def _connection_cli(dsn: str) -> tuple[str, dict[str, str]]:
    """Return a password-free conninfo argument and environment for libpq tools."""
    try:
        import psycopg.conninfo
    except ImportError as exc:  # pragma: no cover - optional PostgreSQL extra
        raise RecoveryError("psycopg is required for PostgreSQL backup operations") from exc
    try:
        params = psycopg.conninfo.conninfo_to_dict(str(dsn))
    except Exception as exc:
        raise RecoveryError(f"invalid PostgreSQL DSN: {exc}") from exc
    env = dict(os.environ)
    password = params.pop("password", None)
    if password is not None:
        env["PGPASSWORD"] = str(password)
    if "sslpassword" in params:
        raise RecoveryError(
            "sslpassword in DSN is not supported; use ~/.pgpass, a service file or "
            "PGSSLMODE=verify-full with an agent"
        )
    parts: list[str] = []
    for key, value in params.items():
        if value is None:
            continue
        text = str(value)
        if not text or any(char.isspace() for char in text) or "'" in text or "\\" in text:
            escaped = text.replace("\\", "\\\\").replace("'", "\\'")
            parts.append(f"{key}='{escaped}'")
        else:
            parts.append(f"{key}={text}")
    return " ".join(parts), env


def _table_row_counts(dsn: str) -> tuple[str, dict[str, int]]:
    import psycopg
    from psycopg import sql

    try:
        with psycopg.connect(str(dsn), connect_timeout=10) as connection:
            database_row = connection.execute("SELECT current_database()").fetchone()
            if database_row is None:
                raise RecoveryError("cannot read current database name")
            database_name = str(database_row[0])
            names = [
                str(row[0])
                for row in connection.execute(
                    "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
                ).fetchall()
            ]
            counts: dict[str, int] = {}
            for table in names:
                row = connection.execute(
                    sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
                ).fetchone()
                if row is None:
                    raise RecoveryError(f"count query returned no row for table {table}")
                counts[table] = int(row[0])
    except Exception as exc:
        raise RecoveryError(f"cannot inspect PostgreSQL database: {exc}") from exc
    return database_name, counts


def _pg_dump_version(binaries: Mapping[str, str]) -> str:
    result = subprocess.run(
        [binaries["pg_dump"], "--version"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


def create_encrypted_backup(
    dsn: str,
    output_dir: str | os.PathLike[str],
    passphrase: str,
    *,
    pg_bin_dir: str | os.PathLike[str] | None = None,
    iterations: int = DEFAULT_KDF_ITERATIONS,
) -> dict[str, Any]:
    """Create an encrypted custom-format ``pg_dump`` backup plus manifest.

    The plaintext dump exists only in a private temporary directory and is
    removed before returning. The output directory must not contain a previous
    backup (use a new versioned directory per run).
    """
    secret = _validate_passphrase(passphrase)
    if not MIN_KDF_ITERATIONS <= int(iterations) <= MAX_KDF_ITERATIONS:
        raise ValueError(f"iterations must be in [{MIN_KDF_ITERATIONS}, {MAX_KDF_ITERATIONS}]")
    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise RecoveryError(f"backup directory is not empty: {target}")
    binaries = find_pg_binaries(pg_bin_dir)
    conninfo, env = _connection_cli(dsn)
    database_name, before_counts = _table_row_counts(dsn)
    target.mkdir(parents=True, exist_ok=True)
    ciphertext_path = target / CIPHERTEXT_NAME
    dump_version = _pg_dump_version(binaries)
    workspace = Path(tempfile.mkdtemp(prefix="causalstream-pg-dump-"))
    try:
        plain_path = workspace / "database.dump"
        command = [
            binaries["pg_dump"],
            "--format=custom",
            "--no-owner",
            "--no-privileges",
            "--no-password",
            f"--dbname={conninfo}",
            f"--file={plain_path}",
        ]
        result = subprocess.run(command, check=False, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-400:]
            raise RecoveryError(f"pg_dump failed: {detail}")
        if not plain_path.is_file() or plain_path.stat().st_size == 0:
            raise RecoveryError("pg_dump produced no output")
        plaintext_sha256 = _sha256_file(plain_path)
        plaintext_bytes = plain_path.stat().st_size
        _openssl_encrypt(plain_path, ciphertext_path, secret, int(iterations))
        salt = _parse_openssl_salt(ciphertext_path)
        mac_hex = _ciphertext_mac(ciphertext_path, secret, salt, int(iterations))
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    after_counts = _table_row_counts(dsn)[1]
    if after_counts != before_counts:
        raise RecoveryError(
            "table row counts changed during pg_dump; pause writes and retry the backup"
        )
    manifest: dict[str, Any] = {
        "format": BACKUP_FORMAT,
        "created_at": _utc_now(),
        "database": database_name,
        "source_dsn_redacted": redact_dsn(str(dsn)),
        "dump": {
            "file": CIPHERTEXT_NAME,
            "format": "pg_dump_custom",
            "pg_dump_version": dump_version,
            "plaintext_sha256": plaintext_sha256,
            "plaintext_bytes": plaintext_bytes,
        },
        "ciphertext": {
            "file": CIPHERTEXT_NAME,
            "sha256": _sha256_file(ciphertext_path),
            "bytes": ciphertext_path.stat().st_size,
            "cipher": CIPHER_NAME,
            "kdf": KDF_NAME,
            "iterations": int(iterations),
            "salt_hex": salt.hex(),
            "mac": MAC_NAME,
            "mac_hex": mac_hex,
        },
        "tables": after_counts,
        "tables_at_dump_start": before_counts,
        "tools": {
            "openssl": _openssl_version(),
            "pg_bin_dir": binaries["pg_bin_dir"],
        },
    }
    _atomic_write_json(target / MANIFEST_NAME, manifest)
    return {
        "backup_dir": str(target),
        "manifest": manifest,
        "manifest_path": str(target / MANIFEST_NAME),
    }


def _load_manifest(backup_dir: Path) -> dict[str, Any]:
    manifest_path = backup_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise CiphertextError(f"backup manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CiphertextError(f"backup manifest is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != BACKUP_FORMAT:
        raise CiphertextError("unsupported backup manifest format")
    return manifest


def _validate_manifest(
    manifest: Mapping[str, Any], backup_dir: Path
) -> tuple[Path, dict[str, Any]]:
    cipher = manifest.get("ciphertext")
    dump = manifest.get("dump")
    if not isinstance(cipher, dict) or not isinstance(dump, dict):
        raise CiphertextError("backup manifest is missing dump/ciphertext sections")
    if cipher.get("cipher") != CIPHER_NAME or cipher.get("kdf") != KDF_NAME:
        raise CiphertextError("unsupported backup cipher or KDF")
    if cipher.get("mac") != MAC_NAME:
        raise CiphertextError("unsupported backup MAC")
    iterations = cipher.get("iterations")
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise CiphertextError("backup manifest iterations are invalid")
    if not MIN_KDF_ITERATIONS <= iterations <= MAX_KDF_ITERATIONS:
        raise CiphertextError("backup manifest iterations are outside the accepted range")
    file_name = cipher.get("file")
    if not isinstance(file_name, str) or Path(file_name).name != file_name:
        raise CiphertextError("backup manifest file name is unsafe")
    ciphertext_path = backup_dir / file_name
    if not ciphertext_path.is_file():
        raise CiphertextError(f"encrypted backup file is missing: {ciphertext_path}")
    return ciphertext_path, dump


def verify_encrypted_backup(
    backup_dir: str | os.PathLike[str],
    passphrase: str,
    *,
    decrypt_to: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Authenticate and validate an encrypted backup without restoring it.

    MAC verification runs over the complete ciphertext before decryption, so a
    wrong passphrase, tampered byte or truncated file is refused with
    :class:`CiphertextError`. When ``decrypt_to`` is given, the plaintext is
    decrypted to that path (mode ``0600``) and its hash and size are checked.
    """
    try:
        secret = _validate_passphrase(passphrase)
    except ValueError as exc:
        raise CiphertextError(str(exc)) from exc
    directory = Path(backup_dir)
    manifest = _load_manifest(directory)
    ciphertext_path, dump = _validate_manifest(manifest, directory)
    cipher = manifest["ciphertext"]
    expected_digest = str(cipher.get("sha256", ""))
    try:
        salt_header = _parse_openssl_salt(ciphertext_path)
    except CiphertextError:
        raise
    if salt_header.hex() != cipher.get("salt_hex"):
        raise CiphertextError("ciphertext salt does not match the manifest")
    if ciphertext_path.stat().st_size != int(cipher.get("bytes", -1)):
        raise CiphertextError("ciphertext size does not match the manifest")
    if not hmac.compare_digest(_sha256_file(ciphertext_path), expected_digest):
        raise CiphertextError("ciphertext SHA-256 does not match the manifest")
    computed_mac = _ciphertext_mac(ciphertext_path, secret, salt_header, int(cipher["iterations"]))
    if not hmac.compare_digest(computed_mac, str(cipher.get("mac_hex", ""))):
        raise CiphertextError("backup authentication failed (wrong passphrase or tampered file)")
    result: dict[str, Any] = {
        "valid": True,
        "backup_dir": str(directory.resolve()),
        "format": BACKUP_FORMAT,
        "manifest": manifest,
        "ciphertext_sha256": expected_digest,
        "plaintext_sha256": str(dump.get("plaintext_sha256", "")),
    }
    if decrypt_to is not None:
        plaintext_path = Path(decrypt_to)
        plaintext_path.parent.mkdir(parents=True, exist_ok=True)
        _openssl_decrypt(ciphertext_path, plaintext_path, secret, int(cipher["iterations"]))
        with contextlib.suppress(OSError):
            plaintext_path.chmod(0o600)
        if plaintext_path.stat().st_size != int(dump.get("plaintext_bytes", -1)):
            plaintext_path.unlink(missing_ok=True)
            raise CiphertextError("decrypted dump size does not match the manifest")
        if not hmac.compare_digest(_sha256_file(plaintext_path), str(dump.get("plaintext_sha256"))):
            plaintext_path.unlink(missing_ok=True)
            raise CiphertextError("decrypted dump SHA-256 does not match the manifest")
        result["decrypted_path"] = str(plaintext_path)
    return result


def decrypt_backup_file(
    backup_dir: str | os.PathLike[str], destination: str | os.PathLike[str], passphrase: str
) -> dict[str, Any]:
    """Verify authentication and decrypt the dump to ``destination``."""
    return verify_encrypted_backup(backup_dir, passphrase, decrypt_to=destination)


def _ensure_restore_roles(dsn: str) -> None:
    """Create CausalStream cluster roles required by RLS policies before restore.

    PostgreSQL roles are cluster-global and ``pg_dump`` emits policies that
    reference ``causalstream_app`` and ``causalstream_outbox_dispatcher``.
    Restoring into a clean cluster therefore needs these roles to exist first.
    The roles are created NOLOGIN/NOBYPASSRLS to match the migrations; existing
    roles are left untouched.
    """
    import psycopg
    from psycopg import sql

    role_specs = (
        "causalstream_app",
        "causalstream_outbox_dispatcher",
    )
    try:
        with psycopg.connect(str(dsn), connect_timeout=10) as connection:
            for role in role_specs:
                exists = connection.execute(
                    "SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)
                ).fetchone()
                if exists is None:
                    connection.execute(
                        sql.SQL(
                            "CREATE ROLE {} NOLOGIN NOSUPERUSER NOCREATEDB "
                            "NOCREATEROLE NOINHERIT NOBYPASSRLS"
                        ).format(sql.Identifier(role))
                    )
            connection.commit()
    except psycopg.Error as exc:
        raise RecoveryError(
            "cannot ensure restore roles exist (target role needs permission to "
            f"create cluster roles): {exc}"
        ) from exc


def restore_encrypted_backup(
    backup_dir: str | os.PathLike[str],
    target_dsn: str,
    passphrase: str,
    *,
    pg_bin_dir: str | os.PathLike[str] | None = None,
    clean: bool = False,
) -> dict[str, Any]:
    """Verify, decrypt and restore a backup into ``target_dsn``.

    Restore uses ``pg_restore --single-transaction --exit-on-error`` so a
    failure leaves the target unchanged. Row counts of every table recorded in
    the manifest are verified after restore; a mismatch raises
    :class:`RecoveryError`. The plaintext dump is removed in a ``finally`` block.
    """
    verified = verify_encrypted_backup(backup_dir, passphrase)
    manifest = verified["manifest"]
    binaries = find_pg_binaries(pg_bin_dir)
    conninfo, env = _connection_cli(target_dsn)
    _existing_db, existing_tables = _table_row_counts(target_dsn)
    if existing_tables and not clean:
        raise RecoveryError(
            "target database is not empty; refusing restore without clean=True into tables: "
            f"{sorted(existing_tables)}"
        )
    _ensure_restore_roles(str(target_dsn))
    workspace = Path(tempfile.mkdtemp(prefix="causalstream-pg-restore-"))
    started = time.perf_counter()
    try:
        plaintext_path = workspace / "database.dump"
        decrypt_backup_file(backup_dir, plaintext_path, passphrase)
        command = [
            binaries["pg_restore"],
            "--no-owner",
            "--no-privileges",
            "--single-transaction",
            "--exit-on-error",
            "--no-password",
            f"--dbname={conninfo}",
        ]
        if clean:
            command.extend(["--clean", "--if-exists"])
        command.append(str(plaintext_path))
        result = subprocess.run(command, check=False, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-500:]
            raise RecoveryError(f"pg_restore failed: {detail}")
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    _database_name, restored_counts = _table_row_counts(target_dsn)
    expected = {str(k): int(v) for k, v in dict(manifest.get("tables") or {}).items()}
    mismatches = {
        table: {"expected": count, "actual": restored_counts.get(table)}
        for table, count in expected.items()
        if restored_counts.get(table) != count
    }
    extra_tables = sorted(set(restored_counts) - set(expected))
    if mismatches:
        raise RecoveryError(f"restored row counts do not match manifest: {mismatches}")
    if extra_tables:
        raise RecoveryError(
            f"restored target contains unexpected pre-existing tables: {extra_tables}"
        )
    return {
        "restored": True,
        "backup_dir": verified["backup_dir"],
        "target_dsn_redacted": redact_dsn(str(target_dsn)),
        "tables": restored_counts,
        "extra_tables": extra_tables,
        "ciphertext_sha256": verified["ciphertext_sha256"],
        "duration_s": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# Embedded PostgreSQL clusters and PITR drill
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _run_checked(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 120.0,
    description: str = "command",
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            list(command),
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RecoveryError(f"{description} failed to run: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-700:]
        raise RecoveryError(f"{description} failed (exit {result.returncode}): {detail}")
    return result


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class EmbeddedPostgresCluster:
    """A temporary PostgreSQL cluster launched from bundled pgserver binaries."""

    def __init__(
        self,
        workdir: str | os.PathLike[str],
        *,
        pg_bin_dir: str | os.PathLike[str] | None = None,
        archive_dir: str | os.PathLike[str] | None = None,
        port: int | None = None,
        start: bool = True,
    ) -> None:
        self.workdir = Path(workdir)
        self.data_dir = self.workdir / "data"
        self.log_path = self.workdir / "postgres.log"
        preferred_socket_dir = self.workdir / "sock"
        self._owns_socket_dir = len(str(preferred_socket_dir)) > 80
        if self._owns_socket_dir:
            # Unix-domain socket paths have a short platform limit; pytest temp paths
            # can exceed it, so use a short private directory outside the workdir.
            self.socket_dir = Path(tempfile.mkdtemp(prefix="cspgsock-"))
        else:
            self.socket_dir = preferred_socket_dir
        self.archive_dir = Path(archive_dir) if archive_dir is not None else None
        self.port = int(port) if port is not None else _free_port()
        self.binaries = find_pg_binaries(pg_bin_dir)
        self._started = False
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.socket_dir.mkdir(parents=True, exist_ok=True)
        if self.archive_dir is not None:
            self.archive_dir.mkdir(parents=True, exist_ok=True)
        if not (self.data_dir / "PG_VERSION").exists():
            self._initdb()
        if start:
            self.start()

    def _initdb(self) -> None:
        _run_checked(
            [
                self.binaries["initdb"],
                "-D",
                str(self.data_dir),
                "-U",
                "postgres",
                "--auth=trust",
                "--no-locale",
                "-E",
                "UTF8",
            ],
            timeout=120.0,
            description="initdb",
        )
        lines = [
            "",
            "# causalstream embedded drill configuration",
            f"port = {self.port}",
            "listen_addresses = '127.0.0.1'",
            f"unix_socket_directories = {_sql_literal(str(self.socket_dir))}",
            "wal_level = replica",
            "max_wal_senders = 4",
            "wal_keep_size = '64MB'",
        ]
        if self.archive_dir is not None:
            archive_command = f'cp "%p" "{self.archive_dir}/%f"'
            lines.extend(
                [
                    "archive_mode = on",
                    f"archive_command = {_sql_literal(archive_command)}",
                ]
            )
        else:
            lines.append("archive_mode = off")
        with (self.data_dir / "postgresql.conf").open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        with contextlib.suppress(OSError):
            self.data_dir.chmod(0o700)

    def start(self) -> None:
        if self._started:
            return
        _run_checked(
            [
                self.binaries["pg_ctl"],
                "-D",
                str(self.data_dir),
                "-l",
                str(self.log_path),
                "-w",
                "-t",
                "60",
                "start",
            ],
            timeout=90.0,
            description="pg_ctl start",
        )
        self._started = True

    def stop(self, *, mode: str = "fast") -> None:
        if not self._started:
            return
        with contextlib.suppress(RecoveryError):
            _run_checked(
                [
                    self.binaries["pg_ctl"],
                    "-D",
                    str(self.data_dir),
                    "-m",
                    mode,
                    "-w",
                    "-t",
                    "60",
                    "stop",
                ],
                timeout=90.0,
                description="pg_ctl stop",
            )
        self._started = False

    @property
    def started(self) -> bool:
        return self._started

    def dsn(self, database: str = "postgres") -> str:
        return f"postgresql://postgres@127.0.0.1:{self.port}/{database}?connect_timeout=10"

    def log_tail(self, limit: int = 2500) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-limit:]
        except OSError:
            return ""

    def cleanup(self) -> None:
        self.stop()
        shutil.rmtree(self.workdir, ignore_errors=True)
        if self._owns_socket_dir:
            shutil.rmtree(self.socket_dir, ignore_errors=True)


def _wait_archived(archive_dir: Path, wal_name: str, *, timeout: float = 30.0) -> Path:
    path = archive_dir / wal_name
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return path
        time.sleep(0.05)
    raise RecoveryError(f"WAL segment {wal_name} was not archived within {timeout:.0f}s")


def run_pitr_drill(
    work_root: str | os.PathLike[str],
    *,
    pg_bin_dir: str | os.PathLike[str] | None = None,
    keep_artifacts: bool = False,
) -> dict[str, Any]:
    """Run a real WAL-archiving and point-in-time-recovery drill.

    The drill starts a primary cluster with ``archive_mode=on``, applies the
    CausalStream migrations, inserts probe rows around a recorded target time,
    takes a ``pg_basebackup``, and restores it into a separate directory with
    ``recovery.signal``, ``restore_command`` and ``recovery_target_time``. It
    then starts the recovered cluster and verifies that pre-target rows exist
    and post-target rows do not.
    """
    import psycopg

    root = Path(work_root)
    if root.exists() and any(root.iterdir()):
        raise RecoveryError(f"PITR work directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    archive_dir = root / "wal_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    primary = EmbeddedPostgresCluster(
        root / "primary", pg_bin_dir=pg_bin_dir, archive_dir=archive_dir, start=False
    )
    recovery: EmbeddedPostgresCluster | None = None
    started = time.perf_counter()
    timings: dict[str, float] = {}
    try:
        primary.start()
        _run_checked(
            [
                primary.binaries["psql"],
                "-h",
                "127.0.0.1",
                "-p",
                str(primary.port),
                "-U",
                "postgres",
                "-d",
                "postgres",
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
                "CREATE DATABASE causalstream_pitr",
            ],
            timeout=30.0,
            description="create PITR database",
        )
        database_dsn = primary.dsn("causalstream_pitr")
        applied = apply_migrations(database_dsn)
        with psycopg.connect(database_dsn, autocommit=True) as connection:
            connection.execute(
                "CREATE TABLE pitr_probe ("
                "id INTEGER PRIMARY KEY, note TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL)"
            )
            connection.execute(
                "INSERT INTO pitr_probe (id, note, created_at) VALUES "
                "(1, 'pre-target-a', now()), (2, 'pre-target-b', now())"
            )
        base_backup_dir = root / "basebackup"
        base_started = time.perf_counter()
        _run_checked(
            [
                primary.binaries["pg_basebackup"],
                "-h",
                "127.0.0.1",
                "-p",
                str(primary.port),
                "-U",
                "postgres",
                "-D",
                str(base_backup_dir),
                "-Fp",
                "-X",
                "stream",
                "-c",
                "fast",
                "-w",
            ],
            timeout=120.0,
            description="pg_basebackup",
        )
        timings["base_backup_s"] = round(time.perf_counter() - base_started, 3)
        with psycopg.connect(database_dsn, autocommit=True) as connection:
            time_row = connection.execute(
                "SELECT to_char(clock_timestamp() AT TIME ZONE 'UTC', "
                "'YYYY-MM-DD HH24:MI:SS.US') || '+00'"
            ).fetchone()
            if time_row is None:
                raise RecoveryError("cannot read database clock for PITR target time")
            target_time = str(time_row[0])
            time.sleep(0.25)
            connection.execute(
                "INSERT INTO pitr_probe (id, note, created_at) VALUES "
                "(3, 'post-target', clock_timestamp())"
            )
            wal_row = connection.execute("SELECT pg_walfile_name(pg_switch_wal())").fetchone()
            if wal_row is None:
                raise RecoveryError("pg_switch_wal returned no WAL segment name")
            wal_name = str(wal_row[0])
        _wait_archived(archive_dir, wal_name)
        timings["setup_and_archive_s"] = round(time.perf_counter() - started, 3)
        primary.stop()

        recovery = EmbeddedPostgresCluster(
            root / "recovery",
            pg_bin_dir=pg_bin_dir,
            port=_free_port(),
            start=False,
        )
        shutil.rmtree(recovery.data_dir, ignore_errors=True)
        shutil.copytree(base_backup_dir, recovery.data_dir)
        with contextlib.suppress(OSError):
            recovery.data_dir.chmod(0o700)
        restore_command = f'cp "{archive_dir}/%f" "%p"'
        overrides = [
            "",
            "# causalstream PITR recovery overrides",
            f"port = {recovery.port}",
            "listen_addresses = '127.0.0.1'",
            f"unix_socket_directories = {_sql_literal(str(recovery.socket_dir))}",
            "archive_mode = off",
            f"restore_command = {_sql_literal(restore_command)}",
            f"recovery_target_time = {_sql_literal(target_time)}",
            "recovery_target_action = 'promote'",
        ]
        with (recovery.data_dir / "postgresql.conf").open("a", encoding="utf-8") as handle:
            handle.write("\n".join(overrides) + "\n")
        (recovery.data_dir / "recovery.signal").write_text("", encoding="utf-8")
        recovery_started = time.perf_counter()
        recovery.start()
        # pg_ctl reports ready while the server is still replaying WAL and accepting
        # read-only connections. Wait for recovery_target_action=promote to finish
        # (pg_is_in_recovery() becomes false) before reading the verified state.
        recovery_dsn = recovery.dsn("causalstream_pitr")
        promotion_deadline = time.monotonic() + 60.0
        in_recovery = True
        while time.monotonic() < promotion_deadline:
            try:
                with psycopg.connect(recovery_dsn, connect_timeout=5) as probe:
                    probe_row = probe.execute("SELECT pg_is_in_recovery()").fetchone()
                    in_recovery = True if probe_row is None else bool(probe_row[0])
            except psycopg.Error:
                in_recovery = True
            if not in_recovery:
                break
            time.sleep(0.1)
        timings["recovery_start_s"] = round(time.perf_counter() - recovery_started, 3)
        with psycopg.connect(recovery_dsn) as connection:
            recovered_rows = connection.execute(
                "SELECT id, note FROM pitr_probe ORDER BY id"
            ).fetchall()
            recovery_row = connection.execute("SELECT pg_is_in_recovery()").fetchone()
            in_recovery = True if recovery_row is None else bool(recovery_row[0])
            migration_versions = [
                str(row[0])
                for row in connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version"
                ).fetchall()
            ]
        pre_count = sum(1 for row in recovered_rows if int(row[0]) in (1, 2))
        post_count = sum(1 for row in recovered_rows if int(row[0]) == 3)
        verified = (
            not in_recovery
            and pre_count == 2
            and post_count == 0
            and migration_versions == applied
            and len(recovered_rows) == 2
        )
        result: dict[str, Any] = {
            "verified": verified,
            "target_time": target_time,
            "wal_segment_archived": wal_name,
            "archived_segments": len(list(archive_dir.glob("*"))),
            "recovered_rows": [{"id": int(row[0]), "note": str(row[1])} for row in recovered_rows],
            "pre_target_rows": pre_count,
            "post_target_rows": post_count,
            "in_recovery_after_promote": in_recovery,
            "migration_versions": migration_versions,
            "primary_log_tail": primary.log_tail(800),
            "recovery_log_tail": recovery.log_tail(1200),
            "timings": timings,
            "total_s": round(time.perf_counter() - started, 3),
            "base_backup_retained": bool(keep_artifacts),
            "archive_dir": str(archive_dir) if keep_artifacts else None,
        }
        if keep_artifacts:
            shutil.copytree(base_backup_dir, root / "basebackup_retained", dirs_exist_ok=True)
        if not verified:
            raise RecoveryError(
                "PITR drill verification failed: "
                f"pre={pre_count} post={post_count} in_recovery={in_recovery} "
                f"migrations={migration_versions}"
            )
        return result
    finally:
        if recovery is not None:
            recovery.cleanup()
        primary.cleanup()
        if not keep_artifacts:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Migration rollback
# ---------------------------------------------------------------------------


def rollback_migration(
    dsn: str,
    version: str = "0002_tenant_rls",
    *,
    sql_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Apply a down-migration script and remove its schema_migrations row."""
    if not version or any(char not in "0123456789_abcdefghijklmnopqrstuvwxyz" for char in version):
        raise ValueError("version must be a safe migration identifier")
    path = Path(sql_path) if sql_path is not None else _ROLLBACK_DIR / f"{version}.down.sql"
    if not path.is_file():
        raise RecoveryError(f"down migration script was not found: {path}")
    script = path.read_text(encoding="utf-8")
    import psycopg

    try:
        with (
            psycopg.connect(str(dsn), connect_timeout=10) as connection,
            connection.transaction(),
        ):
            connection.execute(script)
    except Exception as exc:
        raise RecoveryError(f"migration rollback failed: {exc}") from exc
    return {
        "rolled_back": version,
        "rollback_script": str(path),
        "role_note": (
            "The cluster-global causalstream_app role is retained; grants are revoked. "
            "Drop it manually after checking other databases in the cluster."
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _passphrase_from_args(args: argparse.Namespace) -> str:
    if getattr(args, "passphrase_file", None):
        return Path(args.passphrase_file).read_text(encoding="utf-8").strip()
    env_value = os.environ.get("CAUSALSTREAM_BACKUP_PASSPHRASE", "")
    if env_value:
        return env_value
    raise SystemExit(
        "Set CAUSALSTREAM_BACKUP_PASSPHRASE or pass --passphrase-file (do not put the "
        "passphrase in argv)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for backup, verify, restore, rollback and PITR drills."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pg-bin-dir", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    backup = sub.add_parser("backup", help="pg_dump and encrypt a PostgreSQL database")
    backup.add_argument("--dsn", required=True)
    backup.add_argument("--output", required=True)
    backup.add_argument("--passphrase-file", default=None)

    verify = sub.add_parser("verify", help="authenticate an encrypted backup")
    verify.add_argument("--backup-dir", required=True)
    verify.add_argument("--passphrase-file", default=None)

    restore = sub.add_parser("restore", help="decrypt and restore into a target database")
    restore.add_argument("--backup-dir", required=True)
    restore.add_argument("--target-dsn", required=True)
    restore.add_argument("--passphrase-file", default=None)
    restore.add_argument("--clean", action="store_true")

    rollback = sub.add_parser("rollback", help="apply a down-migration script")
    rollback.add_argument("--dsn", required=True)
    rollback.add_argument("--version", default="0002_tenant_rls")

    pitr = sub.add_parser("pitr-drill", help="run a real WAL/PITR drill on embedded PG")
    pitr.add_argument("--out", required=True)
    pitr.add_argument("--keep-artifacts", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "backup":
        payload = create_encrypted_backup(
            args.dsn, args.output, _passphrase_from_args(args), pg_bin_dir=args.pg_bin_dir
        )
    elif args.command == "verify":
        payload = verify_encrypted_backup(args.backup_dir, _passphrase_from_args(args))
    elif args.command == "restore":
        payload = restore_encrypted_backup(
            args.backup_dir,
            args.target_dsn,
            _passphrase_from_args(args),
            pg_bin_dir=args.pg_bin_dir,
            clean=bool(args.clean),
        )
    elif args.command == "rollback":
        payload = rollback_migration(args.dsn, args.version)
    else:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="causalstream-pitr-"))
        try:
            payload = run_pitr_drill(
                work,
                pg_bin_dir=args.pg_bin_dir,
                keep_artifacts=bool(args.keep_artifacts),
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
