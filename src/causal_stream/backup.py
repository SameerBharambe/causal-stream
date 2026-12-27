"""Consistent SQLite backup, verification and guarded restore for CausalStream stores.

This module covers the local SQLite control-plane snapshot and the durable event,
feature-history and decision/outcome stores. It uses the SQLite online backup API,
records SHA-256 checksums and table row counts in a manifest, verifies integrity
before and after restore, and refuses unsafe file names or unguarded overwrites.

PostgreSQL deployments must use PostgreSQL-native physical/logical backup and PITR;
this module does not back up PostgreSQL DSNs.

Manifest integrity (Audit L1): when a signing key is supplied (``signing_key`` or
``CAUSALSTREAM_BACKUP_SIGNING_KEY``, at least 16 bytes), the manifest carries an
HMAC-SHA256 over its canonical JSON, a key id, a monotonic sequence number and the
previous manifest MAC. Verification rejects tampered manifests, wrong keys, unsigned
downgrades when a key is configured, and older manifests replayed after a newer one
in the replay ledger (``ledger_path`` or ``CAUSALSTREAM_BACKUP_LEDGER``, default:
``<backup parent>/.causalstream_backup_ledger.json``). The ledger is local replay
state, not tamper-proof external storage; WORM/offsite KMS signing stays external.

CLI::

    python -m causal_stream.backup backup --db state.db --db events.db --output backups/run1
    python -m causal_stream.backup verify --backup backups/run1
    python -m causal_stream.backup restore --backup backups/run1 --target restored/
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MANIFEST_NAME = "manifest.json"
BACKUP_FORMAT = "causalstream.sqlite-backup.v1"
BACKUP_LEDGER_FORMAT = "causalstream.backup-ledger.v1"
BACKUP_SIGNING_KEY_ENV = "CAUSALSTREAM_BACKUP_SIGNING_KEY"
BACKUP_LEDGER_ENV = "CAUSALSTREAM_BACKUP_LEDGER"
MIN_SIGNING_KEY_BYTES = 16
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


class BackupError(RuntimeError):
    """Raised when a backup, verification or restore operation fails safely."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_signing_key(signing_key: str | bytes | None) -> bytes | None:
    raw: Any = signing_key if signing_key is not None else os.environ.get(BACKUP_SIGNING_KEY_ENV)
    if raw is None:
        return None
    key = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    if not key:
        return None
    if len(key) < MIN_SIGNING_KEY_BYTES:
        raise BackupError(f"backup signing key must be at least {MIN_SIGNING_KEY_BYTES} bytes")
    return key


def _signing_key_id(key: bytes) -> str:
    return hashlib.sha256(b"causalstream.backup.key-id.v1:" + key).hexdigest()[:16]


def _manifest_mac(key: bytes, manifest: dict[str, Any]) -> str:
    unsigned = {name: value for name, value in manifest.items() if name != "authentication"}
    if "authentication" in manifest:
        auth = dict(manifest.get("authentication") or {})
        auth.pop("mac", None)
        unsigned["authentication"] = auth
    data = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hmac.new(key, data.encode("utf-8"), hashlib.sha256).hexdigest()


def _ledger_path(backup_or_output: Path, ledger_path: str | os.PathLike[str] | None = None) -> Path:
    if ledger_path is not None:
        return Path(ledger_path)
    env_path = os.environ.get(BACKUP_LEDGER_ENV)
    if env_path:
        return Path(env_path)
    return backup_or_output.resolve().parent / ".causalstream_backup_ledger.json"


def _read_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "format": BACKUP_LEDGER_FORMAT,
            "key_id": None,
            "last_sequence": 0,
            "last_mac": None,
        }
    if path.is_symlink() or not path.is_file():
        raise BackupError("backup replay ledger is not a regular file")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BackupError(f"backup replay ledger is unreadable: {exc}") from exc
    if not isinstance(loaded, dict) or loaded.get("format") != BACKUP_LEDGER_FORMAT:
        raise BackupError("backup replay ledger has an unsupported format")
    sequence = loaded.get("last_sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise BackupError("backup replay ledger has an invalid sequence")
    last_mac = loaded.get("last_mac")
    if last_mac is not None and not isinstance(last_mac, str):
        raise BackupError("backup replay ledger has an invalid MAC")
    return loaded


def _write_ledger(path: Path, ledger: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}"
    data = json.dumps(ledger, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def _validate_backup_name(name: str) -> str:
    if not isinstance(name, str) or not SAFE_NAME_RE.match(name) or name in {".", ".."}:
        raise BackupError(f"unsafe backup file name: {name!r}")
    return name


def _connect_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
    conn.execute("PRAGMA query_only = ON")
    return conn


def _table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    counts: dict[str, int] = {}
    for (name,) in rows:
        quoted = str(name).replace('"', '""')
        counts[str(name)] = int(
            conn.execute(f'SELECT COUNT(*) FROM "{quoted}"').fetchone()[0]  # nosec B608 - identifier from sqlite_master, quoted
        )
    return counts


def _sqlite_inspect(path: Path) -> dict[str, Any]:
    with _connect_readonly(path) as conn:
        integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
        integrity = "; ".join(str(row[0]) for row in integrity_rows) or "no rows"
        foreign_keys = len(conn.execute("PRAGMA foreign_key_check").fetchall())
        counts = _table_counts(conn)
    return {
        "integrity": "ok" if integrity.lower() == "ok" else integrity,
        "foreign_key_violations": foreign_keys,
        "tables": counts,
    }


def _file_info(backup_dir: Path, name: str) -> dict[str, Any]:
    _validate_backup_name(name)
    path = backup_dir / name
    if path.is_symlink():
        raise BackupError(f"backup file must not be a symlink: {name}")
    if not path.is_file():
        raise BackupError(f"backup file is missing: {name}")
    if path.resolve().parent != backup_dir.resolve():
        raise BackupError(f"backup file escapes backup directory: {name}")
    return {
        "file": name,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    path = output_dir / MANIFEST_NAME
    tmp = output_dir / f".{MANIFEST_NAME}.tmp-{os.getpid()}"
    data = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def _online_backup(source: Path, destination: Path) -> None:
    """Copy one live SQLite database to a standalone, checkpointed backup file."""
    source_conn = sqlite3.connect(str(source), timeout=30.0)
    try:
        source_conn.execute("PRAGMA busy_timeout = 30000")
        dest_conn = sqlite3.connect(str(destination), timeout=30.0)
        try:
            source_conn.backup(dest_conn)
            # Convert the backup to rollback-journal mode so it is one self-contained file.
            dest_conn.execute("PRAGMA journal_mode = DELETE")
            dest_conn.commit()
        finally:
            dest_conn.close()
    finally:
        source_conn.close()


def create_backup(
    db_paths: Sequence[str | os.PathLike[str]],
    output_dir: str | os.PathLike[str],
    *,
    source_label: str | None = None,
    signing_key: str | bytes | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Create an online backup of one or more SQLite databases plus a manifest."""
    if not db_paths:
        raise BackupError("at least one --db path is required")
    key = _resolve_signing_key(signing_key)
    output = Path(output_dir)
    if output.exists():
        if not output.is_dir():
            raise BackupError(f"output path is not a directory: {output}")
        if any(output.iterdir()):
            raise BackupError(f"output directory is not empty: {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)

    files: list[dict[str, Any]] = []
    created_paths: list[Path] = []
    completed_paths: list[Path] = []
    try:
        for index, raw_path in enumerate(db_paths):
            source = Path(raw_path)
            if not source.exists():
                raise BackupError(f"source database does not exist: {source}")
            if not source.is_file():
                raise BackupError(f"source database is not a file: {source}")
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem).strip("._-") or "database"
            name = _validate_backup_name(f"{index:02d}_{stem[:80]}.sqlite")
            destination = output / name
            temp_destination = output / f".{name}.tmp"
            created_paths.append(temp_destination)
            try:
                _online_backup(source, temp_destination)
            except sqlite3.Error as exc:
                raise BackupError(f"SQLite backup failed for {source}: {exc}") from exc
            inspection = _sqlite_inspect(temp_destination)
            if inspection["integrity"] != "ok":
                raise BackupError(
                    f"backup integrity check failed for {source}: {inspection['integrity']}"
                )
            if inspection["foreign_key_violations"]:
                raise BackupError(
                    f"source has {inspection['foreign_key_violations']} foreign key violation(s): "
                    f"{source}"
                )
            os.replace(temp_destination, destination)
            created_paths.remove(temp_destination)
            completed_paths.append(destination)
            info = _file_info(output, name)
            files.append(
                {
                    **info,
                    "source": source.name,
                    "source_label": source_label,
                    "integrity": inspection["integrity"],
                    "foreign_key_violations": inspection["foreign_key_violations"],
                    "tables": inspection["tables"],
                }
            )
        manifest: dict[str, Any] = {
            "format": BACKUP_FORMAT,
            "tool": "causalstream.backup",
            "created_at": _utc_now(),
            "files": files,
            "total_size_bytes": sum(int(entry["size_bytes"]) for entry in files),
            "notes": (
                "SQLite online backup snapshots with SHA-256 checksums and table row counts. "
                "Restore verifies every checksum and SQLite integrity check. This manifest "
                "does not cover PostgreSQL deployments; use PostgreSQL-native backups there."
            ),
        }
        ledger_file: Path | None = None
        ledger_state: dict[str, Any] | None = None
        if key is not None:
            key_id = _signing_key_id(key)
            ledger_file = _ledger_path(output, ledger_path)
            ledger_state = _read_ledger(ledger_file)
            if ledger_state["key_id"] not in (None, key_id):
                raise BackupError("backup replay ledger belongs to a different signing key")
            sequence = int(ledger_state["last_sequence"]) + 1
            manifest["authentication"] = {
                "algorithm": "HMAC-SHA256",
                "key_id": key_id,
                "sequence": sequence,
                "previous_mac": ledger_state["last_mac"],
            }
            manifest["authentication"]["mac"] = _manifest_mac(key, manifest)
        # The replay ledger advances only after a successful signed verification.
        # Creating an unverified backup must never invalidate an already-verified one.
        manifest_path = _write_manifest(output, manifest)
    except Exception:
        for leftover in [*created_paths, *completed_paths]:
            with contextlib.suppress(OSError):
                leftover.unlink()
        with contextlib.suppress(OSError):
            (output / MANIFEST_NAME).unlink()
        raise
    return {
        "ok": True,
        "backup_dir": str(output),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        **manifest,
    }


def verify_backup(
    backup_dir: str | os.PathLike[str],
    *,
    strict: bool = True,
    signing_key: str | bytes | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Verify manifest structure, authentication, checksums, integrity and row counts."""
    backup = Path(backup_dir)
    key = _resolve_signing_key(signing_key)
    errors: list[str] = []
    files_report: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    authentication_report: dict[str, Any] | None = None
    replay_checked = False
    mac_verified = False
    pending_ledger_update: tuple[Path, dict[str, Any]] | None = None
    manifest_path = backup / MANIFEST_NAME

    if backup.is_symlink() or not backup.is_dir():
        errors.append(f"backup directory is missing or not a directory: {backup}")
    elif manifest_path.is_symlink() or not manifest_path.is_file():
        errors.append(f"manifest is missing: {MANIFEST_NAME}")
    else:
        try:
            raw_manifest = manifest_path.read_bytes()
            loaded = json.loads(raw_manifest.decode("utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("manifest root must be a JSON object")
            manifest = loaded
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            errors.append(f"manifest is unreadable: {exc}")
            raw_manifest = b""

    if manifest:
        if manifest.get("format") != BACKUP_FORMAT:
            errors.append(f"unsupported manifest format: {manifest.get('format')!r}")
        raw_auth = manifest.get("authentication")
        if raw_auth is None:
            if key is not None:
                errors.append(
                    "manifest is not authenticated but a backup signing key is configured"
                )
        elif not isinstance(raw_auth, dict):
            errors.append("manifest authentication block is malformed")
        else:
            auth = raw_auth
            authentication_report = {
                "algorithm": auth.get("algorithm"),
                "key_id": auth.get("key_id"),
                "sequence": auth.get("sequence"),
                "previous_mac": auth.get("previous_mac"),
                "mac_present": isinstance(auth.get("mac"), str),
            }
            if auth.get("algorithm") != "HMAC-SHA256":
                errors.append(f"unsupported manifest MAC algorithm: {auth.get('algorithm')!r}")
            mac = auth.get("mac")
            sequence = auth.get("sequence")
            previous_mac = auth.get("previous_mac")
            if not isinstance(mac, str) or len(mac) != 64:
                errors.append("manifest authentication MAC is missing or malformed")
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
                errors.append("manifest authentication sequence is invalid")
            if previous_mac is not None and not isinstance(previous_mac, str):
                errors.append("manifest authentication previous_mac is invalid")
            if key is None:
                errors.append("manifest is authenticated; a backup signing key is required")
            else:
                key_id = _signing_key_id(key)
                if auth.get("key_id") != key_id:
                    errors.append("manifest authentication key_id does not match signing key")
                expected_mac = _manifest_mac(key, manifest)
                if isinstance(mac, str) and hmac.compare_digest(expected_mac, mac):
                    mac_verified = True
                else:
                    errors.append("manifest authentication MAC mismatch")
                if mac_verified and isinstance(sequence, int) and not isinstance(sequence, bool):
                    ledger_file = _ledger_path(backup, ledger_path)
                    try:
                        ledger = _read_ledger(ledger_file)
                    except BackupError as exc:
                        errors.append(str(exc))
                        ledger = None
                    if ledger is not None:
                        if ledger["key_id"] not in (None, key_id):
                            errors.append("backup replay ledger belongs to a different signing key")
                        else:
                            last_sequence = int(ledger["last_sequence"])
                            last_mac = ledger["last_mac"]
                            if sequence < last_sequence or (
                                sequence == last_sequence
                                and last_mac is not None
                                and mac != last_mac
                            ):
                                errors.append(
                                    f"manifest replay detected: sequence {sequence} is older than "
                                    f"ledger sequence {last_sequence}"
                                )
                            elif sequence > last_sequence and previous_mac != last_mac:
                                errors.append(
                                    "manifest authentication previous_mac does not match replay ledger"
                                )
                            elif sequence > last_sequence + 1:
                                errors.append(
                                    "manifest authentication sequence skips replay ledger"
                                )
                            else:
                                replay_checked = True
                                if sequence > last_sequence or ledger["key_id"] is None:
                                    pending_ledger_update = (
                                        ledger_file,
                                        {
                                            "format": BACKUP_LEDGER_FORMAT,
                                            "key_id": key_id,
                                            "last_sequence": sequence,
                                            "last_mac": mac,
                                        },
                                    )
        entries = manifest.get("files")
        if not isinstance(entries, list) or not entries:
            errors.append("manifest has no backup files")
            entries = []
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                errors.append("manifest file entry is not an object")
                continue
            name_raw = entry.get("file")
            report: dict[str, Any] = {"file": name_raw, "ok": False}
            try:
                name = _validate_backup_name(str(name_raw))
                if name in seen:
                    raise BackupError(f"duplicate file entry in manifest: {name}")
                seen.add(name)
                info = _file_info(backup, name)
                report.update(info)
                if info["size_bytes"] != entry.get("size_bytes"):
                    errors.append(f"{name}: size mismatch vs manifest")
                if info["sha256"] != entry.get("sha256"):
                    errors.append(f"{name}: SHA-256 mismatch vs manifest")
                inspection = _sqlite_inspect(backup / name)
                report["integrity"] = inspection["integrity"]
                report["tables"] = inspection["tables"]
                if inspection["integrity"] != "ok":
                    errors.append(f"{name}: integrity_check failed: {inspection['integrity']}")
                if inspection["foreign_key_violations"]:
                    errors.append(
                        f"{name}: {inspection['foreign_key_violations']} foreign key violation(s)"
                    )
                if inspection["tables"] != entry.get("tables"):
                    errors.append(f"{name}: table row counts differ from manifest")
                report["ok"] = not any(err.startswith(f"{name}:") for err in errors) and info[
                    "sha256"
                ] == entry.get("sha256")
            except BackupError as exc:
                errors.append(f"{name_raw!r}: {exc}")
            files_report.append(report)
        total = manifest.get("total_size_bytes")
        if isinstance(total, int) and total != sum(
            int(report.get("size_bytes") or 0) for report in files_report
        ):
            errors.append("total_size_bytes mismatch vs manifest")
        if pending_ledger_update is not None and not errors:
            try:
                _write_ledger(*pending_ledger_update)
            except OSError as exc:
                errors.append(f"backup replay ledger could not be updated: {exc}")

    result: dict[str, Any] = {
        "ok": not errors,
        "backup_dir": str(backup),
        "format": manifest.get("format"),
        "created_at": manifest.get("created_at"),
        "manifest_sha256": _sha256_file(manifest_path)
        if manifest_path.is_file() and not manifest_path.is_symlink()
        else None,
        "files": files_report,
        "authenticated": mac_verified,
        "authentication": authentication_report,
        "replay_checked": replay_checked,
        "errors": errors,
    }
    if errors and strict:
        raise BackupError("backup verification failed: " + "; ".join(errors))
    return result


def _fsync_directory(path: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def restore_backup(
    backup_dir: str | os.PathLike[str],
    target_dir: str | os.PathLike[str],
    *,
    force: bool = False,
    signing_key: str | bytes | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Restore a verified backup into a new or empty directory (or overwrite with force)."""
    backup = Path(backup_dir)
    verification = verify_backup(
        backup, strict=True, signing_key=signing_key, ledger_path=ledger_path
    )
    target = Path(target_dir)
    if target.exists() and not target.is_dir():
        raise BackupError(f"restore target is not a directory: {target}")
    if target.resolve() == backup.resolve():
        raise BackupError("restore target must differ from the backup directory")
    if target.exists() and any(target.iterdir()) and not force:
        raise BackupError(
            f"restore target is not empty: {target} (use --force to overwrite backup files)"
        )
    target.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((backup / MANIFEST_NAME).read_text(encoding="utf-8"))
    entries: list[tuple[str, dict[str, Any]]] = []
    for entry in manifest["files"]:
        entries.append((_validate_backup_name(str(entry["file"])), entry))

    target.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".restore-stage-", dir=str(target.parent)))
    rollback_dir = Path(tempfile.mkdtemp(prefix=".restore-rollback-", dir=str(target.parent)))
    rollback_failed = False
    try:
        # Phase 1: stage and fully validate every file before touching the target.
        restored: list[dict[str, Any]] = []
        try:
            for name, entry in entries:
                staged = stage_dir / name
                shutil.copyfile(backup / name, staged)
                with staged.open("rb") as handle:
                    os.fsync(handle.fileno())
                if _sha256_file(staged) != entry["sha256"]:
                    raise BackupError(f"restored copy checksum mismatch: {name}")
                inspection = _sqlite_inspect(staged)
                if inspection["integrity"] != "ok":
                    raise BackupError(f"restored database integrity check failed: {name}")
                if inspection["tables"] != entry.get("tables"):
                    raise BackupError(
                        f"restored database table counts differ from manifest: {name}"
                    )
                restored.append(
                    {
                        "file": name,
                        "target_path": str(target / name),
                        "sha256": entry["sha256"],
                        "size_bytes": entry["size_bytes"],
                        "tables": inspection["tables"],
                        "integrity": inspection["integrity"],
                    }
                )
            _fsync_directory(stage_dir)
        except BackupError:
            raise
        except Exception as exc:
            raise BackupError(f"restore failed during staging: {exc}") from exc

        # Phase 2: apply all files while keeping the previous contents in a sibling
        # rollback directory; any failure restores every touched file and sidecar.
        target.mkdir(parents=True, exist_ok=True)
        touched: list[str] = []
        applied: set[str] = set()
        sidecars_by_name: dict[str, list[str]] = {}
        try:
            for name, _entry in entries:
                touched.append(name)
                for candidate in [name, *(f"{name}{s}" for s in ("-wal", "-shm", "-journal"))]:
                    existing = target / candidate
                    if existing.exists() or existing.is_symlink():
                        os.replace(existing, rollback_dir / candidate)
                        if candidate != name:
                            sidecars_by_name.setdefault(name, []).append(candidate)
                os.replace(stage_dir / name, target / name)
                applied.add(name)
            _fsync_directory(target)
        except Exception as exc:
            rollback_errors: list[str] = []
            for name in reversed(touched):
                try:
                    if name in applied:
                        destination = target / name
                        if destination.exists() or destination.is_symlink():
                            destination.unlink()
                    original = rollback_dir / name
                    if original.exists() or original.is_symlink():
                        os.replace(original, target / name)
                    for sidecar in sidecars_by_name.get(name, []):
                        saved_sidecar = rollback_dir / sidecar
                        if saved_sidecar.exists() or saved_sidecar.is_symlink():
                            os.replace(saved_sidecar, target / sidecar)
                except OSError as rollback_exc:
                    rollback_errors.append(f"{name}: {rollback_exc}")
            with contextlib.suppress(OSError):
                _fsync_directory(target)
            rollback_failed = bool(rollback_errors)
            if rollback_errors:
                raise BackupError(
                    f"restore failed ({exc}) and rollback was incomplete "
                    f"({'; '.join(rollback_errors)}); previous files remain in {rollback_dir}"
                ) from exc
            raise BackupError(f"restore failed; previous target restored: {exc}") from exc
        return {
            "ok": True,
            "backup_dir": str(backup),
            "target_dir": str(target),
            "manifest_sha256": verification["manifest_sha256"],
            "restored": restored,
            "restored_at": _utc_now(),
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if not rollback_failed:
            shutil.rmtree(rollback_dir, ignore_errors=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m causal_stream.backup",
        description="Back up, verify and restore CausalStream SQLite databases.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    backup = sub.add_parser("backup", help="create a consistent online SQLite backup")
    backup.add_argument("--db", action="append", required=True, help="SQLite database path")
    backup.add_argument("--output", required=True, help="new or empty backup directory")
    verify = sub.add_parser("verify", help="verify a backup manifest and files")
    verify.add_argument("--backup", required=True, help="backup directory")
    restore = sub.add_parser("restore", help="restore a verified backup")
    restore.add_argument("--backup", required=True, help="backup directory")
    restore.add_argument("--target", required=True, help="target directory (new or empty)")
    restore.add_argument(
        "--force", action="store_true", help="overwrite files in a non-empty target directory"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            result = create_backup(args.db, args.output)
        elif args.command == "verify":
            result = verify_backup(args.backup, strict=False)
        else:
            result = restore_backup(args.backup, args.target, force=bool(args.force))
    except (BackupError, OSError, sqlite3.Error, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("ok", False) else 1


if __name__ == "__main__":
    sys.exit(main())
