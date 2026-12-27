from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from causal_stream.backup import (
    MANIFEST_NAME,
    BackupError,
    _manifest_mac,
    _resolve_signing_key,
    create_backup,
    restore_backup,
    verify_backup,
)
from causal_stream.ingestion import (
    DurableDecisionOutcomeLog,
    DurableEventLog,
    DurableFeatureHistory,
)
from causal_stream.state import PlatformState


def _cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "causal_stream.backup", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _seed_event_db(path: Path, event_ids: list[str]) -> None:
    log = DurableEventLog(str(path))
    try:
        for event_id in event_ids:
            assert (
                log.append_events(
                    "acme",
                    [{"event_id": event_id, "event_type": "click", "event_ts": 10.0}],
                )["accepted"]
                == 1
            )
    finally:
        log.close()


def test_restore_copy_and_replace_failures_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import causal_stream.backup as backup_module

    live_a = tmp_path / "a.db"
    live_b = tmp_path / "b.db"
    _seed_event_db(live_a, ["backup-a"])
    _seed_event_db(live_b, ["backup-b"])
    backup_dir = tmp_path / "backup"
    create_backup([live_a, live_b], backup_dir)
    manifest = json.loads((backup_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    names = [entry["file"] for entry in manifest["files"]]
    assert names == ["00_a.sqlite", "01_b.sqlite"]

    # Post-backup "live" target contents differ from the backup.
    _seed_event_db(live_a, ["live-a"])
    _seed_event_db(live_b, ["live-b"])
    target = tmp_path / "target"
    target.mkdir()
    shutil.copyfile(live_a, target / names[0])
    shutil.copyfile(live_b, target / names[1])
    stale_wal = target / f"{names[0]}-wal"
    stale_wal.write_bytes(b"live-wal")
    before = {name: (target / name).read_bytes() for name in names}

    # Failure while staging the second file leaves the target and sidecars untouched.
    real_copyfile = backup_module.shutil.copyfile
    copies = {"count": 0}

    def flaky_copy(src: object, dst: object, *args: object, **kwargs: object) -> object:
        copies["count"] += 1
        if copies["count"] == 2:
            raise OSError("simulated staging copy failure")
        return real_copyfile(src, dst, *args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(backup_module.shutil, "copyfile", flaky_copy)
        with pytest.raises(BackupError, match="restore failed"):
            restore_backup(backup_dir, target, force=True)
    assert {name: (target / name).read_bytes() for name in names} == before
    assert stale_wal.read_bytes() == b"live-wal"
    assert not list(tmp_path.glob(".restore-*"))

    # Failure while replacing the second file must roll back the first file, the second
    # file and any pre-existing sidecars to their exact previous contents.
    real_replace = backup_module.os.replace
    replace_calls = {"failed": False}

    def flaky_replace(src: object, dst: object, *args: object, **kwargs: object) -> None:
        dst_path = Path(dst)  # type: ignore[arg-type]
        if not replace_calls["failed"] and dst_path == target / names[1]:
            replace_calls["failed"] = True
            raise OSError("simulated commit replace failure")
        real_replace(src, dst, *args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(backup_module.os, "replace", flaky_replace)
        with pytest.raises(BackupError, match="previous target restored"):
            restore_backup(backup_dir, target, force=True)
    assert replace_calls["failed"] is True
    assert {name: (target / name).read_bytes() for name in names} == before
    assert stale_wal.read_bytes() == b"live-wal"
    assert not list(tmp_path.glob(".restore-*"))
    log = DurableEventLog(str(target / names[0]))
    try:
        # The live target contained the original event plus the post-backup mutation;
        # rollback restores exactly that state, not the older backup-only state.
        assert [e["event_id"] for e in log.fetch_events("acme")] == ["backup-a", "live-a"]
    finally:
        log.close()


def test_backup_verify_restore_durable_stores_and_control_plane(tmp_path: Path) -> None:
    events_db = tmp_path / "events.db"
    features_db = tmp_path / "features.db"
    outcomes_db = tmp_path / "outcomes.db"
    state_db = tmp_path / "state.db"

    events = DurableEventLog(str(events_db))
    assert (
        events.append_events("acme", [{"event_id": "e1", "event_type": "click", "event_ts": 10.0}])[
            "accepted"
        ]
        == 1
    )
    events.close()
    features = DurableFeatureHistory(str(features_db))
    assert (
        features.append_features(
            "acme", [{"entity_id": "u1", "feature_name": "age", "value": 30, "event_ts": 10.0}]
        )["accepted"]
        == 1
    )
    features.close()
    outcomes = DurableDecisionOutcomeLog(str(outcomes_db))
    assert (
        outcomes.record_decisions(
            "acme",
            [
                {
                    "decision_id": "d1",
                    "user_id": "u1",
                    "decision_ts": 10.0,
                    "selected_items": [1],
                    "propensities": [1.0],
                }
            ],
        )["accepted"]
        == 1
    )
    assert (
        outcomes.record_outcomes(
            "acme",
            [
                {
                    "outcome_id": "o1",
                    "decision_id": "d1",
                    "item_id": 1,
                    "user_id": "u1",
                    "outcome_type": "click",
                    "event_ts": 11.0,
                }
            ],
        )["accepted"]
        == 1
    )
    outcomes.close()

    platform = PlatformState(rank_timeout_ms=1000.0, state_db_path=str(state_db))
    platform.create_tenant("acme", api_key="cs_backup_tenant_key_123")
    platform.register_catalog_items(
        "acme",
        [{"item_id": 1, "embedding": [1.0, 0.0], "popularity": 1.0}],
    )
    platform.close()
    assert state_db.exists()

    backup_dir = tmp_path / "backup"
    result = create_backup([state_db, events_db, features_db, outcomes_db], backup_dir)
    assert result["ok"] is True
    assert result["format"] == "causalstream.sqlite-backup.v1"
    assert len(result["files"]) == 4
    by_source = {entry["source"]: entry for entry in result["files"]}
    assert by_source["events.db"]["tables"]["events"] == 1
    assert by_source["features.db"]["tables"]["feature_records"] == 1
    assert by_source["outcomes.db"]["tables"]["decisions"] == 1
    assert by_source["outcomes.db"]["tables"]["outcomes"] == 1
    assert by_source["state.db"]["tables"]["control_plane_snapshot"] == 1

    verification = verify_backup(backup_dir)
    assert verification["ok"] is True
    assert verification["errors"] == []
    assert all(entry["ok"] for entry in verification["files"])
    assert all(entry["integrity"] == "ok" for entry in verification["files"])

    # Non-empty output directory is refused so an existing backup is never overwritten.
    with pytest.raises(BackupError, match="not empty"):
        create_backup([state_db], backup_dir)

    # Restore into a new target and re-open every restored store.
    target = tmp_path / "restored"
    restored = restore_backup(backup_dir, target)
    assert restored["ok"] is True
    assert len(restored["restored"]) == 4
    manifest = json.loads((backup_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    names = {entry["source"]: entry["file"] for entry in manifest["files"]}

    restored_state = PlatformState(
        rank_timeout_ms=1000.0, state_db_path=str(target / names["state.db"])
    )
    try:
        assert any(t.tenant_id == "acme" for t in restored_state.list_tenants())
    finally:
        restored_state.close()
    restored_events = DurableEventLog(str(target / names["events.db"]))
    try:
        assert [e["event_id"] for e in restored_events.fetch_events("acme")] == ["e1"]
        assert restored_events.integrity_check("acme")["valid"] is True
    finally:
        restored_events.close()
    restored_features = DurableFeatureHistory(str(target / names["features.db"]))
    try:
        snapshot = restored_features.query("acme", "u1", as_of_ts=10.0)
        assert snapshot["features"]["age"]["value"] == 30
        assert restored_features.integrity_check("acme")["valid"] is True
    finally:
        restored_features.close()
    restored_outcomes = DurableDecisionOutcomeLog(str(target / names["outcomes.db"]))
    try:
        assert restored_outcomes.status("acme")["decision_count"] == 1
        assert restored_outcomes.status("acme")["outcome_count"] == 1
        assert restored_outcomes.attribute_outcomes("acme")["summary"]["attributed"] == 1
        assert restored_outcomes.integrity_check("acme")["valid"] is True
    finally:
        restored_outcomes.close()

    # Rollback drill: persist a post-backup change, then restore the backup over it and
    # verify the control plane returns to the backed-up revision.
    progressed = PlatformState(
        rank_timeout_ms=1000.0, state_db_path=str(target / names["state.db"])
    )
    progressed.create_tenant("after_backup", api_key="cs_after_backup_key_123")
    assert any(t.tenant_id == "after_backup" for t in progressed.list_tenants())
    progressed.close()
    rollback_restore = restore_backup(backup_dir, target, force=True)
    assert rollback_restore["ok"] is True
    rolled_back = PlatformState(
        rank_timeout_ms=1000.0, state_db_path=str(target / names["state.db"])
    )
    try:
        tenant_ids = {t.tenant_id for t in rolled_back.list_tenants()}
        assert "acme" in tenant_ids
        assert "after_backup" not in tenant_ids
    finally:
        rolled_back.close()

    # Restore refuses to overwrite non-empty targets unless forced; stale WAL sidecars
    # from an older database are removed when forcing.
    with pytest.raises(BackupError, match="not empty"):
        restore_backup(backup_dir, target)
    stale_wal = target / f"{names['state.db']}-wal"
    stale_wal.write_bytes(b"stale-wal")
    forced = restore_backup(backup_dir, target, force=True)
    assert forced["ok"] is True
    assert not stale_wal.exists()

    # Tamper detection: changing one byte invalidates SHA-256 and blocks restore.
    tampered_dir = tmp_path / "tampered_backup"
    shutil.copytree(backup_dir, tampered_dir)
    tampered_file = tampered_dir / names["events.db"]
    payload = bytearray(tampered_file.read_bytes())
    payload[-1] ^= 0x01
    tampered_file.write_bytes(bytes(payload))
    bad = verify_backup(tampered_dir, strict=False)
    assert bad["ok"] is False
    assert any("SHA-256 mismatch" in error for error in bad["errors"])
    with pytest.raises(BackupError, match="verification failed"):
        restore_backup(tampered_dir, tmp_path / "should_not_restore")

    # Truncated file also fails size/count/integrity verification.
    truncated_dir = tmp_path / "truncated_backup"
    shutil.copytree(backup_dir, truncated_dir)
    (truncated_dir / names["events.db"]).write_bytes(b"")
    assert verify_backup(truncated_dir, strict=False)["ok"] is False

    # Manifest traversal entry is rejected before any file access.
    evil_dir = tmp_path / "evil_backup"
    shutil.copytree(backup_dir, evil_dir)
    evil_manifest = json.loads((evil_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    evil_manifest["files"][0]["file"] = "../escape.sqlite"
    (evil_dir / MANIFEST_NAME).write_text(json.dumps(evil_manifest), encoding="utf-8")
    evil = verify_backup(evil_dir, strict=False)
    assert evil["ok"] is False
    assert any("unsafe backup file name" in error for error in evil["errors"])
    with pytest.raises(BackupError, match="verification failed"):
        restore_backup(evil_dir, tmp_path / "evil_restore")

    # CLI entry point: verify good backup returns 0, tampered returns 1.
    cli_ok = _cli(["verify", "--backup", str(backup_dir)])
    assert cli_ok.returncode == 0, cli_ok.stdout + cli_ok.stderr
    assert json.loads(cli_ok.stdout)["ok"] is True
    cli_bad = _cli(["verify", "--backup", str(tampered_dir)])
    assert cli_bad.returncode == 1
    assert json.loads(cli_bad.stdout)["ok"] is False


def test_wal_crash_recovery_online_backup_and_uncommitted_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_crash.db"
    script = f"""
import os, sqlite3
conn = sqlite3.connect({str(db_path)!r})
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA wal_autocheckpoint=0")
conn.execute("PRAGMA synchronous=FULL")
conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, value TEXT)")
for i in range(25):
    conn.execute("INSERT INTO items(value) VALUES (?)", (f"v{{i}}",))
conn.commit()
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    wal_path = tmp_path / "wal_crash.db-wal"
    assert wal_path.exists() and wal_path.stat().st_size > 0
    # Reopening recovers committed WAL frames after the abrupt process exit.
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 25

    # Keep an uncommitted writer open while taking an online backup. The snapshot must
    # contain committed rows only.
    writer = sqlite3.connect(db_path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO items(value) VALUES ('uncommitted')")
    backup_dir = tmp_path / "wal_backup"
    try:
        result = create_backup([db_path], backup_dir)
    finally:
        writer.rollback()
        writer.close()
    assert result["ok"] is True
    backup_file = backup_dir / result["files"][0]["file"]
    # Backup is a standalone rollback-journal database: opening it without any -wal works.
    assert not backup_file.with_name(backup_file.name + "-wal").exists()
    with sqlite3.connect(backup_file) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 25
        assert (
            conn.execute("SELECT COUNT(*) FROM items WHERE value='uncommitted'").fetchone()[0] == 0
        )

    target = tmp_path / "wal_restored"
    restored = restore_backup(backup_dir, target)
    restored_file = target / result["files"][0]["file"]
    with sqlite3.connect(restored_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 25
    assert verify_backup(backup_dir)["ok"] is True
    assert restored["ok"] is True


def test_backup_manifest_mac_rejects_tamper_downgrade_and_replay(tmp_path: Path) -> None:
    db_path = tmp_path / "signed.db"
    _seed_event_db(db_path, ["signed-event"])
    key = "backup-signing-key-0123456789abcdef"
    ledger = tmp_path / "replay-ledger.json"

    first = create_backup([db_path], tmp_path / "backup-1", signing_key=key, ledger_path=ledger)
    auth = first["authentication"]
    assert auth["algorithm"] == "HMAC-SHA256"
    assert auth["sequence"] == 1
    assert auth["previous_mac"] is None

    verified = verify_backup(tmp_path / "backup-1", signing_key=key, ledger_path=ledger)
    assert verified["ok"] is True
    assert verified["authenticated"] is True
    assert verified["replay_checked"] is True
    assert verified["authentication"]["sequence"] == 1

    # Missing key, wrong key, downgrade and short keys are rejected.
    with pytest.raises(BackupError, match="signing key is required"):
        verify_backup(tmp_path / "backup-1", ledger_path=ledger)
    with pytest.raises(BackupError, match="key_id does not match|MAC mismatch"):
        verify_backup(
            tmp_path / "backup-1", signing_key="wrong-key-0123456789abcdef", ledger_path=ledger
        )
    unsigned = create_backup([db_path], tmp_path / "unsigned", ledger_path=ledger)
    assert "authentication" not in unsigned
    with pytest.raises(BackupError, match="not authenticated"):
        verify_backup(tmp_path / "unsigned", signing_key=key, ledger_path=ledger)
    with pytest.raises(BackupError, match="at least 16 bytes"):
        create_backup([db_path], tmp_path / "short-key", signing_key="short")

    # Tampering with manifest metadata invalidates the MAC even though files are intact.
    tampered_dir = tmp_path / "tampered-manifest"
    shutil.copytree(tmp_path / "backup-1", tampered_dir)
    manifest_path = tampered_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["notes"] = "tampered"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tampered = verify_backup(tampered_dir, strict=False, signing_key=key, ledger_path=ledger)
    assert tampered["ok"] is False
    assert any("MAC mismatch" in error for error in tampered["errors"])
    with pytest.raises(BackupError, match="MAC mismatch"):
        restore_backup(
            tampered_dir, tmp_path / "tampered-restore", signing_key=key, ledger_path=ledger
        )

    # Creating an unverified backup does not advance the ledger or invalidate backup-1.
    second = create_backup([db_path], tmp_path / "backup-2", signing_key=key, ledger_path=ledger)
    assert second["authentication"]["sequence"] == 2
    assert second["authentication"]["previous_mac"] == auth["mac"]
    assert verify_backup(tmp_path / "backup-1", signing_key=key, ledger_path=ledger)["ok"] is True
    assert verify_backup(tmp_path / "backup-2", signing_key=key, ledger_path=ledger)["ok"] is True
    # Once backup-2 is verified, the ledger advances and replaying backup-1 is rejected.
    with pytest.raises(BackupError, match="replay detected"):
        verify_backup(tmp_path / "backup-1", signing_key=key, ledger_path=ledger)
    # previous_mac is chained to the ledger: a correctly-MACed manifest with a broken
    # previous_mac link is rejected (backup-3 is created but never verified for real).
    third = create_backup([db_path], tmp_path / "backup-chain", signing_key=key, ledger_path=ledger)
    assert third["authentication"]["sequence"] == 3
    assert third["authentication"]["previous_mac"] == second["authentication"]["mac"]
    chain_dir = tmp_path / "bad-chain"
    shutil.copytree(tmp_path / "backup-chain", chain_dir)
    chain_path = chain_dir / MANIFEST_NAME
    chain_manifest = json.loads(chain_path.read_text(encoding="utf-8"))
    chain_manifest["authentication"]["previous_mac"] = None
    chain_manifest["authentication"]["mac"] = _manifest_mac(
        _resolve_signing_key(key) or b"", chain_manifest
    )
    chain_path.write_text(json.dumps(chain_manifest, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(BackupError, match="previous_mac"):
        verify_backup(chain_dir, signing_key=key, ledger_path=ledger)
    # A different signing key cannot share the replay ledger.
    other_key = "another-signing-key-0123456789abcd"
    with pytest.raises(BackupError, match="different signing key"):
        create_backup([db_path], tmp_path / "backup-3", signing_key=other_key, ledger_path=ledger)

    # Environment-configured key/ledger make CLI and API paths enforce the same MAC.
    ok_env = _cli(["verify", "--backup", str(tmp_path / "backup-2")])
    assert ok_env.returncode == 1  # no key configured: authenticated manifest is rejected
    env = os.environ.copy()
    env["CAUSALSTREAM_BACKUP_SIGNING_KEY"] = key
    env["CAUSALSTREAM_BACKUP_LEDGER"] = str(ledger)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    cli_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "causal_stream.backup",
            "verify",
            "--backup",
            str(tmp_path / "backup-2"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert cli_ok.returncode == 0, cli_ok.stdout + cli_ok.stderr
    assert json.loads(cli_ok.stdout)["authenticated"] is True
