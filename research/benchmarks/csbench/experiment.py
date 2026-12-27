"""Experiment artifact writer with manifest freeze and global final-test guard."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .lock import (
    EvaluationKey,
    FinalTestRegistry,
    FinalTestReservationError,
    canonical_sha256,
    write_or_verify_manifest,
)

__all__ = ["reserve_final_test", "write_experiment_artifact"]


@contextmanager
def _exclusive_ledger_lock(ledger_path: Path) -> Iterator[None]:
    """POSIX advisory lock shared by all writers of one ledger file."""
    lock_path = ledger_path.with_name(f".{ledger_path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _final_metadata(key: EvaluationKey, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "dataset_id": key.dataset_id,
        "protocol_id": key.protocol_id,
        "benchmark_family": key.benchmark_family,
        **dict(metadata or {}),
    }


def reserve_final_test(
    *,
    root: Path,
    experiment_id: str,
    key: EvaluationKey,
    ledger_path: Path | None = None,
    filename: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reserve a final-test key before scoring and return the ledger reservation.

    When ``manifest`` is supplied it is frozen on disk and its canonical digest
    is pinned in the hash-chained reservation before the caller starts scoring;
    finalization refuses a different manifest. The reservation is written under
    the same cross-process lock as the final write and pins the experiment id
    and output path for this key. Calling it again with the same key, experiment
    id and output path returns the existing open reservation; any other reuse
    raises FinalTestAlreadyConsumedError.
    """
    registry_path = ledger_path or root / "research" / "manifests" / "final_test_ledger.json"
    default_name = "final.json"
    exp_dir = root / "research" / "experiments" / experiment_id
    output_path = str((exp_dir / (filename or default_name)).relative_to(root))
    meta = _final_metadata(key, metadata)
    manifest_sha256: str | None = None
    if manifest is not None:
        if manifest.get("experiment_id") != experiment_id:
            raise FinalTestReservationError(
                "manifest experiment_id does not match the reservation experiment_id"
            )
        manifest_sha256 = canonical_sha256(manifest)
    with _exclusive_ledger_lock(registry_path):
        if manifest is not None:
            write_or_verify_manifest(exp_dir / "manifest.json", manifest)
        registry = FinalTestRegistry(registry_path)
        return registry.reserve(
            key,
            experiment_id=experiment_id,
            output_path=output_path,
            metadata=meta,
            manifest_sha256=manifest_sha256,
        )


def write_experiment_artifact(
    *,
    root: Path,
    experiment_id: str,
    manifest: Mapping[str, Any],
    result: Mapping[str, Any],
    final_test: bool,
    key: EvaluationKey | None = None,
    reservation: Mapping[str, Any] | None = None,
    ledger_path: Path | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """Freeze the manifest, finalize any final-test reservation, then write result.

    The artifact hash recorded in the ledger is the canonical SHA-256 of the
    result payload before the lock receipt is attached. A final-test write needs
    a pre-run reservation from ``reserve_final_test``; the ledger finalize step
    refuses a missing/mismatched reservation or an already-completed key even
    for another experiment id or output path. Validation runs never touch the
    ledger.
    """
    exp_dir = root / "research" / "experiments" / experiment_id
    default_name = "final.json" if final_test else "validation.json"
    result_path = exp_dir / (filename or default_name)
    output_path = (
        str(result_path.relative_to(root)) if final_test else str(result_path)
    )
    if final_test:
        if key is None:
            raise ValueError("final_test=True requires an EvaluationKey")
        if reservation is None:
            raise FinalTestReservationError(
                "final_test=True requires a pre-run reservation from reserve_final_test"
            )
        if (
            reservation.get("event") != "reserved"
            or reservation.get("key") != key.key()
            or reservation.get("experiment_id") != experiment_id
            or reservation.get("output_path") != output_path
        ):
            raise FinalTestReservationError(
                "reservation does not match this key, experiment id and output path"
            )
    manifest_sha = canonical_sha256(manifest)
    reserved_manifest_sha: str | None = None
    if final_test:
        assert reservation is not None  # validated above
        reserved_manifest_sha = reservation.get("manifest_sha256")
        if reserved_manifest_sha is not None and reserved_manifest_sha != manifest_sha:
            raise FinalTestReservationError(
                "manifest digest does not match the pre-run reservation"
            )
    exp_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = exp_dir / "manifest.json"
    write_or_verify_manifest(manifest_path, manifest)
    payload = json.loads(json.dumps(result, sort_keys=True))
    payload["experiment_id"] = experiment_id
    payload["stage"] = "final_test" if final_test else "validation"
    artifact_sha = canonical_sha256(payload)
    payload["artifact_sha256_pre_lock"] = artifact_sha

    if final_test:
        assert key is not None  # validated above
        registry_path = ledger_path or root / "research" / "manifests" / "final_test_ledger.json"
        # Serialize the ledger finalize across processes. Final runs executed
        # concurrently with the same key otherwise race on the same sequence
        # number and the later os.replace drops the earlier entry.
        with _exclusive_ledger_lock(registry_path):
            registry = FinalTestRegistry(registry_path)
            entry = registry.finalize(
                key,
                artifact_sha256=artifact_sha,
                experiment_id=experiment_id,
                output_path=output_path,
                manifest_sha256=reserved_manifest_sha,
            )
        payload["final_test_lock"] = {
            "registry": str(registry_path.relative_to(root)),
            "key": key.key(),
            "sequence": entry["sequence"],
            "entry_hash": entry["entry_hash"],
            "artifact_sha256": artifact_sha,
            "reservation_sequence": entry["reservation_sequence"],
            "reservation_entry_hash": entry["reservation_entry_hash"],
        }
        if "manifest_sha256" in entry:
            payload["final_test_lock"]["manifest_sha256"] = entry["manifest_sha256"]
    else:
        result_path = exp_dir / (filename or default_name)

    tmp = result_path.with_suffix(result_path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(result_path)
    return {
        "result_path": str(result_path),
        "manifest_path": str(manifest_path),
        "artifact_sha256": artifact_sha,
        "final_test_lock": payload.get("final_test_lock"),
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
