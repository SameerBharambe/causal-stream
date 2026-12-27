"""Content-addressed experiment manifests and the global final-test ledger.

The synthetic canonical protocol protected a final-test output file with a
per-path overwrite check. That guard did not stop a second final evaluation
written to a different ``--json-out`` path. This module closes that gap:

* ``EvaluationKey`` is a content address over dataset identity, dataset hash,
  protocol id, split hash, benchmark family and protocol version.
* ``FinalTestRegistry`` is an append-only, hash-chained ledger stored at a fixed
  path. ``reserve`` records a key BEFORE scoring starts and refuses when the key
  already exists, regardless of output path, model, user or process. ``finalize``
  links the completed artifact hash to that pre-run reservation. ``consume`` is
  kept as a legacy post-run lock for old integrations; new runners must reserve
  and finalize. Validation runs never touch the ledger.
* ``create_manifest`` / ``verify_manifest`` freeze the protocol, code hashes,
  dataset hashes, seeds, environment and commands before any final test runs.
  A changed manifest is refused rather than silently rewritten.

The ledger is local file discipline, not an external service. It is
tamper-evident (hash chain) but not tamper-proof against someone with write
access to the ledger file; publication artifacts should be committed together
with the ledger.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "EvaluationKey",
    "FinalTestAlreadyConsumedError",
    "FinalTestRegistry",
    "FinalTestReservationError",
    "ManifestMismatchError",
    "canonical_sha256",
    "code_hashes",
    "create_manifest",
    "environment_info",
    "git_state",
    "sha256_file",
    "utc_now",
    "verify_manifest",
]


class FinalTestAlreadyConsumedError(RuntimeError):
    """Raised when a final-test evaluation key has already been consumed."""


class FinalTestReservationError(RuntimeError):
    """Raised when a final-test reservation is missing or does not match the write."""


class ManifestMismatchError(RuntimeError):
    """Raised when an existing frozen experiment manifest differs from expected."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(root: str | os.PathLike[str]) -> dict[str, Any]:
    cwd = str(root)

    def _git(args: Sequence[str]) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:  # noqa: BLE001 - provenance is best effort
            return None

    commit = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain"])
    return {
        "commit": commit or "unavailable",
        "dirty": bool(status) if status is not None else None,
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]) or "unavailable",
    }


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unavailable",
        "cpu_count": os.cpu_count(),
    }
    for module_name in ("numpy", "torch", "pyarrow", "yaml"):
        try:
            module = __import__(module_name)
            info[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - optional packages
            info[module_name] = None
    try:
        meminfo = Path("/proc/meminfo").read_text()
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                info["memory_total_kb"] = int(line.split()[1])
                break
    except Exception:  # noqa: BLE001 - non-Linux hosts
        info["memory_total_kb"] = None
    return info


def code_hashes(root: str | os.PathLike[str], paths: Sequence[str]) -> dict[str, str]:
    base = Path(root)
    hashes: dict[str, str] = {}
    for relative in paths:
        target = base / relative
        if target.exists() and target.is_file():
            hashes[relative] = sha256_file(target)
        else:
            hashes[relative] = "missing"
    return hashes


@dataclass(frozen=True)
class EvaluationKey:
    """Content address for one protected final-test evaluation."""

    dataset_id: str
    dataset_sha256: str
    protocol_id: str
    split_sha256: str
    benchmark_family: str
    protocol_version: str = "1"
    stage: str = "final_test"

    def payload(self) -> dict[str, str]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_sha256": self.dataset_sha256,
            "protocol_id": self.protocol_id,
            "split_sha256": self.split_sha256,
            "benchmark_family": self.benchmark_family,
            "protocol_version": self.protocol_version,
            "stage": self.stage,
        }

    def key(self) -> str:
        return canonical_sha256(self.payload())


class FinalTestRegistry:
    """Append-only global consumption ledger for protected final tests."""

    VERSION = 1

    def __init__(self, ledger_path: str | os.PathLike[str]) -> None:
        self.path = Path(ledger_path)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": self.VERSION, "entries": []}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
            raise ManifestMismatchError(f"malformed final-test ledger: {self.path}")
        return raw

    def _verify_chain(self, ledger: Mapping[str, Any]) -> None:
        previous = "genesis"
        for index, entry in enumerate(ledger.get("entries", [])):
            if not isinstance(entry, dict):
                raise ManifestMismatchError(f"ledger entry {index} is not an object")
            recorded_prev = entry.get("prev_hash")
            if recorded_prev != previous:
                raise ManifestMismatchError(
                    f"ledger hash chain broken at entry {index}: {recorded_prev!r} != {previous!r}"
                )
            body = {k: v for k, v in entry.items() if k != "entry_hash"}
            expected = canonical_sha256(body)
            if entry.get("entry_hash") != expected:
                raise ManifestMismatchError(f"ledger entry {index} hash mismatch")
            previous = expected

    def verify(self) -> dict[str, Any]:
        ledger = self._load()
        self._verify_chain(ledger)
        entries = ledger.get("entries", [])
        return {
            "path": str(self.path),
            "valid": True,
            "entries": len(entries),
            "reservations": sum(1 for entry in entries if entry.get("event") == "reserved"),
            "completed": sum(
                1 for entry in entries if entry.get("event") in (None, "completed")
            ),
            "head_hash": entries[-1]["entry_hash"] if entries else "genesis",
        }

    def entries(self) -> list[dict[str, Any]]:
        ledger = self._load()
        self._verify_chain(ledger)
        return list(ledger.get("entries", []))

    def lookup(self, key: EvaluationKey) -> dict[str, Any] | None:
        target = key.key()
        for entry in self.entries():
            if entry.get("key") == target:
                return entry
        return None

    def _write(self, ledger: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _append(ledger: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        entries = ledger["entries"]
        body["sequence"] = len(entries) + 1
        body["prev_hash"] = entries[-1]["entry_hash"] if entries else "genesis"
        body["entry_hash"] = canonical_sha256(body)
        entries.append(body)
        return body

    def reserve(
        self,
        key: EvaluationKey,
        *,
        experiment_id: str,
        output_path: str,
        metadata: Mapping[str, Any] | None = None,
        manifest_sha256: str | None = None,
        reserved_at: str | None = None,
    ) -> dict[str, Any]:
        """Reserve a final-test key BEFORE scoring; refuse any reuse of the key.

        A repeated reservation for the same key, experiment id and output path is
        returned as-is so an interrupted run can resume and finalize. Any other
        reuse of the key is refused before computation starts. When a manifest
        digest is supplied it is pinned in the hash-chained entry, and a resume
        with a different digest is refused.
        """
        if manifest_sha256 is not None and len(manifest_sha256) != 64:
            raise ValueError("manifest_sha256 must be a 64-character SHA-256 hex digest")
        ledger = self._load()
        self._verify_chain(ledger)
        target = key.key()
        entries = ledger.get("entries", [])
        for entry in entries:
            if entry.get("key") != target:
                continue
            if (
                entry.get("event") == "reserved"
                and entry.get("experiment_id") == experiment_id
                and entry.get("output_path") == output_path
            ):
                if manifest_sha256 is not None and entry.get("manifest_sha256") != manifest_sha256:
                    raise FinalTestReservationError(
                        "existing reservation pins a different manifest digest for this key"
                    )
                completed = any(
                    other.get("event") == "completed"
                    and other.get("reservation_sequence") == entry.get("sequence")
                    for other in entries
                )
                if not completed:
                    return entry
                raise FinalTestAlreadyConsumedError(
                    "final-test key already consumed at "
                    f"{entry.get('reserved_at')} by {experiment_id} "
                    f"(output {entry.get('output_path')}); a new final test requires "
                    "a new protocol version, dataset version or split"
                )
            raise FinalTestAlreadyConsumedError(
                "final-test key already reserved at "
                f"{entry.get('reserved_at', entry.get('consumed_at'))} by "
                f"{entry.get('experiment_id')} (output {entry.get('output_path')}); "
                "a new final test requires a new protocol version, dataset version or split"
            )
        body: dict[str, Any] = {
            "event": "reserved",
            "key": target,
            "key_payload": key.payload(),
            "experiment_id": experiment_id,
            "output_path": output_path,
            "reserved_at": reserved_at or utc_now(),
            "metadata": dict(metadata or {}),
        }
        if manifest_sha256 is not None:
            body["manifest_sha256"] = manifest_sha256
        written = self._append(ledger, body)
        self._write(ledger)
        return written

    def finalize(
        self,
        key: EvaluationKey,
        *,
        artifact_sha256: str,
        experiment_id: str,
        output_path: str,
        manifest_sha256: str | None = None,
        consumed_at: str | None = None,
    ) -> dict[str, Any]:
        """Record a completed artifact linked to its pre-run reservation.

        Metadata and manifest digest are copied from the ledger reservation, not
        from caller input, so tampering with a caller's reservation copy cannot
        change what the ledger records.
        """
        if len(artifact_sha256) != 64:
            raise ValueError("artifact_sha256 must be a 64-character SHA-256 hex digest")
        if manifest_sha256 is not None and len(manifest_sha256) != 64:
            raise ValueError("manifest_sha256 must be a 64-character SHA-256 hex digest")
        ledger = self._load()
        self._verify_chain(ledger)
        target = key.key()
        matching = [entry for entry in ledger.get("entries", []) if entry.get("key") == target]
        reservations = [
            entry
            for entry in matching
            if entry.get("event") == "reserved"
            and entry.get("experiment_id") == experiment_id
            and entry.get("output_path") == output_path
        ]
        if not reservations:
            if matching:
                first = matching[0]
                raise FinalTestReservationError(
                    "final-test reservation does not match: key was reserved by "
                    f"{first.get('experiment_id')} at {first.get('output_path')}"
                )
            raise FinalTestReservationError(
                "final-test key has no pre-run reservation; call reserve() before scoring"
            )
        if any(entry.get("event") != "reserved" for entry in matching):
            raise FinalTestAlreadyConsumedError(
                "final-test key already consumed by a completed ledger entry"
            )
        if len(reservations) > 1:
            raise FinalTestReservationError("multiple reservations exist for one final-test key")
        reservation = reservations[0]
        reserved_manifest = reservation.get("manifest_sha256")
        if reserved_manifest is not None and manifest_sha256 != reserved_manifest:
            raise FinalTestReservationError(
                "manifest digest does not match the pre-run reservation"
            )
        if reserved_manifest is None and manifest_sha256 is not None:
            raise FinalTestReservationError("reservation has no manifest digest to match")
        body: dict[str, Any] = {
            "event": "completed",
            "key": target,
            "key_payload": key.payload(),
            "experiment_id": experiment_id,
            "output_path": output_path,
            "artifact_sha256": artifact_sha256,
            "consumed_at": consumed_at or utc_now(),
            "reservation_sequence": reservation["sequence"],
            "reservation_entry_hash": reservation["entry_hash"],
            "metadata": dict(reservation.get("metadata", {})),
        }
        if reserved_manifest is not None:
            body["manifest_sha256"] = reserved_manifest
        written = self._append(ledger, body)
        self._write(ledger)
        return written

    def consume(
        self,
        key: EvaluationKey,
        *,
        artifact_sha256: str,
        experiment_id: str,
        output_path: str,
        metadata: Mapping[str, Any] | None = None,
        consumed_at: str | None = None,
    ) -> dict[str, Any]:
        """Legacy post-run lock: record consumption, refusing reuse of the same key.

        New integrations should call ``reserve`` before scoring and ``finalize``
        after writing the artifact. This method remains for old artifacts/tests.
        """
        if len(artifact_sha256) != 64:
            raise ValueError("artifact_sha256 must be a 64-character SHA-256 hex digest")
        ledger = self._load()
        self._verify_chain(ledger)
        target = key.key()
        for entry in ledger.get("entries", []):
            if entry.get("key") == target:
                raise FinalTestAlreadyConsumedError(
                    "final-test key already consumed or reserved at "
                    f"{entry.get('consumed_at', entry.get('reserved_at'))} by "
                    f"{entry.get('experiment_id')} (output {entry.get('output_path')}); "
                    "a new final test requires a new protocol version, dataset version or split"
                )
        body: dict[str, Any] = {
            "key": target,
            "key_payload": key.payload(),
            "experiment_id": experiment_id,
            "output_path": output_path,
            "artifact_sha256": artifact_sha256,
            "consumed_at": consumed_at or utc_now(),
            "metadata": dict(metadata or {}),
        }
        written = self._append(ledger, body)
        self._write(ledger)
        return written


def create_manifest(
    *,
    experiment_id: str,
    dataset: Mapping[str, Any],
    protocol: Mapping[str, Any],
    split: Mapping[str, Any],
    config: Mapping[str, Any],
    seeds: Sequence[int],
    root: str | os.PathLike[str],
    code_paths: Sequence[str],
    commands: Mapping[str, str],
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Create an immutable experiment manifest before a benchmark stage runs."""
    return {
        "manifest_version": 1,
        "experiment_id": experiment_id,
        "created_at": utc_now(),
        "dataset": dict(dataset),
        "protocol": dict(protocol),
        "split": dict(split),
        "config": dict(config),
        "seeds": [int(seed) for seed in seeds],
        "code_sha256": code_hashes(root, code_paths),
        "git": git_state(root),
        "environment": environment_info(),
        "commands": dict(commands),
        "notes": list(notes),
    }


def write_or_verify_manifest(
    path: str | os.PathLike[str], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Write a manifest once; later calls must match it exactly."""
    target = Path(path)
    payload = json.loads(json.dumps(manifest, sort_keys=True))
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if existing != payload:
            raise ManifestMismatchError(
                f"existing manifest {target} differs from the current protocol; "
                "use a new experiment id or protocol version"
            )
        return existing
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def verify_manifest(
    path: str | os.PathLike[str], expected: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Load a manifest and optionally verify that it matches ``expected``."""
    target = Path(path)
    if not target.exists():
        raise ManifestMismatchError(f"manifest not found: {target}")
    loaded = json.loads(target.read_text(encoding="utf-8"))
    if expected is not None and loaded != json.loads(json.dumps(expected, sort_keys=True)):
        raise ManifestMismatchError(f"manifest {target} does not match the expected payload")
    return loaded
