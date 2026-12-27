#!/usr/bin/env python3
"""Independent verifier for the final-test ledger, artifacts and manifests.

Checks, without writing anything:

1. The global final-test ledger hash chain (`FinalTestRegistry.verify`).
2. Every ledger entry against its artifact: the pre-lock canonical SHA-256 of
   the artifact body equals the ledger ``artifact_sha256`` and the receipt,
   the receipt sequence/entry hash match, the key recomputes from
   ``key_payload``, and experiment/output metadata agree.
3. Dataset file hashes recorded in each experiment manifest (files that have a
   path in the manifest). Hashes without a recorded path (e.g. raw archives)
   are listed as not verifiable from the manifest.
4. Code hashes recorded in each manifest against the current worktree. Drift
   is a failure unless listed in ``KNOWN_POST_RUN_CODE_DRIFT`` and limited to
   the disclosed manifests.
5. ``verify_manifest`` parses every manifest.

Usage:
    .venv/bin/python research/benchmarks/verify_artifacts.py
Exit code 0 when all required checks pass.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench.lock import FinalTestRegistry, canonical_sha256, sha256_file, verify_manifest  # noqa: E402

LEDGER = ROOT / "research" / "manifests" / "final_test_ledger.json"
EXPERIMENTS = ROOT / "research" / "experiments"
PROCESSED = ROOT / "research" / "cache" / "processed"
CANONICAL_RESULTS = ROOT / "benchmarks" / "results"
CANONICAL_V1_PROTOCOL_ID = "causalstream-canonical-temporal-eval-v1"
CANONICAL_V2_PROTOCOL_ID = "causalstream-canonical-temporal-eval-v2"
V2_EXPERIMENT_ID_RE = re.compile(r"^canonical-eval-v2-[a-z0-9][a-z0-9-]{0,79}$")
HISTORICAL_V1_MANIFEST = CANONICAL_RESULTS / "canonical_eval_manifest.json"
HISTORICAL_V1_FINAL = CANONICAL_RESULTS / "canonical_eval_2026-12-24.json"
HISTORICAL_V1_VALIDATION = CANONICAL_RESULTS / "canonical_eval_validation.json"
# Pinned hashes of the frozen historical v1 evidence. These files must never be
# regenerated or rewritten; v2 artifacts are separate and ledger-linked.
HISTORICAL_V1_MANIFEST_FILE_SHA256 = (
    "51fece4e60cb790fb3f4e6100dae1fe96fc69981e0fa5a8a5297488ff0046c43"
)
HISTORICAL_V1_MANIFEST_DIGEST = "2b8e747b4486e897472431611d3bb2b9eaeebd4a916739405b6111ed239b9853"
HISTORICAL_V1_FINAL_FILE_SHA256 = "61e83417b06eef777b1c210073a654549b31a2b342d625899982a4bf9e755cdc"
HISTORICAL_V1_VALIDATION_FILE_SHA256 = (
    "6f062d636105d72ae366d2a660fbb72b774f731042d14666ac6f6b70435b6b9d"
)
KNOWN_CANONICAL_V1_CODE_DRIFT = {
    "src/causal_stream/recommendation.py": (
        "Advanced-upgrade changes after the frozen 2026-12-24 v1 run (optional retrieval "
        "index sources and additive repetition policies); the historical v1 manifest and "
        "artifacts were not rewritten and v2 records current code hashes."
    ),
}

# Disclosed post-run code changes. Any other mismatch is an error.
KNOWN_POST_RUN_CODE_DRIFT = {
    "benchmarks/run_canonical_eval_v2.py": {
        "allowed_experiment_suffixes": ("-validation-20261225", "-final-20261225"),
        "reason": (
            "Post-run M5 hardening after the official 2026-12-25 v2 artifacts: canonical "
            "experiment-id validation, removal of CLI artifact-root/ledger-path overrides, "
            "and repository-root ledger binding. Official artifacts were not recomputed or "
            "altered; their manifest digest and receipt bind the run to commit 7bd7a42."
        ),
    },
    "research/benchmarks/csbench/lock.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation methods (reserve/finalize) and the "
            "reservation error type were added after the frozen 2026-12-24 artifacts; "
            "legacy ledger entries and the EvaluationKey derivation are unchanged, "
            "and old artifacts were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_movielens.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Memory-release change (free per-seed arrays before ItemKNN and "
            "malloc_trim between seeds) and pre-run final-test reservation "
            "integration were applied after the MovieLens validation dry run; "
            "the MovieLens final artifact was produced with the pre-reservation "
            "file. Frozen artifacts were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_lastfm.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation integration (reserve_final_test before "
            "scoring, finalize after scoring) was applied after the frozen 2026-12-24 "
            "Last.fm artifacts; results were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_kuairec.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation integration was applied after the frozen "
            "2026-12-24 KuaiRec artifacts; results were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_amazon.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation integration was applied after the frozen "
            "2026-12-24 Amazon Reviews artifacts; results were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_cross_category.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation integration was applied after the frozen "
            "2026-12-24 cross-category artifacts; results were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_criteo.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation integration was applied after the frozen "
            "2026-12-24 Criteo artifacts; results were not recomputed or altered."
        ),
    },
    "research/benchmarks/run_open_bandit.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Pre-run final-test reservation integration was applied after the frozen "
            "2026-12-24 Open Bandit artifacts; results were not recomputed or altered."
        ),
    },
    "src/causal_stream/recommendation.py": {
        "allowed_experiment_suffixes": (
            "-validation-20261224",
            "-final-20261224",
            "-validation-20261225",
            "-final-20261225",
        ),
        "reason": (
            "Advanced-upgrade changes applied after the frozen 2026-12-24 and "
            "canonical-v2 2026-12-25 artifacts: optional retrieval-index sources, new "
            "repetition policies (default suppress_recent unchanged), additive "
            "retrieval_index_version and Candidate.collaborative_score fields, "
            "homepage-template collaborative/time-aware/suppress_consumed settings, "
            "warm-profile cold-start source gating, and a user-scoped fix for "
            "consumed-item repetition filtering. Old artifacts were not rewritten; "
            "their engine results remain the prior-engine reference. A rerun with "
            "the current file can differ from frozen artifacts."
        ),
    },
    "research/benchmarks/csbench/engine_bridge.py": {
        "allowed_experiment_suffixes": (
            "-validation-20261224",
            "-final-20261224",
            "-validation-20261225",
            "-final-20261225",
        ),
        "reason": (
            "Added training-only retrieval-index construction helper and optional "
            "retrieval_index/objective pass-through after the frozen 2026-12-24 and "
            "canonical-v2 2026-12-25 artifacts. Existing sampled-model scoring is "
            "unchanged; frozen artifacts were not recomputed or altered."
        ),
    },
    "src/causal_stream/recsys_ranker.py": {
        "allowed_experiment_suffixes": ("-validation-20261224", "-final-20261224"),
        "reason": (
            "Added public importance_weighted_policy_value helper after the frozen "
            "Open Bandit final/validation artifacts; existing estimator functions "
            "(IPS, SNIPS, DR, DRos, DM) are unchanged and old artifacts were not "
            "rewritten."
        ),
    },
}


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cross_category_path(logical: str) -> Path | None:
    """Map 'digital-music_content' / 'gift-cards_interactions' to processed files."""
    if "_" not in logical:
        return None
    category, kind = logical.rsplit("_", 1)
    if kind == "content":
        return PROCESSED / f"amazon-{category}-2023_content.npz"
    if kind == "interactions":
        return PROCESSED / f"amazon-{category}-2023.npz"
    return None


def _verify_canonical_history(
    failures: list[str], summary: dict[str, Any], entries: list[dict[str, Any]]
) -> None:
    """Audit the frozen v1 manifest/artifacts and the ledger-linked v2 evidence."""
    before = len(failures)
    hist: dict[str, Any] = {
        "protocol": CANONICAL_V1_PROTOCOL_ID,
        "verified": False,
        "code_matches": 0,
        "code_drift": [],
        "manifest_file": str(HISTORICAL_V1_MANIFEST.relative_to(ROOT)),
        "final_artifact": str(HISTORICAL_V1_FINAL.relative_to(ROOT)),
        "validation_artifact": str(HISTORICAL_V1_VALIDATION.relative_to(ROOT)),
    }
    expected_files = (
        (HISTORICAL_V1_MANIFEST, HISTORICAL_V1_MANIFEST_FILE_SHA256, "manifest"),
        (HISTORICAL_V1_FINAL, HISTORICAL_V1_FINAL_FILE_SHA256, "final artifact"),
        (HISTORICAL_V1_VALIDATION, HISTORICAL_V1_VALIDATION_FILE_SHA256, "validation artifact"),
    )
    for path, expected_sha, label in expected_files:
        if not path.exists():
            failures.append(f"canonical v1 historical {label} missing: {path}")
            summary["historical_canonical_v1"] = hist
            return
        actual = sha256_file(path)
        if actual != expected_sha:
            failures.append(f"canonical v1 historical {label} file hash changed: {path.name}")
    manifest = json.loads(HISTORICAL_V1_MANIFEST.read_text(encoding="utf-8"))
    final_artifact = json.loads(HISTORICAL_V1_FINAL.read_text(encoding="utf-8"))
    validation_artifact = json.loads(HISTORICAL_V1_VALIDATION.read_text(encoding="utf-8"))
    manifest_digest = canonical_sha256(manifest)
    if manifest_digest != HISTORICAL_V1_MANIFEST_DIGEST:
        failures.append("canonical v1 historical manifest canonical digest changed")
    for label, artifact, final_expected in (
        ("final", final_artifact, True),
        ("validation", validation_artifact, False),
    ):
        if artifact.get("protocol") != CANONICAL_V1_PROTOCOL_ID:
            failures.append(f"canonical v1 historical {label} protocol mismatch")
        if artifact.get("status") != "SYNTHETIC":
            failures.append(f"canonical v1 historical {label} status mismatch")
        if artifact.get("dataset_manifest") != manifest:
            failures.append(f"canonical v1 historical {label} manifest copy mismatch")
        if artifact.get("manifest_sha256") != manifest_digest:
            failures.append(f"canonical v1 historical {label} manifest_sha256 mismatch")
        if bool(artifact.get("final_test_evaluated")) is not final_expected:
            failures.append(f"canonical v1 historical {label} final-test flag mismatch")
    for relative, recorded in (manifest.get("code_sha256") or {}).items():
        path = ROOT / relative
        if not path.exists():
            failures.append(f"canonical v1 historical code file missing: {relative}")
            continue
        actual = _hash_file(path)
        if actual == recorded:
            hist["code_matches"] += 1
            continue
        reason = KNOWN_CANONICAL_V1_CODE_DRIFT.get(relative)
        if reason:
            hist["code_drift"].append(
                {
                    "file": relative,
                    "recorded": str(recorded)[:16],
                    "actual": actual[:16],
                    "reason": reason,
                }
            )
        else:
            failures.append(f"canonical v1 historical code hash mismatch: {relative}")
    hist["verified"] = len(failures) == before
    hist["manifest_digest"] = manifest_digest
    summary["historical_canonical_v1"] = hist

    _verify_canonical_v2(failures, summary, entries, ROOT)


def _verify_canonical_v2(
    failures: list[str],
    summary: dict[str, Any],
    entries: list[dict[str, Any]],
    root: Path = ROOT,
) -> None:
    """Audit every v2 final/validation artifact under any experiment directory."""
    completed_entries = [
        entry for entry in entries if entry.get("event", "completed") == "completed"
    ]
    v2_entries = [
        entry
        for entry in entries
        if entry.get("key_payload", {}).get("protocol_id") == CANONICAL_V2_PROTOCOL_ID
    ]
    v2_completed = [entry for entry in v2_entries if entry.get("event", "completed") == "completed"]
    ledger_outputs = {str(entry.get("output_path")) for entry in completed_entries}
    ledger_by_output = {str(entry.get("output_path")): entry for entry in completed_entries}
    for entry in v2_entries:
        payload = entry.get("key_payload", {})
        if payload.get("protocol_version") != "2":
            failures.append(
                f"canonical v2 ledger entry {entry.get('sequence')}: protocol_version is not 2"
            )
        if payload.get("benchmark_family") != "canonical_temporal_recommendation_synthetic":
            failures.append(
                f"canonical v2 ledger entry {entry.get('sequence')}: benchmark family mismatch"
            )
        if entry.get("event", "completed") == "completed":
            output = str(entry.get("output_path", ""))
            path_parts = Path(output).parts
            if (
                len(path_parts) != 4
                or path_parts[:2] != ("research", "experiments")
                or path_parts[3] != "final.json"
                or not V2_EXPERIMENT_ID_RE.fullmatch(path_parts[2])
            ):
                failures.append(
                    f"canonical v2 ledger entry {entry.get('sequence')}: output path is not a "
                    f"canonical v2 experiment final path: {output}"
                )

    experiments_dir = root / "research" / "experiments"
    results_dir = root / "benchmarks" / "results"
    all_final = sorted(experiments_dir.glob("*/final.json")) if experiments_dir.exists() else []
    all_validation = (
        sorted(experiments_dir.glob("*/validation.json")) if experiments_dir.exists() else []
    )

    def _is_v2(artifact: dict[str, Any], directory: str) -> bool:
        return (
            artifact.get("protocol") == CANONICAL_V2_PROTOCOL_ID
            or artifact.get("protocol_id") == CANONICAL_V2_PROTOCOL_ID
            or str(artifact.get("protocol_version")) == "2"
            or bool(V2_EXPERIMENT_ID_RE.fullmatch(directory))
        )

    v2_final_paths: list[Path] = []
    unledgered_final_artifacts = 0
    for artifact_path in all_final:
        relative = str(artifact_path.relative_to(root))
        directory = artifact_path.parent.name
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            failures.append(f"experiment final artifact is not valid JSON: {relative}")
            if V2_EXPERIMENT_ID_RE.fullmatch(directory):
                v2_final_paths.append(artifact_path)
                unledgered_final_artifacts += 1
            continue
        if not isinstance(artifact, dict):
            if V2_EXPERIMENT_ID_RE.fullmatch(directory):
                failures.append(f"canonical v2 final artifact is not a JSON object: {relative}")
                v2_final_paths.append(artifact_path)
                unledgered_final_artifacts += 1
            continue
        if not _is_v2(artifact, directory):
            continue
        v2_final_paths.append(artifact_path)
        if not V2_EXPERIMENT_ID_RE.fullmatch(directory):
            failures.append(
                f"canonical v2 final artifact experiment id is not canonical: {relative}"
            )
        ledger_entry = ledger_by_output.get(relative)
        if relative not in ledger_outputs or ledger_entry is None:
            failures.append(
                f"canonical v2 final artifact has no ledger completion entry: {relative}"
            )
            unledgered_final_artifacts += 1
        if artifact.get("protocol") != CANONICAL_V2_PROTOCOL_ID:
            failures.append(f"canonical v2 final artifact protocol mismatch: {relative}")
        if artifact.get("protocol_version") != "2":
            failures.append(f"canonical v2 final artifact protocol_version mismatch: {relative}")
        if artifact.get("schema_version") != 2:
            failures.append(f"canonical v2 final artifact schema_version mismatch: {relative}")
        if artifact.get("stage") != "final_test":
            failures.append(f"canonical v2 final artifact stage mismatch: {relative}")
        if artifact.get("final_test_evaluated") is not True:
            failures.append(f"canonical v2 final artifact is not final-test evaluated: {relative}")
        receipt = artifact.get("final_test_lock")
        if not isinstance(receipt, dict):
            failures.append(
                f"canonical v2 final artifact lacks final_test_lock receipt: {relative}"
            )
        elif ledger_entry is not None:
            receipt_checks = (
                ("sequence", ledger_entry.get("sequence")),
                ("entry_hash", ledger_entry.get("entry_hash")),
                ("artifact_sha256", ledger_entry.get("artifact_sha256")),
                ("manifest_sha256", ledger_entry.get("manifest_sha256")),
            )
            for field, expected in receipt_checks:
                if expected is not None and receipt.get(field) != expected:
                    failures.append(
                        f"canonical v2 final artifact receipt {field} differs from ledger: {relative}"
                    )
        if not isinstance(artifact.get("historical_reference"), dict):
            failures.append(
                f"canonical v2 final artifact lacks historical v1 reference: {relative}"
            )
        manifest_path = artifact_path.parent / "manifest.json"
        if not manifest_path.exists():
            failures.append(f"canonical v2 final artifact lacks manifest: {relative}")
        else:
            try:
                artifact_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                failures.append(
                    f"canonical v2 final artifact manifest is not valid JSON: {relative}"
                )
            else:
                manifest_digest = canonical_sha256(artifact_manifest)
                if artifact.get("manifest_sha256") != manifest_digest:
                    failures.append(
                        f"canonical v2 final artifact manifest_sha256 mismatch: {relative}"
                    )
                if ledger_entry is not None and ledger_entry.get("manifest_sha256") not in (
                    None,
                    manifest_digest,
                ):
                    failures.append(
                        "canonical v2 final artifact ledger manifest digest differs from frozen "
                        f"manifest: {relative}"
                    )
                if artifact.get("dataset_manifest") != artifact_manifest:
                    failures.append(
                        f"canonical v2 final artifact manifest copy mismatch: {relative}"
                    )
                if artifact_manifest.get("experiment_id") != directory:
                    failures.append(
                        f"canonical v2 final artifact manifest experiment_id mismatch: {relative}"
                    )

    v2_validation_paths: list[Path] = []
    for artifact_path in all_validation:
        relative = str(artifact_path.relative_to(root))
        directory = artifact_path.parent.name
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            failures.append(f"experiment validation artifact is not valid JSON: {relative}")
            if V2_EXPERIMENT_ID_RE.fullmatch(directory):
                v2_validation_paths.append(artifact_path)
            continue
        if not isinstance(artifact, dict):
            if V2_EXPERIMENT_ID_RE.fullmatch(directory):
                failures.append(
                    f"canonical v2 validation artifact is not a JSON object: {relative}"
                )
                v2_validation_paths.append(artifact_path)
            continue
        if not _is_v2(artifact, directory):
            continue
        v2_validation_paths.append(artifact_path)
        if not V2_EXPERIMENT_ID_RE.fullmatch(directory):
            failures.append(
                f"canonical v2 validation artifact experiment id is not canonical: {relative}"
            )
        if artifact.get("protocol") != CANONICAL_V2_PROTOCOL_ID:
            failures.append(f"canonical v2 validation artifact protocol mismatch: {relative}")
        if artifact.get("protocol_version") != "2":
            failures.append(
                f"canonical v2 validation artifact protocol_version mismatch: {relative}"
            )
        if artifact.get("schema_version") != 2:
            failures.append(f"canonical v2 validation artifact schema_version mismatch: {relative}")
        if artifact.get("final_test_evaluated") is not False:
            failures.append(
                f"canonical v2 validation artifact must not evaluate final test: {relative}"
            )
        if artifact.get("stage") != "validation":
            failures.append(f"canonical v2 validation artifact stage mismatch: {relative}")
        manifest_path = artifact_path.parent / "manifest.json"
        if not manifest_path.exists():
            failures.append(f"canonical v2 validation artifact lacks manifest: {relative}")
        else:
            try:
                artifact_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                failures.append(
                    f"canonical v2 validation artifact manifest is not valid JSON: {relative}"
                )
            else:
                if artifact.get("manifest_sha256") != canonical_sha256(artifact_manifest):
                    failures.append(
                        f"canonical v2 validation artifact manifest_sha256 mismatch: {relative}"
                    )
                if artifact.get("dataset_manifest") != artifact_manifest:
                    failures.append(
                        f"canonical v2 validation artifact manifest copy mismatch: {relative}"
                    )
                if artifact_manifest.get("experiment_id") != directory:
                    failures.append(
                        "canonical v2 validation artifact manifest experiment_id mismatch: "
                        f"{relative}"
                    )

    result_glob = sorted(results_dir.glob("canonical_eval*.json")) if results_dir.exists() else []
    for artifact_path in result_glob:
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(artifact, dict) or artifact.get("final_test_evaluated") is not True:
            continue
        if artifact.get("protocol") == CANONICAL_V1_PROTOCOL_ID:
            if artifact_path.resolve() != HISTORICAL_V1_FINAL.resolve():
                failures.append(
                    "unledgered canonical v1 final artifact found: "
                    f"{artifact_path.relative_to(root)}"
                )
        elif artifact.get("protocol") == CANONICAL_V2_PROTOCOL_ID:
            failures.append(
                "canonical v2 final artifacts must live under a ledger-linked research/experiments "
                f"directory: {artifact_path.relative_to(root)}"
            )
    summary["canonical_v2"] = {
        "protocol": CANONICAL_V2_PROTOCOL_ID,
        "ledger_reservations": sum(1 for entry in v2_entries if entry.get("event") == "reserved"),
        "ledger_completions": len(v2_completed),
        "final_artifacts": len(v2_final_paths),
        "validation_artifacts": len(v2_validation_paths),
        "unledgered_final_artifacts": unledgered_final_artifacts,
    }


def verify() -> tuple[bool, dict[str, Any]]:
    failures: list[str] = []
    summary: dict[str, Any] = {}
    registry = FinalTestRegistry(LEDGER)
    ledger_result = registry.verify()
    entries = registry.entries()
    summary["ledger"] = ledger_result

    # 1-2. Ledger entries and artifacts.
    artifact_checks = 0
    reservation_checks = 0
    seen_sequences: set[int] = set()
    entries_by_key: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        key_payload = entry.get("key_payload", {})
        recomputed_key = canonical_sha256(key_payload)
        if recomputed_key != entry.get("key"):
            failures.append(
                f"ledger entry {entry.get('sequence')}: key does not recompute from key_payload"
            )
        if entry.get("sequence") in seen_sequences:
            failures.append(f"ledger entry {entry.get('sequence')}: duplicate sequence in ledger")
        seen_sequences.add(entry.get("sequence"))
        entries_by_key.setdefault(str(entry.get("key")), []).append(entry)

    completed_entries = [
        entry for entry in entries if entry.get("event", "completed") == "completed"
    ]
    reserved_entries = [entry for entry in entries if entry.get("event") == "reserved"]
    with_manifest_digest = [entry for entry in entries if entry.get("manifest_sha256") is not None]
    for key, group in entries_by_key.items():
        events = [str(item.get("event", "completed")) for item in group]
        if events.count("reserved") > 1:
            failures.append(f"ledger key {key[:12]}: duplicate reservation entries")
        if events.count("completed") > 1:
            failures.append(f"ledger key {key[:12]}: duplicate completed entries")
        unknown = [event for event in events if event not in ("reserved", "completed")]
        if unknown:
            failures.append(f"ledger key {key[:12]}: unknown entry event(s) {unknown}")
        reserved = [item for item in group if item.get("event") == "reserved"]
        completed = [item for item in group if item.get("event", "completed") == "completed"]
        if reserved:
            reservation = reserved[0]
            res_key_payload = reservation.get("key_payload", {})
            res_meta = reservation.get("metadata", {})
            if not reservation.get("reserved_at"):
                failures.append(
                    f"ledger entry {reservation.get('sequence')}: reservation has no reserved_at"
                )
            if not reservation.get("output_path"):
                failures.append(
                    f"ledger entry {reservation.get('sequence')}: reservation has no output_path"
                )
            if (
                res_meta.get("dataset_id") != res_key_payload.get("dataset_id")
                or res_meta.get("protocol_id") != res_key_payload.get("protocol_id")
                or res_meta.get("benchmark_family") != res_key_payload.get("benchmark_family")
            ):
                failures.append(
                    f"ledger entry {reservation.get('sequence')}: reservation metadata differs from key_payload"
                )
            reservation_manifest = reservation.get("manifest_sha256")
            if reservation_manifest is not None and (
                not isinstance(reservation_manifest, str) or len(reservation_manifest) != 64
            ):
                failures.append(
                    f"ledger entry {reservation.get('sequence')}: reservation manifest_sha256 is not a SHA-256 digest"
                )
            if "artifact_sha256" in reservation or "consumed_at" in reservation:
                failures.append(
                    f"ledger entry {reservation.get('sequence')}: reservation must not record a completed artifact"
                )
            if not completed:
                failures.append(
                    f"ledger entry {reservation.get('sequence')}: uncompleted final-test reservation "
                    f"(experiment {reservation.get('experiment_id')})"
                )
        if completed:
            completion = completed[0]
            if "reservation_sequence" in completion:
                linked = [
                    item
                    for item in reserved
                    if item.get("sequence") == completion.get("reservation_sequence")
                    and item.get("entry_hash") == completion.get("reservation_entry_hash")
                ]
                if len(linked) != 1:
                    failures.append(
                        f"ledger entry {completion.get('sequence')}: completion does not match a reservation in the ledger"
                    )
                else:
                    reservation = linked[0]
                    if int(completion.get("sequence", 0)) <= int(reservation.get("sequence", 0)):
                        failures.append(
                            f"ledger entry {completion.get('sequence')}: reservation must precede completion"
                        )
                    if completion.get("experiment_id") != reservation.get(
                        "experiment_id"
                    ) or completion.get("output_path") != reservation.get("output_path"):
                        failures.append(
                            f"ledger entry {completion.get('sequence')}: experiment/output differs from reservation"
                        )
                    if completion.get("metadata") != reservation.get("metadata"):
                        failures.append(
                            f"ledger entry {completion.get('sequence')}: completion metadata differs from reservation"
                        )
                    if completion.get("manifest_sha256") != reservation.get("manifest_sha256"):
                        failures.append(
                            f"ledger entry {completion.get('sequence')}: completion manifest digest differs from reservation"
                        )
                    reservation_checks += 1
            elif reserved:
                failures.append(
                    f"ledger entry {completion.get('sequence')}: completed entry does not link to its reservation"
                )

    for entry in completed_entries:
        key_payload = entry.get("key_payload", {})
        output_path = ROOT / str(entry.get("output_path", ""))
        if not output_path.exists():
            failures.append(
                f"ledger entry {entry.get('sequence')}: artifact missing at {output_path}"
            )
            continue
        artifact = json.loads(output_path.read_text(encoding="utf-8"))
        receipt = artifact.get("final_test_lock")
        if not isinstance(receipt, dict):
            failures.append(
                f"ledger entry {entry.get('sequence')}: artifact has no final_test_lock receipt"
            )
            continue
        body = {
            k: v
            for k, v in artifact.items()
            if k not in ("artifact_sha256_pre_lock", "final_test_lock")
        }
        recomputed_sha = canonical_sha256(body)
        stored_sha = artifact.get("artifact_sha256_pre_lock")
        if recomputed_sha != stored_sha:
            failures.append(
                f"{output_path.name}: artifact_sha256_pre_lock does not match canonical body hash"
            )
        if stored_sha != entry.get("artifact_sha256"):
            failures.append(
                f"{output_path.name}: artifact hash differs from ledger artifact_sha256"
            )
        if receipt.get("artifact_sha256") != stored_sha:
            failures.append(f"{output_path.name}: receipt artifact_sha256 mismatch")
        if receipt.get("sequence") != entry.get("sequence") or receipt.get(
            "entry_hash"
        ) != entry.get("entry_hash"):
            failures.append(
                f"{output_path.name}: receipt sequence/entry_hash does not match ledger entry"
            )
        if receipt.get("key") != entry.get("key"):
            failures.append(f"{output_path.name}: receipt key mismatch")
        if "reservation_sequence" in entry and (
            receipt.get("reservation_sequence") != entry.get("reservation_sequence")
            or receipt.get("reservation_entry_hash") != entry.get("reservation_entry_hash")
        ):
            failures.append(
                f"{output_path.name}: receipt reservation fields do not match ledger entry"
            )
        if "manifest_sha256" in entry and receipt.get("manifest_sha256") != entry.get(
            "manifest_sha256"
        ):
            failures.append(
                f"{output_path.name}: receipt manifest_sha256 does not match ledger entry"
            )
        if artifact.get("experiment_id") != entry.get("experiment_id"):
            failures.append(f"{output_path.name}: experiment_id differs from ledger")
        if artifact.get("stage") != "final_test":
            failures.append(f"{output_path.name}: stage is not final_test")
        metadata = entry.get("metadata", {})
        if (
            metadata.get("dataset_id") != key_payload.get("dataset_id")
            or metadata.get("protocol_id") != key_payload.get("protocol_id")
            or metadata.get("benchmark_family") != key_payload.get("benchmark_family")
        ):
            failures.append(
                f"ledger entry {entry.get('sequence')}: metadata dataset/protocol/family differs from key_payload"
            )
        if artifact.get("dataset_id") != key_payload.get("dataset_id") or artifact.get(
            "protocol_id"
        ) != key_payload.get("protocol_id"):
            failures.append(
                f"{output_path.name}: artifact dataset_id/protocol_id differs from key_payload"
            )
        artifact_checks += 1
    summary["artifacts_checked"] = artifact_checks
    summary["artifacts_expected"] = len(completed_entries)
    summary["reservations"] = len(reserved_entries)
    summary["reservations_linked"] = reservation_checks

    # 3-4. Manifests: parse, dataset hashes, code hashes.
    manifests_ok = 0
    dataset_hashes_ok = 0
    dataset_unverifiable: list[str] = []
    code_matches = 0
    code_drift: list[dict[str, str]] = []
    manifest_digests: dict[str, str] = {}
    for manifest_path in sorted(EXPERIMENTS.glob("*/manifest.json")):
        try:
            manifest = verify_manifest(manifest_path)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{manifest_path}: manifest parse failed: {exc}")
            continue
        manifests_ok += 1
        experiment_id = str(manifest.get("experiment_id"))
        manifest_digests[experiment_id] = canonical_sha256(manifest)
        dataset = manifest.get("dataset", {}) if isinstance(manifest.get("dataset"), dict) else {}
        # Generic file + sha256 pairs.
        if dataset.get("file") and dataset.get("sha256"):
            path = ROOT / str(dataset["file"])
            if not path.exists():
                dataset_unverifiable.append(
                    f"{experiment_id}:{dataset['file']} (missing from cache)"
                )
            elif sha256_file(path) == dataset["sha256"]:
                dataset_hashes_ok += 1
            else:
                failures.append(f"{experiment_id}: dataset sha256 mismatch for {dataset['file']}")
        for key, value in dataset.items():
            if key.endswith("_file") and isinstance(value, str):
                prefix = key[: -len("_file")]
                recorded = dataset.get(f"{prefix}_sha256")
                if recorded:
                    path = ROOT / value
                    if not path.exists():
                        dataset_unverifiable.append(f"{experiment_id}:{value} (missing from cache)")
                    elif sha256_file(path) == recorded:
                        dataset_hashes_ok += 1
                    else:
                        failures.append(
                            f"{experiment_id}: dataset {prefix}_sha256 mismatch for {value}"
                        )
        files_map = dataset.get("files_sha256")
        if isinstance(files_map, dict):
            for logical, recorded in files_map.items():
                path = _cross_category_path(str(logical))
                if path is None or not path.exists():
                    dataset_unverifiable.append(
                        f"{experiment_id}:{logical} (path mapping/cache unavailable)"
                    )
                elif sha256_file(path) == recorded:
                    dataset_hashes_ok += 1
                else:
                    failures.append(
                        f"{experiment_id}: files_sha256 mismatch for {logical} ({path})"
                    )
        for key, _value in dataset.items():
            if (
                key.endswith("_sha256")
                and not isinstance(dataset.get(f"{key[: -len('_sha256')]}_file"), str)
                and key != "sha256"
            ):
                # Hashes recorded without a path (raw archives, content files, etc.).
                dataset_unverifiable.append(f"{experiment_id}:{key} (no path recorded in manifest)")
        # Code hashes against current worktree.
        for relative, recorded in (manifest.get("code_sha256") or {}).items():
            path = ROOT / relative
            if not path.exists():
                failures.append(f"{experiment_id}: recorded code file missing: {relative}")
                continue
            actual = _hash_file(path)
            if actual == recorded:
                code_matches += 1
                continue
            rule = KNOWN_POST_RUN_CODE_DRIFT.get(relative)
            if rule and any(
                experiment_id.endswith(suffix) for suffix in rule["allowed_experiment_suffixes"]
            ):
                code_drift.append(
                    {
                        "experiment_id": experiment_id,
                        "file": relative,
                        "recorded": str(recorded)[:16],
                        "actual": actual[:16],
                        "status": "expected_disclosed_drift",
                    }
                )
            else:
                failures.append(f"{experiment_id}: code hash mismatch for {relative}")
    manifest_digest_checks = 0
    for entry in with_manifest_digest:
        experiment_id = str(entry.get("experiment_id"))
        recorded_digest = str(entry.get("manifest_sha256"))
        actual_digest = manifest_digests.get(experiment_id)
        if actual_digest is None:
            failures.append(
                f"ledger entry {entry.get('sequence')}: manifest digest recorded but manifest is missing for {experiment_id}"
            )
        elif actual_digest != recorded_digest:
            failures.append(
                f"ledger entry {entry.get('sequence')}: manifest digest differs from frozen manifest for {experiment_id}"
            )
        else:
            manifest_digest_checks += 1
    summary["manifest_digest_checks"] = manifest_digest_checks
    _verify_canonical_history(failures, summary, entries)
    summary["manifests_parsed"] = manifests_ok
    summary["dataset_hashes_verified"] = dataset_hashes_ok
    summary["dataset_items_not_verifiable_from_manifest"] = len(dataset_unverifiable)
    summary["code_hashes_matching"] = code_matches
    summary["expected_code_drift"] = code_drift
    summary["failures"] = failures
    return len(failures) == 0, summary


def main() -> int:
    ok, summary = verify()
    print(json.dumps(summary, indent=2))
    print("VERIFIED" if ok else "FAILED", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
