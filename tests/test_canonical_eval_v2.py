from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench.lock import (  # noqa: E402
    EvaluationKey,
    FinalTestAlreadyConsumedError,
    FinalTestRegistry,
    ManifestMismatchError,
    canonical_sha256,
)

V2_SCRIPT = ROOT / "benchmarks" / "run_canonical_eval_v2.py"
VERIFY_SCRIPT = ROOT / "research" / "benchmarks" / "verify_artifacts.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_v2():
    return _load("run_canonical_eval_v2_test", V2_SCRIPT)


def _load_verifier():
    return _load("verify_artifacts_test", VERIFY_SCRIPT)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_historical_v1_evidence_is_frozen_and_coexists_with_v2() -> None:
    v2 = _load_v2()
    verifier = _load_verifier()
    manifest_path = ROOT / "benchmarks" / "results" / "canonical_eval_manifest.json"
    final_path = ROOT / "benchmarks" / "results" / "canonical_eval_2026-12-24.json"
    validation_path = ROOT / "benchmarks" / "results" / "canonical_eval_validation.json"
    assert _file_sha256(manifest_path) == verifier.HISTORICAL_V1_MANIFEST_FILE_SHA256
    assert _file_sha256(final_path) == verifier.HISTORICAL_V1_FINAL_FILE_SHA256
    assert _file_sha256(validation_path) == verifier.HISTORICAL_V1_VALIDATION_FILE_SHA256
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["protocol"] == "causalstream-canonical-temporal-eval-v1"
    assert manifest["schema_version"] == 1
    assert canonical_sha256(manifest) == verifier.HISTORICAL_V1_MANIFEST_DIGEST
    v1_script = ROOT / "benchmarks" / "run_canonical_eval.py"
    assert manifest["code_sha256"]["benchmarks/run_canonical_eval.py"] == _file_sha256(v1_script)

    failures: list[str] = []
    summary: dict[str, Any] = {}
    entries = FinalTestRegistry(
        ROOT / "research" / "manifests" / "final_test_ledger.json"
    ).entries()
    verifier._verify_canonical_history(failures, summary, entries)
    assert failures == []
    historical = summary["historical_canonical_v1"]
    assert historical["verified"] is True
    assert historical["manifest_digest"] == verifier.HISTORICAL_V1_MANIFEST_DIGEST
    drift_files = [entry["file"] for entry in historical["code_drift"]]
    assert drift_files == ["src/causal_stream/recommendation.py"]
    assert summary["canonical_v2"]["ledger_reservations"] == 1
    assert summary["canonical_v2"]["ledger_completions"] == 1
    assert summary["canonical_v2"]["final_artifacts"] == 1
    assert summary["canonical_v2"]["validation_artifacts"] == 1
    assert summary["canonical_v2"]["unledgered_final_artifacts"] == 0
    assert v2._historical_reference()["manifest_sha256"] == verifier.HISTORICAL_V1_MANIFEST_DIGEST


def test_verifier_flags_unledgered_v2_final_under_unlisted_experiment_directory(
    tmp_path: Path,
) -> None:
    verifier = _load_verifier()
    exp_dir = tmp_path / "research" / "experiments" / "other-final"
    exp_dir.mkdir(parents=True)
    artifact = {
        "protocol": verifier.CANONICAL_V2_PROTOCOL_ID,
        "protocol_id": verifier.CANONICAL_V2_PROTOCOL_ID,
        "protocol_version": "2",
        "schema_version": 2,
        "stage": "final_test",
        "final_test_evaluated": True,
        "manifest_sha256": "0" * 64,
        "dataset_manifest": {},
        "final_test_lock": {},
        "historical_reference": {},
    }
    (exp_dir / "final.json").write_text(json.dumps(artifact), encoding="utf-8")
    failures: list[str] = []
    summary: dict[str, Any] = {}
    verifier._verify_canonical_v2(failures, summary, [], tmp_path)
    assert any("has no ledger completion entry" in failure for failure in failures)
    assert any("experiment id is not canonical" in failure for failure in failures)
    assert summary["canonical_v2"]["unledgered_final_artifacts"] == 1

    numeric_root = tmp_path / "numeric"
    numeric_dir = numeric_root / "research" / "experiments" / "numeric-final"
    numeric_dir.mkdir(parents=True)
    numeric = {"protocol_version": 2, "final_test_evaluated": True}
    (numeric_dir / "final.json").write_text(json.dumps(numeric), encoding="utf-8")
    numeric_failures: list[str] = []
    numeric_summary: dict[str, Any] = {}
    verifier._verify_canonical_v2(numeric_failures, numeric_summary, [], numeric_root)
    assert any(
        "has no ledger completion entry" in failure and "numeric-final" in failure
        for failure in numeric_failures
    )
    assert any(
        "protocol_version mismatch" in failure and "numeric-final" in failure
        for failure in numeric_failures
    )
    assert numeric_summary["canonical_v2"]["unledgered_final_artifacts"] == 1

    broken_root = tmp_path / "broken"
    broken_dir = broken_root / "research" / "experiments" / "canonical-eval-v2-broken-final"
    broken_dir.mkdir(parents=True)
    (broken_dir / "final.json").write_text("{not json", encoding="utf-8")
    broken_failures: list[str] = []
    broken_summary: dict[str, Any] = {}
    verifier._verify_canonical_v2(broken_failures, broken_summary, [], broken_root)
    assert any("final artifact is not valid JSON" in failure for failure in broken_failures)
    assert broken_summary["canonical_v2"]["unledgered_final_artifacts"] == 1


def test_v2_validation_manifest_is_versioned_without_touching_ledger(tmp_path: Path) -> None:
    v2 = _load_v2()
    artifact = v2.run_protocol(
        seeds=[7],
        models=["popularity", "cosine"],
        bootstrap_resamples=8,
        experiment_id="canonical-eval-v2-validation-unit",
        artifact_root=tmp_path,
    )
    exp_dir = tmp_path / "research" / "experiments" / "canonical-eval-v2-validation-unit"
    manifest_path = exp_dir / "manifest.json"
    validation_path = exp_dir / "validation.json"
    assert manifest_path.exists() and validation_path.exists()
    assert not (tmp_path / "research" / "manifests" / "final_test_ledger.json").exists()
    assert json.loads(validation_path.read_text(encoding="utf-8")) == artifact

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["experiment_id"] == "canonical-eval-v2-validation-unit"
    assert manifest["protocol"]["id"] == v2.PROTOCOL_ID
    assert manifest["protocol"]["version"] == "2"
    assert manifest["protocol"]["schema_version"] == 2
    assert manifest["protocol"]["supersedes"] == v2.SUPERSEDED_PROTOCOL_ID
    assert manifest["protocol"]["historical_v1"]["manifest_sha256"] == (
        _load_verifier().HISTORICAL_V1_MANIFEST_DIGEST
    )
    assert manifest["dataset"]["id"] == v2.DATASET_ID
    assert manifest["dataset"]["version"] == v2.DATASET_VERSION
    assert manifest["dataset"]["sha256"] == artifact["dataset_sha256"]
    assert len(manifest["dataset"]["sha256"]) == 64
    assert manifest["split"]["sha256"] == artifact["split_sha256"]
    assert manifest["split"]["preprocessing_version"] == v2.PREPROCESSING_VERSION
    assert len(manifest["dataset"]["seed_manifests"]) == 1
    assert set(manifest["code_sha256"]) >= {
        "benchmarks/run_canonical_eval_v2.py",
        "benchmarks/run_canonical_eval.py",
        "research/benchmarks/csbench/lock.py",
        "research/benchmarks/csbench/experiment.py",
    }
    assert artifact["schema_version"] == 2
    assert artifact["protocol"] == v2.PROTOCOL_ID
    assert artifact["protocol_id"] == v2.PROTOCOL_ID
    assert artifact["protocol_version"] == "2"
    assert artifact["status"] == "SYNTHETIC"
    assert artifact["dataset_id"] == v2.DATASET_ID
    assert artifact["split_sha256"] == manifest["split"]["sha256"]
    assert artifact["manifest_sha256"] == canonical_sha256(manifest)
    assert artifact["dataset_manifest"] == manifest
    assert artifact["final_test_evaluated"] is False
    assert artifact["final_test"]["status"] == "LOCKED"
    assert artifact["stage"] == "validation"
    assert "final_test_lock" not in artifact
    assert (
        artifact["historical_reference"]["manifest_sha256"]
        == (manifest["protocol"]["historical_v1"]["manifest_sha256"])
    )

    with pytest.raises(ManifestMismatchError):
        v2.run_protocol(
            seeds=[7],
            models=["popularity", "engine_rank"],
            bootstrap_resamples=8,
            experiment_id="canonical-eval-v2-validation-unit",
            artifact_root=tmp_path,
        )


def test_v2_final_reserves_before_scoring_and_refuses_alternate_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v2 = _load_v2()
    v1 = v2._v1()
    root = tmp_path / "repo"
    ledger = root / "research" / "manifests" / "final_test_ledger.json"
    observed: list[tuple[str, list[dict[str, Any]]]] = []
    original = v1._evaluate_stage_across_seeds

    def spy(bundles, stage_name, models, params, **kwargs):
        entries = FinalTestRegistry(ledger).entries()
        observed.append((stage_name, entries))
        return original(bundles, stage_name, models, params, **kwargs)

    monkeypatch.setattr(v1, "_evaluate_stage_across_seeds", spy)
    artifact = v2.run_protocol(
        seeds=[7],
        models=["popularity", "engine_rank"],
        bootstrap_resamples=8,
        evaluate_final_test=True,
        experiment_id="canonical-eval-v2-final-unit",
        artifact_root=root,
        ledger_path=ledger,
    )
    assert [stage for stage, _ in observed] == ["validation", "final_test"]
    for _, entries in observed:
        assert len(entries) == 1
        assert entries[0]["event"] == "reserved"
        payload = entries[0]["key_payload"]
        assert payload["protocol_id"] == v2.PROTOCOL_ID
        assert payload["protocol_version"] == "2"
        assert payload["dataset_id"] == v2.DATASET_ID
        assert entries[0]["experiment_id"] == "canonical-eval-v2-final-unit"
        assert entries[0]["output_path"] == (
            "research/experiments/canonical-eval-v2-final-unit/final.json"
        )
        assert entries[0]["manifest_sha256"] == artifact["manifest_sha256"]

    registry = FinalTestRegistry(ledger)
    verify_result = registry.verify()
    assert verify_result["valid"] is True
    assert verify_result["reservations"] == 1
    assert verify_result["completed"] == 1
    entries = registry.entries()
    assert [entry["event"] for entry in entries] == ["reserved", "completed"]
    receipt = artifact["final_test_lock"]
    assert isinstance(receipt, dict)
    assert receipt["key"] == entries[1]["key"]
    assert receipt["sequence"] == entries[1]["sequence"]
    assert receipt["entry_hash"] == entries[1]["entry_hash"]
    assert receipt["reservation_sequence"] == entries[0]["sequence"]
    assert receipt["reservation_entry_hash"] == entries[0]["entry_hash"]
    assert receipt["artifact_sha256"] == entries[1]["artifact_sha256"]
    assert artifact["artifact_sha256_pre_lock"] == entries[1]["artifact_sha256"]
    assert artifact["final_test_evaluated"] is True
    assert artifact["final_test"]["status"] == "SYNTHETIC"
    assert artifact["stage"] == "final_test"
    assert artifact["experiment_id"] == "canonical-eval-v2-final-unit"
    assert artifact["protocol_version"] == "2"
    final_path = root / "research" / "experiments" / "canonical-eval-v2-final-unit" / "final.json"
    assert final_path.exists()
    assert json.loads(final_path.read_text(encoding="utf-8")) == artifact

    key = EvaluationKey(
        dataset_id=v2.DATASET_ID,
        dataset_sha256=artifact["dataset_sha256"],
        protocol_id=v2.PROTOCOL_ID,
        split_sha256=artifact["split_sha256"],
        benchmark_family=v2.BENCHMARK_FAMILY,
        protocol_version="2",
        stage="final_test",
    )
    assert registry.lookup(key) is not None

    scoring_calls = len(observed)
    with pytest.raises(FinalTestAlreadyConsumedError):
        v2.run_protocol(
            seeds=[7],
            models=["popularity", "engine_rank"],
            bootstrap_resamples=8,
            evaluate_final_test=True,
            experiment_id="canonical-eval-v2-final-alternate",
            artifact_root=root,
            ledger_path=ledger,
        )
    assert len(observed) == scoring_calls
    assert not (root / "research" / "experiments" / "canonical-eval-v2-final-alternate").exists()
    assert len(registry.entries()) == 2

    # Rerunning the finalized experiment must also be refused.
    with pytest.raises(FinalTestAlreadyConsumedError):
        v2.run_protocol(
            seeds=[7],
            models=["popularity", "engine_rank"],
            bootstrap_resamples=8,
            evaluate_final_test=True,
            experiment_id="canonical-eval-v2-final-unit",
            artifact_root=root,
            ledger_path=ledger,
        )
    assert len(observed) == scoring_calls

    # Non-canonical experiment ids are refused before manifest creation or scoring.
    with pytest.raises(ValueError, match="experiment_id must match canonical-eval-v2"):
        v2.run_protocol(
            seeds=[7],
            models=["popularity", "engine_rank"],
            bootstrap_resamples=8,
            evaluate_final_test=True,
            experiment_id="v2-final-invalid",
            artifact_root=root,
            ledger_path=ledger,
        )
    assert len(observed) == scoring_calls

    # Repository artifact roots must use the global repository ledger; an alternate
    # ledger path is refused before any scoring or manifest write.
    alternate_ledger = tmp_path / "alternate-ledger.json"
    repo_experiment = ROOT / "research" / "experiments" / "canonical-eval-v2-final-repo-unit"
    try:
        with pytest.raises(ValueError, match="ledger overrides are not allowed"):
            v2.run_protocol(
                seeds=[7],
                models=["popularity", "engine_rank"],
                bootstrap_resamples=8,
                evaluate_final_test=True,
                experiment_id="canonical-eval-v2-final-repo-unit",
                artifact_root=ROOT,
                ledger_path=alternate_ledger,
            )
        assert not alternate_ledger.exists()
        assert not repo_experiment.exists()
        assert len(observed) == scoring_calls
    finally:
        if repo_experiment.exists():
            raise AssertionError(
                "refused repository override must not write an experiment directory"
            )

    # The CLI no longer accepts artifact-root or ledger-path overrides.
    with pytest.raises(SystemExit) as ledger_exit:
        v2.main(
            [
                "--experiment-id",
                "canonical-eval-v2-final-cli-unit",
                "--ledger-path",
                str(alternate_ledger),
                "--evaluate-final-test",
            ]
        )
    assert ledger_exit.value.code == 2
    with pytest.raises(SystemExit) as root_exit:
        v2.main(["--artifact-root", str(tmp_path / "alt-root")])
    assert root_exit.value.code == 2
    assert not alternate_ledger.exists()
