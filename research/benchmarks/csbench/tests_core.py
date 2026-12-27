"""Core unit tests for the research benchmark toolkit (run with pytest)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "benchmarks"))

from csbench import lock, metrics, stats  # noqa: E402


def test_ndcg_uses_full_ground_truth_ideal() -> None:
    # One relevant item at rank 1 out of two held-out relevant items.
    value = metrics.ndcg_at_k_from_truth([1.0, 0.0, 0.0], [1.0, 1.0], k=3)
    expected = 1.0 / (1.0 + 1.0 / np.log2(3.0))
    assert value == pytest.approx(expected)
    assert metrics.ndcg_at_k_from_truth([0.0, 0.0], [1.0], k=3) == 0.0
    assert metrics.ndcg_at_k_from_truth([1.0], [], k=3) == 0.0


def test_ranking_and_calibration_metrics() -> None:
    assert metrics.mrr_at_k([0.0, 1.0, 1.0], 10) == pytest.approx(0.5)
    assert metrics.hit_rate_at_k([0.0, 1.0], 10) == 1.0
    assert metrics.average_precision_at_k([1.0, 0.0, 1.0], 10, total_relevant=3) == pytest.approx(
        (1.0 + 2.0 / 3.0) / 3.0
    )
    assert metrics.auc_score([0.0, 0.0, 1.0, 1.0], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert metrics.auc_score([0.0, 1.0], [0.5, 0.5]) == pytest.approx(0.5)
    assert metrics.log_loss([1.0, 0.0], [0.9, 0.1]) < 0.2
    assert metrics.brier_score([1.0, 0.0], [0.9, 0.1]) == pytest.approx(0.01)
    assert metrics.expected_calibration_error([0.0] * 10 + [1.0] * 10, [0.05] * 10 + [0.95] * 10) == pytest.approx(0.05)


def test_cluster_bootstrap_keeps_clusters_and_is_deterministic() -> None:
    diffs = [0.1, 0.2, 0.3, -0.1, 0.0, 0.4]
    clusters = ["a", "a", "b", "b", "c", "c"]
    first = stats.cluster_bootstrap_paired(
        diffs, clusters, n_resamples=300, seed=7
    )
    second = stats.cluster_bootstrap_paired(
        diffs, clusters, n_resamples=300, seed=7
    )
    assert first == second
    assert first["clusters"] == 3
    assert first["rows"] == 6
    assert first["ci_low"] <= first["delta"] <= first["ci_high"]
    assert first["delta"] == pytest.approx(np.mean(diffs))


def test_cluster_bootstrap_detects_clear_difference() -> None:
    diffs = [0.2 + 0.01 * i for i in range(100)]
    result = stats.cluster_bootstrap_paired(diffs, None, n_resamples=500, seed=42)
    assert result["excludes_zero"] is True
    assert result["ci_low"] > 0.0
    assert result["p_value_two_sided"] < 0.05


def test_hierarchical_seed_bootstrap_reports_variance_components() -> None:
    values = {
        7: [0.20, 0.22, 0.24, 0.26],
        13: [0.30, 0.32, 0.34, 0.36],
        42: [0.25, 0.27, 0.29, 0.31],
    }
    result = stats.hierarchical_seed_bootstrap(values, n_resamples=400, seed=11)
    assert result["seeds"] == 3
    assert result["between_seed_variance"] > 0.0
    assert result["within_seed_variance_mean"] > 0.0
    assert 0.0 < result["icc_seed"] < 1.0
    assert result["ci_low"] <= result["delta"] <= result["ci_high"]
    assert result["warning"] is not None
    assert result["unit_of_resampling"].startswith("seed")


def test_holm_bonferroni() -> None:
    adjusted = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.5])
    assert adjusted[0] == pytest.approx(0.04)
    assert adjusted[2] == pytest.approx(0.09)
    assert adjusted[1] == pytest.approx(0.09)
    assert adjusted[3] == pytest.approx(0.5)


def _key() -> "lock.EvaluationKey":
    return lock.EvaluationKey(
        dataset_id="unit-dataset",
        dataset_sha256="a" * 64,
        protocol_id="protocol-v1",
        split_sha256="b" * 64,
        benchmark_family="general_recommendation",
    )


def test_final_test_registry_is_global_and_append_only(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    registry = lock.FinalTestRegistry(ledger)
    key = _key()
    assert registry.lookup(key) is None

    entry = registry.consume(
        key,
        artifact_sha256="c" * 64,
        experiment_id="exp-1",
        output_path="research/experiments/exp-1/final.json",
    )
    assert entry["sequence"] == 1
    assert entry["prev_hash"] == "genesis"
    assert registry.lookup(key)["experiment_id"] == "exp-1"

    # Same key, different output path, different experiment id: still refused.
    with pytest.raises(lock.FinalTestAlreadyConsumedError):
        registry.consume(
            key,
            artifact_sha256="d" * 64,
            experiment_id="exp-2",
            output_path="some/other/path.json",
        )
    assert len(registry.entries()) == 1

    # A different split or protocol has a different key and is allowed.
    other = lock.EvaluationKey(
        dataset_id="unit-dataset",
        dataset_sha256="a" * 64,
        protocol_id="protocol-v2",
        split_sha256="e" * 64,
        benchmark_family="general_recommendation",
    )
    registry.consume(
        other,
        artifact_sha256="f" * 64,
        experiment_id="exp-3",
        output_path="research/experiments/exp-3/final.json",
    )
    verified = registry.verify()
    assert verified["valid"] is True
    assert verified["entries"] == 2

    # Tampering breaks the hash chain.
    payload = json.loads(ledger.read_text())
    payload["entries"][0]["experiment_id"] = "tampered"
    ledger.write_text(json.dumps(payload))
    with pytest.raises(lock.ManifestMismatchError):
        registry.verify()


def test_manifest_freeze_and_mismatch(tmp_path: Path) -> None:
    manifest = lock.create_manifest(
        experiment_id="unit-exp",
        dataset={"id": "unit", "sha256": "a" * 64},
        protocol={"id": "unit-protocol"},
        split={"sha256": "b" * 64},
        config={"k": 10},
        seeds=[7],
        root=ROOT,
        code_paths=["research/benchmarks/csbench/lock.py"],
        commands={"run": "echo unit"},
    )
    path = tmp_path / "manifest.json"
    written = lock.write_or_verify_manifest(path, manifest)
    assert written["experiment_id"] == "unit-exp"
    lock.write_or_verify_manifest(path, manifest)
    changed = json.loads(json.dumps(manifest))
    changed["config"]["k"] = 20
    before = path.read_text()
    with pytest.raises(lock.ManifestMismatchError):
        lock.write_or_verify_manifest(path, changed)
    assert path.read_text() == before
    assert lock.verify_manifest(path, manifest)["manifest_version"] == 1


def test_experiment_writer_refuses_final_reuse_across_output_paths(tmp_path: Path) -> None:
    from csbench import experiment

    key = _key()
    manifest_a = {"experiment_id": "exp-a", "protocol": {"id": "protocol-v1"}}
    validation = experiment.write_experiment_artifact(
        root=tmp_path,
        experiment_id="exp-a",
        manifest=manifest_a,
        result={"metric": 0.5},
        final_test=False,
        key=key,
    )
    ledger = tmp_path / "research" / "manifests" / "final_test_ledger.json"
    assert validation["final_test_lock"] is None
    assert not ledger.exists(), "validation writes must never touch the final-test ledger"

    # A final write without a pre-run reservation is refused.
    with pytest.raises(lock.FinalTestReservationError):
        experiment.write_experiment_artifact(
            root=tmp_path,
            experiment_id="exp-a",
            manifest=manifest_a,
            result={"metric": 0.5},
            final_test=True,
            key=key,
        )

    reservation = experiment.reserve_final_test(
        root=tmp_path, experiment_id="exp-a", key=key
    )
    assert reservation["event"] == "reserved"
    assert reservation["sequence"] == 1
    assert ledger.exists()
    assert not (tmp_path / "research" / "experiments" / "exp-a" / "final.json").exists()

    first = experiment.write_experiment_artifact(
        root=tmp_path,
        experiment_id="exp-a",
        manifest=manifest_a,
        result={"metric": 0.5},
        final_test=True,
        key=key,
        reservation=reservation,
    )
    assert first["final_test_lock"]["sequence"] == 2
    assert first["final_test_lock"]["reservation_sequence"] == 1
    assert first["final_test_lock"]["reservation_entry_hash"] == reservation["entry_hash"]

    # The global key is now blocked before any other run can score.
    with pytest.raises(lock.FinalTestAlreadyConsumedError):
        experiment.reserve_final_test(root=tmp_path, experiment_id="exp-b", key=key)
    with pytest.raises(lock.FinalTestAlreadyConsumedError):
        experiment.write_experiment_artifact(
            root=tmp_path,
            experiment_id="exp-a",
            manifest=manifest_a,
            result={"metric": 0.5},
            final_test=True,
            key=key,
            reservation=reservation,
        )

    # A reservation cannot be replayed under another experiment id.
    other_key = lock.EvaluationKey(
        dataset_id="unit-dataset",
        dataset_sha256="a" * 64,
        protocol_id="protocol-v2",
        split_sha256="e" * 64,
        benchmark_family="general_recommendation",
    )
    other_reservation = experiment.reserve_final_test(
        root=tmp_path, experiment_id="exp-c", key=other_key
    )
    with pytest.raises(lock.FinalTestReservationError):
        experiment.write_experiment_artifact(
            root=tmp_path,
            experiment_id="exp-d",
            manifest={"experiment_id": "exp-d", "protocol": {"id": "protocol-v2"}},
            result={"metric": 0.5},
            final_test=True,
            key=other_key,
            reservation=other_reservation,
        )


def test_concurrent_final_writers_serialize_ledger(tmp_path: Path) -> None:
    import subprocess

    barrier = tmp_path / "go"
    worker_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from csbench import experiment, lock\n"
        "root = Path(sys.argv[2]); barrier = Path(sys.argv[3]); name = sys.argv[4]\n"
        "while not barrier.exists(): time.sleep(0.005)\n"
        "key = lock.EvaluationKey(dataset_id='unit-dataset', dataset_sha256='a'*64, "
        "protocol_id='protocol-v1', split_sha256='b'*64, "
        "benchmark_family='general_recommendation')\n"
        "try:\n"
        "    reservation = experiment.reserve_final_test(root=root, experiment_id=name, key=key)\n"
        "    experiment.write_experiment_artifact(root=root, experiment_id=name, "
        "manifest={'experiment_id': name, 'protocol': {'id': 'protocol-v1'}}, "
        "result={'metric': 0.5, 'writer': name}, final_test=True, key=key, "
        "reservation=reservation)\n"
        "    print('OK')\n"
        "except (lock.FinalTestAlreadyConsumedError, lock.FinalTestReservationError):\n"
        "    print('REFUSED')\n"
    )
    workers = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                worker_code,
                str(ROOT / "research" / "benchmarks"),
                str(tmp_path),
                str(barrier),
                f"exp-{index}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(3)
    ]
    barrier.write_text("go", encoding="utf-8")
    outputs = [worker.communicate(timeout=60) for worker in workers]
    for worker, (_stdout, stderr) in zip(workers, outputs, strict=True):
        assert worker.returncode == 0, stderr
    statuses = [stdout.strip().splitlines()[-1] for stdout, _stderr in outputs]
    assert statuses.count("OK") == 1, statuses
    assert statuses.count("REFUSED") == 2, statuses

    registry = lock.FinalTestRegistry(tmp_path / "research" / "manifests" / "final_test_ledger.json")
    verified = registry.verify()
    assert verified["valid"] is True
    assert verified["entries"] == 2
    assert verified["reservations"] == 1
    assert verified["completed"] == 1
    winner = statuses.index("OK")
    final_path = tmp_path / "research" / "experiments" / f"exp-{winner}" / "final.json"
    assert final_path.exists()
    artifact = json.loads(final_path.read_text(encoding="utf-8"))
    assert artifact["final_test_lock"]["sequence"] == 2
    assert artifact["final_test_lock"]["reservation_sequence"] == 1
    assert not (tmp_path / "research" / "experiments" / f"exp-{(winner + 1) % 3}" / "final.json").exists()


def test_reservation_lifecycle_and_validation(tmp_path: Path) -> None:
    registry = lock.FinalTestRegistry(tmp_path / "ledger.json")
    key = _key()
    meta = {"dataset_id": "unit-dataset", "protocol_id": "protocol-v1"}
    reserved = registry.reserve(
        key,
        experiment_id="exp-r",
        output_path="research/experiments/exp-r/final.json",
        metadata=meta,
    )
    assert reserved["event"] == "reserved"
    assert "artifact_sha256" not in reserved
    assert "consumed_at" not in reserved
    assert registry.lookup(key)["event"] == "reserved"

    # Same key, experiment and output path resumes the open reservation.
    again = registry.reserve(
        key,
        experiment_id="exp-r",
        output_path="research/experiments/exp-r/final.json",
        metadata=meta,
    )
    assert again["sequence"] == reserved["sequence"] == 1
    assert len(registry.entries()) == 1

    # Same key for another experiment or path is refused before scoring.
    with pytest.raises(lock.FinalTestAlreadyConsumedError):
        registry.reserve(
            key, experiment_id="exp-other", output_path="elsewhere/final.json"
        )

    # Finalize must match the experiment id and output path pinned at reserve.
    with pytest.raises(lock.FinalTestReservationError):
        registry.finalize(
            key,
            artifact_sha256="c" * 64,
            experiment_id="exp-r",
            output_path="research/experiments/exp-r/other.json",
        )
    with pytest.raises(lock.FinalTestReservationError):
        registry.finalize(
            key,
            artifact_sha256="c" * 64,
            experiment_id="exp-other",
            output_path="research/experiments/exp-r/final.json",
        )

    completed = registry.finalize(
        key,
        artifact_sha256="c" * 64,
        experiment_id="exp-r",
        output_path="research/experiments/exp-r/final.json",
    )
    assert completed["event"] == "completed"
    assert completed["sequence"] == 2
    assert completed["reservation_sequence"] == 1
    assert completed["reservation_entry_hash"] == reserved["entry_hash"]

    with pytest.raises(lock.FinalTestAlreadyConsumedError):
        registry.finalize(
            key,
            artifact_sha256="d" * 64,
            experiment_id="exp-r",
            output_path="research/experiments/exp-r/final.json",
        )
    with pytest.raises(lock.FinalTestAlreadyConsumedError):
        registry.reserve(
            key,
            experiment_id="exp-r",
            output_path="research/experiments/exp-r/final.json",
        )

    # A key that was never reserved cannot be finalized.
    unreserved = lock.EvaluationKey(
        dataset_id="unit-dataset",
        dataset_sha256="a" * 64,
        protocol_id="protocol-v3",
        split_sha256="e" * 64,
        benchmark_family="general_recommendation",
    )
    with pytest.raises(lock.FinalTestReservationError):
        registry.finalize(
            unreserved,
            artifact_sha256="e" * 64,
            experiment_id="exp-never-reserved",
            output_path="research/experiments/exp-never-reserved/final.json",
        )
    verified = registry.verify()
    assert verified["valid"] is True
    assert verified["entries"] == 2
    assert verified["reservations"] == 1
    assert verified["completed"] == 1


def test_verify_artifacts_links_reservations_and_flags_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import verify_artifacts

    from csbench import experiment

    monkeypatch.setattr(verify_artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(verify_artifacts, "LEDGER", tmp_path / "research" / "manifests" / "final_test_ledger.json")
    monkeypatch.setattr(verify_artifacts, "EXPERIMENTS", tmp_path / "research" / "experiments")
    monkeypatch.setattr(verify_artifacts, "PROCESSED", tmp_path / "research" / "cache" / "processed")

    key = _key()
    manifest = lock.create_manifest(
        experiment_id="exp-verify",
        dataset={"id": "unit-dataset"},
        protocol={"id": "protocol-v1"},
        split={"sha256": "b" * 64},
        config={"k": 10},
        seeds=[7],
        root=tmp_path,
        code_paths=[],
        commands={"run": "echo unit"},
    )
    reservation = experiment.reserve_final_test(
        root=tmp_path, experiment_id="exp-verify", key=key
    )
    experiment.write_experiment_artifact(
        root=tmp_path,
        experiment_id="exp-verify",
        manifest=manifest,
        result={
            "dataset_id": key.dataset_id,
            "protocol_id": key.protocol_id,
            "metric": 0.5,
        },
        final_test=True,
        key=key,
        reservation=reservation,
    )
    ok, summary = verify_artifacts.verify()
    assert ok, summary["failures"]
    assert summary["artifacts_checked"] == 1
    assert summary["artifacts_expected"] == 1
    assert summary["reservations"] == 1
    assert summary["reservations_linked"] == 1

    # A reserved key with no artifact is reported, not ignored.
    other = lock.EvaluationKey(
        dataset_id="unit-dataset",
        dataset_sha256="a" * 64,
        protocol_id="protocol-v2",
        split_sha256="e" * 64,
        benchmark_family="general_recommendation",
    )
    experiment.reserve_final_test(root=tmp_path, experiment_id="exp-open", key=other)
    ok, summary = verify_artifacts.verify()
    assert not ok
    assert any("uncompleted final-test reservation" in failure for failure in summary["failures"])


def test_reservation_freezes_manifest_and_owns_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import verify_artifacts

    from csbench import experiment

    monkeypatch.setattr(verify_artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(verify_artifacts, "LEDGER", tmp_path / "research" / "manifests" / "final_test_ledger.json")
    monkeypatch.setattr(verify_artifacts, "EXPERIMENTS", tmp_path / "research" / "experiments")
    monkeypatch.setattr(verify_artifacts, "PROCESSED", tmp_path / "research" / "cache" / "processed")

    key = _key()
    manifest = lock.create_manifest(
        experiment_id="exp-frozen",
        dataset={"id": "unit-dataset"},
        protocol={"id": "protocol-v1"},
        split={"sha256": "b" * 64},
        config={"k": 10},
        seeds=[7],
        root=tmp_path,
        code_paths=[],
        commands={"run": "echo unit"},
    )
    reservation = experiment.reserve_final_test(
        root=tmp_path,
        experiment_id="exp-frozen",
        key=key,
        manifest=manifest,
        metadata={"extra": "original"},
    )
    manifest_path = tmp_path / "research" / "experiments" / "exp-frozen" / "manifest.json"
    assert manifest_path.exists()
    assert reservation["manifest_sha256"] == lock.canonical_sha256(manifest)

    changed_manifest = json.loads(json.dumps(manifest))
    changed_manifest["config"]["k"] = 99
    tampered_reservation = dict(reservation)
    tampered_reservation["metadata"] = {**reservation["metadata"], "extra": "tampered"}
    with pytest.raises(lock.FinalTestReservationError):
        experiment.write_experiment_artifact(
            root=tmp_path,
            experiment_id="exp-frozen",
            manifest=changed_manifest,
            result={"dataset_id": "unit-dataset", "protocol_id": "protocol-v1", "metric": 1.0},
            final_test=True,
            key=key,
            reservation=tampered_reservation,
        )
    experiment.write_experiment_artifact(
        root=tmp_path,
        experiment_id="exp-frozen",
        manifest=manifest,
        result={"dataset_id": "unit-dataset", "protocol_id": "protocol-v1", "metric": 1.0},
        final_test=True,
        key=key,
        reservation=tampered_reservation,
    )
    entries = lock.FinalTestRegistry(
        tmp_path / "research" / "manifests" / "final_test_ledger.json"
    ).entries()
    assert entries[0]["metadata"]["extra"] == "original"
    assert entries[1]["metadata"] == entries[0]["metadata"]
    assert entries[1]["manifest_sha256"] == entries[0]["manifest_sha256"]
    ok, summary = verify_artifacts.verify()
    assert ok, summary["failures"]
    assert summary["manifest_digest_checks"] == 2


def test_verifier_rejects_tampered_completion_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import verify_artifacts

    from csbench import experiment

    monkeypatch.setattr(verify_artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(verify_artifacts, "LEDGER", tmp_path / "research" / "manifests" / "final_test_ledger.json")
    monkeypatch.setattr(verify_artifacts, "EXPERIMENTS", tmp_path / "research" / "experiments")
    monkeypatch.setattr(verify_artifacts, "PROCESSED", tmp_path / "research" / "cache" / "processed")

    key = _key()
    manifest = lock.create_manifest(
        experiment_id="exp-tamper",
        dataset={"id": "unit-dataset"},
        protocol={"id": "protocol-v1"},
        split={"sha256": "b" * 64},
        config={"k": 10},
        seeds=[7],
        root=tmp_path,
        code_paths=[],
        commands={"run": "echo unit"},
    )
    reservation = experiment.reserve_final_test(
        root=tmp_path, experiment_id="exp-tamper", key=key, manifest=manifest
    )
    experiment.write_experiment_artifact(
        root=tmp_path,
        experiment_id="exp-tamper",
        manifest=manifest,
        result={"dataset_id": "unit-dataset", "protocol_id": "protocol-v1", "metric": 1.0},
        final_test=True,
        key=key,
        reservation=reservation,
    )
    ok, summary = verify_artifacts.verify()
    assert ok, summary["failures"]

    ledger_path = tmp_path / "research" / "manifests" / "final_test_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    completion = ledger["entries"][1]
    completion["metadata"] = {**completion["metadata"], "benchmark_family": "tampered"}
    body = {k: v for k, v in completion.items() if k != "entry_hash"}
    completion["entry_hash"] = lock.canonical_sha256(body)
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ok, summary = verify_artifacts.verify()
    assert not ok
    assert any(
        "completion metadata differs from reservation" in failure
        for failure in summary["failures"]
    )
