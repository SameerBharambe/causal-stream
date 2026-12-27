from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "run_canonical_eval.py"


def _load_canonical():
    spec = importlib.util.spec_from_file_location("run_canonical_eval_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_canonical_eval_test"] = module
    spec.loader.exec_module(module)
    return module


def test_canonical_validation_only_manifest_and_candidate_checks(tmp_path: Path) -> None:
    canonical = _load_canonical()
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "validation.json"
    models = ["popularity", "cosine", "item_item", "engine_rank", "engine_full_pipeline"]
    artifact = canonical.run_protocol(
        seeds=[7],
        models=models,
        bootstrap_resamples=50,
        bootstrap_seed=123,
        manifest_out=manifest,
        json_out=output,
    )
    assert artifact["status"] == "SYNTHETIC"
    assert artifact["final_test_evaluated"] is False
    assert artifact["final_test"]["status"] == "LOCKED"
    assert "models" not in artifact["final_test"]
    assert output.exists() and json.loads(output.read_text()) == artifact

    validation = artifact["validation"]
    assert set(validation["models"]) == set(models)
    consistency = validation["candidate_consistency"]
    assert consistency["all_seeds_no_leakage"] is True
    assert consistency["candidate_sets_identical_for_all_shared_models"] is True
    assert consistency["temporal_leakage_violations_total"] == 0
    assert consistency["truth_items_missing_total"] == 0
    assert len(consistency["by_seed"][0]["shared_candidate_set_sha256"]) == 64
    diagnostics = validation["engine_full_pipeline_diagnostics"]
    assert diagnostics["repetition_violations_total"] == 0
    assert 0.0 <= diagnostics["retrieval_recall_at_k"] <= 1.0
    assert 0.0 <= diagnostics["candidate_coverage"] <= 1.0
    assert validation["cold_start"]["engine_full_pipeline_ndcg_at_10"] >= 0.0

    seed = artifact["dataset_manifest"]["seeds"][0]
    assert len(seed["dataset_sha256"]) == 64
    assert len(seed["split_sha256"]) == 64
    assert seed["splits"]["validation"]["holdout_users"] == 60
    assert seed["splits"]["validation"]["holdout_relevant_items"] == 60
    assert seed["splits"]["final_test"]["holdout_relevant_items"] > 60
    assert set(artifact["dataset_manifest"]["code_sha256"]) >= {
        "benchmarks/run_canonical_eval.py",
        "src/causal_stream/recommendation.py",
    }

    engine_entry = validation["models"]["engine_rank"]
    cosine_entry = validation["models"]["cosine"]
    diff = engine_entry["ndcg_at_10"] - cosine_entry["ndcg_at_10"]
    comparison = engine_entry["bootstrap_vs_baselines"]["cosine"]
    assert comparison["delta"] == pytest.approx(diff, abs=1e-6)
    assert comparison["ci_low"] <= comparison["delta"] <= comparison["ci_high"]
    assert comparison["resamples"] == 50
    assert engine_entry["users_evaluated_per_seed"] == 60
    for entry in validation["models"].values():
        assert 0.0 <= entry["ndcg_at_10"] <= 1.0
        assert 0.0 <= entry["catalog_coverage"] <= 1.0
        assert 0.0 <= entry["long_tail_exposure"] <= 1.0

    loaded_manifest = json.loads(manifest.read_text())
    canonical._write_or_verify_manifest(manifest, loaded_manifest)
    changed = json.loads(json.dumps(loaded_manifest))
    changed["protocol_config"]["seeds"] = [999]
    before = manifest.read_text()
    with pytest.raises(canonical.ManifestMismatchError):
        canonical._write_or_verify_manifest(manifest, changed)
    assert manifest.read_text() == before


def test_canonical_final_test_lock_and_validation_temperature(tmp_path: Path) -> None:
    canonical = _load_canonical()
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "final.json"
    models = ["popularity", "engine_rank", "gbdt"]
    artifact = canonical.run_protocol(
        seeds=[7],
        models=models,
        bootstrap_resamples=25,
        manifest_out=manifest,
        json_out=output,
        evaluate_final_test=True,
    )
    assert artifact["final_test_evaluated"] is True
    validation = artifact["validation"]
    final_test = artifact["final_test"]
    assert final_test["status"] == "SYNTHETIC"
    assert set(final_test["models"]) == set(models)
    assert final_test["candidate_consistency"]["all_seeds_no_leakage"] is True
    assert final_test["candidate_consistency"]["temporal_leakage_violations_total"] == 0
    assert (
        final_test["engine_full_pipeline_diagnostics"]["latency_ms_mean_across_seed_percentiles"]
        is None
    )
    validation_temps = validation["calibration_temperatures_fitted"]
    assert "7" in validation_temps and "gbdt" in validation_temps["7"]
    calibration = final_test["calibration"]["gbdt"]
    assert calibration["rows_total"] > 0
    assert calibration["positives_total"] > 60
    assert calibration["calibrated"]["temperature"] == pytest.approx(
        validation_temps["7"]["gbdt"], abs=1e-6
    )
    seed_test = final_test["seed_results"][0]["models"]["gbdt"]["calibration"]
    assert seed_test["calibrated"]["temperature"] == pytest.approx(
        validation_temps["7"]["gbdt"], abs=1e-6
    )
    assert (
        final_test["seed_results"][0]["candidate_consistency"]["shared_candidate_set_sha256"]
        != validation["seed_results"][0]["candidate_consistency"]["shared_candidate_set_sha256"]
    )

    content = output.read_text()
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        canonical.run_protocol(
            seeds=[7],
            models=models,
            bootstrap_resamples=25,
            manifest_out=manifest,
            json_out=output,
            evaluate_final_test=True,
        )
    assert output.read_text() == content


def test_canonical_identity_tree_and_bootstrap_helpers() -> None:
    canonical = _load_canonical()
    canonical._validate_identity(["u0", "u1"], 2)
    with pytest.raises(ValueError, match="identities"):
        canonical._validate_identity(["u0", "u2"], 2)
    with pytest.raises(ValueError, match="duplicate"):
        canonical._validate_identity(["u0", "u0"], 2)

    features = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    labels = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    model = canonical._fit_gbdt(
        features,
        labels,
        n_estimators=8,
        max_depth=1,
        learning_rate=0.3,
        min_child_weight=0.1,
        min_samples_leaf=1,
    )
    logits = canonical._gbdt_predict(model, features)
    assert logits[2] > logits[0]
    assert logits[3] > logits[1]
    assert logits.shape == labels.shape

    first = canonical._bootstrap_ci([0.1, 0.2, -0.1, 0.3], 200, 1234)
    second = canonical._bootstrap_ci([0.1, 0.2, -0.1, 0.3], 200, 1234)
    assert first == second
    assert first["delta"] == pytest.approx(0.125)
    assert first["ci_low"] <= first["delta"] <= first["ci_high"]
    assert first["rows"] == 4

    bundle = canonical._build_seed_bundle(
        seed=7, n_users=60, n_items=120, dim=8, k=10, retrieval_k=50
    )
    assert bundle.t_train_val < bundle.t_val_test
    for stage_name in ("validation", "final_test"):
        stage = bundle.stages[stage_name]
        cutoff = stage["cutoff"]
        assert all(event.event_ts < cutoff for event in stage["history_events"])
        for user_id in bundle.users:
            truth = stage["truth"][user_id]
            assert truth
            assert set(truth).isdisjoint(stage["history_positive_items"][user_id])
