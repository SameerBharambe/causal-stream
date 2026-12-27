from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "run_recsys_public_eval.py"


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("run_recsys_public_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_benchmark_report_is_honest_and_complete() -> None:
    bench = _load_benchmark()
    report = bench.run_dataset("synthetic", max_rows=1500, seed=42, n_bootstrap=25)
    assert report["dataset"] == "synthetic"
    assert report["status"] == "SYNTHETIC"
    assert report["seed"] == 42
    assert report["sample_size"] > 0
    assert len(report["dataset_sha256"]) == 64
    metrics = report["metrics"]
    assert set(metrics) == {"retrieval", "ranking", "calibration", "ope", "uplift"}
    for section in metrics.values():
        assert section["status"] == "SYNTHETIC"
    retrieval = metrics["retrieval"]
    assert 0.0 <= retrieval["recall_at_50"] <= retrieval["recall_at_100"] <= 1.0
    assert "mrr_at_100" in retrieval
    assert "ndcg_at_10" in metrics["ranking"]
    assert "baseline_cosine_ndcg_at_10" in metrics["ranking"]
    assert (
        metrics["ranking"]["baseline_stage1_retrieval_ndcg_at_10"]
        == metrics["ranking"]["baseline_cosine_ndcg_at_10"]
    )
    assert "Stage-1 retrieval order" in metrics["ranking"]["metric_scope"]
    assert "ece_before" in metrics["calibration"] and "ece_after" in metrics["calibration"]
    ope = metrics["ope"]
    assert set(ope["estimators"]) == {"ips", "snips", "dr", "dros", "switch"}
    assert ope["ess"] > 0
    for est in ope["estimators"].values():
        assert est["ci_lower"] <= est["ci_upper"]
        assert set(est) == {"value", "std", "ci_lower", "ci_upper", "ess"}
    assert "auuc" in metrics["uplift"] and "qini" in metrics["uplift"]
    assert "refutation_passed" in metrics["uplift"]
    manifest = report["manifest"]
    assert manifest["schema_version"] == 1
    assert manifest["dataset"] == "synthetic"
    assert manifest["status"] == "SYNTHETIC"
    assert manifest["seed"] == 42 and manifest["n_bootstrap"] == 25
    assert isinstance(manifest["git_commit"], str) and manifest["git_commit"]
    assert isinstance(manifest["git_dirty"], bool)
    assert manifest["python_version"] and manifest["platform"]
    assert "held-out" in manifest["split_definition"]
    assert manifest["dataset_sha256"] == report["dataset_sha256"]
    assert manifest["dataset_revision"] == report["dataset_revision"]
    assert manifest["sample_size"] == report["sample_size"]
    assert manifest["model_version"] == "causalstream-0.2.0"
    assert manifest["config"]["seed"] == 42
    assert "run_recsys_public_eval.py" in manifest["command"]
    assert "numpy" in manifest["packages"]
    # Report must be JSON serializable with no NaN tokens.
    serialized = json.dumps(report, allow_nan=False)
    assert "NOT_EXECUTED" not in serialized


def test_unavailable_public_dataset_is_not_executed_not_fabricated(monkeypatch, capsys) -> None:
    bench = _load_benchmark()

    def _fail(url: str, timeout: float = 90.0) -> bytes:
        raise bench.DatasetUnavailable(f"offline test: cannot reach {url}")

    monkeypatch.setattr(bench, "_http_bytes", _fail)
    rc = bench.main(["--dataset", "movielens_1m", "--max-rows", "1000", "--n-bootstrap", "10"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "NOT_EXECUTED"
    assert report["sample_size"] == 0
    assert "offline test" in report["reason"]
    assert all(section["status"] == "NOT_EXECUTED" for section in report["metrics"].values())
    assert report["manifest"]["command"].endswith(
        "--dataset movielens_1m --max-rows 1000 --n-bootstrap 10"
    )
    assert report["manifest"]["split_definition"].startswith("not executed")
    assert report["manifest"]["dataset_sha256"] is None

    monkeypatch.setattr(
        bench,
        "_fetch_criteo_prefix",
        lambda max_rows, timeout=90.0, seed=42: (_ for _ in ()).throw(
            bench.DatasetUnavailable("offline criteo")
        ),
    )
    rc = bench.main(["--dataset", "criteo_uplift", "--max-rows", "500", "--n-bootstrap", "10"])
    assert rc == 0
    criteo = json.loads(capsys.readouterr().out)
    assert criteo["status"] == "NOT_EXECUTED"
    assert criteo["sample_size"] == 0
    assert "offline criteo" in criteo["reason"]
    assert all(section["status"] == "NOT_EXECUTED" for section in criteo["metrics"].values())

    rc = bench.main(["--dataset", "obp", "--max-rows", "500", "--n-bootstrap", "10"])
    assert rc == 0
    obp = json.loads(capsys.readouterr().out)
    assert obp["status"] == "NOT_EXECUTED"
    assert "offline test" in obp["reason"]
