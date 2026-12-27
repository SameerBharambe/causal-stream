"""Canonical temporal evaluation protocol v2 with the global final-test guard.

Protocol v1 (``benchmarks/run_canonical_eval.py``) and its frozen manifest and
artifact stayed byte-for-byte unchanged as historical evidence. This v2 runner
reuses the v1 data, split and scoring functions but changes final-test
governance:

* a distinct protocol id, protocol version and manifest schema;
* the final-test key is reserved in the global hash-chained ledger
  (``research/manifests/final_test_ledger.json``) before any validation or
  final-test scoring starts;
* the manifest is frozen before scoring, its canonical digest is pinned in the
  reservation, and completion is refused for any other experiment id/output
  path or a changed manifest;
* validation-only runs never touch the ledger;
* artifacts live under ``research/experiments/<experiment-id>/`` as
  ``validation.json`` or ``final.json`` with a ``final_test_lock`` receipt, so
  ``research/benchmarks/verify_artifacts.py`` audits v2 together with the
  frozen v1 evidence;
* historical v1 manifest and artifact hashes are recorded in the v2 manifest.

Results are SYNTHETIC and are not evidence of customer or production quality.

Usage:
    uv run --frozen python benchmarks/run_canonical_eval_v2.py \
        --experiment-id canonical-eval-v2-validation-20261225
    uv run --frozen python benchmarks/run_canonical_eval_v2.py \
        --experiment-id canonical-eval-v2-final-20261225 --evaluate-final-test
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RESEARCH_BENCH = ROOT / "research" / "benchmarks"
for extra_path in (SRC, RESEARCH_BENCH):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from csbench.experiment import reserve_final_test, write_experiment_artifact  # noqa: E402
from csbench.lock import (  # noqa: E402
    EvaluationKey,
    FinalTestAlreadyConsumedError,
    FinalTestRegistry,
    ManifestMismatchError,
    canonical_sha256,
    create_manifest,
)

PROTOCOL_ID = "causalstream-canonical-temporal-eval-v2"
PROTOCOL_VERSION = "2"
SCHEMA_VERSION = 2
BENCHMARK_FAMILY = "canonical_temporal_recommendation_synthetic"
DATASET_ID = "synthetic-canonical-recommendation"
DATASET_VERSION = "v1"
PREPROCESSING_VERSION = "global-temporal-split-v1"
DATASET_GENERATOR = "benchmarks/run_recommendation_bench.py::_synthetic_dataset"
EXPERIMENT_ID_RE = re.compile(r"^canonical-eval-v2-[a-z0-9][a-z0-9-]{0,79}$")
SUPERSEDED_PROTOCOL_ID = "causalstream-canonical-temporal-eval-v1"
HISTORICAL_MANIFEST_PATH = "benchmarks/results/canonical_eval_manifest.json"
HISTORICAL_FINAL_PATH = "benchmarks/results/canonical_eval_2026-12-24.json"

CODE_PATHS = (
    "benchmarks/run_canonical_eval_v2.py",
    "benchmarks/run_canonical_eval.py",
    "benchmarks/run_recommendation_bench.py",
    "benchmarks/run_recsys_public_eval.py",
    "src/causal_stream/recommendation.py",
    "src/causal_stream/retrieval.py",
    "src/causal_stream/neural_ranker.py",
    "research/benchmarks/csbench/lock.py",
    "research/benchmarks/csbench/experiment.py",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _v1() -> Any:
    path = ROOT / "benchmarks" / "run_canonical_eval.py"
    spec = importlib.util.spec_from_file_location("canonical_eval_v1", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load benchmarks/run_canonical_eval.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["canonical_eval_v1"] = module
    spec.loader.exec_module(module)
    return module


def _historical_reference() -> dict[str, Any]:
    manifest_path = ROOT / HISTORICAL_MANIFEST_PATH
    final_path = ROOT / HISTORICAL_FINAL_PATH
    if not manifest_path.exists() or not final_path.exists():
        raise RuntimeError("historical v1 canonical manifest and final artifact must exist")
    historical_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "protocol": SUPERSEDED_PROTOCOL_ID,
        "manifest_path": HISTORICAL_MANIFEST_PATH,
        "manifest_file_sha256": _file_sha256(manifest_path),
        "manifest_sha256": canonical_sha256(historical_manifest),
        "final_artifact_path": HISTORICAL_FINAL_PATH,
        "final_artifact_sha256": _file_sha256(final_path),
    }


def _protocol_config(
    *,
    seeds: Sequence[int],
    models: Sequence[str],
    users: int,
    items: int,
    dim: int,
    k: int,
    retrieval_k: int,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    config = dict(
        _v1()._protocol_config(
            seeds=seeds,
            models=models,
            users=users,
            items=items,
            dim=dim,
            k=k,
            retrieval_k=retrieval_k,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    )
    config["protocol"] = PROTOCOL_ID
    config["protocol_version"] = PROTOCOL_VERSION
    config["dataset_id"] = DATASET_ID
    config["dataset_version"] = DATASET_VERSION
    config["preprocessing_version"] = PREPROCESSING_VERSION
    config["final_test_policy"] = (
        "validation-only by default; --evaluate-final-test reserves the key in the global "
        "final-test ledger before scoring, freezes and pins the manifest, and finalizes the "
        "artifact receipt; reuse across output paths or experiment ids is refused"
    )
    return config


def _combined_digests(
    bundles: Sequence[Any],
) -> tuple[str, str, list[dict[str, Any]]]:
    entries = [dict(bundle.manifest_entry) for bundle in bundles]
    dataset_digest = canonical_sha256(
        {
            "dataset_id": DATASET_ID,
            "dataset_version": DATASET_VERSION,
            "generator": DATASET_GENERATOR,
            "seeds": [
                {"seed": entry["seed"], "dataset_sha256": entry["dataset_sha256"]}
                for entry in entries
            ],
        }
    )
    split_digest = canonical_sha256(
        {
            "preprocessing_version": PREPROCESSING_VERSION,
            "seeds": [
                {"seed": entry["seed"], "split_sha256": entry["split_sha256"]} for entry in entries
            ],
        }
    )
    return dataset_digest, split_digest, entries


def _manifest_payload(
    *,
    experiment_id: str,
    protocol_config: dict[str, Any],
    dataset_digest: str,
    split_digest: str,
    seed_entries: Sequence[dict[str, Any]],
    seed_list: Sequence[int],
    historical: dict[str, Any],
) -> dict[str, Any]:
    return create_manifest(
        experiment_id=experiment_id,
        dataset={
            "id": DATASET_ID,
            "version": DATASET_VERSION,
            "sha256": dataset_digest,
            "generator": DATASET_GENERATOR,
            "preprocessing_version": PREPROCESSING_VERSION,
            "synthetic": True,
            "raw_data_committed": False,
            "seed_manifests": list(seed_entries),
        },
        protocol={
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "schema_version": SCHEMA_VERSION,
            "family": BENCHMARK_FAMILY,
            "supersedes": SUPERSEDED_PROTOCOL_ID,
            "historical_v1": historical,
            "final_test_guard": (
                "research/manifests/final_test_ledger.json via FinalTestRegistry reserve/finalize"
            ),
        },
        split={
            "sha256": split_digest,
            "preprocessing_version": PREPROCESSING_VERSION,
            "type": "global temporal train/validation/test with fixed cutoffs per seed",
        },
        config=protocol_config,
        seeds=seed_list,
        root=ROOT,
        code_paths=CODE_PATHS,
        commands={
            "validation": (
                "uv run --frozen python benchmarks/run_canonical_eval_v2.py "
                f"--experiment-id {experiment_id}"
            ),
            "final_test": (
                "uv run --frozen python benchmarks/run_canonical_eval_v2.py "
                f"--experiment-id {experiment_id} --evaluate-final-test"
            ),
        },
        notes=[
            "Protocol v2 reuses the frozen v1 synthetic generator, split and scoring functions.",
            "Historical v1 manifest and final artifact stay separate and are verified independently.",
            "Final-test keys are reserved before any model fitting or scoring when "
            "--evaluate-final-test is used.",
        ],
    )


def _load_or_create_manifest(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return manifest
    existing = json.loads(path.read_text(encoding="utf-8"))
    stable_keys = (
        "manifest_version",
        "experiment_id",
        "dataset",
        "protocol",
        "split",
        "config",
        "seeds",
        "code_sha256",
    )
    if any(existing.get(key) != manifest.get(key) for key in stable_keys):
        raise ManifestMismatchError(
            f"existing manifest {path} differs in dataset/protocol/split/config/code; "
            "use a new protocol version, dataset version, split or experiment id"
        )
    return existing


def _validate_experiment_id(experiment_id: str) -> None:
    if not EXPERIMENT_ID_RE.fullmatch(experiment_id):
        raise ValueError(
            "experiment_id must match canonical-eval-v2-[a-z0-9][a-z0-9-]* "
            "(canonical v2 namespace only)"
        )


def _ledger_path_for(artifact_root: Path, ledger_path: Path | None) -> Path:
    return (
        Path(ledger_path)
        if ledger_path is not None
        else artifact_root / "research" / "manifests" / "final_test_ledger.json"
    )


def _preflight_final_key(
    *,
    ledger_path: Path,
    key: EvaluationKey,
    experiment_id: str,
    expected_output_path: str,
) -> None:
    registry = FinalTestRegistry(ledger_path)
    existing = registry.lookup(key)
    if existing is None:
        return
    if existing.get("event") == "reserved":
        if (
            existing.get("experiment_id") == experiment_id
            and existing.get("output_path") == expected_output_path
        ):
            return
        raise FinalTestAlreadyConsumedError(
            "final-test key already reserved at "
            f"{existing.get('reserved_at')} by {existing.get('experiment_id')} "
            f"(output {existing.get('output_path')}); a new final test requires "
            "a new protocol version, dataset version or split"
        )
    raise FinalTestAlreadyConsumedError(
        "final-test key already consumed at "
        f"{existing.get('consumed_at', existing.get('reserved_at'))} by "
        f"{existing.get('experiment_id')} (output {existing.get('output_path')}); "
        "a new final test requires a new protocol version, dataset version or split"
    )


def run_protocol(
    *,
    seeds: Sequence[int] | None = None,
    models: Sequence[str] | None = None,
    users: int | None = None,
    items: int | None = None,
    dim: int | None = None,
    k: int | None = None,
    retrieval_k: int | None = None,
    bootstrap_resamples: int | None = None,
    bootstrap_seed: int | None = None,
    evaluate_final_test: bool = False,
    experiment_id: str | None = None,
    artifact_root: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run validation, and optionally the locked final test, with the global ledger."""
    v1 = _v1()
    seed_list = [int(seed) for seed in (seeds if seeds is not None else v1.DEFAULT_SEEDS)]
    model_list = [str(model) for model in (models if models is not None else v1.DEFAULT_MODELS)]
    user_count = int(users if users is not None else v1.DEFAULT_USERS)
    item_count = int(items if items is not None else v1.DEFAULT_ITEMS)
    dim_value = int(dim if dim is not None else v1.DEFAULT_DIM)
    k_value = int(k if k is not None else v1.DEFAULT_K)
    retrieval_k_value = int(retrieval_k if retrieval_k is not None else v1.DEFAULT_RETRIEVAL_K)
    resamples = int(
        bootstrap_resamples if bootstrap_resamples is not None else v1.DEFAULT_BOOTSTRAP_RESAMPLES
    )
    bootstrap_seed_value = int(
        bootstrap_seed if bootstrap_seed is not None else v1.DEFAULT_BOOTSTRAP_SEED
    )
    if k_value < 1:
        raise ValueError("k must be a positive integer")
    if retrieval_k_value < k_value:
        raise ValueError("retrieval_k must be >= k")
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be non-empty and unique")
    if not model_list:
        raise ValueError("models must be non-empty")
    unknown = [name for name in model_list if name not in v1.DEFAULT_MODELS]
    if unknown:
        raise ValueError(f"unknown models: {unknown}")
    if resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    root = Path(artifact_root) if artifact_root is not None else ROOT
    ledger_file = _ledger_path_for(root, ledger_path)
    if experiment_id is None:
        experiment_id = (
            "canonical-eval-v2-final" if evaluate_final_test else "canonical-eval-v2-validation"
        )
    _validate_experiment_id(experiment_id)
    if evaluate_final_test:
        repo_root = ROOT.resolve()
        resolved_root = root.resolve()
        if resolved_root == repo_root or repo_root in resolved_root.parents:
            canonical_ledger = repo_root / "research" / "manifests" / "final_test_ledger.json"
            if ledger_file.resolve() != canonical_ledger.resolve():
                raise ValueError(
                    "final-test ledger overrides are not allowed for repository artifact roots"
                )

    protocol_config = _protocol_config(
        seeds=seed_list,
        models=model_list,
        users=user_count,
        items=item_count,
        dim=dim_value,
        k=k_value,
        retrieval_k=retrieval_k_value,
        bootstrap_resamples=resamples,
        bootstrap_seed=bootstrap_seed_value,
    )
    bundles = [
        v1._build_seed_bundle(
            seed=seed,
            n_users=user_count,
            n_items=item_count,
            dim=dim_value,
            k=k_value,
            retrieval_k=retrieval_k_value,
        )
        for seed in seed_list
    ]
    dataset_digest, split_digest, seed_entries = _combined_digests(bundles)
    historical = _historical_reference()
    manifest = _manifest_payload(
        experiment_id=experiment_id,
        protocol_config=protocol_config,
        dataset_digest=dataset_digest,
        split_digest=split_digest,
        seed_entries=seed_entries,
        seed_list=seed_list,
        historical=historical,
    )
    manifest = _load_or_create_manifest(
        root / "research" / "experiments" / experiment_id / "manifest.json", manifest
    )
    manifest_digest = canonical_sha256(manifest)
    key = EvaluationKey(
        dataset_id=DATASET_ID,
        dataset_sha256=dataset_digest,
        protocol_id=PROTOCOL_ID,
        split_sha256=split_digest,
        benchmark_family=BENCHMARK_FAMILY,
        protocol_version=PROTOCOL_VERSION,
        stage="final_test",
    )
    expected_output_path = f"research/experiments/{experiment_id}/final.json"
    reservation: dict[str, Any] | None = None
    if evaluate_final_test:
        _preflight_final_key(
            ledger_path=ledger_file,
            key=key,
            experiment_id=experiment_id,
            expected_output_path=expected_output_path,
        )
        reservation = reserve_final_test(
            root=root,
            experiment_id=experiment_id,
            key=key,
            ledger_path=ledger_file,
            filename="final.json",
            metadata={"protocol_version": PROTOCOL_VERSION, "schema_version": SCHEMA_VERSION},
            manifest=manifest,
        )

    params = {
        "k": k_value,
        "retrieval_k": retrieval_k_value,
        "bootstrap_resamples": resamples,
        "bootstrap_seed": bootstrap_seed_value,
    }
    validation, validation_temps = v1._evaluate_stage_across_seeds(
        bundles, "validation", model_list, params
    )
    validation["calibration_temperatures_fitted"] = {
        str(seed): temps for seed, temps in sorted(validation_temps.items())
    }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL_ID,
        "protocol_id": PROTOCOL_ID,
        "protocol_version": PROTOCOL_VERSION,
        "status": "SYNTHETIC",
        "dataset_id": DATASET_ID,
        "dataset_version": DATASET_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_sha256": dataset_digest,
        "split_sha256": split_digest,
        "benchmark_family": BENCHMARK_FAMILY,
        "created_at": v1._utc_now(),
        "git_commit": v1._git(["rev-parse", "HEAD"]),
        "git_dirty": bool(v1._git(["status", "--porcelain"])),
        "manifest_sha256": manifest_digest,
        "dataset_manifest": manifest,
        "protocol_config": protocol_config,
        "historical_reference": historical,
        "validation": validation,
        "final_test": {
            "status": "LOCKED",
            "evaluated": False,
            "note": "Final test is untouched unless --evaluate-final-test is passed.",
        },
        "final_test_evaluated": False,
        "reproduction": {
            "command": " ".join(["python", *sys.argv]),
            "script": "benchmarks/run_canonical_eval_v2.py",
        },
    }
    if evaluate_final_test:
        final_test, _ = v1._evaluate_stage_across_seeds(
            bundles,
            "final_test",
            model_list,
            params,
            calibration_temps_by_seed=validation_temps,
        )
        payload["final_test"] = final_test
        payload["final_test_evaluated"] = True
        payload["final_test_policy"] = (
            "Run once through --evaluate-final-test after protocol freeze; the key is reserved "
            "in the global final-test ledger before scoring and reused keys are refused across "
            "experiment ids and output paths."
        )
    written = write_experiment_artifact(
        root=root,
        experiment_id=experiment_id,
        manifest=manifest,
        result=v1._clean_json(payload),
        final_test=evaluate_final_test,
        key=key if evaluate_final_test else None,
        reservation=reservation,
        ledger_path=ledger_file,
        filename="final.json" if evaluate_final_test else "validation.json",
    )
    written_path = written.get("result_path")
    if not written_path:
        raise RuntimeError("artifact writer did not return result_path")
    return json.loads(Path(str(written_path)).read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the canonical v2 evaluation protocol."""
    v1 = _v1()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in v1.DEFAULT_SEEDS),
        help="comma-separated integer seeds",
    )
    parser.add_argument(
        "--models",
        default=",".join(v1.DEFAULT_MODELS),
        help="comma-separated model names",
    )
    parser.add_argument("--users", type=int, default=v1.DEFAULT_USERS)
    parser.add_argument("--items", type=int, default=v1.DEFAULT_ITEMS)
    parser.add_argument("--dim", type=int, default=v1.DEFAULT_DIM)
    parser.add_argument("--k", type=int, default=v1.DEFAULT_K)
    parser.add_argument("--retrieval-k", type=int, default=v1.DEFAULT_RETRIEVAL_K)
    parser.add_argument("--bootstrap-resamples", type=int, default=v1.DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=v1.DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--experiment-id",
        default=None,
        help=(
            "canonical v2 experiment directory name under research/experiments "
            "(must match canonical-eval-v2-*; default depends on stage)"
        ),
    )
    parser.add_argument(
        "--evaluate-final-test",
        action="store_true",
        help="reserve the final-test key before scoring; validation-only by default",
    )
    args = parser.parse_args(argv)
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    models = [part.strip() for part in args.models.split(",") if part.strip()]
    artifact = run_protocol(
        seeds=seeds,
        models=models,
        users=args.users,
        items=args.items,
        dim=args.dim,
        k=args.k,
        retrieval_k=args.retrieval_k,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        evaluate_final_test=args.evaluate_final_test,
        experiment_id=args.experiment_id,
    )
    print("=== CausalStream Canonical Evaluation v2 (SYNTHETIC) ===")
    print(
        f"experiment={artifact['experiment_id']} stage={artifact['stage']} "
        f"protocol={artifact['protocol']} version={artifact['protocol_version']}"
    )
    print(
        f"seeds={artifact['protocol_config']['seeds']} "
        f"users={artifact['protocol_config']['users']} "
        f"items={artifact['protocol_config']['items']}"
    )
    stages = ["validation"]
    if artifact["final_test_evaluated"]:
        stages.append("final_test")
    for stage_name in stages:
        stage = artifact[stage_name]
        print(f"-- {stage_name} --")
        for model_name in models:
            entry = stage["models"][model_name]
            print(
                f"{model_name}: NDCG@10={entry['ndcg_at_10']:.4f} "
                f"(std={entry['ndcg_std_across_seeds']:.4f}) "
                f"recall={entry['recall_at_10']:.4f}"
            )
    if not artifact["final_test_evaluated"]:
        print("final_test: LOCKED (pass --evaluate-final-test to reserve and score it)")
    lock = artifact.get("final_test_lock")
    if isinstance(lock, dict):
        print(
            f"final_test_lock: sequence={lock.get('sequence')} "
            f"reservation={lock.get('reservation_sequence')} key={lock.get('key')}"
        )
    print(f"artifact: research/experiments/{artifact['experiment_id']}/{artifact['stage']}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
