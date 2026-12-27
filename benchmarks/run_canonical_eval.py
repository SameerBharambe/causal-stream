"""Canonical temporal evaluation protocol for CausalStream recommendations.

This script is the single reference protocol for comparing recommendation models.
It uses the synthetic generator from run_recommendation_bench.py, but fixes the
evaluation conditions that differed between older artifacts:

* one global temporal split per seed with shared train/validation/test boundaries;
* the same candidate set for every shared-pool ranking model;
* binary relevance defined by held-out positive events inside each stage interval;
* NDCG@10 with IDCG computed from all ground-truth relevant items;
* fixed seeds, multiple seeds and paired bootstrap confidence intervals;
* a validation stage used for model comparison and a separate final-test stage
  that must be explicitly unlocked and cannot overwrite an existing result.

The final test set is not touched unless ``--evaluate-final-test`` is passed.
Results are SYNTHETIC and are not evidence of customer or production quality.

Usage:
    python benchmarks/run_canonical_eval.py
    python benchmarks/run_canonical_eval.py --evaluate-final-test \
        --json-out benchmarks/results/canonical_eval_2026-12-24.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from causal_stream.neural_ranker import (  # noqa: E402
    apply_temperature_scaling,
    fit_temperature_scaling,
)
from causal_stream.recommendation import (  # noqa: E402
    POSITIVE_EVENT_TYPES,
    HardConstraints,
    RecommendationEngine,
    _coerce_events,
    _visible_events,
    auc_score,
    average_precision_at_k,
    brier_score,
    build_experience_config,
    build_user_profile,
    expected_calibration_error,
    log_loss,
    mrr_at_k,
    ndcg_at_k_from_truth,
    precision_at_k,
    retrieval_recall_at_k,
)
from causal_stream.retrieval import TwoTowerRetriever  # noqa: E402

PROTOCOL_ID = "causalstream-canonical-temporal-eval-v1"
DEFAULT_SEEDS = (7, 13, 42, 101, 2024)
DEFAULT_MODELS = (
    "popularity",
    "cosine",
    "item_item",
    "matrix_factorization",
    "two_tower",
    "hybrid",
    "gbdt",
    "mmoe",
    "engine_rank",
    "engine_rank_relevance",
    "engine_full_pipeline",
)
SHARED_POOL_MODELS = frozenset(DEFAULT_MODELS) - {"engine_full_pipeline"}
BASELINE_MODELS = ("popularity", "cosine", "engine_rank", "engine_full_pipeline")
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20261224
DEFAULT_USERS = 60
DEFAULT_ITEMS = 120
DEFAULT_DIM = 8
DEFAULT_K = 10
DEFAULT_RETRIEVAL_K = 50


class ManifestMismatchError(RuntimeError):
    """Raised when an existing dataset manifest differs from the current one."""


def _load_script(name: str, relative_path: str) -> Any:
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _rec_bench() -> Any:
    return _load_script("canonical_rec_bench", "benchmarks/run_recommendation_bench.py")


@lru_cache(maxsize=1)
def _recsys_bench() -> Any:
    return _load_script("canonical_recsys_bench", "benchmarks/run_recsys_public_eval.py")


def _git(args: Sequence[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        return "unavailable"


def _sha256_json(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SeedBundle:
    """Validated dataset, split metadata and model-independent stage inputs for one seed."""

    seed: int
    catalog: list[dict[str, Any]]
    events: list[dict[str, Any]]
    coerced: list[Any]
    as_of_ts: float
    users: list[str]
    user_index: dict[str, int]
    item_ids: list[int]
    item_index: dict[int, int]
    engine: RecommendationEngine
    config: Any
    t_train_val: float
    t_val_test: float
    stages: dict[str, dict[str, Any]]
    manifest_entry: dict[str, Any]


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
    return {
        "protocol": PROTOCOL_ID,
        "dataset_generator": "benchmarks/run_recommendation_bench.py::_synthetic_dataset",
        "seeds": [int(seed) for seed in seeds],
        "models": list(models),
        "users": int(users),
        "items": int(items),
        "embedding_dim": int(dim),
        "categories": 6,
        "k": int(k),
        "retrieval_k": int(retrieval_k),
        "holdout_policy": (
            "global temporal split: train event_ts < T1; validation T1 <= event_ts < T2; "
            "test event_ts >= T2"
        ),
        "relevance": "binary: item in held-out positive event within stage interval",
        "candidate_policy": {
            "shared_pool": (
                "eligible catalog items after experience hard constraints, negative "
                "exclusions, and positively consumed recent_items; identical candidates "
                "and identical ordering candidate list for every shared-pool model"
            ),
            "engine_full_pipeline": "engine two-stage retrieval top-k then default rerank",
        },
        "metrics": {
            "ndcg": "NDCG@k with full ground-truth IDCG@k (ndcg_at_k_from_truth)",
            "other": "MRR@k, MAP@k with full truth, precision@k, recall@k, ROC AUC",
            "calibration": "ECE (10 equal-width bins), Brier, log loss over candidate rows",
            "bootstrap": "paired percentile bootstrap over user-seed rows",
        },
        "model_hyperparameters": {
            "popularity": "catalog popularity descending, item_id tie-break",
            "cosine": "profile embedding cosine with catalog embedding",
            "item_item": "binary item co-occurrence cosine similarity, sum over history",
            "matrix_factorization": "truncated SVD rank 8 on binary user-item history",
            "two_tower": "TwoTowerRetriever emb_dim=16 epochs=8 batch=256 neg=4 lr=0.05 logq=0.5",
            "hybrid": "min-max normalized 0.40 cosine + 0.25 item_item + 0.20 popularity + 0.15 MF",
            "gbdt": "NumPy logistic GBDT 30 trees depth 2 lr 0.1 l2 1.0, 8 features",
            "mmoe": "TwoTowerMMoERanker 3 experts, emb_dim=16, epochs=4, max_samples=4000",
            "engine_rank": "engine default objective weights with available-signal renormalization",
            "engine_rank_relevance": "engine relevance objective only (weights relevance=1)",
            "engine_full_pipeline": "RecommendationEngine.recommend with template config",
        },
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "leakage_invariant": "event_ts < stage cutoff for all history used by features and training",
        "final_test_policy": (
            "validation-only by default; --evaluate-final-test required; existing "
            "final-test output is never overwritten automatically"
        ),
    }


def _engine_config(k: int, retrieval_k: int) -> Any:
    return build_experience_config(
        "homepage_personalization",
        experience_id="canonical-homepage",
        name="Canonical homepage evaluation",
        k=k,
        top_k_retrieve=retrieval_k,
        hard_constraints=HardConstraints(max_sponsored=0),
    )


def _validate_identity(bundle_users: Sequence[str], n_users: int) -> None:
    if len(bundle_users) != n_users:
        raise ValueError(f"expected {n_users} unique users, found {len(bundle_users)}")
    if any(not user_id.strip() for user_id in bundle_users):
        raise ValueError("user identities must be non-empty")
    if len(set(bundle_users)) != n_users:
        raise ValueError("duplicate user identity")
    if set(bundle_users) != {f"u{index}" for index in range(n_users)}:
        raise ValueError("user identities do not match generated u0..u(n-1) set")


def _build_seed_bundle(
    *,
    seed: int,
    n_users: int,
    n_items: int,
    dim: int,
    k: int,
    retrieval_k: int,
) -> SeedBundle:
    """Generate one dataset, validate identities, and lock a global temporal split."""
    catalog, events, as_of_ts = _rec_bench()._synthetic_dataset(
        n_users=n_users, n_items=n_items, dim=dim, seed=seed
    )
    if not isinstance(catalog, list) or not isinstance(events, list):
        raise ValueError("synthetic generator returned unexpected container types")

    catalog_ids = [int(item["item_id"]) for item in catalog]
    if len(set(catalog_ids)) != len(catalog_ids):
        raise ValueError("duplicate catalog item_id")
    if catalog_ids != list(range(n_items)):
        raise ValueError("catalog item ids must be contiguous 0..n_items-1 for this protocol")
    event_ids = [str(event["event_id"]) for event in events]
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("duplicate event_id in generated events")
    declared_users = sorted({str(event["user_id"]) for event in events})
    _validate_identity(declared_users, n_users)
    for event in events:
        if int(event["item_id"]) not in set(catalog_ids):
            raise ValueError(f"event references unknown item_id {event['item_id']}")
        if not math.isfinite(float(event["event_ts"])):
            raise ValueError("event_ts must be finite")

    dataset_sha = _sha256_json({"catalog": catalog, "events": events, "as_of_ts": as_of_ts})
    config = _engine_config(k, retrieval_k)
    engine = RecommendationEngine(catalog, default_config=config)
    coerced = _coerce_events(events)
    visible, _ = _visible_events(coerced, as_of_ts, as_of_ts)
    if len(visible) != len(coerced) and any(
        e.available_at is not None and e.available_at > as_of_ts for e in coerced
    ):
        raise ValueError("generated event has available_at after as_of_ts")

    positive_by_user: dict[str, list[Any]] = defaultdict(list)
    for event in visible:
        if event.event_type in POSITIVE_EVENT_TYPES:
            positive_by_user[event.user_id].append(event)

    base_by_user: dict[str, float] = {}
    for user_id in declared_users:
        rows = sorted(positive_by_user[user_id], key=lambda row: (row.event_ts, row.event_id))
        if len(rows) < 5:
            raise ValueError(
                f"user {user_id} has fewer than 5 positives; cannot build global split"
            )
        base_by_user[user_id] = float(rows[0].event_ts)
    min_base = min(base_by_user.values())
    max_base = max(base_by_user.values())
    span = max_base - min_base
    if span >= 3600.0:
        raise ValueError(
            "user base timestamp span is too wide for a global hourly-band split; reduce --users"
        )

    t_train_val = min_base + 9000.0 + span / 2.0
    t_val_test = min_base + 12600.0 + span / 2.0
    if not (t_train_val < t_val_test):
        raise ValueError("invalid temporal cutoffs")

    stage_truth: dict[str, dict[str, dict[int, float]]] = {"validation": {}, "final_test": {}}
    stage_rows: dict[str, dict[str, list[list[Any]]]] = {
        "validation": {},
        "final_test": {},
    }
    split_summary: dict[str, dict[str, Any]] = {}
    for stage_name, cutoff in (("validation", t_train_val), ("final_test", t_val_test)):
        for user_id in declared_users:
            rows = sorted(positive_by_user[user_id], key=lambda row: (row.event_ts, row.event_id))
            if stage_name == "validation":
                train_rows = [row for row in rows if row.event_ts < t_train_val]
                selected = [row for row in rows if t_train_val <= row.event_ts < t_val_test]
            else:
                train_rows = [row for row in rows if row.event_ts < t_val_test]
                selected = [row for row in rows if row.event_ts >= t_val_test]
            if not train_rows or not selected:
                raise ValueError(f"empty split for user {user_id} at {stage_name}")
            if max(row.event_ts for row in train_rows) >= cutoff:
                raise ValueError("training row violates temporal cutoff")
            if min(row.event_ts for row in selected) < cutoff:
                raise ValueError("holdout row violates temporal cutoff")
            history_items = {int(row.item_id) for row in train_rows}
            truth = {int(row.item_id): 1.0 for row in selected}
            if history_items & set(truth):
                raise ValueError("holdout item repeats a consumed history item")
            stage_truth[stage_name][user_id] = truth
            stage_rows[stage_name][user_id] = [
                [str(row.event_id), int(row.item_id), float(row.event_ts)] for row in selected
            ]
        split_summary[stage_name] = {
            "cutoff": cutoff,
            "history_positive_rows": sum(
                len([row for row in positive_by_user[uid] if row.event_ts < cutoff])
                for uid in declared_users
            ),
            "holdout_positive_rows": sum(
                len(stage_truth[stage_name][uid]) for uid in declared_users
            ),
            "holdout_users": sum(1 for uid in declared_users if stage_truth[stage_name][uid]),
            "holdout_relevant_items": sum(
                len(stage_truth[stage_name][uid]) for uid in declared_users
            ),
        }

    split_manifest = {
        "cutoffs": {"train_validation": t_train_val, "validation_test": t_val_test},
        "per_user": {
            user_id: {
                "train": [
                    [str(row.event_id), int(row.item_id), float(row.event_ts)]
                    for row in sorted(
                        positive_by_user[user_id], key=lambda r: (r.event_ts, r.event_id)
                    )
                    if row.event_ts < t_train_val
                ],
                "validation": stage_rows["validation"][user_id],
                "final_test": stage_rows["final_test"][user_id],
            }
            for user_id in declared_users
        },
    }
    split_sha = _sha256_json(split_manifest)

    stages: dict[str, dict[str, Any]] = {}
    for stage_name, cutoff in (("validation", t_train_val), ("final_test", t_val_test)):
        history_events = [event for event in visible if event.event_ts < cutoff]
        history_positive: dict[str, set[int]] = {}
        for user_id in declared_users:
            history_positive[user_id] = {
                int(event.item_id)
                for event in history_events
                if event.user_id == user_id and event.event_type in POSITIVE_EVENT_TYPES
            }
        stages[stage_name] = {
            "cutoff": cutoff,
            "truth": stage_truth[stage_name],
            "history_events": history_events,
            "history_positive_items": history_positive,
        }

    manifest_entry = {
        "seed": seed,
        "dataset_sha256": dataset_sha,
        "split_sha256": split_sha,
        "as_of_ts": float(as_of_ts),
        "identity_checks": {
            "catalog_items": len(catalog),
            "catalog_ids_contiguous": True,
            "unique_event_ids": len(set(event_ids)),
            "users": len(declared_users),
            "all_event_items_in_catalog": True,
            "all_users_have_train_validation_test": True,
        },
        "splits": split_summary,
    }
    return SeedBundle(
        seed=seed,
        catalog=catalog,
        events=events,
        coerced=coerced,
        as_of_ts=float(as_of_ts),
        users=declared_users,
        user_index={user_id: index for index, user_id in enumerate(declared_users)},
        item_ids=catalog_ids,
        item_index={item_id: index for index, item_id in enumerate(catalog_ids)},
        engine=engine,
        config=config,
        t_train_val=t_train_val,
        t_val_test=t_val_test,
        stages=stages,
        manifest_entry=manifest_entry,
    )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.maximum(1e-12, np.linalg.norm(matrix, axis=1, keepdims=True))
    return matrix / norms


def _item_similarity(bundle: SeedBundle, history_positive: dict[str, set[int]]) -> np.ndarray:
    """Return item-item cosine similarity from binary history co-occurrence."""
    n_items = len(bundle.item_ids)
    cooc = np.zeros((n_items, n_items), dtype=np.float64)
    counts = np.zeros(n_items, dtype=np.float64)
    for user_id in bundle.users:
        positions = sorted(
            bundle.item_index[item_id]
            for item_id in history_positive[user_id]
            if item_id in bundle.item_index
        )
        for position in positions:
            counts[position] += 1.0
        for left in range(len(positions)):
            for right in range(left + 1, len(positions)):
                a, b = positions[left], positions[right]
                cooc[a, b] += 1.0
                cooc[b, a] += 1.0
    denominator = np.sqrt(np.outer(counts, counts))
    similarity = np.divide(cooc, denominator, out=np.zeros_like(cooc), where=denominator > 1e-12)
    np.fill_diagonal(similarity, 1.0)
    return similarity


def _fit_svd(
    bundle: SeedBundle, history_positive: dict[str, set[int]], rank: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Fit truncated SVD matrix factorization on the binary history matrix."""
    n_users = len(bundle.users)
    n_items = len(bundle.item_ids)
    matrix = np.zeros((n_users, n_items), dtype=np.float64)
    for user_id in bundle.users:
        row = bundle.user_index[user_id]
        for item_id in history_positive[user_id]:
            if item_id in bundle.item_index:
                matrix[row, bundle.item_index[item_id]] = 1.0
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    k_rank = max(1, min(rank, len(s)))
    user_factors = u[:, :k_rank] * s[:k_rank]
    item_factors = vt[:k_rank, :].T
    return user_factors, item_factors


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


class _TreeNode:
    """Node for the small NumPy logistic GBDT baseline."""

    __slots__ = ("feature", "threshold", "value", "left", "right")

    def __init__(self, value: float) -> None:
        self.feature = -1
        self.threshold = 0.0
        self.value = float(value)
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None


def _build_tree(
    features: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray,
    indices: np.ndarray,
    *,
    depth: int,
    max_depth: int,
    min_child_weight: float,
    l2: float,
    min_samples_leaf: int,
) -> _TreeNode:
    g_total = float(gradient[indices].sum())
    h_total = float(hessian[indices].sum())
    node = _TreeNode(g_total / (h_total + l2))
    if depth >= max_depth or len(indices) < 2 * min_samples_leaf:
        return node
    parent_score = g_total * g_total / (h_total + l2)
    best_gain = 1e-12
    best: tuple[int, float, np.ndarray, np.ndarray] | None = None
    for feature in range(features.shape[1]):
        column = features[indices, feature]
        thresholds = np.unique(np.quantile(column, np.linspace(0.1, 0.9, 7)))
        if len(thresholds) < 2 and np.all(column == thresholds[0]):
            continue
        for threshold in thresholds:
            left_mask = column <= threshold
            left = indices[left_mask]
            right = indices[~left_mask]
            if len(left) < min_samples_leaf or len(right) < min_samples_leaf:
                continue
            g_left = float(gradient[left].sum())
            h_left = float(hessian[left].sum())
            g_right = g_total - g_left
            h_right = h_total - h_left
            if h_left < min_child_weight or h_right < min_child_weight:
                continue
            gain = (
                g_left * g_left / (h_left + l2) + g_right * g_right / (h_right + l2) - parent_score
            )
            if gain > best_gain:
                best_gain = gain
                best = (feature, float(threshold), left, right)
    if best is None:
        return node
    feature, threshold, left, right = best
    node.feature = feature
    node.threshold = threshold
    node.left = _build_tree(
        features,
        gradient,
        hessian,
        left,
        depth=depth + 1,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        l2=l2,
        min_samples_leaf=min_samples_leaf,
    )
    node.right = _build_tree(
        features,
        gradient,
        hessian,
        right,
        depth=depth + 1,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        l2=l2,
        min_samples_leaf=min_samples_leaf,
    )
    return node


def _tree_predict(node: _TreeNode, features: np.ndarray) -> np.ndarray:
    if node.left is None or node.right is None:
        return np.full(len(features), node.value, dtype=np.float64)
    mask = features[:, node.feature] <= node.threshold
    out = np.empty(len(features), dtype=np.float64)
    if np.any(mask):
        out[mask] = _tree_predict(node.left, features[mask])
    if np.any(~mask):
        out[~mask] = _tree_predict(node.right, features[~mask])
    return out


def _fit_gbdt(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    n_estimators: int = 30,
    max_depth: int = 2,
    learning_rate: float = 0.1,
    l2: float = 1.0,
    min_child_weight: float = 1.0,
    min_samples_leaf: int = 5,
) -> dict[str, Any]:
    """Fit a small binary logistic GBDT with Newton leaf scores."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    base_rate = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    base_score = math.log(base_rate / (1.0 - base_rate))
    raw = np.full(len(y), base_score, dtype=np.float64)
    all_indices = np.arange(len(y))
    trees: list[_TreeNode] = []
    for _ in range(n_estimators):
        probs = _sigmoid(raw)
        gradient = y - probs
        hessian = np.maximum(probs * (1.0 - probs), 1e-6)
        tree = _build_tree(
            features,
            gradient,
            hessian,
            all_indices,
            depth=0,
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            l2=l2,
            min_samples_leaf=min_samples_leaf,
        )
        trees.append(tree)
        raw += learning_rate * _tree_predict(tree, features)
        raw = np.clip(raw, -20.0, 20.0)
    return {"base_score": base_score, "trees": trees, "learning_rate": learning_rate}


def _gbdt_predict(model: dict[str, Any], features: np.ndarray) -> np.ndarray:
    raw = np.full(len(features), float(model["base_score"]), dtype=np.float64)
    for tree in model["trees"]:
        raw += float(model["learning_rate"]) * _tree_predict(tree, features)
    return np.clip(raw, -20.0, 20.0)


def _item_feature_matrix(
    bundle: SeedBundle,
    profile: Any,
    user_id: str,
    items: Sequence[Any],
    *,
    item_sim: np.ndarray,
    mf_factors: tuple[np.ndarray, np.ndarray],
    history_items: set[int],
) -> np.ndarray:
    """Build the fixed 8-feature matrix for GBDT training and inference."""
    if not items:
        return np.zeros((0, 8), dtype=np.float64)
    engine = bundle.engine
    user_factors, item_factors = mf_factors
    user_row = bundle.user_index[user_id]
    history_positions = [
        bundle.item_index[item_id]
        for item_id in sorted(history_items)
        if item_id in bundle.item_index
    ]
    profile_embedding = profile.embedding
    rows: list[list[float]] = []
    for item in items:
        position = bundle.item_index[item.item_id]
        cosine = 0.0
        if profile_embedding is not None and item.embedding is not None:
            vector = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
            norm = float(np.linalg.norm(vector))
            if norm > 1e-12:
                cosine = float(vector @ profile_embedding / norm)
        affinity = float(max(0.0, engine._affinity_raw(item, profile)))
        max_popularity = float(engine._max_popularity)
        popularity = float(item.popularity / max_popularity) if max_popularity > 1e-12 else 0.0
        ctr = 0.0 if item.ctr_score is None else float(item.ctr_score)
        item_item_score = 0.0
        for history_position in history_positions:
            if history_position != position:
                item_item_score += float(item_sim[position, history_position])
        mf_score = float(user_factors[user_row] @ item_factors[position])
        rows.append(
            [
                cosine,
                affinity,
                popularity,
                float(item.quality),
                float(item.freshness),
                ctr,
                item_item_score,
                mf_score,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _prob_calibration(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    return {
        "rows": int(len(y)),
        "positives": int(np.sum(y == 1.0)),
        "ece": float(expected_calibration_error(p, y) or 0.0),
        "brier": float(brier_score(y, p) or 0.0),
        "log_loss": float(log_loss(y, p) or 0.0),
    }


def _calibration_summary(
    logits: np.ndarray, labels: np.ndarray, temperature: float | None = None
) -> dict[str, Any]:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    raw_probs = _sigmoid(z)
    summary: dict[str, Any] = {"raw": _prob_calibration(raw_probs, y)}
    if temperature is not None:
        calibrated = apply_temperature_scaling(z, float(temperature))
        summary["calibrated"] = {
            "temperature": float(temperature),
            **_prob_calibration(calibrated, y),
        }
    return summary


def _slate_metrics(slate_ids: Sequence[int], truth: dict[int, float], k: int) -> dict[str, float]:
    labels = [float(truth.get(item_id, 0.0)) for item_id in slate_ids]
    truth_values = [float(value) for value in truth.values()]
    total_rel = sum(1 for value in truth_values if value > 0.0)
    hits = sum(1 for value in labels[:k] if value > 0.0)
    return {
        "ndcg_at_10": float(ndcg_at_k_from_truth(labels, truth_values, k)),
        "mrr_at_10": float(mrr_at_k(labels, k)),
        "map_at_10": float(average_precision_at_k(labels, k, total_relevant=total_rel)),
        "precision_at_10": float(precision_at_k(labels, k)),
        "recall_at_10": float(hits / total_rel) if total_rel > 0 else 0.0,
        "hits_at_10": float(hits),
    }


def _profiles_and_candidates(
    bundle: SeedBundle, stage_data: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[Any]], dict[str, list[int]], dict[str, Any]]:
    """Build point-in-time profiles and identical shared candidate lists for all users."""
    history = stage_data["history_events"]
    cutoff = float(stage_data["cutoff"])
    truth_all = stage_data["truth"]
    constraints = bundle.config.hard_constraints
    profiles: dict[str, Any] = {}
    candidate_items: dict[str, list[Any]] = {}
    candidate_ids: dict[str, list[int]] = {}
    seen_leakage = 0
    truth_missing = 0
    consumed_violations = 0
    for user_id in bundle.users:
        profile = build_user_profile(
            history,
            user_id,
            cutoff,
            knowledge_ts=cutoff,
            catalog=bundle.engine._catalog,
            half_life_s=bundle.engine.profile_half_life_s,
        )
        truth = truth_all[user_id]
        if set(truth) & set(profile.seen_items):
            seen_leakage += 1
        consumed = set(profile.recent_items)
        if set(truth) & consumed:
            consumed_violations += 1
        excluded = set(constraints.exclude_item_ids) | set(profile.excluded_items) | consumed
        blocked = set(constraints.blocked_categories) | set(profile.excluded_categories)
        eligible = [
            item
            for item in bundle.engine._catalog_list
            if bundle.engine._passes_hard_constraints(item, constraints, excluded, blocked)
        ]
        eligible.sort(key=lambda item: item.item_id)
        profiles[user_id] = profile
        candidate_items[user_id] = eligible
        candidate_ids[user_id] = [int(item.item_id) for item in eligible]
        truth_missing += sum(1 for item_id in truth if item_id not in set(candidate_ids[user_id]))
    candidate_hash = _sha256_json(candidate_ids)
    diagnostics = {
        "shared_candidate_set_sha256": candidate_hash,
        "users": len(bundle.users),
        "avg_candidates": float(
            np.mean([len(ids) for ids in candidate_ids.values()]) if candidate_ids else 0.0
        ),
        "min_candidates": int(min((len(ids) for ids in candidate_ids.values()), default=0)),
        "max_candidates": int(max((len(ids) for ids in candidate_ids.values()), default=0)),
        "candidate_sets_identical_for_all_shared_models": True,
        "truth_items_missing_from_candidates": int(truth_missing),
        "truth_items_seen_in_history": int(seen_leakage),
        "truth_items_in_consumed_recent": int(consumed_violations),
        "temporal_leakage_violations": int(seen_leakage),
    }
    return profiles, candidate_items, candidate_ids, diagnostics


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "mean": float(np.mean(array)),
    }


def _minmax(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.astype(np.float64)
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low <= 1e-12:
        return np.zeros(len(values), dtype=np.float64)
    return (values - low) / (high - low)


def _mmoe_logits(
    model: Any,
    raw_user_feats: np.ndarray,
    raw_item_feats: np.ndarray,
    user_row: int,
    item_positions: Sequence[int],
) -> np.ndarray:
    if not item_positions:
        return np.zeros(0, dtype=np.float64)
    import torch

    user_block = np.repeat(
        raw_user_feats[user_row : user_row + 1], len(item_positions), axis=0
    ).astype(np.float32)
    item_block = raw_item_feats[np.asarray(item_positions, dtype=np.int64)].astype(np.float32)
    with torch.no_grad():
        logits, _, _ = model(torch.from_numpy(user_block), torch.from_numpy(item_block))
    return np.asarray(logits.detach().cpu().numpy(), dtype=np.float64).reshape(-1)


def _rank_candidates(candidate_ids: Sequence[int], scores: np.ndarray, k: int) -> list[int]:
    order = sorted(
        range(len(candidate_ids)),
        key=lambda index: (-float(scores[index]), int(candidate_ids[index])),
    )
    return [int(candidate_ids[index]) for index in order[:k]]


def _evaluate_seed_stage(
    bundle: SeedBundle,
    stage_name: str,
    models: Sequence[str],
    params: dict[str, int],
    calibration_temps: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, float]]:
    """Evaluate all requested models for one seed and one locked stage."""
    stage_data = bundle.stages[stage_name]
    cutoff = float(stage_data["cutoff"])
    truth_all: dict[str, dict[int, float]] = stage_data["truth"]
    history = stage_data["history_events"]
    history_positive: dict[str, set[int]] = stage_data["history_positive_items"]
    k = int(params["k"])
    retrieval_k = int(params["retrieval_k"])
    shared_models = [name for name in models if name in SHARED_POOL_MODELS]
    profiles, candidate_items, candidate_ids, consistency = _profiles_and_candidates(
        bundle, stage_data
    )

    pairs: list[tuple[int, int]] = []
    for user_id in bundle.users:
        for item_id in sorted(history_positive[user_id]):
            if item_id in bundle.item_index:
                pairs.append((bundle.user_index[user_id], bundle.item_index[item_id]))
    if not pairs:
        raise ValueError("training history contains no positive pairs")

    item_sim = _item_similarity(bundle, history_positive)
    mf_factors = _fit_svd(bundle, history_positive, rank=8)
    stage_seed = bundle.seed + (0 if stage_name == "validation" else 1000)

    retriever: Any = None
    raw_user = np.zeros((len(bundle.users), 16), dtype=np.float64)
    raw_item = np.zeros((len(bundle.item_ids), 16), dtype=np.float64)
    user_norm = np.zeros_like(raw_user)
    item_norm = np.zeros_like(raw_item)
    if "two_tower" in models or "mmoe" in models:
        retriever, _ = TwoTowerRetriever.fit(
            pairs,
            n_users=len(bundle.users),
            n_items=len(bundle.item_ids),
            emb_dim=16,
            epochs=8,
            batch_size=256,
            negatives=4,
            lr=0.05,
            logq_alpha=0.5,
            seed=stage_seed,
        )
        if retriever.raw_user_embeddings is None or retriever.raw_item_embeddings is None:
            raise RuntimeError("TwoTowerRetriever training did not produce embeddings")
        raw_user = np.asarray(retriever.raw_user_embeddings, dtype=np.float64)
        raw_item = np.asarray(retriever.raw_item_embeddings, dtype=np.float64)
        user_norm = _normalize_rows(raw_user)
        item_norm = _normalize_rows(raw_item)

    mmoe_model: Any = None
    if "mmoe" in models:
        mmoe_model = _recsys_bench()._train_mmoe(
            raw_user.astype(np.float32),
            raw_item.astype(np.float32),
            pairs,
            seed=stage_seed,
            epochs=4,
            max_samples=4000,
        )

    gbdt_model: dict[str, Any] | None = None
    if "gbdt" in models:
        catalog_items = sorted(bundle.engine._catalog_list, key=lambda item: item.item_id)
        feature_parts: list[np.ndarray] = []
        label_parts: list[np.ndarray] = []
        for user_id in bundle.users:
            features = _item_feature_matrix(
                bundle,
                profiles[user_id],
                user_id,
                catalog_items,
                item_sim=item_sim,
                mf_factors=mf_factors,
                history_items=history_positive[user_id],
            )
            labels = np.asarray(
                [
                    1.0 if item.item_id in history_positive[user_id] else 0.0
                    for item in catalog_items
                ],
                dtype=np.float64,
            )
            feature_parts.append(features)
            label_parts.append(labels)
        gbdt_model = _fit_gbdt(np.vstack(feature_parts), np.concatenate(label_parts))

    engine = bundle.engine
    config = bundle.config
    constraints = config.hard_constraints
    ordered_catalog = sorted(engine._catalog_list, key=lambda item: (item.popularity, item.item_id))
    bottom_half_ids = {item.item_id for item in ordered_catalog[: len(ordered_catalog) // 2]}
    catalog_size = len(bundle.item_ids)

    per_user_metrics: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list) for name in models
    }
    user_ndcg: dict[str, list[float]] = {name: [] for name in models}
    user_auc: dict[str, list[float]] = {name: [] for name in models}
    slate_unions: dict[str, set[int]] = {name: set() for name in models}
    long_tail_fractions: dict[str, list[float]] = {name: [] for name in models}
    latencies: list[float] = []
    retrieval_recalls: list[float] = []
    retrieval_hits: list[float] = []
    retrieval_unions: set[int] = set()
    funnel_sums: dict[str, float] = defaultdict(float)
    repetition_violations = 0
    calibration_logits: dict[str, list[float]] = {"gbdt": [], "mmoe": []}
    calibration_labels: dict[str, list[float]] = {"gbdt": [], "mmoe": []}
    catalog_ctr_probs: list[float] = []
    catalog_ctr_labels: list[float] = []

    for user_id in bundle.users:
        profile = profiles[user_id]
        items = candidate_items[user_id]
        ids = candidate_ids[user_id]
        truth = truth_all[user_id]
        history_items = history_positive[user_id]
        n_candidates = len(items)
        user_row = bundle.user_index[user_id]
        item_positions = [bundle.item_index[item_id] for item_id in ids]
        labels = np.asarray([1.0 if item_id in truth else 0.0 for item_id in ids], dtype=np.float64)

        cosine_scores = np.zeros(n_candidates, dtype=np.float64)
        if profile.embedding is not None:
            for index, item in enumerate(items):
                if item.embedding is None:
                    continue
                vector = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
                norm = float(np.linalg.norm(vector))
                if norm > 1e-12:
                    cosine_scores[index] = float(vector @ profile.embedding / norm)
        popularity_scores = np.asarray([float(item.popularity) for item in items], dtype=np.float64)
        history_positions = [
            bundle.item_index[item_id] for item_id in history_items if item_id in bundle.item_index
        ]
        item_item_scores = np.zeros(n_candidates, dtype=np.float64)
        for index, position in enumerate(item_positions):
            item_item_scores[index] = sum(
                float(item_sim[position, other]) for other in history_positions if other != position
            )
        user_factors, item_factors = mf_factors
        mf_scores = np.asarray(
            [float(user_factors[user_row] @ item_factors[position]) for position in item_positions],
            dtype=np.float64,
        )
        two_tower_scores = np.asarray(
            [float(user_norm[user_row] @ item_norm[position]) for position in item_positions],
            dtype=np.float64,
        )
        hybrid_scores = (
            0.40 * _minmax(cosine_scores)
            + 0.25 * _minmax(item_item_scores)
            + 0.20 * _minmax(popularity_scores)
            + 0.15 * _minmax(mf_scores)
        )

        gbdt_scores = np.zeros(n_candidates, dtype=np.float64)
        if gbdt_model is not None and n_candidates:
            gbdt_features = _item_feature_matrix(
                bundle,
                profile,
                user_id,
                items,
                item_sim=item_sim,
                mf_factors=mf_factors,
                history_items=history_items,
            )
            gbdt_scores = _gbdt_predict(gbdt_model, gbdt_features)
            calibration_logits["gbdt"].extend(float(value) for value in gbdt_scores)
            calibration_labels["gbdt"].extend(float(value) for value in labels)

        mmoe_scores = np.zeros(n_candidates, dtype=np.float64)
        if mmoe_model is not None and n_candidates:
            mmoe_scores = _mmoe_logits(mmoe_model, raw_user, raw_item, user_row, item_positions)
            calibration_logits["mmoe"].extend(float(value) for value in mmoe_scores)
            calibration_labels["mmoe"].extend(float(value) for value in labels)

        engine_scores = np.zeros(n_candidates, dtype=np.float64)
        engine_rel_scores = np.zeros(n_candidates, dtype=np.float64)
        if n_candidates:
            affinity_max = max(max(0.0, engine._affinity_raw(item, profile)) for item in items)
            default_weights = engine._available_objective_weights(
                dict(config.objective.normalized()), items
            )
            rel_weights = engine._available_objective_weights({"relevance": 1.0}, items)
            for index, item in enumerate(items):
                engine_scores[index] = engine._score_item(
                    item, profile, default_weights, affinity_max
                )[0]
                engine_rel_scores[index] = engine._score_item(
                    item, profile, rel_weights, affinity_max
                )[0]
            for item in items:
                if item.ctr_score is not None:
                    catalog_ctr_probs.append(float(item.ctr_score))
                else:
                    catalog_ctr_probs.append(0.0)
            catalog_ctr_labels.extend(float(value) for value in labels)

        score_by_model: dict[str, np.ndarray] = {
            "popularity": popularity_scores,
            "cosine": cosine_scores,
            "item_item": item_item_scores,
            "matrix_factorization": mf_scores,
            "two_tower": two_tower_scores,
            "hybrid": hybrid_scores,
            "gbdt": gbdt_scores,
            "mmoe": mmoe_scores,
            "engine_rank": engine_scores,
            "engine_rank_relevance": engine_rel_scores,
        }
        for model_name in shared_models:
            scores = score_by_model[model_name]
            slate = _rank_candidates(ids, scores, k)
            metrics = _slate_metrics(slate, truth, k)
            for metric_name, metric_value in metrics.items():
                per_user_metrics[model_name][metric_name].append(float(metric_value))
            user_ndcg[model_name].append(float(metrics["ndcg_at_10"]))
            slate_unions[model_name].update(slate)
            long_tail_fractions[model_name].append(
                sum(1 for item_id in slate if item_id in bottom_half_ids) / float(k)
            )
            auc_value = auc_score(labels.tolist(), scores.tolist())
            if auc_value is not None:
                user_auc[model_name].append(float(auc_value))

        if "engine_full_pipeline" in models:
            started = time.perf_counter()
            result = engine.recommend(
                user_id,
                history,
                as_of_ts=cutoff,
                knowledge_ts=cutoff,
                config=config,
            )
            latencies.append((time.perf_counter() - started) * 1000.0)
            slate = [int(item.item_id) for item in result.items]
            metrics = _slate_metrics(slate, truth, k)
            for metric_name, metric_value in metrics.items():
                per_user_metrics["engine_full_pipeline"][metric_name].append(float(metric_value))
            user_ndcg["engine_full_pipeline"].append(float(metrics["ndcg_at_10"]))
            slate_unions["engine_full_pipeline"].update(slate)
            long_tail_fractions["engine_full_pipeline"].append(
                sum(1 for item_id in slate if item_id in bottom_half_ids) / float(k)
            )
            pool = [int(item_id) for item_id in result.retrieval_pool]
            retrieval_recalls.append(retrieval_recall_at_k(pool, truth.keys(), retrieval_k))
            retrieval_hits.append(
                1.0 if any(item_id in truth for item_id in pool[:retrieval_k]) else 0.0
            )
            retrieval_unions.update(pool)
            for funnel_name, funnel_value in result.funnel.items():
                funnel_sums[str(funnel_name)] += float(funnel_value)
            repetition_violations += sum(
                1 for item_id in slate if item_id in set(profile.recent_items)
            )

    seed_models: dict[str, Any] = {}
    for model_name in models:
        rows = per_user_metrics[model_name]
        ndcg_values = user_ndcg[model_name]
        auc_values = user_auc[model_name]
        seed_models[model_name] = {
            "ndcg_at_10": _mean(ndcg_values),
            "mrr_at_10": _mean(rows["mrr_at_10"]),
            "map_at_10": _mean(rows["map_at_10"]),
            "precision_at_10": _mean(rows["precision_at_10"]),
            "recall_at_10": _mean(rows["recall_at_10"]),
            "auc": float(np.mean(auc_values)) if auc_values else None,
            "catalog_coverage": float(len(slate_unions[model_name]) / catalog_size)
            if catalog_size
            else 0.0,
            "long_tail_exposure": _mean(long_tail_fractions[model_name]),
            "users_evaluated": len(ndcg_values),
        }
        if model_name in ("gbdt", "mmoe"):
            seed_models[model_name]["calibration"] = None

    calibration_data: dict[str, dict[str, np.ndarray]] = {}
    fitted_temperatures: dict[str, float] = {}
    for model_name in ("gbdt", "mmoe"):
        if model_name not in shared_models:
            continue
        logits_array = np.asarray(calibration_logits[model_name], dtype=np.float64)
        labels_array = np.asarray(calibration_labels[model_name], dtype=np.float64)
        if len(logits_array) == 0:
            continue
        calibration_data[model_name] = {
            "logits": logits_array,
            "labels": labels_array,
        }
        temperature: float | None = None
        if stage_name == "validation":
            temperature = float(fit_temperature_scaling(logits_array, labels_array))
            fitted_temperatures[model_name] = temperature
        elif calibration_temps is not None and model_name in calibration_temps:
            temperature = float(calibration_temps[model_name])
        summary = _calibration_summary(logits_array, labels_array, temperature)
        if stage_name == "validation" and temperature is not None:
            summary["temperature_fitted_for_final_test"] = temperature
        seed_models[model_name]["calibration"] = summary

    catalog_calibration = (
        _prob_calibration(
            np.asarray(catalog_ctr_probs, dtype=np.float64),
            np.asarray(catalog_ctr_labels, dtype=np.float64),
        )
        if catalog_ctr_probs
        else None
    )

    cold = engine.recommend(
        "anon-canonical",
        [],
        as_of_ts=cutoff,
        knowledge_ts=cutoff,
        config=config,
        anonymous=True,
    )
    cold_slate = [int(item.item_id) for item in cold.items]
    cold_engine_ndcg = [
        float(
            ndcg_at_k_from_truth(
                [truth_all[user_id].get(item_id, 0.0) for item_id in cold_slate],
                list(truth_all[user_id].values()),
                k,
            )
        )
        for user_id in bundle.users
    ]
    eligibility = [
        item
        for item in engine._catalog_list
        if engine._passes_hard_constraints(
            item,
            constraints,
            set(constraints.exclude_item_ids),
            set(constraints.blocked_categories),
        )
    ]
    cold_popularity_slate = [
        int(item.item_id)
        for item in sorted(eligibility, key=lambda row: (-row.popularity, row.item_id))[:k]
    ]
    cold_popularity_ndcg = [
        float(
            ndcg_at_k_from_truth(
                [truth_all[user_id].get(item_id, 0.0) for item_id in cold_popularity_slate],
                list(truth_all[user_id].values()),
                k,
            )
        )
        for user_id in bundle.users
    ]

    users_count = len(bundle.users)
    full_pipeline_diagnostics = {
        "retrieval_recall_at_k": _mean(retrieval_recalls),
        "retrieval_hit_rate_at_k": _mean(retrieval_hits),
        "candidate_coverage": float(len(retrieval_unions) / catalog_size) if catalog_size else 0.0,
        "latency_ms": _percentiles(latencies),
        "funnel_avg": {name: value / users_count for name, value in sorted(funnel_sums.items())},
        "repetition_violations": int(repetition_violations),
    }
    seed_result = {
        "seed": bundle.seed,
        "stage": stage_name,
        "cutoff": cutoff,
        "users_evaluated": users_count,
        "candidate_consistency": consistency,
        "models": seed_models,
        "engine_full_pipeline_diagnostics": full_pipeline_diagnostics,
        "cold_start": {
            "engine_full_pipeline_ndcg_at_10": _mean(cold_engine_ndcg),
            "popularity_ndcg_at_10": _mean(cold_popularity_ndcg),
            "engine_slate": cold_slate,
            "popularity_slate": cold_popularity_slate,
        },
        "calibration": {"engine_catalog_ctr": catalog_calibration},
    }
    return seed_result, user_ndcg, fitted_temperatures


def _bootstrap_ci(differences: Sequence[float], n_resamples: int, seed: int) -> dict[str, float]:
    values = np.asarray(differences, dtype=np.float64)
    if len(values) == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "rows": 0}
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_resamples, len(values)), replace=True)
    means = np.mean(samples, axis=1)
    ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    return {
        "delta": float(np.mean(values)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "rows": int(len(values)),
        "resamples": int(n_resamples),
    }


def _aggregate_calibration(
    seed_results: Sequence[dict[str, Any]], models: Sequence[str]
) -> dict[str, Any]:
    aggregated: dict[str, Any] = {}
    for model_name in ("gbdt", "mmoe"):
        if model_name not in models:
            continue
        raw_rows = [
            result["models"][model_name]["calibration"]["raw"]
            for result in seed_results
            if result["models"][model_name].get("calibration")
        ]
        if not raw_rows:
            continue
        entry: dict[str, Any] = {
            "raw": {
                key: float(np.mean([row[key] for row in raw_rows]))
                for key in ("ece", "brier", "log_loss")
            },
            "rows_total": int(sum(row["rows"] for row in raw_rows)),
            "positives_total": int(sum(row["positives"] for row in raw_rows)),
        }
        calibrated_rows = [
            result["models"][model_name]["calibration"]["calibrated"]
            for result in seed_results
            if result["models"][model_name].get("calibration")
            and "calibrated" in result["models"][model_name]["calibration"]
        ]
        if calibrated_rows:
            entry["calibrated"] = {
                key: float(np.mean([row[key] for row in calibrated_rows if key in row]))
                for key in ("ece", "brier", "log_loss")
            }
            temperatures = [
                float(row["temperature"]) for row in calibrated_rows if "temperature" in row
            ]
            entry["temperatures"] = temperatures
            if temperatures:
                entry["calibrated"]["temperature"] = float(np.mean(temperatures))
        aggregated[model_name] = entry
    ctr_rows = [
        result["calibration"]["engine_catalog_ctr"]
        for result in seed_results
        if result.get("calibration", {}).get("engine_catalog_ctr")
    ]
    if ctr_rows:
        aggregated["engine_catalog_ctr"] = {
            key: float(np.mean([row[key] for row in ctr_rows]))
            for key in ("ece", "brier", "log_loss")
        }
        aggregated["engine_catalog_ctr"]["rows_total"] = int(sum(row["rows"] for row in ctr_rows))
        aggregated["engine_catalog_ctr"]["positives_total"] = int(
            sum(row["positives"] for row in ctr_rows)
        )
    return aggregated


def _evaluate_stage_across_seeds(
    bundles: Sequence[SeedBundle],
    stage_name: str,
    models: Sequence[str],
    params: dict[str, int],
    *,
    calibration_temps_by_seed: dict[int, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[int, dict[str, float]]]:
    seed_results: list[dict[str, Any]] = []
    per_model_user_ndcg: dict[str, list[float]] = {model: [] for model in models}
    fitted_temps_by_seed: dict[int, dict[str, float]] = {}
    for bundle in bundles:
        temps = (
            calibration_temps_by_seed.get(bundle.seed)
            if calibration_temps_by_seed is not None
            else None
        )
        seed_result, user_ndcg, fitted = _evaluate_seed_stage(
            bundle, stage_name, models, params, temps
        )
        seed_results.append(seed_result)
        if fitted:
            fitted_temps_by_seed[bundle.seed] = fitted
        for model_name in models:
            per_model_user_ndcg[model_name].extend(user_ndcg[model_name])

    model_summaries: dict[str, Any] = {}
    for model_name in models:
        seed_models = [result["models"][model_name] for result in seed_results]
        ndcg_values = [float(row["ndcg_at_10"]) for row in seed_models]
        auc_values = [row["auc"] for row in seed_models if row["auc"] is not None]
        summary: dict[str, Any] = {
            "ndcg_at_10": _mean(ndcg_values),
            "ndcg_std_across_seeds": float(np.std(ndcg_values)) if ndcg_values else 0.0,
            "ndcg_min_seed": float(np.min(ndcg_values)) if ndcg_values else 0.0,
            "ndcg_max_seed": float(np.max(ndcg_values)) if ndcg_values else 0.0,
            "ndcg_by_seed": {
                str(result["seed"]): float(result["models"][model_name]["ndcg_at_10"])
                for result in seed_results
            },
            "mrr_at_10": _mean([float(row["mrr_at_10"]) for row in seed_models]),
            "map_at_10": _mean([float(row["map_at_10"]) for row in seed_models]),
            "precision_at_10": _mean([float(row["precision_at_10"]) for row in seed_models]),
            "recall_at_10": _mean([float(row["recall_at_10"]) for row in seed_models]),
            "auc": _mean([float(value) for value in auc_values]) if auc_values else None,
            "catalog_coverage": _mean([float(row["catalog_coverage"]) for row in seed_models]),
            "long_tail_exposure": _mean([float(row["long_tail_exposure"]) for row in seed_models]),
            "users_evaluated_per_seed": int(seed_results[0]["users_evaluated"]),
            "bootstrap_vs_baselines": {},
        }
        for baseline_name in BASELINE_MODELS:
            if baseline_name == model_name or baseline_name not in models:
                continue
            model_rows = per_model_user_ndcg[model_name]
            baseline_rows = per_model_user_ndcg[baseline_name]
            if len(model_rows) != len(baseline_rows):
                raise RuntimeError("paired bootstrap rows are not aligned")
            differences = [a - b for a, b in zip(model_rows, baseline_rows, strict=True)]
            summary["bootstrap_vs_baselines"][baseline_name] = _bootstrap_ci(
                differences,
                int(params["bootstrap_resamples"]),
                int(params["bootstrap_seed"]),
            )
        model_summaries[model_name] = summary

    consistency_rows = [result["candidate_consistency"] for result in seed_results]
    full_diag_rows = [result["engine_full_pipeline_diagnostics"] for result in seed_results]
    cold_rows = [result["cold_start"] for result in seed_results]
    stage_summary: dict[str, Any] = {
        "stage": stage_name,
        "status": "SYNTHETIC",
        "seeds": [bundle.seed for bundle in bundles],
        "models": model_summaries,
        "candidate_consistency": {
            "all_seeds_no_leakage": all(
                row["temporal_leakage_violations"] == 0
                and row["truth_items_missing_from_candidates"] == 0
                for row in consistency_rows
            ),
            "candidate_sets_identical_for_all_shared_models": all(
                row["candidate_sets_identical_for_all_shared_models"] for row in consistency_rows
            ),
            "truth_items_missing_total": int(
                sum(row["truth_items_missing_from_candidates"] for row in consistency_rows)
            ),
            "temporal_leakage_violations_total": int(
                sum(row["temporal_leakage_violations"] for row in consistency_rows)
            ),
            "by_seed": consistency_rows,
        },
        "engine_full_pipeline_diagnostics": {
            "retrieval_recall_at_k": _mean([row["retrieval_recall_at_k"] for row in full_diag_rows])
            if "engine_full_pipeline" in models
            else None,
            "retrieval_hit_rate_at_k": _mean(
                [row["retrieval_hit_rate_at_k"] for row in full_diag_rows]
            )
            if "engine_full_pipeline" in models
            else None,
            "candidate_coverage": _mean([row["candidate_coverage"] for row in full_diag_rows])
            if "engine_full_pipeline" in models
            else None,
            "latency_ms_mean_across_seed_percentiles": {
                key: _mean([row["latency_ms"][key] for row in full_diag_rows])
                for key in ("p50", "p95", "p99", "mean")
            }
            if "engine_full_pipeline" in models
            else None,
            "repetition_violations_total": int(
                sum(row["repetition_violations"] for row in full_diag_rows)
            ),
            "funnel_avg": {
                key: _mean([row["funnel_avg"].get(key, 0.0) for row in full_diag_rows])
                for key in sorted(full_diag_rows[0]["funnel_avg"])
            }
            if full_diag_rows
            else {},
        },
        "cold_start": {
            "engine_full_pipeline_ndcg_at_10": _mean(
                [row["engine_full_pipeline_ndcg_at_10"] for row in cold_rows]
            ),
            "popularity_ndcg_at_10": _mean([row["popularity_ndcg_at_10"] for row in cold_rows]),
        },
        "calibration": _aggregate_calibration(seed_results, models),
        "seed_results": seed_results,
    }
    return stage_summary, fitted_temps_by_seed


def _manifest_payload(
    protocol_config: dict[str, Any], bundles: Sequence[SeedBundle]
) -> dict[str, Any]:
    code_files = (
        "benchmarks/run_canonical_eval.py",
        "benchmarks/run_recommendation_bench.py",
        "benchmarks/run_recsys_public_eval.py",
        "src/causal_stream/recommendation.py",
        "src/causal_stream/retrieval.py",
        "src/causal_stream/neural_ranker.py",
    )
    return {
        "schema_version": 1,
        "protocol": PROTOCOL_ID,
        "status": "SYNTHETIC",
        "dataset_generator": "benchmarks/run_recommendation_bench.py::_synthetic_dataset",
        "protocol_config": protocol_config,
        "code_sha256": {name: _file_sha256(ROOT / name) for name in code_files},
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
        },
        "seeds": [bundle.manifest_entry for bundle in bundles],
        "split_protocol": {
            "type": "global temporal train/validation/test with fixed cutoffs per seed",
            "train": "event_ts < T1 (train_validation)",
            "validation": "T1 <= event_ts < T2 (validation_test)",
            "final_test": "event_ts >= T2 (validation_test)",
            "leakage_invariant": (
                "all histories, profiles, model parameters and features use event_ts < cutoff; "
                "truth uses held-out positive events at or after cutoff"
            ),
            "split_unit": "positive events (click and purchase in generator)",
        },
        "reproducibility": {
            "command_hint": "python benchmarks/run_canonical_eval.py --evaluate-final-test",
            "determinism": (
                "fixed seeds for generator, TwoTower, MMoE and bootstrap; engine request ids "
                "use uuid4 and are not used in metrics"
            ),
        },
        "limitations": [
            "Synthetic latent-category data; not real customer behavior or business lift.",
            "Global hourly-band cutoffs require every user to have at least five positives; "
            "validation has one held-out relevant item per user.",
            "Negative/skip events occur after the early temporal cutoffs and are not in training history.",
            "Shared-pool models exclude positively consumed recent_items to match repetition policy; "
            "engine_full_pipeline additionally uses two-stage retrieval so its candidate pool differs.",
            "GBDT and MMoE temperature scaling uses validation predictions; test calibration applies "
            "the validation temperature.",
            "Final-test output lock is file-based discipline (manifest hash and no-overwrite check), "
            "not an external immutable ledger.",
            "Latency is a single-process CPU VM snapshot and varies with host load.",
        ],
    }


def _write_or_verify_manifest(path: Path, manifest: dict[str, Any]) -> None:
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestMismatchError(f"existing manifest {path} is not valid JSON") from exc
        if existing != manifest:
            raise ManifestMismatchError(
                f"existing manifest {path} differs from the current dataset/split/protocol/code; "
                "refusing to overwrite. Use a new manifest path only before final-test evaluation."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return round(number, 6) if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def run_protocol(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    models: Sequence[str] = DEFAULT_MODELS,
    users: int = DEFAULT_USERS,
    items: int = DEFAULT_ITEMS,
    dim: int = DEFAULT_DIM,
    k: int = DEFAULT_K,
    retrieval_k: int = DEFAULT_RETRIEVAL_K,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    manifest_out: Path,
    json_out: Path,
    evaluate_final_test: bool = False,
) -> dict[str, Any]:
    """Run validation, and optionally the locked final test, under one manifest."""
    if isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if retrieval_k < k:
        raise ValueError("retrieval_k must be >= k")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if not models:
        raise ValueError("models must be non-empty")
    unknown = [name for name in models if name not in DEFAULT_MODELS]
    if unknown:
        raise ValueError(f"unknown models: {unknown}")
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")

    model_list = list(models)
    seed_list = [int(seed) for seed in seeds]
    protocol_config = _protocol_config(
        seeds=seed_list,
        models=model_list,
        users=users,
        items=items,
        dim=dim,
        k=k,
        retrieval_k=retrieval_k,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    bundles = [
        _build_seed_bundle(
            seed=seed,
            n_users=users,
            n_items=items,
            dim=dim,
            k=k,
            retrieval_k=retrieval_k,
        )
        for seed in seed_list
    ]
    manifest = _manifest_payload(protocol_config, bundles)
    _write_or_verify_manifest(Path(manifest_out), manifest)

    json_path = Path(json_out)
    if json_path.exists():
        try:
            existing_output = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_output = {}
        if existing_output.get("final_test_evaluated") is True:
            raise RuntimeError(
                f"{json_path} already contains a final-test evaluation; refusing to overwrite"
            )

    params = {
        "k": int(k),
        "retrieval_k": int(retrieval_k),
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(bootstrap_seed),
    }
    validation, validation_temps = _evaluate_stage_across_seeds(
        bundles, "validation", model_list, params
    )
    validation["calibration_temperatures_fitted"] = {
        str(seed): temps for seed, temps in sorted(validation_temps.items())
    }

    artifact: dict[str, Any] = {
        "schema_version": 1,
        "protocol": PROTOCOL_ID,
        "status": "SYNTHETIC",
        "created_at": _utc_now(),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "protocol_config": protocol_config,
        "manifest_sha256": _sha256_json(manifest),
        "dataset_manifest": manifest,
        "validation": validation,
        "final_test": {
            "status": "LOCKED",
            "evaluated": False,
            "note": "Final test is untouched unless --evaluate-final-test is passed.",
        },
        "final_test_evaluated": False,
        "reproduction": {
            "command": " ".join(["python", *sys.argv]),
            "script": "benchmarks/run_canonical_eval.py",
        },
    }
    if evaluate_final_test:
        final_test, _ = _evaluate_stage_across_seeds(
            bundles,
            "final_test",
            model_list,
            params,
            calibration_temps_by_seed=validation_temps,
        )
        artifact["final_test"] = final_test
        artifact["final_test_evaluated"] = True
        artifact["final_test_policy"] = (
            "Run once through --evaluate-final-test after validation and protocol freeze; "
            "validation was not tuned against this stage."
        )

    cleaned = _clean_json(artifact)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(cleaned, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return cleaned


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the canonical evaluation protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="comma-separated integer seeds",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="comma-separated model names",
    )
    parser.add_argument("--users", type=int, default=DEFAULT_USERS)
    parser.add_argument("--items", type=int, default=DEFAULT_ITEMS)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--retrieval-k", type=int, default=DEFAULT_RETRIEVAL_K)
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "canonical_eval_manifest.json",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="output JSON path; default depends on --evaluate-final-test",
    )
    parser.add_argument(
        "--evaluate-final-test",
        action="store_true",
        help="explicitly run the untouched final test after the protocol is frozen",
    )
    args = parser.parse_args(argv)
    if args.json_out is None:
        filename = (
            "canonical_eval_final.json"
            if args.evaluate_final_test
            else "canonical_eval_validation.json"
        )
        args.json_out = ROOT / "benchmarks" / "results" / filename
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
        manifest_out=args.manifest_out,
        json_out=args.json_out,
        evaluate_final_test=args.evaluate_final_test,
    )
    print("=== CausalStream Canonical Evaluation (SYNTHETIC) ===")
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
        print("final_test: LOCKED (pass --evaluate-final-test after protocol freeze)")
    print(f"artifact: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
