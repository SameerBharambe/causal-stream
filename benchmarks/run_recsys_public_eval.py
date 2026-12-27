"""Reproducible RecSys / Uplift / OPE benchmark with honest dataset status labels and provenance.

Usage:
    python benchmarks/run_recsys_public_eval.py
    python benchmarks/run_recsys_public_eval.py --dataset movielens_1m --max-rows 30000
    python benchmarks/run_recsys_public_eval.py --dataset criteo_uplift --max-rows 20000
    python benchmarks/run_recsys_public_eval.py --dataset obp --max-rows 10000

Synthetic data is the default and is CPU-safe for offline CI. Real datasets download only
when explicitly requested. Every run records status (MEASURED | SYNTHETIC | NOT_EXECUTED),
sample size, seed and dataset SHA/revision. Unsupported metric sections are reported as
NOT_EXECUTED instead of being filled with proxy numbers.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import random
import ssl
import subprocess
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_stream.causal_dml import (  # noqa: E402
    estimate_dml_cate,
    qini_coefficient,
    uplift_auuc,
)
from causal_stream.neural_ranker import (  # noqa: E402
    TwoTowerMMoERanker,
    apply_temperature_scaling,
    fit_temperature_scaling,
)
from causal_stream.recsys_ranker import (  # noqa: E402
    evaluate_ope,
    expected_calibration_error,
    ndcg_at_k,
)
from causal_stream.retrieval import (  # noqa: E402
    TwoTowerRetriever,
    mrr_at_k,
    recall_at_k,
)

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
CRITEO_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
OBP_URL = "https://raw.githubusercontent.com/st-tech/zr-obp/master/obd/random/all/all.csv"
USER_AGENT = "CausalStream-Benchmark/0.2"


class DatasetUnavailable(RuntimeError):
    """Raised when a requested external dataset cannot be fetched or parsed safely."""


def _verified_ssl_context() -> ssl.SSLContext:
    """Use certifi's CA bundle when available, otherwise the system trust store."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001 - optional CA bundle, never disable verification
        return ssl.create_default_context()


def _http_bytes(url: str, timeout: float = 90.0) -> bytes:
    try:
        req = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=timeout, context=_verified_ssl_context()) as resp:  # noqa: S310 - fixed https URLs
            return bytes(resp.read())
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise DatasetUnavailable(f"Download failed for {url}: {exc}") from exc


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _not_executed(reason: str) -> dict[str, Any]:
    return {"status": "NOT_EXECUTED", "reason": reason}


def _git_value(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001 - manifest is best-effort outside a git checkout
        return None


def _benchmark_manifest(
    dataset: str,
    max_rows: int,
    seed: int,
    n_bootstrap: int,
    status: str,
    split_definition: str,
    report: dict[str, Any] | None = None,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Build a machine-readable provenance manifest for an evaluation run."""
    packages: dict[str, str] = {"numpy": np.__version__}
    try:
        import torch

        packages["torch"] = str(torch.__version__)
    except Exception:  # noqa: BLE001 - torch is optional for non-neural sections
        pass
    commit = _git_value(["rev-parse", "HEAD"])
    dirty = _git_value(["status", "--porcelain"])
    command_args = argv if argv is not None else sys.argv[1:]
    command = " ".join(["benchmarks/run_recsys_public_eval.py", *command_args])
    data = report or {}
    model_version = "causalstream-0.2.0"
    sample_size = data.get("sample_size")
    dataset_sha256 = data.get("dataset_sha256")
    dataset_revision = data.get("dataset_revision")
    effective_split = (
        "not executed (status=NOT_EXECUTED)" if status == "NOT_EXECUTED" else split_definition
    )
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit or "unavailable",
        "git_dirty": bool(dirty),
        "command": command,
        "dataset": dataset,
        "status": status,
        "sample_size": sample_size,
        "sample_size_unit": data.get("sample_size_unit"),
        "dataset_sha256": dataset_sha256,
        "dataset_revision": dataset_revision,
        "dataset_source": data.get("dataset_source"),
        "max_rows": int(max_rows),
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "model_version": model_version,
        "config": {
            "max_rows": int(max_rows),
            "seed": int(seed),
            "n_bootstrap": int(n_bootstrap),
            "sample_size": sample_size,
            "model_version": model_version,
        },
        "split_definition": effective_split,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpu_count": os.cpu_count(),
        "packages": packages,
        "hardware_note": "Record the physical CPU model, memory and load on the benchmark host; only logical CPU count is detected here.",
    }


# ---------------------------------------------------------------------------
# Generic two-stage RecSys pipeline
# ---------------------------------------------------------------------------


def _train_mmoe(
    user_feats: np.ndarray,
    item_feats: np.ndarray,
    train_pairs: list[tuple[int, int]],
    *,
    seed: int,
    epochs: int,
    max_samples: int,
) -> TwoTowerMMoERanker:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_users, dim = user_feats.shape
    n_items = item_feats.shape[0]
    positive_by_user: dict[int, set[int]] = defaultdict(set)
    for u, i in train_pairs:
        positive_by_user[int(u)].add(int(i))

    pairs = list(train_pairs)
    rng.shuffle(pairs)
    n_pos = min(len(pairs), max(2, max_samples // 2))
    positives = pairs[:n_pos]
    negatives: list[tuple[int, int]] = []
    for u, _ in positives:
        for _attempt in range(12):
            neg = int(rng.integers(0, n_items))
            if neg not in positive_by_user[int(u)]:
                negatives.append((int(u), neg))
                break

    if not positives or not negatives:
        raise ValueError("Not enough interactions to train the Stage-2 MMoE ranker")
    sample_users = np.asarray([u for u, _ in positives] + [u for u, _ in negatives], dtype=np.int64)
    sample_items = np.asarray([i for _, i in positives] + [i for _, i in negatives], dtype=np.int64)
    labels = np.asarray([1.0] * len(positives) + [0.0] * len(negatives), dtype=np.float32)

    model = TwoTowerMMoERanker(feat_dim=dim, emb_dim=16, n_experts=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    n = len(labels)
    batch_size = 512
    model.train()
    for _ in range(max(1, epochs)):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size].numpy()
            ux = torch.from_numpy(user_feats[sample_users[idx]])
            ix = torch.from_numpy(item_feats[sample_items[idx]])
            y = torch.from_numpy(labels[idx])
            ctr_logits, uplift_pred, _ = model(ux, ix)
            loss = F.binary_cross_entropy_with_logits(ctr_logits, y) + 0.01 * F.mse_loss(
                uplift_pred, y
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def run_recsys_pipeline(
    train_pairs: list[tuple[int, int]],
    eval_ground_truth: dict[int, set[int]],
    *,
    n_users: int,
    n_items: int,
    seed: int = 42,
    emb_dim: int = 24,
    retriever_epochs: int = 6,
    ranker_epochs: int = 4,
    max_eval_users: int = 80,
    max_mmoe_samples: int = 8000,
) -> dict[str, dict[str, Any]]:
    """Run Stage-1 TwoTowerRetriever -> Stage-2 MMoE and return retrieval/ranking/calibration."""
    if len(train_pairs) < 20 or len(eval_ground_truth) < 4:
        raise ValueError("Dataset slice is too small for a two-stage evaluation")
    retriever, _losses = TwoTowerRetriever.fit(
        train_pairs,
        n_users=n_users,
        n_items=n_items,
        emb_dim=emb_dim,
        epochs=retriever_epochs,
        batch_size=256,
        negatives=4,
        lr=0.05,
        logq_alpha=0.5,
        seed=seed,
    )
    if retriever.raw_user_embeddings is None:
        raise RuntimeError("Retriever training did not produce user embeddings")
    user_feats = retriever.raw_user_embeddings.astype(np.float32)
    item_feats = retriever.raw_item_embeddings.astype(np.float32)

    eval_users = sorted(eval_ground_truth)[:max_eval_users]
    if len(eval_users) < 4:
        raise ValueError("Need at least four evaluation users")
    recall_50: list[float] = []
    recall_100: list[float] = []
    mrr_100: list[float] = []
    fallbacks = 0
    for uid in eval_users:
        rel = eval_ground_truth[uid]
        retrieved = retriever.retrieve_for_user(uid, k=100)
        ids = [r.item_id for r in retrieved]
        if retrieved and all(r.source == "cold_start" for r in retrieved):
            fallbacks += 1
        recall_50.append(recall_at_k(ids, rel, 50))
        recall_100.append(recall_at_k(ids, rel, 100))
        mrr_100.append(mrr_at_k(ids, rel, 100))

    model = _train_mmoe(
        user_feats,
        item_feats,
        train_pairs,
        seed=seed,
        epochs=ranker_epochs,
        max_samples=max_mmoe_samples,
    )
    import torch

    half = max(2, len(eval_users) // 2)
    calib_users = eval_users[:half]
    test_users = eval_users[half:]
    if len(test_users) < 2:
        test_users = eval_users[-2:]
        calib_users = eval_users[:-2] if len(eval_users) > 2 else eval_users

    def _candidate_logits(uid: int) -> tuple[list[int], np.ndarray]:
        candidates = [r.item_id for r in retriever.retrieve_for_user(uid, k=100)]
        ux = torch.from_numpy(np.tile(user_feats[uid], (len(candidates), 1)))
        ix = torch.from_numpy(item_feats[candidates])
        with torch.no_grad():
            logits, _, _ = model(ux, ix)
        return candidates, logits.cpu().numpy().astype(np.float64)

    calib_logits: list[float] = []
    calib_labels: list[int] = []
    for uid in calib_users:
        cands, logits = _candidate_logits(uid)
        calib_logits.extend(logits.tolist())
        calib_labels.extend(1 if c in eval_ground_truth[uid] else 0 for c in cands)
    if not calib_logits or len(set(calib_labels)) < 2:
        temperature = 1.0
    else:
        temperature = fit_temperature_scaling(calib_logits, calib_labels, max_iter=80, lr=0.05)

    test_logits: list[float] = []
    test_labels: list[int] = []
    ndcg_values: list[float] = []
    baseline_ndcg_values: list[float] = []
    for uid in test_users:
        cands, logits = _candidate_logits(uid)
        labels = [1 if c in eval_ground_truth[uid] else 0 for c in cands]
        test_logits.extend(logits.tolist())
        test_labels.extend(labels)

        probs = apply_temperature_scaling(logits, temperature)
        rerank_order = [cands[i] for i in np.argsort(-probs, kind="stable")]
        remaining = [i for i in range(n_items) if i not in set(cands)]
        full_order = rerank_order + remaining
        relevance = np.zeros(n_items, dtype=np.float64)
        for item in eval_ground_truth[uid]:
            if 0 <= int(item) < n_items:
                relevance[int(item)] = 1.0
        ndcg_values.append(ndcg_at_k(relevance[full_order].tolist(), k=10))
        baseline_order = cands + remaining
        baseline_ndcg_values.append(ndcg_at_k(relevance[baseline_order].tolist(), k=10))

    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(test_logits), -60.0, 60.0)))
    cal_probs = apply_temperature_scaling(test_logits, temperature)
    ece_before = expected_calibration_error(raw_probs.tolist(), test_labels)
    ece_after = expected_calibration_error(cal_probs.tolist(), test_labels)

    return {
        "retrieval": {
            "status": "MEASURED",
            "metric_scope": "held-out interactions per user",
            "recall_at_50": round(float(np.mean(recall_50)), 6),
            "recall_at_100": round(float(np.mean(recall_100)), 6),
            "mrr_at_100": round(float(np.mean(mrr_100)), 6),
            "users_evaluated": len(eval_users),
            "catalog_size": n_items,
            "cold_start_fallbacks": fallbacks,
        },
        "ranking": {
            "status": "MEASURED",
            "metric_scope": (
                "Stage-2 MMoE rerank of Stage-1 top-100 (all 80 items); baseline is "
                "Stage-1 retrieval order, not a cosine or popularity model; full-corpus "
                "IDCG@10; legacy key baseline_cosine_ndcg_at_10 retained for readers"
            ),
            "ndcg_at_10": round(float(np.mean(ndcg_values)), 6),
            "baseline_stage1_retrieval_ndcg_at_10": round(float(np.mean(baseline_ndcg_values)), 6),
            "baseline_cosine_ndcg_at_10": round(float(np.mean(baseline_ndcg_values)), 6),
            "users_evaluated": len(test_users),
        },
        "calibration": {
            "status": "MEASURED",
            "metric_scope": "held-out candidate relevance labels on test users",
            "ece_before": float(ece_before),
            "ece_after": float(ece_after),
            "temperature": round(float(temperature), 6),
            "samples": len(test_labels),
        },
    }


# ---------------------------------------------------------------------------
# Synthetic dataset (default, offline CI)
# ---------------------------------------------------------------------------


def _synthetic_ope_logs(
    n_logs: int, *, seed: int, n_arms: int = 12
) -> tuple[list[float], list[float], list[float], list[float], float]:
    rng = np.random.default_rng(seed + 101)
    context = rng.normal(0.0, 1.0, size=(n_logs, 4))
    arm_w = rng.normal(0.0, 0.9, size=(4, n_arms))
    arm_bias = rng.uniform(-0.8, 0.8, size=n_arms)
    logits_true = context @ arm_w + arm_bias
    true_prob = 1.0 / (1.0 + np.exp(-logits_true))
    behavior_logits = (context @ arm_w * 0.4 + arm_bias * 0.4) / 2.0
    behavior_logits -= behavior_logits.max(axis=1, keepdims=True)
    exp = np.exp(behavior_logits)
    behavior_probs = exp / exp.sum(axis=1, keepdims=True)
    behavior_probs = 0.8 * behavior_probs + 0.2 / n_arms

    actions = np.asarray(
        [rng.choice(n_arms, p=behavior_probs[i]) for i in range(n_logs)], dtype=np.int64
    )
    propensities = behavior_probs[np.arange(n_logs), actions]
    rewards = rng.binomial(1, true_prob[np.arange(n_logs), actions]).astype(float)

    # Evaluate a sharper target policy that favours arms with high true reward.
    target_logits = true_prob * 3.0
    target_logits -= target_logits.max(axis=1, keepdims=True)
    target_exp = np.exp(target_logits)
    target_probs = target_exp / target_exp.sum(axis=1, keepdims=True)
    action_match = target_probs[np.arange(n_logs), actions]

    # Reward model: per-arm empirical mean on a deterministic train half, evaluated on the rest.
    split = n_logs // 2
    arm_means = np.zeros(n_arms, dtype=np.float64)
    global_mean = float(np.mean(rewards[:split]))
    for arm in range(n_arms):
        mask = actions[:split] == arm
        arm_means[arm] = (float(np.sum(rewards[:split][mask])) + 3.0 * global_mean) / (
            float(np.sum(mask)) + 3.0
        )
    pred = arm_means[actions[split:]]
    baseline_uniform = float(np.mean(true_prob[split:]))

    return (
        rewards[split:].tolist(),
        propensities[split:].tolist(),
        pred.tolist(),
        action_match[split:].tolist(),
        baseline_uniform,
    )


def _synthetic_uplift(seed: int, n: int = 2000) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 202)
    x = rng.normal(0.0, 1.0, size=(n, 4))
    prop = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.3 * x[:, 1])))
    treatment = rng.binomial(1, prop).astype(float)
    spill = rng.uniform(0.0, 0.4, size=n)
    true_cate = 1.8 + 0.8 * x[:, 0]
    y = (
        1.2 * x[:, 0]
        - 0.7 * x[:, 1]
        + 0.4 * spill
        + true_cate * treatment
        + rng.normal(0.0, 0.35, size=n)
    )
    estimate = estimate_dml_cate(x, treatment, y, spillover_treatment=spill, seed=seed)
    return {
        "status": "SYNTHETIC",
        "n": n,
        "true_ate": 1.8,
        "ate": estimate.ate,
        "placebo_ate": estimate.placebo_ate,
        "random_common_cause_ate": estimate.random_common_cause_ate,
        "subset_ate": estimate.subset_ate,
        "refutation_passed": estimate.refutation_passed,
        "auuc": uplift_auuc(treatment, y, estimate.cate),
        "qini": qini_coefficient(treatment, y, estimate.cate),
    }


def run_synthetic(max_rows: int, seed: int, n_bootstrap: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_users = int(np.clip(max_rows // 40, 120, 500))
    n_items = int(np.clip(max_rows // 50, 80, 350))
    d_latent = 16
    user_latent = rng.normal(0.0, 1.0, size=(n_users, d_latent))
    item_latent = rng.normal(0.0, 1.0, size=(n_items, d_latent))
    user_latent /= np.linalg.norm(user_latent, axis=1, keepdims=True)
    item_latent /= np.linalg.norm(item_latent, axis=1, keepdims=True)
    popularity = 1.0 / np.arange(1, n_items + 1) ** 0.7
    rng.shuffle(popularity)
    scores = user_latent @ item_latent.T + 0.25 * np.log(popularity + 1e-3)[None, :]
    train_pairs: list[tuple[int, int]] = []
    ground_truth: dict[int, set[int]] = {}
    for u in range(n_users):
        positives = np.argsort(-scores[u])[:16].tolist()
        rng.shuffle(positives)
        n_test = max(2, min(5, len(positives) // 4))
        test_items = set(int(i) for i in positives[:n_test])
        train_items = positives[n_test:]
        ground_truth[u] = test_items
        for item in train_items:
            train_pairs.append((u, int(item)))

    recsys = run_recsys_pipeline(
        train_pairs,
        ground_truth,
        n_users=n_users,
        n_items=n_items,
        seed=seed,
        emb_dim=24,
        retriever_epochs=6,
        ranker_epochs=4,
        max_eval_users=80,
        max_mmoe_samples=8000,
    )
    rewards, props, pred, match, baseline = _synthetic_ope_logs(4000, seed=seed)
    ope = evaluate_ope(
        rewards,
        props,
        pred,
        match,
        clip_min=0.05,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    ope_section = ope.as_dict()
    ope_section["status"] = "SYNTHETIC"
    ope_section["baseline_uniform_value"] = round(baseline, 6)
    ope_section["clip_min"] = 0.05
    for section in recsys.values():
        section["status"] = "SYNTHETIC"
    config = {"n_users": n_users, "n_items": n_items, "seed": seed, "max_rows": max_rows}
    synthetic_sha = _sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    return {
        "dataset": "synthetic",
        "status": "SYNTHETIC",
        "sample_size": len(train_pairs) + sum(len(v) for v in ground_truth.values()),
        "sample_size_unit": "synthetic user-item interactions",
        "seed": seed,
        "max_rows": max_rows,
        "dataset_revision": f"synthetic-recrsys-v1:{synthetic_sha[:16]}",
        "dataset_sha256": synthetic_sha,
        "dataset_source": "deterministic generator in benchmarks/run_recsys_public_eval.py",
        "metrics": {
            "retrieval": recsys["retrieval"],
            "ranking": recsys["ranking"],
            "calibration": recsys["calibration"],
            "ope": ope_section,
            "uplift": _synthetic_uplift(seed),
        },
        "notes": [
            "All numbers in this report are computed on synthetic data (status=SYNTHETIC), not real users.",
            "OPE log half is used to fit a per-arm reward model and the held-out half for evaluation.",
        ],
    }


# ---------------------------------------------------------------------------
# MovieLens-1M
# ---------------------------------------------------------------------------


def run_movielens(max_rows: int, seed: int, n_bootstrap: int) -> dict[str, Any]:
    del n_bootstrap  # no logged propensity data in MovieLens
    blob = _http_bytes(MOVIELENS_URL)
    digest = _sha256(blob)
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
        ratings_name = next(n for n in archive.namelist() if n.endswith("ratings.dat"))
        with archive.open(ratings_name) as handle:
            lines = []
            for idx, raw_line in enumerate(handle):
                if idx >= max_rows:
                    break
                lines.append(raw_line.decode("latin-1"))
    except (zipfile.BadZipFile, KeyError, StopIteration, UnicodeDecodeError) as exc:
        raise DatasetUnavailable(f"MovieLens archive could not be parsed: {exc}") from exc
    if len(lines) < 500:
        raise DatasetUnavailable("MovieLens slice has fewer than 500 ratings")

    positives_by_user: dict[int, list[int]] = defaultdict(list)
    processed = 0
    for line in lines:
        parts = line.strip().split("::")
        if len(parts) != 4:
            continue
        processed += 1
        user_id, movie_id, rating = int(parts[0]), int(parts[1]), float(parts[2])
        if rating >= 4.0:
            positives_by_user[user_id].append(movie_id)
    users = sorted(u for u, items in positives_by_user.items() if len(set(items)) >= 5)
    if len(users) < 10:
        raise DatasetUnavailable(
            "MovieLens slice has fewer than 10 users with 5+ positive (rating>=4) interactions"
        )
    rng = np.random.default_rng(seed)
    train_pairs_orig: list[tuple[int, int]] = []
    test_by_user_orig: dict[int, set[int]] = {}
    for uid in users:
        items = sorted(set(positives_by_user[uid]))
        rng.shuffle(items)
        n_test = max(1, int(round(0.2 * len(items))))
        n_test = min(n_test, len(items) - 1)
        test_by_user_orig[uid] = set(items[:n_test])
        for item in items[n_test:]:
            train_pairs_orig.append((uid, item))

    movie_ids = sorted(
        {i for _, i in train_pairs_orig} | {i for s in test_by_user_orig.values() for i in s}
    )
    movie_map = {mid: idx for idx, mid in enumerate(movie_ids)}
    user_map = {uid: idx for idx, uid in enumerate(users)}
    train_pairs = [(user_map[u], movie_map[i]) for u, i in train_pairs_orig]
    ground_truth = {
        user_map[u]: {movie_map[i] for i in items} for u, items in test_by_user_orig.items()
    }
    eval_users = sorted(ground_truth)[: min(100, len(ground_truth))]
    eval_gt = {u: ground_truth[u] for u in eval_users}
    recsys = run_recsys_pipeline(
        train_pairs,
        eval_gt,
        n_users=len(users),
        n_items=len(movie_ids),
        seed=seed,
        emb_dim=32,
        retriever_epochs=5,
        ranker_epochs=3,
        max_eval_users=60,
        max_mmoe_samples=8000,
    )
    for section in recsys.values():
        if section.get("status") == "MEASURED":
            section["metric_scope"] = "MovieLens-1M (rating>=4 positives); " + section.get(
                "metric_scope", ""
            )
    return {
        "dataset": "movielens_1m",
        "status": "MEASURED",
        "sample_size": processed,
        "sample_size_unit": "rating rows parsed from MovieLens-1M",
        "seed": seed,
        "max_rows": max_rows,
        "dataset_revision": f"MovieLens-1M ml-1m.zip sha256:{digest}",
        "dataset_sha256": digest,
        "dataset_source": MOVIELENS_URL,
        "metrics": {
            "retrieval": recsys["retrieval"],
            "ranking": recsys["ranking"],
            "calibration": recsys["calibration"],
            "ope": _not_executed(
                "MovieLens-1M has no logged behavior propensities; OPE would require fabricated propensities"
            ),
            "uplift": _not_executed("MovieLens-1M has no treatment/outcome labels"),
        },
        "notes": [
            f"Parsed the first {max_rows} rating rows from the public MovieLens-1M archive.",
            "Per-user 80/20 held-out split; users with fewer than 5 positive ratings are excluded.",
            "The dataset is downloaded only when --dataset movielens_1m is requested.",
        ],
    }


# ---------------------------------------------------------------------------
# Criteo Uplift v2.1
# ---------------------------------------------------------------------------


def _fetch_criteo_prefix(
    max_rows: int, timeout: float = 90.0, seed: int = 42
) -> tuple[list[str], list[list[float]], str]:
    """Reservoir-sample ``max_rows`` rows across the full gzip stream, stratified 50/50 by arm.

    Criteo Uplift v2.1 is ordered with ~5.57M treated-only rows before the first control row, so a
    raw prefix has no control arm and cannot support a T-learner. This function streams the full
    archive (~311MB), keeps a deterministic reservoir per treatment arm, and returns a shuffled
    sample together with a SHA-256 digest of the sampled rows.
    """
    target_control = max_rows // 2
    target_treated = max_rows - target_control
    caps = {"c": target_control, "t": target_treated}
    seen = {"c": 0, "t": 0}
    reservoirs: dict[str, list[list[float]]] = {"c": [], "t": []}
    rng = random.Random(seed)
    try:
        req = Request(CRITEO_URL, headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=timeout, context=_verified_ssl_context()) as resp:  # noqa: S310 - fixed https URL
            gz = gzip.GzipFile(fileobj=resp)
            text = io.TextIOWrapper(gz, encoding="utf-8", newline="")
            reader = csv.reader(text)
            header = next(reader)
            for row in reader:
                if len(row) != len(header):
                    continue
                try:
                    values = [float(x) for x in row]
                except ValueError:
                    continue
                if not np.all(np.isfinite(values)):
                    continue
                arm = "t" if values[12] > 0.5 else "c"
                seen[arm] += 1
                cap = caps[arm]
                reservoir = reservoirs[arm]
                if len(reservoir) < cap:
                    reservoir.append(values)
                else:
                    replace_at = rng.randrange(seen[arm])
                    if replace_at < cap:
                        reservoir[replace_at] = values
        if len(reservoirs["t"]) < 10 or len(reservoirs["c"]) < 10:
            raise DatasetUnavailable(
                "Criteo sample lacks both treatment arms "
                f"(treated_seen={seen['t']}, control_seen={seen['c']})"
            )
        rows = reservoirs["t"] + reservoirs["c"]
        rng.shuffle(rows)
        digest = hashlib.sha256()
        for row in rows:
            digest.update((",".join(f"{v:.6g}" for v in row) + "\n").encode("ascii"))
        return header, rows, digest.hexdigest()
    except DatasetUnavailable:
        raise
    except (HTTPError, URLError, TimeoutError, OSError, EOFError, gzip.BadGzipFile) as exc:
        raise DatasetUnavailable(f"Criteo download failed: {exc}") from exc


def _fit_logistic(
    X: np.ndarray, y: np.ndarray, *, steps: int = 300, lr: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    w = np.zeros(Xs.shape[1], dtype=np.float64)
    for _ in range(steps):
        logits = np.clip(Xs @ w, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = Xs.T @ (probs - y) / len(y) + 1e-4 * w
        w -= lr * grad
    return w, mean, std


def _logistic_logits(X: np.ndarray, w: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xs = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    return np.clip(Xs @ w, -30.0, 30.0)


def _ridge_fit_predict(
    X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, l2: float = 1.0
) -> np.ndarray:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xtr = np.hstack([(X_train - mean) / std, np.ones((len(X_train), 1))])
    Xev = np.hstack([(X_eval - mean) / std, np.ones((len(X_eval), 1))])
    eye = np.eye(Xtr.shape[1]) * l2
    eye[-1, -1] = 0.0
    lhs = Xtr.T @ Xtr + eye
    rhs = Xtr.T @ y_train
    try:
        w = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        # Real prefix slices can contain collinear or constant columns; use the minimum-norm solution.
        w = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return Xev @ w


def _criteo_failed(reason: str, max_rows: int, seed: int) -> dict[str, Any]:
    return {
        "dataset": "criteo_uplift",
        "status": "NOT_EXECUTED",
        "reason": reason,
        "sample_size": 0,
        "sample_size_unit": "rows",
        "seed": seed,
        "max_rows": max_rows,
        "dataset_revision": "Criteo Uplift v2.1 (not fetched)",
        "dataset_sha256": None,
        "dataset_source": CRITEO_URL,
        "metrics": {
            "retrieval": _not_executed("dataset not available"),
            "ranking": _not_executed("dataset not available"),
            "calibration": _not_executed("dataset not available"),
            "ope": _not_executed("dataset not available"),
            "uplift": _not_executed("dataset not available"),
        },
        "notes": [reason],
    }


def run_criteo(max_rows: int, seed: int, n_bootstrap: int) -> dict[str, Any]:
    del n_bootstrap
    header, rows, prefix_hash = _fetch_criteo_prefix(max_rows, seed=seed)
    expected = [f"f{i}" for i in range(12)] + ["treatment", "conversion", "visit", "exposure"]
    if header[: len(expected)] != expected:
        raise DatasetUnavailable(
            f"Unexpected Criteo header: {header[: len(expected)]} != {expected}"
        )
    if len(rows) < 500:
        raise DatasetUnavailable("Criteo slice has fewer than 500 valid rows")
    arr = np.asarray(rows, dtype=np.float64)
    features = arr[:, :12]
    treatment = (arr[:, 12] > 0.5).astype(np.float64)
    outcome = (arr[:, 14] > 0.5).astype(np.float64)  # visit
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(arr))
    n = len(arr)
    tr_end = int(0.6 * n)
    cal_end = int(0.75 * n)
    tr_idx, cal_idx, te_idx = perm[:tr_end], perm[tr_end:cal_end], perm[cal_end:]

    # T-learner outcome model -> CATE predictions for AUUC/Qini.
    treated_mask = treatment == 1
    control_mask = treatment == 0
    mu_t = _ridge_fit_predict(
        features[tr_idx][treated_mask[tr_idx]],
        outcome[tr_idx][treated_mask[tr_idx]],
        features[te_idx],
        l2=5.0,
    )
    mu_c = _ridge_fit_predict(
        features[tr_idx][control_mask[tr_idx]],
        outcome[tr_idx][control_mask[tr_idx]],
        features[te_idx],
        l2=5.0,
    )
    cate = mu_t - mu_c
    auuc = uplift_auuc(treatment[te_idx], outcome[te_idx], cate)
    qini = qini_coefficient(treatment[te_idx], outcome[te_idx], cate)

    # Calibration of a visit-risk model (features + treatment) via Guo temperature scaling.
    X_all = np.column_stack([features, treatment])
    w, mean, std = _fit_logistic(X_all[tr_idx], outcome[tr_idx], steps=300, lr=0.5)
    cal_logits = _logistic_logits(X_all[cal_idx], w, mean, std)
    test_logits = _logistic_logits(X_all[te_idx], w, mean, std)
    temperature = fit_temperature_scaling(cal_logits, outcome[cal_idx], max_iter=80, lr=0.05)
    ece_before = expected_calibration_error(
        1.0 / (1.0 + np.exp(-test_logits)), outcome[te_idx].astype(int)
    )
    ece_after = expected_calibration_error(
        apply_temperature_scaling(test_logits, temperature), outcome[te_idx].astype(int)
    )

    return {
        "dataset": "criteo_uplift",
        "status": "MEASURED",
        "sample_size": len(rows),
        "sample_size_unit": "rows (50/50 treatment-stratified reservoir sample from the full Criteo Uplift v2.1 stream)",
        "seed": seed,
        "max_rows": max_rows,
        "dataset_revision": (
            "Criteo Uplift v2.1 (criteo/criteo-uplift@main); "
            f"stratified-sample-sha256:{prefix_hash}"
        ),
        "dataset_sha256": prefix_hash,
        "dataset_sha256_scope": (
            "normalized stratified reservoir sample (50/50 by treatment arm, full stream scanned); "
            f"sample_seed={seed}"
        ),
        "dataset_source": CRITEO_URL,
        "metrics": {
            "retrieval": _not_executed(
                "Criteo Uplift v2.1 is a user-level uplift dataset, not a user-item catalog"
            ),
            "ranking": _not_executed(
                "Criteo Uplift v2.1 has no user-item retrieval/ranking labels"
            ),
            "calibration": {
                "status": "MEASURED",
                "metric_scope": "visit-risk logistic model on held-out 25% test split",
                "ece_before": float(ece_before),
                "ece_after": float(ece_after),
                "temperature": round(float(temperature), 6),
                "samples": len(te_idx),
            },
            "ope": _not_executed("Criteo Uplift v2.1 has no logged behavior policy propensities"),
            "uplift": {
                "status": "MEASURED",
                "metric_scope": "T-learner ridge CATE on held-out 25% test split; outcome=visit",
                "n": len(te_idx),
                "auuc": auuc,
                "qini": qini,
                "treatment_rate": round(float(np.mean(treatment[te_idx])), 6),
                "outcome_rate_treated": round(
                    float(np.mean(outcome[te_idx][treated_mask[te_idx]])), 6
                ),
                "outcome_rate_control": round(
                    float(np.mean(outcome[te_idx][control_mask[te_idx]])), 6
                ),
                "estimated_ate": round(float(np.mean(cate)), 6),
            },
        },
        "notes": [
            "The full ~311MB gzip CSV is streamed once and reservoir-sampled 50/50 by treatment arm; the public file starts with ~5.57M treated-only rows before any control row.",
            "Arm-stratified sampling changes the treated share relative to the raw file; reported treatment_rate reflects the sample.",
            "Outcome is 'visit'; conversion is too sparse for a stable slice-level estimate.",
            "Retrieval/ranking/OPE sections are NOT_EXECUTED because those labels do not exist in this dataset.",
        ],
    }


# ---------------------------------------------------------------------------
# Open Bandit Dataset small sample
# ---------------------------------------------------------------------------


def _obp_failed(reason: str, max_rows: int, seed: int) -> dict[str, Any]:
    return {
        "dataset": "obp",
        "status": "NOT_EXECUTED",
        "reason": reason,
        "sample_size": 0,
        "sample_size_unit": "impressions",
        "seed": seed,
        "max_rows": max_rows,
        "dataset_revision": "Open Bandit Dataset small sample (not fetched)",
        "dataset_sha256": None,
        "dataset_source": OBP_URL,
        "metrics": {
            "retrieval": _not_executed("dataset not available"),
            "ranking": _not_executed("dataset not available"),
            "calibration": _not_executed("dataset not available"),
            "ope": _not_executed("dataset not available"),
            "uplift": _not_executed("dataset not available"),
        },
        "notes": [reason],
    }


def run_obp(max_rows: int, seed: int, n_bootstrap: int) -> dict[str, Any]:
    blob = _http_bytes(OBP_URL)
    digest = _sha256(blob)
    try:
        text = blob.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        rows = []
        for idx, row in enumerate(reader):
            if idx >= max_rows:
                break
            rows.append(row)
    except (UnicodeDecodeError, csv.Error, KeyError) as exc:
        raise DatasetUnavailable(f"Open Bandit CSV could not be parsed: {exc}") from exc
    if len(rows) < 500:
        raise DatasetUnavailable("Open Bandit slice has fewer than 500 impressions")
    required = {"item_id", "click", "propensity_score"}
    if not required.issubset(rows[0].keys()):
        raise DatasetUnavailable(
            f"Open Bandit CSV is missing columns {sorted(required - set(rows[0].keys()))}"
        )

    actions_raw: list[int] = []
    clicks: list[float] = []
    propensities: list[float] = []
    for row in rows:
        try:
            action = int(float(row["item_id"]))
            click = float(row["click"])
            ps = float(row["propensity_score"])
        except (TypeError, ValueError):
            continue
        if click not in (0.0, 1.0) or not (0.0 < ps <= 1.0):
            continue
        actions_raw.append(action)
        clicks.append(click)
        propensities.append(ps)
    if len(actions_raw) < 500:
        raise DatasetUnavailable("Open Bandit slice has fewer than 500 valid rows after filtering")

    arm_ids = sorted(set(actions_raw))
    arm_map = {a: idx for idx, a in enumerate(arm_ids)}
    actions = np.asarray([arm_map[a] for a in actions_raw], dtype=np.int64)
    rewards = np.asarray(clicks, dtype=np.float64)
    props = np.asarray(propensities, dtype=np.float64)
    n = len(actions)
    split = n // 2
    n_arms = len(arm_ids)
    arm_means = np.zeros(n_arms, dtype=np.float64)
    arm_counts = np.bincount(actions[:split], minlength=n_arms).astype(np.float64)
    arm_clicks = np.bincount(actions[:split], weights=rewards[:split], minlength=n_arms).astype(
        np.float64
    )
    global_mean = float(np.mean(rewards[:split]))
    for arm in range(n_arms):
        arm_means[arm] = (arm_clicks[arm] + 5.0 * global_mean) / (arm_counts[arm] + 5.0)
    target_logits = arm_means * 4.0
    target_logits -= target_logits.max()
    target_exp = np.exp(target_logits)
    target_probs = target_exp / target_exp.sum()
    target_probs = 0.95 * target_probs + 0.05 / n_arms

    eval_actions = actions[split:]
    action_match = target_probs[eval_actions]
    predicted = arm_means[eval_actions]
    eval_rewards = rewards[split:]
    eval_props = props[split:]
    clip_min = 0.01
    ope = evaluate_ope(
        eval_rewards.tolist(),
        eval_props.tolist(),
        predicted.tolist(),
        action_match.tolist(),
        clip_min=clip_min,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    ope_section = ope.as_dict()
    ope_section["status"] = "MEASURED"
    ope_section["clip_min"] = clip_min
    ope_section["n_actions"] = n_arms
    ope_section["behavior_policy"] = "random (small OBD sample)"
    ope_section["target_policy"] = "smoothed softmax over train-half per-arm click rates"
    ope_section["behavior_value_estimate"] = round(float(np.mean(eval_rewards)), 6)
    ope_section["behavior_value_standard_error"] = round(
        float(np.std(eval_rewards, ddof=1) / np.sqrt(len(eval_rewards))), 6
    )

    return {
        "dataset": "obp",
        "status": "MEASURED",
        "sample_size": len(eval_actions),
        "sample_size_unit": "held-out logged impressions (second half)",
        "rows_processed": n,
        "seed": seed,
        "max_rows": max_rows,
        "dataset_revision": f"Open Bandit Dataset small sample obd/random/all/all.csv sha256:{digest}",
        "dataset_sha256": digest,
        "dataset_source": OBP_URL,
        "metrics": {
            "retrieval": _not_executed(
                "Open Bandit logs contain one logged action per impression, not full user-item catalogs"
            ),
            "ranking": _not_executed("Open Bandit logs do not contain full-catalog ranking labels"),
            "calibration": _not_executed(
                "This report limits OBP to off-policy estimator comparison"
            ),
            "ope": ope_section,
            "uplift": _not_executed("Open Bandit has no treatment/control labels"),
        },
        "notes": [
            "Small 10,000-row Open Bandit sample (random policy, all campaign) fetched from the zr-obp repository.",
            "First half fits the target policy and reward model; second half evaluates OPE estimators.",
            "Propensities are clipped at clip_min=0.01; ESS is computed from the clipped behavior weights.",
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_SPLIT_DEFINITIONS = {
    "synthetic": "Per-user held-out synthetic positives for ranking; OPE fits a per-arm reward model on the first log half and evaluates on the held-out second half.",
    "movielens_1m": "Per-user 80/20 held-out ratings from the first max_rows rows parsed; users with fewer than 5 positive ratings are excluded.",
    "criteo_uplift": "Treatment-stratified reservoir sample from the full stream; 75/25 train/test split for calibration and T-learner uplift.",
    "obp": "First max_rows rows loaded; first half fits target policy/reward estimates, second half held out for OPE.",
}


def run_dataset(dataset: str, max_rows: int, seed: int, n_bootstrap: int) -> dict[str, Any]:
    if dataset == "synthetic":
        report = run_synthetic(max_rows, seed, n_bootstrap)
    elif dataset == "movielens_1m":
        report = run_movielens(max_rows, seed, n_bootstrap)
    elif dataset == "criteo_uplift":
        report = run_criteo(max_rows, seed, n_bootstrap)
    elif dataset == "obp":
        report = run_obp(max_rows, seed, n_bootstrap)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    report["manifest"] = _benchmark_manifest(
        dataset,
        max_rows,
        seed,
        n_bootstrap,
        str(report.get("status", "UNKNOWN")),
        _SPLIT_DEFINITIONS.get(dataset, "not recorded"),
        report=report,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "movielens_1m", "criteo_uplift", "obp"],
        default="synthetic",
    )
    parser.add_argument("--max-rows", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args(argv)
    command_args = list(argv) if argv is not None else sys.argv[1:]
    if args.max_rows < 500:
        parser.error("--max-rows must be >= 500")
    if args.n_bootstrap < 2:
        parser.error("--n-bootstrap must be >= 2")
    try:
        report = run_dataset(args.dataset, args.max_rows, args.seed, args.n_bootstrap)
    except DatasetUnavailable as exc:
        if args.dataset == "criteo_uplift":
            report = _criteo_failed(str(exc), args.max_rows, args.seed)
        elif args.dataset == "obp":
            report = _obp_failed(str(exc), args.max_rows, args.seed)
        else:
            report = {
                "dataset": args.dataset,
                "status": "NOT_EXECUTED",
                "reason": str(exc),
                "sample_size": 0,
                "sample_size_unit": "rows",
                "seed": args.seed,
                "max_rows": args.max_rows,
                "dataset_revision": "unavailable",
                "dataset_sha256": None,
                "dataset_source": MOVIELENS_URL if args.dataset == "movielens_1m" else "",
                "metrics": {
                    key: _not_executed(str(exc))
                    for key in ("retrieval", "ranking", "calibration", "ope", "uplift")
                },
                "notes": [str(exc)],
            }
    # Always rebuild in main so programmatic argv and failure-stage fields are recorded.
    report["manifest"] = _benchmark_manifest(
        args.dataset,
        args.max_rows,
        args.seed,
        args.n_bootstrap,
        str(report.get("status", "UNKNOWN")),
        _SPLIT_DEFINITIONS.get(args.dataset, "not recorded"),
        report=report,
        argv=command_args,
    )
    output = json.dumps(report, indent=2)
    print(output)
    if args.json_out:
        Path(args.json_out).write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
