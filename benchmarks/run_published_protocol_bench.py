"""Reproducible MovieLens-1M leave-one-out benchmark matching published protocols.

Evaluates Popularity, Cosine ItemKNN, EASE^R (Steck 2019), and Truncated-SVD
latent factors on the exact same MovieLens-1M leave-one-out split under BOTH:
  1. 1 positive + 100 uniformly sampled unseen negatives (exact SASRec, ICDM 2018 protocol:
     train = [:-2], val = [-2], test = [-1], 101 total candidates)
  2. Full-catalog ranking (modern strict protocol, Krichene & Rendle 2020)

Zero changes to live serving code or frozen experiment artifacts.
Usage:
    python benchmarks/run_published_protocol_bench.py --max-users 1000 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def _download_ml1m(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "ml-1m.zip"
    if not zip_path.exists():
        print(f"Downloading {ML1M_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(ML1M_URL, zip_path)
    ratings_path = cache_dir / "ml-1m" / "ratings.dat"
    if not ratings_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("ml-1m/ratings.dat", cache_dir)
    return ratings_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_loo_split(
    ratings_path: Path,
    *,
    min_interactions: int = 5,
    max_users: int | None = None,
) -> tuple[list[tuple[int, int]], dict[int, set[int]], dict[int, int], int, int]:
    """Return (train_pairs, seen_by_user, test_item_by_user, n_users, n_items)."""
    user_events: dict[int, list[tuple[int, int]]] = defaultdict(list)
    with ratings_path.open("r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.strip().split("::")
            if len(parts) < 4:
                continue
            uid, iid, ts = int(parts[0]), int(parts[1]), int(parts[3])
            user_events[uid].append((ts, iid))

    eligible_users = sorted(u for u, evs in user_events.items() if len(evs) >= min_interactions)
    if max_users is not None:
        eligible_users = eligible_users[:max_users]

    u_map = {u: idx for idx, u in enumerate(eligible_users)}
    item_ids: set[int] = set()
    for u in eligible_users:
        for _, iid in user_events[u]:
            item_ids.add(iid)
    i_map = {iid: idx for idx, iid in enumerate(sorted(item_ids))}

    train_pairs: list[tuple[int, int]] = []
    seen_by_user: dict[int, set[int]] = {}
    test_item_by_user: dict[int, int] = {}

    for u in eligible_users:
        ui = u_map[u]
        evs = sorted(user_events[u], key=lambda x: x[0])
        test_i = i_map[evs[-1][1]]
        test_item_by_user[ui] = test_i
        seen: set[int] = set()
        # Exact SASRec (ICDM 2018) leave-one-out split: train = [:-2], val = [-2], test = [-1]
        for _, iid in evs[:-2]:
            ii = i_map[iid]
            if ii not in seen:
                seen.add(ii)
                train_pairs.append((ui, ii))
        val_i = i_map[evs[-2][1]]
        seen_all = seen | {val_i}
        seen_by_user[ui] = seen_all

    return train_pairs, seen_by_user, test_item_by_user, len(u_map), len(i_map)


def _rank_metrics_from_scores(
    pos_score: float,
    neg_scores: np.ndarray,
    k: int = 10,
) -> tuple[float, float, float]:
    """Return (HR@k, NDCG@k, MRR@k) using strict tie-aware pessimistic rank."""
    rank = int(np.sum(neg_scores >= pos_score)) + 1
    if rank <= k:
        return 1.0, 1.0 / math.log2(rank + 1), 1.0 / rank
    return 0.0, 0.0, 0.0


def _bootstrap_mean_ci(values: np.ndarray, seed: int, n_boot: int = 1000) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = float(values[idx].mean())
    return {
        "mean": round(float(values.mean()), 4),
        "ci_low": round(float(np.quantile(means, 0.025)), 4),
        "ci_high": round(float(np.quantile(means, 0.975)), 4),
    }


def _evaluate_model(
    name: str,
    score_fn: Any,
    seen_by_user: dict[int, set[int]],
    test_item_by_user: dict[int, int],
    n_items: int,
    *,
    neg_samples_by_user: dict[int, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    hr_100, ndcg_100, mrr_100 = [], [], []
    hr_full, ndcg_full, mrr_full = [], [], []

    for ui, test_i in test_item_by_user.items():
        scores = np.asarray(score_fn(ui), dtype=np.float64)
        pos_score = float(scores[test_i])

        # 1+100 sampled negative protocol (exact SASRec, ICDM 2018: 101 candidates)
        negs = neg_samples_by_user[ui]
        h, n, m = _rank_metrics_from_scores(pos_score, scores[negs], k=10)
        hr_100.append(h)
        ndcg_100.append(n)
        mrr_100.append(m)

        # Full-catalog protocol (mask seen train items and target item)
        mask = np.ones(n_items, dtype=bool)
        for si in seen_by_user[ui]:
            mask[si] = False
        mask[test_i] = False
        h2, n2, m2 = _rank_metrics_from_scores(pos_score, scores[mask], k=10)
        hr_full.append(h2)
        ndcg_full.append(n2)
        mrr_full.append(m2)

    return {
        "model": name,
        "sampled_1_plus_100": {
            "hr_10": _bootstrap_mean_ci(np.array(hr_100), seed),
            "ndcg_10": _bootstrap_mean_ci(np.array(ndcg_100), seed + 1),
            "mrr_10": _bootstrap_mean_ci(np.array(mrr_100), seed + 2),
        },
        "full_catalog": {
            "hr_10": _bootstrap_mean_ci(np.array(hr_full), seed + 3),
            "ndcg_10": _bootstrap_mean_ci(np.array(ndcg_full), seed + 4),
            "mrr_10": _bootstrap_mean_ci(np.array(mrr_full), seed + 5),
        },
    }


def run_benchmark(
    *,
    cache_dir: Path,
    out_path: Path,
    max_users: int | None,
    seed: int,
    ease_l2: float,
    svd_dim: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ratings_path = _download_ml1m(cache_dir)
    dataset_sha = _sha256_file(ratings_path)
    train_pairs, seen_by_user, test_item_by_user, n_users, n_items = _load_loo_split(
        ratings_path, min_interactions=5, max_users=max_users
    )
    print(f"Loaded ML-1M LOO: users={n_users}, items={n_items}, train_edges={len(train_pairs)}")

    # Pre-sample identical 100 unseen negatives per user for all models (exact SASRec protocol)
    rng = np.random.default_rng(seed)
    all_items = np.arange(n_items, dtype=np.int32)
    neg_samples_by_user: dict[int, np.ndarray] = {}
    for ui, test_i in test_item_by_user.items():
        excluded = seen_by_user[ui] | {test_i}
        pool = all_items[~np.isin(all_items, list(excluded))]
        neg_samples_by_user[ui] = rng.choice(pool, size=min(100, len(pool)), replace=False)

    rows = [u for u, _ in train_pairs]
    cols = [i for _, i in train_pairs]
    vals = np.ones(len(train_pairs), dtype=np.float32)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))

    # 1. Popularity baseline
    pop_scores = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)

    # 2. Cosine ItemKNN
    item_norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    item_norms[item_norms == 0] = 1.0
    Xn = X.multiply(1.0 / item_norms).tocsr()
    S_knn = (Xn.T @ Xn).toarray().astype(np.float32)
    np.fill_diagonal(S_knn, 0.0)

    # 3. EASE^R (Steck, WWW 2019)
    G = (X.T @ X).toarray().astype(np.float64)
    diag = np.arange(n_items)
    G[diag, diag] += ease_l2
    P = np.linalg.inv(G)
    B = P / (-np.diag(P))
    B[diag, diag] = 0.0
    B_f32 = B.astype(np.float32)

    # 4. Truncated SVD latent factors
    k_dim = min(svd_dim, min(n_users, n_items) - 2)
    U, s, Vt = sparse.linalg.svds(X.astype(np.float64), k=k_dim)
    U_s = (U * s).astype(np.float32)
    Vt_f32 = Vt.astype(np.float32)

    results = [
        _evaluate_model(
            "Popularity",
            lambda _u: pop_scores,
            seen_by_user,
            test_item_by_user,
            n_items,
            neg_samples_by_user=neg_samples_by_user,
            seed=seed,
        ),
        _evaluate_model(
            "Cosine ItemKNN",
            lambda u: X[u].dot(S_knn).ravel(),
            seen_by_user,
            test_item_by_user,
            n_items,
            neg_samples_by_user=neg_samples_by_user,
            seed=seed,
        ),
        _evaluate_model(
            "EASE^R (Steck 2019)",
            lambda u: X[u].dot(B_f32).ravel(),
            seen_by_user,
            test_item_by_user,
            n_items,
            neg_samples_by_user=neg_samples_by_user,
            seed=seed,
        ),
        _evaluate_model(
            f"TruncatedSVD (d={k_dim})",
            lambda u: U_s[u] @ Vt_f32,
            seen_by_user,
            test_item_by_user,
            n_items,
            neg_samples_by_user=neg_samples_by_user,
            seed=seed,
        ),
    ]

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "protocol": "movielens_1m_leave_one_out_published_comparison",
        "dataset": "MovieLens-1M",
        "ratings_dat_sha256": dataset_sha,
        "users_evaluated": n_users,
        "items": n_items,
        "train_edges": len(train_pairs),
        "seed": seed,
        "ease_l2": ease_l2,
        "elapsed_seconds": elapsed,
        "reference_note": (
            "Matches SASRec (Kang & McAuley, ICDM 2018) leave-one-out split (train=[:-2], val=[-2], "
            "test=[-1]) with 100 random unseen negatives (101 candidates) alongside full-catalog "
            "evaluation (Krichene & Rendle 2020)."
        ),
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== MovieLens-1M LOO Results (Exact SASRec 1+100 + Full Catalog) ===")
    print(
        f"{'Model':<24} {'1+100 HR@10':>12} {'1+100 NDCG@10':>14} {'Full HR@10':>11} {'Full NDCG@10':>13}"
    )
    for r in results:
        s100 = r["sampled_1_plus_100"]
        fc = r["full_catalog"]
        print(
            f"{r['model']:<24} {s100['hr_10']['mean']:>12.4f} {s100['ndcg_10']['mean']:>14.4f}"
            f" {fc['hr_10']['mean']:>11.4f} {fc['ndcg_10']['mean']:>13.4f}"
        )
    print(f"\nSaved -> {out_path} ({elapsed}s)")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("research/cache"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/movielens1m_loo_published_protocol.json"),
    )
    parser.add_argument("--max-users", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ease-l2", type=float, default=500.0)
    parser.add_argument("--svd-dim", type=int, default=64)
    args = parser.parse_args()
    run_benchmark(
        cache_dir=args.cache_dir,
        out_path=args.out,
        max_users=args.max_users,
        seed=args.seed,
        ease_l2=args.ease_l2,
        svd_dim=args.svd_dim,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
