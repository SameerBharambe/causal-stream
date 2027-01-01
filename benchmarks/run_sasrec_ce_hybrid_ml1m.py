"""MovieLens-1M LOO ablation: Full-CE SASRec + validation-tuned EASE^R hybrid.

Uses the exact same split and seed as run_sasrec_gpu_ml1m.py and
run_published_protocol_bench.py:
  - train = evs[:-2], val = evs[-2], test = evs[-1] (users with >= 5 events)
  - Full Cross-Entropy loss over all items (RecSys 2023: Turning Dross Into Gold)
  - Hybrid blend alpha selected strictly on validation (no test peeking)
  - Strict fail-closed math.isfinite guard (no silent NaN -> rank 1)

Run on Colab/Kaggle T4 GPU:
    python benchmarks/run_sasrec_ce_hybrid_ml1m.py --epochs 60 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from torch import nn


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ml1m(
    cache_dir: Path,
    min_interactions: int = 5,
    max_users: int | None = None,
) -> tuple[list[list[int]], dict[int, int], dict[int, int], dict[int, set[int]], int, int, str]:
    zip_path = cache_dir / "ml-1m.zip"
    ratings_path = cache_dir / "ml-1m" / "ratings.dat"
    if not ratings_path.exists():
        if not zip_path.exists():
            raise FileNotFoundError(f"Place official ml-1m.zip at {zip_path}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("ml-1m/ratings.dat", cache_dir)
    sha = _sha256_file(ratings_path)

    ue: dict[int, list[tuple[int, int]]] = defaultdict(list)
    with ratings_path.open("r", encoding="latin-1") as fh:
        for line in fh:
            p = line.strip().split("::")
            if len(p) >= 4:
                ue[int(p[0])].append((int(p[3]), int(p[1])))

    users = sorted(u for u, evs in ue.items() if len(evs) >= min_interactions)
    if max_users is not None:
        users = users[:max_users]

    item_ids = sorted({iid for u in users for _, iid in ue[u]})
    i_map = {iid: idx + 1 for idx, iid in enumerate(item_ids)}
    n_items = len(i_map)

    train_seqs: list[list[int]] = []
    val_by_u: dict[int, int] = {}
    test_by_u: dict[int, int] = {}
    seen_by_u: dict[int, set[int]] = {}
    for ui, u in enumerate(users):
        mapped = [i_map[iid] for _, iid in sorted(ue[u], key=lambda x: x[0])]
        train_seqs.append(mapped[:-2])
        val_by_u[ui] = mapped[-2]
        test_by_u[ui] = mapped[-1]
        seen_by_u[ui] = set(mapped[:-1])
    return train_seqs, val_by_u, test_by_u, seen_by_u, len(users), n_items, sha


class SASRecCE(nn.Module):
    """Causal self-attention Transformer trained with Full Cross-Entropy loss."""

    def __init__(
        self,
        n_items: int,
        max_len: int = 200,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = seq.shape
        pos = torch.arange(seqlen, device=seq.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.emb_drop(self.item_emb(seq) + self.pos_emb(pos))
        cm = torch.triu(
            torch.ones(seqlen, seqlen, device=seq.device, dtype=torch.bool),
            diagonal=1,
        )
        # Avoid left-pad MultiheadAttention softmax NaNs
        h = self.encoder(x, mask=cm)
        h = h * (seq != 0).unsqueeze(-1).to(h.dtype)
        return self.final_norm(h)


def _rank_metrics(pos_score: float, neg_scores: np.ndarray, k: int = 10) -> tuple[float, float]:
    if not math.isfinite(pos_score) or not bool(np.all(np.isfinite(neg_scores))):
        raise ValueError("Non-finite (NaN/Inf) score encountered during ranking evaluation")
    rank = int(np.sum(neg_scores >= pos_score)) + 1
    if rank <= k:
        return 1.0, 1.0 / math.log2(rank + 1)
    return 0.0, 0.0


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(arr.std())
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def _fit_ease(
    train_seqs: list[list[int]], n_users: int, n_items: int, l2: float
) -> tuple[Any, Any]:
    rows, cols = [], []
    for ui, s in enumerate(train_seqs):
        for ii in set(s):
            rows.append(ui)
            cols.append(ii - 1)
    vals = np.ones(len(rows), dtype=np.float32)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
    G = (X.T @ X).toarray().astype(np.float64)
    diag = np.arange(n_items)
    G[diag, diag] += l2
    P = np.linalg.inv(G)
    B = P / (-np.diag(P))
    B[diag, diag] = 0.0
    return X, B.astype(np.float32)


def _eval_scores(
    score_fn: Any,
    target_by_u: dict[int, int],
    exclude_by_u: dict[int, set[int]],
    n_items: int,
    neg_by_u: dict[int, np.ndarray] | None,
) -> dict[str, float]:
    hr_full, ndcg_full, hr_100, ndcg_100 = [], [], [], []
    for ui, tgt in target_by_u.items():
        sc = np.asarray(score_fn(ui), dtype=np.float64)
        ps = float(sc[tgt - 1])
        mask = np.ones(n_items, dtype=bool)
        for ex in exclude_by_u[ui]:
            mask[ex - 1] = False
        mask[tgt - 1] = False
        hf, nf = _rank_metrics(ps, sc[mask], k=10)
        hr_full.append(hf)
        ndcg_full.append(nf)
        if neg_by_u is not None:
            hs, ns = _rank_metrics(ps, sc[neg_by_u[ui]], k=10)
            hr_100.append(hs)
            ndcg_100.append(ns)
    out = {
        "full_hr_10": round(float(np.mean(hr_full)), 4),
        "full_ndcg_10": round(float(np.mean(ndcg_full)), 4),
    }
    if neg_by_u is not None:
        out["s100_hr_10"] = round(float(np.mean(hr_100)), 4)
        out["s100_ndcg_10"] = round(float(np.mean(ndcg_100)), 4)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_seqs, val_by_u, test_by_u, seen_by_u, n_users, n_items, sha = _load_ml1m(
        args.cache_dir, min_interactions=5, max_users=args.max_users
    )
    print(
        f"Device={device} | users={n_users} items={n_items} epochs={args.epochs} d={args.d_model}"
    )

    # Fit EASE^R on train_seqs only
    t_ease = time.perf_counter()
    X_train, B_ease = _fit_ease(train_seqs, n_users, n_items, l2=args.ease_l2)
    print(f"EASE^R fit in {time.perf_counter() - t_ease:.2f}s")

    # Train SASRec with Full Cross-Entropy loss over all n_items
    model = SASRecCE(
        n_items=n_items,
        max_len=args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    uidx = np.arange(n_users)

    loss_curve: dict[str, float] = {}
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(uidx)
        loss_sum, steps = 0.0, 0
        for s0 in range(0, n_users, args.batch_size):
            bu = uidx[s0 : s0 + args.batch_size]
            bsz = len(bu)
            sq = np.zeros((bsz, args.max_len), dtype=np.int64)
            tg = np.zeros((bsz, args.max_len), dtype=np.int64)
            for row, ui in enumerate(bu):
                s = train_seqs[ui]
                if len(s) < 2:
                    continue
                h = s[-(args.max_len + 1) :]
                inp, tgt = h[:-1], h[1:]
                pad = args.max_len - len(inp)
                sq[row, pad:] = inp
                tg[row, pad:] = tgt
            sq_t = torch.from_numpy(sq).to(device)
            tg_t = torch.from_numpy(tg).to(device)
            hv = model.encode(sq_t)  # [B, L, d]
            # Full softmax over all items (index 1..n_items, shifted to 0..n_items-1)
            logits = hv @ model.item_emb.weight[1:].T  # [B, L, n_items]
            valid_mask = tg_t > 0
            if not bool(valid_mask.any()):
                continue
            flat_logits = logits[valid_mask]
            flat_tgt = tg_t[valid_mask] - 1
            loss = F.cross_entropy(flat_logits, flat_tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            avg = round(loss_sum / max(steps, 1), 4)
            loss_curve[f"epoch_{ep}"] = avg
            print(f"epoch {ep:3d}/{args.epochs} | ce_loss={avg:.4f}")

    # Precompute validation and test score arrays cleanly
    model.eval()
    sas_scores = np.empty((n_users, n_items), dtype=np.float32)
    with torch.no_grad():
        item_mat = model.item_emb.weight[1:]
        for ui in range(n_users):
            s = train_seqs[ui][-args.max_len :]
            sa = np.zeros((1, args.max_len), dtype=np.int64)
            sa[0, args.max_len - len(s) :] = s
            u_vec = model.encode(torch.from_numpy(sa).to(device))[0, -1]
            sas_scores[ui] = (item_mat @ u_vec).cpu().numpy()

    ease_scores = (X_train @ B_ease).astype(np.float32)

    # Select hybrid alpha strictly on validation (evs[-2]), never peeking at test
    val_excl = {ui: set(train_seqs[ui]) for ui in range(n_users)}
    best_alpha, best_val_ndcg = 1.0, -1.0
    val_grid: dict[str, float] = {}
    for alpha in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
        res_v = _eval_scores(
            lambda u, a=alpha: a * _zscore(sas_scores[u]) + (1.0 - a) * _zscore(ease_scores[u]),
            val_by_u,
            val_excl,
            n_items,
            neg_by_u=None,
        )
        val_grid[f"{alpha:.2f}"] = res_v["full_ndcg_10"]
        if res_v["full_ndcg_10"] > best_val_ndcg:
            best_val_ndcg = res_v["full_ndcg_10"]
            best_alpha = alpha
    print(f"Val-selected hybrid alpha={best_alpha:.2f} (val full NDCG@10={best_val_ndcg:.4f})")

    # Per-user Shannon entropy of SASRec-CE masked softmax (computed without test labels)
    entropies = np.empty(n_users, dtype=np.float64)
    for ui in range(n_users):
        sc = sas_scores[ui].astype(np.float64).copy()
        for ex in val_excl[ui]:
            sc[ex - 1] = -1e9
        topk = np.partition(sc, -500)[-500:]
        shifted = topk - np.max(topk)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        entropies[ui] = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    ent_z = _zscore(entropies)

    # Tune entropy-gated slope strictly on validation (evs[-2])
    best_slope, best_ent_val_ndcg = 0.0, best_val_ndcg
    ent_val_grid: dict[str, float] = {}
    for slope in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        res_ev = _eval_scores(
            lambda u, sl=slope: (
                float(np.clip(best_alpha - sl * ent_z[u], 0.5, 0.99)) * _zscore(sas_scores[u])
                + (1.0 - float(np.clip(best_alpha - sl * ent_z[u], 0.5, 0.99)))
                * _zscore(ease_scores[u])
            ),
            val_by_u,
            val_excl,
            n_items,
            neg_by_u=None,
        )
        ent_val_grid[f"{slope:.2f}"] = res_ev["full_ndcg_10"]
        if res_ev["full_ndcg_10"] > best_ent_val_ndcg:
            best_ent_val_ndcg = res_ev["full_ndcg_10"]
            best_slope = slope
    print(
        f"Val-selected entropy gate slope={best_slope:.2f} "
        f"(val full NDCG@10={best_ent_val_ndcg:.4f})"
    )

    # Identical 1+100 test negatives matching run_published_protocol_bench.py
    eval_rng = np.random.default_rng(args.seed)
    all_items = np.arange(1, n_items + 1, dtype=np.int64)
    neg_by_u: dict[int, np.ndarray] = {}
    for ui in range(n_users):
        ex = seen_by_u[ui] | {test_by_u[ui]}
        pool = all_items[~np.isin(all_items, list(ex))]
        neg_by_u[ui] = eval_rng.choice(pool, size=min(100, len(pool)), replace=False) - 1

    def _fixed_score(u: int) -> np.ndarray:
        return best_alpha * _zscore(sas_scores[u]) + (1.0 - best_alpha) * _zscore(ease_scores[u])

    def _ent_score(u: int) -> np.ndarray:
        au = float(np.clip(best_alpha - best_slope * ent_z[u], 0.5, 0.99))
        return au * _zscore(sas_scores[u]) + (1.0 - au) * _zscore(ease_scores[u])

    ease_res = _eval_scores(lambda u: ease_scores[u], test_by_u, seen_by_u, n_items, neg_by_u)
    sas_res = _eval_scores(lambda u: sas_scores[u], test_by_u, seen_by_u, n_items, neg_by_u)
    hyb_res = _eval_scores(_fixed_score, test_by_u, seen_by_u, n_items, neg_by_u)
    ent_res = _eval_scores(_ent_score, test_by_u, seen_by_u, n_items, neg_by_u)

    # Paired bootstrap on Full-Catalog NDCG@10: entropy-gated minus fixed hybrid
    diffs = np.empty(n_users, dtype=np.float64)
    for ui in range(n_users):
        tgt = test_by_u[ui]
        mask = np.ones(n_items, dtype=bool)
        for ex in seen_by_u[ui]:
            mask[ex - 1] = False
        mask[tgt - 1] = False
        sf = _fixed_score(ui)
        se = _ent_score(ui)
        _, nf = _rank_metrics(float(sf[tgt - 1]), sf[mask], k=10)
        _, ne = _rank_metrics(float(se[tgt - 1]), se[mask], k=10)
        diffs[ui] = ne - nf
    boot_rng = np.random.default_rng(args.seed + 99)
    bmeans = np.array(
        [float(diffs[boot_rng.integers(0, n_users, size=n_users)].mean()) for _ in range(1000)]
    )
    paired_delta = {
        "delta_full_ndcg_10": round(float(diffs.mean()), 5),
        "ci_low": round(float(np.quantile(bmeans, 0.025)), 5),
        "ci_high": round(float(np.quantile(bmeans, 0.975)), 5),
        "significant_95": bool(
            np.quantile(bmeans, 0.025) > 0.0 or np.quantile(bmeans, 0.975) < 0.0
        ),
    }

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "protocol": "movielens_1m_sasrec_ce_hybrid_gpu",
        "device": str(device),
        "dataset_sha256": sha,
        "users": n_users,
        "items": n_items,
        "max_len": args.max_len,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "epochs": args.epochs,
        "seed": args.seed,
        "elapsed_seconds": elapsed,
        "loss_curve": loss_curve,
        "val_alpha_grid_full_ndcg_10": val_grid,
        "selected_alpha_from_val": best_alpha,
        "entropy_val_slope_grid": ent_val_grid,
        "selected_entropy_slope_from_val": best_slope,
        "entropy_vs_fixed_paired_test": paired_delta,
        "results": {
            "ease_r": ease_res,
            "sasrec_full_ce": sas_res,
            "hybrid_val_tuned": hyb_res,
            "hybrid_entropy_gated": ent_res,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Full-CE SASRec + Val-Tuned Hybrid Results ===")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("research/cache"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/movielens1m_sasrec_ce_hybrid_gpu.json"),
    )
    parser.add_argument("--max-users", type=int, default=6040)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--ease-l2", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
