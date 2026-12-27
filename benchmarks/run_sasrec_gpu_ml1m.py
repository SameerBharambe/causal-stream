"""Real PyTorch GPU SASRec (Kang & McAuley, ICDM 2018) on MovieLens-1M LOO.

Uses the exact same split and candidate evaluation as
benchmarks/run_published_protocol_bench.py:
  - train = evs[:-2], val = evs[-2], test = evs[-1] (users with >= 5 events)
  - 1 + 100 uniformly sampled unseen negatives (101 total candidates)
  - Full-catalog ranking (Krichene & Rendle 2020)

Run on a free Colab/Kaggle T4 GPU:
    python benchmarks/run_sasrec_gpu_ml1m.py --epochs 40 --seed 42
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
import torch
from torch import nn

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


def _load_sequences(
    ratings_path: Path,
    min_interactions: int = 5,
    max_users: int | None = None,
) -> tuple[list[list[int]], dict[int, int], dict[int, set[int]], int, int]:
    """Return (train_seqs, test_item_by_u, seen_by_u, n_users, n_items)."""
    user_events: dict[int, list[tuple[int, int]]] = defaultdict(list)
    with ratings_path.open("r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.strip().split("::")
            if len(parts) < 4:
                continue
            uid, iid, ts = int(parts[0]), int(parts[1]), int(parts[3])
            user_events[uid].append((ts, iid))

    users = sorted(u for u, evs in user_events.items() if len(evs) >= min_interactions)
    if max_users is not None:
        users = users[:max_users]

    item_ids = sorted({iid for u in users for _, iid in user_events[u]})
    # 1-indexed item IDs; 0 is padding
    i_map = {iid: idx + 1 for idx, iid in enumerate(item_ids)}
    n_items = len(i_map)

    train_seqs: list[list[int]] = []
    test_by_u: dict[int, int] = {}
    seen_by_u: dict[int, set[int]] = {}
    for ui, u in enumerate(users):
        evs = sorted(user_events[u], key=lambda x: x[0])
        mapped = [i_map[iid] for _, iid in evs]
        train_seqs.append(mapped[:-2])
        test_by_u[ui] = mapped[-1]
        seen_by_u[ui] = set(mapped[:-1])
    return train_seqs, test_by_u, seen_by_u, len(users), n_items


class SASRec(nn.Module):
    """Compact causal self-attention sequential recommender."""

    def __init__(
        self,
        n_items: int,
        max_len: int = 200,
        d_model: int = 64,
        n_heads: int = 2,
        n_layers: int = 2,
        dropout: float = 0.2,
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
        causal_mask = torch.triu(
            torch.ones(seqlen, seqlen, device=seq.device, dtype=torch.bool),
            diagonal=1,
        )
        # Avoid PyTorch MultiheadAttention all-masked softmax NaNs on left-padded rows
        h = self.encoder(x, mask=causal_mask)
        h = h * (seq != 0).unsqueeze(-1).to(h.dtype)
        return self.final_norm(h)


def _sample_batch(
    train_seqs: list[list[int]],
    seen_sets: list[set[int]],
    n_items: int,
    max_len: int,
    batch_users: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz = len(batch_users)
    seqs = np.zeros((bsz, max_len), dtype=np.int64)
    pos = np.zeros((bsz, max_len), dtype=np.int64)
    neg = np.zeros((bsz, max_len), dtype=np.int64)
    for row, ui in enumerate(batch_users):
        s = train_seqs[ui]
        if len(s) < 2:
            continue
        hist = s[-(max_len + 1) :]
        inp = hist[:-1]
        tgt = hist[1:]
        pad = max_len - len(inp)
        seqs[row, pad:] = inp
        pos[row, pad:] = tgt
        seen = seen_sets[ui]
        for j in range(len(tgt)):
            cand = int(rng.integers(1, n_items + 1))
            while cand in seen:
                cand = int(rng.integers(1, n_items + 1))
            neg[row, pad + j] = cand
    return seqs, pos, neg


def _rank_metrics(pos_score: float, neg_scores: np.ndarray, k: int = 10) -> tuple[float, float]:
    if not math.isfinite(pos_score) or not bool(np.all(np.isfinite(neg_scores))):
        raise ValueError("Non-finite (NaN/Inf) score encountered during ranking evaluation")
    rank = int(np.sum(neg_scores >= pos_score)) + 1
    if rank <= k:
        return 1.0, 1.0 / math.log2(rank + 1)
    return 0.0, 0.0


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ratings_path = _download_ml1m(args.cache_dir)
    dataset_sha = _sha256_file(ratings_path)
    train_seqs, test_by_u, seen_by_u, n_users, n_items = _load_sequences(
        ratings_path, min_interactions=5, max_users=args.max_users
    )
    seen_sets = [set(s) for s in train_seqs]
    print(f"Device={device} | users={n_users} items={n_items} epochs={args.epochs}")

    model = SASRec(
        n_items=n_items,
        max_len=args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    user_idx = np.arange(n_users)
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(user_idx)
        loss_sum, steps = 0.0, 0
        for start in range(0, n_users, args.batch_size):
            bu = user_idx[start : start + args.batch_size]
            seqs_np, pos_np, neg_np = _sample_batch(
                train_seqs, seen_sets, n_items, args.max_len, bu, rng
            )
            seqs_t = torch.from_numpy(seqs_np).to(device)
            pos_t = torch.from_numpy(pos_np).to(device)
            neg_t = torch.from_numpy(neg_np).to(device)
            h = model.encode(seqs_t)
            pos_e = model.item_emb(pos_t)
            neg_e = model.item_emb(neg_t)
            pos_logits = (h * pos_e).sum(dim=-1)
            neg_logits = (h * neg_e).sum(dim=-1)
            valid = (pos_t != 0).float()
            loss = (
                bce(pos_logits, torch.ones_like(pos_logits))
                + bce(neg_logits, torch.zeros_like(neg_logits))
            ) * valid
            loss_val = loss.sum() / valid.sum().clamp_min(1.0)
            opt.zero_grad()
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss_val.item())
            steps += 1
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"epoch {ep:3d}/{args.epochs} | loss={loss_sum / max(steps, 1):.4f}")

    # Evaluate exact SASRec 1+100 and Full Catalog
    model.eval()
    eval_rng = np.random.default_rng(args.seed)
    all_items = np.arange(1, n_items + 1, dtype=np.int64)
    hr_100, ndcg_100, hr_full, ndcg_full = [], [], [], []
    with torch.no_grad():
        item_matrix = model.item_emb.weight[1:].to(device)  # [n_items, d]
        for ui in range(n_users):
            s = train_seqs[ui][-args.max_len :]
            pad = args.max_len - len(s)
            seq_arr = np.zeros((1, args.max_len), dtype=np.int64)
            seq_arr[0, pad:] = s
            u_vec = model.encode(torch.from_numpy(seq_arr).to(device))[0, -1]
            scores = (item_matrix @ u_vec).cpu().numpy()
            test_i = test_by_u[ui]
            pos_score = float(scores[test_i - 1])

            excluded = seen_by_u[ui] | {test_i}
            pool = all_items[~np.isin(all_items, list(excluded))]
            negs = eval_rng.choice(pool, size=min(100, len(pool)), replace=False) - 1
            h1, n1 = _rank_metrics(pos_score, scores[negs], k=10)
            hr_100.append(h1)
            ndcg_100.append(n1)

            mask = np.ones(n_items, dtype=bool)
            for si in excluded:
                mask[si - 1] = False
            h2, n2 = _rank_metrics(pos_score, scores[mask], k=10)
            hr_full.append(h2)
            ndcg_full.append(n2)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "protocol": "movielens_1m_sasrec_icdm2018_gpu",
        "device": str(device),
        "dataset_sha256": dataset_sha,
        "users": n_users,
        "items": n_items,
        "epochs": args.epochs,
        "seed": args.seed,
        "elapsed_seconds": elapsed,
        "sampled_1_plus_100": {
            "hr_10": round(float(np.mean(hr_100)), 4),
            "ndcg_10": round(float(np.mean(ndcg_100)), 4),
        },
        "full_catalog": {
            "hr_10": round(float(np.mean(hr_full)), 4),
            "ndcg_10": round(float(np.mean(ndcg_full)), 4),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== GPU SASRec ML-1M LOO Results ===")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("research/cache"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/movielens1m_sasrec_gpu.json"),
    )
    parser.add_argument("--max-users", type=int, default=6040)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
