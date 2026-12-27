"""Research baselines used across the real-data benchmark families.

Baselines are intentionally isolated from production code. They are untuned
reference implementations with frozen hyperparameters recorded in each
experiment manifest: global popularity, time-aware popularity, item-item cosine
KNN, BPR matrix factorization, EASE^R (small catalogs), and a compact SASRec.

All models consume the same train interactions and score the same candidate
lists. No baseline may filter candidates with dataset-specific rules.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "BPRMF",
    "ItemKNN",
    "PopularityModel",
    "SASRecBaseline",
    "TimeAwarePopularity",
    "fit_ease_weights",
]


class PopularityModel:
    """Item popularity from training interactions; ties break by item index."""

    def __init__(self, scores: np.ndarray) -> None:
        self.scores = np.asarray(scores, dtype=np.float64)

    @classmethod
    def fit(cls, n_items: int, item_idx: np.ndarray) -> "PopularityModel":
        scores = np.bincount(np.asarray(item_idx, dtype=np.int64), minlength=n_items).astype(
            np.float64
        )
        return cls(scores)

    def score_candidates(self, candidate_ids: np.ndarray) -> np.ndarray:
        return self.scores[np.asarray(candidate_ids, dtype=np.int64)]


class TimeAwarePopularity:
    """Exponentially time-decayed popularity relative to the stage cutoff."""

    def __init__(self, scores: np.ndarray) -> None:
        self.scores = np.asarray(scores, dtype=np.float64)

    @classmethod
    def fit(
        cls,
        n_items: int,
        item_idx: np.ndarray,
        timestamps: np.ndarray,
        cutoff: float,
        half_life_s: float = 180.0 * 86400.0,
    ) -> "TimeAwarePopularity":
        items = np.asarray(item_idx, dtype=np.int64)
        ts = np.asarray(timestamps, dtype=np.float64)
        weights = np.exp(-np.maximum(0.0, cutoff - ts) / float(half_life_s))
        scores = np.bincount(items, weights=weights, minlength=n_items)
        return cls(scores)

    def score_candidates(self, candidate_ids: np.ndarray) -> np.ndarray:
        return self.scores[np.asarray(candidate_ids, dtype=np.int64)]


class BPRMF:
    """Bayesian Personalised Ranking matrix factorization in PyTorch."""

    def __init__(self, user_factors: np.ndarray, item_factors: np.ndarray) -> None:
        self.user_factors = np.asarray(user_factors, dtype=np.float32)
        self.item_factors = np.asarray(item_factors, dtype=np.float32)

    @classmethod
    def fit(
        cls,
        n_users: int,
        n_items: int,
        train_users: np.ndarray,
        train_items: np.ndarray,
        *,
        dim: int = 64,
        steps: int = 6000,
        batch_size: int = 4096,
        negatives: int = 4,
        lr: float = 0.003,
        reg: float = 1e-6,
        init_scale: float = 0.01,
        seed: int = 42,
        verbose: bool = False,
    ) -> "BPRMF":
        import torch

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        device = torch.device("cpu")
        user_embedding = torch.nn.Embedding(n_users, dim).to(device)
        item_embedding = torch.nn.Embedding(n_items, dim).to(device)
        torch.nn.init.normal_(user_embedding.weight, std=init_scale)
        torch.nn.init.normal_(item_embedding.weight, std=init_scale)
        optimizer = torch.optim.Adam(
            [user_embedding.weight, item_embedding.weight], lr=lr, weight_decay=0.0
        )
        users_t = torch.as_tensor(np.asarray(train_users, dtype=np.int64))
        items_t = torch.as_tensor(np.asarray(train_items, dtype=np.int64))
        n_pairs = len(users_t)
        if n_pairs == 0:
            raise ValueError("BPRMF training requires at least one interaction")
        running = 0.0
        for step in range(1, steps + 1):
            idx = torch.randint(0, n_pairs, (batch_size,), generator=generator)
            u = users_t[idx]
            pos = items_t[idx]
            neg = torch.randint(0, n_items, (batch_size, negatives), generator=generator)
            u_vec = user_embedding(u)
            pos_vec = item_embedding(pos)
            neg_vec = item_embedding(neg)
            pos_score = (u_vec * pos_vec).sum(dim=1, keepdim=True)
            neg_score = torch.bmm(neg_vec, u_vec.unsqueeze(2)).squeeze(2)
            diff = pos_score - neg_score
            loss = -torch.nn.functional.logsigmoid(diff).mean()
            reg_loss = reg * (
                u_vec.pow(2).sum(dim=1).mean()
                + pos_vec.pow(2).sum(dim=1).mean()
                + neg_vec.pow(2).sum(dim=(1, 2)).mean() / negatives
            )
            total = loss + reg_loss
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            running += float(loss.detach())
            if verbose and step % 1000 == 0:
                print(
                    f"BPRMF step {step}/{steps} loss {running / 1000:.4f}",
                    flush=True,
                )
                running = 0.0
        return cls(
            user_embedding.weight.detach().cpu().numpy(),
            item_embedding.weight.detach().cpu().numpy(),
        )

    def score_pairs(
        self, user_ids: np.ndarray, candidate_ids: np.ndarray
    ) -> np.ndarray:
        """Score ``candidate_ids`` of shape (n_candidates,) or (n_users, m)."""
        u = np.asarray(user_ids, dtype=np.int64)
        c = np.asarray(candidate_ids, dtype=np.int64)
        if c.ndim == 1:
            return (self.user_factors[u] * self.item_factors[c]).sum(axis=1)
        if c.ndim != 2 or c.shape[0] != len(u):
            raise ValueError("candidate_ids must be 1-D or match user_ids on axis 0")
        # Chunk to bound memory for large evaluation cohorts.
        out = np.empty(c.shape, dtype=np.float32)
        chunk = 2048
        for start in range(0, len(u), chunk):
            stop = min(len(u), start + chunk)
            out[start:stop] = np.einsum(
                "bd,bmd->bm",
                self.user_factors[u[start:stop]],
                self.item_factors[c[start:stop]],
            )
        return out


class ItemKNN:
    """Item-item cosine KNN on binary implicit feedback.

    Score(u, i) = sum_{j in history(u)} cos(i, j)
                = (1 / sqrt(D_i)) * sum_{v in raters(i)} S[u, v]
    where S = H_weighted @ Xn^T and Xn[v, j] = 1 / sqrt(D_j) when v rated j.

    Batched sparse-dense algebra keeps memory bounded for large catalogs such as
    MovieLens-32M (200k users, 87k items, 32M interactions).
    """

    def __init__(self, n_users: int, n_items: int, train_users: np.ndarray, train_items: np.ndarray):
        import torch

        self.n_users = int(n_users)
        self.n_items = int(n_items)
        users = np.asarray(train_users, dtype=np.int64)
        items = np.asarray(train_items, dtype=np.int64)
        counts = np.bincount(items, minlength=self.n_items).astype(np.float64)
        self.item_counts = counts
        inv_sqrt = np.zeros(self.n_items, dtype=np.float32)
        positive = counts > 0
        inv_sqrt[positive] = (1.0 / np.sqrt(counts[positive])).astype(np.float32)
        self.inv_sqrt = inv_sqrt
        # Column-compressed raters for each item (CSR by item).
        order = np.argsort(items, kind="mergesort")
        sorted_items = items[order]
        sorted_users = users[order]
        self.item_offsets = np.zeros(self.n_items + 1, dtype=np.int64)
        np.cumsum(counts.astype(np.int64), out=self.item_offsets[1:])
        self.item_raters = sorted_users.astype(np.int32)
        # Sparse Xn^T (items x users) with value 1/sqrt(D_j) per rating.
        indices = torch.from_numpy(
            np.vstack([sorted_items.astype(np.int64), sorted_users.astype(np.int64)])
        )
        values = torch.from_numpy(inv_sqrt[sorted_items].astype(np.float32))
        self.xn_t = torch.sparse_coo_tensor(
            indices, values, size=(self.n_items, self.n_users)
        ).coalesce()
        self._torch = torch
        self._order = order
        self._sorted_users = sorted_users
        self._sorted_items = sorted_items
        # H_weighted (users x items) uses the same edge order and values.
        self.h_weighted = torch.sparse_coo_tensor(
            torch.from_numpy(
                np.vstack([sorted_users.astype(np.int64), sorted_items.astype(np.int64)])
            ),
            values,
            size=(self.n_users, self.n_items),
        ).coalesce()

    def full_catalog_scores(self, user_id: int, history_items: np.ndarray) -> np.ndarray:
        """Exact cosine KNN scores over every item for one user.

        Efficient for sparse catalogs such as Last.fm because it touches each
        training interaction once per user rather than each user-item pair.
        """
        history = np.asarray(history_items, dtype=np.int64)
        overlap = np.zeros(self.n_users, dtype=np.float32)
        offsets = self.item_offsets
        raters = self.item_raters
        valid = history[(history >= 0) & (history < self.n_items)]
        valid = valid[self.item_counts[valid] > 0]
        for item in valid:
            start, stop = int(offsets[item]), int(offsets[item + 1])
            overlap[raters[start:stop]] += float(self.inv_sqrt[item])
        weights = overlap[self._sorted_users] * self.inv_sqrt[self._sorted_items]
        return np.bincount(self._sorted_items, weights=weights, minlength=self.n_items).astype(
            np.float32
        )

    def score_batch(
        self,
        history_items: Sequence[np.ndarray],
        candidate_items: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Score candidates for a batch of users using shared training history."""
        torch = self._torch
        batch = len(history_items)
        if batch == 0:
            return []
        if batch != len(candidate_items):
            raise ValueError("history_items and candidate_items must have equal length")
        # Build sparse H_b (batch x n_items) with history weights.
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for local, hist in enumerate(history_items):
            for item in hist:
                item_int = int(item)
                if 0 <= item_int < self.n_items and self.item_counts[item_int] > 0:
                    rows.append(local)
                    cols.append(item_int)
                    vals.append(float(self.inv_sqrt[item_int]))
        if not rows:
            return [np.zeros(len(c), dtype=np.float32) for c in candidate_items]
        h_b = torch.sparse_coo_tensor(
            torch.tensor([rows, cols], dtype=torch.int64),
            torch.tensor(vals, dtype=torch.float32),
            size=(batch, self.n_items),
        ).coalesce()
        overlap = torch.sparse.mm(h_b, self.xn_t).to_dense()  # (batch, n_users)
        overlap_np = overlap.numpy()
        outputs: list[np.ndarray] = []
        offsets = self.item_offsets
        raters = self.item_raters
        for local, candidates in enumerate(candidate_items):
            cand = np.asarray(candidates, dtype=np.int64)
            out = np.zeros(len(cand), dtype=np.float32)
            profile = overlap_np[local]
            for position, item in enumerate(cand):
                if item < 0 or item >= self.n_items or self.item_counts[item] <= 0:
                    continue
                start, stop = int(offsets[item]), int(offsets[item + 1])
                if stop > start:
                    out[position] = float(profile[raters[start:stop]].sum()) * float(
                        self.inv_sqrt[item]
                    )
            outputs.append(out)
        return outputs


def fit_ease_weights(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    n_users: int,
    n_items: int,
    *,
    l2: float = 200.0,
) -> np.ndarray:
    """Closed-form EASE^R item weight matrix for small catalogs (n_items <= ~8000)."""
    import torch

    if n_items > 8000:
        raise ValueError("EASE^R is limited to catalogs with at most 8000 items in this harness")
    x = torch.zeros((n_users, n_items), dtype=torch.float32)
    u = torch.as_tensor(np.asarray(user_ids, dtype=np.int64))
    i = torch.as_tensor(np.asarray(item_ids, dtype=np.int64))
    x[u, i] = 1.0
    gram = x.T @ x
    gram.diagonal().add_(float(l2))
    inverse = torch.linalg.inv(gram)
    weights = inverse / (-inverse.diagonal().unsqueeze(0))
    weights.fill_diagonal_(0.0)
    return weights.numpy()


class SASRecBaseline:
    """Compact SASRec-style causal self-attention next-item baseline.

    One transformer block, tied input/output embeddings, sampled-softmax
    training over the positive target plus ``n_negatives`` uniform negatives.
    It is a modest reference baseline, not a tuned reproduction of the paper.
    """

    def __init__(
        self,
        item_embedding: np.ndarray,
        position_embedding: np.ndarray,
        *,
        n_heads: int = 2,
        maxlen: int = 50,
    ) -> None:
        self.item_embedding = item_embedding
        self.position_embedding = position_embedding
        self.n_heads = n_heads
        self.maxlen = maxlen

    @classmethod
    def fit(
        cls,
        sequences: Sequence[Sequence[int]],
        n_items: int,
        *,
        dim: int = 64,
        maxlen: int = 50,
        epochs: int = 4,
        batch_size: int = 128,
        lr: float = 0.003,
        n_negatives: int = 64,
        max_windows_per_user: int = 4,
        seed: int = 42,
        verbose: bool = False,
    ) -> "SASRecBaseline":
        import torch
        from torch import nn

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
                self.pos = nn.Embedding(maxlen, dim)
                layer = nn.TransformerEncoderLayer(
                    d_model=dim,
                    nhead=2,
                    dim_feedforward=dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=1)
                self.norm = nn.LayerNorm(dim)

            def forward(self, tokens: torch.Tensor) -> torch.Tensor:
                batch, length = tokens.shape
                positions = torch.arange(length, device=tokens.device).unsqueeze(0)
                x = self.item(tokens) + self.pos(positions)
                causal = torch.triu(
                    torch.full((length, length), float("-inf"), device=tokens.device),
                    diagonal=1,
                )
                padding_mask = tokens == 0
                out = self.encoder(x, mask=causal, src_key_padding_mask=padding_mask)
                return self.norm(out)

        net = _Net()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        clean_sequences = [[int(x) for x in seq if int(x) > 0] for seq in sequences]
        clean_sequences = [seq for seq in clean_sequences if len(seq) >= 2]

        def make_windows() -> tuple[np.ndarray, np.ndarray]:
            inputs: list[list[int]] = []
            targets: list[int] = []
            for seq in clean_sequences:
                upper = min(len(seq) - 1, max_windows_per_user)
                for back in range(upper):
                    end = len(seq) - back
                    target = seq[end - 1]
                    prefix = seq[max(0, end - 1 - maxlen) : end - 1]
                    if not prefix:
                        continue
                    padded = [0] * (maxlen - len(prefix)) + prefix
                    inputs.append(padded)
                    targets.append(target)
            return np.asarray(inputs, dtype=np.int64), np.asarray(targets, dtype=np.int64)

        for epoch in range(epochs):
            x_arr, y_arr = make_windows()
            if len(x_arr) == 0:
                break
            order = np.random.default_rng(seed + epoch).permutation(len(x_arr))
            total_loss = 0.0
            batches = 0
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                tokens = torch.from_numpy(x_arr[idx])
                targets = torch.from_numpy(y_arr[idx])
                hidden = net(tokens)  # (B, L, D)
                last = hidden[torch.arange(len(idx)), tokens.shape[1] - 1]  # (B, D)
                logits_pos = (last * net.item(targets)).sum(dim=1, keepdim=True)
                negs = torch.randint(0, n_items, (len(idx), n_negatives), generator=generator) + 1
                logits_neg = torch.bmm(net.item(negs), last.unsqueeze(2)).squeeze(2)
                logits = torch.cat([logits_pos, logits_neg], dim=1)
                loss = nn.functional.cross_entropy(
                    logits, torch.zeros(len(idx), dtype=torch.long)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach())
                batches += 1
            if verbose:
                print(
                    f"SASRec epoch {epoch + 1}/{epochs} loss {total_loss / max(1, batches):.4f}",
                    flush=True,
                )

                # Keep the embedding weights and a small inference helper only.
        item_weight = net.item.weight.detach().cpu().numpy().copy()
        pos_weight = net.pos.weight.detach().cpu().numpy().copy()
        model = cls(item_weight, pos_weight, n_heads=2, maxlen=maxlen)
        model._net = net
        return model

    def score_for_histories(
        self,
        histories: Sequence[Sequence[int]],
        candidate_items: Sequence[np.ndarray],
        *,
        batch_size: int = 256,
    ) -> list[np.ndarray]:
        """Score candidate items from each user's most recent history window."""
        import torch

        net = getattr(self, "_net", None)
        if net is None:
            raise RuntimeError("SASRecBaseline must be fitted before scoring")
        results: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(histories), batch_size):
                block = histories[start : start + batch_size]
                tokens = np.zeros((len(block), self.maxlen), dtype=np.int64)
                for row, hist in enumerate(block):
                    recent = [int(x) + 1 for x in list(hist)[-self.maxlen :]]
                    tokens[row, self.maxlen - len(recent) :] = recent
                hidden = net(torch.from_numpy(tokens))
                last = hidden[:, self.maxlen - 1]  # (B, D)
                for row, candidates in enumerate(
                    candidate_items[start : start + batch_size]
                ):
                    cand = np.asarray(candidates, dtype=np.int64)
                    cand_tokens = torch.from_numpy(cand + 1)
                    scores = (net.item(cand_tokens) * last[row]).sum(dim=1)
                    results.append(scores.numpy().astype(np.float32))
        return results
