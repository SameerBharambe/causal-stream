"""Advanced research adapters: LightGCN, GRU4Rec, BERT4Rec, full-catalog ItemKNN and LambdaMART.

These are compact CPU reference implementations for validation experiments.
They are isolated from the production runtime; LightGBM and FAISS remain
optional research extras.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "BERT4Rec",
    "GRU4Rec",
    "LambdaMART",
    "LightGCN",
    "build_retrieval_index",
    "item_knn_full_catalog_topk",
    "item_knn_score_batch",
]


def _top_k_from_dense(
    scores: np.ndarray, k: int, excluded: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k indices and scores per row with optional per-row exclusions (B, m)."""
    work = scores.astype(np.float32, copy=True)
    if excluded is not None and excluded.size:
        for row in range(work.shape[0]):
            valid = excluded[row]
            valid = valid[valid >= 0]
            work[row, valid] = -np.inf
    k_eff = min(int(k), work.shape[1])
    part = np.argpartition(-work, kth=k_eff - 1, axis=1)[:, :k_eff]
    values = np.take_along_axis(work, part, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    top_idx = np.take_along_axis(part, order, axis=1)
    top_val = np.take_along_axis(values, order, axis=1)
    return top_idx, top_val


def user_sequences(
    users: np.ndarray,
    items: np.ndarray,
    timestamps: np.ndarray | None,
    *,
    maxlen: int = 50,
) -> list[list[int]]:
    """Build per-user chronological item sequences (dedupe consecutive repeats)."""
    u = np.asarray(users, dtype=np.int64)
    i = np.asarray(items, dtype=np.int64)
    t = np.zeros(len(u), dtype=np.float64) if timestamps is None else np.asarray(timestamps, dtype=np.float64)
    order = np.lexsort((np.arange(len(u)), t, u))
    u_s, i_s = u[order], i[order]
    counts = np.bincount(u_s, minlength=int(u_s.max()) + 1 if len(u_s) else 0)
    starts = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    sequences: list[list[int]] = []
    for user in range(len(counts)):
        start, stop = int(starts[user]), int(starts[user + 1])
        if stop - start < 2:
            continue
        seq: list[int] = []
        for item in i_s[start:stop].tolist():
            if not seq or seq[-1] != item:
                seq.append(int(item))
        if len(seq) >= 2:
            sequences.append(seq[-maxlen:])
    return sequences


def build_retrieval_index(
    *,
    n_items: int,
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_timestamps: np.ndarray | None = None,
    cutoff: float | None = None,
    half_life_s: float = 180.0 * 86400.0,
    item_embeddings: np.ndarray | None = None,
    top_neighbors: int = 100,
    top_transitions: int = 50,
    version: str = "offline-v1",
    metadata: dict[str, Any] | None = None,
):
    """Build a versioned RetrievalIndexArtifact from training-stage data only."""
    from causal_stream.retrieval_backends import RetrievalIndexArtifact

    users = np.asarray(train_users, dtype=np.int64)
    items = np.asarray(train_items, dtype=np.int64)
    counts = np.bincount(items, minlength=n_items).astype(np.float64)
    if train_timestamps is not None and cutoff is not None:
        ts = np.asarray(train_timestamps, dtype=np.float64)
        decay = np.exp(-np.maximum(0.0, float(cutoff) - ts) / float(half_life_s))
        tpop = np.bincount(items, weights=decay, minlength=n_items).astype(np.float64)
    else:
        tpop = counts.copy()

    # Item-item rows from embedding cosine (top-M per item, chunked).
    indptr = [0]
    indices_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []
    if item_embeddings is not None:
        emb = np.asarray(item_embeddings, dtype=np.float32)
        norms = np.maximum(1e-12, np.linalg.norm(emb, axis=1, keepdims=True))
        emb = emb / norms
        m = min(int(top_neighbors), n_items - 1)
        chunk = 1024
        for start in range(0, n_items, chunk):
            stop = min(n_items, start + chunk)
            block = emb[start:stop] @ emb.T  # (chunk, n_items)
            local = np.arange(stop - start)
            block[local, np.arange(start, stop)] = -np.inf  # exclude self similarity
            if m <= 0:
                indptr.extend([indptr[-1]] * (stop - start))
                continue
            part = np.argpartition(-block, kth=m - 1, axis=1)[:, :m]
            vals = np.take_along_axis(block, part, axis=1)
            order = np.argsort(-vals, axis=1, kind="stable")
            part = np.take_along_axis(part, order, axis=1)
            vals = np.take_along_axis(vals, order, axis=1)
            for row in range(stop - start):
                keep = vals[row] > 0.0
                cols = part[row][keep].astype(np.int64)
                weights = vals[row][keep].astype(np.float64)
                indices_parts.append(cols)
                data_parts.append(weights)
                indptr.append(indptr[-1] + int(len(cols)))
    else:
        indptr.extend([0] * n_items)
    item_indices = np.concatenate(indices_parts) if indices_parts else np.zeros(0, dtype=np.int64)
    item_data = np.concatenate(data_parts) if data_parts else np.zeros(0, dtype=np.float64)

    # Directed first-order transitions from chronological user sequences.
    sequences = user_sequences(users, items, train_timestamps, maxlen=200)
    pair_counts: dict[tuple[int, int], int] = {}
    for seq in sequences:
        for left, right in zip(seq[:-1], seq[1:], strict=True):
            if left != right:
                pair_counts[(left, right)] = pair_counts.get((left, right), 0) + 1
    rows: dict[int, list[tuple[int, int]]] = {}
    for (left, right), count in pair_counts.items():
        rows.setdefault(left, []).append((right, count))
    t_indptr = [0]
    t_indices_parts: list[np.ndarray] = []
    t_data_parts: list[np.ndarray] = []
    for item in range(n_items):
        entries = sorted(rows.get(item, []), key=lambda row: (-row[1], row[0]))[: max(0, int(top_transitions))]
        t_indices_parts.append(np.asarray([right for right, _ in entries], dtype=np.int64))
        t_data_parts.append(np.asarray([count for _, count in entries], dtype=np.float64))
        t_indptr.append(t_indptr[-1] + len(entries))
    return RetrievalIndexArtifact(
        item_ids=np.arange(n_items, dtype=np.int64),
        popularity=counts,
        time_popularity=tpop,
        item_indptr=np.asarray(indptr, dtype=np.int64),
        item_indices=item_indices,
        item_data=item_data,
        transition_indptr=np.asarray(t_indptr, dtype=np.int64),
        transition_indices=np.concatenate(t_indices_parts) if t_indices_parts else np.zeros(0, dtype=np.int64),
        transition_data=np.concatenate(t_data_parts) if t_data_parts else np.zeros(0, dtype=np.float64),
        version=version,
        built_at=time.time(),
        metadata=dict(metadata or {}),
    )


def _knn_history_weights(knn: Any, item: int, weighting: str) -> float:
    """Weight for history item j in H_b. ``cosine`` uses 1; legacy uses 1/sqrt(D_j)."""
    if weighting == "cosine":
        return 1.0
    if weighting == "legacy":
        return float(knn.inv_sqrt[item])
    raise ValueError("weighting must be 'cosine' or 'legacy'")


def item_knn_score_batch(
    knn: Any,
    histories: Sequence[np.ndarray],
    candidate_items: Sequence[np.ndarray],
    *,
    weighting: str = "cosine",
) -> list[np.ndarray]:
    """Score explicit candidates with true cosine KNN or the legacy frozen weighting.

    ``csbench.models.ItemKNN.score_batch`` stores 1/sqrt(D_j) in both H and Xn^T,
    which yields an extra 1/sqrt(D_j) factor relative to cosine similarity. The
    frozen artifacts used that legacy weighting; ``cosine`` reproduces cosine KNN:
    score(u, i) = inv_sqrt(D_i) * sum_j inv_sqrt(D_j) * cooc(i, j).
    """
    import torch

    n_items = int(knn.n_items)
    outputs: list[np.ndarray] = []
    for hist, candidates in zip(histories, candidate_items, strict=True):
        hist_arr = np.asarray(hist, dtype=np.int64)
        hist_arr = hist_arr[(hist_arr >= 0) & (hist_arr < n_items)]
        hist_arr = hist_arr[knn.item_counts[hist_arr] > 0]
        cand = np.asarray(candidates, dtype=np.int64)
        if len(hist_arr) == 0:
            outputs.append(np.zeros(len(cand), dtype=np.float64))
            continue
        rows = np.zeros(len(hist_arr), dtype=np.int64)
        vals = np.asarray([_knn_history_weights(knn, int(j), weighting) for j in hist_arr.tolist()])
        h_b = torch.sparse_coo_tensor(
            torch.tensor(np.vstack([rows, hist_arr]), dtype=torch.int64),
            torch.tensor(vals, dtype=torch.float32),
            size=(1, n_items),
        ).coalesce()
        overlap = torch.sparse.mm(h_b, knn.xn_t).to_dense().numpy()[0]
        out = np.zeros(len(cand), dtype=np.float64)
        offsets, raters = knn.item_offsets, knn.item_raters
        for position, item in enumerate(cand.tolist()):
            if item < 0 or item >= n_items or knn.item_counts[item] <= 0:
                continue
            start, stop = int(offsets[item]), int(offsets[item + 1])
            out[position] = float(overlap[raters[start:stop]].sum()) * float(knn.inv_sqrt[item])
        outputs.append(out)
    return outputs


def item_knn_full_catalog_topk(
    knn: Any,
    histories: Sequence[np.ndarray],
    k: int,
    *,
    batch_size: int = 64,
    weighting: str = "cosine",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact full-catalog top-k ItemKNN for a list of user histories."""
    import torch

    n_items = int(knn.n_items)
    all_ids = np.empty((len(histories), k), dtype=np.int64)
    all_scores = np.empty((len(histories), k), dtype=np.float64)
    for start in range(0, len(histories), batch_size):
        block = histories[start : start + batch_size]
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        excluded = np.full((len(block), k), -1, dtype=np.int64)
        for local, raw_hist in enumerate(block):
            hist = np.asarray(raw_hist, dtype=np.int64)
            hist = hist[(hist >= 0) & (hist < n_items)]
            take = hist[:k]
            if len(take):
                excluded[local, : len(take)] = take
            for item in hist:
                if int(item) < n_items and int(knn.item_counts[int(item)]) > 0:
                    rows.append(local)
                    cols.append(int(item))
                    vals.append(_knn_history_weights(knn, int(item), weighting))
        if not rows:
            ids = np.zeros((len(block), k), dtype=np.int64)
            scores = np.zeros((len(block), k), dtype=np.float64)
        else:
            h_b = torch.sparse_coo_tensor(
                torch.tensor([rows, cols], dtype=torch.int64),
                torch.tensor(vals, dtype=torch.float32),
                size=(len(block), n_items),
            ).coalesce()
            overlap = torch.sparse.mm(h_b, knn.xn_t).to_dense()  # (B, n_users)
            dense = torch.sparse.mm(knn.xn_t, overlap.T.contiguous()).T.contiguous()  # (B, n_items)
            # xn_t rows already carry 1/sqrt(D_i); multiplying again double-scaled scores.
            scores_np = dense.numpy()
            ids, scores = _top_k_from_dense(scores_np, k, excluded)
            scores = np.where(np.isfinite(scores), scores, 0.0)
        all_ids[start : start + len(block)] = ids
        all_scores[start : start + len(block)] = scores
        del rows, cols, vals
    return all_ids, all_scores


class LightGCN:
    """Compact LightGCN (He et al., SIGIR 2020) with sparse normalized propagation."""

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
        dim: int = 32,
        layers: int = 2,
        steps: int = 120,
        batch_size: int = 4096,
        negatives: int = 2,
        lr: float = 0.01,
        reg: float = 1e-4,
        seed: int = 42,
    ) -> LightGCN:
        import torch

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        u = torch.as_tensor(np.asarray(train_users, dtype=np.int64))
        i = torch.as_tensor(np.asarray(train_items, dtype=np.int64))
        n_pairs = len(u)
        if n_pairs == 0:
            raise ValueError("LightGCN requires at least one training interaction")
        deg_u = torch.bincount(u, minlength=n_users).float().clamp(min=1.0)
        deg_i = torch.bincount(i, minlength=n_items).float().clamp(min=1.0)
        w = (deg_u[u] * deg_i[i]).rsqrt()
        row_u = torch.cat([u, i + n_users])
        col_u = torch.cat([i + n_users, u])
        vals = torch.cat([w, w])
        adj = torch.sparse_coo_tensor(
            torch.stack([row_u, col_u]), vals, size=(n_users + n_items, n_users + n_items)
        ).coalesce()
        user_emb = torch.nn.Embedding(n_users, dim)
        item_emb = torch.nn.Embedding(n_items, dim)
        torch.nn.init.normal_(user_emb.weight, std=0.05)
        torch.nn.init.normal_(item_emb.weight, std=0.05)
        optimizer = torch.optim.Adam([user_emb.weight, item_emb.weight], lr=lr)
        for _ in range(max(1, int(steps))):
            idx = torch.randint(0, n_pairs, (min(batch_size, n_pairs),), generator=generator)
            bu = u[idx]
            bi = i[idx]
            neg_i = torch.randint(0, n_items, (len(idx), negatives), generator=generator)
            all_x = torch.cat([user_emb.weight, item_emb.weight], dim=0)
            layer_out = all_x
            total = all_x
            for _layer in range(max(1, int(layers))):
                layer_out = torch.sparse.mm(adj, layer_out)
                total = total + layer_out
            final = total / float(max(1, int(layers)) + 1.0)
            u_e = final[bu]
            p_e = final[n_users + bi]
            n_e = final[n_users + neg_i]
            pos_s = (u_e * p_e).sum(dim=1, keepdim=True)
            neg_s = torch.bmm(n_e, u_e.unsqueeze(2)).squeeze(2)
            loss = -torch.nn.functional.logsigmoid(pos_s - neg_s).mean()
            loss = loss + reg * (
                u_e.pow(2).sum(dim=1).mean()
                + p_e.pow(2).sum(dim=1).mean()
                + n_e.pow(2).sum(dim=(1, 2)).mean() / max(1, negatives)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            all_x = torch.cat([user_emb.weight, item_emb.weight], dim=0)
            total = all_x.clone()
            layer_out = all_x
            for _layer in range(max(1, int(layers))):
                layer_out = torch.sparse.mm(adj, layer_out)
                total = total + layer_out
            final = (total / float(max(1, int(layers)) + 1.0)).numpy()
        return cls(final[:n_users], final[n_users:])

    def full_catalog_scores(
        self, user_ids: np.ndarray, *, chunk: int = 2048
    ) -> np.ndarray:
        """Return dense (len(user_ids), n_items) scores."""
        users = np.asarray(user_ids, dtype=np.int64)
        out = np.empty((len(users), self.item_factors.shape[0]), dtype=np.float32)
        for start in range(0, len(users), chunk):
            stop = min(len(users), start + chunk)
            out[start:stop] = self.user_factors[users[start:stop]] @ self.item_factors.T
        return out


def _windows(
    sequences: Sequence[Sequence[int]], *, maxlen: int, max_windows_per_user: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return padded prefixes, target item and target position arrays."""
    inputs: list[list[int]] = []
    targets: list[int] = []
    positions: list[int] = []
    rng = np.random.default_rng(0)
    for seq in sequences:
        clean = [int(x) + 1 for x in seq if int(x) >= 0]
        if len(clean) < 2:
            continue
        for back in range(min(len(clean) - 1, max_windows_per_user)):
            end = len(clean) - back
            prefix = clean[max(0, end - 1 - maxlen) : end - 1]
            if not prefix:
                continue
            padded = [0] * (maxlen - len(prefix)) + prefix
            inputs.append(padded)
            targets.append(clean[end - 1] - 1)
            positions.append(maxlen - 1 if rng.random() < 0.5 else int(rng.integers(max(1, maxlen - len(prefix)), maxlen)))
    return (
        np.asarray(inputs, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        np.asarray(positions, dtype=np.int64),
    )


class GRU4Rec:
    """Compact GRU4Rec (Hidasi et al., ICLR 2016) with sampled-softmax training."""

    def __init__(self, net: Any, n_items: int, maxlen: int) -> None:
        self._net = net
        self.n_items = n_items
        self.maxlen = maxlen

    @classmethod
    def fit(
        cls,
        sequences: Sequence[Sequence[int]],
        n_items: int,
        *,
        dim: int = 48,
        maxlen: int = 30,
        epochs: int = 2,
        steps_per_epoch: int = 120,
        batch_size: int = 128,
        negatives: int = 32,
        lr: float = 0.003,
        max_windows_per_user: int = 2,
        seed: int = 42,
    ) -> GRU4Rec:
        import torch
        from torch import nn

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        x_arr, y_arr, _ = _windows(sequences, maxlen=maxlen, max_windows_per_user=max_windows_per_user)
        if len(x_arr) == 0:
            raise ValueError("GRU4Rec requires at least one sequence window")

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
                self.gru = nn.GRU(dim, dim, batch_first=True)

            def forward(self, tokens: torch.Tensor) -> torch.Tensor:
                out, _ = self.gru(self.item(tokens))
                return out[:, -1, :]

        net = _Net()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        for _epoch in range(max(1, epochs)):
            for _step in range(max(1, steps_per_epoch)):
                idx = rng.integers(0, len(x_arr), size=min(batch_size, len(x_arr)))
                tokens = torch.from_numpy(x_arr[idx])
                targets = torch.from_numpy(y_arr[idx]) + 1
                hidden = net(tokens)
                pos = (hidden * net.item(targets)).sum(dim=1, keepdim=True)
                neg = torch.randint(1, n_items + 1, (len(idx), negatives), generator=generator)
                neg_logits = torch.bmm(net.item(neg), hidden.unsqueeze(2)).squeeze(2)
                logits = torch.cat([pos, neg_logits], dim=1)
                loss = nn.functional.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return cls(net, n_items, maxlen)

    def full_catalog_scores(self, histories: Sequence[Sequence[int]]) -> np.ndarray:
        """Return dense (len(histories), n_items) next-item scores."""
        import torch

        out = np.empty((len(histories), self.n_items), dtype=np.float32)
        with torch.no_grad():
            weight = self._net.item.weight[1 : self.n_items + 1]
            for start in range(0, len(histories), 256):
                block = histories[start : start + 256]
                tokens = np.zeros((len(block), self.maxlen), dtype=np.int64)
                for row, hist in enumerate(block):
                    recent = [int(x) + 1 for x in list(hist)[-self.maxlen :]]
                    tokens[row, self.maxlen - len(recent) :] = recent
                hidden = self._net(torch.from_numpy(tokens))
                out[start : start + len(block)] = (hidden @ weight.T).numpy()
        return out


class BERT4Rec:
    """Compact BERT4Rec (Sun et al., CIKM 2019): bidirectional encoder with Cloze masking."""

    def __init__(self, net: Any, n_items: int, maxlen: int) -> None:
        self._net = net
        self.n_items = n_items
        self.maxlen = maxlen

    @classmethod
    def fit(
        cls,
        sequences: Sequence[Sequence[int]],
        n_items: int,
        *,
        dim: int = 48,
        maxlen: int = 30,
        epochs: int = 2,
        steps_per_epoch: int = 120,
        batch_size: int = 128,
        negatives: int = 32,
        lr: float = 0.003,
        max_windows_per_user: int = 2,
        seed: int = 42,
    ) -> BERT4Rec:
        import torch
        from torch import nn

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        mask_token = n_items + 1

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.item = nn.Embedding(n_items + 2, dim, padding_idx=0)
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
                positions = torch.arange(tokens.shape[1]).unsqueeze(0)
                x = self.item(tokens) + self.pos(positions)
                return self.norm(self.encoder(x, src_key_padding_mask=tokens == 0))

        net = _Net()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        # Build supervised (input, target, target_position) triples by masking a prefix item.
        inputs: list[list[int]] = []
        targets: list[int] = []
        positions: list[int] = []
        for seq in sequences:
            clean = [int(x) + 1 for x in seq if int(x) >= 0]
            for back in range(min(len(clean) - 1, max_windows_per_user)):
                end = len(clean) - back
                prefix = clean[max(0, end - maxlen) : end - 1]
                target = clean[end - 1]
                if not prefix:
                    continue
                padded = [0] * (maxlen - len(prefix) - 1) + prefix + [mask_token]
                pos = maxlen - 1
                if rng.random() < 0.5 and len(prefix) > 1:
                    first_valid = maxlen - len(prefix) - 1
                    pos = int(rng.integers(first_valid, maxlen - 1))
                    padded[pos] = mask_token
                inputs.append(padded)
                targets.append(target - 1)
                positions.append(pos)
        x_arr = np.asarray(inputs, dtype=np.int64)
        y_arr = np.asarray(targets, dtype=np.int64)
        p_arr = np.asarray(positions, dtype=np.int64)
        for _epoch in range(max(1, epochs)):
            for _step in range(max(1, steps_per_epoch)):
                idx = rng.integers(0, len(x_arr), size=min(batch_size, len(x_arr)))
                hidden = net(torch.from_numpy(x_arr[idx]))
                last = hidden[torch.arange(len(idx)), torch.from_numpy(p_arr[idx])]
                targets_t = torch.from_numpy(y_arr[idx]) + 1
                pos = (last * net.item(targets_t)).sum(dim=1, keepdim=True)
                neg = torch.randint(1, n_items + 1, (len(idx), negatives), generator=generator)
                neg_logits = torch.bmm(net.item(neg), last.unsqueeze(2)).squeeze(2)
                loss = nn.functional.cross_entropy(
                    torch.cat([pos, neg_logits], dim=1), torch.zeros(len(idx), dtype=torch.long)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return cls(net, n_items, maxlen)

    def full_catalog_scores(self, histories: Sequence[Sequence[int]]) -> np.ndarray:
        """Return dense (len(histories), n_items) next-item scores via a trailing mask token."""
        import torch

        mask_token = self.n_items + 1
        out = np.empty((len(histories), self.n_items), dtype=np.float32)
        with torch.no_grad():
            weight = self._net.item.weight[1 : self.n_items + 1]
            for start in range(0, len(histories), 256):
                block = histories[start : start + 256]
                tokens = np.zeros((len(block), self.maxlen), dtype=np.int64)
                for row, hist in enumerate(block):
                    recent = [int(x) + 1 for x in list(hist)[-(self.maxlen - 1) :]]
                    tokens[row, self.maxlen - 1 - len(recent) : self.maxlen - 1] = recent
                    tokens[row, self.maxlen - 1] = mask_token
                hidden = self._net(torch.from_numpy(tokens))[:, -1, :]
                out[start : start + len(block)] = (hidden @ weight.T).numpy()
        return out


class LambdaMART:
    """LightGBM LambdaMART learning-to-rank baseline (optional research dependency)."""

    def __init__(self, booster: Any) -> None:
        self._booster = booster

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
        *,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 20,
        seed: int = 42,
    ) -> LambdaMART:
        try:
            import lightgbm as lgb
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("LambdaMART requires the optional 'lightgbm' package") from exc
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int32)
        group_sizes = np.asarray(groups, dtype=np.int64)
        if x.ndim != 2 or len(x) != len(y) or int(group_sizes.sum()) != len(y):
            raise ValueError("features, labels and group sizes must align")
        dataset = lgb.Dataset(x, label=y, group=group_sizes, free_raw_data=True)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "boosting_type": "gbdt",
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
            "random_state": int(seed),
            "deterministic": True,
            "n_jobs": 1,
            "verbose": -1,
        }
        booster = lgb.train(params, dataset)
        return cls(booster)

    def score(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(self._booster.predict(np.asarray(features, dtype=np.float32)), dtype=np.float64)

    def feature_importance(self) -> list[float]:
        return [float(x) for x in self._booster.feature_importance(importance_type="gain").tolist()]
