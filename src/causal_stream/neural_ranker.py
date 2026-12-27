"""PyTorch Two-Tower + DCNv2 + MMoE ranker, temperature scaling and Stage-1 -> Stage-2 funnel."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_dml import uplift_auuc
from .recsys_ranker import expected_calibration_error, ndcg_at_k
from .retrieval import RetrievedItem, TwoTowerRetriever


class TwoTowerMMoERanker(nn.Module):
    """Two-Tower embeddings + DCN-style explicit feature cross + MMoE heads for (CTR, Uplift)."""

    def __init__(self, feat_dim: int = 16, emb_dim: int = 16, n_experts: int = 3) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.emb_dim = int(emb_dim)
        self.n_experts = int(n_experts)
        if self.feat_dim <= 0 or self.emb_dim <= 0 or self.n_experts <= 0:
            raise ValueError("feat_dim, emb_dim and n_experts must be positive")
        self.user_tower = nn.Sequential(nn.Linear(feat_dim, 32), nn.SiLU(), nn.Linear(32, emb_dim))
        self.item_tower = nn.Sequential(nn.Linear(feat_dim, 32), nn.SiLU(), nn.Linear(32, emb_dim))
        # Concatenate raw features + tower embeddings + Hadamard dot for explicit cross learning.
        base_dim = feat_dim * 2 + emb_dim * 3
        self.base_dim = base_dim
        self.cross_w = nn.Linear(base_dim, base_dim)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(base_dim, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
                for _ in range(n_experts)
            ]
        )
        self.gate_ctr = nn.Linear(base_dim, n_experts)
        self.gate_uplift = nn.Linear(base_dim, n_experts)
        self.head_ctr = nn.Linear(24, 1)
        self.head_uplift = nn.Linear(24, 1)

    def forward(
        self, user_x: torch.Tensor, item_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return user embedding, item embedding and fused DCNv2-MMoE logits."""
        u_emb = F.normalize(self.user_tower(user_x), dim=-1)
        i_emb = F.normalize(self.item_tower(item_x), dim=-1)
        hadamard = u_emb * i_emb
        dot = hadamard.sum(dim=-1)
        x0 = torch.cat([user_x, item_x, u_emb, i_emb, hadamard], dim=-1)
        # Explicit DCNv2-style residual feature cross: x_1 = x_0 * (W x_0) + x_0
        crossed = x0 * torch.tanh(self.cross_w(x0)) + x0

        expert_outs = torch.stack([exp(crossed) for exp in self.experts], dim=1)  # (B, E, 24)
        w_ctr = F.softmax(self.gate_ctr(crossed), dim=-1).unsqueeze(-1)
        w_up = F.softmax(self.gate_uplift(crossed), dim=-1).unsqueeze(-1)
        h_ctr = (expert_outs * w_ctr).sum(dim=1)
        h_up = (expert_outs * w_up).sum(dim=1)
        return self.head_ctr(h_ctr).squeeze(-1), self.head_uplift(h_up).squeeze(-1), dot


def fit_temperature_scaling(
    logits: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    max_iter: int = 80,
    lr: float = 0.05,
) -> float:
    """Guo et al. post-hoc temperature scaling: minimize NLL of sigmoid(logit / T)."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(z) == 0 or z.shape != y.shape:
        raise ValueError("logits and labels must be non-empty and have equal length")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(y)):
        raise ValueError("logits and labels must be finite")
    log_temp = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([log_temp], lr=lr)
    z_t = torch.from_numpy(z)
    y_t = torch.from_numpy(y)
    for _ in range(max_iter):
        nll = F.binary_cross_entropy_with_logits(z_t / torch.exp(log_temp), y_t)
        opt.zero_grad()
        nll.backward()
        opt.step()
    return float(torch.exp(log_temp.detach()).clamp(min=0.05, max=20.0).item())


def apply_temperature_scaling(
    logits: Sequence[float] | np.ndarray, temperature: float
) -> np.ndarray:
    """Apply Guo temperature scaling and return calibrated probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    t = max(float(temperature), 1e-6)
    return 1.0 / (1.0 + np.exp(-np.clip(z / t, -60.0, 60.0)))


@dataclass(frozen=True)
class FunnelRankedItem:
    """Neural reranker output with funnel probabilities and weighted score."""

    item_id: int
    retrieval_score: float
    ctr_pred: float
    uplift_score: float
    combined_score: float
    source: str


class TwoStageFunnel:
    """Stage 1 TwoTowerRetriever top-K -> Stage 2 TwoTowerMMoERanker rerank.

    The Stage-1 candidate list (default top-100) is passed directly to the DCNv2-MMoE model.
    Unknown users or missing user features use the retriever's deterministic cold-start fallback.
    """

    def __init__(
        self,
        retriever: TwoTowerRetriever,
        ranker: TwoTowerMMoERanker,
        item_features: np.ndarray | None = None,
        *,
        temperature: float = 1.0,
    ) -> None:
        self.retriever = retriever
        self.ranker = ranker
        feats = (
            np.asarray(item_features, dtype=np.float32)
            if item_features is not None
            else retriever.item_embeddings.astype(np.float32)
        )
        if feats.ndim != 2 or feats.shape[0] != retriever.catalog_size:
            raise ValueError("item_features must have one row per catalog item")
        if feats.shape[1] != ranker.feat_dim:
            raise ValueError(
                f"item_features dimension {feats.shape[1]} != ranker feat_dim {ranker.feat_dim}"
            )
        if not np.all(np.isfinite(feats)):
            raise ValueError("item_features must contain finite values")
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        self.item_features = feats
        self.temperature = float(temperature)

    def rank(
        self,
        user_id: int,
        user_x: Sequence[float] | np.ndarray | None = None,
        *,
        item_uplifts: Sequence[float] | np.ndarray | None = None,
        top_k_retrieve: int = 100,
        top_n: int = 10,
        uplift_lambda: float = 0.35,
        exclude_item_ids: Iterable[int] | None = None,
    ) -> list[FunnelRankedItem]:
        """Rank catalog items through two-tower retrieval and the neural funnel model."""
        if not 0.0 <= uplift_lambda <= 1.0:
            raise ValueError("uplift_lambda must be in [0, 1]")
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        candidates: list[RetrievedItem] = self.retriever.retrieve_for_user(
            int(user_id), k=max(1, int(top_k_retrieve)), exclude_item_ids=exclude_item_ids
        )
        if not candidates:
            return []
        if user_x is None:
            u = np.zeros(self.ranker.feat_dim, dtype=np.float32)
        else:
            u = np.asarray(user_x, dtype=np.float32).reshape(-1)
            if u.shape[0] != self.ranker.feat_dim:
                raise ValueError(f"user_x must have dimension {self.ranker.feat_dim}")
            if not np.all(np.isfinite(u)):
                raise ValueError("user_x must contain finite values")
        cand_idx = np.asarray(
            [self.retriever.index_of(c.item_id) for c in candidates], dtype=np.int64
        )
        item_t = torch.from_numpy(self.item_features[cand_idx])
        user_t = torch.from_numpy(np.tile(u, (len(cand_idx), 1)))
        self.ranker.eval()
        with torch.no_grad():
            ctr_logits, uplift_pred, _ = self.ranker(user_t, item_t)
            ctr_probs = torch.sigmoid(ctr_logits / self.temperature).cpu().numpy()
            uplift_probs = uplift_pred.cpu().numpy()
        if item_uplifts is None:
            u_scores = np.asarray(uplift_probs, dtype=np.float64)
        else:
            up_all = np.asarray(item_uplifts, dtype=np.float64).reshape(-1)
            if len(up_all) != self.retriever.catalog_size:
                raise ValueError("item_uplifts must have one entry per catalog item")
            u_scores = up_all[cand_idx]
        combined = (1.0 - uplift_lambda) * ctr_probs + uplift_lambda * u_scores
        order = np.argsort(-combined, kind="stable")[: max(0, int(top_n))]
        return [
            FunnelRankedItem(
                item_id=int(candidates[int(pos)].item_id),
                retrieval_score=float(candidates[int(pos)].score),
                ctr_pred=float(ctr_probs[int(pos)]),
                uplift_score=float(u_scores[int(pos)]),
                combined_score=float(combined[int(pos)]),
                source=candidates[int(pos)].source,
            )
            for pos in order
        ]


@dataclass(frozen=True)
class NeuralRankerEval:
    """Offline neural reranker evaluation metrics."""

    ndcg_10: float
    baseline_cosine_ndcg_10: float
    ece_uncalibrated: float
    ece: float
    auuc: float
    temperature: float = 1.0


def train_and_evaluate_mmoe(epochs: int = 35, seed: int = 42) -> NeuralRankerEval:
    """Trains TwoTowerMMoERanker with mini-batch AdamW and evaluates against raw cosine baseline."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, d = 2000, 16
    u_raw = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    i_raw = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)

    # Shifted non-linear user-item cross signal (orthogonal to raw dot product).
    interaction = 2.6 * np.tanh(
        u_raw[:, 0] * i_raw[:, 4] - u_raw[:, 1] * i_raw[:, 5]
    ) + 1.4 * np.tanh(u_raw[:, 2] * i_raw[:, 6])
    ctr_prob = 1.0 / (1.0 + np.exp(-interaction))
    ctr_y = rng.binomial(1, ctr_prob).astype(np.float32)
    treat = rng.binomial(1, 0.5, size=n).astype(np.float32)
    true_cate = (0.8 + 1.2 * np.maximum(0.0, u_raw[:, 2] * i_raw[:, 3])).astype(np.float32)
    outcome_y = (interaction + true_cate * treat + rng.normal(0.0, 0.2, size=n)).astype(np.float32)

    split_tr = 1200
    split_cal = 1500
    model = TwoTowerMMoERanker(feat_dim=d, emb_dim=16, n_experts=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)

    ux_tr = torch.from_numpy(u_raw[:split_tr])
    ix_tr = torch.from_numpy(i_raw[:split_tr])
    y_ctr_tr = torch.from_numpy(ctr_y[:split_tr])
    y_cate_tr = torch.from_numpy(true_cate[:split_tr])

    batch_size = 256
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(split_tr)
        for start in range(0, split_tr, batch_size):
            b = perm[start : start + batch_size]
            ctr_logit, up_pred, _ = model(ux_tr[b], ix_tr[b])
            loss = F.binary_cross_entropy_with_logits(ctr_logit, y_ctr_tr[b]) + 0.5 * F.mse_loss(
                up_pred, y_cate_tr[b]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    # Post-hoc temperature scaling (Guo et al.) on held-out calibration slice.
    with torch.no_grad():
        cal_logits, _, _ = model(
            torch.from_numpy(u_raw[split_tr:split_cal]),
            torch.from_numpy(i_raw[split_tr:split_cal]),
        )
    temp = fit_temperature_scaling(
        cal_logits.numpy(), ctr_y[split_tr:split_cal], max_iter=80, lr=0.05
    )

    with torch.no_grad():
        ux_te = torch.from_numpy(u_raw[split_cal:])
        ix_te = torch.from_numpy(i_raw[split_cal:])
        ctr_logit_te, up_pred_te, _ = model(ux_te, ix_te)
        probs_raw = torch.sigmoid(ctr_logit_te).numpy()
        probs = apply_temperature_scaling(ctr_logit_te.numpy(), temp)
        preds_up = up_pred_te.numpy()

    rel_true = ctr_prob[split_cal:]
    mmoe_order = np.argsort(-probs)
    raw_cos = np.sum(u_raw[split_cal:] * i_raw[split_cal:], axis=1)
    cos_order = np.argsort(-raw_cos)

    y_te_int = ctr_y[split_cal:].astype(int)
    return NeuralRankerEval(
        ndcg_10=ndcg_at_k(rel_true[mmoe_order], k=10),
        baseline_cosine_ndcg_10=ndcg_at_k(rel_true[cos_order], k=10),
        ece_uncalibrated=expected_calibration_error(probs_raw, y_te_int),
        ece=expected_calibration_error(probs, y_te_int),
        auuc=uplift_auuc(treat[split_cal:], outcome_y[split_cal:], preds_up),
        temperature=round(temp, 4),
    )
