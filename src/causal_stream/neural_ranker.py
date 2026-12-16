"""PyTorch Two-Tower + Cross-Network (DCNv2) + Multi-Gate Mixture-of-Experts (MMoE) Ranker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_dml import uplift_auuc
from .recsys_ranker import expected_calibration_error, ndcg_at_k


class TwoTowerMMoERanker(nn.Module):
    """Two-Tower embeddings + DCN-style explicit feature cross + MMoE heads for (CTR, Uplift)."""

    def __init__(self, feat_dim: int = 16, emb_dim: int = 16, n_experts: int = 3) -> None:
        super().__init__()
        self.user_tower = nn.Sequential(nn.Linear(feat_dim, 32), nn.SiLU(), nn.Linear(32, emb_dim))
        self.item_tower = nn.Sequential(nn.Linear(feat_dim, 32), nn.SiLU(), nn.Linear(32, emb_dim))
        # Concatenate raw features + tower embeddings + Hadamard dot for explicit cross learning.
        base_dim = feat_dim * 2 + emb_dim * 3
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


@dataclass(frozen=True)
class NeuralRankerEval:
    ndcg_10: float
    baseline_cosine_ndcg_10: float
    ece_uncalibrated: float
    ece: float
    auuc: float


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
    # Post-hoc temperature scaling (Guo et al.) on held-out calibration slice prevents logit overconfidence.
    with torch.no_grad():
        cal_logits, _, _ = model(
            torch.from_numpy(u_raw[split_tr:split_cal]),
            torch.from_numpy(i_raw[split_tr:split_cal]),
        )
    y_cal = torch.from_numpy(ctr_y[split_tr:split_cal])
    log_temp = nn.Parameter(torch.zeros(1))
    cal_opt = torch.optim.Adam([log_temp], lr=0.05)
    for _ in range(80):
        scaled = cal_logits / torch.exp(log_temp)
        nll = F.binary_cross_entropy_with_logits(scaled, y_cal)
        cal_opt.zero_grad()
        nll.backward()
        cal_opt.step()
    temp = float(torch.exp(log_temp).detach().item())

    with torch.no_grad():
        ux_te = torch.from_numpy(u_raw[split_cal:])
        ix_te = torch.from_numpy(i_raw[split_cal:])
        ctr_logit_te, up_pred_te, _ = model(ux_te, ix_te)
        probs_raw = torch.sigmoid(ctr_logit_te).numpy()
        probs = torch.sigmoid(ctr_logit_te / max(0.1, temp)).numpy()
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
    )
