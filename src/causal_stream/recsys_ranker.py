"""Two-Stage RecSys + Causal Policy Ranker with NDCG@K, ECE Calibration & IPS Evals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RankedItem:
    item_id: int
    retrieval_score: float
    ctr_pred: float
    uplift_score: float
    combined_score: float


class TwoStageCausalRanker:
    """Stage-1 ANN Vector Retrieval -> Stage-2 Multi-Task CTR + Uplift Ranker -> MMR Re-ranker."""

    def __init__(self, item_embeddings: np.ndarray, ctr_weights: np.ndarray | None = None) -> None:
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        self.item_embs = item_embeddings / np.maximum(1e-8, norms)
        dim = item_embeddings.shape[1]
        self.ctr_weights = ctr_weights if ctr_weights is not None else np.linspace(0.2, 0.8, dim)

    def rank(
        self,
        user_emb: np.ndarray,
        item_uplifts: np.ndarray,
        top_k_retrieve: int = 50,
        top_n_final: int = 10,
        uplift_lambda: float = 0.35,
        mmr_diversity: float = 0.15,
    ) -> list[RankedItem]:
        u = user_emb / max(1e-8, float(np.linalg.norm(user_emb)))
        sims = self.item_embs @ u
        cand_idx = np.argsort(-sims)[:top_k_retrieve]

        logits = (self.item_embs[cand_idx] * u) @ self.ctr_weights
        ctrs = 1.0 / (1.0 + np.exp(-logits))
        uplifts = item_uplifts[cand_idx]
        base_scores = (1.0 - uplift_lambda) * ctrs + uplift_lambda * uplifts

        # Stage-3 Maximal Marginal Relevance (MMR) diversity re-ranking.
        selected: list[int] = []
        remaining = list(range(len(cand_idx)))
        while remaining and len(selected) < top_n_final:
            best_pos = remaining[0]
            best_val = -1e9
            for pos in remaining:
                div_pen = 0.0
                if selected:
                    sel_embs = self.item_embs[cand_idx[selected]]
                    div_pen = float(np.max(sel_embs @ self.item_embs[cand_idx[pos]]))
                mmr_val = float(base_scores[pos]) - mmr_diversity * div_pen
                if mmr_val > best_val:
                    best_val = mmr_val
                    best_pos = pos
            selected.append(best_pos)
            remaining.remove(best_pos)

        return [
            RankedItem(
                item_id=int(cand_idx[p]),
                retrieval_score=round(float(sims[cand_idx[p]]), 4),
                ctr_pred=round(float(ctrs[p]), 4),
                uplift_score=round(float(uplifts[p]), 4),
                combined_score=round(float(base_scores[p]), 4),
            )
            for p in selected
        ]


def ndcg_at_k(relevances: Sequence[float], k: int = 10) -> float:
    all_rel = np.asarray(relevances, dtype=float)
    if len(all_rel) == 0:
        return 0.0
    rel = all_rel[:k]
    discounts = np.log2(np.arange(2, len(rel) + 2))
    dcg = float(np.sum(rel / discounts))
    ideal = np.sort(all_rel)[::-1][: len(rel)]
    idcg = float(np.sum(ideal / discounts))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], n_bins: int = 10
) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(y[mask])) - float(np.mean(p[mask]))
            )
    return round(ece, 4)


def inverse_propensity_score(
    rewards: Sequence[float], propensities: Sequence[float], clip_min: float = 0.05
) -> float:
    r = np.asarray(rewards, dtype=float)
    p = np.clip(np.asarray(propensities, dtype=float), clip_min, 1.0)
    return round(float(np.mean(r / p)), 4)


def doubly_robust_policy_value(
    rewards: Sequence[float],
    propensities: Sequence[float],
    predicted_rewards: Sequence[float],
    action_match: Sequence[float] | None = None,
    clip_min: float = 0.05,
) -> float:
    """Doubly-Robust Off-Policy Estimator (DR-OPE) combining DM baseline + clipped IPS residual."""
    r = np.asarray(rewards, dtype=float)
    r_hat = np.asarray(predicted_rewards, dtype=float)
    p = np.clip(np.asarray(propensities, dtype=float), clip_min, 1.0)
    indicator = (
        np.ones_like(r, dtype=float)
        if action_match is None
        else np.asarray(action_match, dtype=float)
    )
    dr = r_hat + (indicator / p) * (r - r_hat)
    return round(float(np.mean(dr)), 4)
