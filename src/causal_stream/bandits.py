"""Contextual exploration bandits (LinUCB, Thompson Sampling) with exact propensity logging."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .retrieval import project_probabilities_with_floor


@dataclass(frozen=True)
class SlateDecision:
    """Selected slate with exact per-item propensities and policy scores."""

    slate: list[int]
    propensities: list[float]
    scores: list[float]
    policy: str


def _softmax(values: np.ndarray, temperature: float) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return np.asarray([], dtype=np.float64)
    t = max(float(temperature), 1e-6)
    z = (v - float(np.max(v))) / t
    exp = np.exp(np.clip(z, -60.0, 60.0))
    return exp / exp.sum()


def _validate_p_min(p_min: float) -> float:
    if not np.isfinite(p_min) or not 0.0 < p_min <= 1.0:
        raise ValueError("p_min must be finite and in (0, 1]")
    return float(p_min)


def _sample_slate(
    scores: np.ndarray,
    arm_ids: Sequence[int],
    k: int,
    *,
    p_min: float,
    temperature: float,
    rng: np.random.Generator,
    policy: str,
) -> SlateDecision:
    """Sequential sampling without replacement.

    Each logged propensity is the exact conditional probability p(a_t | x, a_<t) after the
    positivity floor is applied, so every propensity is finite, positive and >= p_min (or 1/N
    when p_min exceeds the uniform limit for the remaining arm count).
    """
    n = len(arm_ids)
    if k <= 0 or n == 0:
        return SlateDecision([], [], [], policy)
    k_eff = min(int(k), n)
    remaining = list(range(n))
    slate: list[int] = []
    propensities: list[float] = []
    selected_scores: list[float] = []
    for _ in range(k_eff):
        rem_scores = np.asarray(scores[remaining], dtype=np.float64)
        probs = project_probabilities_with_floor(_softmax(rem_scores, temperature), p_min)
        choice_pos = int(rng.choice(len(remaining), p=probs))
        chosen = remaining.pop(choice_pos)
        slate.append(int(arm_ids[chosen]))
        propensities.append(float(probs[choice_pos]))
        selected_scores.append(float(scores[chosen]))
    return SlateDecision(
        slate=slate,
        propensities=propensities,
        scores=selected_scores,
        policy=policy,
    )


class _LinearBanditBase:
    def __init__(
        self,
        arm_ids: Sequence[int],
        context_dim: int,
        *,
        p_min: float = 0.02,
        temperature: float = 0.25,
        seed: int = 42,
    ) -> None:
        if context_dim <= 0:
            raise ValueError("context_dim must be positive")
        ids = [int(a) for a in arm_ids]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("arm_ids must be a non-empty list of unique integers")
        self.arm_ids = ids
        self.arm_index = {arm: i for i, arm in enumerate(ids)}
        self.context_dim = int(context_dim)
        self.p_min = _validate_p_min(p_min)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self._A = np.stack([np.eye(self.context_dim) for _ in ids]).astype(np.float64)
        self._b = np.zeros((len(ids), self.context_dim), dtype=np.float64)
        self._A_inv = np.stack([np.eye(self.context_dim) for _ in ids]).astype(np.float64)

    def _check_context(self, context: Sequence[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.context_dim:
            raise ValueError(f"context must have dimension {self.context_dim}")
        if not np.all(np.isfinite(x)):
            raise ValueError("context must contain finite values")
        return x

    def _eligible_indices(self, available_arms: Iterable[int] | None) -> list[int]:
        if available_arms is None:
            return list(range(len(self.arm_ids)))
        idx = []
        seen = set()
        for arm in available_arms:
            if arm in self.arm_index and arm not in seen:
                idx.append(self.arm_index[arm])
                seen.add(arm)
        return idx

    def update(self, arm_id: int, context: Sequence[float] | np.ndarray, reward: float) -> None:
        """Update one arm's ridge statistics with an observed reward."""
        if arm_id not in self.arm_index:
            raise ValueError(f"Unknown arm_id {arm_id}")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        x = self._check_context(context)
        i = self.arm_index[arm_id]
        self._A[i] += np.outer(x, x)
        self._b[i] += float(reward) * x
        self._A_inv[i] = np.linalg.inv(self._A[i])

    def _scores(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def select_slate(
        self,
        context: Sequence[float] | np.ndarray,
        k: int,
        available_arms: Iterable[int] | None = None,
    ) -> SlateDecision:
        """Sample an ordered slate and return exact conditional propensities."""
        x = self._check_context(context)
        eligible = self._eligible_indices(available_arms)
        if not eligible or k <= 0:
            return SlateDecision([], [], [], self.policy_name)
        all_scores = self._scores(x)
        sub_scores = all_scores[eligible]
        sub_arms = [self.arm_ids[i] for i in eligible]
        return _sample_slate(
            sub_scores,
            sub_arms,
            k,
            p_min=self.p_min,
            temperature=self.temperature,
            rng=self.rng,
            policy=self.policy_name,
        )

    @property
    def policy_name(self) -> str:  # pragma: no cover - interface
        """Identifier recorded in decision logs for this policy."""
        raise NotImplementedError


class LinUCB(_LinearBanditBase):
    """Disjoint linear UCB with a softmax sampling layer and logged propensities."""

    policy_name = "linucb"

    def __init__(
        self,
        arm_ids: Sequence[int],
        context_dim: int,
        *,
        alpha: float = 0.5,
        p_min: float = 0.02,
        temperature: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__(arm_ids, context_dim, p_min=p_min, temperature=temperature, seed=seed)
        if alpha < 0.0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)

    def _scores(self, x: np.ndarray) -> np.ndarray:
        mean = self._A_inv @ self._b[:, :, None]
        mean = mean[:, :, 0] @ x
        # x^T A^-1 x for every arm.
        variances = np.einsum("d,adk,k->a", x, self._A_inv, x)
        return mean + self.alpha * np.sqrt(np.maximum(0.0, variances))


class ThompsonSampling(_LinearBanditBase):
    """Bayesian linear Thompson Sampling with exact posterior sampling and logged propensities."""

    policy_name = "thompson"

    def __init__(
        self,
        arm_ids: Sequence[int],
        context_dim: int,
        *,
        noise_variance: float = 0.25,
        p_min: float = 0.02,
        temperature: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__(arm_ids, context_dim, p_min=p_min, temperature=temperature, seed=seed)
        if noise_variance <= 0.0:
            raise ValueError("noise_variance must be positive")
        self.noise_variance = float(noise_variance)

    def _scores(self, x: np.ndarray) -> np.ndarray:
        sampled = np.empty(len(self.arm_ids), dtype=np.float64)
        for i in range(len(self.arm_ids)):
            mean = self._A_inv[i] @ self._b[i]
            cov = self.noise_variance * self._A_inv[i]
            theta = self.rng.multivariate_normal(mean, cov)
            sampled[i] = float(theta @ x)
        return sampled


@dataclass
class ExplorationLogRecord:
    """Logged slate decision with propensities, scores and joined rewards."""

    decision_id: str
    tenant_id: str
    timestamp: float
    policy: str
    context: list[float]
    slate: list[int]
    propensities: list[float]
    scores: list[float]
    rewards: dict[int, float] = field(default_factory=dict)
    reward_timestamps: dict[int, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    joint_propensity: float = 0.0
    joint_log_propensity: float = 0.0
    logging_policy: str | None = None
    logging_policy_version: int = 1
    eligible_candidates: list[int] = field(default_factory=list)
    feature_contract_hash: str | None = None
    model_version: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize the record for APIs and audit inspection."""
        return {
            "decision_id": self.decision_id,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "policy": self.policy,
            "logging_policy": self.logging_policy or self.policy,
            "logging_policy_version": self.logging_policy_version,
            "context": list(self.context),
            "slate": list(self.slate),
            "propensities": list(self.propensities),
            "joint_propensity": self.joint_propensity,
            "joint_log_propensity": self.joint_log_propensity,
            "scores": list(self.scores),
            "eligible_candidates": list(self.eligible_candidates),
            "feature_contract_hash": self.feature_contract_hash,
            "model_version": self.model_version,
            "rewards": {str(k): float(v) for k, v in self.rewards.items()},
            "reward_timestamps": {str(k): float(v) for k, v in self.reward_timestamps.items()},
            "metadata": dict(self.metadata),
        }


class OnlineExplorationLogger:
    """Thread-safe, bounded logger that stores exact p(a|x) for every selected slate item."""

    def __init__(self, max_records: int = 100_000) -> None:
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        self._records: dict[str, ExplorationLogRecord] = {}
        self._order: deque[str] = deque()
        # Insertion-ordered ids of records with at least one observed reward, so
        # live personalization can read reward evidence without scanning every
        # logged impression ever served.
        self._rewarded_ids: dict[str, None] = {}
        self._max_records = int(max_records)
        self._lock = threading.RLock()
        self._dropped = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def dropped(self) -> int:
        """Number of oldest records evicted by the bounded buffer."""
        with self._lock:
            return self._dropped

    def log_decision(
        self,
        decision_id: str,
        tenant_id: str,
        context: Sequence[float] | np.ndarray,
        decision: SlateDecision,
        *,
        timestamp: float | None = None,
        p_min: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExplorationLogRecord:
        """Validate and store a decision before any rewards arrive."""
        if not decision_id:
            raise ValueError("decision_id must not be empty")
        if len(decision.slate) != len(decision.propensities):
            raise ValueError("slate and propensities must have equal lengths")
        props = np.asarray(decision.propensities, dtype=np.float64)
        if props.ndim != 1 or not np.all(np.isfinite(props)) or np.any(props <= 0.0):
            raise ValueError("propensities must be finite and strictly positive")
        if np.any(props > 1.0 + 1e-12):
            raise ValueError("propensities must be <= 1")
        floor = 0.0 if p_min is None else _validate_p_min(p_min)
        if floor > 0.0 and np.any(props < floor - 1e-9):
            raise ValueError(f"propensity below p_min={floor}")
        ctx = np.asarray(context, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(ctx)):
            raise ValueError("context must be finite")
        ts = float(time.time() if timestamp is None else timestamp)
        meta = dict(metadata or {})
        eligible_raw = meta.get("eligible_candidates", [])
        eligible = [int(x) for x in eligible_raw] if isinstance(eligible_raw, (list, tuple)) else []
        joint_propensity = float(np.prod(props)) if len(props) else 0.0
        joint_log_propensity = float(np.sum(np.log(props))) if len(props) else 0.0
        version_raw = meta.get("logging_policy_version", 1)
        logging_policy_version = int(version_raw) if isinstance(version_raw, (int, float)) else 1
        feature_hash = meta.get("feature_contract_hash")
        model_version = meta.get("model_version")
        record = ExplorationLogRecord(
            decision_id=str(decision_id),
            tenant_id=str(tenant_id),
            timestamp=ts,
            policy=decision.policy,
            context=[float(v) for v in ctx],
            slate=[int(a) for a in decision.slate],
            propensities=[float(p) for p in decision.propensities],
            scores=[float(s) for s in decision.scores],
            metadata=meta,
            joint_propensity=joint_propensity,
            joint_log_propensity=joint_log_propensity,
            logging_policy=str(meta.get("logging_policy") or decision.policy),
            logging_policy_version=logging_policy_version,
            eligible_candidates=eligible,
            feature_contract_hash=None if feature_hash is None else str(feature_hash),
            model_version=None if model_version is None else str(model_version),
        )
        with self._lock:
            if record.decision_id in self._records:
                raise ValueError(f"Duplicate decision_id {record.decision_id}")
            while len(self._order) >= self._max_records:
                old = self._order.popleft()
                if old in self._records:
                    del self._records[old]
                    self._rewarded_ids.pop(old, None)
                    self._dropped += 1
            self._records[record.decision_id] = record
            self._order.append(record.decision_id)
        return record

    def log_reward(
        self,
        decision_id: str,
        item_id: int,
        reward: float,
        *,
        timestamp: float | None = None,
    ) -> None:
        """Attach one observed reward and its arrival time to a logged slate item."""
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        reward_ts = time.time() if timestamp is None else float(timestamp)
        if not np.isfinite(reward_ts):
            raise ValueError("reward timestamp must be finite")
        with self._lock:
            rec = self._records.get(decision_id)
            if rec is None:
                raise KeyError(f"Unknown decision_id {decision_id}")
            if int(item_id) not in rec.slate:
                raise ValueError("item_id is not part of the logged slate")
            rec.rewards[int(item_id)] = float(reward)
            rec.reward_timestamps[int(item_id)] = reward_ts
            self._rewarded_ids.setdefault(decision_id, None)

    def get(self, decision_id: str) -> ExplorationLogRecord | None:
        """Return a logged decision by id, or None when absent."""
        with self._lock:
            return self._records.get(decision_id)

    def records(
        self, tenant_id: str | None = None, limit: int | None = None
    ) -> list[ExplorationLogRecord]:
        """Return decisions in timestamp order, optionally filtered by tenant and limit."""
        with self._lock:
            items = [
                rec
                for rec in self._records.values()
                if tenant_id is None or rec.tenant_id == tenant_id
            ]
            items.sort(key=lambda r: r.timestamp)
            if limit is not None:
                items = items[-limit:]
            return list(items)

    def rewarded_records(self, tenant_id: str | None = None) -> list[ExplorationLogRecord]:
        """Return records with at least one joined reward, in timestamp order."""
        with self._lock:
            items = [
                self._records[decision_id]
                for decision_id in self._rewarded_ids
                if decision_id in self._records
                and (tenant_id is None or self._records[decision_id].tenant_id == tenant_id)
            ]
            items.sort(key=lambda rec: rec.timestamp)
            return items

    def export_rows(self, tenant_id: str) -> list[dict[str, Any]]:
        """Flatten logged decisions into reward / propensity / decision-time prediction rows.

        Rows use the exact ordered-slate OPE contract when the ranker records target and
        baseline slate ids: ``propensity`` is the joint behaviour probability of the logged
        ordered slate (the product of conditional per-position propensities, also exposed as
        ``joint_propensity``), ``position_propensity`` keeps the conditional per-position
        value, and ``action_match``/``baseline_action_match`` are 1 only when the complete
        logged ordered slate equals that policy's ordered top-k slate. This keeps item-level
        estimators coherent for stochastic logging: their row average is the slate-level
        IPS/DR estimator over complete slates. ``predicted_reward`` and
        ``logged_predicted_reward`` are the decision-time per-item logged-action predictions;
        ``target_predicted_reward`` is the policy's mean top-k direct value repeated per row.
        No value is ever taken from the later reward. Incomplete slates are flagged
        ``slate_reward_complete=False`` and decisions marked fallback are flagged
        ``ope_eligible=False``; callers should exclude ineligible rows. Without decision-time
        predictions values default to 0.0 instead of leaking the outcome.
        """

        def _finite_or(value: Any) -> float | None:
            if value is None or isinstance(value, bool):
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if np.isfinite(number) else None

        def _item_value(raw: Any, idx: int) -> float | None:
            if isinstance(raw, (list, tuple)):
                return _finite_or(raw[idx]) if idx < len(raw) else None
            return _finite_or(raw)

        rows: list[dict[str, Any]] = []
        for rec in self.records(tenant_id=tenant_id):
            predicted = rec.metadata.get("predicted_rewards")
            predicted_list = list(predicted) if isinstance(predicted, (list, tuple)) else []
            target_direct_raw = rec.metadata.get("target_predicted_rewards")
            logged_pred_raw = rec.metadata.get("logged_predicted_rewards", predicted)
            match_raw = rec.metadata.get("target_action_match", 0.0)
            baseline_pred_raw = rec.metadata.get("baseline_predicted_rewards")
            baseline_target_raw = rec.metadata.get("baseline_target_predicted_rewards")
            baseline_logged_raw = rec.metadata.get(
                "baseline_logged_predicted_rewards", baseline_pred_raw
            )
            baseline_match_raw = rec.metadata.get("baseline_action_match")
            target_slate_raw = rec.metadata.get("target_slate_items")
            baseline_slate_raw = rec.metadata.get("baseline_slate_items")
            target_slate = (
                [int(value) for value in target_slate_raw]
                if isinstance(target_slate_raw, (list, tuple)) and target_slate_raw
                else None
            )
            baseline_slate = (
                [int(value) for value in baseline_slate_raw]
                if isinstance(baseline_slate_raw, (list, tuple)) and baseline_slate_raw
                else None
            )
            logged_slate = [int(value) for value in rec.slate]
            complete_slate = all(item_id in rec.rewards for item_id in logged_slate)
            fallback = bool(rec.metadata.get("fallback", False))
            # Without recorded target/base slate ids the ordered-slate identity cannot be
            # established, so the row is conservatively ineligible rather than approximated
            # with an incoherent per-position weight.
            target_slate_match = (
                1.0
                if target_slate is not None and logged_slate == target_slate and complete_slate
                else 0.0
            )
            baseline_slate_match = (
                1.0
                if baseline_slate is not None and logged_slate == baseline_slate and complete_slate
                else 0.0
            )
            ope_eligible = not fallback and complete_slate and target_slate is not None
            for idx, (item_id, prop) in enumerate(zip(rec.slate, rec.propensities, strict=True)):
                if item_id not in rec.rewards:
                    continue
                reward = rec.rewards[item_id]
                pred_value = _finite_or(predicted_list[idx]) if idx < len(predicted_list) else None
                logged_pred_value = _item_value(logged_pred_raw, idx)
                target_direct_value = _item_value(target_direct_raw, idx)
                match_value = _item_value(match_raw, idx)
                baseline_pred = _item_value(baseline_pred_raw, idx)
                baseline_logged = _item_value(baseline_logged_raw, idx)
                baseline_target = _item_value(baseline_target_raw, idx)
                baseline_match = _item_value(baseline_match_raw, idx)
                rows.append(
                    {
                        "decision_id": rec.decision_id,
                        "item_id": item_id,
                        "position": idx,
                        "variant": rec.metadata.get("variant"),
                        "logging_policy": rec.logging_policy or rec.policy,
                        "logging_policy_id": rec.metadata.get("logging_policy_id"),
                        "logging_policy_version": rec.logging_policy_version,
                        "policy_config_hash": rec.metadata.get("policy_config_hash"),
                        "target_policy_name": rec.metadata.get("target_policy_name"),
                        "baseline_policy_name": rec.metadata.get("baseline_policy_name"),
                        "reward": reward,
                        "reward_timestamp": rec.reward_timestamps.get(item_id),
                        "propensity": rec.joint_propensity,
                        "position_propensity": prop,
                        "joint_propensity": rec.joint_propensity,
                        "joint_log_propensity": rec.joint_log_propensity,
                        "predicted_reward": 0.0 if pred_value is None else pred_value,
                        "logged_predicted_reward": logged_pred_value,
                        "target_predicted_reward": target_direct_value,
                        "action_match": target_slate_match,
                        "target_position_action_match": 0.0 if match_value is None else match_value,
                        "baseline_predicted_reward": baseline_pred,
                        "baseline_logged_predicted_reward": baseline_logged,
                        "baseline_target_predicted_reward": baseline_target,
                        "baseline_action_match": baseline_slate_match,
                        "baseline_position_action_match": 0.0
                        if baseline_match is None
                        else baseline_match,
                        "slate_reward_complete": complete_slate,
                        "ope_eligible": ope_eligible,
                        "fallback": fallback,
                        "score": rec.scores[idx] if idx < len(rec.scores) else 0.0,
                        "feature_contract_hash": rec.feature_contract_hash,
                        "model_version": rec.model_version,
                        "eligible_candidate_count": len(rec.eligible_candidates),
                        "timestamp": rec.timestamp,
                    }
                )
        return rows


def validate_propensities(
    propensities: Sequence[float] | np.ndarray,
    *,
    name: str = "propensities",
) -> np.ndarray:
    """Fail closed on invalid logged propensities and return a float64 array.

    Accepts a finite non-empty vector or rectangular array with every entry in
    ``(0, 1]``. Non-finite values, zeros, negative values, values above one and
    empty input raise :class:`ValueError`.
    """
    try:
        values = np.asarray(propensities, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if values.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    if np.any(values <= 0.0) or np.any(values > 1.0 + 1e-12):
        raise ValueError(f"{name} must be in (0, 1]")
    return values


def validate_action_distribution(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    name: str = "action_distribution",
    atol: float = 1e-6,
) -> np.ndarray:
    """Validate a finite non-negative action distribution with unit row sums."""
    if isinstance(atol, bool) or not np.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol must be finite and positive")
    try:
        matrix = np.asarray(probabilities, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 2-D matrix") from exc
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite")
    if np.any(matrix < 0.0) or np.any(matrix > 1.0 + 1e-12):
        raise ValueError(f"{name} entries must be in [0, 1]")
    row_sums = matrix.sum(axis=1)
    if np.any(np.abs(row_sums - 1.0) > atol):
        raise ValueError(f"{name} rows must sum to 1 within {atol}")
    if np.any(np.all(matrix <= 0.0, axis=1)):
        raise ValueError(f"{name} rows must have non-zero support")
    return matrix


def binary_calibration_diagnostics(
    predicted_probabilities: Sequence[float] | np.ndarray,
    outcomes: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    clip_min: float = 1e-6,
    clip_max: float = 1.0 - 1e-6,
) -> dict[str, Any]:
    """Return Brier, log loss, ECE and MCE for binary probability predictions."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError("n_bins must be an integer >= 1")
    if not (np.isfinite(clip_min) and np.isfinite(clip_max) and 0.0 < clip_min < clip_max < 1.0):
        raise ValueError("clip bounds must satisfy 0 < clip_min < clip_max < 1")
    probs = np.asarray(predicted_probabilities, dtype=np.float64).reshape(-1)
    obs = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    if probs.size == 0 or probs.shape != obs.shape:
        raise ValueError("predicted_probabilities and outcomes must be non-empty and equal length")
    if not np.all(np.isfinite(probs)) or not np.all(np.isfinite(obs)):
        raise ValueError("predicted_probabilities and outcomes must be finite")
    if np.any(probs < 0.0) or np.any(probs > 1.0 + 1e-12):
        raise ValueError("predicted_probabilities must be in [0, 1]")
    if np.any((obs != 0.0) & (obs != 1.0)):
        raise ValueError("outcomes must be binary 0/1 values")
    probs = np.clip(probs, 0.0, 1.0)
    clipped = np.clip(probs, clip_min, clip_max)
    brier = float(np.mean((probs - obs) ** 2))
    log_loss = float(-np.mean(obs * np.log(clipped) + (1.0 - obs) * np.log(1.0 - clipped)))
    # Equal-frequency (quantile) bins; ties share bins by sorted index.
    order = np.argsort(probs, kind="stable")
    bin_rows: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    n = len(probs)
    splits = np.array_split(order, min(int(n_bins), n))
    for indices in splits:
        if indices.size == 0:
            continue
        bin_prob = float(np.mean(probs[indices]))
        bin_obs = float(np.mean(obs[indices]))
        gap = abs(bin_prob - bin_obs)
        weight = float(indices.size / n)
        ece += weight * gap
        mce = max(mce, gap)
        bin_rows.append(
            {
                "count": int(indices.size),
                "mean_predicted": round(bin_prob, 6),
                "observed_rate": round(bin_obs, 6),
                "abs_gap": round(gap, 6),
            }
        )
    warnings: list[str] = []
    if n < 30:
        warnings.append(
            "fewer than 30 calibration observations; calibration estimates are unstable"
        )
    return {
        "n": int(n),
        "brier": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "mean_predicted": round(float(np.mean(probs)), 6),
        "observed_rate": round(float(np.mean(obs)), 6),
        "n_bins": len(bin_rows),
        "bins": bin_rows,
        "warnings": warnings,
    }


def propensity_overlap_diagnostics(
    propensities: Sequence[float] | np.ndarray,
    *,
    indicator: Sequence[float] | np.ndarray | None = None,
    clip_min: float = 0.01,
    clip_max: float = 1.0,
    overlap_floor: float = 0.05,
    ess_fraction_min: float = 0.1,
    max_weight_threshold: float = 100.0,
    strict: bool = False,
) -> dict[str, Any]:
    """Compute overlap, ESS, weight and clipping diagnostics; optionally fail closed.

    ``indicator`` is the target-policy action probability/match per row (default
    ones). Importance weights are ``indicator / clip(propensity, clip_min, clip_max)``.
    ``status`` is ``fail`` when the ESS fraction is below ``ess_fraction_min`` or
    no row with positive indicator has propensity at or above ``overlap_floor``;
    otherwise ``warning`` when any diagnostic warning is present. With ``strict=True``
    a ``fail`` status raises :class:`ValueError` instead of returning diagnostics.
    """
    raw_p = validate_propensities(propensities).reshape(-1)
    n = raw_p.size
    if indicator is None:
        ind = np.ones(n, dtype=np.float64)
    else:
        ind = np.asarray(indicator, dtype=np.float64).reshape(-1)
        if ind.shape != raw_p.shape:
            raise ValueError("indicator must match propensities length")
        if not np.all(np.isfinite(ind)) or np.any(ind < 0.0) or np.any(ind > 1.0):
            raise ValueError("indicator must be finite and in [0, 1]")
    if not (np.isfinite(clip_min) and np.isfinite(clip_max) and 0.0 < clip_min <= clip_max <= 1.0):
        raise ValueError("require 0 < clip_min <= clip_max <= 1")
    if not np.isfinite(overlap_floor) or not 0.0 < overlap_floor <= 1.0:
        raise ValueError("overlap_floor must be finite in (0, 1]")
    if not np.isfinite(ess_fraction_min) or not 0.0 <= ess_fraction_min <= 1.0:
        raise ValueError("ess_fraction_min must be finite in [0, 1]")
    if not np.isfinite(max_weight_threshold) or max_weight_threshold <= 0.0:
        raise ValueError("max_weight_threshold must be finite and positive")
    clipped_p = np.clip(raw_p, clip_min, clip_max)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        weights = ind / clipped_p
        raw_weights = ind / raw_p
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(raw_weights)):
        raise ValueError("importance weights are not finite; raise clip_min")
    w_sq = float(np.sum(weights * weights))
    w_sum = float(np.sum(weights))
    ess = float((w_sum * w_sum) / w_sq) if w_sq > 1e-15 else 0.0
    ess_fraction = float(ess / n) if n else 0.0
    active = ind > 0.0
    overlap_fraction = float(np.mean(active & (raw_p >= overlap_floor)))
    support_violations = int(np.sum(active & (raw_p < overlap_floor)))
    clipped_fraction = float(np.mean((raw_p < clip_min) | (raw_p > clip_max)))
    floor_violation_fraction = float(np.mean(raw_p < overlap_floor))
    max_weight_raw = float(np.max(raw_weights))
    max_weight_clipped = float(np.max(weights))
    warnings: list[str] = []
    fail_reasons: list[str] = []
    if clipped_fraction > 0.0:
        warnings.append(
            f"importance weights were clipped for {clipped_fraction:.1%} of rows; "
            "this changes the estimand"
        )
    if support_violations > 0:
        warnings.append(
            f"{support_violations} rows have propensity below overlap_floor={overlap_floor} "
            "(weak overlap)"
        )
    if ess_fraction < ess_fraction_min:
        message = (
            f"low effective sample size: ESS fraction {ess_fraction:.3f} is below "
            f"{ess_fraction_min:.3f}"
        )
        warnings.append(message)
        fail_reasons.append(message)
    if active.any() and overlap_fraction <= 0.0:
        message = f"no positive-indicator row has propensity >= overlap_floor={overlap_floor}"
        warnings.append(message)
        fail_reasons.append(message)
    if max_weight_clipped > max_weight_threshold:
        warnings.append(
            f"large importance weight {max_weight_clipped:.1f} exceeds {max_weight_threshold:.1f}"
        )
    status = "fail" if fail_reasons else ("warning" if warnings else "ok")
    if strict and status == "fail":
        raise ValueError("propensity overlap check failed: " + "; ".join(fail_reasons))
    return {
        "n": int(n),
        "clip_min": float(clip_min),
        "clip_max": float(clip_max),
        "overlap_floor": float(overlap_floor),
        "ess_fraction_min": float(ess_fraction_min),
        "max_weight_threshold": float(max_weight_threshold),
        "propensity_min": round(float(np.min(raw_p)), 8),
        "propensity_max": round(float(np.max(raw_p)), 8),
        "clipped_fraction": round(clipped_fraction, 6),
        "floor_violation_fraction": round(floor_violation_fraction, 6),
        "support_violations": support_violations,
        "overlap_fraction": round(overlap_fraction, 6),
        "max_weight_raw": round(max_weight_raw, 6),
        "max_weight_clipped": round(max_weight_clipped, 6),
        "ess": round(ess, 6),
        "ess_fraction": round(ess_fraction, 6),
        "status": status,
        "fail_reasons": fail_reasons,
        "warnings": warnings,
    }


def propensity_calibration_diagnostics(
    predicted_probabilities: Sequence[float] | np.ndarray,
    observed_action_match: Sequence[float] | np.ndarray,
    *,
    clip_min: float = 0.01,
    clip_max: float = 1.0,
    n_bins: int = 10,
    overlap_floor: float = 0.05,
    ess_fraction_min: float = 0.1,
    max_weight_threshold: float = 100.0,
    strict: bool = False,
) -> dict[str, Any]:
    """Combine probability calibration and importance-weight overlap diagnostics.

    ``predicted_probabilities`` are behaviour propensities or a propensity model's
    probabilities for the logged action; ``observed_action_match`` is the binary
    logged action indicator (or a fractional target-policy match). Calibration uses
    the unclipped predictions; clipped kinds are reported separately in ``overlap``.
    """
    calibration = binary_calibration_diagnostics(
        predicted_probabilities, observed_action_match, n_bins=n_bins
    )
    overlap = propensity_overlap_diagnostics(
        predicted_probabilities,
        indicator=observed_action_match,
        clip_min=clip_min,
        clip_max=clip_max,
        overlap_floor=overlap_floor,
        ess_fraction_min=ess_fraction_min,
        max_weight_threshold=max_weight_threshold,
        strict=strict,
    )
    warnings = list(calibration["warnings"]) + list(overlap["warnings"])
    return {
        "calibration": calibration,
        "overlap": overlap,
        "status": overlap["status"],
        "warnings": warnings,
    }
