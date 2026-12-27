"""Shadow-first rollout state machine with fail-closed promotion and instant rollback."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any


class RolloutStage(str, Enum):
    """Ordered rollout stages from shadow evaluation to full candidate traffic."""

    SHADOW = "shadow"
    CANARY_5 = "canary_5"
    CANARY_25 = "canary_25"
    PROD_100 = "prod_100"
    ROLLED_BACK = "rolled_back"


STAGE_ORDER: tuple[RolloutStage, ...] = (
    RolloutStage.SHADOW,
    RolloutStage.CANARY_5,
    RolloutStage.CANARY_25,
    RolloutStage.PROD_100,
)
STAGE_TRAFFIC: dict[RolloutStage, float] = {
    RolloutStage.SHADOW: 0.0,
    RolloutStage.CANARY_5: 0.05,
    RolloutStage.CANARY_25: 0.25,
    RolloutStage.PROD_100: 1.0,
    RolloutStage.ROLLED_BACK: 0.0,
}
NEXT_STAGE: dict[RolloutStage, RolloutStage | None] = {
    RolloutStage.SHADOW: RolloutStage.CANARY_5,
    RolloutStage.CANARY_5: RolloutStage.CANARY_25,
    RolloutStage.CANARY_25: RolloutStage.PROD_100,
    RolloutStage.PROD_100: None,
    RolloutStage.ROLLED_BACK: None,
}


class PromotionBlockedError(RuntimeError):
    """Raised when a rollout advance is attempted without a passing promotion gate."""


class InvalidRolloutTransition(ValueError):
    """Raised for unknown transitions or invalid target stages."""


@dataclass(frozen=True)
class RolloutTransition:
    """Immutable record of one rollout stage change."""

    from_stage: str
    to_stage: str
    timestamp: float
    reason: str
    actor: str
    gate_passed: bool | None = None
    report_id: str | None = None
    model_version: str | None = None
    serving_artifact_digest: str | None = None
    artifact_role: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize the rollout transition for API responses and audit history."""
        return {
            "from_stage": self.from_stage,
            "to_stage": self.to_stage,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "actor": self.actor,
            "gate_passed": self.gate_passed,
            "report_id": self.report_id,
            "model_version": self.model_version,
            "serving_artifact_digest": self.serving_artifact_digest,
            "artifact_role": self.artifact_role,
        }


class RolloutStateMachine:
    """Mandatory sequence: shadow -> canary_5 -> canary_25 -> prod_100.

    Every advance requires a passing gate object whose ``passed`` key is literally ``True``.
    Rollback is always allowed and instantly sends 100% of traffic to the baseline policy.
    """

    def __init__(
        self,
        *,
        baseline_policy: str = "baseline",
        candidate_policy: str | None = None,
        stage: RolloutStage = RolloutStage.SHADOW,
    ) -> None:
        self.baseline_policy = baseline_policy
        self.candidate_policy = candidate_policy
        self._stage = stage
        self._history: list[RolloutTransition] = []
        self._lock = threading.RLock()

    @property
    def stage(self) -> RolloutStage:
        """Return the current rollout stage."""
        with self._lock:
            return self._stage

    @property
    def traffic_fraction(self) -> float:
        """Return the candidate traffic share for the current stage."""
        return STAGE_TRAFFIC[self.stage]

    @property
    def next_stage(self) -> RolloutStage | None:
        """Return the next rollout stage, or None when fully rolled out."""
        return NEXT_STAGE[self.stage]

    @property
    def active_policy(self) -> str:
        """Return the candidate policy if registered, otherwise the baseline policy."""
        return self.candidate_policy or self.baseline_policy

    def history(self) -> list[dict[str, Any]]:
        """Return the rollout transition history in chronological order."""
        with self._lock:
            return [t.as_dict() for t in self._history]

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-ready snapshot of stage, policies, traffic and history."""
        with self._lock:
            return {
                "stage": self._stage.value,
                "traffic_fraction": STAGE_TRAFFIC[self._stage],
                "traffic_percent": round(STAGE_TRAFFIC[self._stage] * 100.0, 2),
                "baseline_policy": self.baseline_policy,
                "candidate_policy": self.candidate_policy,
                "next_stage": self.next_stage.value if self.next_stage else None,
                "can_advance": self.next_stage is not None and self.candidate_policy is not None,
                "history": self.history(),
            }

    def advance(
        self,
        *,
        gate: Any,
        reason: str,
        actor: str = "customer",
        timestamp: float | None = None,
    ) -> RolloutTransition:
        """Advance exactly one stage. Fails closed if the gate is missing or did not pass."""
        with self._lock:
            if self.candidate_policy is None:
                raise PromotionBlockedError("No candidate policy is registered")
            if not isinstance(gate, dict) or gate.get("passed") is not True:
                raise PromotionBlockedError(
                    "Promotion gate did not pass; all ESS, CI, refutation, ECE and spillover checks are required"
                )
            nxt = NEXT_STAGE.get(self._stage)
            if nxt is None:
                raise InvalidRolloutTransition(f"Cannot advance from {self._stage.value}")
            if self._stage == RolloutStage.ROLLED_BACK:
                raise InvalidRolloutTransition("Rolled-back policy requires reset to shadow first")
            transition = RolloutTransition(
                from_stage=self._stage.value,
                to_stage=nxt.value,
                timestamp=float(time.time() if timestamp is None else timestamp),
                reason=reason,
                actor=actor,
                gate_passed=True,
                report_id=gate.get("report_id"),
                model_version=gate.get("model_version"),
                serving_artifact_digest=gate.get("serving_artifact_digest"),
                artifact_role="candidate",
            )
            self._stage = nxt
            self._history.append(transition)
            return transition

    def rollback(
        self,
        *,
        reason: str,
        actor: str = "system",
        timestamp: float | None = None,
        model_version: str | None = None,
        serving_artifact_digest: str | None = None,
    ) -> RolloutTransition | None:
        """Move to rolled-back state and route all traffic to baseline."""
        with self._lock:
            if self._stage == RolloutStage.ROLLED_BACK:
                return None
            transition = RolloutTransition(
                from_stage=self._stage.value,
                to_stage=RolloutStage.ROLLED_BACK.value,
                timestamp=float(time.time() if timestamp is None else timestamp),
                reason=reason,
                actor=actor,
                gate_passed=None,
                model_version=model_version,
                serving_artifact_digest=serving_artifact_digest,
                artifact_role="baseline",
            )
            self._stage = RolloutStage.ROLLED_BACK
            self._history.append(transition)
            return transition

    def reset_to_shadow(
        self,
        *,
        reason: str,
        actor: str = "customer",
        model_version: str | None = None,
        serving_artifact_digest: str | None = None,
    ) -> RolloutTransition | None:
        """Reset a rolled-back experiment to shadow with fresh history."""
        with self._lock:
            if self._stage == RolloutStage.SHADOW:
                return None
            transition = RolloutTransition(
                from_stage=self._stage.value,
                to_stage=RolloutStage.SHADOW.value,
                timestamp=float(time.time()),
                reason=reason,
                actor=actor,
                gate_passed=None,
                model_version=model_version,
                serving_artifact_digest=serving_artifact_digest,
                artifact_role="candidate",
            )
            self._stage = RolloutStage.SHADOW
            self._history.append(transition)
            return transition

    def choose_variant(self, unit_key: str, salt: str = "causalstream-rollout") -> str:
        """Deterministic bucket assignment. Shadow and rollback always serve the baseline."""
        with self._lock:
            fraction = STAGE_TRAFFIC[self._stage]
            if fraction <= 0.0 or self.candidate_policy is None:
                return self.baseline_policy
            if fraction >= 1.0:
                return self.candidate_policy
            digest = hashlib.sha256(f"{salt}:{unit_key}".encode()).digest()
            bucket = int.from_bytes(digest[:8], "big") % 10_000
            if bucket < int(round(fraction * 10_000)):
                return self.candidate_policy
            return self.baseline_policy
