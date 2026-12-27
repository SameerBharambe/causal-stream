"""Drift detection: PSI, ECE, CTR drop and p99 latency alerts with automatic rollback support."""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .recsys_ranker import expected_calibration_error


def sample_ratio_mismatch(
    observed_baseline: int,
    observed_candidate: int,
    expected_candidate_fraction: float,
    *,
    threshold: float = 0.001,
) -> dict[str, Any]:
    """Two-arm sample-ratio-mismatch diagnostic using a two-sided z-test.

    Flags only when the expected count in each arm is at least 5, so small
    canary windows are reported as underpowered instead of false alarms.
    """
    baseline = int(observed_baseline)
    candidate = int(observed_candidate)
    if baseline < 0 or candidate < 0:
        raise ValueError("observed counts must be non-negative")
    fraction = float(expected_candidate_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("expected_candidate_fraction must be in [0, 1]")
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    total = baseline + candidate
    expected_baseline = total * (1.0 - fraction)
    expected_candidate = total * fraction
    underpowered = 0.0 < fraction < 1.0 and min(expected_baseline, expected_candidate) < 5.0
    p_value: float | None = None
    if total > 0:
        if fraction in (0.0, 1.0):
            expected_exact = total if fraction == 1.0 else 0.0
            p_value = 1.0 if float(candidate) == expected_exact else 0.0
        else:
            variance = total * fraction * (1.0 - fraction)
            z_score = (candidate - expected_candidate) / math.sqrt(variance)
            p_value = math.erfc(abs(z_score) / math.sqrt(2.0))
    srm_detected = bool(p_value is not None and not underpowered and p_value < threshold)
    return {
        "observed": {"baseline": baseline, "candidate": candidate, "total": total},
        "expected_candidate_fraction": round(fraction, 6),
        "expected": {
            "baseline": round(expected_baseline, 3),
            "candidate": round(expected_candidate, 3),
        },
        "p_value": None if p_value is None else round(p_value, 8),
        "threshold": threshold,
        "underpowered": underpowered,
        "srm_detected": srm_detected,
    }


def population_stability_index(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """PSI between reference and current score distributions (quantile bins from expected)."""
    ref = np.asarray(expected, dtype=np.float64).reshape(-1)
    cur = np.asarray(actual, dtype=np.float64).reshape(-1)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("PSI requires non-empty expected and actual arrays")
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cur)):
        raise ValueError("PSI inputs must be finite")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if np.allclose(ref, ref[0]) and np.allclose(cur, ref[0]):
        return 0.0
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        low = min(float(np.min(ref)), float(np.min(cur)))
        high = max(float(np.max(ref)), float(np.max(cur))) + 1e-9
        edges = np.asarray([low, high])
    edges = edges.astype(np.float64)
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.maximum(ref_counts / max(1, len(ref)), eps)
    cur_pct = np.maximum(cur_counts / max(1, len(cur)), eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


@dataclass(frozen=True)
class DriftAlert:
    """One actionable drift alert produced by a monitor evaluation."""

    code: str
    severity: str  # "info" | "warning" | "critical"
    message: str
    value: float
    threshold: float

    def as_dict(self) -> dict[str, Any]:
        """Serialize the alert for dashboards and Ops APIs."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "value": round(self.value, 6),
            "threshold": round(self.threshold, 6),
        }


@dataclass(frozen=True)
class DriftReport:
    """Drift metrics, alert list and verdict from one monitor evaluation."""

    samples: int
    psi: float | None
    ece: float | None
    ctr: float | None
    reference_ctr: float | None
    latency_p50_ms: float | None
    latency_p99_ms: float | None
    alerts: list[DriftAlert]
    rollback_recommended: bool

    def as_dict(self) -> dict[str, Any]:
        """Serialize the drift report for dashboards and Ops APIs."""
        return {
            "samples": self.samples,
            "psi": None if self.psi is None else round(self.psi, 6),
            "ece": None if self.ece is None else round(self.ece, 6),
            "ctr": None if self.ctr is None else round(self.ctr, 6),
            "reference_ctr": None if self.reference_ctr is None else round(self.reference_ctr, 6),
            "latency_p50_ms": None
            if self.latency_p50_ms is None
            else round(self.latency_p50_ms, 4),
            "latency_p99_ms": None
            if self.latency_p99_ms is None
            else round(self.latency_p99_ms, 4),
            "alerts": [a.as_dict() for a in self.alerts],
            "rollback_recommended": self.rollback_recommended,
        }


class DriftMonitor:
    """Thread-safe monitor for candidate traffic.

    Reference windows are captured automatically:
      * first ``reference_size`` predicted scores become the PSI reference;
      * first ``min_samples`` labeled outcomes become the CTR reference window.
    Each later window is compared against those references. Critical ECE, CTR-drop or p99
    latency alerts set ``rollback_recommended=True``.
    """

    def __init__(
        self,
        *,
        min_samples: int = 30,
        reference_size: int = 200,
        psi_threshold: float = 0.2,
        ece_threshold: float = 0.15,
        ctr_drop_ratio: float = 0.25,
        latency_p99_ms: float = 20.0,
        max_window: int = 500,
    ) -> None:
        if min_samples < 1 or reference_size < 1 or max_window < 1:
            raise ValueError("sample and window sizes must be positive")
        if not 0.0 < ctr_drop_ratio < 1.0:
            raise ValueError("ctr_drop_ratio must be in (0, 1)")
        self.min_samples = int(min_samples)
        self.reference_size = int(reference_size)
        self.psi_threshold = float(psi_threshold)
        self.ece_threshold = float(ece_threshold)
        self.ctr_drop_ratio = float(ctr_drop_ratio)
        self.latency_p99_ms = float(latency_p99_ms)
        self.max_window = int(max_window)
        self._lock = threading.RLock()
        self._score_reference: list[float] = []
        self._score_current: deque[float] = deque(maxlen=self.max_window)
        self._score_seen = 0
        self._label_reference_ctr: float | None = None
        self._label_seen = 0
        self._labels: deque[tuple[float, float]] = deque(maxlen=self.max_window)
        self._latencies: deque[float] = deque(maxlen=self.max_window)
        self._pending: dict[tuple[str, int], tuple[float, str]] = {}
        self._baseline_ctr: float | None = None

    def set_baseline_ctr(self, ctr: float) -> None:
        """Set the reference CTR used for the CTR-drift alert."""
        if not np.isfinite(ctr) or not 0.0 <= ctr <= 1.0:
            raise ValueError("ctr must be in [0, 1]")
        with self._lock:
            self._baseline_ctr = float(ctr)
            self._label_reference_ctr = float(ctr)

    def record_rank(
        self,
        latency_ms: float,
        scores: list[float] | np.ndarray,
        *,
        variant: str = "baseline",
    ) -> None:
        """Record rank latency and candidate score samples for drift metrics."""
        if not np.isfinite(latency_ms) or latency_ms < 0.0:
            raise ValueError("latency_ms must be finite and non-negative")
        with self._lock:
            self._latencies.append(float(latency_ms))
            if variant != "candidate":
                return
            for score in np.asarray(scores, dtype=np.float64).reshape(-1):
                if not np.isfinite(score):
                    continue
                if len(self._score_reference) < self.reference_size:
                    self._score_reference.append(float(score))
                else:
                    self._score_current.append(float(score))
                self._score_seen += 1

    def record_exposure(
        self, request_id: str, item_id: int, score: float, *, variant: str = "candidate"
    ) -> None:
        """Record a served item score for exposure and score-distribution diagnostics."""
        if variant != "candidate" or not np.isfinite(score):
            return
        with self._lock:
            if len(self._pending) >= 10_000:
                self._pending.pop(next(iter(self._pending)))
            self._pending[(str(request_id), int(item_id))] = (float(score), variant)

    def record_outcome(
        self,
        *,
        label: int,
        variant: str = "candidate",
        request_id: str | None = None,
        item_id: int | None = None,
        score: float | None = None,
    ) -> bool:
        """Record a labeled outcome. Returns True when a pending exposure was resolved."""
        if label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        with self._lock:
            resolved = False
            if request_id is not None and item_id is not None:
                pending = self._pending.pop((str(request_id), int(item_id)), None)
                if pending is not None:
                    score = pending[0]
                    resolved = True
            if variant != "candidate":
                return resolved
            if score is None:
                return resolved
            pair = (float(score), float(label))
            # The first min_samples labeled outcomes form the reference CTR window.
            if self._label_reference_ctr is None and len(self._labels) + 1 >= self.min_samples:
                reference_labels = [y for _, y in self._labels] + [float(label)]
                self._label_reference_ctr = float(np.mean(reference_labels))
                self._labels.clear()
                return resolved
            self._labels.append(pair)
            return resolved

    def evaluate(self) -> DriftReport:
        """Compute drift metrics and alerts from the current monitoring window."""
        with self._lock:
            alerts: list[DriftAlert] = []
            psi: float | None = None
            if len(self._score_reference) >= self.min_samples and len(self._score_current) >= min(
                self.min_samples, self.reference_size
            ):
                psi = population_stability_index(
                    self._score_reference, list(self._score_current), n_bins=10
                )
                if psi > self.psi_threshold:
                    alerts.append(
                        DriftAlert(
                            code="psi_drift",
                            severity="warning",
                            message="Prediction score distribution shifted from reference",
                            value=psi,
                            threshold=self.psi_threshold,
                        )
                    )
            ece: float | None = None
            ctr: float | None = None
            reference_ctr = self._baseline_ctr or self._label_reference_ctr
            labeled = list(self._labels)
            if len(labeled) >= self.min_samples:
                scores = [p for p, _ in labeled]
                labels = [y for _, y in labeled]
                ece = expected_calibration_error(scores, labels)
                ctr = float(np.mean(labels))
                if ece > self.ece_threshold:
                    alerts.append(
                        DriftAlert(
                            code="ece_regression",
                            severity="critical",
                            message="Expected calibration error exceeded threshold",
                            value=ece,
                            threshold=self.ece_threshold,
                        )
                    )
                if reference_ctr is not None and reference_ctr > 1e-9:
                    drop_floor = reference_ctr * (1.0 - self.ctr_drop_ratio)
                    if ctr < drop_floor:
                        relative_drop = (reference_ctr - ctr) / reference_ctr
                        alerts.append(
                            DriftAlert(
                                code="ctr_drop",
                                severity="critical",
                                message="Click-through rate dropped versus reference traffic",
                                value=relative_drop,
                                threshold=self.ctr_drop_ratio,
                            )
                        )
            lats = list(self._latencies)
            p50: float | None = None
            p99: float | None = None
            if lats:
                p50 = float(np.percentile(lats, 50))
                p99 = float(np.percentile(lats, 99))
            if len(lats) >= self.min_samples and p99 is not None and p99 > self.latency_p99_ms:
                alerts.append(
                    DriftAlert(
                        code="latency_p99",
                        severity="critical",
                        message="Ranking p99 latency exceeded SLO",
                        value=p99,
                        threshold=self.latency_p99_ms,
                    )
                )
            rollback = any(a.severity == "critical" for a in alerts)
            return DriftReport(
                samples=len(labeled),
                psi=psi,
                ece=ece,
                ctr=ctr,
                reference_ctr=reference_ctr,
                latency_p50_ms=p50,
                latency_p99_ms=p99,
                alerts=alerts,
                rollback_recommended=rollback,
            )

    def reset(self) -> None:
        """Clear recorded requests, exposures, latency and alerts."""
        with self._lock:
            self._score_reference.clear()
            self._score_current.clear()
            self._score_seen = 0
            self._label_reference_ctr = self._baseline_ctr
            self._labels.clear()
            self._latencies.clear()
            self._pending.clear()


class LatencyTracker:
    """Bounded rolling latency window with percentile snapshots."""

    def __init__(self, maxlen: int = 2000) -> None:
        self._values: deque[float] = deque(maxlen=maxlen)
        self._lock = threading.RLock()

    def record(self, latency_ms: float) -> None:
        """Record one non-negative latency sample."""
        if not np.isfinite(latency_ms) or latency_ms < 0:
            return
        with self._lock:
            self._values.append(float(latency_ms))

    def snapshot(self) -> dict[str, Any]:
        """Return count, average and p95 latency in milliseconds."""
        with self._lock:
            vals = list(self._values)
        if not vals:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
        return {
            "count": len(vals),
            "p50_ms": round(float(np.percentile(vals, 50)), 4),
            "p95_ms": round(float(np.percentile(vals, 95)), 4),
            "p99_ms": round(float(np.percentile(vals, 99)), 4),
            "max_ms": round(float(np.max(vals)), 4),
        }
