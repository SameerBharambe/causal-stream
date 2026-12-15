"""Point-in-time Offline/Online Feature Store preventing training-serving skew & leakage."""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureRecord:
    entity_id: str
    event_ts: float
    features: dict[str, float]


class PointInTimeFeatureStore:
    """Enforces strict `event_ts <= as_of_ts` temporal joins between offline training and online serving."""

    def __init__(self) -> None:
        self._history: dict[str, list[FeatureRecord]] = {}
        self._online_latest: dict[str, FeatureRecord] = {}
        self._lock = threading.RLock()

    def write(self, entity_id: str, event_ts: float, features: dict[str, float]) -> None:
        rec = FeatureRecord(entity_id=entity_id, event_ts=event_ts, features=dict(features))
        with self._lock:
            hist = self._history.setdefault(entity_id, [])
            hist.append(rec)
            hist.sort(key=lambda r: r.event_ts)
            self._online_latest[entity_id] = hist[-1]

    def get_as_of(self, entity_id: str, as_of_ts: float) -> dict[str, float] | None:
        """Offline training join: never reads future records beyond `as_of_ts`."""
        with self._lock:
            hist = self._history.get(entity_id, [])
            chosen: FeatureRecord | None = None
            for rec in hist:
                if rec.event_ts <= as_of_ts:
                    chosen = rec
                else:
                    break
            return dict(chosen.features) if chosen else None

    def get_online(self, entity_id: str) -> dict[str, float] | None:
        """Low-latency online cache read."""
        with self._lock:
            rec = self._online_latest.get(entity_id)
            return dict(rec.features) if rec else None
