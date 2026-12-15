"""Point-in-time Offline/Online Feature Store preventing training-serving skew & leakage."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Dict, List, Optional


@dataclass(frozen=True)
class FeatureRecord:
    entity_id: str
    event_ts: float
    features: Dict[str, float]


class PointInTimeFeatureStore:
    """Enforces strict `event_ts <= as_of_ts` temporal joins between offline training and online serving."""

    def __init__(self) -> None:
        self._history: Dict[str, List[FeatureRecord]] = {}
        self._online_latest: Dict[str, FeatureRecord] = {}
        self._lock = threading.RLock()

    def write(self, entity_id: str, event_ts: float, features: Dict[str, float]) -> None:
        rec = FeatureRecord(entity_id=entity_id, event_ts=event_ts, features=dict(features))
        with self._lock:
            hist = self._history.setdefault(entity_id, [])
            hist.append(rec)
            hist.sort(key=lambda r: r.event_ts)
            self._online_latest[entity_id] = hist[-1]

    def get_as_of(self, entity_id: str, as_of_ts: float) -> Optional[Dict[str, float]]:
        """Offline training join: never reads future records beyond `as_of_ts`."""
        with self._lock:
            hist = self._history.get(entity_id, [])
            chosen: Optional[FeatureRecord] = None
            for rec in hist:
                if rec.event_ts <= as_of_ts:
                    chosen = rec
                else:
                    break
            return dict(chosen.features) if chosen else None

    def get_online(self, entity_id: str) -> Optional[Dict[str, float]]:
        """Low-latency online cache read."""
        with self._lock:
            rec = self._online_latest.get(entity_id)
            return dict(rec.features) if rec else None
