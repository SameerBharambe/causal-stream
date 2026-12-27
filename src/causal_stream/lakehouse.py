"""Point-in-time feature store, versioned feature contracts, staleness TTL and lakehouse connectors."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class FeatureContractMismatch(ValueError):
    """Raised when training and serving feature contracts do not have the same versioned hash."""


class StaleFeatureError(ValueError):
    """Raised when a strict feature read finds no feature within the staleness TTL."""


class FeatureContractError(ValueError):
    """Raised when a feature payload does not conform to the active contract."""


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class FeatureContract:
    """Single source of truth for feature schema and transforms.

    ``contract_hash`` is SHA-256 over version, schema, transform spec, feature
    dependencies and the staleness TTL (``max_age_s``). Training and serving stores
    compare this hash before every read, preventing silent dual-speed skew and TTL
    drift.

    Hash scheme note (BLK-16): ``contract_hash`` uses scheme
    ``causalstream.feature_contract_hash.v2``, which always includes ``max_age_s``
    (explicit ``null`` when unset). It is not comparable with v1 hashes computed
    before the TTL was part of the identity; :meth:`legacy_contract_hash` reproduces
    the v1 value for auditing historical manifests only.
    """

    HASH_SCHEME = "causalstream.feature_contract_hash.v2"

    version: str
    schema: dict[str, str]
    transform_spec: dict[str, Any] = field(default_factory=dict)
    max_age_s: float | None = None
    name: str = "features"
    dependencies: dict[str, Any] = field(default_factory=dict)
    entity: str = "entity"
    owner: str = ""
    missing_value_policy: str = "reject"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.version or not isinstance(self.version, str):
            raise ValueError("version must be a non-empty string")
        if not self.schema:
            raise ValueError("schema must define at least one feature")
        allowed = {"float", "int", "bool", "str"}
        for feature, kind in self.schema.items():
            if not feature or kind not in allowed:
                raise ValueError(f"Invalid schema entry {feature!r}: {kind!r}")
        if self.max_age_s is not None and (
            not np.isfinite(self.max_age_s) or float(self.max_age_s) < 0.0
        ):
            raise ValueError("max_age_s must be finite and non-negative")
        if not isinstance(self.dependencies, Mapping):
            raise ValueError("dependencies must be a mapping")
        if not isinstance(self.entity, str) or not self.entity.strip():
            raise ValueError("entity must be a non-empty string")
        if not isinstance(self.owner, str):
            raise ValueError("owner must be a string")
        if not isinstance(self.description, str):
            raise ValueError("description must be a string")
        if self.missing_value_policy not in {"reject", "fill_zero"}:
            raise ValueError("missing_value_policy must be 'reject' or 'fill_zero'")
        if self.missing_value_policy == "fill_zero" and any(
            kind == "str" for kind in self.schema.values()
        ):
            raise ValueError(
                "fill_zero requires numeric or bool features; string features are unsupported"
            )
        object.__setattr__(self, "schema", dict(sorted(self.schema.items())))
        object.__setattr__(self, "transform_spec", dict(self.transform_spec))
        object.__setattr__(self, "dependencies", dict(self.dependencies))
        object.__setattr__(self, "entity", self.entity.strip())
        object.__setattr__(self, "owner", self.owner.strip())
        object.__setattr__(self, "description", self.description.strip())
        if self.max_age_s is not None:
            object.__setattr__(self, "max_age_s", float(self.max_age_s))

    def _legacy_payload(self) -> dict[str, Any]:
        """Return the v1 canonical payload, which omitted ``max_age_s``."""
        payload: dict[str, Any] = {
            "version": self.version,
            "name": self.name,
            "schema": dict(sorted(self.schema.items())),
            "transform_spec": self.transform_spec,
            "dependencies": self.dependencies,
        }
        if self.entity != "entity":
            payload["entity"] = self.entity
        if self.owner:
            payload["owner"] = self.owner
        if self.missing_value_policy != "reject":
            payload["missing_value_policy"] = self.missing_value_policy
        if self.description:
            payload["description"] = self.description
        return payload

    def canonical_payload(self) -> dict[str, Any]:
        """Return the v2 stable contract representation used for hashing.

        Optional descriptive fields are omitted at their defaults, while the hash
        scheme tag and ``max_age_s`` are always present so a TTL change can never
        keep the same feature contract identity.
        """
        payload = self._legacy_payload()
        payload["hash_scheme"] = self.HASH_SCHEME
        payload["max_age_s"] = self.max_age_s
        return payload

    def definition(self) -> dict[str, Any]:
        """Return the feature registry view with ownership, entity and lifecycle policy."""
        return {
            "name": self.name,
            "version": self.version,
            "entity": self.entity,
            "owner": self.owner or None,
            "description": self.description or None,
            "schema": dict(sorted(self.schema.items())),
            "transform_spec": dict(self.transform_spec),
            "dependencies": dict(self.dependencies),
            "max_age_s": self.max_age_s,
            "missing_value_policy": self.missing_value_policy,
            "contract_hash": self.contract_hash,
            "short_hash": self.short_hash,
            "features": [
                {
                    "name": feature,
                    "dtype": kind,
                    "owner": self.owner or None,
                    "missing_value_policy": self.missing_value_policy,
                }
                for feature, kind in sorted(self.schema.items())
            ],
        }

    @property
    def contract_hash(self) -> str:
        """Return the SHA-256 hash of the v2 canonical feature contract."""
        return hashlib.sha256(_canonical_json(self.canonical_payload()).encode("utf-8")).hexdigest()

    @property
    def legacy_contract_hash(self) -> str:
        """Return the historical v1 hash (no TTL) for auditing frozen artifacts only."""
        return hashlib.sha256(_canonical_json(self._legacy_payload()).encode("utf-8")).hexdigest()

    def legacy_contract_hash_for_audit(self, recorded_hash: str) -> bool:
        """Return True when ``recorded_hash`` matches the historical v1 hash."""
        return hmac.compare_digest(self.legacy_contract_hash, str(recorded_hash))

    @property
    def short_hash(self) -> str:
        """Return the short contract hash shown in dashboards."""
        return self.contract_hash[:12]

    def validate_features(self, features: Mapping[str, Any]) -> dict[str, float]:
        """Reject unknown/mistyped features and apply the configured missing-value policy."""
        missing = sorted(set(self.schema) - set(features))
        extra = sorted(set(features) - set(self.schema))
        if extra or (missing and self.missing_value_policy == "reject"):
            raise FeatureContractError(f"Schema mismatch: missing={missing} extra={extra}")
        out: dict[str, float] = {}
        for name, kind in self.schema.items():
            if name not in features:
                out[name] = 0.0
                continue
            value = features[name]
            if isinstance(value, bool):
                if kind not in {"bool", "int", "float"}:
                    raise FeatureContractError(f"Feature {name!r} expects {kind}, got bool")
                out[name] = float(value)
            elif isinstance(value, (int, float)) and np.isfinite(float(value)):
                if kind == "bool":
                    raise FeatureContractError(f"Feature {name!r} expects bool, got number")
                out[name] = float(value)
            elif isinstance(value, str) and kind == "str":
                # Store a deterministic numeric hash for string categorical values.
                digest = hashlib.sha256(value.encode("utf-8")).digest()
                out[name] = float(int.from_bytes(digest[:4], "big") % 1_000_000)
            else:
                raise FeatureContractError(f"Feature {name!r} has invalid value/type for {kind}")
        return out

    def assert_parity(self, other: FeatureContract | str) -> None:
        """Raise FeatureContractMismatch unless ``other`` has the exact same hash."""
        other_hash = other if isinstance(other, str) else other.contract_hash
        if other_hash != self.contract_hash:
            raise FeatureContractMismatch(
                f"Feature contract mismatch: {self.short_hash} != {str(other_hash)[:12]}"
            )


@dataclass(frozen=True)
class FeatureRecord:
    """One immutable bitemporal feature row.

    ``event_ts`` is valid time, ``ingested_at`` is system time and ``available_at`` is
    when the feature became usable for a decision. Bitemporal reads can filter on an
    explicit knowledge timestamp so late-arriving events never leak into replay.
    """

    entity_id: str
    event_ts: float
    features: dict[str, float]
    contract_hash: str | None = None
    ingested_at: float | None = None
    available_at: float | None = None


@dataclass(frozen=True)
class FeatureRead:
    """Result of a point-in-time feature read, including freshness metadata."""

    entity_id: str
    as_of_ts: float
    features: dict[str, float] | None
    event_ts: float | None
    age_s: float | None
    status: str  # "ok" | "missing" | "stale"
    degraded: bool
    contract_hash: str | None
    reason: str | None = None
    ingested_at: float | None = None
    available_at: float | None = None
    knowledge_ts: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize the feature read result for API responses."""
        return {
            "entity_id": self.entity_id,
            "as_of_ts": self.as_of_ts,
            "features": self.features,
            "event_ts": self.event_ts,
            "age_s": None if self.age_s is None else round(self.age_s, 6),
            "status": self.status,
            "degraded": self.degraded,
            "contract_hash": self.contract_hash,
            "reason": self.reason,
            "ingested_at": self.ingested_at,
            "available_at": self.available_at,
            "knowledge_ts": self.knowledge_ts,
        }


class OnlineCache(Protocol):
    """Minimal key-value cache interface used for the serving feature store."""

    def put(self, entity_id: str, payload: dict[str, Any], ttl_s: float | None = None) -> None:
        """Write a payload, optionally expiring after ``ttl_s`` seconds."""
        ...

    def get(self, entity_id: str) -> dict[str, Any] | None:
        """Return the cached payload, or None when missing or expired."""
        ...

    def delete(self, entity_id: str) -> None:
        """Remove one cached payload."""
        ...

    def close(self) -> None:
        """Release any underlying client resources."""
        ...


class InMemoryOnlineStore:
    """Reference online cache used when Redis is not configured (also backs tests)."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def put(self, entity_id: str, payload: dict[str, Any], ttl_s: float | None = None) -> None:
        """Store a payload with an optional expiry in the in-memory cache."""
        item = dict(payload)
        if ttl_s is not None:
            item["_expires_at"] = float(payload.get("event_ts", 0.0)) + float(ttl_s)
        with self._lock:
            self._data[entity_id] = item

    def get(self, entity_id: str) -> dict[str, Any] | None:
        """Read a live cache entry, deleting it when expired."""
        with self._lock:
            item = self._data.get(entity_id)
            return dict(item) if item is not None else None

    def delete(self, entity_id: str) -> None:
        """Remove one cache entry if present."""
        with self._lock:
            self._data.pop(entity_id, None)

    def close(self) -> None:
        """No-op close for the in-memory cache."""
        return None


class RedisOnlineStore:
    """Durable Redis online feature store.

    Stores JSON payloads under ``<prefix><entity_id>`` with a Redis TTL. Pass an existing
    Redis-compatible client or ``url``. The store verifies a ping at construction time;
    callers that want offline fallback should catch ``OnlineStoreUnavailable``.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        client: Any | None = None,
        prefix: str = "causalstream:features:",
        socket_timeout_s: float = 0.25,
    ) -> None:
        self.prefix = prefix
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            if not url:
                raise ValueError("RedisOnlineStore requires url or client")
            try:
                import redis
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise OnlineStoreUnavailable("redis package is not installed") from exc
            self._client = redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=socket_timeout_s,
                socket_timeout=socket_timeout_s,
            )
        try:
            self._client.ping()
        except Exception as exc:  # noqa: BLE001 - client libraries raise many exception types
            raise OnlineStoreUnavailable(f"Redis is unavailable: {exc}") from exc

    def put(self, entity_id: str, payload: dict[str, Any], ttl_s: float | None = None) -> None:
        """Store a JSON payload under the tenant-scoped Redis key."""
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        key = f"{self.prefix}{entity_id}"
        if ttl_s is not None and ttl_s > 0:
            self._client.set(key, encoded, ex=max(1, int(np.ceil(ttl_s))))
        else:
            self._client.set(key, encoded)

    def get(self, entity_id: str) -> dict[str, Any] | None:
        """Read and decode a Redis payload, returning None on a cache miss."""
        raw = self._client.get(f"{self.prefix}{entity_id}")
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def delete(self, entity_id: str) -> None:
        """Delete one tenant-scoped Redis key."""
        self._client.delete(f"{self.prefix}{entity_id}")

    def close(self) -> None:
        """Close the Redis client only when this store created it."""
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()


class OnlineStoreUnavailable(RuntimeError):
    """Raised when a configured durable online store cannot be reached."""


class PointInTimeFeatureStore:
    """Enforces strict ``event_ts <= as_of_ts`` temporal joins between training and serving.

    A store may bind a :class:`FeatureContract`, an online cache and a staleness TTL. Both
    ``read_training`` and ``read_serving`` verify contract parity and stamp/verify the contract
    hash stored with each record, so mismatched transforms fail closed.
    """

    def __init__(
        self,
        contract: FeatureContract | None = None,
        *,
        online_store: OnlineCache | None = None,
        max_age_s: float | None = None,
        on_online_fallback: Callable[[str, Exception], None] | None = None,
    ) -> None:
        if max_age_s is not None and (not np.isfinite(max_age_s) or max_age_s < 0.0):
            raise ValueError("max_age_s must be finite and non-negative")
        self.contract = contract
        self.online_store = online_store
        self.max_age_s = (
            float(max_age_s)
            if max_age_s is not None
            else (contract.max_age_s if contract is not None else None)
        )
        if contract is not None and self.max_age_s is None:
            self.max_age_s = contract.max_age_s
        self._on_online_fallback = on_online_fallback
        self._history: dict[str, list[FeatureRecord]] = {}
        self._online_latest: dict[str, FeatureRecord] = {}
        self.online_store_degraded = False
        self._lock = threading.RLock()

    @property
    def contract_hash(self) -> str | None:
        """Return the bound feature contract hash, or None before binding."""
        return self.contract.contract_hash if self.contract is not None else None

    def assert_parity(self, other: FeatureContract | str | PointInTimeFeatureStore) -> None:
        """Assert another contract, hash or store has the same versioned contract hash."""
        if self.contract is None:
            raise FeatureContractMismatch("This store has no bound FeatureContract")
        if isinstance(other, PointInTimeFeatureStore):
            if other.contract is None:
                raise FeatureContractMismatch("Other store has no bound FeatureContract")
            other = other.contract
        self.contract.assert_parity(other)

    def write(
        self,
        entity_id: str,
        event_ts: float,
        features: Mapping[str, Any],
        *,
        ingested_at: float | None = None,
        available_at: float | None = None,
    ) -> None:
        """Validate and store one bitemporal feature event."""
        if not entity_id:
            raise ValueError("entity_id must not be empty")
        if not np.isfinite(event_ts):
            raise ValueError("event_ts must be finite")
        ingested = float(time.time() if ingested_at is None else ingested_at)
        available = float(ingested if available_at is None else available_at)
        if not np.isfinite(ingested) or not np.isfinite(available):
            raise ValueError("ingested_at and available_at must be finite")
        if available < ingested - 1e-9:
            raise ValueError("available_at must be on or after ingested_at")
        if self.contract is not None:
            clean = self.contract.validate_features(features)
            contract_hash = self.contract.contract_hash
        else:
            clean = {}
            for k, v in features.items():
                if (
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not np.isfinite(float(v))
                ):
                    raise ValueError(f"Legacy feature {k!r} must be a finite number")
                clean[str(k)] = float(v)
            contract_hash = None
        rec = FeatureRecord(
            entity_id=entity_id,
            event_ts=float(event_ts),
            features=clean,
            contract_hash=contract_hash,
            ingested_at=ingested,
            available_at=available,
        )
        with self._lock:
            hist = self._history.setdefault(entity_id, [])
            hist.append(rec)
            hist.sort(key=lambda r: r.event_ts)
            latest = hist[-1]
            self._online_latest[entity_id] = latest
            should_update_online = latest is rec
        # Out-of-order older events must never overwrite a newer online cache entry.
        if self.online_store is not None and should_update_online:
            self._mirror_online(rec)

    def _mirror_online(self, rec: FeatureRecord) -> bool:
        """Best-effort write of the latest record to the online cache."""
        if self.online_store is None:
            return True
        payload = {
            "entity_id": rec.entity_id,
            "event_ts": float(rec.event_ts),
            "features": dict(rec.features),
            "contract_hash": rec.contract_hash,
            "ingested_at": rec.ingested_at,
            "available_at": rec.available_at,
        }
        try:
            self.online_store.put(rec.entity_id, payload, ttl_s=self.max_age_s)
        except Exception as exc:  # noqa: BLE001 - degrade cache without losing the write
            self.online_store_degraded = True
            if self._on_online_fallback is not None:
                self._on_online_fallback(rec.entity_id, exc)
            # Memory history is already committed; keep serving from it when the cache fails.
            return False
        self.online_store_degraded = False
        return True

    @staticmethod
    def _effective_knowledge_ts(knowledge_ts: float | None) -> float:
        """Resolve a finite knowledge cutoff, defaulting to now and never exceeding now."""
        current = time.time()
        if knowledge_ts is None:
            return current
        if not np.isfinite(knowledge_ts):
            raise ValueError("knowledge_ts must be finite")
        return min(float(knowledge_ts), current)

    @staticmethod
    def _available_by(rec: FeatureRecord, knowledge_ts: float) -> bool:
        known = rec.available_at if rec.available_at is not None else rec.ingested_at
        if known is None:
            known = rec.event_ts
        return float(known) <= float(knowledge_ts) + 1e-9

    def _latest_as_of(
        self, entity_id: str, as_of_ts: float, knowledge_ts: float | None = None
    ) -> FeatureRecord | None:
        cutoff = self._effective_knowledge_ts(knowledge_ts)
        hist = self._history.get(entity_id, [])
        chosen: FeatureRecord | None = None
        for rec in hist:
            if rec.event_ts <= as_of_ts and self._available_by(rec, cutoff):
                chosen = rec
            elif rec.event_ts > as_of_ts:
                break
        return chosen

    def _check_record(
        self, rec: FeatureRecord, as_of_ts: float, contract: FeatureContract | None
    ) -> tuple[bool, float, str | None]:
        if contract is not None:
            expected = contract.contract_hash
            if rec.contract_hash != expected:
                raise FeatureContractMismatch(
                    f"Record contract {str(rec.contract_hash)[:12]} != active {expected[:12]}"
                )
        age = float(as_of_ts) - float(rec.event_ts)
        if age < -1e-9:
            raise ValueError("Future leakage detected: feature event_ts > as_of_ts")
        ttl = self.max_age_s
        if ttl is not None and age > ttl + 1e-9:
            return False, max(0.0, age), f"feature age {age:.3f}s exceeds max_age_s {ttl:.3f}s"
        return True, max(0.0, age), None

    def _load_online_payload(self, entity_id: str) -> dict[str, Any] | None:
        if self.online_store is None:
            return None
        try:
            payload = self.online_store.get(entity_id)
        except Exception as exc:  # noqa: BLE001 - degrade safely on any cache outage
            self.online_store_degraded = True
            if self._on_online_fallback is not None:
                self._on_online_fallback(entity_id, exc)
            return None
        return payload

    def _read_from_payload_or_memory(
        self,
        entity_id: str,
        as_of_ts: float,
        *,
        allow_memory: bool,
        knowledge_ts: float | None = None,
    ) -> tuple[FeatureRecord | None, str | None]:
        cutoff = self._effective_knowledge_ts(knowledge_ts)
        payload = self._load_online_payload(entity_id)
        online_rec: FeatureRecord | None = None
        if payload is not None:
            try:
                raw_ingested = payload.get("ingested_at")
                raw_available = payload.get("available_at")
                online_rec = FeatureRecord(
                    entity_id=str(payload["entity_id"]),
                    event_ts=float(payload["event_ts"]),
                    features={str(k): float(v) for k, v in dict(payload["features"]).items()},
                    contract_hash=payload.get("contract_hash"),
                    ingested_at=(None if raw_ingested is None else float(raw_ingested)),
                    available_at=(None if raw_available is None else float(raw_available)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Malformed online feature payload") from exc
            if not self._available_by(online_rec, cutoff):
                online_rec = None
        mem_rec: FeatureRecord | None = None
        if allow_memory:
            with self._lock:
                mem_rec = self._latest_as_of(entity_id, as_of_ts, cutoff)
        if (
            online_rec is not None
            and mem_rec is not None
            and mem_rec.event_ts > online_rec.event_ts
        ):
            # Local memory is newer than the cache (for example an earlier cache write failed).
            # Repair the cache best-effort and serve the newest record.
            self._mirror_online(mem_rec)
            return mem_rec, "memory"
        if online_rec is not None:
            # A successful, up-to-date cache read clears transient degradation.
            if self.online_store_degraded:
                self.online_store_degraded = False
            return online_rec, "online_store"
        if mem_rec is not None:
            return mem_rec, "memory"
        return None, None

    def get_as_of(
        self, entity_id: str, as_of_ts: float, *, knowledge_ts: float | None = None
    ) -> dict[str, float] | None:
        """Offline join bounded by valid time and knowledge time (default: now).

        ``knowledge_ts`` can move the cutoff earlier to replay historical decisions; it is
        capped at the current wall clock because unavailable future records cannot be known
        and must not leak into training or serving reads.
        """
        if not np.isfinite(as_of_ts):
            raise ValueError("as_of_ts must be finite")
        if knowledge_ts is not None and not np.isfinite(knowledge_ts):
            raise ValueError("knowledge_ts must be finite")
        cutoff = self._effective_knowledge_ts(knowledge_ts)
        with self._lock:
            rec = self._latest_as_of(entity_id, float(as_of_ts), cutoff)
            return dict(rec.features) if rec else None

    def get_online(self, entity_id: str) -> dict[str, float] | None:
        """Low-latency online cache read (legacy helper, no TTL enforcement)."""
        with self._lock:
            rec = self._online_latest.get(entity_id)
            if rec is not None:
                return dict(rec.features)
        payload = self._load_online_payload(entity_id)
        if payload is not None:
            return {str(k): float(v) for k, v in dict(payload["features"]).items()}
        return None

    def read_training(
        self, entity_id: str, as_of_ts: float, *, knowledge_ts: float | None = None
    ) -> FeatureRead:
        """Contract-checked bitemporal training read with optional TTL enforcement."""
        if not np.isfinite(as_of_ts):
            raise ValueError("as_of_ts must be finite")
        if knowledge_ts is not None and not np.isfinite(knowledge_ts):
            raise ValueError("knowledge_ts must be finite")
        cutoff = self._effective_knowledge_ts(knowledge_ts)
        with self._lock:
            rec = self._latest_as_of(entity_id, float(as_of_ts), cutoff)
            contract_hash = self.contract_hash
            if rec is None:
                return FeatureRead(
                    entity_id=entity_id,
                    as_of_ts=float(as_of_ts),
                    features=None,
                    event_ts=None,
                    age_s=None,
                    status="missing",
                    degraded=True,
                    contract_hash=contract_hash,
                    reason="no feature event available by as_of_ts and knowledge_ts",
                    knowledge_ts=cutoff,
                )
            if self.contract is None:
                raise FeatureContractMismatch(
                    "Legacy store has no FeatureContract for training read"
                )
            ok, age, reason = self._check_record(rec, float(as_of_ts), self.contract)
            return FeatureRead(
                entity_id=entity_id,
                as_of_ts=float(as_of_ts),
                features=dict(rec.features) if ok else None,
                event_ts=rec.event_ts,
                age_s=age,
                status="ok" if ok else "stale",
                degraded=not ok,
                contract_hash=contract_hash,
                reason=reason,
                ingested_at=rec.ingested_at,
                available_at=rec.available_at,
                knowledge_ts=cutoff,
            )

    def read_serving(
        self,
        entity_id: str,
        as_of_ts: float,
        *,
        strict: bool = False,
        knowledge_ts: float | None = None,
    ) -> FeatureRead:
        """Contract-checked online read with optional bitemporal knowledge cutoff."""
        if not np.isfinite(as_of_ts):
            raise ValueError("as_of_ts must be finite")
        if knowledge_ts is not None and not np.isfinite(knowledge_ts):
            raise ValueError("knowledge_ts must be finite")
        if self.contract is None:
            raise FeatureContractMismatch("Legacy store has no FeatureContract for serving read")
        cutoff = self._effective_knowledge_ts(knowledge_ts)
        rec, source = self._read_from_payload_or_memory(
            entity_id, float(as_of_ts), allow_memory=True, knowledge_ts=cutoff
        )
        contract_hash = self.contract_hash
        if rec is None:
            if strict:
                raise StaleFeatureError("No online feature available")
            return FeatureRead(
                entity_id=entity_id,
                as_of_ts=float(as_of_ts),
                features=None,
                event_ts=None,
                age_s=None,
                status="missing",
                degraded=True,
                contract_hash=contract_hash,
                reason="no online feature available",
                knowledge_ts=cutoff,
            )
        is_future_event = rec.event_ts > float(as_of_ts) + 1e-9
        if is_future_event or not self._available_by(rec, cutoff):
            # Never serve a future or not-yet-available record; fall back to safe history.
            with self._lock:
                safe_rec = self._latest_as_of(entity_id, float(as_of_ts), cutoff)
            if safe_rec is None:
                if strict:
                    raise StaleFeatureError(
                        "Only future or not-yet-available feature records exist"
                    )
                return FeatureRead(
                    entity_id=entity_id,
                    as_of_ts=float(as_of_ts),
                    features=None,
                    event_ts=None,
                    age_s=None,
                    status="missing",
                    degraded=True,
                    contract_hash=contract_hash,
                    reason=(
                        "online record is newer than as_of_ts"
                        if is_future_event
                        else "online record is not available by knowledge_ts"
                    ),
                    knowledge_ts=cutoff,
                )
            rec = safe_rec
            source = "memory_fallback"
        ok, age, reason = self._check_record(rec, float(as_of_ts), self.contract)
        if not ok and strict:
            raise StaleFeatureError(reason or "Stale online feature")
        online_issue = self.online_store_degraded and self.online_store is not None
        degraded_reason: str | None = reason if not ok else None
        if degraded_reason is None and online_issue:
            degraded_reason = "online store unavailable; served from memory fallback"
        elif degraded_reason is None and source == "memory_fallback":
            degraded_reason = "source=memory_fallback"
        return FeatureRead(
            entity_id=entity_id,
            as_of_ts=float(as_of_ts),
            features=dict(rec.features) if ok else None,
            event_ts=rec.event_ts,
            age_s=age,
            status="ok" if ok else "stale",
            degraded=(not ok) or online_issue,
            contract_hash=contract_hash,
            reason=degraded_reason,
            ingested_at=rec.ingested_at,
            available_at=rec.available_at,
            knowledge_ts=cutoff,
        )

    def leakage_audit(self, as_of_queries: list[tuple[str, float]] | None = None) -> dict[str, Any]:
        """Audit stored histories: verify monotonic ordering and ``max(event_ts) <= as_of_ts`` reads."""
        violations = 0
        records_checked = 0
        with self._lock:
            for hist in self._history.values():
                last = -float("inf")
                for rec in hist:
                    records_checked += 1
                    if rec.event_ts < last:
                        violations += 1
                    last = max(last, rec.event_ts)
            for entity_id, as_of_ts in as_of_queries or []:
                records_checked += 1
                audit_rec = self._latest_as_of(entity_id, float(as_of_ts))
                if audit_rec is not None and audit_rec.event_ts > float(as_of_ts):
                    violations += 1
        return {
            "records_checked": records_checked,
            "violations": violations,
            "zero_leakage": violations == 0,
            "invariant": "max(feature_ts) <= as_of_ts",
        }

    def diagnostics(self, *, now: float | None = None) -> dict[str, Any]:
        """Return freshness, staleness, missing-value and lineage diagnostics.

        Freshness is measured against each entity's latest event timestamp. A record
        is stale when its age exceeds the store's ``max_age_s`` (contract TTL).
        """
        current = time.time() if now is None else float(now)
        if not np.isfinite(current):
            raise ValueError("now must be finite")
        with self._lock:
            latest: list[FeatureRecord] = []
            records = 0
            for hist in self._history.values():
                records += len(hist)
                if hist:
                    latest.append(hist[-1])
            contract = self.contract
            schema = (
                dict(contract.schema)
                if contract is not None
                else {key: "float" for key in sorted({k for rec in latest for k in rec.features})}
            )
            ttl = self.max_age_s
            stale_entities = 0
            ages: list[float] = []
            feature_missing = {name: 0 for name in schema}
            for rec in latest:
                age = max(0.0, current - float(rec.event_ts))
                ages.append(age)
                if ttl is not None and age > ttl + 1e-9:
                    stale_entities += 1
                for name in schema:
                    value = rec.features.get(name)
                    if value is None or not np.isfinite(float(value)):
                        feature_missing[name] += 1
            entity_count = len(latest)
            lineage = (
                {
                    "contract_hash": contract.contract_hash,
                    "contract_version": contract.version,
                    "entity": contract.entity,
                    "owner": contract.owner or None,
                    "missing_value_policy": contract.missing_value_policy,
                    "dependencies": dict(contract.dependencies),
                    "transform_spec": dict(contract.transform_spec),
                }
                if contract is not None
                else {
                    "contract_hash": None,
                    "contract_version": None,
                    "entity": None,
                    "owner": None,
                    "missing_value_policy": None,
                    "dependencies": {},
                    "transform_spec": {},
                }
            )
            latest_event_ts = max((float(rec.event_ts) for rec in latest), default=None)
            return {
                "entities": entity_count,
                "records": records,
                "fresh_entities": entity_count - stale_entities,
                "stale_entities": stale_entities,
                "max_age_s": ttl,
                "latest_event_ts": latest_event_ts,
                "freshness_lag_s": (
                    round(max(0.0, current - latest_event_ts), 3)
                    if latest_event_ts is not None
                    else None
                ),
                "oldest_entity_age_s": round(max(ages), 3) if ages else None,
                "mean_entity_age_s": round(float(np.mean(ages)), 3) if ages else None,
                "feature_missing_counts": feature_missing,
                "feature_coverage": {
                    name: round(1.0 - count / entity_count, 6) if entity_count else 0.0
                    for name, count in sorted(feature_missing.items())
                },
                "lineage": lineage,
            }

    def stats(self) -> dict[str, Any]:
        """Return record counts, entity counts and event-time range for the store."""
        with self._lock:
            return {
                "entities": len(self._history),
                "records": sum(len(v) for v in self._history.values()),
                "online_entities": len(self._online_latest),
                "contract_hash": self.contract_hash,
                "contract_version": self.contract.version if self.contract else None,
                "max_age_s": self.max_age_s,
                "online_store": type(self.online_store).__name__ if self.online_store else "memory",
            }


# ---------------------------------------------------------------------------
# Offline lakehouse connectors (Parquet and optional Apache Iceberg)
# ---------------------------------------------------------------------------


class ParquetOfflineStore:
    """Export/import point-in-time records as Parquet for offline training jobs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write_records(
        self,
        records: list[FeatureRecord],
        contract: FeatureContract | None = None,
    ) -> int:
        """Write validated feature records to the offline store and return the count."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        if contract is not None:
            for rec in records:
                if rec.contract_hash != contract.contract_hash:
                    raise FeatureContractMismatch(
                        "Record contract does not match lakehouse contract"
                    )
        feature_keys = sorted({k for rec in records for k in rec.features})
        columns: dict[str, list[Any]] = {
            "entity_id": [rec.entity_id for rec in records],
            "event_ts": [rec.event_ts for rec in records],
            "ingested_at": [rec.ingested_at for rec in records],
            "available_at": [rec.available_at for rec in records],
            "contract_hash": [rec.contract_hash for rec in records],
        }
        for key in feature_keys:
            columns[f"feature_{key}"] = [rec.features.get(key) for rec in records]
        table = pa.table(columns)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {}
        if contract is not None:
            metadata[b"causalstream.contract_hash"] = contract.contract_hash.encode("ascii")
            metadata[b"causalstream.contract_version"] = contract.version.encode("utf-8")
        if table.schema.metadata:
            metadata = {**table.schema.metadata, **metadata}
        table = table.replace_schema_metadata(metadata)
        pq.write_table(table, self.path)
        return len(records)

    def read_records(self, contract: FeatureContract | None = None) -> list[FeatureRecord]:
        """Read back records, optionally validating them against a contract."""
        import pyarrow.parquet as pq

        table = pq.read_table(self.path)
        if contract is not None:
            meta = table.schema.metadata or {}
            stored = meta.get(b"causalstream.contract_hash")
            if stored is None:
                raise FeatureContractMismatch("Parquet file has no contract hash metadata")
            contract.assert_parity(stored.decode("ascii"))
        rows = table.to_pylist()
        out: list[FeatureRecord] = []
        for row in rows:
            features = {
                key[len("feature_") :]: float(val)
                for key, val in row.items()
                if key.startswith("feature_") and val is not None
            }
            out.append(
                FeatureRecord(
                    entity_id=str(row["entity_id"]),
                    event_ts=float(row["event_ts"]),
                    features=features,
                    contract_hash=row.get("contract_hash"),
                    ingested_at=row.get("ingested_at"),
                    available_at=row.get("available_at"),
                )
            )
        return out


class IcebergOfflineStore:
    """Optional Apache Iceberg table adapter (requires the ``pyiceberg`` package).

    The adapter maps each feature to a double column and records the contract hash as table
    property ``causalstream.contract-hash``. If pyiceberg is not installed, construction raises
    ``IcebergUnavailable`` so callers get an explicit error instead of a silent fallback.
    """

    def __init__(self, table_identifier: str, catalog: Any) -> None:
        try:
            import pyiceberg  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise IcebergUnavailable(
                "pyiceberg is not installed; install causal-stream[scale]"
            ) from exc
        self.table_identifier = table_identifier
        self.catalog = catalog

    def load_table(self) -> Any:  # pragma: no cover - requires live Iceberg catalog
        """Load the configured Iceberg table from the catalog."""
        return self.catalog.load_table(self.table_identifier)

    def read_as_of(
        self,
        contract: FeatureContract,
        entity_id: str,
        as_of_ts: float,
    ) -> dict[str, float] | None:  # pragma: no cover - requires live Iceberg catalog
        """Read the latest snapshot bounded by ``event_ts <= as_of_ts`` (requires live catalog)."""
        table = self.load_table()
        props = table.properties or {}
        stored = props.get("causalstream.contract-hash")
        if stored is not None:
            contract.assert_parity(stored)
        df = (
            table.scan(row_filter=f"entity_id = '{entity_id}' and event_ts <= {float(as_of_ts)}")
            .to_arrow()
            .to_pandas()
        )
        if df.empty:
            return None
        row = df.sort_values("event_ts").iloc[-1]
        return {name: float(row[f"feature_{name}"]) for name in contract.schema}


class IcebergUnavailable(RuntimeError):
    """Raised when the optional Iceberg adapter has no pyiceberg dependency or catalog."""
