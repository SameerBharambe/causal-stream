from __future__ import annotations

import importlib.util
import time
from dataclasses import replace

import numpy as np
import pytest

from causal_stream.lakehouse import (
    FeatureContract,
    FeatureContractError,
    FeatureContractMismatch,
    FeatureRecord,
    IcebergOfflineStore,
    IcebergUnavailable,
    InMemoryOnlineStore,
    ParquetOfflineStore,
    PointInTimeFeatureStore,
    RedisOnlineStore,
    StaleFeatureError,
)


def _contract(**overrides) -> FeatureContract:
    kwargs = dict(
        version="v1",
        name="demand",
        schema={"demand": "float", "stock": "float", "promo": "bool"},
        transform_spec={"demand": "log1p", "stock": "identity"},
        max_age_s=60.0,
    )
    kwargs.update(overrides)
    return FeatureContract(**kwargs)


def test_feature_contract_hash_is_versioned_and_order_independent() -> None:
    c1 = _contract()
    c2 = _contract(schema={"promo": "bool", "stock": "float", "demand": "float"})
    assert c1.contract_hash == c2.contract_hash
    assert len(c1.contract_hash) == 64
    assert c1.short_hash == c1.contract_hash[:12]
    c1.assert_parity(c2)
    c1.assert_parity(c1.contract_hash)

    variants = [
        _contract(version="v2"),
        _contract(transform_spec={"demand": "log1p", "stock": "zscore"}),
        _contract(schema={"demand": "float", "stock": "float"}),
        _contract(name="other"),
    ]
    for variant in variants:
        assert variant.contract_hash != c1.contract_hash
        with pytest.raises(FeatureContractMismatch):
            c1.assert_parity(variant)
        with pytest.raises(FeatureContractMismatch):
            c1.assert_parity("0" * 64)
    # BLK-16: TTL is part of the v2 contract identity hash.
    assert c1.canonical_payload()["hash_scheme"] == FeatureContract.HASH_SCHEME
    assert c1.canonical_payload()["max_age_s"] == 60.0
    assert _contract(max_age_s=10.0).contract_hash != c1.contract_hash
    assert _contract(max_age_s=None).contract_hash != c1.contract_hash
    assert _contract(max_age_s=60.0).contract_hash == c1.contract_hash
    # The v1 legacy hash (no TTL) stays available only for auditing frozen artifacts.
    assert _contract(max_age_s=10.0).legacy_contract_hash == c1.legacy_contract_hash
    assert c1.legacy_contract_hash != c1.contract_hash
    assert c1.legacy_contract_hash_for_audit(c1.legacy_contract_hash) is True
    with pytest.raises(ValueError):
        FeatureContract(version="", schema={"a": "float"})
    with pytest.raises(ValueError):
        FeatureContract(version="v1", schema={})
    with pytest.raises(ValueError):
        FeatureContract(version="v1", schema={"a": "unknown"})


def test_feature_contract_validates_schema_and_types() -> None:
    contract = _contract()
    clean = contract.validate_features({"demand": 2, "stock": 1.5, "promo": True})
    assert clean == {"demand": 2.0, "stock": 1.5, "promo": 1.0}
    assert isinstance(clean["promo"], float)
    with pytest.raises(FeatureContractError):
        contract.validate_features({"demand": 1.0, "stock": 2.0})
    with pytest.raises(FeatureContractError):
        contract.validate_features({"demand": 1.0, "stock": 2.0, "promo": True, "extra": 1.0})
    with pytest.raises(FeatureContractError):
        contract.validate_features({"demand": float("nan"), "stock": 2.0, "promo": True})
    with pytest.raises(FeatureContractError):
        contract.validate_features({"demand": "text", "stock": 2.0, "promo": True})
    # bool schema rejects numeric values; string categoricals become deterministic hashes.
    bool_contract = FeatureContract(version="v1", schema={"flag": "bool", "cat": "str"})
    with pytest.raises(FeatureContractError):
        bool_contract.validate_features({"flag": 1.5, "cat": "a"})
    first = bool_contract.validate_features({"flag": True, "cat": "shoes"})
    second = bool_contract.validate_features({"flag": True, "cat": "shoes"})
    other = bool_contract.validate_features({"flag": True, "cat": "bags"})
    assert first["cat"] == second["cat"] != other["cat"]


def test_point_in_time_fuzz_never_reads_future_records() -> None:
    rng = np.random.default_rng(123)
    store = PointInTimeFeatureStore()
    timestamps_by_entity: dict[str, list[float]] = {"e1": [], "e2": [], "e3": []}
    events = []
    for entity in timestamps_by_entity:
        for i in range(120):
            ts = float(rng.integers(0, 10_000))
            events.append((entity, ts, {"value": float(i)}))
            timestamps_by_entity[entity].append(ts)
    rng.shuffle(events)
    for entity, ts, features in events:
        store.write(entity, ts, features)

    queries: list[tuple[str, float]] = []
    for _ in range(300):
        entity = str(rng.choice(["e1", "e2", "e3", "missing"]))
        as_of = float(rng.integers(-100, 10_500))
        queries.append((entity, as_of))
        got = store.get_as_of(entity, as_of)
        if got is None:
            assert entity == "missing" or not any(t <= as_of for t in timestamps_by_entity[entity])
        else:
            # The naive reference is the latest event at or before as_of.
            assert entity in timestamps_by_entity
            assert any(t <= as_of for t in timestamps_by_entity[entity])
    audit = store.leakage_audit(queries)
    assert audit["zero_leakage"] is True
    assert audit["violations"] == 0
    assert audit["invariant"] == "max(feature_ts) <= as_of_ts"

    # Reconstruct which record must be returned for a known entity.
    for entity in timestamps_by_entity:
        hist = sorted(timestamps_by_entity[entity])
        probe = float(np.quantile(hist, 0.5))
        got = store.get_as_of(entity, probe)
        expected = [ts for ts in hist if ts <= probe]
        if expected:
            assert got is not None
        else:
            assert got is None


def test_training_and_serving_reads_enforce_contract_parity() -> None:
    contract = _contract()
    training_store = PointInTimeFeatureStore(contract)
    serving_store = PointInTimeFeatureStore(contract, online_store=InMemoryOnlineStore())
    training_store.write("e1", 100.0, {"demand": 10.0, "stock": 5.0, "promo": True})
    serving_store.write("e1", 100.0, {"demand": 10.0, "stock": 5.0, "promo": True})
    training_store.assert_parity(serving_store)
    training_store.assert_parity(contract.contract_hash)

    training = training_store.read_training("e1", 110.0)
    assert training.status == "ok" and training.degraded is False
    assert training.features == {"demand": 10.0, "stock": 5.0, "promo": 1.0}
    assert training.contract_hash == contract.contract_hash
    assert training.age_s == pytest.approx(10.0)
    serving = serving_store.read_serving("e1", 110.0)
    assert serving.status == "ok" and serving.features == training.features

    other_contract = _contract(transform_spec={"demand": "zscore", "stock": "identity"})
    mismatched_store = PointInTimeFeatureStore(other_contract)
    with pytest.raises(FeatureContractMismatch):
        training_store.assert_parity(mismatched_store)
    with pytest.raises(FeatureContractMismatch):
        training_store.assert_parity(other_contract)
    with pytest.raises(FeatureContractMismatch):
        PointInTimeFeatureStore().assert_parity(training_store)
    legacy_store = PointInTimeFeatureStore()
    legacy_store.write("e1", 100.0, {"demand": 1.0})
    with pytest.raises(FeatureContractMismatch):
        legacy_store.read_training("e1", 110.0)
    with pytest.raises(FeatureContractMismatch):
        legacy_store.read_serving("e1", 110.0)


def test_staleness_ttl_flags_degraded_and_strict_read_fails() -> None:
    contract = _contract(max_age_s=30.0)
    store = PointInTimeFeatureStore(contract, online_store=InMemoryOnlineStore())
    store.write("e1", 100.0, {"demand": 1.0, "stock": 2.0, "promo": False})
    fresh = store.read_serving("e1", 130.0)
    assert fresh.status == "ok" and fresh.features is not None
    stale = store.read_serving("e1", 131.0)
    assert stale.status == "stale" and stale.degraded is True
    assert stale.features is None
    assert stale.age_s == pytest.approx(31.0)
    assert "max_age_s" in (stale.reason or "")
    with pytest.raises(StaleFeatureError):
        store.read_serving("e1", 131.0, strict=True)
    missing = store.read_serving("unknown", 120.0)
    assert missing.status == "missing" and missing.degraded is True
    with pytest.raises(StaleFeatureError):
        store.read_serving("unknown", 120.0, strict=True)
    # Training reads apply the same TTL to historical features.
    training_stale = store.read_training("e1", 140.0)
    assert training_stale.status == "stale" and training_stale.features is None


def test_serving_never_returns_future_record() -> None:
    contract = _contract(max_age_s=100.0)
    store = PointInTimeFeatureStore(contract, online_store=InMemoryOnlineStore())
    store.write("e1", 200.0, {"demand": 9.0, "stock": 1.0, "promo": True})
    result = store.read_serving("e1", 150.0)
    assert result.status == "missing" and result.features is None
    assert "newer than as_of_ts" in (result.reason or "")
    store.write("e1", 120.0, {"demand": 3.0, "stock": 1.0, "promo": False})
    later_online = InMemoryOnlineStore()
    later_online.put(
        "e1",
        {
            "entity_id": "e1",
            "event_ts": 200.0,
            "features": {"demand": 9.0, "stock": 1.0, "promo": 1.0},
            "contract_hash": contract.contract_hash,
        },
    )
    store2 = PointInTimeFeatureStore(contract, online_store=later_online)
    # Only the online payload exists (no memory history) -> fail safe instead of leaking future.
    result2 = store2.read_serving("e1", 150.0)
    assert result2.status == "missing" and result2.features is None


def test_legacy_store_still_works_and_records_contract_hash_when_bound() -> None:
    store = PointInTimeFeatureStore()
    store.write("hex", 10.0, {"x": 1.0})
    store.write("hex", 20.0, {"x": 2.0})
    assert store.get_as_of("hex", 15.0) == {"x": 1.0}
    assert store.get_online("hex") == {"x": 2.0}
    assert store.contract_hash is None
    with pytest.raises(ValueError):
        store.get_as_of("hex", float("nan"))
    with pytest.raises(ValueError):
        store.write("hex", 30.0, {"x": "bad"})


def test_feature_contract_hash_includes_dependencies() -> None:
    base = _contract()
    with_dependency = _contract(dependencies={"source": "orders", "revision": "v1"})
    assert base.contract_hash != with_dependency.contract_hash
    assert with_dependency.dependencies["source"] == "orders"
    with pytest.raises(ValueError):
        _contract(dependencies=[])  # type: ignore[arg-type]


def test_bitemporal_reads_hide_late_arriving_features_until_available() -> None:
    contract = _contract()
    store = PointInTimeFeatureStore(contract)
    store.write(
        "e1",
        100.0,
        {"demand": 10.0, "stock": 2.0, "promo": False},
        ingested_at=1000.0,
        available_at=2000.0,
    )
    store.write(
        "e1",
        90.0,
        {"demand": 5.0, "stock": 2.0, "promo": False},
        ingested_at=500.0,
        available_at=600.0,
    )
    assert store.get_as_of("e1", 100.0, knowledge_ts=1500.0) == {
        "demand": 5.0,
        "stock": 2.0,
        "promo": 0.0,
    }
    assert store.get_as_of("e1", 100.0, knowledge_ts=2000.0) == {
        "demand": 10.0,
        "stock": 2.0,
        "promo": 0.0,
    }
    early = store.read_training("e1", 100.0, knowledge_ts=1500.0)
    assert early.status == "ok" and early.event_ts == 90.0
    assert early.ingested_at == 500.0 and early.available_at == 600.0
    late = store.read_training("e1", 100.0, knowledge_ts=2000.0)
    assert late.status == "ok" and late.event_ts == 100.0 and late.knowledge_ts == 2000.0
    missing = store.read_training("e1", 100.0, knowledge_ts=100.0)
    assert missing.status == "missing" and missing.features is None
    serving_early = store.read_serving("e1", 100.0, knowledge_ts=1500.0)
    assert serving_early.status == "ok" and serving_early.event_ts == 90.0
    with pytest.raises(ValueError):
        store.write(
            "e1",
            110.0,
            {"demand": 1.0, "stock": 1.0, "promo": False},
            ingested_at=2000.0,
            available_at=1000.0,
        )
    with pytest.raises(ValueError):
        store.get_as_of("e1", 100.0, knowledge_ts=float("nan"))

    # Default reads cannot see a feature before its availability time; future knowledge
    # cutoffs are capped at the current wall clock.
    now = time.time()
    store.write(
        "future",
        100.0,
        {"demand": 7.0, "stock": 1.0, "promo": False},
        ingested_at=now,
        available_at=now + 10_000.0,
    )
    assert store.get_as_of("future", now + 1.0) is None
    assert store.read_training("future", now + 1.0).status == "missing"
    assert store.read_serving("future", now + 1.0).status == "missing"
    assert store.read_training("future", now + 1.0, knowledge_ts=now + 20_000.0).status == "missing"
    assert store.get_as_of("future", now + 1.0, knowledge_ts=now + 20_000.0) is None


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.expiry: dict[str, int] = {}
        self.closed = False

    def ping(self) -> bool:
        return True

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.data[key] = value
        if ex is not None:
            self.expiry[key] = ex
        return True

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def delete(self, key: str) -> int:
        self.expiry.pop(key, None)
        return 1 if self.data.pop(key, None) is not None else 0

    def close(self) -> None:
        self.closed = True


def test_redis_online_store_adapter_with_fake_client_and_ttl() -> None:
    fake = _FakeRedis()
    redis_store = RedisOnlineStore(client=fake, prefix="test:")
    redis_store.put("e1", {"event_ts": 1.0, "features": {"a": 2.0}}, ttl_s=30.5)
    assert fake.expiry["test:e1"] == 31
    assert redis_store.get("e1")["features"] == {"a": 2.0}
    redis_store.delete("e1")
    assert redis_store.get("e1") is None
    redis_store.close()
    assert fake.closed is False  # externally owned client is not closed

    # Externally supplied clients remain owned by the caller.
    external = _FakeRedis()
    external_store = RedisOnlineStore(client=external)
    external_store.close()
    assert external.closed is False

    contract = _contract()
    cache = InMemoryOnlineStore()
    store = PointInTimeFeatureStore(contract, online_store=cache)
    store.write("e1", 100.0, {"demand": 7.0, "stock": 1.0, "promo": True})
    read = store.read_serving("e1", 110.0)
    assert read.status == "ok" and read.features is not None and read.features["demand"] == 7.0
    with pytest.raises(ValueError):
        RedisOnlineStore()


def test_online_store_outage_degrades_safely_with_callback() -> None:
    contract = _contract()
    fallbacks: list[str] = []

    class FailingCache:
        def put(self, entity_id, payload, ttl_s=None):
            raise ConnectionError("redis down")

        def get(self, entity_id):
            raise ConnectionError("redis down")

        def delete(self, entity_id):
            return None

        def close(self):
            return None

    store = PointInTimeFeatureStore(
        contract,
        online_store=FailingCache(),
        on_online_fallback=lambda entity, exc: fallbacks.append(entity),
    )
    store.write("e1", 100.0, {"demand": 7.0, "stock": 1.0, "promo": True})
    assert fallbacks == ["e1"]
    read = store.read_serving("e1", 110.0)
    assert read.status == "ok" and read.features is not None
    assert fallbacks == ["e1", "e1"]
    assert read.degraded is True and "online store unavailable" in (read.reason or "")


def test_serving_prefers_newer_memory_over_stale_cache_and_recovers() -> None:
    contract = _contract(max_age_s=200.0)

    class FlakyCache:
        def __init__(self) -> None:
            self.data: dict[str, dict] = {}
            self.fail_put = False
            self.fail_get = False

        def put(self, entity_id, payload, ttl_s=None):
            if self.fail_put:
                raise ConnectionError("redis write failed")
            self.data[entity_id] = payload

        def get(self, entity_id):
            if self.fail_get:
                raise ConnectionError("redis read failed")
            return self.data.get(entity_id)

        def delete(self, entity_id):
            self.data.pop(entity_id, None)

        def close(self):
            return None

    cache = FlakyCache()
    store = PointInTimeFeatureStore(contract, online_store=cache)
    store.write("e1", 100.0, {"demand": 7.0, "stock": 1.0, "promo": True})
    assert cache.data["e1"]["event_ts"] == 100.0

    # Cache write fails: memory has ts=200 but cache is stuck at ts=100.
    cache.fail_put = True
    store.write("e1", 200.0, {"demand": 9.0, "stock": 1.0, "promo": False})
    assert store.online_store_degraded is True
    cache.fail_put = False  # cache write path recovers before the next serving read
    read = store.read_serving("e1", 250.0)
    assert read.status == "ok" and read.features is not None
    assert read.event_ts == 200.0 and read.features["demand"] == 9.0
    # The read repaired the cache and cleared degradation.
    assert cache.data["e1"]["event_ts"] == 200.0
    assert store.online_store_degraded is False
    read2 = store.read_serving("e1", 250.0)
    assert read2.status == "ok" and read2.event_ts == 200.0
    assert read2.features is not None and read2.features["demand"] == 9.0
    assert read2.degraded is False

    # If the repair also fails, serving still returns the newest memory record but flags degraded.
    cache.fail_put = True
    store.write("e1", 300.0, {"demand": 11.0, "stock": 1.0, "promo": True})
    read3 = store.read_serving("e1", 350.0)
    assert read3.status == "ok" and read3.event_ts == 300.0
    assert read3.features is not None and read3.features["demand"] == 11.0
    assert read3.degraded is True and "online store unavailable" in (read3.reason or "")

    # Cache outage on reads also recovers once the cache is reachable again.
    cache.fail_get = True
    read4 = store.read_serving("e1", 350.0)
    assert read4.status == "ok" and read4.event_ts == 300.0
    assert read4.degraded is True
    cache.fail_get = False
    cache.fail_put = False
    read5 = store.read_serving("e1", 350.0)
    assert read5.status == "ok" and read5.event_ts == 300.0
    assert read5.degraded is False
    assert store.online_store_degraded is False


def test_parquet_offline_store_roundtrip_and_contract_metadata(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    contract = _contract()
    records = [
        FeatureRecord(
            entity_id="e1",
            event_ts=100.0,
            features={"demand": 1.0, "stock": 2.0, "promo": 1.0},
            contract_hash=contract.contract_hash,
        ),
        FeatureRecord(
            entity_id="e2",
            event_ts=110.0,
            features={"demand": 3.0, "stock": 4.0, "promo": 0.0},
            contract_hash=contract.contract_hash,
        ),
    ]
    path = tmp_path / "features.parquet"
    store = ParquetOfflineStore(path)
    assert store.write_records(records, contract) == 2
    loaded = store.read_records(contract)
    assert [r.entity_id for r in loaded] == ["e1", "e2"]
    assert loaded[0].features == records[0].features
    assert loaded[1].contract_hash == contract.contract_hash

    other = _contract(version="v2")
    with pytest.raises(FeatureContractMismatch):
        store.read_records(other)
    with pytest.raises(FeatureContractMismatch):
        store.write_records([replace(records[0], contract_hash=other.contract_hash)], contract)


def test_iceberg_adapter_reports_missing_dependency_clearly() -> None:
    if importlib.util.find_spec("pyiceberg") is not None:
        pytest.skip("pyiceberg installed; live catalog not available in unit tests")
    with pytest.raises(IcebergUnavailable):
        IcebergOfflineStore("db.features", catalog=object())
