#!/usr/bin/env python3
"""Measure point-in-time feature reads through the PlatformState feature store.

Synthetic in-process workload: no dataset is downloaded or consumed. Writes a
deterministic event stream and times serving/as-of reads, while checking
point-in-time correctness (no future leakage, exact latest event).
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_stream.lakehouse import FeatureContract  # noqa: E402
from causal_stream.state import PlatformState  # noqa: E402

OUT = ROOT / "research" / "experiments" / "feature-bench-20261224"
N_ENTITIES = 200
EVENTS_PER_ENTITY = 10
N_QUERIES = 1000
SEED = 20261224


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def main() -> int:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    state = PlatformState()
    state.create_tenant("featurebench")
    contract = FeatureContract(
        version="v1",
        name="ranking",
        schema={"score": "float", "tier": "int"},
        max_age_s=None,
    )
    state.set_feature_contract("featurebench", contract)

    events: list[dict[str, Any]] = []
    for entity_idx in range(N_ENTITIES):
        entity = f"u{entity_idx:04d}"
        ts = 1_000.0 + float(rng.uniform(0.0, 500.0))
        for _step in range(EVENTS_PER_ENTITY):
            ts += float(rng.uniform(1.0, 60.0))
            events.append(
                {
                    "entity_id": entity,
                    "event_ts": round(ts, 4),
                    "features": {
                        "score": round(float(rng.uniform(-5.0, 5.0)), 4),
                        "tier": int(rng.integers(0, 5)),
                    },
                }
            )
    events.sort(key=lambda row: (row["entity_id"], row["event_ts"]))
    write_started = time.perf_counter()
    write_result = state.write_features("featurebench", events)
    write_ms = (time.perf_counter() - write_started) * 1000.0

    # Reference latest-event table per entity for point-in-time checks.
    by_entity: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_entity.setdefault(event["entity_id"], []).append(event)

    latencies: list[float] = []
    mismatches = 0
    future_leaks = 0
    missing = 0
    for _q in range(N_QUERIES):
        entity = f"u{int(rng.integers(0, N_ENTITIES)):04d}"
        history = by_entity[entity]
        anchor = history[int(rng.integers(0, len(history)))]["event_ts"]
        as_of = round(anchor + float(rng.uniform(0.0, 30.0)), 4)
        t0 = time.perf_counter()
        result = state.query_feature(
            "featurebench", entity_id=entity, as_of_ts=as_of, mode="serving"
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        expected = None
        for event in history:
            if event["event_ts"] <= as_of:
                expected = event
            else:
                break
        if result["status"] != "ok" or result["features"] is None:
            missing += 1
            continue
        if result["event_ts"] > as_of + 1e-9:
            future_leaks += 1
        if (
            expected is None
            or abs(float(result["event_ts"]) - float(expected["event_ts"])) > 1e-9
            or float(result["features"]["score"]) != float(expected["features"]["score"])
            or float(result["features"]["tier"]) != float(expected["features"]["tier"])
        ):
            mismatches += 1

    # Training mode parity on the same cutoffs plus an explicit pre-history query.
    as_of_parity_mismatches = 0
    for idx in range(0, N_ENTITIES, 10):
        entity = f"u{idx:04d}"
        history = by_entity[entity]
        as_of = history[len(history) // 2]["event_ts"] + 1.0
        serving = state.query_feature(
            "featurebench", entity_id=entity, as_of_ts=as_of, mode="serving"
        )
        training = state.query_feature(
            "featurebench", entity_id=entity, as_of_ts=as_of, mode="as_of"
        )
        if (
            serving["features"] != training["features"]
            or serving["event_ts"] != training["event_ts"]
            or serving["status"] != training["status"]
        ):
            as_of_parity_mismatches += 1
    pre_history = state.query_feature(
        "featurebench", entity_id="u0000", as_of_ts=0.0, mode="serving"
    )
    snapshot = state.features_snapshot("featurebench")
    state.close()

    results = {
        "status": "SYNTHETIC_MICROBENCHMARK",
        "seed": SEED,
        "python": platform.python_version(),
        "n_entities": N_ENTITIES,
        "events_written": len(events),
        "read_mode": "serving",
        "n_queries": N_QUERIES,
        "write_ms": round(write_ms, 3),
        "write_events_per_s": round(len(events) / max(write_ms / 1000.0, 1e-9), 1),
        "read_latency": _percentiles(latencies),
        "read_latency_ms": {
            "p50": round(statistics.median(latencies), 4),
            "p95": round(float(np.percentile(latencies, 95)), 4),
            "p99": round(float(np.percentile(latencies, 99)), 4),
        },
        "correctness": {
            "status_ok": N_QUERIES - missing,
            "status_missing": missing,
            "future_leaks": future_leaks,
            "latest_event_mismatches": mismatches,
            "as_of_mode_parity_checks": len(range(0, N_ENTITIES, 10)),
            "as_of_mode_parity_mismatches": as_of_parity_mismatches,
            "pre_history_status": pre_history["status"],
            "pre_history_degraded": pre_history["degraded"],
        },
        "interface": "PlatformState.set_feature_contract/write_features/query_feature",
        "store_stats": snapshot.get("stats"),
        "write_result": write_result,
        "limitations": [
            "Synthetic in-process events, one tenant, one process, no concurrent writers or HTTP layer.",
            "No external online store (Redis etc.); reads hit the in-process cache/store.",
            "Latencies exclude network, serialization and auth; not a production capacity plan.",
        ],
        "runtime_s": round(time.time() - started, 3),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
