#!/usr/bin/env python3
"""Start a seeded single-host CausalStream API target for local load tests.

This launcher is a test fixture, not a production server. It runs one uvicorn
process per API (customer + Ops) on a loopback interface with SQLite state,
disables the generic HTTP rate limiter, creates one tenant with a high per-key
QPS limit, and seeds a small deterministic synthetic catalog and interaction
history. Every value is synthetic; no customer data or secrets are used.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TENANT = "acme"
API_KEY = "cs_load_test_key_12345678"
OPS_KEY = "ops_load_test_key_12345678"
CATALOG_SIZE = 64


def _catalog_items(n: int) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for index in range(n):
        group = index % 8
        offset = index // 8
        embedding = [0.02 * (offset + 1) for _ in range(8)]
        embedding[group] = 1.0
        items.append(
            {
                "item_id": 100 + index,
                "embedding": embedding,
                "uplift": 0.1 + 0.005 * index,
                "popularity": float(n - index),
                "metadata": {
                    "categories": [f"cat{group}"],
                    "price": 10 + index,
                    "seller": f"s{index % 4}",
                    "available": True,
                    "eligible": True,
                },
            }
        )
    return items


def _interaction_events(n_items: int) -> list[dict[str, object]]:
    now = time.time()
    events: list[dict[str, object]] = []
    for user in range(8):
        for step in range(4):
            item_id = 100 + (user % 8) * (n_items // 8) + step
            events.append(
                {
                    "event_id": f"load-imp-{user}-{step}",
                    "request_id": "load-seed",
                    "item_id": item_id,
                    "event_type": "impression",
                    "user_id": f"u{user}",
                    "timestamp": now - 3600 + user * 60 + step,
                }
            )
            events.append(
                {
                    "event_id": f"load-clk-{user}-{step}",
                    "request_id": "load-seed",
                    "item_id": item_id,
                    "event_type": "click",
                    "user_id": f"u{user}",
                    "value": 1.0,
                    "timestamp": now - 3599 + user * 60 + step,
                }
            )
    return events


def main() -> int:
    api_port = int(os.environ.get("LOAD_API_PORT", "8100"))
    ops_port = int(os.environ.get("LOAD_OPS_PORT", "8101"))
    default_dir = str(Path(tempfile.gettempdir()) / "causalstream_load_target")
    base = Path(os.environ.get("LOAD_DIR", default_dir))
    catalog_size = int(os.environ.get("LOAD_CATALOG_SIZE", str(CATALOG_SIZE)))
    qps_limit = float(os.environ.get("LOAD_QPS_LIMIT", "100000"))

    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    os.environ["CAUSALSTREAM_EVIDENCE_SIGNING_KEY"] = (
        "demo-evidence-signing-key-not-for-production-0001"
    )
    os.environ["CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID"] = "load-key-1"
    os.environ["CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE"] = "0"
    os.environ["CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE"] = "0"

    import uvicorn

    from causal_stream.api import build_customer_app
    from causal_stream.internal_api import build_ops_app
    from causal_stream.state import PlatformState, bootstrap_state_from_env

    state = PlatformState(
        state_db_path=str(base / "state.sqlite3"),
        audit_log_path=str(base / "audit.jsonl"),
        ingestion_db_path=str(base / "ingestion.sqlite3"),
        feature_history_db_path=str(base / "features.sqlite3"),
    )
    bootstrap_state_from_env(
        state,
        {
            "CAUSALSTREAM_TENANTS_JSON": json.dumps(
                [
                    {
                        "tenant_id": TENANT,
                        "name": "Load test tenant",
                        "api_key": API_KEY,
                        "qps_limit": qps_limit,
                        "monthly_event_quota": 10_000_000,
                    }
                ]
            )
        },
    )
    state.register_catalog_items(TENANT, _catalog_items(catalog_size))
    state.ingest_events(TENANT, _interaction_events(catalog_size))

    customer_app = build_customer_app(state, bootstrap_env=False)
    ops_app = build_ops_app(state, ops_api_key=OPS_KEY, ops_totp_secret="", bootstrap_env=False)

    def serve(app: object, port: int) -> None:
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="warning", access_log=False
        )
        uvicorn.Server(config).run()

    threads = [
        threading.Thread(target=serve, args=(customer_app, api_port), daemon=True),
        threading.Thread(target=serve, args=(ops_app, ops_port), daemon=True),
    ]
    for thread in threads:
        thread.start()

    for port, path in ((api_port, "/healthz"), (ops_port, "/healthz")):
        url = f"http://127.0.0.1:{port}{path}"
        deadline = time.time() + 20.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=1.0) as response:  # nosec B310
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            print(f"health check failed for {url}", file=sys.stderr)
            return 1

    (base / "ready.json").write_text(
        json.dumps(
            {
                "ready_at": time.time(),
                "api_port": api_port,
                "ops_port": ops_port,
                "tenant": TENANT,
                "catalog_size": catalog_size,
                "qps_limit": qps_limit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"status": "ready", "api_port": api_port, "ops_port": ops_port}), flush=True)
    try:
        while any(thread.is_alive() for thread in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
