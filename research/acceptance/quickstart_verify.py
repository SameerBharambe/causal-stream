"""Fresh-process quickstart verification for the final-upgrade Customer and Ops APIs.

Starts two real Uvicorn processes on fresh temp SQLite state, then checks auth,
OpenAPI reachability, feature lifecycle, a long-tail experience and the verifiable
decision record. No credentials are written to the output artifact.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".venv" / "bin" / "python"
WRITE_KEY = "cs_test_quick_verify_write_key_12345678"
READ_KEY = "cs_test_quick_verify_read_key_12345678"
OPS_KEY = "ops_test_quick_verify_key_12345678"
CUSTOMER_PORT = 8210
OPS_PORT = 8211


def _request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request_headers = dict(headers or {})
    if payload is not None:
        request_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            try:
                parsed = json.loads(body) if body else None
            except json.JSONDecodeError:
                parsed = body
            return response.status, parsed
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            parsed = json.loads(body) if body else None
        except json.JSONDecodeError:
            parsed = body
        return exc.code, parsed


def _wait_for(url: str, headers: dict[str, str], proc: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early for {url} (code {proc.returncode})")
        try:
            status, _ = _request("GET", url, headers=headers, timeout=2.0)
            if status == 200:
                return
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"server did not become ready: {url}")


def run(output: Path | None) -> tuple[int, dict[str, Any]]:
    tmp = Path(tempfile.mkdtemp(prefix="causalstream_quickstart_"))
    state_db = tmp / "state.sqlite3"
    env = os.environ.copy()
    env.update(
        {
            "CAUSALSTREAM_STATE_DB_PATH": str(state_db),
            "CAUSALSTREAM_TENANTS_JSON": json.dumps(
                [
                    {
                        "tenant_id": "acme",
                        "name": "Quickstart Acme",
                        "api_key": WRITE_KEY,
                        "scopes": ["read", "rank", "events", "ope", "features", "admin"],
                    },
                    {
                        "tenant_id": "reader",
                        "name": "Quickstart Reader",
                        "api_key": READ_KEY,
                        "scopes": ["read"],
                    },
                ]
            ),
            "CAUSALSTREAM_OPS_API_KEY": OPS_KEY,
            "CAUSALSTREAM_RATE_LIMIT_PER_MINUTE": "0",
            "CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE": "0",
            "CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE": "0",
        }
    )
    customer_log = tmp / "customer.log"
    ops_log = tmp / "ops.log"
    customer_url = f"http://127.0.0.1:{CUSTOMER_PORT}"
    ops_url = f"http://127.0.0.1:{OPS_PORT}"
    write_headers = {"X-API-Key": WRITE_KEY}
    read_headers = {"X-API-Key": READ_KEY}
    ops_headers = {"X-Ops-Key": OPS_KEY}

    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail is not None else "")
        )

    customer: subprocess.Popen[bytes] | None = None
    ops: subprocess.Popen[bytes] | None = None
    completed = False
    try:
        with customer_log.open("wb") as clog:
            customer = subprocess.Popen(
                [
                    str(PYTHON),
                    "-m",
                    "uvicorn",
                    "causal_stream.api:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(CUSTOMER_PORT),
                ],
                cwd=ROOT,
                env=env,
                stdout=clog,
                stderr=subprocess.STDOUT,
            )
        _wait_for(f"{customer_url}/healthz", {}, customer)
        with ops_log.open("wb") as olog:
            ops = subprocess.Popen(
                [
                    str(PYTHON),
                    "-m",
                    "uvicorn",
                    "causal_stream.internal_api:create_app",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(OPS_PORT),
                ],
                cwd=ROOT,
                env=env,
                stdout=olog,
                stderr=subprocess.STDOUT,
            )
        _wait_for(f"{ops_url}/v1/ops/health", ops_headers, ops)

        status, payload = _request("GET", f"{customer_url}/healthz")
        record("customer_health", status == 200 and isinstance(payload, dict), status)
        status, _ = _request("GET", f"{customer_url}/v1/overview")
        record("customer_missing_key_401", status == 401, status)
        status, _ = _request(
            "GET",
            f"{customer_url}/v1/overview",
            headers={"X-API-Key": "cs_test_wrong_key_12345678"},
        )
        record("customer_wrong_key_401", status == 401, status)
        status, payload = _request("GET", f"{customer_url}/v1/overview", headers=write_headers)
        record(
            "customer_overview_200", status == 200 and payload.get("tenant_id") == "acme", status
        )
        status, _ = _request("GET", f"{ops_url}/v1/ops/health")
        record("ops_missing_key_401", status == 401, status)
        status, ops_health = _request("GET", f"{ops_url}/v1/ops/health", headers=ops_headers)
        record(
            "ops_health_200_real_fields",
            status == 200
            and any(k in ops_health for k in ("audit_integrity", "telemetry", "tenants")),
            status,
        )

        status, customer_openapi = _request("GET", f"{customer_url}/openapi.json")
        customer_paths = sorted((customer_openapi or {}).get("paths", {}))
        record(
            "customer_openapi_has_new_fields_routes",
            status == 200
            and "/v1/features/contract" in customer_paths
            and "/v1/recommendations/preview" in customer_paths,
            len(customer_paths),
        )
        status, ops_openapi = _request("GET", f"{ops_url}/openapi.json")
        ops_paths = sorted((ops_openapi or {}).get("paths", {}))
        record("ops_openapi_reachable", status == 200 and len(ops_paths) > 0, len(ops_paths))

        contract_payload = {
            "version": "quickstart-v1",
            "name": "quickstart_customer_features",
            "schema": {"demand": "float", "loyalty": "float", "promo_opt_in": "bool"},
            "transform_spec": {"demand": "log1p"},
            "dependencies": {"source": "quickstart_events"},
            "max_age_s": 3600.0,
            "entity": "customer",
            "owner": "quickstart-team",
            "description": "Quickstart synthetic feature contract",
            "missing_value_policy": "fill_zero",
        }
        status, _ = _request(
            "POST",
            f"{customer_url}/v1/features/contract",
            headers=write_headers,
            payload=contract_payload,
        )
        record("create_feature_contract_lifecycle_fields", status == 200, status)
        status, _ = _request(
            "POST",
            f"{customer_url}/v1/features/contract",
            headers=read_headers,
            payload=contract_payload,
        )
        record("read_only_key_write_403", status == 403, status)

        now = time.time()
        status, _ = _request(
            "POST",
            f"{customer_url}/v1/features/events",
            headers=write_headers,
            payload={
                "events": [
                    {
                        "entity_id": f"u{i}",
                        "event_ts": now - 20.0 + i,
                        "features": {"demand": 1.0 + i, "loyalty": 0.5, "promo_opt_in": i % 2 == 0},
                    }
                    for i in range(4)
                ]
            },
        )
        record("ingest_feature_events", status == 200, status)
        status, snapshot = _request("GET", f"{customer_url}/v1/features", headers=write_headers)
        registry = (snapshot or {}).get("registry") or {}
        freshness = (snapshot or {}).get("freshness") or {}
        record(
            "features_registry_and_freshness",
            status == 200
            and registry.get("entity") == "customer"
            and registry.get("owner") == "quickstart-team"
            and (snapshot or {}).get("contract", {}).get("missing_value_policy") == "fill_zero"
            and freshness.get("fresh_entities") == 4
            and freshness.get("feature_coverage"),
            {
                "entity": registry.get("entity"),
                "owner": registry.get("owner"),
                "fresh_entities": freshness.get("fresh_entities"),
            },
        )

        items = []
        for i in range(6):
            items.append(
                {
                    "item_id": 100 + i,
                    "embedding": [1.0 if j == i % 3 else 0.05 for j in range(3)],
                    "uplift": 0.1 + 0.01 * i,
                    "popularity": 6 - i,
                    "metadata": {"categories": [f"cat{i % 3}"], "price": 10 + i},
                }
            )
        status, _ = _request(
            "POST",
            f"{customer_url}/v1/catalog/items",
            headers=write_headers,
            payload={"items": items},
        )
        record("catalog_items_created", status == 200, status)
        status, exp_created = _request(
            "POST",
            f"{customer_url}/v1/recommendations/experiences",
            headers=write_headers,
            payload={
                "name": "Quickstart long-tail homepage",
                "template_id": "homepage_personalization",
                "k": 2,
                "top_k_retrieve": 10,
                "candidate_sources": [
                    {"source": "popularity", "quota": 10, "params": {"time_aware": True}},
                    {
                        "source": "long_tail",
                        "quota": 5,
                        "params": {"tail_fraction": 0.5, "exploration_weight": 0.2},
                    },
                ],
                "objective": {"long_tail": 0.25},
                "fallback_to_popularity": False,
            },
        )
        exp_id = ((exp_created or {}).get("experience") or {}).get("experience_id")
        record(
            "experience_with_long_tail_source_and_objective",
            status == 200 and bool(exp_id),
            status,
        )

        status, preview = _request(
            "POST",
            f"{customer_url}/v1/recommendations/preview",
            headers=write_headers,
            payload={"experience_id": exp_id, "user_id": "u0", "k": 2},
        )
        decision = (preview or {}).get("decision_record") if isinstance(preview, dict) else None
        record(
            "preview_decision_record_preview_only",
            status == 200
            and isinstance(decision, dict)
            and decision.get("schema_version") == "causalstream.decision-record.v1"
            and decision.get("execution", {}).get("status") == "preview_only"
            and decision.get("evaluation_eligibility", {}).get("eligible_for_ope") is False
            and bool(decision.get("record_digest")),
            {
                "status": status,
                "execution": (decision or {}).get("execution", {}).get("status"),
                "eligible_for_ope": (decision or {})
                .get("evaluation_eligibility", {})
                .get("eligible_for_ope"),
            },
        )

        # Only the two synthetic, non-secret fixture keys are referenced here.
        summary = {
            "checks_total": len(checks),
            "checks_passed": sum(1 for c in checks if c["ok"]),
            "checks_failed": sum(1 for c in checks if not c["ok"]),
            "customer_openapi_paths": len(customer_paths),
            "ops_openapi_paths": len(ops_paths),
            "checks": checks,
        }
        ok = summary["checks_failed"] == 0
        completed = ok
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            output.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
        return (0 if ok else 1), summary
    finally:
        for proc in (ops, customer):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        # Keep logs only on failure/exception so operators can inspect; otherwise remove temp dir.
        failed = (not completed) or any(not c["ok"] for c in checks)
        if failed:
            print(f"server logs retained in {tmp}")
        else:
            for name in ("customer.log", "ops.log", "state.sqlite3"):
                path = tmp / name
                if path.exists():
                    path.unlink()
            with contextlib.suppress(OSError):
                tmp.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    code, _ = run(args.output)
    return code


if __name__ == "__main__":
    sys.exit(main())
