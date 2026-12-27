from __future__ import annotations

from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from causal_stream.api import build_customer_app
from causal_stream.internal_api import build_ops_app
from causal_stream.state import PlatformState


@dataclass
class ApiEnv:
    platform: PlatformState
    customer: TestClient
    ops: TestClient
    customer_key: str
    ops_key: str
    tenant_id: str


@pytest.fixture
def api_env() -> ApiEnv:
    # Generous latency budget keeps functional tests stable on shared CI; timeout fallback is
    # tested explicitly with a tiny per-request timeout_ms.
    platform = PlatformState(rank_timeout_ms=1000.0)
    tenant, key = platform.create_tenant("acme", api_key="cs_test_customer_key_12345")
    ops_key = "ops_test_secret_key_12345"
    customer_app = build_customer_app(platform, bootstrap_env=False)
    ops_app = build_ops_app(platform, ops_api_key=ops_key, bootstrap_env=False)
    _ = tenant
    with TestClient(customer_app) as customer, TestClient(ops_app) as ops:
        yield ApiEnv(
            platform=platform,
            customer=customer,
            ops=ops,
            customer_key=key,
            ops_key=ops_key,
            tenant_id="acme",
        )
    platform.close()
