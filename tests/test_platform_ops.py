from __future__ import annotations

import base64
import csv
import io
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from causal_stream.internal_api import build_ops_app, generate_totp, verify_totp
from causal_stream.monitoring import (
    DriftMonitor,
    LatencyTracker,
    population_stability_index,
    sample_ratio_mismatch,
)
from causal_stream.rollout import (
    InvalidRolloutTransition,
    PromotionBlockedError,
    RolloutStage,
    RolloutStateMachine,
)
from causal_stream.state import (
    PlatformState,
    StateError,
    StreamHealthTracker,
    UsageMeter,
    audit_log_path_from_env,
    bootstrap_state_from_env,
    extract_client_ip,
    reset_audit_ip,
    set_audit_ip,
    trust_proxy_headers_from_env,
)


def test_rollout_state_machine_sequence_gate_and_traffic_buckets() -> None:
    machine = RolloutStateMachine(candidate_policy="cand", baseline_policy="baseline")
    assert machine.stage == RolloutStage.SHADOW
    assert machine.traffic_fraction == 0.0
    assert machine.choose_variant("anything") == "baseline"
    assert machine.snapshot()["can_advance"] is True

    with pytest.raises(PromotionBlockedError):
        machine.advance(gate=None, reason="no gate")
    with pytest.raises(PromotionBlockedError):
        machine.advance(gate={"passed": False}, reason="failed gate")
    with pytest.raises(PromotionBlockedError):
        machine.advance(gate={"passed": "yes"}, reason="truthy is not enough")
    assert machine.stage == RolloutStage.SHADOW

    t1 = machine.advance(gate={"passed": True}, reason="step 1", timestamp=100.0)
    assert t1.from_stage == "shadow" and t1.to_stage == "canary_5"
    assert machine.stage == RolloutStage.CANARY_5
    assert machine.traffic_fraction == 0.05
    canary_hits = sum(machine.choose_variant(f"user-{i}") == "cand" for i in range(5000))
    assert 150 <= canary_hits <= 360  # around 5% of 5000 = 250
    assert machine.choose_variant("same-user") == machine.choose_variant("same-user")

    machine.advance(gate={"passed": True}, reason="step 2")
    assert machine.stage == RolloutStage.CANARY_25 and machine.traffic_fraction == 0.25
    quarter_hits = sum(machine.choose_variant(f"user-{i}") == "cand" for i in range(5000))
    assert 1050 <= quarter_hits <= 1450

    machine.advance(gate={"passed": True}, reason="step 3")
    assert machine.stage == RolloutStage.PROD_100 and machine.traffic_fraction == 1.0
    assert all(machine.choose_variant(f"u{i}") == "cand" for i in range(20))
    with pytest.raises(InvalidRolloutTransition):
        machine.advance(gate={"passed": True}, reason="past prod")

    rolled = machine.rollback(reason="safety stop", actor="test")
    assert rolled is not None and rolled.to_stage == "rolled_back"
    assert machine.stage == RolloutStage.ROLLED_BACK
    assert machine.traffic_fraction == 0.0
    assert all(machine.choose_variant(f"u{i}") == "baseline" for i in range(20))
    assert machine.rollback(reason="again") is None
    with pytest.raises(InvalidRolloutTransition):
        machine.advance(gate={"passed": True}, reason="must reset first")
    assert len(machine.history()) == 4  # 3 advances + rollback

    reset = machine.reset_to_shadow(reason="new experiment")
    assert reset is not None and machine.stage == RolloutStage.SHADOW
    assert len(machine.history()) == 5
    assert machine.history()[-1]["to_stage"] == "shadow"
    assert machine.history()[-1]["from_stage"] == "rolled_back"

    no_candidate = RolloutStateMachine(candidate_policy=None)
    with pytest.raises(PromotionBlockedError):
        no_candidate.advance(gate={"passed": True}, reason="no candidate")


def test_psi_and_drift_monitor_alerts() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=1000)
    same = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(3.0, 1.0, size=1000)
    assert population_stability_index(ref, same) < 0.05
    assert population_stability_index(ref, shifted) > 0.2
    assert population_stability_index([0.5] * 20, [0.5] * 20) == 0.0
    with pytest.raises(ValueError):
        population_stability_index([], [1.0])

    monitor = DriftMonitor(
        min_samples=20,
        reference_size=50,
        psi_threshold=0.2,
        ece_threshold=0.15,
        ctr_drop_ratio=0.25,
        latency_p99_ms=20.0,
    )
    for _ in range(50):
        monitor.record_rank(5.0, [0.2, 0.3], variant="candidate")
    baseline_report = monitor.evaluate()
    assert baseline_report.alerts == [] and baseline_report.rollback_recommended is False
    for _ in range(30):
        monitor.record_rank(5.0, [0.9, 0.95], variant="candidate")
    psi_report = monitor.evaluate()
    assert psi_report.psi is not None and psi_report.psi > 0.2
    assert [a.code for a in psi_report.alerts] == ["psi_drift"]
    assert psi_report.alerts[0].severity == "warning"
    assert psi_report.rollback_recommended is False  # PSI drift warns; ECE/CTR/latency roll back

    # Reference CTR window: 12/20 = 0.6 is consumed as the reference, not kept in current.
    for i in range(20):
        monitor.record_outcome(label=1 if i < 12 else 0, variant="candidate", score=0.6)
    ref_ctr_report = monitor.evaluate()
    assert ref_ctr_report.reference_ctr == pytest.approx(0.6)
    assert ref_ctr_report.ctr is None
    # Current window: 6/20 = 0.3 -> 50% drop; scores 0.3 keep ECE near 0.
    for i in range(20):
        monitor.record_outcome(label=1 if i < 6 else 0, variant="candidate", score=0.3)
    ctr_report = monitor.evaluate()
    assert ctr_report.ctr == pytest.approx(0.3)
    codes = {a.code for a in ctr_report.alerts}
    assert "ctr_drop" in codes and "ece_regression" not in codes
    assert ctr_report.rollback_recommended is True

    ece_monitor = DriftMonitor(min_samples=20, reference_size=20, psi_threshold=0.2)
    for i in range(20):
        ece_monitor.record_outcome(label=1 if i < 12 else 0, variant="candidate", score=0.6)
    for _ in range(20):
        ece_monitor.record_outcome(label=1, variant="candidate", score=0.1)
    ece_report = ece_monitor.evaluate()
    assert ece_report.ece is not None and ece_report.ece > 0.15
    ece_codes = {a.code for a in ece_report.alerts}
    assert "ece_regression" in ece_codes
    assert ece_report.rollback_recommended is True

    latency_monitor = DriftMonitor(min_samples=10, latency_p99_ms=20.0)
    for _ in range(12):
        latency_monitor.record_rank(25.0, [0.5], variant="baseline")
    latency_report = latency_monitor.evaluate()
    assert latency_report.latency_p99_ms == pytest.approx(25.0)
    assert [a.code for a in latency_report.alerts] == ["latency_p99"]
    assert latency_report.rollback_recommended is True

    pending_monitor = DriftMonitor(min_samples=2, reference_size=5)
    pending_monitor.record_exposure("req-1", 7, 0.8, variant="candidate")
    assert (
        pending_monitor.record_outcome(label=1, variant="candidate", request_id="req-1", item_id=7)
        is True
    )
    assert (
        pending_monitor.record_outcome(label=0, variant="candidate", request_id="req-1", item_id=7)
        is False
    )
    # Baseline labels never alter candidate windows.
    pending_monitor.record_outcome(label=1, variant="baseline", score=0.9)
    with pytest.raises(ValueError):
        pending_monitor.record_outcome(label=2, variant="candidate")
    pending_monitor.reset()
    assert pending_monitor.evaluate().samples == 0


def test_latency_tracker_and_stream_health_tracker() -> None:
    tracker = LatencyTracker(maxlen=10)
    empty = tracker.snapshot()
    assert empty["count"] == 0 and empty["p99_ms"] is None
    for value in range(1, 21):
        tracker.record(float(value))
    snap = tracker.snapshot()
    assert snap["count"] == 10
    assert snap["p50_ms"] == pytest.approx(15.5)
    assert snap["p99_ms"] >= 19.0
    tracker.record(float("nan"))
    assert tracker.snapshot()["count"] == 10

    stream = StreamHealthTracker()
    try:
        assert stream.emit(123, 0.5, 0.2) is True
        assert stream.emit(124, 0.6, 0.1) is True
        info = stream.snapshot()
        assert info["processed_events"] == 2
        assert info["dropped_events"] == 0
        assert info["drop_rate"] == 0.0
        assert info["engine"] in {"cpp20_lockfree_spsc", "python_deque_fallback"}
        assert info["ring_capacity"] in {4096, 4095}
        assert info["queue_depth"] == 0
        assert info["lag_s"] is not None and info["lag_s"] >= 0.0
    finally:
        stream.close()


def test_usage_meter_and_environment_bootstrap() -> None:
    meter = UsageMeter()
    meter.increment("ranked_items_served", 5)
    meter.increment("events_ingested", 3)
    meter.increment("ope_evaluations", 1)
    meter.increment("rank_requests", 2)
    snap = meter.snapshot(monthly_event_quota=10)
    assert snap["billable_units"] == 9
    assert snap["monthly_event_remaining"] == 7
    assert snap["period"].count("-") == 1
    assert "ranked_items_served" in snap["billing_basis"]

    state = bootstrap_state_from_env(
        PlatformState(),
        {
            "CAUSALSTREAM_API_KEYS": "acme:cs_env_key_alpha_12345,beta:cs_env_key_beta_67890",
            "CAUSALSTREAM_CORS_ORIGINS": "http://localhost:5173",
        },
    )
    assert {t.tenant_id for t in state.list_tenants()} == {"acme", "beta"}
    assert state.authenticate_customer("cs_env_key_alpha_12345") is not None
    assert state.authenticate_customer("cs_env_key_beta_67890") is not None
    assert state.authenticate_customer("wrong") is None
    state.close()

    state_json = PlatformState()
    raw = json.dumps(
        [
            {
                "tenant_id": "gamma",
                "name": "Gamma",
                "api_key": "cs_gamma_secret_key_24680",
                "scopes": ["read", "rank"],
                "qps_limit": 3.0,
                "monthly_event_quota": 12,
                "region": "eu-central-1",
            }
        ]
    )
    bootstrap_state_from_env(state_json, {"CAUSALSTREAM_TENANTS_JSON": raw})
    gamma = state_json.get_tenant("gamma")
    assert gamma.name == "Gamma" and gamma.region == "eu-central-1"
    assert gamma.qps_limit == 3.0 and gamma.monthly_event_quota == 12
    auth = state_json.authenticate_customer("cs_gamma_secret_key_24680")
    assert auth is not None and auth[1].scopes == ("read", "rank")
    state_json.close()

    with pytest.raises(StateError):
        bootstrap_state_from_env(PlatformState(), {"CAUSALSTREAM_TENANTS_JSON": "not-json"})
    with pytest.raises(StateError):
        bootstrap_state_from_env(PlatformState(), {"CAUSALSTREAM_API_KEYS": "missing-colon"})
    with pytest.raises(StateError):
        PlatformState().create_tenant("INVALID ID", api_key="cs_valid_key_12345")
    with pytest.raises(StateError):
        PlatformState().create_tenant("valid-id", api_key="short")


def test_ops_app_requires_key_and_enforces_totp_mfa(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError):
        build_ops_app(PlatformState(), ops_api_key="short", bootstrap_env=False)
    with pytest.raises(RuntimeError):
        build_ops_app(
            PlatformState(),
            ops_api_key="ops_key_long_enough",
            ops_totp_secret="not valid base32!!",
            bootstrap_env=False,
        )

    secret_b32 = base64.b32encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    state = PlatformState()
    state.create_tenant("acme", api_key="cs_totp_customer_key_12345")
    ops_key = "ops_totp_secret_key_98765"
    app = build_ops_app(state, ops_api_key=ops_key, ops_totp_secret=secret_b32, bootstrap_env=False)
    assert app.state.ops_auth_configured["totp_required"] is True
    assert "OIDC" in app.state.ops_auth_configured["sso_boundary"]
    now = time.time()
    code = generate_totp(secret_b32, timestamp=now)
    assert len(code) == 6 and code.isdigit()
    assert verify_totp(secret_b32, code, timestamp=now) is True
    assert verify_totp(secret_b32, code, timestamp=now + 30, valid_window=1) is True
    assert verify_totp(secret_b32, code, timestamp=now + 120, valid_window=1) is False
    assert verify_totp(secret_b32, "abcdef", timestamp=now) is False
    assert verify_totp(secret_b32, None, timestamp=now) is False

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/ops/health", headers={"X-Ops-Key": ops_key}).status_code == 401
        wrong = "000000" if code != "000000" else "111111"
        assert (
            client.get(
                "/v1/ops/health", headers={"X-Ops-Key": ops_key, "X-Ops-TOTP": wrong}
            ).status_code
            == 401
        )
        ok = client.get(
            "/v1/ops/health",
            headers={"Authorization": f"Bearer {ops_key}", "X-Ops-TOTP": code},
        )
        assert ok.status_code == 200
        health = ok.json()
        assert health["service"] == "causalstream-ops"
        assert health["tenants"]["total"] == 1
        assert "stream" in health and "latency" in health
        # TOTP codes are single-use: replaying the same code is rejected.
        replay = client.get("/v1/ops/health", headers={"X-Ops-Key": ops_key, "X-Ops-TOTP": code})
        assert replay.status_code == 401
        assert "TOTP" in replay.json()["detail"]
    state.close()

    # Rotating invalid Ops keys from one client address must not bypass backoff.
    monkeypatch.setenv("CAUSALSTREAM_AUTH_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CAUSALSTREAM_AUTH_BACKOFF_BASE_SECONDS", "10")
    rotation_state = PlatformState()
    rotation_app = build_ops_app(
        rotation_state, ops_api_key="ops_rotation_secret_key_12345", bootstrap_env=False
    )
    try:
        with TestClient(rotation_app) as client:
            assert (
                client.get("/v1/ops/health", headers={"X-Ops-Key": "wrong-ops-one"}).status_code
                == 401
            )
            assert (
                client.get("/v1/ops/health", headers={"X-Ops-Key": "wrong-ops-two"}).status_code
                == 401
            )
            blocked = client.get("/v1/ops/health", headers={"X-Ops-Key": "wrong-ops-three"})
            assert blocked.status_code == 429
            assert float(blocked.headers["Retry-After"]) > 0
    finally:
        rotation_state.close()


def test_ops_audit_csv_is_parseable_and_rollback_endpoint_works() -> None:
    state = PlatformState()
    state.create_tenant("acme", api_key="cs_ops_flow_customer_key_12345")
    ops_key = "ops_flow_secret_key_54321"
    app = build_ops_app(state, ops_api_key=ops_key, bootstrap_env=False)
    headers = {"X-Ops-Key": ops_key}
    with TestClient(app) as client:
        assert client.get("/v1/ops/tenants", headers=headers).status_code == 200
        rollback = client.post(
            "/v1/ops/tenants/acme/rollback",
            headers=headers,
            json={"reason": "staff safety rollback"},
        )
        assert rollback.status_code == 200
        assert rollback.json()["rollout"]["stage"] == "rolled_back"
        assert (
            client.post(
                "/v1/ops/tenants/unknown/rollback",
                headers=headers,
                json={"reason": "nope"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/ops/tenants/acme/rollback", headers=headers, json={"reason": ""}
            ).status_code
            == 422
        )
        csv_resp = client.get(
            "/v1/ops/audit", headers=headers, params={"format": "csv", "tenant_id": "acme"}
        )
        assert csv_resp.status_code == 200
        rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        assert any(row["action"] == "rollout.rollback" for row in rows)
        assert all(row["tenant_id"] == "acme" for row in rows)
        assert (
            client.get("/v1/ops/audit", headers=headers, params={"format": "xml"}).status_code
            == 422
        )
        integrity = client.get("/v1/ops/audit/integrity", headers=headers)
        assert integrity.status_code == 200
        assert integrity.json()["valid"] is True
        assert integrity.json()["source"] == "memory"
        assert integrity.json()["checked"] >= 2
    state.close()


def test_srm_diagnostic_and_traffic_health() -> None:
    balanced = sample_ratio_mismatch(95, 5, 0.05)
    assert balanced["srm_detected"] is False
    assert balanced["p_value"] > 0.05
    skewed = sample_ratio_mismatch(400, 0, 0.05)
    assert skewed["srm_detected"] is True
    assert skewed["p_value"] < 0.001
    tiny = sample_ratio_mismatch(10, 0, 0.05)
    assert tiny["underpowered"] is True and tiny["srm_detected"] is False
    assert sample_ratio_mismatch(0, 100, 1.0)["srm_detected"] is False
    assert sample_ratio_mismatch(100, 0, 1.0)["srm_detected"] is True
    assert sample_ratio_mismatch(0, 0, 0.05)["p_value"] is None
    with pytest.raises(ValueError):
        sample_ratio_mismatch(-1, 0, 0.05)
    with pytest.raises(ValueError):
        sample_ratio_mismatch(1, 1, 1.2)
    with pytest.raises(ValueError):
        sample_ratio_mismatch(1, 1, 0.05, threshold=0.0)

    state = PlatformState()
    state.create_tenant("acme", api_key="cs_srm_customer_key_12345")
    state.register_policy(
        "acme",
        name="cand",
        role="candidate",
        uplift_lambda=0.4,
        mmr_diversity=0.1,
        top_k_retrieve=100,
    )
    tenant = state.get_tenant("acme")
    tenant.traffic_counts = {"baseline": 500, "candidate": 0}  # shadow traffic
    tenant.last_gate = {
        "passed": True,
        "report_id": "ope_test_canary",
        "candidate_policy": "cand",
        "baseline_policy": "baseline",
        "catalog_size": 0,
        "feature_contract_hash": None,
    }
    advanced = state.advance_rollout("acme", reason="test canary", actor="test")
    assert advanced["rollout"]["stage"] == "canary_5"
    # Counters reset on the stage transition so prior shadow traffic cannot pollute SRM.
    assert advanced["rollout"]["traffic_health"]["observed"]["total"] == 0
    tenant.traffic_counts = {"baseline": 400, "candidate": 0}
    snap = state.rollout_snapshot("acme")
    assert snap["traffic_health"]["srm_detected"] is True
    assert snap["traffic_health"]["expected_candidate_fraction"] == 0.05
    assert snap["traffic_health"]["assignment"] == "deterministic_sha256_user_bucket"
    tenant.traffic_counts = {"baseline": 380, "candidate": 20}
    assert state.rollout_snapshot("acme")["traffic_health"]["srm_detected"] is False

    tenant.last_gate = {
        "passed": True,
        "report_id": "ope_test_25",
        "candidate_policy": "cand",
        "baseline_policy": "baseline",
        "catalog_size": 0,
        "feature_contract_hash": None,
    }
    next_advanced = state.advance_rollout("acme", reason="test 25", actor="test")
    assert next_advanced["rollout"]["stage"] == "canary_25"
    assert next_advanced["rollout"]["traffic_health"]["observed"]["total"] == 0
    tenant.traffic_counts = {"baseline": 380, "candidate": 20}
    assert state.rollout_snapshot("acme")["traffic_health"]["srm_detected"] is True
    tenant.traffic_counts = {"baseline": 300, "candidate": 100}
    assert state.rollout_snapshot("acme")["traffic_health"]["srm_detected"] is False
    ops_health = state.ops_health()
    assert ops_health["audit_integrity"]["valid"] is True
    assert ops_health["rollouts"]["rows"][0]["traffic_health"]["observed"]["total"] == 400
    state.close()


def test_audit_hash_chain_jsonl_persistence_and_tamper_detection(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    state = PlatformState(audit_log_path=str(path))
    state.create_tenant("acme", api_key="cs_audit_customer_key_12345")
    state.audit(actor="ops", action="audit.test", tenant_id="acme", ip="203.0.113.9")
    integrity = state.audit_integrity()
    assert integrity["valid"] is True and integrity["persisted"] is True
    assert integrity["source"] == "jsonl_file" and integrity["checked"] == 2
    assert integrity["write_errors"] == 0
    entries = state.audit_entries()
    assert entries[0]["prev_hash"] == "0" * 64
    assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
    assert entries[1]["ip"] == "203.0.113.9"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2

    restarted = PlatformState(audit_log_path=str(path))
    assert len(restarted.audit_entries()) == 2
    continued = restarted.audit(actor="ops", action="audit.after_restart")
    assert continued["id"] == 3
    assert continued["prev_hash"] == entries[1]["entry_hash"]
    assert restarted.audit_integrity()["valid"] is True
    assert restarted.audit_integrity()["checked"] == 3

    path.write_text(
        path.read_text(encoding="utf-8").replace("audit.test", "audit.tampered"),
        encoding="utf-8",
    )
    assert restarted.audit_integrity()["valid"] is False
    assert any("entry_hash" in err for err in restarted.audit_integrity()["errors"])
    with pytest.raises(ValueError, match="integrity"):
        PlatformState(audit_log_path=str(path))
    state.close()
    restarted.close()


def test_audit_write_errors_and_ip_context(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    state = PlatformState(audit_log_path=str(path))
    token = set_audit_ip("198.51.100.4")
    try:
        entry = state.audit(actor="tester", action="ip.context")
    finally:
        reset_audit_ip(token)
    assert entry["ip"] == "198.51.100.4"
    assert state.audit(actor="tester", action="ip.none")["ip"] is None

    assert extract_client_ip("10.0.0.2", "203.0.113.7, 10.0.0.1") == "10.0.0.2"
    assert extract_client_ip("10.0.0.2", "203.0.113.7, 10.0.0.1", trust_proxy=True) == "203.0.113.7"
    assert extract_client_ip("10.0.0.2", "bad\x00value", trust_proxy=True) is None
    assert extract_client_ip(None, None) is None
    assert (
        audit_log_path_from_env({"CAUSALSTREAM_AUDIT_LOG_PATH": " /tmp/a.jsonl "}) == "/tmp/a.jsonl"
    )
    assert audit_log_path_from_env({}) is None
    assert trust_proxy_headers_from_env({"CAUSALSTREAM_TRUST_PROXY_HEADERS": "true"}) is True
    assert trust_proxy_headers_from_env({}) is False

    path.unlink()
    path.mkdir()  # a directory in place of the log makes every append fail
    state.audit(actor="tester", action="ip.write_fail")
    assert state.audit_write_errors == 1
    integrity = state.audit_integrity()
    assert integrity["valid"] is False
    assert state.ops_health()["status"] == "degraded"
    state.close()


def test_audit_missing_persisted_file_is_invalid(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    state = PlatformState(audit_log_path=str(path))
    state.audit(actor="ops", action="audit.first")
    assert state.audit_integrity()["valid"] is True
    path.unlink()
    missing = state.audit_integrity()
    assert missing["valid"] is False
    assert missing["source"] == "jsonl_file_missing"
    assert missing["persisted"] is True
    assert any("missing" in error for error in missing["errors"])
    assert state.ops_health()["status"] == "degraded"
    # The next append recreates a file that starts at id 2, so the file chain fails genesis.
    state.audit(actor="ops", action="audit.after_delete")
    recreated = state.audit_integrity()
    assert recreated["source"] == "jsonl_file"
    assert recreated["valid"] is False
    state.close()
