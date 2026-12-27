from __future__ import annotations

from typing import Any

from causal_stream.evidence_explanation import EVIDENCE_SOURCES, explain_ope_report


def _report(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "report_id": "ope_test",
        "baseline_value": 0.50,
        "baseline_source": "dros",
        "evidence_source": "synthetic",
        "ope": {
            "n": 200,
            "n_clusters": 20,
            "n_bootstrap": 60,
            "confidence": 0.95,
            "ess": 180.0,
            "ess_fraction": 0.9,
            "estimators": {
                "dr": {
                    "value": 0.56,
                    "std": 0.02,
                    "ci_lower": 0.52,
                    "ci_upper": 0.60,
                    "ess": 180.0,
                },
                "ips": {
                    "value": 0.55,
                    "std": 0.02,
                    "ci_lower": 0.51,
                    "ci_upper": 0.59,
                    "ess": 180.0,
                },
            },
            "paired": {
                "dros": {
                    "difference": 0.05,
                    "ci_lower": 0.01,
                    "ci_upper": 0.09,
                    "baseline_value": 0.50,
                    "paired": True,
                    "source": "paired",
                }
            },
            "support": {"overlap_fraction": 0.95},
            "warnings": [],
            "network_interference_warning": False,
            "cluster_aggregation_applied": False,
        },
        "gate": {"passed": True, "failed_checks": []},
    }
    report.update(overrides)
    return report


def test_explanation_separates_supported_from_unsupported_claims() -> None:
    explanation = explain_ope_report(_report())
    assert explanation["evidence_source"] == "synthetic"
    assert "Synthetic or fixture" in explanation["evidence_source_label"]
    assert explanation["tested"]["primary_estimator"] == "dr"
    assert explanation["tested"]["primary_value"] == 0.56
    assert explanation["change"]["status"] == "improved"
    assert explanation["change"]["delta"] == 0.05
    assert explanation["change"]["ci_lower"] == 0.01
    assert explanation["change"]["ci_upper"] == 0.09
    assert explanation["change"]["source"] == "paired_dros"
    assert explanation["tested"]["change_estimator"] == "paired_dros"
    assert explanation["confidence"]["gate_passed"] is True
    assert explanation["data"]["origin_verified_by_server"] is False
    assert any("DR estimates" in text for text in explanation["supports"])
    assert any(
        "Paired DRos estimates the candidate-minus-baseline" in text
        for text in explanation["supports"]
    )
    assert any("promotion gate passed" in text for text in explanation["supports"])
    joined = " ".join(explanation["does_not_support"]).lower()
    assert "real-world causal evidence" in joined
    assert "prospective randomized" in joined
    assert "will cause" in joined
    assert any("unconfoundedness" in item for item in explanation["assumptions"])
    assert any("synthetic or fixture data" in item for item in explanation["assumptions"])
    assert set(explanation) == {
        "evidence_source",
        "evidence_source_label",
        "tested",
        "data",
        "change",
        "confidence",
        "supports",
        "does_not_support",
        "assumptions",
    }


def test_explanation_uncertain_regressed_and_missing_baseline() -> None:
    uncertain = _report()
    uncertain["ope"]["paired"]["dros"].update(
        {"difference": 0.01, "ci_lower": -0.02, "ci_upper": 0.04}
    )
    explanation = explain_ope_report(uncertain)
    assert explanation["change"]["status"] == "uncertain"
    assert "interval includes zero" in explanation["change"]["interpretation"]

    regressed = _report(baseline_value=0.60)
    regressed["ope"]["paired"] = {}
    regressed["ope"]["estimators"]["dr"].update({"value": 0.55, "ci_lower": 0.51, "ci_upper": 0.59})
    explanation = explain_ope_report(regressed)
    assert explanation["change"]["status"] == "regressed"
    assert explanation["change"]["source"] == "primary_estimator_minus_baseline"
    assert explanation["change"]["delta"] == -0.05

    missing = _report(baseline_value=None)
    missing["ope"]["paired"] = {}
    explanation = explain_ope_report(missing)
    assert explanation["change"]["status"] == "not_computed"
    assert explanation["change"]["delta"] is None


def test_explanation_low_ess_warnings_and_unknown_source() -> None:
    report = _report(evidence_source="not-a-source")
    report["gate"] = {"passed": False, "failed_checks": ["ess", "ci_gain"]}
    report["ope"]["ess_fraction"] = 0.04
    report["ope"]["warnings"] = ["low effective sample size"]
    report["ope"]["network_interference_warning"] = True
    explanation = explain_ope_report(report)
    assert explanation["evidence_source"] == "unspecified"
    assert EVIDENCE_SOURCES == ("synthetic", "retrospective", "prospective", "unspecified")
    assert explanation["confidence"]["gate_passed"] is False
    assert explanation["confidence"]["failed_checks"] == ["ess", "ci_gain"]
    assert any("blocked by" in text for text in explanation["supports"])
    assert any("Effective sample size is low" in item for item in explanation["assumptions"])
    assert any("SUTVA may be violated" in item for item in explanation["assumptions"])
    assert any("rollout is authorized" in text for text in explanation["does_not_support"])
    assert any("precise" in text for text in explanation["does_not_support"])


def _ope_payload(**overrides: Any) -> dict[str, Any]:
    n = 200
    payload: dict[str, Any] = {
        "rewards": [1.0, 1.0, 0.0, 1.0] * (n // 4),
        "propensities": [0.5] * n,
        "predicted_rewards": [0.7] * n,
        "action_match": [1.0] * n,
        "baseline_predicted_rewards": [0.3] * n,
        "baseline_action_match": [0.2] * n,
        "baseline_value": 0.5,
        "ece": 0.05,
        "ece_threshold": 0.15,
        "min_ess": 100.0,
        "n_bootstrap": 60,
        "refutations": {
            "placebo_passed": True,
            "rcc_passed": True,
            "subset_passed": True,
        },
        "evidence_source": "synthetic",
    }
    payload.update(overrides)
    return payload


def test_ope_api_returns_evidence_explanation_and_rejects_bad_source(api_env: Any) -> None:
    headers = {"X-API-Key": api_env.customer_key}
    resp = api_env.customer.post("/v1/ope/evaluate", headers=headers, json=_ope_payload())
    assert resp.status_code == 200, resp.text
    report = resp.json()
    assert report["evidence_source"] == "synthetic"
    explanation = report["explanation"]
    assert explanation["evidence_source"] == "synthetic"
    assert explanation["data"]["rows"] == 200
    assert explanation["tested"]["primary_estimator"]
    assert explanation["tested"]["primary_value"] is not None
    assert explanation["change"]["status"] in {"improved", "regressed", "uncertain"}
    assert explanation["confidence"]["warnings"] == report["ope"]["warnings"]
    assert explanation["confidence"]["gate_passed"] == report["gate"]["passed"]
    assert any("synthetic or fixture data" in item for item in explanation["assumptions"])
    assert any("prospective randomized" in item for item in explanation["does_not_support"])

    defaulted = api_env.customer.post(
        "/v1/ope/evaluate",
        headers=headers,
        json={k: v for k, v in _ope_payload().items() if k != "evidence_source"},
    )
    assert defaulted.status_code == 200, defaulted.text
    assert defaulted.json()["evidence_source"] == "unspecified"
    assert defaulted.json()["explanation"]["evidence_source"] == "unspecified"

    rejected = api_env.customer.post(
        "/v1/ope/evaluate",
        headers=headers,
        json=_ope_payload(evidence_source="anecdotal"),
    )
    assert rejected.status_code == 422
