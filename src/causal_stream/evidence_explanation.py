"""Customer-facing explanations for off-policy evaluation (OPE) reports.

The explanation separates what the logged evaluation supports from what it does
not support. It is derived only from values already present in an OPE report and
never turns a formula result into a real-world causal claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

EVIDENCE_SOURCES: tuple[str, ...] = ("synthetic", "retrospective", "prospective", "unspecified")
_PRIMARY_ORDER: tuple[str, ...] = ("dr", "dros", "switch", "ips", "snips", "dm")
_EVIDENCE_LABELS: dict[str, str] = {
    "synthetic": "Synthetic or fixture logged data. It calibrates formulas, not customer impact.",
    "retrospective": (
        "Retrospective logged data supplied by the caller. The server does not verify its origin."
    ),
    "prospective": (
        "Prospectively collected logged data supplied by the caller. "
        "The server does not verify its origin."
    ),
    "unspecified": "Caller-supplied logged data. Provenance is not specified or verified.",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _primary_estimator(estimators: Mapping[str, Any]) -> tuple[str | None, Mapping[str, Any]]:
    for name in _PRIMARY_ORDER:
        candidate = estimators.get(name)
        if isinstance(candidate, Mapping) and _number(candidate.get("value")) is not None:
            return name, candidate
    for name, candidate in estimators.items():
        if isinstance(candidate, Mapping) and _number(candidate.get("value")) is not None:
            return str(name), candidate
    return None, {}


def _change_summary(
    ope: Mapping[str, Any], baseline: float | None, primary: Mapping[str, Any]
) -> dict[str, Any]:
    paired = _mapping(_mapping(ope.get("paired")).get("dros"))
    if paired.get("paired") is True and _number(paired.get("difference")) is not None:
        difference = _number(paired.get("difference")) or 0.0
        low = _number(paired.get("ci_lower"))
        high = _number(paired.get("ci_upper"))
        source = "paired_dros"
    else:
        value = _number(primary.get("value"))
        if value is None or baseline is None:
            return {
                "delta": None,
                "ci_lower": None,
                "ci_upper": None,
                "status": "not_computed",
                "source": None,
                "interpretation": "No baseline value or primary estimator is available.",
            }
        difference = value - baseline
        raw_low = _number(primary.get("ci_lower"))
        raw_high = _number(primary.get("ci_upper"))
        low = None if raw_low is None else raw_low - baseline
        high = None if raw_high is None else raw_high - baseline
        source = "primary_estimator_minus_baseline"
    if low is not None and low > 0.0:
        status = "improved"
        text = (
            "The candidate-minus-baseline interval is above zero at the stated confidence "
            "level. Under the assumptions below, this is compatible with a positive difference."
        )
    elif high is not None and high < 0.0:
        status = "regressed"
        text = (
            "The candidate-minus-baseline interval is below zero at the stated confidence "
            "level. Under the assumptions below, this is compatible with a negative difference."
        )
    else:
        status = "uncertain"
        text = (
            "The candidate-minus-baseline interval includes zero at the stated confidence "
            "level. These logged rows do not separate candidate and baseline policy value."
        )
    return {
        "delta": round(difference, 6),
        "ci_lower": None if low is None else round(low, 6),
        "ci_upper": None if high is None else round(high, 6),
        "status": status,
        "source": source,
        "interpretation": text,
    }


def explain_ope_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a strict-JSON explanation of what an OPE report supports and does not support."""
    ope = _mapping(report.get("ope"))
    estimators = _mapping(ope.get("estimators"))
    support = _mapping(ope.get("support"))
    gate = _mapping(report.get("gate"))
    baseline = _number(report.get("baseline_value"))
    primary_name, primary = _primary_estimator(estimators)
    change = _change_summary(ope, baseline, primary)
    source = report.get("evidence_source")
    evidence_source = source if source in EVIDENCE_SOURCES else "unspecified"
    primary_value = _number(primary.get("value"))
    confidence_level = _number(ope.get("confidence"))
    n_bootstrap = _number(ope.get("n_bootstrap"))
    ess = _number(ope.get("ess"))
    ess_fraction = _number(ope.get("ess_fraction"))
    overlap_fraction = _number(support.get("overlap_fraction"))
    warnings = (
        [str(item) for item in ope.get("warnings", [])]
        if isinstance(ope.get("warnings"), Sequence)
        and not isinstance(ope.get("warnings"), (str, bytes))
        else []
    )
    failed_checks = (
        [str(item) for item in gate.get("failed_checks", [])]
        if isinstance(gate.get("failed_checks"), Sequence)
        and not isinstance(gate.get("failed_checks"), (str, bytes))
        else []
    )
    gate_passed = gate.get("passed") is True

    supports: list[str] = []
    if primary_name is not None and primary_value is not None:
        ci_text = ""
        low = _number(primary.get("ci_lower"))
        high = _number(primary.get("ci_upper"))
        if low is not None and high is not None:
            ci_text = f" with {confidence_level or 0.95:.0%} interval [{low:.4f}, {high:.4f}]"
        supports.append(
            f"{primary_name.upper()} estimates the candidate policy value at "
            f"{primary_value:.4f}{ci_text} from {int(_number(ope.get('n')) or 0)} logged rows."
        )
        if change["source"] == "paired_dros" and change["delta"] is not None:
            delta_ci = ""
            change_low = _number(change.get("ci_lower"))
            change_high = _number(change.get("ci_upper"))
            if change_low is not None and change_high is not None:
                delta_ci = (
                    f" with {confidence_level or 0.95:.0%} interval "
                    f"[{change_low:.4f}, {change_high:.4f}]"
                )
            supports.append(
                "Paired DRos estimates the candidate-minus-baseline difference at "
                f"{change['delta']:.4f}{delta_ci}; this is the change estimate, distinct from "
                "the candidate policy-value estimate above."
            )
        supports.append(change["interpretation"])
    else:
        supports.append("No estimator value is available in this report.")
    supports.append(
        "The server-side promotion gate "
        + (
            "passed."
            if gate_passed
            else f"is blocked by: {', '.join(failed_checks) or 'unmet checks'}."
        )
    )
    if warnings:
        supports.append(f"The diagnostics reported {len(warnings)} warning(s): {warnings[0]}")

    assumptions: list[str] = [
        "Logged behavior propensities are correct and were recorded before outcomes.",
        "Overlap and positivity hold for every target action; weights are clipped as reported.",
        "No unmeasured confounding conditional on the logged context (unconfoundedness).",
        "Stable unit treatment value assumption (SUTVA); spillovers are absent or explicitly modelled.",
        "Doubly robust and direct-method estimates depend on the supplied reward model; "
        "misspecification can bias them.",
        "Higher reward is assumed better. The report does not test metric direction.",
    ]
    if evidence_source == "synthetic":
        assumptions.insert(
            0,
            "Rows are synthetic or fixture data; numbers calibrate formulas, not customer impact.",
        )
    if ope.get("network_interference_warning") is True:
        assumptions.append(
            "The spillover diagnostic warns that SUTVA may be violated; cluster aggregation is "
            + ("applied." if ope.get("cluster_aggregation_applied") is True else "not applied.")
        )
    if ess_fraction is not None and ess_fraction < 0.1:
        assumptions.append(
            f"Effective sample size is low (ESS/n={ess_fraction:.3f}); estimates lean on a small "
            "number of effective observations."
        )

    should_not_conclude: list[str] = [
        "That deploying the candidate policy will cause the same change in production.",
        "That unconfoundedness, positivity, SUTVA or absence of logging bias is proven.",
        "That long-term, fairness or spillover effects follow unless they were modelled and tested.",
    ]
    if evidence_source in {"synthetic", "unspecified"}:
        should_not_conclude.append("That this is real-world causal evidence.")
    if evidence_source != "prospective":
        should_not_conclude.append("That this is prospective randomized or online A/B evidence.")
    if not gate_passed:
        should_not_conclude.append("That rollout is authorized; the promotion gate is blocked.")
    if ess_fraction is not None and ess_fraction < 0.1:
        should_not_conclude.append("That the estimate is precise; effective sample size is low.")

    result: dict[str, Any] = {
        "evidence_source": evidence_source,
        "evidence_source_label": _EVIDENCE_LABELS[evidence_source],
        "tested": {
            "estimand": "candidate policy value (candidate minus baseline where computed)",
            "estimators": sorted(str(name) for name in estimators),
            "primary_estimator": primary_name,
            "primary_estimator_role": "candidate policy value; may differ from the change estimator",
            "primary_value": primary_value,
            "change_estimator": (
                "paired_dros"
                if change["source"] == "paired_dros"
                else (primary_name if change["source"] else None)
            ),
            "baseline_value": baseline,
            "baseline_source": report.get("baseline_source") or ope.get("baseline_source"),
        },
        "data": {
            "rows": int(_number(ope.get("n")) or 0),
            "clusters": int(_number(ope.get("n_clusters")) or 0),
            "n_bootstrap": int(n_bootstrap) if n_bootstrap is not None else None,
            "evidence_source": evidence_source,
            "origin_verified_by_server": False,
        },
        "change": change,
        "confidence": {
            "level": confidence_level,
            "ess": ess,
            "ess_fraction": ess_fraction,
            "overlap_fraction": overlap_fraction,
            "warnings": warnings,
            "gate_passed": gate_passed,
            "failed_checks": failed_checks,
        },
        "supports": supports,
        "does_not_support": should_not_conclude,
        "assumptions": assumptions,
    }
    return result
