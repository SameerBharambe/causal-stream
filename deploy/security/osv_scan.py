#!/usr/bin/env python3
"""Dependency vulnerability scan through the OSV API (independent of Trivy).

Exports the locked runtime and all-extra requirement sets with ``uv export``
(without modifying the project lockfile), queries ``https://api.osv.dev`` via
``querybatch`` and writes raw JSON plus a Markdown summary. Network failures
are reported as explicit errors with a non-zero exit code.

Usage:
    .venv/bin/python deploy/security/osv_scan.py \
        --output-json docs/acceptance/release-readiness-20261225/security/osv-scan.json \
        --output-md docs/acceptance/release-readiness-20261225/security/OSV_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OSV_BATCH_URL = "https://api.osv.dev/v1/querybatch"
OSV_VULN_URL = "https://api.osv.dev/v1/vulns/"
REQ_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*==\s*([^\s;]+)")


def _export_requirements(uv_bin: str, *, all_extras: bool) -> list[tuple[str, str]]:
    command = [uv_bin, "export", "--frozen", "--no-hashes", "--format", "requirements-txt"]
    if all_extras:
        command.append("--all-extras")
    else:
        command.append("--no-dev")
    command.append("--no-emit-project")
    completed = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True, timeout=90
    )
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in completed.stdout.splitlines():
        match = REQ_RE.match(line.strip())
        if not match:
            continue
        name, version = match.group(1), match.group(2)
        key = name.lower().replace("_", "-")
        if key in seen:
            continue
        seen.add(key)
        rows.append((name, version))
    return rows


def _post_json(url: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "causalstream-osv-scan/1"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310 - fixed https URL
        return json.loads(response.read().decode("utf-8"))


def _get_json(url: str, *, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "causalstream-osv-scan/1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310 - fixed https URL
        return json.loads(response.read().decode("utf-8"))


def _query_batch(rows: list[tuple[str, str]], *, timeout: float) -> list[dict[str, Any]]:
    if not rows:
        return []
    queries = [
        {"version": version, "package": {"name": name, "ecosystem": "PyPI"}}
        for name, version in rows
    ]
    results: list[dict[str, Any]] = []
    for start in range(0, len(queries), 500):
        chunk = queries[start : start + 500]
        payload = _post_json(OSV_BATCH_URL, {"queries": chunk}, timeout=timeout)
        chunk_results = payload.get("results", [])
        if len(chunk_results) != len(chunk):
            raise RuntimeError(
                f"OSV batch returned {len(chunk_results)} results for {len(chunk)} queries"
            )
        results.extend(chunk_results)
    return results


def _severity_label(vuln: dict[str, Any]) -> str:
    severities = vuln.get("severity") or []
    labels: list[str] = []
    for item in severities:
        score = str(item.get("score", ""))
        labels.append(f"{item.get('type', 'UNKNOWN')}:{score[:32]}")
    database_specific = vuln.get("database_specific") or {}
    if database_specific.get("severity"):
        labels.append(str(database_specific["severity"]))
    return ", ".join(labels) if labels else "unscored"


def _scan_set(
    name: str, rows: list[tuple[str, str]], *, timeout: float, details: dict[str, Any]
) -> dict[str, Any]:
    results = _query_batch(rows, timeout=timeout)
    findings: list[dict[str, Any]] = []
    for (pkg_name, version), result in zip(rows, results, strict=True):
        for vuln in result.get("vulns", []) or []:
            vuln_id = str(vuln.get("id", ""))
            detail = details.get(vuln_id)
            if detail is None:
                try:
                    detail = _get_json(f"{OSV_VULN_URL}{vuln_id}", timeout=timeout)
                except Exception as exc:  # pragma: no cover - network-dependent
                    detail = {"id": vuln_id, "detail_error": f"{type(exc).__name__}: {exc}"}
                details[vuln_id] = detail
                time.sleep(0.02)
            affected = detail.get("affected") or []
            fixed: list[str] = []
            for entry in affected:
                for rng in entry.get("ranges") or []:
                    for event in rng.get("events") or []:
                        if event.get("fixed"):
                            fixed.append(str(event["fixed"]))
            findings.append(
                {
                    "package": pkg_name,
                    "version": version,
                    "id": vuln_id,
                    "aliases": detail.get("aliases", []),
                    "summary": detail.get("summary", vuln.get("summary", "")),
                    "severity": _severity_label(detail),
                    "published": detail.get("published"),
                    "modified": detail.get("modified"),
                    "fixed_versions": sorted(set(fixed)),
                    "withdrawn": detail.get("withdrawn"),
                }
            )
    active = [row for row in findings if not row.get("withdrawn")]
    packages_with_findings = sorted({row["package"] for row in active})
    return {
        "set": name,
        "packages_queried": len(rows),
        "findings_total_including_withdrawn": len(findings),
        "findings_active": len(active),
        "packages_with_findings": packages_with_findings,
        "findings": active,
        "withdrawn_findings": [row for row in findings if row.get("withdrawn")],
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Dependency Vulnerability Scan (OSV API) — 2026-12-25 Release-Readiness Pass",
        "",
        "Generated by `deploy/security/osv_scan.py` using `uv export --frozen` and the "
        "public OSV `querybatch` API. This is an independent fallback/second opinion to "
        "the Trivy filesystem scan.",
        "",
    ]
    for scan_set in report["sets"]:
        lines += [
            f"## {scan_set['set']}",
            "",
            f"- Packages queried: **{scan_set['packages_queried']}**",
            f"- Active findings: **{scan_set['findings_active']}** across "
            f"{len(scan_set['packages_with_findings'])} package(s)",
            f"- Withdrawn findings ignored: {len(scan_set['withdrawn_findings'])}",
            "",
        ]
        if scan_set["findings"]:
            lines += [
                "| Package | Version | Vulnerability | Aliases | Severity | Summary | Fixed versions |",
                "|---|---|---|---|---|---|---|",
            ]
            for row in scan_set["findings"]:
                summary = str(row["summary"]).replace("|", "\\|")[:180]
                lines.append(
                    f"| {row['package']} | {row['version']} | {row['id']} | "
                    f"{', '.join(row['aliases']) or '-'} | {row['severity']} | {summary} | "
                    f"{', '.join(row['fixed_versions']) or 'not listed'} |"
                )
        else:
            lines.append("No active advisories returned for this dependency set.")
        lines.append("")
    lines += [
        "## Scope and limitations",
        "",
        "- Covers PyPI packages in the frozen lockfile for the listed sets only.",
        "- Does not cover base container images, OS packages, npm packages, Helm/Terraform, "
        "secrets or license risk (see the Trivy, SBOM, secret and license evidence).",
        "- An empty result is a point-in-time absence of known advisories, not proof of "
        "absence of vulnerabilities.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--uv", default=shutil.which("uv"))
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if not args.uv:
        print("uv binary not found", file=sys.stderr)
        return 2
    try:
        runtime_rows = _export_requirements(args.uv, all_extras=False)
        full_rows = _export_requirements(args.uv, all_extras=True)
        details: dict[str, Any] = {}
        sets = [
            _scan_set(
                "runtime (uv export --no-dev)", runtime_rows, timeout=args.timeout, details=details
            ),
            _scan_set(
                "all extras (uv export --all-extras)",
                full_rows,
                timeout=args.timeout,
                details=details,
            ),
        ]
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"OSV scan failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    report = {
        "generated_with": "deploy/security/osv_scan.py",
        "osv_api": OSV_BATCH_URL,
        "queried_at_unix": time.time(),
        "sets": sets,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(_markdown(report), encoding="utf-8")
    for scan_set in sets:
        print(
            f"{scan_set['set']}: packages={scan_set['packages_queried']} "
            f"active_findings={scan_set['findings_active']} "
            f"packages_with_findings={scan_set['packages_with_findings']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
