#!/usr/bin/env python3
"""Inventory licenses of locked/installed Python dependencies.

Reads installed package metadata from the active interpreter and the locked
package set from ``uv.lock``. Runtime membership is derived from
``uv export --frozen --no-dev --no-hashes`` when ``uv`` is available (or from a
supplied requirements file). No network access is needed.

Usage:
    .venv/bin/python deploy/security/license_report.py \
        --runtime-reqs /tmp/runtime-reqs.txt \
        --output-json docs/acceptance/release-readiness-20261225/security/license-inventory.json \
        --output-md docs/acceptance/release-readiness-20261225/security/LICENSE_REPORT.md
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[2]
PERMISSIVE_MARKERS = (
    "mit",
    "bsd",
    "apache",
    "isc",
    "python software foundation",
    "psf",
    "unlicense",
    "cc0",
    "zlib",
    "postgresql",
    "mpl",
)
STRONG_COPYLEFT_MARKERS = ("agpl", "gpl", "sspl", "osl", "eupl")
WEAK_COPYLEFT_MARKERS = ("lgpl", "mpl", "epl", "cddl")
REQ_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*==\s*([^\s;]+)")


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_requirements(text: str) -> set[str]:
    names: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        match = REQ_LINE_RE.match(stripped)
        if match:
            names.add(_normalize_name(match.group(1)))
    return names


def _runtime_names(runtime_reqs: Path | None, uv_bin: str | None) -> tuple[set[str], str]:
    if runtime_reqs is not None:
        return _parse_requirements(runtime_reqs.read_text(encoding="utf-8")), f"file:{runtime_reqs}"
    if uv_bin:
        try:
            completed = subprocess.run(
                [
                    uv_bin,
                    "export",
                    "--frozen",
                    "--no-dev",
                    "--no-hashes",
                    "--format",
                    "requirements-txt",
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            return _parse_requirements(completed.stdout), "uv export --frozen --no-dev"
        except Exception as exc:  # pragma: no cover - environment-dependent
            print(f"warning: uv export failed: {exc}", file=sys.stderr)
    return set(), "unavailable"


def _raw_license(meta: metadata.PackageMetadata) -> tuple[str, str]:
    expression = (meta.get("License-Expression") or "").strip()
    legacy = (meta.get("License") or "").strip()
    classifiers = [
        c.split("::")[-1].strip()
        for c in (meta.get_all("Classifier") or [])
        if c.startswith("License ::")
    ]
    if expression:
        return expression, "License-Expression"
    if legacy and len(legacy) <= 200 and "\n" not in legacy:
        return legacy, "License"
    if classifiers:
        return "; ".join(dict.fromkeys(classifiers)), "Classifier"
    return "", "missing"


def _category(raw: str) -> tuple[str, str]:
    lowered = raw.lower()
    if not lowered.strip() or "unknown" in lowered or "noassertion" in lowered:
        return "unknown", "missing or unknown license metadata"
    has_strong = any(marker in lowered for marker in STRONG_COPYLEFT_MARKERS)
    has_weak = any(marker in lowered for marker in WEAK_COPYLEFT_MARKERS)
    if has_strong:
        # "GPL" substring also appears in LGPL; STRL only if not exclusively LGPL.
        strong_only = (
            any(
                marker in lowered
                for marker in ("agpl", "gpl", "sspl", "osl", "eupl")
                if marker != "gpl"
            )
            or ("gpl" in lowered and "lgpl" not in lowered)
            or "agpl" in lowered
        )
        if strong_only:
            return "strong_copyleft", "GPL/AGPL-family license requires legal review"
        if has_weak:
            return "weak_copyleft", "LGPL/MPL-family license requires attribution/relink review"
    if has_weak:
        return "weak_copyleft", "MPL/LGPL/EPL-family license requires attribution/relink review"
    if any(marker in lowered for marker in PERMISSIVE_MARKERS):
        return "permissive", "no copyleft marker detected"
    return "other", "non-standard license expression requires review"


def _installed() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name") or ""
        if not name:
            continue
        raw, source = _raw_license(dist.metadata)
        category, reason = _category(raw)
        key = _normalize_name(name)
        records[key] = {
            "name": name,
            "version": dist.version,
            "license": raw or "UNKNOWN",
            "license_source": source,
            "category": category,
            "review_reason": reason,
            "flagged": category in {"strong_copyleft", "weak_copyleft", "unknown"},
            "source": "installed_metadata",
        }
    return records


def _pypi_metadata(
    name: str, version: str, cache: dict[str, Any], cache_path: Path | None
) -> dict[str, Any] | None:
    key = f"{_normalize_name(name)}=={version}"
    if key in cache:
        return cache[key]
    result: dict[str, Any] | None = None
    try:
        url = f"https://pypi.org/pypi/{name}/{version}/json"
        request = urllib.request.Request(
            url, headers={"User-Agent": "causalstream-license-report/1"}
        )
        with urllib.request.urlopen(request, timeout=15) as response:  # nosec B310 - https
            payload = json.loads(response.read().decode("utf-8"))
        info = payload.get("info") or {}
        classifiers = [
            str(item).split("::")[-1].strip()
            for item in (info.get("classifiers") or [])
            if str(item).startswith("License ::")
        ]
        expression = str(info.get("license_expression") or "").strip()
        legacy = str(info.get("license") or "").strip()
        raw = ""
        source = "missing"
        if expression:
            raw, source = expression, "PyPI license_expression"
        elif legacy and len(legacy) <= 200 and "\n" not in legacy:
            raw, source = legacy, "PyPI license"
        elif classifiers:
            raw, source = "; ".join(dict.fromkeys(classifiers)), "PyPI classifier"
        result = {"license": raw, "license_source": source}
    except Exception as exc:  # pragma: no cover - network-dependent
        result = {"license": "", "license_source": f"pypi_error:{type(exc).__name__}"}
    cache[key] = result
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    return result


def _locked(lock_path: Path) -> dict[str, str]:
    if not lock_path.exists():
        return {}
    with lock_path.open("rb") as handle:
        data = tomllib.load(handle)
    out: dict[str, str] = {}
    for pkg in data.get("package", []):
        name = str(pkg.get("name", ""))
        if name:
            out[_normalize_name(name)] = str(pkg.get("version", ""))
    return out


def build_inventory(
    uv_bin: str | None,
    runtime_reqs: Path | None,
    *,
    fetch_pypi: bool = False,
    pypi_cache_path: Path | None = None,
) -> dict[str, Any]:
    installed = _installed()
    locked = _locked(ROOT / "uv.lock")
    runtime, runtime_source = _runtime_names(runtime_reqs, uv_bin)
    cache: dict[str, Any] = {}
    if pypi_cache_path is not None and pypi_cache_path.exists():
        try:
            cache = json.loads(pypi_cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    packages: list[dict[str, Any]] = []
    for key in sorted(set(installed) | set(locked)):
        installed_row = installed.get(key)
        if installed_row is not None:
            row = dict(installed_row)
            if locked.get(key) and row["version"] != locked[key]:
                row["lock_version"] = locked[key]
        else:
            lock_version = locked.get(key, "")
            raw = ""
            source = "missing"
            if fetch_pypi and lock_version:
                fetched = _pypi_metadata(key, lock_version, cache, pypi_cache_path)
                if fetched is not None:
                    raw = str(fetched.get("license") or "")
                    source = str(fetched.get("license_source") or "missing")
            category, reason = _category(raw)
            row = {
                "name": key,
                "version": lock_version,
                "license": raw or "UNKNOWN",
                "license_source": source,
                "category": category,
                "review_reason": reason
                if raw
                else "locked package not installed; license metadata unavailable",
                "flagged": category in {"strong_copyleft", "weak_copyleft", "unknown"},
                "source": "pypi_metadata" if raw else "uv_lock_only",
            }
        row["runtime"] = key in runtime
        row["locked"] = key in locked
        packages.append(row)
    categories = Counter(row["category"] for row in packages)
    runtime_rows = [row for row in packages if row["runtime"]]
    flagged = [row for row in packages if row["flagged"]]
    return {
        "generated_with": "deploy/security/license_report.py",
        "runtime_membership_source": runtime_source,
        "counts": {
            "packages": len(packages),
            "installed": len(installed),
            "locked": len(locked),
            "runtime": len(runtime_rows),
            "flagged": len(flagged),
            "by_category": dict(sorted(categories.items())),
        },
        "flagged": flagged,
        "packages": packages,
    }


def _markdown(inventory: dict[str, Any]) -> str:
    counts = inventory["counts"]
    lines = [
        "# Dependency License Inventory — 2026-12-25 Release-Readiness Pass",
        "",
        f"Generated by `deploy/security/license_report.py`. Runtime membership source: "
        f"`{inventory['runtime_membership_source']}`.",
        "",
        "## Summary",
        "",
        f"- Packages considered (installed ∪ locked): **{counts['packages']}** "
        f"(installed metadata: {counts['installed']}, `uv.lock`: {counts['locked']}).",
        f"- Runtime closure (`--no-dev`): **{counts['runtime']}**.",
        f"- Packages flagged for license review: **{counts['flagged']}**.",
        f"- Categories: {', '.join(f'`{k}`={v}' for k, v in counts['by_category'].items())}.",
        "",
        "Definitions: `strong_copyleft` = GPL/AGPL/SSPL/OSL/EUPL; `weak_copyleft` = "
        "LGPL/MPL/EPL/CDDL; `unknown` = missing/unknown/NOASSERTION metadata "
        "(including locked-only packages whose metadata was not read); `other` = a "
        "license expression without a recognized marker. This inventory is an "
        "engineering screen, not legal advice.",
        "",
        "## Flagged packages",
        "",
        "| Package | Version | Runtime | Category | License (raw) | Source | Reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in inventory["flagged"]:
        lines.append(
            f"| {row['name']} | {row['version']} | {'yes' if row['runtime'] else 'no'} | "
            f"{row['category']} | {row['license']} | {row['license_source']} | "
            f"{row['review_reason']} |"
        )
    if not inventory["flagged"]:
        lines.append("| (none) | | | | | | |")
    lines += [
        "",
        "## Runtime closure",
        "",
        "| Package | Version | Category | License |",
        "|---|---|---|---|",
    ]
    for row in inventory["packages"]:
        if row["runtime"]:
            lines.append(
                f"| {row['name']} | {row['version']} | {row['category']} | {row['license']} |"
            )
    lines += [
        "",
        "## Full package list",
        "",
        "The complete machine-readable record is in `license-inventory.json`. SCOPE: "
        "Python dependencies only. Base container image, OS packages, npm packages and "
        "reference repositories are outside this inventory.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--runtime-reqs", type=Path, default=None)
    parser.add_argument("--uv", default=shutil.which("uv"))
    parser.add_argument(
        "--fetch-pypi",
        action="store_true",
        help="Query PyPI JSON metadata for locked packages not installed in the venv",
    )
    parser.add_argument("--pypi-cache", type=Path, default=Path("/tmp/cs_pypi_license_cache.json"))
    args = parser.parse_args()
    inventory = build_inventory(
        args.uv,
        args.runtime_reqs,
        fetch_pypi=args.fetch_pypi,
        pypi_cache_path=args.pypi_cache,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(_markdown(inventory), encoding="utf-8")
    print(json.dumps(inventory["counts"], indent=2, sort_keys=True))
    for row in inventory["flagged"]:
        print(
            f"FLAG {row['name']}=={row['version']} [{row['category']}] "
            f"runtime={row['runtime']} license={row['license']!r}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
