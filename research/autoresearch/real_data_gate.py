#!/usr/bin/env python3
"""Real-data keep/discard gate for the isolated autoresearch loop.

The original autoresearch harness runs on a synthetic generator. This adapter
applies the same discipline (one bounded change, fixed protocol, append-only
log, explicit keep/discard) to **real-data validation artifacts** produced by
the research runners.

Hard rule: protected final-test artifacts must never steer research. This gate
refuses any artifact that is a final-test result (stage == "final_test", has a
``final_test_lock`` receipt, or lives under a path containing ``final``).

Usage example:
    .venv/bin/python research/autoresearch/real_data_gate.py \
        --artifact research/experiments/lastfm2k-validation-20261224/validation.json \
        --candidate cs_engine_relevance --baseline cs_engine_default \
        --note "relevance-only objective vs default multi-objective"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG = ROOT / "research" / "autoresearch" / "results_real.tsv"
HEADER = [
    "timestamp_utc",
    "dataset_id",
    "protocol_id",
    "metric",
    "baseline_model",
    "candidate_model",
    "baseline_value",
    "candidate_value",
    "delta",
    "ci_low",
    "ci_high",
    "decision",
    "artifact",
    "note",
]


def _metric_entry(artifact: dict[str, Any], model: str, metric: str) -> tuple[float | None, float | None, float | None]:
    agg = artifact.get("aggregate", {})
    entry = agg.get(model) if isinstance(agg, dict) else None
    if not isinstance(entry, dict):
        return None, None, None
    value = entry.get(metric)
    if value is None and metric == "ndcg_at_10_mean_seeds" and "ndcg_at_10" in entry:
        value = entry["ndcg_at_10"]
    if not isinstance(value, (int, float)):
        return None, None, None
    hier = entry.get("hierarchical_seed_bootstrap_ndcg")
    ci_low = hier.get("ci_low") if isinstance(hier, dict) else None
    ci_high = hier.get("ci_high") if isinstance(hier, dict) else None
    return float(value), ci_low, ci_high


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--metric", default="ndcg_at_10_mean_seeds")
    parser.add_argument("--lower-is-better", action="store_true")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    artifact_path = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact_path.exists():
        print(f"ERROR: artifact not found: {artifact_path}", file=sys.stderr)
        return 2
    artifact = json.loads(artifact_path.read_text())
    relative = str(artifact_path.relative_to(ROOT)) if artifact_path.is_relative_to(ROOT) else str(artifact_path)
    if (
        artifact.get("stage") == "final_test"
        or artifact.get("final_test_lock") is not None
        or "final" in artifact_path.name.lower()
        or "/final" in relative.lower()
    ):
        print(
            "ERROR: refusing protected final-test artifact. The autoresearch gate only accepts validation artifacts.",
            file=sys.stderr,
        )
        return 3
    if artifact.get("stage") != "validation":
        print(f"ERROR: artifact stage must be 'validation', got {artifact.get('stage')!r}", file=sys.stderr)
        return 2

    base_value, base_low, base_high = _metric_entry(artifact, args.baseline, args.metric)
    cand_value, cand_low, cand_high = _metric_entry(artifact, args.candidate, args.metric)
    if base_value is None or cand_value is None:
        print(
            f"ERROR: metric {args.metric!r} not found for candidate/baseline in aggregate",
            file=sys.stderr,
        )
        return 2
    delta = cand_value - base_value
    if args.lower_is_better:
        delta = -delta
    # Conservative keep rule: candidate must improve on the baseline and its
    # seed-level 95% hierarchical interval must exclude zero in the good direction.
    if base_low is not None and cand_high is not None and not args.lower_is_better:
        ci_low = cand_low
        ci_high = cand_high
        if ci_low is not None and ci_low > base_value and delta > 0:
            decision = "KEEP (candidate seed-level CI above baseline point estimate)"
        else:
            decision = "DISCARD (no confirmed improvement over baseline on validation)"
    elif base_high is not None and cand_low is not None and args.lower_is_better:
        ci_low = cand_low
        ci_high = cand_high
        if ci_high is not None and ci_high < base_value and delta > 0:
            decision = "KEEP (candidate seed-level CI below baseline point estimate)"
        else:
            decision = "DISCARD (no confirmed improvement over baseline on validation)"
    else:
        ci_low, ci_high = None, None
        decision = "DISCARD (interval unavailable; conservative default)"

    row = [
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        str(artifact.get("dataset_id", "")),
        str(artifact.get("protocol_id", "")),
        args.metric,
        args.baseline,
        args.candidate,
        f"{base_value:.6f}",
        f"{cand_value:.6f}",
        f"{delta:.6f}",
        "" if ci_low is None else f"{float(ci_low):.6f}",
        "" if ci_high is None else f"{float(ci_high):.6f}",
        decision,
        relative,
        args.note.replace("\t", " ").replace("\n", " "),
    ]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.log.exists()
    with args.log.open("a", encoding="utf-8") as handle:
        if write_header:
            handle.write("\t".join(HEADER) + "\n")
        handle.write("\t".join(row) + "\n")
    print(json.dumps(dict(zip(HEADER, row, strict=True)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
