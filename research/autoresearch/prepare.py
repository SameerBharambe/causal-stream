"""Write the fixed CausalStream research dataset and split manifest.

The generator is imported from the committed benchmark script so the research
workspace cannot silently drift from the published benchmark dataset. This
script records config, split counts and SHA-256 hashes for each evaluation
seed. It is synthetic data only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = json.loads((Path(__file__).resolve().parent / "configs" / "baseline.json").read_text())


def _load_benchmark_module() -> Any:
    path = ROOT / "benchmarks" / "run_recommendation_bench.py"
    spec = importlib.util.spec_from_file_location("causalstream_rec_bench", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load benchmark generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest() -> dict[str, Any]:
    bench = _load_benchmark_module()
    seeds: list[dict[str, Any]] = []
    for seed in CONFIG["evaluation_seeds"]:
        catalog, events, as_of_ts = bench._synthetic_dataset(
            n_users=CONFIG["users"],
            n_items=CONFIG["items"],
            dim=CONFIG["embedding_dim"],
            seed=seed,
        )
        positive_users: dict[str, int] = {}
        for event in events:
            if event["event_type"] in {"click", "conversion", "purchase", "add_to_cart"}:
                positive_users[event["user_id"]] = positive_users.get(event["user_id"], 0) + 1
        eligible = sorted(user for user, count in positive_users.items() if count >= 2)
        seeds.append(
            {
                "seed": seed,
                "catalog_sha256": _hash(catalog),
                "events_sha256": _hash(events),
                "events": len(events),
                "catalog_items": len(catalog),
                "users_with_positive_history": len(positive_users),
                "eligible_users_for_eval": len(eligible),
                "holdout_users": min(len(eligible), CONFIG["users"]),
                "as_of_ts": as_of_ts,
            }
        )
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "SYNTHETIC",
        "protocol": CONFIG,
        "generator_sha256": hashlib.sha256(
            (ROOT / "benchmarks" / "run_recommendation_bench.py").read_bytes()
        ).hexdigest(),
        "seeds": seeds,
    }


def main() -> int:
    manifest = build_manifest()
    out = Path(__file__).resolve().parent / "results" / "dataset_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)} ({len(manifest['seeds'])} seeds)")
    for row in manifest["seeds"]:
        print(
            f"  seed={row['seed']} events={row['events']} "
            f"eligible_users={row['eligible_users_for_eval']} "
            f"events_sha256={row['events_sha256'][:12]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
