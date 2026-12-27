#!/usr/bin/env python3
"""Run the CausalStream customer demonstration on clearly labelled synthetic data.

Exercises the real customer API and platform state through the full lifecycle:
feature contract and freshness, catalog and events, retrieval and slate
comparison (including a negative long-tail result), preview/rank decision
records, synthetic OPE with a customer-facing explanation, policy approval,
fail-closed gate, safe rollout to 100%, evidence bundle, exposure/outcome
attribution and monitoring.

Usage:
    .venv/bin/python research/demo/run_customer_demo.py \
        --output-dir docs/acceptance/final-upgrade-20261225
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_stream.api import build_customer_app  # noqa: E402
from causal_stream.decision_lifecycle import verify_decision_record  # noqa: E402
from causal_stream.recommendation import (  # noqa: E402
    CandidateSourceConfig,
    HardConstraints,
    ObjectiveWeights,
    RecommendationEngine,
    RecommendationExperienceConfig,
    RerankConfig,
    intra_list_diversity,
    long_tail_exposure,
    ndcg_at_k_from_truth,
)
from causal_stream.state import PlatformState  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "acceptance" / "final-upgrade-20261225"
TENANT = "demo"
CUSTOMER_KEY = "cs_demo_synthetic_customer_key_12345"
OPE_ROLLOUT_STAGES = ("canary_5", "canary_25", "prod_100")


def _synthetic_catalog() -> list[dict[str, Any]]:
    """24 synthetic items: 6 head, 6 mid, 12 tail with skewed popularity."""
    catalog: list[dict[str, Any]] = []
    for item_id in range(24):
        if item_id < 6:
            popularity = float(100 - item_id * 6)
        elif item_id < 12:
            popularity = float(34 - (item_id - 6) * 4)
        else:
            popularity = float(12 - (item_id - 12) * 0.8)
        category = ("books", "toys", "games")[item_id % 3]
        angle = 0.45 * item_id
        catalog.append(
            {
                "item_id": item_id,
                "embedding": [
                    round(float(math.cos(angle)), 6),
                    round(float(math.sin(angle)), 6),
                    round(float((item_id % 4) - 1.5), 6),
                ],
                "category": category,
                "categories": [category],
                "seller": f"seller_{item_id % 4}",
                "price": float(10 + item_id),
                "popularity": popularity,
                "quality": round(0.45 + 0.5 * popularity / 100.0, 4),
                "freshness": 0.9 if item_id >= 12 else 0.6,
                "ctr_score": round(0.25 + 0.5 * popularity / 100.0, 4),
                "tags": [category, "tail" if item_id >= 12 else "head"],
                "metadata": {
                    "categories": [category],
                    "available": True,
                    "eligible": True,
                    "synthetic": True,
                },
            }
        )
    return catalog


def _synthetic_history() -> dict[str, dict[str, Any]]:
    """Deterministic synthetic history and held-out clicks per user."""
    base = float(int(time.time()) - 7200)
    histories: dict[str, list[dict[str, Any]]] = {}
    holdout: dict[str, set[int]] = {}
    for user in range(8):
        uid = f"u{user}"
        history_items: list[int] = []
        for j in range(10):
            if j % 3 == 0:
                item = 12 + (user * 3 + j) % 12
            elif j % 3 == 1:
                item = (user * 2 + j) % 6
            else:
                item = 6 + (user + j) % 6
            if item not in history_items:
                history_items.append(item)
        head_targets = [(user + offset) % 6 for offset in range(1, 7)]
        mid_targets = [6 + (user + offset) % 6 for offset in range(1, 7)]
        first = next(item for item in head_targets if item not in history_items)
        second = next(item for item in mid_targets if item not in history_items and item != first)
        holdout[uid] = {first, second}
        histories[uid] = [
            {
                "event_id": f"demo-{uid}-{j}",
                "user_id": uid,
                "item_id": item,
                "event_type": "click" if j % 3 != 1 else "impression",
                "event_ts": base + user * 60.0 + j * 10.0,
                "session_id": f"demo-session-{uid}-{j // 5}",
                "metadata": {"synthetic": True},
            }
            for j, item in enumerate(history_items)
        ]
    return {"histories": histories, "holdout": holdout}


def _ndcg(top: list[int], truth: set[int]) -> float:
    labels = [1.0 if item in truth else 0.0 for item in top]
    relevance = [1.0] * len(truth)
    return float(ndcg_at_k_from_truth(labels, relevance, len(top)))


def _api_catalog_payload(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Nest extended item fields under metadata for the strict catalog API schema."""
    rows: list[dict[str, Any]] = []
    for item in catalog:
        metadata = dict(item.get("metadata") or {})
        for key, value in item.items():
            if key not in {"item_id", "embedding", "popularity", "metadata"}:
                metadata[key] = value
        rows.append(
            {
                "item_id": item["item_id"],
                "embedding": item["embedding"],
                "popularity": item["popularity"],
                "metadata": metadata,
            }
        )
    return rows


def _comparison_metrics(
    catalog: list[dict[str, Any]],
    histories: dict[str, list[dict[str, Any]]],
    holdout: dict[str, set[int]],
    configs: dict[str, RecommendationExperienceConfig],
    as_of_ts: float,
) -> dict[str, Any]:
    engine = RecommendationEngine(catalog)
    all_events = [event for rows in histories.values() for event in rows]
    catalog_map = {int(item.item_id): item for item in engine._catalog.values()}
    results: dict[str, Any] = {}
    for name, config in configs.items():
        rows: dict[str, list[float]] = defaultdict(list)
        tail_items: set[int] = set()
        slates: list[int] = []
        for uid in sorted(histories):
            result = engine.recommend(
                uid,
                all_events,
                as_of_ts=as_of_ts,
                knowledge_ts=as_of_ts,
                config=config,
            )
            slate = [int(item.item_id) for item in result.items]
            slates.append(slate)
            rows["ndcg@4"].append(_ndcg(slate, holdout[uid]))
            rows["retrieval_pool_size"].append(float(len(result.retrieval_pool)))
            rows["long_tail_exposure"].append(long_tail_exposure(slate, catalog_map))
            rows["intra_list_diversity"].append(intra_list_diversity(slate, catalog_map))
            rows["latency_ms"].append(float(result.latency_ms))
            tail_items.update(item for item in slate if item >= 12)
        results[name] = {
            **{key: float(np.mean(values)) for key, values in sorted(rows.items())},
            "unique_items_served": len({item for slate in slates for item in slate}),
            "unique_tail_items_served": len(tail_items),
        }
    baseline = results["item_item_baseline"]
    for block in results.values():
        block["ndcg_delta_vs_baseline"] = float(block["ndcg@4"] - baseline["ndcg@4"])
        block["tail_exposure_delta_vs_baseline"] = float(
            block["long_tail_exposure"] - baseline["long_tail_exposure"]
        )
    return results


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


def _digest_preview(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "decision_id": record["decision_id"],
        "schema_version": record["schema_version"],
        "record_digest": record["record_digest"],
        "candidate_count": len(record["candidates"]),
        "execution_status": record["execution"]["status"],
        "evaluation_eligible": record["evaluation_eligibility"]["eligible_for_ope"],
        "propensity_available": record["propensity"]["available"],
        "answers": {
            "why": record["answers"]["why"],
            "alternatives": record["answers"]["alternatives"],
            "risks_and_assumptions": record["answers"]["risks_and_assumptions"],
            "approved_by": record["answers"]["approved_by"],
            "after_rollout": record["answers"]["after_rollout"],
            "reproduce": record["answers"]["reproduce"],
        },
    }


def run(output_dir: Path, verbose: bool = False) -> dict[str, Any]:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = _synthetic_catalog()
    synthetic = _synthetic_history()
    histories = synthetic["histories"]
    holdout = synthetic["holdout"]
    as_of_ts = float(int(time.time()) + 5)
    evidence: dict[str, Any] = {
        "schema": "causalstream.customer-demo.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synthetic_data": True,
        "data_statement": (
            "All tenants, items, users, events, rewards and outcomes in this demonstration "
            "are deterministic synthetic fixtures. No value is production customer data "
            "or measured customer impact."
        ),
        "steps": {},
    }
    with tempfile.TemporaryDirectory(prefix="causalstream-final-demo-") as tmp:
        root = Path(tmp)
        platform = PlatformState(
            state_db_path=str(root / "state.sqlite3"),
            ingestion_db_path=str(root / "ingestion.sqlite3"),
            feature_history_db_path=str(root / "features.sqlite3"),
            outcome_db_path=str(root / "outcomes.sqlite3"),
            rank_timeout_ms=2000.0,
            require_policy_approval=True,
        )
        _, key = platform.create_tenant(TENANT, api_key=CUSTOMER_KEY)
        app = build_customer_app(platform, bootstrap_env=False)
        try:
            with TestClient(app) as client:
                headers = {"X-API-Key": key}

                def post(path: str, payload: dict[str, Any]) -> Any:
                    response = client.post(path, headers=headers, json=payload)
                    if verbose:
                        print(f"POST {path} -> {response.status_code}", flush=True)
                    return response

                def get(path: str) -> Any:
                    response = client.get(path, headers=headers)
                    if verbose:
                        print(f"GET {path} -> {response.status_code}", flush=True)
                    return response

                # 1. Data connection and event schema validation.
                contract_resp = post(
                    "/v1/features/contract",
                    {
                        "version": "demo-v1",
                        "name": "demo_customer_features",
                        "schema": {
                            "demand": "float",
                            "loyalty": "float",
                            "promo_opt_in": "bool",
                        },
                        "transform_spec": {"demand": "log1p"},
                        "dependencies": {"source": "synthetic_events"},
                        "max_age_s": 3600.0,
                        "entity": "customer",
                        "owner": "demo-growth-team",
                        "description": "Synthetic demo feature contract",
                        "missing_value_policy": "fill_zero",
                    },
                )
                assert contract_resp.status_code == 200, contract_resp.text
                now = time.time()
                feature_writes = [
                    {
                        "entity_id": uid,
                        "event_ts": now - 30.0 + index,
                        "features": (
                            {"demand": 1.0 + 0.2 * index, "loyalty": 0.4 + 0.05 * index}
                            if index % 2 == 0
                            else {
                                "demand": 0.8 + 0.2 * index,
                                "loyalty": 0.5,
                                "promo_opt_in": True,
                            }
                        ),
                    }
                    for index, uid in enumerate(sorted(histories))
                ]
                write_resp = post("/v1/features/events", {"events": feature_writes})
                assert write_resp.status_code == 200, write_resp.text
                features_snap = get("/v1/features").json()
                contract = features_snap["contract"]
                evidence["steps"]["1_data_and_features"] = {
                    "contract": {
                        "name": contract["name"],
                        "version": contract["version"],
                        "entity": contract["entity"],
                        "owner": contract["owner"],
                        "missing_value_policy": contract["missing_value_policy"],
                        "contract_hash": contract["contract_hash"],
                        "max_age_s": contract["max_age_s"],
                    },
                    "feature_events_accepted": write_resp.json().get(
                        "accepted", len(feature_writes)
                    ),
                    "registry_features": features_snap["registry"]["features"],
                    "freshness": {
                        key_: features_snap["freshness"].get(key_)
                        for key_ in (
                            "entities",
                            "records",
                            "fresh_entities",
                            "stale_entities",
                            "freshness_lag_s",
                            "feature_coverage",
                            "feature_missing_counts",
                        )
                    },
                    "freshness_lineage": features_snap["freshness"]["lineage"],
                }

                # 2. Catalog and interaction ingestion.
                catalog_resp = post("/v1/catalog/items", {"items": _api_catalog_payload(catalog)})
                assert catalog_resp.status_code == 200, catalog_resp.text
                flat_events: list[dict[str, Any]] = []
                for rows in histories.values():
                    for row in rows:
                        flat_events.append(
                            {
                                **row,
                                "event_ts": float(row["event_ts"]),
                            }
                        )
                events_resp = post("/v1/events", {"events": flat_events})
                assert events_resp.status_code == 200, events_resp.text
                evidence["steps"]["1_data_and_features"]["catalog_items"] = len(catalog)
                evidence["steps"]["1_data_and_features"]["interaction_events_accepted"] = (
                    events_resp.json().get("accepted")
                )
                evidence["steps"]["1_data_and_features"]["event_types"] = sorted(
                    {row["event_type"] for row in flat_events}
                )

                # 3. Recommendation experiences and previews with decision records.
                base_sources = [
                    {"source": "item_item", "quota": 20},
                    {"source": "content", "quota": 10},
                    {
                        "source": "popularity",
                        "quota": 10,
                        "params": {"time_aware": True},
                    },
                ]
                tail_sources = [
                    *base_sources,
                    {
                        "source": "long_tail",
                        "quota": 10,
                        "params": {"tail_fraction": 0.5, "exploration_weight": 0.2},
                    },
                ]
                exp_base = post(
                    "/v1/recommendations/experiences",
                    {
                        "name": "Demo homepage baseline",
                        "template_id": "homepage_personalization",
                        "k": 4,
                        "top_k_retrieve": 30,
                        "candidate_sources": base_sources,
                        "fallback_to_popularity": False,
                    },
                )
                assert exp_base.status_code == 200, exp_base.text
                exp_tail = post(
                    "/v1/recommendations/experiences",
                    {
                        "name": "Demo homepage with long-tail exploration",
                        "template_id": "homepage_personalization",
                        "k": 4,
                        "top_k_retrieve": 30,
                        "candidate_sources": tail_sources,
                        "objective": {"long_tail": 0.25},
                        "fallback_to_popularity": False,
                    },
                )
                assert exp_tail.status_code == 200, exp_tail.text
                base_id = exp_base.json()["experience"]["experience_id"]
                tail_id = exp_tail.json()["experience"]["experience_id"]
                preview_base = post(
                    "/v1/recommendations/preview",
                    {"experience_id": base_id, "user_id": "u0", "k": 4},
                )
                preview_tail = post(
                    "/v1/recommendations/preview",
                    {"experience_id": tail_id, "user_id": "u0", "k": 4},
                )
                assert preview_base.status_code == 200, preview_base.text
                assert preview_tail.status_code == 200, preview_tail.text
                pb = preview_base.json()
                pt = preview_tail.json()
                assert verify_decision_record(pb["decision_record"])["valid"] is True
                assert verify_decision_record(pt["decision_record"])["valid"] is True
                evidence["steps"]["2_decision_provenance"] = {
                    "experiences": [
                        {"experience_id": base_id, "name": "Demo homepage baseline"},
                        {"experience_id": tail_id, "name": "Demo homepage long-tail"},
                    ],
                    "baseline_preview": {
                        "items": [
                            {
                                "item_id": item["item_id"],
                                "rank": item["rank"],
                                "score": item["score"],
                                "source": item["source"],
                                "explanation": item["explanation"],
                            }
                            for item in pb["items"]
                        ],
                        "funnel": pb["funnel"],
                        "source_contributions": pb["source_contributions"],
                        "retrieval_pool_size": pb.get("retrieval_pool_size"),
                        "decision_record": _digest_preview(pb["decision_record"]),
                    },
                    "tail_preview": {
                        "items": [
                            {
                                "item_id": item["item_id"],
                                "rank": item["rank"],
                                "score": item["score"],
                                "source": item["source"],
                                "explanation": item["explanation"],
                            }
                            for item in pt["items"]
                        ],
                        "source_contributions": pt["source_contributions"],
                        "decision_record": _digest_preview(pt["decision_record"]),
                    },
                }

                # 4. Serving decision, exposure, outcome ingestion and attribution.
                rank_resp = post(
                    "/v1/rank",
                    {
                        "user_id": "u0",
                        "k": 4,
                        "request_id": "demo-req-rank-1",
                    },
                )
                assert rank_resp.status_code == 200, rank_resp.text
                ranked = rank_resp.json()
                rank_record = ranked["decision_record"]
                assert verify_decision_record(rank_record)["valid"] is True
                first_item = int(ranked["items"][0]["item_id"])
                outcome_ctr = post(
                    "/v1/events",
                    {
                        "events": [
                            {
                                "event_id": "demo-outcome-click-1",
                                "event_type": "click",
                                "user_id": "u0",
                                "item_id": first_item,
                                "request_id": "demo-req-rank-1",
                                "value": 1.0,
                                "event_ts": time.time() + 0.2,
                                "metadata": {"synthetic": True},
                            },
                            {
                                "event_id": "demo-outcome-conv-1",
                                "event_type": "conversion",
                                "user_id": "u0",
                                "item_id": first_item,
                                "request_id": "demo-req-rank-1",
                                "value": 1.0,
                                "event_ts": time.time() + 0.4,
                                "metadata": {"synthetic": True},
                            },
                        ]
                    },
                )
                assert outcome_ctr.status_code == 200, outcome_ctr.text
                attribution_resp = post(
                    "/v1/ingestion/outcomes/attribution",
                    {
                        "decision_id": "demo-req-rank-1",
                        "outcome_types": ["click", "conversion"],
                        "attribution_window_s": 86400.0,
                    },
                )
                attribution = (
                    attribution_resp.json()
                    if attribution_resp.status_code == 200
                    else {
                        "status_code": attribution_resp.status_code,
                        "detail": attribution_resp.text,
                    }
                )
                evidence["steps"]["3_execution_and_outcomes"] = {
                    "rank_request_id": "demo-req-rank-1",
                    "served_items": [
                        {
                            "item_id": item["item_id"],
                            "rank": item.get("rank", position),
                            "score": item["score"],
                            "source": item["source"],
                            "propensity": item.get("propensity"),
                        }
                        for position, item in enumerate(ranked["items"], start=1)
                    ],
                    "served_decision_record": _digest_preview(rank_record),
                    "outcomes_ingested": outcome_ctr.json().get("accepted"),
                    "outcome_attribution": attribution,
                    "ope_logs_available": get("/v1/ope/logs").status_code == 200,
                }

                # 5. Retrieval and slate comparison on the synthetic holdout.
                base_cfg = RecommendationExperienceConfig(
                    name="item_item_baseline",
                    candidate_sources=(
                        CandidateSourceConfig("item_item", quota=20),
                        CandidateSourceConfig("content", quota=10),
                        CandidateSourceConfig("popularity", quota=10, params={"time_aware": True}),
                    ),
                    k=4,
                    top_k_retrieve=30,
                    objective=ObjectiveWeights(),
                    hard_constraints=HardConstraints(max_sponsored=0),
                    rerank=RerankConfig(diversity_lambda=0.2),
                    fallback_to_popularity=False,
                )
                configs = {
                    "item_item_baseline": base_cfg,
                    "long_tail_only": replace(
                        base_cfg,
                        name="long_tail_only",
                        candidate_sources=(
                            CandidateSourceConfig(
                                "long_tail",
                                quota=20,
                                params={"tail_fraction": 0.5, "exploration_weight": 0.2},
                            ),
                        ),
                    ),
                    "baseline_plus_tail_source": replace(
                        base_cfg,
                        name="baseline_plus_tail_source",
                        candidate_sources=(
                            *base_cfg.candidate_sources,
                            CandidateSourceConfig(
                                "long_tail",
                                quota=10,
                                params={"tail_fraction": 0.5, "exploration_weight": 0.2},
                            ),
                        ),
                    ),
                    "baseline_plus_tail_objective_0.25": replace(
                        base_cfg,
                        name="baseline_plus_tail_objective_0.25",
                        candidate_sources=(
                            *base_cfg.candidate_sources,
                            CandidateSourceConfig(
                                "long_tail",
                                quota=10,
                                params={"tail_fraction": 0.5, "exploration_weight": 0.2},
                            ),
                        ),
                        objective=ObjectiveWeights(long_tail=0.25),
                    ),
                    "baseline_category_cap_1": replace(
                        base_cfg,
                        name="baseline_category_cap_1",
                        hard_constraints=HardConstraints(max_sponsored=0, max_per_category=1),
                    ),
                }
                comparison = _comparison_metrics(catalog, histories, holdout, configs, as_of_ts)
                best_ndcg_name = max(comparison, key=lambda name: comparison[name]["ndcg@4"])
                most_tail_name = max(
                    comparison, key=lambda name: comparison[name]["long_tail_exposure"]
                )
                baseline_metrics = comparison["item_item_baseline"]
                worst_name = min(
                    (name for name in comparison if name != "item_item_baseline"),
                    key=lambda name: comparison[name]["ndcg_delta_vs_baseline"],
                )
                tail_source_metrics = comparison["baseline_plus_tail_source"]
                tail_only_metrics = comparison["long_tail_only"]
                tail_objective_metrics = comparison["baseline_plus_tail_objective_0.25"]
                negative_finding = (
                    f"{worst_name} had the lowest held-out NDCG@4 "
                    f"({comparison[worst_name]['ndcg_delta_vs_baseline']:+.4f} vs baseline) "
                    f"while tail exposure changed {comparison[worst_name]['tail_exposure_delta_vs_baseline']:+.3f}. "
                    f"The naive added long-tail source changed NDCG@4 by "
                    f"{tail_source_metrics['ndcg_delta_vs_baseline']:+.4f} and tail exposure by "
                    f"{tail_source_metrics['tail_exposure_delta_vs_baseline']:+.3f}; "
                    f"long_tail_only changed NDCG@4 by "
                    f"{tail_only_metrics['ndcg_delta_vs_baseline']:+.4f}. "
                    f"The highest NDCG@4 variant on this fixture is {best_ndcg_name} "
                    f"({comparison[best_ndcg_name]['ndcg@4']:.4f}); tail exposure is highest for "
                    f"{most_tail_name} ({comparison[most_tail_name]['long_tail_exposure']:.3f})."
                )
                evidence["steps"]["4_retrieval_and_slate_comparison"] = {
                    "data": "synthetic fixtures; 8 users; 24 items; 2 held-out head/mid clicks per user",
                    "variants": comparison,
                    "negative_result": {
                        "finding": negative_finding,
                        "worst_ndcg_variant": worst_name,
                        "worst_ndcg_delta": comparison[worst_name]["ndcg_delta_vs_baseline"],
                        "naive_tail_source_ndcg_delta": tail_source_metrics[
                            "ndcg_delta_vs_baseline"
                        ],
                        "naive_tail_source_tail_delta": tail_source_metrics[
                            "tail_exposure_delta_vs_baseline"
                        ],
                        "long_tail_only_ndcg_delta": tail_only_metrics["ndcg_delta_vs_baseline"],
                        "long_tail_only_tail_delta": tail_only_metrics[
                            "tail_exposure_delta_vs_baseline"
                        ],
                        "tail_objective_ndcg_delta": tail_objective_metrics[
                            "ndcg_delta_vs_baseline"
                        ],
                        "tail_objective_tail_delta": tail_objective_metrics[
                            "tail_exposure_delta_vs_baseline"
                        ],
                        "values": {
                            "best_ndcg_variant": best_ndcg_name,
                            "best_ndcg@4": comparison[best_ndcg_name]["ndcg@4"],
                            "most_tail_variant": most_tail_name,
                            "most_tail_exposure": comparison[most_tail_name]["long_tail_exposure"],
                            "baseline_ndcg@4": baseline_metrics["ndcg@4"],
                            "baseline_tail_exposure": baseline_metrics["long_tail_exposure"],
                        },
                        "interpretation": (
                            "These synthetic results do not establish production relevance. The "
                            "real-data validation benchmark is the authority for retrieval and "
                            "slate decisions; the demo shows how the product reports positive and "
                            "negative outcomes side by side, including relevance cost of tail and "
                            "constraint changes."
                        ),
                    },
                }

                # 6. Policy approval, OPE evidence, fail-closed gate and rollout simulation.
                baseline_policy = post(
                    "/v1/rankers",
                    {
                        "name": "demo_baseline",
                        "role": "baseline",
                        "uplift_lambda": 0.5,
                        "mmr_diversity": 0.1,
                        "top_k_retrieve": 50,
                        "model_version": "demo-ranker-1.0.0",
                    },
                )
                candidate_policy = post(
                    "/v1/rankers",
                    {
                        "name": "demo_candidate_v2",
                        "role": "candidate",
                        "uplift_lambda": 0.4,
                        "mmr_diversity": 0.2,
                        "top_k_retrieve": 50,
                        "model_version": "demo-ranker-2.0.0",
                    },
                )
                assert baseline_policy.status_code == 200, baseline_policy.text
                assert candidate_policy.status_code == 200, candidate_policy.text
                baseline_version = baseline_policy.json()["version"]["version_id"]
                candidate_version = candidate_policy.json()["version"]["version_id"]

                pre_approval = post("/v1/ope/evaluate", _ope_payload())
                assert pre_approval.status_code == 200, pre_approval.text
                pre_report = pre_approval.json()
                pre_advance = post("/v1/rollout/advance", {"reason": "attempt before approval"})
                evidence["steps"]["5_governance_fail_closed"] = {
                    "pre_approval_gate_passed": pre_report["gate"]["passed"],
                    "pre_approval_failed_checks": pre_report["gate"]["failed_checks"],
                    "pre_approval_advance_status": pre_advance.status_code,
                    "pre_approval_advance_detail": pre_advance.json().get("detail"),
                    "evidence_explanation": {
                        "evidence_source": pre_report["explanation"]["evidence_source"],
                        "change_status": pre_report["explanation"]["change"]["status"],
                        "supports": pre_report["explanation"]["supports"],
                        "does_not_support": pre_report["explanation"]["does_not_support"],
                    },
                }

                approved = []
                for version_id, note in (
                    (baseline_version, "synthetic demo baseline approval"),
                    (candidate_version, "synthetic demo candidate approval"),
                ):
                    response = post(
                        "/v1/rankers/approve",
                        {"version_id": version_id, "decision": "approve", "note": note},
                    )
                    assert response.status_code == 200, response.text
                    approved.append(
                        {
                            "version_id": version_id,
                            "status": response.json()["version"]["status"],
                            "approved_by": response.json()["version"]["approved_by"],
                        }
                    )

                stage_reports: list[dict[str, Any]] = []
                rollout_stages = ["shadow"]
                for target_stage in OPE_ROLLOUT_STAGES:
                    ope_resp = post("/v1/ope/evaluate", _ope_payload())
                    assert ope_resp.status_code == 200, ope_resp.text
                    ope_report = ope_resp.json()
                    assert ope_report["gate"]["passed"] is True, ope_report["gate"]
                    advance = post(
                        "/v1/rollout/advance",
                        {"reason": f"synthetic evidence gate passed for {target_stage}"},
                    )
                    assert advance.status_code == 200, advance.text
                    stage = advance.json()["rollout"]["stage"]
                    rollout_stages.append(stage)
                    stage_reports.append(
                        {
                            "target_stage": target_stage,
                            "rollout_stage": stage,
                            "report_id": ope_report["report_id"],
                            "gate_passed": ope_report["gate"]["passed"],
                            "gate_checks": [
                                {"name": check["name"], "passed": check["passed"]}
                                for check in ope_report["gate"]["checks"]
                            ],
                            "explanation": ope_report["explanation"],
                        }
                    )
                last_report_id = stage_reports[-1]["report_id"]
                bundle_resp = get(f"/v1/ope/reports/{last_report_id}/evidence")
                assert bundle_resp.status_code == 200, bundle_resp.text
                bundle = bundle_resp.json()
                rollout_final = get("/v1/rollout").json()
                evidence["steps"]["6_approval_and_rollout"] = {
                    "approvals": approved,
                    "rollout_stages": rollout_stages,
                    "stage_evaluations": stage_reports,
                    "final_rollout": {
                        "stage": rollout_final.get("stage"),
                        "baseline_policy": rollout_final.get("baseline_policy"),
                        "candidate_policy": rollout_final.get("candidate_policy"),
                        "policy_approval": rollout_final.get("policy_approval"),
                        "traffic_counts": rollout_final.get("traffic_counts"),
                    },
                    "evidence_bundle": {
                        "report_id": bundle.get("report_id"),
                        "input_digest": bundle.get("binding", {}).get("input_digest"),
                        "signature_present": "signature" in bundle,
                        "audit_trail_complete": bundle.get("audit_trail_complete"),
                        "audit_actions": sorted(
                            {
                                entry.get("action")
                                for entry in bundle.get("audit_trail", [])
                                if isinstance(entry, dict)
                            }
                        ),
                        "report_explanation_present": "explanation" in bundle.get("report", {}),
                    },
                }

                # 7. Monitoring and audit reconstruction.
                overview = get("/v1/overview").json()
                recommendations_overview = get("/v1/recommendations/overview").json()
                ope_history = get("/v1/ope/history").json()
                rollback_allowed = rollout_final.get("rollback_available")
                evidence["steps"]["7_monitoring"] = {
                    "overview": {
                        "tenant_id": overview.get("tenant_id"),
                        "catalog_size": overview.get("catalog_size"),
                        "active_rankers": overview.get("active_rankers"),
                        "rollout": overview.get("rollout"),
                        "usage": overview.get("usage"),
                    },
                    "recommendations_overview": {
                        "catalog": recommendations_overview.get("catalog"),
                        "quality": recommendations_overview.get("quality"),
                        "workflow": recommendations_overview.get("workflow"),
                    },
                    "ope_history_reports": len(ope_history.get("reports", ope_history))
                    if isinstance(ope_history, dict)
                    else len(ope_history),
                    "rollback_available": rollback_allowed,
                }
                audit_entries = platform.audit_entries(tenant_id=TENANT, limit=500)
                action_counts: dict[str, int] = defaultdict(int)
                for entry in audit_entries:
                    action_counts[str(entry.get("action"))] += 1
                evidence["steps"]["7_monitoring"]["audit_actions"] = dict(
                    sorted(action_counts.items())
                )
                evidence["steps"]["7_monitoring"]["audit_entry_count"] = len(audit_entries)
        finally:
            platform.close()

    evidence["runtime_seconds"] = round(time.time() - started, 3)
    evidence["limitations"] = [
        "Synthetic fixtures only: no customer data, no real causal effect.",
        "OPE evidence is synthetic and shows formula and workflow behavior, not online impact.",
        "Rollout progression is simulated inside one process; no production traffic was served.",
        "In-process latency values are demo measurements, not load-test evidence.",
    ]
    output_json = output_dir / "demo_project.json"
    output_json.write_text(json.dumps(evidence, indent=2, sort_keys=False) + "\n")
    summary_path = output_dir / "DEMO_RUN.md"
    summary_path.write_text(_render_summary(evidence), encoding="utf-8")
    print(f"[demo] wrote {output_json}", flush=True)
    print(f"[demo] wrote {summary_path}", flush=True)
    return evidence


def _render_summary(evidence: dict[str, Any]) -> str:
    steps = evidence["steps"]
    features = steps["1_data_and_features"]
    comparison = steps["4_retrieval_and_slate_comparison"]["variants"]
    rollout = steps["6_approval_and_rollout"]
    fail_closed = steps["5_governance_fail_closed"]
    lines = [
        "# CausalStream customer demonstration run (synthetic)",
        "",
        f"Generated: {evidence['generated_at']}",
        "",
        "> " + evidence["data_statement"],
        "",
        "## 1. Data and feature lifecycle",
        "",
        f"- Contract `{features['contract']['name']}` version "
        f"`{features['contract']['version']}` hash `{features['contract']['contract_hash'][:18]}…`",
        f"- Entity `{features['contract']['entity']}`, owner `{features['contract']['owner']}`, "
        f"missing-value policy `{features['contract']['missing_value_policy']}`",
        f"- Catalog items: {features['catalog_items']}; interaction events accepted: "
        f"{features['interaction_events_accepted']}; feature events accepted: "
        f"{features['feature_events_accepted']}",
        f"- Freshness: {features['freshness']}",
        "",
        "## 2. Retrieval and slate comparison (synthetic holdout)",
        "",
        "| Variant | NDCG@4 | ΔNDCG vs baseline | Tail exposure | ΔTail vs baseline | "
        "Unique tail items |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in comparison.items():
        lines.append(
            f"| {name} | {row['ndcg@4']:.4f} | {row['ndcg_delta_vs_baseline']:+.4f} | "
            f"{row['long_tail_exposure']:.3f} | {row['tail_exposure_delta_vs_baseline']:+.3f} | "
            f"{row['unique_tail_items_served']} |"
        )
    lines += [
        "",
        f"**Negative result:** {steps['4_retrieval_and_slate_comparison']['negative_result']['finding']}",
        "",
        "## 3. Decision provenance",
        "",
        "- Preview decision records verified: 2; rank decision record verified: 1",
        f"- Served record digest: `{steps['3_execution_and_outcomes']['served_decision_record']['record_digest']}`",
        f"- Propensity logging available on served record: "
        f"`{steps['3_execution_and_outcomes']['served_decision_record']['propensity_available']}`",
        f"- Outcome attribution result: `{json.dumps(steps['3_execution_and_outcomes']['outcome_attribution'])[:300]}`",
        "",
        "## 4. Governance, evidence and rollout",
        "",
        f"- Pre-approval gate passed: `{fail_closed['pre_approval_gate_passed']}`; failed checks: "
        f"`{fail_closed['pre_approval_failed_checks']}`; advance HTTP status: "
        f"`{fail_closed['pre_approval_advance_status']}`",
        f"- Rollout stages: {' → '.join(rollout['rollout_stages'])}",
        f"- Approvals: {json.dumps(rollout['approvals'])}",
        f"- Final rollout stage: `{rollout['final_rollout']['stage']}`",
        f"- Evidence bundle input digest: `{rollout['evidence_bundle'].get('input_digest')}`; "
        f"audit trail complete: `{rollout['evidence_bundle'].get('audit_trail_complete')}`",
        f"- Audit actions recorded: {sorted(steps['7_monitoring']['audit_actions'])}",
        "",
        "## 5. Limitations",
        "",
    ]
    lines += [f"- {item}" for item in evidence["limitations"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
