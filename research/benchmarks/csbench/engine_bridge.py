"""Bridge from research datasets to the real CausalStream recommendation engine.

The production engine expects catalog items with embeddings and experience
configuration. Research runners build a point-in-time catalog from the training
stage only (popularity, mean rating/quality, recency freshness and content
embeddings), then call the real ``RecommendationEngine`` scoring and pipeline
code. Nothing here mocks engine behavior or invents metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from causal_stream.recommendation import (
    HardConstraints,
    ObjectiveWeights,
    RecommendationEngine,
    build_experience_config,
    build_user_profile,
)
from causal_stream.retrieval_backends import (
    RetrievalIndexArtifact,
    build_retrieval_index,
)

__all__ = [
    "build_real_catalog",
    "build_research_retrieval_index",
    "engine_default_scores",
    "engine_relevance_scores",
    "make_engine",
    "make_events",
    "profile_for_user",
]


def build_real_catalog(
    *,
    n_items: int,
    train_items: np.ndarray,
    train_timestamps: np.ndarray | None,
    train_ratings: np.ndarray | None,
    stage_cutoff: float,
    item_embeddings: np.ndarray,
    item_categories: Sequence[str],
    item_tags: Sequence[Sequence[str]] | None = None,
    half_life_s: float = 180.0 * 86400.0,
) -> list[dict[str, Any]]:
    """Build a point-in-time catalog using training-stage statistics only."""
    train_items = np.asarray(train_items, dtype=np.int64)
    counts = np.bincount(train_items, minlength=n_items).astype(np.float64)
    max_count = max(1.0, float(counts.max()))
    popularity = counts / max_count * 100.0
    timestamps = (
        np.asarray(train_timestamps, dtype=np.float64)
        if train_timestamps is not None
        else np.zeros(len(train_items), dtype=np.float64)
    )
    ratings = (
        np.asarray(train_ratings, dtype=np.float64)
        if train_ratings is not None
        else np.ones(len(train_items), dtype=np.float64)
    )
    rating_sum = np.bincount(train_items, weights=np.clip(ratings, 0.0, 5.0), minlength=n_items)
    rating_max = np.full(n_items, 5.0, dtype=np.float64)
    mean_rating = np.divide(
        rating_sum, np.maximum(1.0, counts), out=np.zeros(n_items), where=counts > 0
    )
    quality = np.clip(mean_rating / rating_max, 0.0, 1.0)
    last_ts = np.full(n_items, float("-inf"), dtype=np.float64)
    np.maximum.at(last_ts, train_items, timestamps) if len(train_items) else None
    recency_days = np.where(counts > 0, np.maximum(0.0, (stage_cutoff - last_ts) / 86400.0), 3650.0)
    freshness = np.exp(-recency_days / max(1.0, half_life_s / 86400.0))
    embedding_rows = np.asarray(item_embeddings, dtype=np.float64)
    norms = np.maximum(1e-12, np.linalg.norm(embedding_rows, axis=1, keepdims=True))
    normalized = embedding_rows / norms
    catalog: list[dict[str, Any]] = []
    for item_id in range(n_items):
        tags = list(item_tags[item_id]) if item_tags is not None else []
        catalog.append(
            {
                "item_id": int(item_id),
                "embedding": [float(x) for x in normalized[item_id]],
                "category": str(item_categories[item_id]) if item_categories else "unknown",
                "seller": str(item_categories[item_id]) if item_categories else "unknown",
                "price": 1.0,
                "popularity": float(popularity[item_id]),
                "quality": float(quality[item_id]),
                "freshness": float(freshness[item_id]),
                "ctr_score": None,
                "tags": tags,
                "metadata": {"available": True},
            }
        )
    return catalog


def build_research_retrieval_index(
    *,
    n_items: int,
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_timestamps: np.ndarray,
    stage_cutoff: float,
    half_life_s: float = 180.0 * 86400.0,
    top_k: int = 50,
    window: int = 1,
    deduplicate_pairs: bool = False,
    version: str = "research-training-v1",
) -> RetrievalIndexArtifact:
    """Build the leakage-free retrieval artifact consumed by the full pipeline.

    Trained strictly on training-band interactions. Used for time-aware popularity,
    sequential transitions, and symmetric co-visitation candidates.
    """
    return build_retrieval_index(
        n_items=n_items,
        user_ids=np.asarray(train_users, dtype=np.int64),
        item_ids=np.asarray(train_items, dtype=np.int64),
        timestamps=np.asarray(train_timestamps, dtype=np.float64),
        cutoff=float(stage_cutoff),
        half_life_s=half_life_s,
        top_k=top_k,
        window=window,
        deduplicate_pairs=deduplicate_pairs,
        version=version,
        metadata={"stage_cutoff": float(stage_cutoff)},
    )


def make_engine(
    catalog: Sequence[Mapping[str, Any]],
    *,
    k: int = 10,
    retrieval_k: int = 50,
    profile_half_life_s: float = 180.0 * 86400.0,
    retrieval_index: RetrievalIndexArtifact | None = None,
    objective: ObjectiveWeights | None = None,
) -> tuple[RecommendationEngine, Any]:
    config = build_experience_config(
        "homepage_personalization",
        experience_id="research-real-data",
        name="Research real-data evaluation",
        k=k,
        top_k_retrieve=retrieval_k,
        objective=objective,
        hard_constraints=HardConstraints(max_sponsored=0),
    )
    engine = RecommendationEngine(
        list(catalog),
        default_config=config,
        profile_half_life_s=profile_half_life_s,
        model_version="research-real-data",
        retrieval_index=retrieval_index,
    )
    return engine, config


def make_events(
    *,
    user_indices: np.ndarray,
    item_indices: np.ndarray,
    timestamps: np.ndarray,
    prefix: str = "evt",
    event_type: str = "view",
) -> list[dict[str, Any]]:
    """Convert integer arrays into CausalStream interaction events."""
    events: list[dict[str, Any]] = []
    for index in range(len(user_indices)):
        ts = float(timestamps[index])
        events.append(
            {
                "event_id": f"{prefix}-{index}",
                "user_id": f"u{int(user_indices[index])}",
                "item_id": int(item_indices[index]),
                "event_type": event_type,
                "event_ts": ts,
                "session_id": f"s-{int(user_indices[index])}-{index // 10}",
                "metadata": {"source": "research-real-data"},
            }
        )
    return events


def coerce_events(
    *,
    user_indices: np.ndarray,
    item_indices: np.ndarray,
    timestamps: np.ndarray,
    prefix: str = "evt",
    event_type: str = "view",
) -> list[Any]:
    """Build coerced InteractionEvent rows once for profile construction."""
    from causal_stream.recommendation import _coerce_events

    return _coerce_events(
        make_events(
            user_indices=user_indices,
            item_indices=item_indices,
            timestamps=timestamps,
            prefix=prefix,
            event_type=event_type,
        )
    )


def profile_from_events(
    coerced_events: Sequence[Any],
    user_key: str,
    cutoff: float,
    catalog: Mapping[int, Any],
    half_life_s: float = 180.0 * 86400.0,
) -> Any:
    return build_user_profile(
        coerced_events,
        user_key,
        cutoff,
        knowledge_ts=cutoff,
        catalog=catalog,
        half_life_s=half_life_s,
    )


def profile_for_user(
    events: Sequence[Mapping[str, Any]],
    user_key: str,
    cutoff: float,
    catalog: Mapping[int, Any],
    half_life_s: float = 180.0 * 86400.0,
) -> Any:
    from causal_stream.recommendation import _coerce_events

    coerced = _coerce_events(events)
    return profile_from_events(coerced, user_key, cutoff, catalog, half_life_s)


def _score_items(
    engine: RecommendationEngine,
    config: Any,
    profile: Any,
    candidate_items: Sequence[Any],
    weights: Mapping[str, float],
) -> np.ndarray:
    if not candidate_items:
        return np.zeros(0, dtype=np.float64)
    affinity_max = max(
        (max(0.0, engine._affinity_raw(item, profile)) for item in candidate_items),
        default=0.0,
    )
    available = engine._available_objective_weights(dict(weights), candidate_items)
    scores = np.empty(len(candidate_items), dtype=np.float64)
    for index, item in enumerate(candidate_items):
        scores[index] = engine._score_item(item, profile, available, affinity_max)[0]
    return scores


def engine_default_scores(
    engine: RecommendationEngine, config: Any, profile: Any, candidate_items: Sequence[Any]
) -> np.ndarray:
    """CausalStream default multi-objective scores for an explicit candidate list."""
    return _score_items(
        engine, config, profile, candidate_items, dict(config.objective.normalized())
    )


def engine_relevance_scores(
    engine: RecommendationEngine, config: Any, profile: Any, candidate_items: Sequence[Any]
) -> np.ndarray:
    """CausalStream relevance-only objective scores for an explicit candidate list."""
    return _score_items(engine, config, profile, candidate_items, {"relevance": 1.0})
