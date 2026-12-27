"""Modular real-time recommendation and personalization engine.

This module is the standalone recommendation lifecycle layer for CausalStream. It
covers user/context understanding, item understanding, multi-source candidate
generation, multi-objective scoring, hard constraints, diversity re-ranking,
feedback attribution and offline quality evaluation.

All ranking outputs are *predicted* scores. They are not incremental business
outcomes: observed outcomes are reported separately, and incremental impact must
be established with causal OPE or a controlled experiment. The engine is
deterministic for a fixed catalog, event history, configuration and timestamp,
uses only the Python standard library and NumPy, and validates all bounded
inputs with clear ``ValueError`` messages.
"""

from __future__ import annotations

import heapq
import math
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import numpy as np

from .retrieval_backends import RetrievalIndexArtifact

__all__ = [
    "CandidateIndex",
    "CatalogItem",
    "CandidateSourceConfig",
    "ExactNumpyIndex",
    "HardConstraints",
    "InteractionEvent",
    "ObjectiveWeights",
    "RecommendationEngine",
    "RecommendationExperienceConfig",
    "RecommendationTemplate",
    "RerankConfig",
    "UserProfile",
    "auc_score",
    "average_precision_at_k",
    "brier_score",
    "build_experience_config",
    "build_user_profile",
    "candidate_coverage",
    "catalog_item_from_mapping",
    "expected_calibration_error",
    "get_template",
    "hit_rate_at_k",
    "intra_list_diversity",
    "list_templates",
    "log_loss",
    "long_tail_exposure",
    "mrr_at_k",
    "ndcg_at_k",
    "novelty_score",
    "popularity_bias",
    "precision_at_k",
    "recall_at_k",
    "retrieval_precision_at_k",
    "retrieval_recall_at_k",
    "serendipity_score",
    "summarize_feedback",
]

EVENT_TYPES: frozenset[str] = frozenset(
    {
        "impression",
        "click",
        "conversion",
        "purchase",
        "skip",
        "dwell",
        "dismiss",
        "not_interested",
        "dislike",
        "add_to_cart",
        "view",
    }
)
POSITIVE_EVENT_TYPES: frozenset[str] = frozenset(
    {"click", "conversion", "purchase", "add_to_cart", "view"}
)
NEGATIVE_EVENT_TYPES: frozenset[str] = frozenset({"skip", "dismiss", "not_interested", "dislike"})
CANDIDATE_SOURCES: frozenset[str] = frozenset(
    {
        "two_tower",
        "item_item",
        "content",
        "session",
        "similar_user",
        "popularity",
        "trending",
        "cold_start",
        "long_tail",
    }
)
MAX_CATALOG_ITEMS = 100_000
MAX_EVENTS = 200_000
MAX_K = 100
MAX_TOP_K_RETRIEVE = 1000
PREDICTION_NOTE = (
    "Scores are predicted ranking signals, not incremental business outcomes. "
    "Use causal OPE or a controlled experiment to measure incremental impact."
)


def _finite(value: Any, name: str) -> float:
    """Return a finite float or raise a clear ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _bounded_unit(value: Any, name: str) -> float:
    """Validate a number in [0, 1]."""
    out = _finite(value, name)
    if out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return out


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    """Normalize a string or sequence of strings into a clean tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw = list(value)
    else:
        raise ValueError(f"{name} must be a string or sequence of strings")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must contain non-empty strings")
        text = item.strip()
        if text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def _int_tuple(value: Any, name: str) -> tuple[int, ...]:
    """Normalize a sequence of non-negative integer ids."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of integer ids")
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)) or int(item) < 0:
            raise ValueError(f"{name} must contain non-negative integer ids")
        out.append(int(item))
    return tuple(out)


@dataclass(frozen=True)
class ObjectiveWeights:
    """Configurable multi-objective weights; all weights are non-negative."""

    relevance: float = 0.30
    ctr: float = 0.15
    conversion: float = 0.10
    purchase: float = 0.05
    revenue: float = 0.05
    engagement: float = 0.08
    retention: float = 0.02
    satisfaction: float = 0.05
    quality: float = 0.05
    uplift: float = 0.08
    freshness: float = 0.04
    popularity: float = 0.03
    diversity: float = 0.0
    # Candidate-level collaborative retrieval confidence (item_item/session/similar_user).
    # Default 0.0 keeps existing configurations unchanged; a positive weight activates
    # the component only when collaborative candidates are present.
    collaborative: float = 0.0
    # Soft exposure boost for low-popularity catalog items (1 - normalized popularity).
    # Default 0.0 keeps existing configurations unchanged. Measure the relevance cost
    # with the long-tail source and a constrained evaluation before enabling it.
    long_tail: float = 0.0
    custom_weights: tuple[tuple[str, float], ...] = ()

    def normalized(self) -> dict[str, float]:
        """Validate weights and return normalized weights that sum to one."""
        raw: dict[str, float] = {
            "relevance": _finite(self.relevance, "objective.relevance"),
            "ctr": _finite(self.ctr, "objective.ctr"),
            "conversion": _finite(self.conversion, "objective.conversion"),
            "purchase": _finite(self.purchase, "objective.purchase"),
            "revenue": _finite(self.revenue, "objective.revenue"),
            "engagement": _finite(self.engagement, "objective.engagement"),
            "retention": _finite(self.retention, "objective.retention"),
            "satisfaction": _finite(self.satisfaction, "objective.satisfaction"),
            "quality": _finite(self.quality, "objective.quality"),
            "uplift": _finite(self.uplift, "objective.uplift"),
            "freshness": _finite(self.freshness, "objective.freshness"),
            "popularity": _finite(self.popularity, "objective.popularity"),
            "diversity": _finite(self.diversity, "objective.diversity"),
            "collaborative": _finite(self.collaborative, "objective.collaborative"),
            "long_tail": _finite(self.long_tail, "objective.long_tail"),
        }
        if any(value < 0.0 for value in raw.values()):
            raise ValueError("objective weights must be non-negative")
        for name, value in self.custom_weights:
            if not isinstance(name, str) or not name.strip() or name in raw:
                raise ValueError("custom_weights names must be non-empty and unique")
            weight = _finite(value, f"objective.custom.{name}")
            if weight < 0.0:
                raise ValueError("objective weights must be non-negative")
            raw[name.strip()] = weight
        total = sum(raw.values())
        if total <= 1e-12:
            raise ValueError("at least one objective weight must be positive")
        return {name: weight / total for name, weight in raw.items()}

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation without normalizing."""
        data: dict[str, Any] = {
            "relevance": self.relevance,
            "ctr": self.ctr,
            "conversion": self.conversion,
            "purchase": self.purchase,
            "revenue": self.revenue,
            "engagement": self.engagement,
            "retention": self.retention,
            "satisfaction": self.satisfaction,
            "quality": self.quality,
            "uplift": self.uplift,
            "freshness": self.freshness,
            "popularity": self.popularity,
            "diversity": self.diversity,
            "collaborative": self.collaborative,
            "long_tail": self.long_tail,
        }
        if self.custom_weights:
            data["custom_weights"] = dict(self.custom_weights)
        return data


@dataclass(frozen=True)
class HardConstraints:
    """Hard eligibility, safety and business constraints that always win."""

    exclude_item_ids: tuple[int, ...] = ()
    blocked_categories: tuple[str, ...] = ()
    blocked_sellers: tuple[str, ...] = ()
    min_price: float | None = None
    max_price: float | None = None
    require_available: bool = True
    require_eligible: bool = True
    max_sponsored: int = 0
    max_per_category: int | None = None
    max_per_seller: int | None = None
    required_attributes: tuple[tuple[str, Any], ...] = ()

    def validate(self) -> None:
        """Validate all hard constraint values."""
        _int_tuple(self.exclude_item_ids, "constraints.exclude_item_ids")
        _string_tuple(self.blocked_categories, "constraints.blocked_categories")
        _string_tuple(self.blocked_sellers, "constraints.blocked_sellers")
        low = None if self.min_price is None else _finite(self.min_price, "constraints.min_price")
        high = None if self.max_price is None else _finite(self.max_price, "constraints.max_price")
        if low is not None and low < 0.0:
            raise ValueError("constraints.min_price must be non-negative")
        if high is not None and high < 0.0:
            raise ValueError("constraints.max_price must be non-negative")
        if low is not None and high is not None and low > high:
            raise ValueError("constraints.min_price must not exceed max_price")
        if isinstance(self.max_sponsored, bool) or int(self.max_sponsored) < 0:
            raise ValueError("constraints.max_sponsored must be a non-negative integer")
        for name, cap in (
            ("max_per_category", self.max_per_category),
            ("max_per_seller", self.max_per_seller),
        ):
            if cap is not None and (isinstance(cap, bool) or int(cap) < 0):
                raise ValueError(f"constraints.{name} must be a non-negative integer")
        for attr, _ in self.required_attributes:
            if not isinstance(attr, str) or not attr.strip():
                raise ValueError("constraints.required_attributes keys must be non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "exclude_item_ids": list(self.exclude_item_ids),
            "blocked_categories": list(self.blocked_categories),
            "blocked_sellers": list(self.blocked_sellers),
            "min_price": self.min_price,
            "max_price": self.max_price,
            "require_available": self.require_available,
            "require_eligible": self.require_eligible,
            "max_sponsored": self.max_sponsored,
            "max_per_category": self.max_per_category,
            "max_per_seller": self.max_per_seller,
            "required_attributes": [[key, value] for key, value in self.required_attributes],
        }


@dataclass(frozen=True)
class RerankConfig:
    """Soft diversity, novelty and presentation controls applied after scoring."""

    diversity_mode: Literal["mmr", "xquad"] = "mmr"
    diversity_lambda: float = 0.20
    novelty_weight: float = 0.0
    freshness_weight: float = 0.0
    # Suppress items the user already positively engaged with (click, cart,
    # conversion, purchase). Impressions alone do not suppress an item.
    suppress_repeated: bool = True
    # Repetition policy: suppress_recent (legacy recent profile window), suppress_consumed
    # (all positive history, optional window), decay (soft recency penalty, never hides the
    # item), or allow. Suppression applies only to consumption events, never impressions.
    repetition_policy: Literal["suppress_recent", "suppress_consumed", "decay", "allow"] = (
        "suppress_recent"
    )
    repetition_window_s: float | None = None
    repetition_decay_half_life_s: float = 30.0 * 86400.0
    repetition_penalty: float = 0.25
    separate_sponsored: bool = True
    sponsored_positions: tuple[int, ...] = ()
    xquad_redundancy_scale: float = 1.0

    def validate(self) -> None:
        """Validate finite, bounded reranking controls."""
        if self.diversity_mode not in {"mmr", "xquad"}:
            raise ValueError("rerank.diversity_mode must be 'mmr' or 'xquad'")
        if self.repetition_policy not in {"suppress_recent", "suppress_consumed", "decay", "allow"}:
            raise ValueError(
                "rerank.repetition_policy must be suppress_recent, suppress_consumed, decay or allow"
            )
        if (
            self.repetition_window_s is not None
            and _finite(self.repetition_window_s, "rerank.repetition_window_s") <= 0.0
        ):
            raise ValueError("rerank.repetition_window_s must be positive")
        if _finite(self.repetition_decay_half_life_s, "rerank.repetition_decay_half_life_s") <= 0.0:
            raise ValueError("rerank.repetition_decay_half_life_s must be positive")
        if _finite(self.repetition_penalty, "rerank.repetition_penalty") < 0.0:
            raise ValueError("rerank.repetition_penalty must be non-negative")
        if _finite(self.diversity_lambda, "rerank.diversity_lambda") < 0.0:
            raise ValueError("rerank.diversity_lambda must be non-negative")
        if _finite(self.novelty_weight, "rerank.novelty_weight") < 0.0:
            raise ValueError("rerank.novelty_weight must be non-negative")
        if _finite(self.freshness_weight, "rerank.freshness_weight") < 0.0:
            raise ValueError("rerank.freshness_weight must be non-negative")
        if _finite(self.xquad_redundancy_scale, "rerank.xquad_redundancy_scale") < 0.0:
            raise ValueError("rerank.xquad_redundancy_scale must be non-negative")
        for position in self.sponsored_positions:
            if isinstance(position, bool) or not isinstance(position, (int, np.integer)):
                raise ValueError("rerank.sponsored_positions must be non-negative integers")
            if int(position) < 0:
                raise ValueError("rerank.sponsored_positions must be non-negative integers")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "diversity_mode": self.diversity_mode,
            "diversity_lambda": self.diversity_lambda,
            "novelty_weight": self.novelty_weight,
            "freshness_weight": self.freshness_weight,
            "suppress_repeated": self.suppress_repeated,
            "repetition_policy": self.repetition_policy,
            "repetition_window_s": self.repetition_window_s,
            "repetition_decay_half_life_s": self.repetition_decay_half_life_s,
            "repetition_penalty": self.repetition_penalty,
            "separate_sponsored": self.separate_sponsored,
            "sponsored_positions": list(self.sponsored_positions),
            "xquad_redundancy_scale": self.xquad_redundancy_scale,
        }


@dataclass(frozen=True)
class CandidateSourceConfig:
    """One candidate generator with quota, weight and optional parameters."""

    source: str
    quota: int = 50
    weight: float = 1.0
    params: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the source name, quota, weight and parameters."""
        if self.source not in CANDIDATE_SOURCES:
            raise ValueError(f"unknown candidate source {self.source!r}")
        if isinstance(self.quota, bool) or not isinstance(self.quota, (int, np.integer)):
            raise ValueError("candidate source quota must be a non-negative integer")
        if int(self.quota) < 0 or int(self.quota) > MAX_TOP_K_RETRIEVE:
            raise ValueError(f"candidate source quota must be in [0, {MAX_TOP_K_RETRIEVE}]")
        if _finite(self.weight, f"source.{self.source}.weight") < 0.0:
            raise ValueError("candidate source weight must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "source": self.source,
            "quota": int(self.quota),
            "weight": float(self.weight),
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class RecommendationExperienceConfig:
    """Complete customer-configurable recommendation strategy."""

    experience_id: str = ""
    name: str = "Homepage personalization"
    template_id: str = "homepage_personalization"
    objective: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    hard_constraints: HardConstraints = field(default_factory=HardConstraints)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    candidate_sources: tuple[CandidateSourceConfig, ...] = ()
    k: int = 10
    top_k_retrieve: int = 100
    personalization_mode: Literal[
        "global", "user", "session", "contextual", "item_to_item", "similar_user", "hybrid"
    ] = "hybrid"
    exploration_policy: str = "greedy"
    fallback_to_popularity: bool = True

    def validate(self) -> None:
        """Validate the full configuration before use."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("experience name must be non-empty")
        if not isinstance(self.experience_id, str):
            raise ValueError("experience_id must be a string")
        if isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)):
            raise ValueError(f"k must be an integer in [1, {MAX_K}]")
        if int(self.k) < 1 or int(self.k) > MAX_K:
            raise ValueError(f"k must be an integer in [1, {MAX_K}]")
        if (
            isinstance(self.top_k_retrieve, bool)
            or not isinstance(self.top_k_retrieve, (int, np.integer))
            or int(self.top_k_retrieve) < int(self.k)
            or int(self.top_k_retrieve) > MAX_TOP_K_RETRIEVE
        ):
            raise ValueError(f"top_k_retrieve must be an integer in [k, {MAX_TOP_K_RETRIEVE}]")
        if self.personalization_mode not in {
            "global",
            "user",
            "session",
            "contextual",
            "item_to_item",
            "similar_user",
            "hybrid",
        }:
            raise ValueError("unknown personalization_mode")
        if not isinstance(self.exploration_policy, str) or not self.exploration_policy:
            raise ValueError("exploration_policy must be a non-empty string")
        self.objective.normalized()
        self.hard_constraints.validate()
        self.rerank.validate()
        seen: set[str] = set()
        for source in self.candidate_sources:
            if not isinstance(source, CandidateSourceConfig):
                raise ValueError("candidate_sources must contain CandidateSourceConfig entries")
            source.validate()
            if source.source in seen:
                raise ValueError(f"duplicate candidate source {source.source!r}")
            seen.add(source.source)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "experience_id": self.experience_id,
            "name": self.name,
            "template_id": self.template_id,
            "objective": self.objective.to_dict(),
            "hard_constraints": self.hard_constraints.to_dict(),
            "rerank": self.rerank.to_dict(),
            "candidate_sources": [source.to_dict() for source in self.candidate_sources],
            "k": int(self.k),
            "top_k_retrieve": int(self.top_k_retrieve),
            "personalization_mode": self.personalization_mode,
            "exploration_policy": self.exploration_policy,
            "fallback_to_popularity": self.fallback_to_popularity,
        }


@dataclass(frozen=True)
class RecommendationTemplate:
    """Reusable domain template with progressive-disclosure metadata."""

    template_id: str
    name: str
    description: str
    use_case: str
    objective: ObjectiveWeights
    k: int
    top_k_retrieve: int
    candidate_sources: tuple[CandidateSourceConfig, ...]
    rerank: RerankConfig
    hard_constraints: HardConstraints
    personalization_mode: Literal[
        "global", "user", "session", "contextual", "item_to_item", "similar_user", "hybrid"
    ]
    explanation: str
    advanced_settings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly template description."""
        return {
            "template_id": self.template_id,
            "name": self.name,
            "description": self.description,
            "use_case": self.use_case,
            "objective": self.objective.to_dict(),
            "k": self.k,
            "top_k_retrieve": self.top_k_retrieve,
            "candidate_sources": [source.to_dict() for source in self.candidate_sources],
            "rerank": self.rerank.to_dict(),
            "hard_constraints": self.hard_constraints.to_dict(),
            "personalization_mode": self.personalization_mode,
            "explanation": self.explanation,
            "advanced_settings": list(self.advanced_settings),
        }


def _sources(
    *entries: tuple[str, int, dict[str, Any]] | tuple[str, int],
) -> tuple[CandidateSourceConfig, ...]:
    """Build validated candidate source entries from compact tuples."""
    out: list[CandidateSourceConfig] = []
    for entry in entries:
        source, quota = entry[0], entry[1]
        params = entry[2] if len(entry) > 2 else {}
        out.append(CandidateSourceConfig(source=source, quota=quota, params=params))
    return tuple(out)


def _build_templates() -> tuple[RecommendationTemplate, ...]:
    """Return the built-in recommendation experience templates."""
    return (
        RecommendationTemplate(
            template_id="homepage_personalization",
            name="Homepage personalization",
            description="Personalize the home surface with hybrid retrieval and diversity.",
            use_case="Homepage / storefront",
            objective=ObjectiveWeights(collaborative=0.20),
            k=12,
            top_k_retrieve=100,
            candidate_sources=_sources(
                ("two_tower", 60),
                ("item_item", 80, {"seed_window": 20}),
                ("popularity", 60, {"time_aware": True}),
                ("cold_start", 20),
            ),
            rerank=RerankConfig(diversity_lambda=0.15, repetition_policy="suppress_consumed"),
            hard_constraints=HardConstraints(),
            personalization_mode="hybrid",
            explanation=(
                "Combines personalized two-tower retrieval, collaborative item affinity and "
                "popularity fallback, suppresses already consumed items, then applies MMR diversity."
            ),
            advanced_settings=("objective_weights", "candidate_quotas", "rerank", "constraints"),
        ),
        RecommendationTemplate(
            template_id="related_products",
            name="Related products",
            description="Show products related to the item the customer is viewing.",
            use_case="Product detail page",
            objective=ObjectiveWeights(
                relevance=0.40,
                conversion=0.20,
                quality=0.10,
                freshness=0.05,
                diversity=0.05,
                uplift=0.10,
                ctr=0.10,
            ),
            k=8,
            top_k_retrieve=80,
            candidate_sources=_sources(("content", 60), ("item_item", 60), ("two_tower", 20)),
            rerank=RerankConfig(diversity_lambda=0.10),
            hard_constraints=HardConstraints(),
            personalization_mode="item_to_item",
            explanation="Uses content similarity and co-occurrence from the seed item, with a light user-affinity tie-break.",
            advanced_settings=("seed_item", "rerank", "constraints"),
        ),
        RecommendationTemplate(
            template_id="frequently_bought_together",
            name="Frequently bought together",
            description="Recommend complementary items from observed purchase and interaction sequences.",
            use_case="Cart / checkout",
            objective=ObjectiveWeights(
                relevance=0.25,
                conversion=0.25,
                purchase=0.20,
                revenue=0.15,
                quality=0.05,
                freshness=0.0,
                diversity=0.0,
                uplift=0.10,
                ctr=0.0,
            ),
            k=6,
            top_k_retrieve=80,
            candidate_sources=_sources(("item_item", 80), ("content", 20), ("popularity", 10)),
            rerank=RerankConfig(diversity_lambda=0.05),
            hard_constraints=HardConstraints(max_per_category=2),
            personalization_mode="item_to_item",
            explanation="Ranks co-occurring items from interaction sequences and keeps category variety capped.",
            advanced_settings=("seed_item", "cooccurrence_window", "constraints"),
        ),
        RecommendationTemplate(
            template_id="similar_items",
            name="Similar items",
            description="Find alternatives that are semantically and categorically close to a seed item.",
            use_case="Similar items carousel",
            objective=ObjectiveWeights(
                relevance=0.55,
                quality=0.15,
                freshness=0.05,
                popularity=0.05,
                diversity=0.10,
                uplift=0.10,
            ),
            k=10,
            top_k_retrieve=100,
            candidate_sources=_sources(("content", 80), ("item_item", 30)),
            rerank=RerankConfig(diversity_lambda=0.12),
            hard_constraints=HardConstraints(),
            personalization_mode="item_to_item",
            explanation="Uses embedding cosine and category/tag overlap against the seed item.",
            advanced_settings=("seed_item", "diversity_lambda"),
        ),
        RecommendationTemplate(
            template_id="personalized_feed",
            name="Personalized feed",
            description="Longer personalized feed mixing user, session and collaborative candidates.",
            use_case="Feed / discovery",
            objective=ObjectiveWeights(
                relevance=0.25,
                ctr=0.15,
                engagement=0.15,
                retention=0.05,
                freshness=0.10,
                quality=0.05,
                uplift=0.10,
                diversity=0.15,
                conversion=0.0,
                purchase=0.0,
                revenue=0.0,
                satisfaction=0.0,
                popularity=0.0,
            ),
            k=20,
            top_k_retrieve=150,
            candidate_sources=_sources(
                ("two_tower", 80),
                ("item_item", 60),
                ("session", 40),
                ("popularity", 30),
                ("cold_start", 20),
            ),
            rerank=RerankConfig(diversity_lambda=0.20, novelty_weight=0.05),
            hard_constraints=HardConstraints(),
            personalization_mode="hybrid",
            explanation="Balances long-term interests, current session intent, freshness and discovery.",
            advanced_settings=("objective_weights", "session_weight", "rerank"),
        ),
        RecommendationTemplate(
            template_id="search_ranking",
            name="Search ranking",
            description="Rerank search candidates with user context and relevance.",
            use_case="Search results",
            objective=ObjectiveWeights(
                relevance=0.50, ctr=0.15, conversion=0.10, quality=0.10, freshness=0.05, uplift=0.10
            ),
            k=10,
            top_k_retrieve=100,
            candidate_sources=_sources(("two_tower", 80), ("content", 50), ("popularity", 20)),
            rerank=RerankConfig(diversity_lambda=0.05, suppress_repeated=False),
            hard_constraints=HardConstraints(),
            personalization_mode="contextual",
            explanation="Prioritizes query and context relevance while preserving a light quality prior.",
            advanced_settings=("context_features", "candidate_quotas"),
        ),
        RecommendationTemplate(
            template_id="trending_now",
            name="Trending now",
            description="Surface rising items from recent event activity and popularity.",
            use_case="Trending module / anonymous home",
            objective=ObjectiveWeights(
                relevance=0.10,
                ctr=0.20,
                engagement=0.20,
                freshness=0.25,
                popularity=0.20,
                quality=0.05,
            ),
            k=10,
            top_k_retrieve=80,
            candidate_sources=_sources(("trending", 80), ("popularity", 40), ("cold_start", 20)),
            rerank=RerankConfig(diversity_lambda=0.10, suppress_repeated=False),
            hard_constraints=HardConstraints(),
            personalization_mode="global",
            explanation="Ranks by recent event velocity plus popularity; works for anonymous visitors.",
            advanced_settings=("trend_window_s", "rerank"),
        ),
        RecommendationTemplate(
            template_id="next_best_action",
            name="Next best action",
            description="Suggest the next action or offer with a compact, focused slate.",
            use_case="CRM / lifecycle messaging",
            objective=ObjectiveWeights(
                relevance=0.25,
                conversion=0.25,
                uplift=0.20,
                revenue=0.10,
                quality=0.05,
                freshness=0.05,
                diversity=0.10,
            ),
            k=5,
            top_k_retrieve=60,
            candidate_sources=_sources(("two_tower", 40), ("item_item", 30), ("content", 20)),
            rerank=RerankConfig(diversity_lambda=0.10),
            hard_constraints=HardConstraints(max_per_category=1),
            personalization_mode="user",
            explanation="Focuses on predicted conversion and uplift with one item per category.",
            advanced_settings=("objective_weights", "constraints"),
        ),
        RecommendationTemplate(
            template_id="content_recommendations",
            name="Content recommendations",
            description="Recommend articles, videos or other content based on session and affinity.",
            use_case="Media / content platform",
            objective=ObjectiveWeights(
                relevance=0.30,
                engagement=0.20,
                ctr=0.15,
                freshness=0.15,
                quality=0.05,
                diversity=0.10,
                retention=0.05,
            ),
            k=10,
            top_k_retrieve=100,
            candidate_sources=_sources(
                ("content", 70), ("two_tower", 50), ("session", 30), ("popularity", 20)
            ),
            rerank=RerankConfig(diversity_lambda=0.15, novelty_weight=0.05, freshness_weight=0.05),
            hard_constraints=HardConstraints(),
            personalization_mode="hybrid",
            explanation="Blends content affinity, session transitions and freshness for content feeds.",
            advanced_settings=("session_weight", "freshness_weight", "rerank"),
        ),
        RecommendationTemplate(
            template_id="cross_sell_upsell",
            name="Cross-sell / upsell",
            description="Recommend higher-value complementary products with category balance.",
            use_case="Offer placement / account page",
            objective=ObjectiveWeights(
                relevance=0.20,
                conversion=0.20,
                revenue=0.20,
                purchase=0.15,
                uplift=0.10,
                quality=0.05,
                diversity=0.10,
            ),
            k=6,
            top_k_retrieve=80,
            candidate_sources=_sources(("item_item", 60), ("content", 40), ("two_tower", 20)),
            rerank=RerankConfig(diversity_lambda=0.15),
            hard_constraints=HardConstraints(max_per_category=2),
            personalization_mode="item_to_item",
            explanation="Emphasizes revenue and conversion signals while avoiding a repeated category.",
            advanced_settings=("objective_weights", "constraints"),
        ),
        RecommendationTemplate(
            template_id="sponsored_ranking",
            name="Sponsored ranking",
            description="Mix sponsored and organic results with an explicit cap and slot separation.",
            use_case="Marketplace / sponsored slots",
            objective=ObjectiveWeights(
                relevance=0.30,
                ctr=0.20,
                conversion=0.15,
                revenue=0.15,
                quality=0.05,
                freshness=0.05,
                diversity=0.10,
            ),
            k=10,
            top_k_retrieve=100,
            candidate_sources=_sources(("two_tower", 60), ("popularity", 40), ("item_item", 30)),
            rerank=RerankConfig(
                diversity_lambda=0.10, separate_sponsored=True, sponsored_positions=(1, 4)
            ),
            hard_constraints=HardConstraints(max_sponsored=2),
            personalization_mode="hybrid",
            explanation="Hard-caps sponsored items at two and allows them only in designated slots.",
            advanced_settings=("max_sponsored", "sponsored_positions", "objective_weights"),
        ),
        RecommendationTemplate(
            template_id="notifications",
            name="Personalized notifications",
            description="Small, high-relevance slate for email, push or in-app notifications.",
            use_case="Messaging / lifecycle",
            objective=ObjectiveWeights(
                relevance=0.35,
                conversion=0.20,
                uplift=0.15,
                ctr=0.10,
                freshness=0.10,
                quality=0.05,
                diversity=0.05,
            ),
            k=3,
            top_k_retrieve=40,
            candidate_sources=_sources(
                ("two_tower", 30), ("trending", 20), ("popularity", 20), ("cold_start", 10)
            ),
            rerank=RerankConfig(diversity_lambda=0.05),
            hard_constraints=HardConstraints(max_per_category=1),
            personalization_mode="user",
            explanation="Produces a small deduplicated slate and falls back to trending for new users.",
            advanced_settings=("k", "trend_window_s", "constraints"),
        ),
    )


_TEMPLATES: tuple[RecommendationTemplate, ...] = _build_templates()
_TEMPLATE_BY_ID: dict[str, RecommendationTemplate] = {t.template_id: t for t in _TEMPLATES}


def list_templates() -> list[dict[str, Any]]:
    """Return all built-in templates as JSON-friendly dictionaries."""
    return [template.to_dict() for template in _TEMPLATES]


def get_template(template_id: str) -> RecommendationTemplate:
    """Return one template or raise a clear ValueError."""
    if template_id not in _TEMPLATE_BY_ID:
        raise ValueError(f"unknown recommendation template {template_id!r}")
    return _TEMPLATE_BY_ID[template_id]


def build_experience_config(
    template_id: str = "homepage_personalization",
    *,
    name: str | None = None,
    experience_id: str = "",
    k: int | None = None,
    top_k_retrieve: int | None = None,
    objective: ObjectiveWeights | None = None,
    hard_constraints: HardConstraints | None = None,
    rerank: RerankConfig | None = None,
    candidate_sources: Sequence[CandidateSourceConfig] | None = None,
    personalization_mode: str | None = None,
    exploration_policy: str = "greedy",
    fallback_to_popularity: bool = True,
) -> RecommendationExperienceConfig:
    """Build and validate an experience config from a template plus overrides."""
    template = get_template(template_id)
    mode = template.personalization_mode if personalization_mode is None else personalization_mode
    config = RecommendationExperienceConfig(
        experience_id=experience_id,
        name=template.name if name is None else name,
        template_id=template.template_id,
        objective=template.objective if objective is None else objective,
        hard_constraints=template.hard_constraints
        if hard_constraints is None
        else hard_constraints,
        rerank=template.rerank if rerank is None else rerank,
        candidate_sources=template.candidate_sources
        if candidate_sources is None
        else tuple(candidate_sources),
        k=template.k if k is None else k,
        top_k_retrieve=template.top_k_retrieve if top_k_retrieve is None else top_k_retrieve,
        personalization_mode=mode,  # type: ignore[arg-type]
        exploration_policy=exploration_policy,
        fallback_to_popularity=fallback_to_popularity,
    )
    config.validate()
    return config


@dataclass
class CatalogItem:
    """Normalized item representation used by candidate generation and scoring."""

    item_id: int
    embedding: np.ndarray | None = None
    categories: tuple[str, ...] = ()
    seller: str | None = None
    price: float | None = None
    available: bool = True
    eligible: bool = True
    popularity: float = 0.0
    quality: float = 0.5
    freshness: float = 0.5
    created_at: float | None = None
    sponsored: bool = False
    tags: tuple[str, ...] = ()
    ctr_score: float | None = None
    conversion_score: float | None = None
    purchase_score: float | None = None
    revenue_score: float | None = None
    engagement_score: float | None = None
    retention_score: float | None = None
    satisfaction_score: float | None = None
    uplift_score: float | None = None
    custom_scores: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _optional_score(data: Mapping[str, Any], metadata: Mapping[str, Any], key: str) -> float | None:
    """Read an optional score from top-level data or metadata."""
    value = data.get(key)
    if value is None:
        value = metadata.get(key)
    if value is None:
        return None
    return _bounded_unit(value, key)


def catalog_item_from_mapping(data: Mapping[str, Any]) -> CatalogItem:
    """Coerce a catalog mapping into a validated CatalogItem."""
    if not isinstance(data, Mapping):
        raise ValueError("catalog item must be a mapping")
    raw_id = data.get("item_id")
    if isinstance(raw_id, bool) or not isinstance(raw_id, (int, np.integer)) or int(raw_id) < 0:
        raise ValueError("catalog item_id must be a non-negative integer")
    item_id = int(raw_id)
    metadata_raw = data.get("metadata")
    if metadata_raw is None:
        metadata_raw = {}
    if not isinstance(metadata_raw, Mapping):
        raise ValueError("catalog metadata must be a mapping")
    metadata = dict(metadata_raw)
    embedding_raw = data.get("embedding")
    embedding: np.ndarray | None = None
    if embedding_raw is not None:
        try:
            embedding = np.asarray(embedding_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("catalog embedding must be a numeric 1-D vector") from exc
        if embedding.ndim != 1 or embedding.size == 0 or not np.all(np.isfinite(embedding)):
            raise ValueError("catalog embedding must be a non-empty finite 1-D vector")
    categories_raw: Any = data.get("categories")
    if categories_raw is None:
        categories_raw = data.get("category")
    if categories_raw is None:
        categories_raw = metadata.get("categories")
        if categories_raw is None:
            categories_raw = metadata.get("category")
    categories = _string_tuple(categories_raw, "catalog categories")
    seller_raw = data.get("seller", metadata.get("seller"))
    if seller_raw is not None and not isinstance(seller_raw, str):
        raise ValueError("catalog seller must be a string or null")
    seller = seller_raw.strip() if isinstance(seller_raw, str) and seller_raw.strip() else None
    price_raw = data.get("price", metadata.get("price"))
    price = None if price_raw is None else _finite(price_raw, "catalog price")
    if price is not None and price < 0.0:
        raise ValueError("catalog price must be non-negative")
    available_raw = data.get("available", metadata.get("available", metadata.get("in_stock", True)))
    eligible_raw = data.get("eligible", metadata.get("eligible", True))
    if not isinstance(available_raw, bool) or not isinstance(eligible_raw, bool):
        raise ValueError("catalog available/eligible flags must be booleans")
    popularity = _finite(
        data.get("popularity", metadata.get("popularity", 0.0)), "catalog popularity"
    )
    if popularity < 0.0:
        raise ValueError("catalog popularity must be non-negative")
    quality = _bounded_unit(data.get("quality", metadata.get("quality", 0.5)), "catalog quality")
    freshness = _bounded_unit(
        data.get("freshness", metadata.get("freshness", 0.5)), "catalog freshness"
    )
    created_raw = data.get("created_at", metadata.get("created_at"))
    created_at = None if created_raw is None else _finite(created_raw, "catalog created_at")
    sponsored_raw = data.get("sponsored", metadata.get("sponsored", False))
    if not isinstance(sponsored_raw, bool):
        raise ValueError("catalog sponsored flag must be a boolean")
    tags_raw = data.get("tags")
    if tags_raw is None:
        tags_raw = metadata.get("tags")
    tags = _string_tuple(tags_raw, "catalog tags")
    custom_raw = data.get("custom_scores")
    if custom_raw is None:
        custom_raw = {}
    if not isinstance(custom_raw, Mapping):
        raise ValueError("catalog custom_scores must be a mapping")
    custom_scores: dict[str, float] = {}
    for key, value in custom_raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("catalog custom score names must be non-empty strings")
        custom_scores[key.strip()] = _bounded_unit(value, f"catalog custom score {key}")
    return CatalogItem(
        item_id=item_id,
        embedding=embedding,
        categories=categories,
        seller=seller,
        price=price,
        available=available_raw,
        eligible=eligible_raw,
        popularity=popularity,
        quality=quality,
        freshness=freshness,
        created_at=created_at,
        sponsored=sponsored_raw,
        tags=tags,
        ctr_score=_optional_score(data, metadata, "ctr_score"),
        conversion_score=_optional_score(data, metadata, "conversion_score"),
        purchase_score=_optional_score(data, metadata, "purchase_score"),
        revenue_score=_optional_score(data, metadata, "revenue_score"),
        engagement_score=_optional_score(data, metadata, "engagement_score"),
        retention_score=_optional_score(data, metadata, "retention_score"),
        satisfaction_score=_optional_score(data, metadata, "satisfaction_score"),
        uplift_score=_optional_score(data, metadata, "uplift_score"),
        custom_scores=custom_scores,
        metadata=metadata,
    )


@dataclass(frozen=True)
class InteractionEvent:
    """One recommendation feedback or interaction event with event-time semantics."""

    event_id: str
    user_id: str
    item_id: int
    event_type: str
    event_ts: float
    available_at: float | None = None
    session_id: str | None = None
    request_id: str | None = None
    value: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def knowledge_ts(self) -> float:
        """Return the time when this event became available to readers."""
        return self.event_ts if self.available_at is None else self.available_at


def coerce_event(raw: InteractionEvent | Mapping[str, Any]) -> InteractionEvent:
    """Coerce and validate one interaction event."""
    if isinstance(raw, InteractionEvent):
        event = raw
    elif isinstance(raw, Mapping):
        metadata_raw = raw.get("metadata")
        if metadata_raw is None:
            metadata_raw = {}
        if not isinstance(metadata_raw, Mapping):
            raise ValueError("event metadata must be a mapping")
        session_raw = raw.get("session_id")
        request_raw = raw.get("request_id")
        available_raw = raw.get("available_at")
        if available_raw is None:
            available_raw = raw.get("knowledge_ts")
        raw_event_id: Any = raw.get("event_id")
        raw_user_id: Any = raw.get("user_id")
        raw_item_id: Any = raw.get("item_id")
        raw_event_type: Any = raw.get("event_type")
        raw_event_ts: Any = raw.get("event_ts", raw.get("ts"))
        raw_value: Any = raw.get("value", raw.get("reward", 0.0))
        event = InteractionEvent(
            event_id=raw_event_id,
            user_id=raw_user_id,
            item_id=raw_item_id,
            event_type=raw_event_type,
            event_ts=raw_event_ts,
            available_at=available_raw,
            session_id=session_raw,
            request_id=request_raw,
            value=raw_value,
            metadata=dict(metadata_raw),
        )
    else:
        raise ValueError("event must be an InteractionEvent or mapping")
    if not isinstance(event.event_id, str) or not event.event_id.strip():
        raise ValueError("event_id must be a non-empty string")
    if not isinstance(event.user_id, str) or not event.user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    if (
        isinstance(event.item_id, bool)
        or not isinstance(event.item_id, (int, np.integer))
        or int(event.item_id) < 0
    ):
        raise ValueError("event item_id must be a non-negative integer")
    if event.event_type not in EVENT_TYPES:
        raise ValueError(f"unknown event_type {event.event_type!r}")
    event_ts = _finite(event.event_ts, "event_ts")
    available_at = (
        None if event.available_at is None else _finite(event.available_at, "available_at")
    )
    if event.session_id is not None and (
        not isinstance(event.session_id, str) or not event.session_id.strip()
    ):
        raise ValueError("session_id must be a non-empty string or null")
    if event.request_id is not None and (
        not isinstance(event.request_id, str) or not event.request_id.strip()
    ):
        raise ValueError("request_id must be a non-empty string or null")
    value = _finite(event.value, "event value")
    if not isinstance(event.metadata, Mapping):
        raise ValueError("event metadata must be a mapping")
    return InteractionEvent(
        event_id=event.event_id.strip(),
        user_id=event.user_id.strip(),
        item_id=int(event.item_id),
        event_type=event.event_type,
        event_ts=event_ts,
        available_at=available_at,
        session_id=event.session_id.strip() if event.session_id else None,
        request_id=event.request_id.strip() if event.request_id else None,
        value=value,
        metadata=dict(event.metadata),
    )


def _coerce_events(
    events: Sequence[InteractionEvent | Mapping[str, Any]],
) -> list[InteractionEvent]:
    """Validate a bounded event sequence and return normalized events."""
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise ValueError("events must be a sequence")
    if len(events) > MAX_EVENTS:
        raise ValueError(f"events must contain at most {MAX_EVENTS} entries")
    return [coerce_event(event) for event in events]


def _dedupe_sorted(events: Iterable[InteractionEvent]) -> tuple[list[InteractionEvent], int]:
    """Sort by event time/id and drop duplicate event ids (first occurrence wins)."""
    ordered = sorted(events, key=lambda e: (e.event_ts, e.event_id))
    seen: set[str] = set()
    out: list[InteractionEvent] = []
    duplicates = 0
    for event in ordered:
        if event.event_id in seen:
            duplicates += 1
            continue
        seen.add(event.event_id)
        out.append(event)
    return out, duplicates


def _visible_events(
    events: Sequence[InteractionEvent], as_of_ts: float, knowledge_ts: float
) -> tuple[list[InteractionEvent], int]:
    """Return de-duplicated events visible at both the event and knowledge cutoffs."""
    if _finite(as_of_ts, "as_of_ts") < 0.0:
        raise ValueError("as_of_ts must be non-negative")
    if _finite(knowledge_ts, "knowledge_ts") < 0.0:
        raise ValueError("knowledge_ts must be non-negative")
    visible = [
        event
        for event in events
        if event.event_ts <= as_of_ts and event.knowledge_ts <= knowledge_ts
    ]
    return _dedupe_sorted(visible)


@dataclass(frozen=True)
class UserProfile:
    """Point-in-time user/context profile used for personalization."""

    user_id: str
    authenticated: bool
    is_cold_start: bool
    session_id: str | None
    recent_items: tuple[int, ...]
    session_items: tuple[int, ...]
    seen_items: frozenset[int]
    excluded_items: frozenset[int]
    negative_items: frozenset[int]
    category_affinity: Mapping[str, float]
    seller_affinity: Mapping[str, float]
    tag_affinity: Mapping[str, float]
    embedding: np.ndarray | None
    explicit_preferences: tuple[str, ...]
    excluded_categories: tuple[str, ...]
    interaction_count: int
    last_active_ts: float | None


def _context_str_tuple(context: Mapping[str, Any], key: str) -> tuple[str, ...]:
    """Read an optional string list from request context."""
    value = context.get(key)
    if value is None:
        return ()
    return _string_tuple(value, f"context.{key}")


def _context_int_tuple(context: Mapping[str, Any], key: str) -> tuple[int, ...]:
    """Read an optional integer id list from request context."""
    value = context.get(key)
    if value is None:
        return ()
    return _int_tuple(value, f"context.{key}")


def _item_item_seed_window(source: CandidateSourceConfig) -> int:
    """Validate and return an item_item source's seed window."""
    raw_window = source.params.get("seed_window", 5)
    if (
        isinstance(raw_window, bool)
        or not isinstance(raw_window, (int, np.integer))
        or int(raw_window) < 1
        or int(raw_window) > 200
    ):
        raise ValueError("item_item seed_window must be an integer in [1, 200]")
    return int(raw_window)


def _event_weight(event: InteractionEvent) -> float:
    """Return a signed interaction weight for profile affinity scoring."""
    if event.event_type == "click":
        return 1.0
    if event.event_type == "conversion":
        return 2.0
    if event.event_type == "purchase":
        return 3.0
    if event.event_type == "add_to_cart":
        return 1.5
    if event.event_type == "view":
        return 0.5
    if event.event_type == "dwell":
        return max(0.0, min(3.0, event.value / 60.0)) if event.value > 0 else 0.0
    if event.event_type == "skip":
        return -0.5
    if event.event_type == "dismiss":
        return -1.0
    if event.event_type == "not_interested":
        return -1.5
    if event.event_type == "dislike":
        return -2.0
    return 0.0


def build_user_profile(
    events: Sequence[InteractionEvent | Mapping[str, Any]],
    user_id: str,
    as_of_ts: float,
    *,
    knowledge_ts: float | None = None,
    catalog: Mapping[int, CatalogItem] | None = None,
    session_id: str | None = None,
    explicit_preferences: Sequence[str] | None = None,
    anonymous: bool = False,
    context_features: Mapping[str, Any] | None = None,
    half_life_s: float = 14.0 * 86400.0,
    history_limit: int = 20,
) -> UserProfile:
    """Build a point-in-time profile; future or not-yet-available events are ignored."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    uid = user_id.strip()
    if _finite(as_of_ts, "as_of_ts") < 0.0:
        raise ValueError("as_of_ts must be non-negative")
    cutoff_event = as_of_ts
    cutoff_knowledge = as_of_ts if knowledge_ts is None else _finite(knowledge_ts, "knowledge_ts")
    half_life = _finite(half_life_s, "half_life_s")
    if half_life <= 0.0:
        raise ValueError("half_life_s must be positive")
    if (
        isinstance(history_limit, bool)
        or not isinstance(history_limit, (int, np.integer))
        or not 1 <= int(history_limit) <= 500
    ):
        raise ValueError("history_limit must be an integer in [1, 500]")
    if context_features is not None and not isinstance(context_features, Mapping):
        raise ValueError("context_features must be a mapping or null")
    context = dict(context_features or {})
    if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
        raise ValueError("session_id must be a non-empty string or null")
    sid = session_id or context.get("session_id")
    if sid is not None and (not isinstance(sid, str) or not sid.strip()):
        raise ValueError("context.session_id must be a non-empty string or null")
    sid = sid.strip() if isinstance(sid, str) else None
    coerced = _coerce_events(events)
    visible, _ = _visible_events(coerced, cutoff_event, cutoff_knowledge)
    user_events = [event for event in visible if event.user_id == uid]
    if sid is None and user_events:
        latest_with_session = max(
            (event for event in user_events if event.session_id is not None),
            key=lambda event: (event.event_ts, event.event_id),
            default=None,
        )
        if latest_with_session is not None:
            sid = latest_with_session.session_id
    explicit = list(_string_tuple(explicit_preferences, "explicit_preferences"))
    explicit.extend(_context_str_tuple(context, "preferred_categories"))
    explicit.extend(_context_str_tuple(context, "explicit_preferences"))
    preferred = tuple(dict.fromkeys(item.strip() for item in explicit if item.strip()))
    excluded_categories = tuple(
        dict.fromkeys(
            _context_str_tuple(context, "excluded_categories")
            + _context_str_tuple(context, "blocked_categories")
        )
    )
    exclusions = set(_context_int_tuple(context, "exclude_item_ids"))
    exclusions.update(_context_int_tuple(context, "excluded_item_ids"))
    category_scores: dict[str, float] = defaultdict(float)
    seller_scores: dict[str, float] = defaultdict(float)
    tag_scores: dict[str, float] = defaultdict(float)
    negative_items: set[int] = set()
    seen_items: set[int] = set()
    positive_entries: list[tuple[float, str, int]] = []
    embedding_sum: np.ndarray | None = None
    positive_weight_sum = 0.0
    interaction_count = 0
    last_active: float | None = None
    session_entries: list[tuple[float, str, int]] = []
    for event in user_events:
        item = catalog.get(event.item_id) if catalog is not None else None
        seen_items.add(event.item_id)
        if last_active is None or event.event_ts > last_active:
            last_active = event.event_ts
        weight = _event_weight(event)
        if weight == 0.0:
            if event.event_type in {"impression", "dwell"}:
                interaction_count += 1
            continue
        lag = max(0.0, cutoff_event - event.event_ts)
        recency = math.exp(-math.log(2.0) * lag / half_life)
        signed = weight * recency
        interaction_count += 1
        if weight < 0.0:
            negative_items.add(event.item_id)
        else:
            positive_entries.append((signed, event.event_id, event.item_id))
        if item is not None:
            for category in item.categories:
                category_scores[category] += signed
            if item.seller:
                seller_scores[item.seller] += signed
            for tag in item.tags:
                tag_scores[tag] += signed
            if weight > 0.0 and item.embedding is not None:
                emb = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
                norm = float(np.linalg.norm(emb))
                if norm > 1e-12:
                    if embedding_sum is None:
                        embedding_sum = np.zeros_like(emb)
                    embedding_sum += signed * (emb / norm)
                    positive_weight_sum += signed
        if sid is not None and event.session_id == sid:
            session_entries.append((event.event_ts, event.event_id, event.item_id))
    for category in preferred:
        category_scores[category] += 1.0
    # Explicit negative feedback excludes an item unless it was later positively re-engaged.
    latest_positive: dict[int, float] = {}
    latest_negative: dict[int, float] = {}
    for event in user_events:
        if event.event_type in POSITIVE_EVENT_TYPES:
            latest_positive[event.item_id] = max(
                latest_positive.get(event.item_id, -1.0), event.event_ts
            )
        elif event.event_type in NEGATIVE_EVENT_TYPES:
            latest_negative[event.item_id] = max(
                latest_negative.get(event.item_id, -1.0), event.event_ts
            )
    resolved_negative: set[int] = set()
    for item_id, ts in latest_negative.items():
        if ts >= latest_positive.get(item_id, -1.0):
            resolved_negative.add(item_id)
            exclusions.add(item_id)
    negative_items = resolved_negative
    positive_entries.sort(key=lambda row: (-row[0], row[2]))
    recent_items: list[int] = []
    for _, _, item_id in positive_entries:
        if item_id not in recent_items:
            recent_items.append(item_id)
        if len(recent_items) >= int(history_limit):
            break
    session_entries.sort(key=lambda row: (row[0], row[1]))
    session_items: list[int] = []
    for _, _, item_id in reversed(session_entries):
        if item_id not in session_items:
            session_items.append(item_id)
        if len(session_items) >= int(history_limit):
            break
    embedding: np.ndarray | None = None
    if embedding_sum is not None and positive_weight_sum > 0.0:
        candidate = embedding_sum / positive_weight_sum
        norm = float(np.linalg.norm(candidate))
        if norm > 1e-12:
            embedding = candidate / norm
    if embedding is None and context.get("user_embedding") is not None:
        raw_emb = np.asarray(context["user_embedding"], dtype=np.float64).reshape(-1)
        if raw_emb.size > 0 and np.all(np.isfinite(raw_emb)):
            norm = float(np.linalg.norm(raw_emb))
            if norm > 1e-12:
                embedding = raw_emb / norm
    authenticated = (not anonymous) and not uid.lower().startswith("anon")
    is_cold_start = not positive_entries and embedding is None and not session_items
    return UserProfile(
        user_id=uid,
        authenticated=authenticated,
        is_cold_start=is_cold_start,
        session_id=sid,
        recent_items=tuple(recent_items),
        session_items=tuple(session_items),
        seen_items=frozenset(seen_items),
        excluded_items=frozenset(exclusions),
        negative_items=frozenset(negative_items),
        category_affinity=dict(category_scores),
        seller_affinity=dict(seller_scores),
        tag_affinity=dict(tag_scores),
        embedding=embedding,
        explicit_preferences=preferred,
        excluded_categories=excluded_categories,
        interaction_count=interaction_count,
        last_active_ts=last_active,
    )


class CandidateIndex(Protocol):
    """Pluggable ANN/exact candidate index contract for two-tower retrieval."""

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        eligible_item_ids: Sequence[int] | None = None,
    ) -> Sequence[tuple[int, float]]:
        """Return up to k (item_id, similarity) pairs ordered by descending score."""
        ...


class ExactNumpyIndex:
    """Exact cosine candidate index backed by a normalized NumPy matrix."""

    def __init__(self, item_ids: Sequence[int], normalized_embeddings: np.ndarray) -> None:
        ids = _int_tuple(item_ids, "index item_ids")
        matrix = np.asarray(normalized_embeddings, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids):
            raise ValueError("normalized_embeddings must match item_ids")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("normalized_embeddings must be finite")
        if len(set(ids)) != len(ids):
            raise ValueError("index item_ids must be unique")
        self.item_ids = list(ids)
        self._matrix = matrix
        self._index = {item_id: pos for pos, item_id in enumerate(ids)}

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        eligible_item_ids: Sequence[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Brute-force cosine search over eligible ids; deterministic tie-break by item id."""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
            return []
        if self._matrix.shape[0] == 0 or self._matrix.shape[1] == 0:
            return []
        query = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
        if query.shape[0] != self._matrix.shape[1] or not np.all(np.isfinite(query)):
            raise ValueError("query embedding must be finite and match index dimension")
        norm = float(np.linalg.norm(query))
        if norm <= 1e-12:
            return []
        query = query / norm
        if eligible_item_ids is None:
            positions = list(range(len(self.item_ids)))
        else:
            positions = [
                self._index[item_id]
                for item_id in dict.fromkeys(eligible_item_ids)
                if item_id in self._index
            ]
        if not positions:
            return []
        scores = self._matrix[positions] @ query
        rows = [
            (self.item_ids[pos], float(score))
            for pos, score in zip(positions, scores, strict=False)
        ]
        rows.sort(key=lambda row: (-row[1], row[0]))
        return rows[: int(k)]


def _metric_k(k: int) -> int:
    """Validate a positive metric cutoff."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError("k must be a positive integer")
    return int(k)


def _relevance_vector(relevances: Sequence[float] | np.ndarray) -> np.ndarray:
    """Coerce graded relevances to a finite non-negative vector."""
    try:
        values = np.asarray(relevances, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("relevances must be a numeric sequence") from exc
    if values.size and not np.all(np.isfinite(values)):
        raise ValueError("relevances must be finite")
    if values.size and np.any(values < 0.0):
        raise ValueError("relevances must be non-negative")
    return values


def ndcg_at_k(relevances: Sequence[float] | np.ndarray, k: int = 10) -> float:
    """Return NDCG@k using discount log2(rank + 1) over graded non-negative relevances."""
    cutoff = _metric_k(k)
    values = _relevance_vector(relevances)
    if values.size == 0:
        return 0.0
    top = values[:cutoff]
    ideal = np.sort(values)[::-1][: len(top)]
    discounts = np.log2(np.arange(2, len(top) + 2, dtype=np.float64))
    idcg = float(np.sum(ideal / discounts))
    if idcg <= 1e-12:
        return 0.0
    dcg = float(np.sum(top / discounts))
    return float(dcg / idcg)


def ndcg_at_k_from_truth(
    slate_relevances: Sequence[float] | np.ndarray,
    all_relevances: Sequence[float] | np.ndarray,
    k: int = 10,
) -> float:
    """Return NDCG@k using the ideal ordering of all ground-truth relevances.

    ``ndcg_at_k`` computes IDCG from the relevance values supplied to it. Passing only
    the returned slate makes IDCG too small when relevant items were missed, which
    inflates NDCG. Evaluation must pass the full ground-truth relevance collection so
    IDCG@k reflects all held-out relevant items (standard NDCG@k). The DCG uses the
    returned slate positions; missing positions are zero.
    """
    cutoff = _metric_k(k)
    slate = _relevance_vector(slate_relevances)[:cutoff]
    truth = _relevance_vector(all_relevances)
    if slate.size == 0 or truth.size == 0:
        return 0.0
    ideal = np.sort(truth)[::-1][:cutoff]
    discounts = np.log2(np.arange(2, cutoff + 2, dtype=np.float64))
    dcg = float(np.sum(slate / discounts[: len(slate)]))
    idcg = float(np.sum(ideal / discounts[: len(ideal)]))
    if idcg <= 1e-12:
        return 0.0
    return float(dcg / idcg)


def mrr_at_k(relevances: Sequence[float] | np.ndarray, k: int = 10) -> float:
    """Return reciprocal rank of the first relevant item (relevance > 0) within k."""
    cutoff = _metric_k(k)
    values = _relevance_vector(relevances)[:cutoff]
    for rank, value in enumerate(values, start=1):
        if value > 0.0:
            return float(1.0 / rank)
    return 0.0


def precision_at_k(relevances: Sequence[float] | np.ndarray, k: int = 10) -> float:
    """Return relevant items in the top k divided by k."""
    cutoff = _metric_k(k)
    values = _relevance_vector(relevances)[:cutoff]
    return float(np.sum(values > 0.0) / cutoff)


def recall_at_k(relevances: Sequence[float] | np.ndarray, k: int = 10) -> float:
    """Return relevant items in the top k divided by all relevant items supplied."""
    cutoff = _metric_k(k)
    values = _relevance_vector(relevances)
    total = int(np.sum(values > 0.0))
    if total == 0:
        return 0.0
    return float(np.sum(values[:cutoff] > 0.0) / total)


def average_precision_at_k(
    relevances: Sequence[float] | np.ndarray,
    k: int = 10,
    *,
    total_relevant: int | None = None,
) -> float:
    """Return AP@k; denominator is min(total relevant in ground truth, k)."""
    cutoff = _metric_k(k)
    values = _relevance_vector(relevances)
    if total_relevant is None:
        total_rel = int(np.sum(values > 0.0))
    else:
        if isinstance(total_relevant, bool) or not isinstance(total_relevant, (int, np.integer)):
            raise ValueError("total_relevant must be a non-negative integer or null")
        total_rel = int(total_relevant)
        if total_rel < 0:
            raise ValueError("total_relevant must be a non-negative integer or null")
    denominator = min(total_rel, cutoff)
    if denominator <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, value in enumerate(values[:cutoff], start=1):
        if value > 0.0:
            hits += 1
            precision_sum += hits / rank
    return float(precision_sum / denominator)


def auc_score(labels: Sequence[int | float], scores: Sequence[float]) -> float | None:
    """Return rank-based ROC AUC with average ranks for ties; None if one class is absent."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same length")
    if y.size == 0:
        return None
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(s)):
        raise ValueError("labels and scores must be finite")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("labels must be binary 0/1")
    positives = int(np.sum(y == 1.0))
    negatives = int(np.sum(y == 0.0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(s, kind="stable")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        average_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = average_rank
        i = j
    positive_rank_sum = float(np.sum(ranks[y == 1.0]))
    statistic = positive_rank_sum - positives * (positives + 1) / 2.0
    return float(statistic / (positives * negatives))


def log_loss(labels: Sequence[int | float], probs: Sequence[float]) -> float | None:
    """Return mean binary log loss (natural log); None for empty input."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("labels and probs must have the same length")
    if y.size == 0:
        return None
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("labels and probs must be finite")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("labels must be binary 0/1")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must be in [0, 1]")
    clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))


def brier_score(labels: Sequence[int | float], probs: Sequence[float]) -> float | None:
    """Return mean squared error between binary labels and probabilities; None if empty."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("labels and probs must have the same length")
    if y.size == 0:
        return None
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("labels and probs must be finite")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("labels must be binary 0/1")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must be in [0, 1]")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int | float] | np.ndarray,
    n_bins: int = 10,
) -> float | None:
    """Return equal-width-bin expected calibration error; None for empty input."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError("n_bins must be a positive integer")
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("probs and labels must have the same length")
    if y.size == 0:
        return None
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("probs and labels must be finite")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("labels must be binary 0/1")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must be in [0, 1]")
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    total = len(p)
    error = 0.0
    for idx in range(int(n_bins)):
        if idx == int(n_bins) - 1:
            mask = (p >= bins[idx]) & (p <= bins[idx + 1])
        else:
            mask = (p >= bins[idx]) & (p < bins[idx + 1])
        count = int(np.sum(mask))
        if count:
            error += (count / total) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(error)


def retrieval_recall_at_k(
    retrieved_ids: Sequence[int], relevant_ids: Iterable[int], k: int = 100
) -> float:
    """Return fraction of relevant items found in the first k retrieved ids."""
    cutoff = _metric_k(k)
    relevant = set(int(item) for item in relevant_ids)
    if not relevant:
        return 0.0
    hits = sum(1 for item in list(retrieved_ids)[:cutoff] if item in relevant)
    return float(hits / len(relevant))


def retrieval_precision_at_k(
    retrieved_ids: Sequence[int], relevant_ids: Iterable[int], k: int = 100
) -> float:
    """Return relevant retrieved candidates in the first k divided by k."""
    cutoff = _metric_k(k)
    relevant = set(int(item) for item in relevant_ids)
    hits = sum(1 for item in list(retrieved_ids)[:cutoff] if item in relevant)
    return float(hits / cutoff)


def hit_rate_at_k(retrieved_ids: Sequence[int], relevant_ids: Iterable[int], k: int = 100) -> float:
    """Return 1.0 when at least one relevant item appears in the first k candidates."""
    cutoff = _metric_k(k)
    relevant = set(int(item) for item in relevant_ids)
    return 1.0 if any(item in relevant for item in list(retrieved_ids)[:cutoff]) else 0.0


def candidate_coverage(candidate_lists: Sequence[Sequence[int]], catalog_size: int) -> float:
    """Return unique retrieved items across requests divided by catalog size."""
    if isinstance(catalog_size, bool) or not isinstance(catalog_size, (int, np.integer)):
        raise ValueError("catalog_size must be a non-negative integer")
    if int(catalog_size) < 0:
        raise ValueError("catalog_size must be a non-negative integer")
    if int(catalog_size) == 0:
        return 0.0
    unique: set[int] = set()
    for row in candidate_lists:
        unique.update(int(item) for item in row)
    return float(len(unique) / int(catalog_size))


def intra_list_diversity(item_ids: Sequence[int], catalog: Mapping[int, CatalogItem]) -> float:
    """Return 1 - mean pairwise similarity (cosine if embeddings exist, else feature Jaccard)."""
    ids = [int(item) for item in item_ids]
    if len(ids) < 2:
        return 0.0
    similarities: list[float] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            left = catalog.get(ids[i])
            right = catalog.get(ids[j])
            if left is None or right is None:
                similarities.append(0.0)
                continue
            if left.embedding is not None and right.embedding is not None:
                lvec = np.asarray(left.embedding, dtype=np.float64).reshape(-1)
                rvec = np.asarray(right.embedding, dtype=np.float64).reshape(-1)
                ln = float(np.linalg.norm(lvec))
                rn = float(np.linalg.norm(rvec))
                sim = float(lvec @ rvec / (ln * rn)) if ln > 1e-12 and rn > 1e-12 else 0.0
                similarities.append(max(0.0, min(1.0, sim)))
            else:
                left_set = set(left.categories) | set(left.tags)
                right_set = set(right.categories) | set(right.tags)
                union = left_set | right_set
                if not union:
                    similarities.append(1.0 if left.seller and left.seller == right.seller else 0.0)
                else:
                    similarities.append(len(left_set & right_set) / len(union))
    if not similarities:
        return 0.0
    return float(1.0 - sum(similarities) / len(similarities))


def novelty_score(item_ids: Sequence[int], catalog: Mapping[int, CatalogItem]) -> float:
    """Return mean 1 - normalized popularity (max popularity -> 0, zero popularity -> 1)."""
    ids = [int(item) for item in item_ids if int(item) in catalog]
    if not ids:
        return 0.0
    max_pop = max((float(item.popularity) for item in catalog.values()), default=0.0)
    if max_pop <= 1e-12:
        return 1.0
    return float(np.mean([1.0 - float(catalog[i].popularity) / max_pop for i in ids]))


def popularity_bias(item_ids: Sequence[int], catalog: Mapping[int, CatalogItem]) -> float:
    """Return mean normalized popularity of recommended items in [0, 1]."""
    ids = [int(item) for item in item_ids if int(item) in catalog]
    if not ids:
        return 0.0
    max_pop = max((float(item.popularity) for item in catalog.values()), default=0.0)
    if max_pop <= 1e-12:
        return 0.0
    return float(np.mean([float(catalog[i].popularity) / max_pop for i in ids]))


def serendipity_score(
    item_ids: Sequence[int],
    relevance: Mapping[int, float],
    catalog: Mapping[int, CatalogItem],
) -> float:
    """Return mean over slate slots of min(1, relevance) * novelty; 0 for no hits."""
    ids = [int(item) for item in item_ids if int(item) in catalog]
    if not ids:
        return 0.0
    max_pop = max((float(item.popularity) for item in catalog.values()), default=0.0)
    total = 0.0
    for item_id in ids:
        rel = max(0.0, min(1.0, float(relevance.get(item_id, 0.0))))
        if rel <= 0.0:
            continue
        novelty = 1.0 if max_pop <= 1e-12 else 1.0 - float(catalog[item_id].popularity) / max_pop
        total += rel * novelty
    return float(total / len(ids))


def long_tail_exposure(item_ids: Sequence[int], catalog: Mapping[int, CatalogItem]) -> float:
    """Return fraction of recommended items in the bottom 50% popularity group (ties by id)."""
    ids = [int(item) for item in item_ids if int(item) in catalog]
    if not ids or not catalog:
        return 0.0
    ordered = sorted(catalog.values(), key=lambda item: (float(item.popularity), item.item_id))
    cutoff = max(1, int(math.ceil(len(ordered) * 0.5)))
    tail = {item.item_id for item in ordered[:cutoff]}
    return float(sum(1 for item in ids if item in tail) / len(ids))


def _attribution_bucket(
    by_policy: dict[str, dict[str, float]],
    by_model: dict[str, dict[str, float]],
    by_source: dict[str, dict[str, float]],
    policy: str,
    model: str,
    source: str,
    event: InteractionEvent,
) -> None:
    """Add one attributed outcome event to policy/model/source buckets."""
    for table, key in ((by_policy, policy), (by_model, model), (by_source, source)):
        bucket = table.setdefault(
            key,
            {"clicks": 0.0, "conversions": 0.0, "purchases": 0.0, "revenue": 0.0},
        )
        if event.event_type == "click":
            bucket["clicks"] += 1.0
        elif event.event_type == "conversion":
            bucket["conversions"] += 1.0
            bucket["revenue"] += event.value
        elif event.event_type == "purchase":
            bucket["purchases"] += 1.0
            bucket["revenue"] += event.value


def summarize_feedback(
    events: Sequence[InteractionEvent | Mapping[str, Any]],
    *,
    attribution_window_s: float = 86400.0,
    as_of_ts: float | None = None,
    knowledge_ts: float | None = None,
) -> dict[str, Any]:
    """Summarize recommendation feedback with dedupe, event-time order and attribution windows.

    Impressions define what was recommended/displayed. A click or conversion is
    attributed only when it matches an impression (same ``request_id``, else same
    user and item) at or before the outcome and within ``attribution_window_s``.
    Outcomes outside the window are counted as ``delayed_outcomes``; outcomes with
    no matching impression are counted as ``unattributed_outcomes``.
    """
    window = _finite(attribution_window_s, "attribution_window_s")
    if window < 0.0:
        raise ValueError("attribution_window_s must be non-negative")
    coerced = _coerce_events(events)
    out_of_order = sum(
        1 for idx in range(1, len(coerced)) if coerced[idx].event_ts < coerced[idx - 1].event_ts
    )
    if as_of_ts is not None:
        cutoff = _finite(as_of_ts, "as_of_ts")
        if cutoff < 0.0:
            raise ValueError("as_of_ts must be non-negative")
        coerced = [event for event in coerced if event.event_ts <= cutoff]
    if knowledge_ts is not None:
        cut_knowledge = _finite(knowledge_ts, "knowledge_ts")
        if cut_knowledge < 0.0:
            raise ValueError("knowledge_ts must be non-negative")
        coerced = [event for event in coerced if event.knowledge_ts <= cut_knowledge]
    deduped, duplicates = _dedupe_sorted(coerced)
    impressions_by_request: dict[str, list[tuple[float, str, str, str]]] = defaultdict(list)
    impressions_by_user_item: dict[tuple[str, int], list[tuple[float, str, str, str]]] = (
        defaultdict(list)
    )
    recommended_keys: set[tuple[str, int]] = set()
    displayed_keys: set[tuple[str, int]] = set()
    impression_count = 0

    def _meta_str(event: InteractionEvent, key: str) -> str:
        value = event.metadata.get(key)
        return str(value) if value is not None and str(value).strip() else "unknown"

    for event in deduped:
        if event.event_type != "impression":
            continue
        impression_count += 1
        policy = _meta_str(event, "policy_version_id")
        model = _meta_str(event, "model_version")
        source = _meta_str(event, "source")
        if event.metadata.get("recommended", True) is not False:
            recommended_keys.add((event.request_id or event.event_id, event.item_id))
        if event.metadata.get("displayed", True) is not False:
            displayed_keys.add((event.request_id or event.event_id, event.item_id))
        record = (event.event_ts, policy, model, source)
        if event.request_id:
            impressions_by_request[event.request_id].append(record)
        impressions_by_user_item[(event.user_id, event.item_id)].append(record)
    by_policy: dict[str, dict[str, float]] = {}
    by_model: dict[str, dict[str, float]] = {}
    by_source: dict[str, dict[str, float]] = {}
    raw_counts = Counter(event.event_type for event in deduped)
    raw_revenue = sum(
        event.value for event in deduped if event.event_type in {"purchase", "conversion"}
    )
    attributed_clicks = 0
    attributed_conversions = 0
    attributed_purchases = 0
    attributed_revenue = 0.0
    delayed = 0
    unattributed = 0
    for event in deduped:
        if event.event_type not in {"click", "conversion", "purchase"}:
            continue
        candidates = (
            list(impressions_by_request.get(event.request_id, ()))
            if event.request_id
            else list(impressions_by_user_item.get((event.user_id, event.item_id), ()))
        )
        matched: tuple[float, str, str, str] | None = None
        for record in sorted(candidates, key=lambda row: row[0], reverse=True):
            if record[0] <= event.event_ts:
                matched = record
                break
        if matched is None:
            unattributed += 1
            continue
        lag = event.event_ts - matched[0]
        if lag > window:
            delayed += 1
            continue
        policy = matched[1] if matched[1] != "unknown" else _meta_str(event, "policy_version_id")
        model = matched[2] if matched[2] != "unknown" else _meta_str(event, "model_version")
        source = matched[3] if matched[3] != "unknown" else _meta_str(event, "source")
        _attribution_bucket(by_policy, by_model, by_source, policy, model, source, event)
        if event.event_type == "click":
            attributed_clicks += 1
        elif event.event_type == "conversion":
            attributed_conversions += 1
            attributed_revenue += event.value
        else:
            attributed_purchases += 1
            attributed_revenue += event.value
    displayed = len(displayed_keys)
    return {
        "events_total": len(coerced),
        "unique_events": len(deduped),
        "duplicates_removed": duplicates,
        "out_of_order_events": out_of_order,
        "impressions": impression_count,
        "recommended_items": len(recommended_keys),
        "displayed_items": displayed,
        "clicks": raw_counts.get("click", 0),
        "conversions": raw_counts.get("conversion", 0),
        "purchases": raw_counts.get("purchase", 0),
        "revenue": float(raw_revenue),
        "attributed_clicks": attributed_clicks,
        "attributed_conversions": attributed_conversions,
        "attributed_purchases": attributed_purchases,
        "attributed_revenue": float(attributed_revenue),
        "delayed_outcomes": delayed,
        "unattributed_outcomes": unattributed,
        "ctr": float(attributed_clicks / displayed) if displayed else 0.0,
        "conversion_rate": (
            float(attributed_conversions / attributed_clicks) if attributed_clicks else 0.0
        ),
        "by_policy": by_policy,
        "by_model": by_model,
        "by_source": by_source,
        "attribution_window_s": window,
        "attribution_note": (
            "Observed feedback only. Recommended, displayed, interacted and outcome stages are "
            "reported separately; incremental impact requires OPE or a controlled experiment."
        ),
    }


@dataclass(frozen=True)
class Candidate:
    """One deduplicated candidate with source attribution and normalized score."""

    item_id: int
    raw_score: float
    normalized_score: float
    source: str
    # Best [0, 1] normalized score among collaborative retrieval sources for this
    # candidate, even when another source supplied the winning source attribution.
    collaborative_score: float = 0.0


@dataclass(frozen=True)
class CandidateGenerationResult:
    """Candidate pool, funnel counts, source counts and the point-in-time profile."""

    candidates: tuple[Candidate, ...]
    source_counts: Mapping[str, int]
    funnel: Mapping[str, int]
    profile: UserProfile
    fallback_used: bool
    generated_counts: Mapping[str, int] = field(default_factory=dict)
    # Per-source diagnostics for evaluation and debugging: kept raw scores after
    # quota truncation and elapsed generation time. Empty for legacy callers.
    source_top_scores: Mapping[str, tuple[tuple[int, float], ...]] = field(default_factory=dict)
    source_timings_ms: Mapping[str, float] = field(default_factory=dict)
    # Opt-in raw pre-quota scores (top ``raw_capture_limit`` per source) and
    # per-source pre-quota/filter/quota statistics for funnel diagnostics.
    source_pre_quota_scores: Mapping[str, tuple[tuple[int, float], ...]] = field(
        default_factory=dict
    )
    source_stats: Mapping[str, Mapping[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class RecommendationItem:
    """One ranked recommendation with transparent predicted score components."""

    item_id: int
    rank: int
    score: float
    base_score: float
    retrieval_score: float
    source: str
    categories: tuple[str, ...]
    seller: str | None
    price: float | None
    sponsored: bool
    components: Mapping[str, float]
    contributions: Mapping[str, float]
    rerank_adjustment: float
    novelty: float
    reasons: tuple[str, ...]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "item_id": self.item_id,
            "rank": self.rank,
            "score": round(self.score, 6),
            "base_score": round(self.base_score, 6),
            "retrieval_score": round(self.retrieval_score, 6),
            "source": self.source,
            "categories": list(self.categories),
            "seller": self.seller,
            "price": self.price,
            "sponsored": self.sponsored,
            "components": {key: round(value, 6) for key, value in self.components.items()},
            "contributions": {key: round(value, 6) for key, value in self.contributions.items()},
            "rerank_adjustment": round(self.rerank_adjustment, 6),
            "novelty": round(self.novelty, 6),
            "reasons": list(self.reasons),
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class RecommendationResult:
    """Complete recommendation response with provenance and funnel diagnostics."""

    request_id: str
    experience_id: str
    user_id: str
    items: tuple[RecommendationItem, ...]
    personalization_mode: str
    cold_start: bool
    fallback: bool
    funnel: Mapping[str, int]
    source_contributions: tuple[dict[str, Any], ...]
    constraints_applied: tuple[str, ...]
    latency_ms: float
    model_version: str
    policy_version_id: str | None
    serving_artifact_digest: str | None
    catalog_size: int
    as_of_ts: float
    retrieval_pool: tuple[int, ...] = ()
    retrieval_index_version: str | None = None
    prediction_note: str = PREDICTION_NOTE

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly response without exposing the full candidate pool."""
        return {
            "request_id": self.request_id,
            "experience_id": self.experience_id,
            "user_id": self.user_id,
            "items": [item.to_dict() for item in self.items],
            "personalization_mode": self.personalization_mode,
            "cold_start": self.cold_start,
            "fallback": self.fallback,
            "funnel": dict(self.funnel),
            "source_contributions": [dict(row) for row in self.source_contributions],
            "constraints_applied": list(self.constraints_applied),
            "latency_ms": round(self.latency_ms, 4),
            "model_version": self.model_version,
            "policy_version_id": self.policy_version_id,
            "serving_artifact_digest": self.serving_artifact_digest,
            "catalog_size": self.catalog_size,
            "as_of_ts": self.as_of_ts,
            "retrieval_pool_size": len(self.retrieval_pool),
            "retrieval_index_version": self.retrieval_index_version,
            "prediction_note": self.prediction_note,
        }


class RecommendationEngine:
    """Deterministic multi-source recommendation engine with hard constraints."""

    def __init__(
        self,
        catalog: Sequence[CatalogItem | Mapping[str, Any]],
        *,
        candidate_index: CandidateIndex | None = None,
        retrieval_index: RetrievalIndexArtifact | None = None,
        default_config: RecommendationExperienceConfig | None = None,
        trend_window_s: float = 7.0 * 86400.0,
        profile_half_life_s: float = 14.0 * 86400.0,
        model_version: str = "0.2.0",
        policy_version_id: str | None = None,
        serving_artifact_digest: str | None = None,
    ) -> None:
        if isinstance(catalog, (str, bytes)) or not isinstance(catalog, Sequence):
            raise ValueError("catalog must be a sequence of CatalogItem or mappings")
        if len(catalog) > MAX_CATALOG_ITEMS:
            raise ValueError(f"catalog must contain at most {MAX_CATALOG_ITEMS} items")
        normalized: list[CatalogItem] = []
        for raw in catalog:
            item = catalog_item_from_mapping(raw) if isinstance(raw, Mapping) else raw
            if not isinstance(item, CatalogItem):
                raise ValueError("catalog entries must be CatalogItem instances or mappings")
            normalized.append(self._validate_item(item))
        seen: set[int] = set()
        for item in normalized:
            if item.item_id in seen:
                raise ValueError(f"duplicate catalog item_id {item.item_id}")
            seen.add(item.item_id)
        self._catalog_list = normalized
        self._catalog = {item.item_id: item for item in normalized}
        self._item_ids = [item.item_id for item in normalized]
        self._item_pos = {item.item_id: pos for pos, item in enumerate(normalized)}
        self._feature_sets = [
            frozenset(item.categories) | frozenset(item.tags) for item in normalized
        ]
        embeddings_present = [item.embedding is not None for item in normalized]
        if any(embeddings_present) and not all(embeddings_present):
            raise ValueError("either all or no catalog items must have embeddings")
        self._embeddings: np.ndarray | None = None
        if normalized and all(embeddings_present):
            rows = [np.asarray(item.embedding, dtype=np.float64).reshape(-1) for item in normalized]
            dim = rows[0].shape[0]
            if any(row.shape[0] != dim for row in rows):
                raise ValueError("all catalog embeddings must have the same dimension")
            matrix = np.vstack(rows)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self._embeddings = matrix / np.maximum(1e-12, norms)
            self._embedding_dim = dim
        else:
            self._embedding_dim = 0
        self._exact_index = (
            ExactNumpyIndex(self._item_ids, self._embeddings)
            if self._embeddings is not None
            else None
        )
        self._candidate_index = candidate_index
        if retrieval_index is not None:
            if not isinstance(retrieval_index, RetrievalIndexArtifact):
                raise ValueError("retrieval_index must be a RetrievalIndexArtifact")
            unknown = [item for item in retrieval_index.item_ids_list if item not in self._catalog]
            if unknown:
                raise ValueError("retrieval_index contains item ids outside the catalog")
        self._retrieval_index = retrieval_index
        self._default_config = (
            build_experience_config() if default_config is None else default_config
        )
        if not isinstance(self._default_config, RecommendationExperienceConfig):
            raise ValueError("default_config must be a RecommendationExperienceConfig")
        self._default_config.validate()
        trend = _finite(trend_window_s, "trend_window_s")
        half_life = _finite(profile_half_life_s, "profile_half_life_s")
        if trend <= 0.0 or half_life <= 0.0:
            raise ValueError("trend_window_s and profile_half_life_s must be positive")
        self.trend_window_s = trend
        self.profile_half_life_s = half_life
        self.model_version = str(model_version)
        self.policy_version_id = policy_version_id
        self.serving_artifact_digest = serving_artifact_digest
        self._max_popularity = max((item.popularity for item in normalized), default=0.0)
        # Align retrieval-index time-decayed popularity with catalog positions so
        # no-history profiles rank by the same time-aware signal used by the
        # popularity retrieval source instead of static catalog popularity.
        self._time_popularity: np.ndarray | None = None
        self._max_time_popularity = 0.0
        if retrieval_index is not None and normalized:
            aligned: np.ndarray = np.zeros(len(normalized), dtype=np.float64)
            index_positions = {
                item_id: pos for pos, item_id in enumerate(retrieval_index.item_ids_list)
            }
            for item in normalized:
                index_pos = index_positions.get(item.item_id)
                if index_pos is not None:
                    aligned[self._item_pos[item.item_id]] = float(
                        retrieval_index.time_popularity[index_pos]
                    )
            if np.any(aligned > 0.0):
                self._time_popularity = aligned
                self._max_time_popularity = float(np.max(aligned))

    @staticmethod
    def _validate_item(item: CatalogItem) -> CatalogItem:
        """Validate a direct CatalogItem and return a normalized copy."""
        raw_id = item.item_id
        if isinstance(raw_id, bool) or not isinstance(raw_id, (int, np.integer)) or int(raw_id) < 0:
            raise ValueError("catalog item_id must be a non-negative integer")
        if not isinstance(item.available, bool) or not isinstance(item.eligible, bool):
            raise ValueError("catalog available/eligible flags must be booleans")
        if not isinstance(item.sponsored, bool):
            raise ValueError("catalog sponsored flag must be a boolean")
        embedding: np.ndarray | None = None
        if item.embedding is not None:
            try:
                embedding = np.asarray(item.embedding, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("catalog embedding must be a numeric 1-D vector") from exc
            if embedding.ndim != 1 or embedding.size == 0 or not np.all(np.isfinite(embedding)):
                raise ValueError("catalog embedding must be a non-empty finite 1-D vector")
        categories = _string_tuple(item.categories, "catalog categories")
        tags = _string_tuple(item.tags, "catalog tags")
        seller = item.seller
        if seller is not None and (not isinstance(seller, str) or not seller.strip()):
            raise ValueError("catalog seller must be a non-empty string or null")
        price = None if item.price is None else _finite(item.price, "catalog price")
        if price is not None and price < 0.0:
            raise ValueError("catalog price must be non-negative")
        popularity = _finite(item.popularity, "catalog popularity")
        if popularity < 0.0:
            raise ValueError("catalog popularity must be non-negative")
        quality = _bounded_unit(item.quality, "catalog quality")
        freshness = _bounded_unit(item.freshness, "catalog freshness")
        created_at = (
            None if item.created_at is None else _finite(item.created_at, "catalog created_at")
        )
        score_fields = {
            "ctr_score": item.ctr_score,
            "conversion_score": item.conversion_score,
            "purchase_score": item.purchase_score,
            "revenue_score": item.revenue_score,
            "engagement_score": item.engagement_score,
            "retention_score": item.retention_score,
            "satisfaction_score": item.satisfaction_score,
            "uplift_score": item.uplift_score,
        }
        clean_scores: dict[str, float | None] = {}
        for key, value in score_fields.items():
            clean_scores[key] = None if value is None else _bounded_unit(value, f"catalog {key}")
        if not isinstance(item.custom_scores, Mapping):
            raise ValueError("catalog custom_scores must be a mapping")
        custom: dict[str, float] = {}
        for key, value in item.custom_scores.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("catalog custom score names must be non-empty strings")
            custom[key.strip()] = _bounded_unit(value, f"catalog custom score {key}")
        metadata = item.metadata
        if not isinstance(metadata, Mapping):
            raise ValueError("catalog metadata must be a mapping")
        return CatalogItem(
            item_id=int(raw_id),
            embedding=embedding,
            categories=categories,
            seller=seller.strip() if seller is not None else None,
            price=price,
            available=item.available,
            eligible=item.eligible,
            popularity=popularity,
            quality=quality,
            freshness=freshness,
            created_at=created_at,
            sponsored=item.sponsored,
            tags=tags,
            ctr_score=clean_scores["ctr_score"],
            conversion_score=clean_scores["conversion_score"],
            purchase_score=clean_scores["purchase_score"],
            revenue_score=clean_scores["revenue_score"],
            engagement_score=clean_scores["engagement_score"],
            retention_score=clean_scores["retention_score"],
            satisfaction_score=clean_scores["satisfaction_score"],
            uplift_score=clean_scores["uplift_score"],
            custom_scores=custom,
            metadata=dict(metadata),
        )

    @property
    def catalog(self) -> dict[int, CatalogItem]:
        """Return the validated catalog keyed by item id."""
        return dict(self._catalog)

    @property
    def catalog_size(self) -> int:
        """Return the number of catalog items."""
        return len(self._catalog)

    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension, or zero when there are no embeddings."""
        return self._embedding_dim

    @staticmethod
    def templates() -> list[dict[str, Any]]:
        """Return the built-in recommendation templates."""
        return list_templates()

    def _config(
        self, config: RecommendationExperienceConfig | None
    ) -> RecommendationExperienceConfig:
        resolved = self._default_config if config is None else config
        if not isinstance(resolved, RecommendationExperienceConfig):
            raise ValueError("config must be a RecommendationExperienceConfig")
        resolved.validate()
        return resolved

    def _passes_hard_constraints(
        self,
        item: CatalogItem,
        constraints: HardConstraints,
        excluded_ids: set[int],
        blocked_categories: set[str],
    ) -> bool:
        """Apply every item-level hard constraint; learned scores never override these."""
        if constraints.require_available and not item.available:
            return False
        if constraints.require_eligible and not item.eligible:
            return False
        if item.item_id in excluded_ids:
            return False
        if any(category in blocked_categories for category in item.categories):
            return False
        if item.seller is not None and item.seller in constraints.blocked_sellers:
            return False
        if constraints.min_price is not None or constraints.max_price is not None:
            if item.price is None:
                return False
            if constraints.min_price is not None and item.price < constraints.min_price:
                return False
            if constraints.max_price is not None and item.price > constraints.max_price:
                return False
        if item.sponsored and constraints.max_sponsored <= 0:
            return False
        for attr, expected in constraints.required_attributes:
            actual = item.metadata.get(attr, getattr(item, attr, None))
            if actual != expected:
                return False
        return True

    def _affinity_raw(self, item: CatalogItem, profile: UserProfile) -> float:
        """Return the signed content-affinity score of one item for a profile."""
        score = 0.0
        for category in item.categories:
            score += float(profile.category_affinity.get(category, 0.0))
        if item.seller:
            score += 0.5 * float(profile.seller_affinity.get(item.seller, 0.0))
        for tag in item.tags:
            score += 0.25 * float(profile.tag_affinity.get(tag, 0.0))
        return score

    def _feature_sets_for(self, item: CatalogItem) -> frozenset[str]:
        """Return cached category/tag features for a catalog item."""
        pos = self._item_pos.get(item.item_id)
        if pos is not None:
            return self._feature_sets[pos]
        return frozenset(item.categories) | frozenset(item.tags)

    def _feature_overlap(self, left: CatalogItem, right: CatalogItem) -> float:
        """Return Jaccard overlap over categories and tags."""
        left_set = self._feature_sets_for(left)
        right_set = self._feature_sets_for(right)
        union = left_set | right_set
        if not union:
            return 0.0
        return len(left_set & right_set) / len(union)

    def _item_similarity(self, left: CatalogItem, right: CatalogItem) -> float:
        """Return [0, 1] similarity using embeddings, else category/tag Jaccard, else seller."""
        if left.item_id == right.item_id:
            return 1.0
        if left.embedding is not None and right.embedding is not None:
            lpos = self._item_pos.get(left.item_id)
            rpos = self._item_pos.get(right.item_id)
            if self._embeddings is not None and lpos is not None and rpos is not None:
                cosine = float(self._embeddings[lpos] @ self._embeddings[rpos])
                return max(0.0, min(1.0, cosine))
            lvec = np.asarray(left.embedding, dtype=np.float64).reshape(-1)
            rvec = np.asarray(right.embedding, dtype=np.float64).reshape(-1)
            ln = float(np.linalg.norm(lvec))
            rn = float(np.linalg.norm(rvec))
            cosine = float(lvec @ rvec / (ln * rn)) if ln > 1e-12 and rn > 1e-12 else 0.0
            return max(0.0, min(1.0, cosine))
        overlap = self._feature_overlap(left, right)
        if overlap > 0.0:
            return overlap
        if left.seller and left.seller == right.seller:
            return 0.5
        return 0.0

    def _item_novelty(
        self,
        item: CatalogItem,
        profile: UserProfile,
        cache: dict[int, float] | None = None,
    ) -> float:
        """Return 1 - familiarity with recently seen items (1.0 for cold start)."""
        if profile.is_cold_start:
            return 1.0
        if item.item_id in profile.recent_items:
            return 0.0
        if cache is not None and item.item_id in cache:
            return cache[item.item_id]
        recent = [self._catalog[i] for i in profile.recent_items if i in self._catalog]
        if not recent:
            return 1.0
        familiarity = max(self._item_similarity(item, other) for other in recent)
        value = float(max(0.0, min(1.0, 1.0 - familiarity)))
        if cache is not None:
            cache[item.item_id] = value
        return value

    def _available_objective_weights(
        self, weights: Mapping[str, float], items: Sequence[CatalogItem]
    ) -> dict[str, float]:
        """Drop weights for unavailable signals and renormalize the remaining weights.

        A missing prediction score (for example, no uplift model is configured) means
        "unknown", not "zero". Keeping its weight would silently dilute the objectives
        a tenant actually supplies. Signals that are always computed from the catalog
        or profile (relevance, quality, freshness, popularity, diversity) stay available.
        """
        if not items:
            return dict(weights)
        optional_attrs = {
            "ctr": "ctr_score",
            "conversion": "conversion_score",
            "purchase": "purchase_score",
            "revenue": "revenue_score",
            "engagement": "engagement_score",
            "retention": "retention_score",
            "satisfaction": "satisfaction_score",
            "uplift": "uplift_score",
        }
        always = {
            "relevance",
            "quality",
            "freshness",
            "popularity",
            "diversity",
            "collaborative",
            "long_tail",
        }
        available: set[str] = set(always)
        for name, attr in optional_attrs.items():
            if any(getattr(item, attr) is not None for item in items):
                available.add(name)
        known = always | set(optional_attrs)
        for name in weights:
            if name not in known and any(name in item.custom_scores for item in items):
                available.add(name)
        filtered = {
            name: (float(weight) if name in available else 0.0) for name, weight in weights.items()
        }
        total = float(sum(filtered.values()))
        if total <= 1e-12:
            configured_total = float(sum(max(0.0, float(w)) for w in weights.values()))
            if configured_total > 1e-12:
                # Every configured weight belongs to an unavailable signal. Fall back
                # to the always-available relevance signal instead of scoring every
                # item 0.0 and returning an arbitrary item-ID tie order.
                return {"relevance": 1.0}
            return dict(weights)
        return {name: value / total for name, value in filtered.items()}

    def _score_item(
        self,
        item: CatalogItem,
        profile: UserProfile,
        weights: Mapping[str, float],
        affinity_max: float,
        novelty_cache: dict[int, float] | None = None,
    ) -> tuple[float, dict[str, float], dict[str, float], float]:
        """Return base score, predicted components, weighted contributions and novelty."""
        affinity_raw = max(0.0, self._affinity_raw(item, profile))
        affinity_norm = affinity_raw / affinity_max if affinity_max > 1e-12 else 0.0
        if profile.embedding is not None and item.embedding is not None:
            vec = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
            norm = float(np.linalg.norm(vec))
            cosine = float(vec @ profile.embedding / norm) if norm > 1e-12 else 0.0
            cosine_component = max(0.0, min(1.0, (cosine + 1.0) / 2.0))
            # Embedding cosine is the primary personalization signal; category/tag
            # affinity acts as a bounded tie-breaker so a broad category match cannot
            # wash out fine-grained semantic similarity within that category.
            relevance = (
                0.65 * cosine_component + 0.35 * affinity_norm
                if affinity_max > 1e-12
                else cosine_component
            )
        elif affinity_max > 1e-12:
            relevance = affinity_norm
        else:
            relevance = 0.5
        novelty = self._item_novelty(item, profile, novelty_cache)
        if (
            profile.is_cold_start
            and self._time_popularity is not None
            and self._max_time_popularity > 1e-12
        ):
            popularity_norm = float(
                self._time_popularity[self._item_pos[item.item_id]] / self._max_time_popularity
            )
        else:
            popularity_norm = (
                item.popularity / self._max_popularity if self._max_popularity > 1e-12 else 0.0
            )
        components: dict[str, float] = {
            "relevance": float(relevance),
            "ctr": 0.0 if item.ctr_score is None else item.ctr_score,
            "conversion": 0.0 if item.conversion_score is None else item.conversion_score,
            "purchase": 0.0 if item.purchase_score is None else item.purchase_score,
            "revenue": 0.0 if item.revenue_score is None else item.revenue_score,
            "engagement": 0.0 if item.engagement_score is None else item.engagement_score,
            "retention": 0.0 if item.retention_score is None else item.retention_score,
            "satisfaction": 0.0 if item.satisfaction_score is None else item.satisfaction_score,
            "quality": item.quality,
            "uplift": 0.0 if item.uplift_score is None else item.uplift_score,
            "freshness": item.freshness,
            "popularity": float(popularity_norm),
            "diversity": float(novelty),
            "collaborative": 0.0,
        }
        if "long_tail" in weights:
            components["long_tail"] = float(max(0.0, 1.0 - popularity_norm))
        for name in weights:
            if name not in components:
                components[name] = float(item.custom_scores.get(name, 0.0))
        contributions = {name: float(weights[name] * components[name]) for name in weights}
        base_score = float(sum(contributions.values()))
        return base_score, components, contributions, float(novelty)

    def _structures(self, visible: Sequence[InteractionEvent]) -> dict[str, Any]:
        """Build collaborative, session-transition and user-set structures from visible events."""
        positive_by_user: dict[str, list[int]] = defaultdict(list)
        sessions: dict[tuple[str, str], list[tuple[float, str, int]]] = defaultdict(list)
        for event in visible:
            if event.event_type in POSITIVE_EVENT_TYPES:
                positive_by_user[event.user_id].append(event.item_id)
                session_key = (event.user_id, event.session_id or f"user:{event.user_id}")
                sessions[session_key].append((event.event_ts, event.event_id, event.item_id))
        user_sets = {user: set(items) for user, items in positive_by_user.items()}
        cooc: dict[tuple[int, int], float] = defaultdict(float)
        for items in positive_by_user.values():
            for i, left in enumerate(items):
                for right in items[i + 1 : i + 4]:
                    if left == right:
                        continue
                    cooc[(left, right)] += 1.0
                    cooc[(right, left)] += 1.0
        transitions: dict[tuple[int, int], float] = defaultdict(float)
        for entries in sessions.values():
            entries.sort(key=lambda row: (row[0], row[1]))
            previous: int | None = None
            for _, _, item_id in entries:
                if previous is not None and previous != item_id:
                    transitions[(previous, item_id)] += 1.0
                previous = item_id
        return {
            "positive_by_user": positive_by_user,
            "user_sets": user_sets,
            "cooc": cooc,
            "transitions": transitions,
        }

    def _trend_scores(
        self, visible: Sequence[InteractionEvent], as_of_ts: float, window_s: float
    ) -> dict[int, float]:
        """Return event-weighted trend scores inside the trailing window."""
        start = as_of_ts - window_s
        weights = {
            "impression": 0.1,
            "view": 0.25,
            "click": 1.0,
            "add_to_cart": 1.5,
            "conversion": 2.0,
            "purchase": 3.0,
        }
        scores: dict[int, float] = defaultdict(float)
        for event in visible:
            if event.event_ts >= start and event.event_type in weights:
                scores[event.item_id] += weights[event.event_type]
        return scores

    def _source_candidates(
        self,
        source: CandidateSourceConfig,
        eligible: Sequence[CatalogItem],
        profile: UserProfile,
        structures: Mapping[str, Any],
        visible: Sequence[InteractionEvent],
        as_of_ts: float,
        seed_item_id: int | None,
        *,
        raw_capture_limit: int = 0,
    ) -> list[tuple[int, float]]:
        """Generate raw (item_id, score) candidates for one source over eligible items."""
        name = source.source
        if name in {"two_tower"}:
            if profile.embedding is None:
                return []
            eligible_ids = [item.item_id for item in eligible]
            search_k = int(source.quota)
            if raw_capture_limit > 0:
                search_k = max(search_k, int(raw_capture_limit))
            if self._candidate_index is not None:
                raw_hits = self._candidate_index.search(profile.embedding, search_k, eligible_ids)
            elif self._exact_index is not None:
                raw_hits = self._exact_index.search(profile.embedding, search_k, eligible_ids)
            else:
                raw_hits = []
            out: list[tuple[int, float]] = []
            eligible_set = set(eligible_ids)
            for hit in raw_hits:
                if not isinstance(hit, (tuple, list)) or len(hit) != 2:
                    raise ValueError("candidate index must return (item_id, score) pairs")
                item_id, raw_score = hit
                if isinstance(item_id, bool) or not isinstance(item_id, (int, np.integer)):
                    raise ValueError("candidate index item ids must be integers")
                if int(item_id) not in eligible_set:
                    continue
                out.append((int(item_id), _finite(raw_score, "candidate index score")))
            return out
        if name == "content":
            out = []
            if seed_item_id is not None and seed_item_id in self._catalog:
                seed = self._catalog[seed_item_id]
                for item in eligible:
                    if item.item_id == seed_item_id:
                        continue
                    score = 0.0
                    if item.embedding is not None and seed.embedding is not None:
                        score += 0.7 * self._item_similarity(item, seed)
                        score += 0.3 * self._feature_overlap(item, seed)
                    else:
                        score = self._feature_overlap(item, seed)
                        if score <= 0.0 and item.seller and item.seller == seed.seller:
                            score = 0.25
                    if score > 0.0:
                        out.append((item.item_id, score))
                return out
            for item in eligible:
                score = self._affinity_raw(item, profile)
                if score > 1e-12:
                    out.append((item.item_id, score))
            return out
        if name == "item_item":
            cooc: Mapping[tuple[int, int], float] = structures["cooc"]
            weighted_seeds: list[tuple[int, float]] = []
            if seed_item_id is not None:
                weighted_seeds = [(seed_item_id, 1.0)]
            else:
                seed_window = _item_item_seed_window(source)
                for idx, item_id in enumerate(profile.recent_items[:seed_window]):
                    weighted_seeds.append((item_id, 1.0 / (1.0 + idx)))
                if not weighted_seeds:
                    weighted_seeds = [(item_id, 0.5) for item_id in profile.session_items[:3]]
            if not weighted_seeds:
                return []
            if self._retrieval_index is not None:
                indexed_hits = self._retrieval_index.score_from_seeds(
                    dict(weighted_seeds),
                    eligible_ids=[item.item_id for item in eligible],
                    kind="item",
                )
                if indexed_hits:
                    return indexed_hits
            seed_set = {item_id for item_id, _ in weighted_seeds}
            scores: dict[int, float] = defaultdict(float)
            for item in eligible:
                if item.item_id in seed_set:
                    continue
                for seed_id, weight in weighted_seeds:
                    scores[item.item_id] += weight * cooc.get((seed_id, item.item_id), 0.0)
            return [(item_id, score) for item_id, score in scores.items() if score > 0.0]
        if name == "session":
            transitions: Mapping[tuple[int, int], float] = structures["transitions"]
            seeds: list[tuple[int, float]] = []
            if seed_item_id is not None:
                seeds = [(seed_item_id, 1.0)]
            else:
                if profile.session_items:
                    seeds.append((profile.session_items[0], 1.0))
                if profile.recent_items:
                    last = profile.recent_items[0]
                    if not seeds or seeds[0][0] != last:
                        seeds.append((last, 0.5))
                    elif len(seeds) == 1:
                        seeds[0] = (last, 1.0)
            if not seeds:
                return []
            if self._retrieval_index is not None:
                indexed_hits = self._retrieval_index.score_from_seeds(
                    dict(seeds),
                    eligible_ids=[item.item_id for item in eligible],
                    kind="transition",
                )
                if indexed_hits:
                    return indexed_hits
            seed_set = {item_id for item_id, _ in seeds}
            out = []
            for item in eligible:
                if item.item_id in seed_set:
                    continue
                score = sum(
                    weight * transitions.get((seed_id, item.item_id), 0.0)
                    for seed_id, weight in seeds
                )
                if score > 0.0:
                    out.append((item.item_id, score))
            return out
        if name == "similar_user":
            user_sets: Mapping[str, set[int]] = structures["user_sets"]
            target = user_sets.get(profile.user_id) or set(profile.recent_items)
            if not target:
                return []
            scores = defaultdict(float)
            for other_user, other_items in user_sets.items():
                if other_user == profile.user_id:
                    continue
                overlap = len(target & other_items)
                if overlap == 0:
                    continue
                union = len(target | other_items)
                similarity = overlap / union if union else 0.0
                for item_id in other_items - target:
                    scores[item_id] += similarity
            eligible_id_set = {item.item_id for item in eligible}
            return [
                (item_id, score)
                for item_id, score in scores.items()
                if item_id in eligible_id_set and item_id not in target
            ]
        if name == "long_tail":
            raw_fraction = source.params.get("tail_fraction", 0.5)
            raw_exploration = source.params.get("exploration_weight", 0.2)
            try:
                tail_fraction = float(raw_fraction)
                exploration_weight = float(raw_exploration)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "long_tail tail_fraction and exploration_weight must be numeric"
                ) from exc
            if not math.isfinite(tail_fraction) or not 0.01 <= tail_fraction <= 0.99:
                raise ValueError("long_tail tail_fraction must be in [0.01, 0.99]")
            if not math.isfinite(exploration_weight) or not 0.0 <= exploration_weight <= 1.0:
                raise ValueError("long_tail exploration_weight must be in [0, 1]")
            if not eligible:
                return []
            if self._retrieval_index is not None:
                popularity_by_id = {
                    int(self._retrieval_index.item_ids[pos]): float(
                        self._retrieval_index.popularity[pos]
                    )
                    for pos in range(self._retrieval_index.n_items)
                }
                eligible_popularity = np.asarray(
                    [popularity_by_id.get(item.item_id, 0.0) for item in eligible],
                    dtype=np.float64,
                )
            else:
                eligible_popularity = np.asarray(
                    [float(item.popularity) for item in eligible], dtype=np.float64
                )
            cutoff = float(np.quantile(eligible_popularity, tail_fraction))
            tail_positions = np.flatnonzero(eligible_popularity <= cutoff + 1e-12)
            if tail_positions.size == 0:
                return []
            max_popularity = float(np.max(eligible_popularity))
            seed_item = (
                self._catalog.get(seed_item_id)
                if seed_item_id is not None and seed_item_id in self._catalog
                else None
            )
            affinities = np.zeros(tail_positions.size, dtype=np.float64)
            for idx, position in enumerate(tail_positions.tolist()):
                item = eligible[int(position)]
                if seed_item is not None:
                    if item.embedding is not None and seed_item.embedding is not None:
                        score = 0.7 * self._item_similarity(item, seed_item)
                        score += 0.3 * self._feature_overlap(item, seed_item)
                    else:
                        score = self._feature_overlap(item, seed_item)
                        if score <= 0.0 and item.seller and item.seller == seed_item.seller:
                            score = 0.25
                    affinities[idx] = max(0.0, score)
                else:
                    affinities[idx] = max(0.0, self._affinity_raw(item, profile))
            max_affinity = float(np.max(affinities)) if affinities.size else 0.0
            tail_out: list[tuple[int, float]] = []
            for idx, position in enumerate(tail_positions.tolist()):
                item = eligible[int(position)]
                affinity_norm = affinities[idx] / max_affinity if max_affinity > 1e-12 else 0.0
                popularity = float(eligible_popularity[int(position)])
                popularity_norm = popularity / max_popularity if max_popularity > 1e-12 else 0.0
                score = (1.0 - exploration_weight) * affinity_norm + exploration_weight * (
                    1.0 - popularity_norm
                )
                if score > 0.0:
                    tail_out.append((item.item_id, float(score)))
            return tail_out
        if name == "popularity":
            if self._retrieval_index is not None:
                time_aware = bool(source.params.get("time_aware", False))
                return self._retrieval_index.ranked_popularity(
                    time_aware=time_aware, eligible_ids=[item.item_id for item in eligible]
                )
            return [(item.item_id, item.popularity) for item in eligible]
        if name == "trending":
            raw_window = source.params.get("window_s", self.trend_window_s)
            window = _finite(raw_window, "source.trending.window_s")
            if window <= 0.0:
                raise ValueError("source.trending.window_s must be positive")
            trends = self._trend_scores(visible, as_of_ts, window)
            max_trend = max(trends.values(), default=0.0)
            max_pop = max((item.popularity for item in eligible), default=0.0)
            out = []
            for item in eligible:
                pop = item.popularity / max_pop if max_pop > 1e-12 else 0.0
                trend = trends.get(item.item_id, 0.0) / max_trend if max_trend > 1e-12 else 0.0
                out.append((item.item_id, 0.5 * pop + 0.5 * trend))
            return out
        if name == "cold_start":
            if self._retrieval_index is not None:
                return self._retrieval_index.ranked_popularity(
                    time_aware=True, eligible_ids=[item.item_id for item in eligible]
                )
            return [(item.item_id, item.popularity) for item in eligible]
        raise ValueError(f"unknown candidate source {name!r}")

    def generate_candidates(
        self,
        user_id: str,
        events: Sequence[InteractionEvent | Mapping[str, Any]],
        *,
        as_of_ts: float | None = None,
        knowledge_ts: float | None = None,
        session_id: str | None = None,
        seed_item_id: int | None = None,
        context_features: Mapping[str, Any] | None = None,
        explicit_preferences: Sequence[str] | None = None,
        anonymous: bool = False,
        config: RecommendationExperienceConfig | None = None,
        raw_capture_limit: int = 0,
    ) -> CandidateGenerationResult:
        """Generate a deduplicated candidate pool with source attribution and funnel counts.

        ``raw_capture_limit`` opts in to retaining each source's top pre-quota
        candidates for diagnostics. Zero (the default) keeps production requests
        free of the extra sorting and memory cost.
        """
        if (
            isinstance(raw_capture_limit, bool)
            or not isinstance(raw_capture_limit, (int, np.integer))
            or int(raw_capture_limit) < 0
        ):
            raise ValueError("raw_capture_limit must be a non-negative integer")
        raw_capture_limit = int(raw_capture_limit)
        resolved = self._config(config)
        cutoff = time.time() if as_of_ts is None else _finite(as_of_ts, "as_of_ts")
        knowledge = cutoff if knowledge_ts is None else _finite(knowledge_ts, "knowledge_ts")
        if context_features is not None and not isinstance(context_features, Mapping):
            raise ValueError("context_features must be a mapping or null")
        context = dict(context_features or {})
        coerced = _coerce_events(events)
        visible, _ = _visible_events(coerced, cutoff, knowledge)
        if seed_item_id is not None:
            if (
                isinstance(seed_item_id, bool)
                or not isinstance(seed_item_id, (int, np.integer))
                or int(seed_item_id) not in self._catalog
            ):
                raise ValueError("seed_item_id must identify a catalog item")
            seed_item_id = int(seed_item_id)
        # The profile history cap must not silently truncate the seeds an item_item
        # source was configured to read. Default stays 20; a wider seed_window widens
        # the point-in-time profile up to the configured window (max 200, cap 500).
        history_limit = 20
        for source in resolved.candidate_sources:
            if source.source == "item_item" and int(source.quota) > 0:
                history_limit = max(history_limit, _item_item_seed_window(source))
        profile = build_user_profile(
            coerced,
            user_id,
            cutoff,
            knowledge_ts=knowledge,
            catalog=self._catalog,
            session_id=session_id,
            explicit_preferences=explicit_preferences,
            anonymous=anonymous,
            context_features=context,
            half_life_s=self.profile_half_life_s,
            history_limit=min(history_limit, 500),
        )
        if (
            profile.embedding is not None
            and self._embedding_dim > 0
            and profile.embedding.shape[0] != self._embedding_dim
        ):
            raise ValueError("user embedding dimension must match catalog embedding dimension")
        constraints = resolved.hard_constraints
        excluded_ids = set(constraints.exclude_item_ids) | set(profile.excluded_items)
        blocked = (
            set(constraints.blocked_categories)
            | set(profile.excluded_categories)
            | set(_context_str_tuple(context, "blocked_categories"))
        )
        eligible = [
            item
            for item in self._catalog_list
            if self._passes_hard_constraints(item, constraints, excluded_ids, blocked)
        ]
        structures = self._structures(visible)
        generated_counts: dict[str, int] = {}
        retrieved_counts: dict[str, int] = {}
        source_top_scores: dict[str, tuple[tuple[int, float], ...]] = {}
        source_pre_quota_scores: dict[str, tuple[tuple[int, float], ...]] = {}
        source_stats: dict[str, dict[str, int]] = {}
        source_timings_ms: dict[str, float] = {}
        candidates: list[Candidate] = []
        ordered_sources = list(resolved.candidate_sources)
        if profile.is_cold_start:
            ordered_sources.sort(key=lambda source: 0 if source.source == "cold_start" else 1)
        seen_items = profile.seen_items
        for source in ordered_sources:
            if int(source.quota) <= 0:
                continue
            if source.source == "cold_start" and not profile.is_cold_start:
                # Popularity fallback is for profiles without positive signals; running it
                # for warm users only duplicates the popularity source and wastes quota.
                continue
            source_started = time.perf_counter()
            raw = self._source_candidates(
                source,
                eligible,
                profile,
                structures,
                visible,
                cutoff,
                seed_item_id,
                raw_capture_limit=raw_capture_limit,
            )
            deduped: dict[int, float] = {}
            invalid_ids = 0
            for item_id, score in raw:
                if item_id not in self._catalog:
                    invalid_ids += 1
                    continue
                if item_id not in deduped or score > deduped[item_id]:
                    deduped[item_id] = score
            quota = int(source.quota)
            generated_counts[source.source] = len(deduped)
            taken = heapq.nsmallest(quota, deduped.items(), key=lambda row: (-row[1], row[0]))
            retrieved_counts[source.source] = len(taken)
            source_timings_ms[source.source] = (time.perf_counter() - source_started) * 1000.0
            source_top_scores[source.source] = tuple((int(i), float(s)) for i, s in taken)
            source_stats[source.source] = {
                "raw": len(raw),
                "invalid_ids": invalid_ids,
                "unique": len(deduped),
                "duplicates_removed": max(0, len(raw) - invalid_ids - len(deduped)),
                "quota": quota,
                "quota_trimmed": max(0, len(deduped) - len(taken)),
                "seen_in_raw": sum(1 for item in deduped if item in seen_items),
                "seen_in_retrieved": sum(1 for item, _ in taken if item in seen_items),
            }
            if raw_capture_limit > 0 and deduped:
                captured = heapq.nsmallest(
                    min(raw_capture_limit, len(deduped)),
                    deduped.items(),
                    key=lambda row: (-row[1], row[0]),
                )
                source_pre_quota_scores[source.source] = tuple(
                    (int(i), float(s)) for i, s in captured
                )
            if not taken:
                continue
            scores = [score for _, score in taken]
            low, high = min(scores), max(scores)
            span = high - low
            collaborative_source = source.source in {"item_item", "session", "similar_user"}
            for item_id, score in taken:
                normalized = 1.0 if span <= 1e-12 else (score - low) / span
                candidates.append(
                    Candidate(
                        item_id=item_id,
                        raw_score=float(score),
                        normalized_score=float(normalized),
                        source=source.source,
                        collaborative_score=float(normalized) if collaborative_source else 0.0,
                    )
                )
        merged: dict[int, Candidate] = {}
        for candidate in candidates:
            existing = merged.get(candidate.item_id)
            if existing is None:
                merged[candidate.item_id] = candidate
                continue
            stronger = (
                candidate
                if candidate.normalized_score > existing.normalized_score + 1e-15
                else existing
            )
            collaborative = max(existing.collaborative_score, candidate.collaborative_score)
            merged[candidate.item_id] = replace(stronger, collaborative_score=collaborative)
        fallback_used = False
        if not merged and eligible and resolved.fallback_to_popularity:
            ordered = sorted(
                ((item.item_id, item.popularity) for item in eligible),
                key=lambda row: (-row[1], row[0]),
            )[: resolved.top_k_retrieve]
            scores = [score for _, score in ordered]
            low, high = (min(scores), max(scores)) if scores else (0.0, 0.0)
            span = high - low
            for item_id, score in ordered:
                normalized = 1.0 if span <= 1e-12 else (score - low) / span
                merged[item_id] = Candidate(
                    item_id=item_id,
                    raw_score=float(score),
                    normalized_score=float(normalized),
                    source="cold_start",
                )
            generated_counts["cold_start"] = len(eligible)
            retrieved_counts["cold_start"] = len(ordered)
            source_top_scores["cold_start"] = tuple((int(i), float(s)) for i, s in ordered)
            source_timings_ms["cold_start"] = 0.0
            source_stats["cold_start"] = {
                "raw": len(eligible),
                "invalid_ids": 0,
                "unique": len(eligible),
                "duplicates_removed": 0,
                "quota": len(ordered),
                "quota_trimmed": max(0, len(eligible) - len(ordered)),
                "seen_in_raw": sum(1 for item in eligible if item.item_id in seen_items),
                "seen_in_retrieved": sum(1 for item_id, _ in ordered if item_id in seen_items),
            }
            if raw_capture_limit > 0 and eligible:
                full_ordered = sorted(
                    ((item.item_id, item.popularity) for item in eligible),
                    key=lambda row: (-row[1], row[0]),
                )
                source_pre_quota_scores["cold_start"] = tuple(
                    (int(i), float(s)) for i, s in full_ordered[:raw_capture_limit]
                )
            fallback_used = True
        if (
            profile.is_cold_start
            and self._retrieval_index is not None
            and self._time_popularity is not None
            and self._max_time_popularity > 1e-12
        ):
            # A no-history profile has no relevance signal: build the cold slate
            # directly from the retrieval index's time-aware popularity over all
            # eligible items, independent of configured source quotas.
            cold_eligible = [item.item_id for item in eligible if item.item_id in self._item_pos]
            ranked_cold = [
                (int(i), float(s))
                for i, s in self._retrieval_index.ranked_popularity(
                    time_aware=True, eligible_ids=cold_eligible
                )
            ]
            top_limit = max(int(resolved.top_k_retrieve), int(resolved.k))
            cold_ordered = ranked_cold[:top_limit]
            if cold_ordered:
                peak = max(score for _, score in cold_ordered)
                merged = {
                    item_id: Candidate(
                        item_id=item_id,
                        raw_score=score,
                        normalized_score=(score / peak if peak > 1e-12 else 0.0),
                        source="cold_start",
                    )
                    for item_id, score in cold_ordered
                }
                generated_counts["cold_start"] = len(cold_eligible)
                retrieved_counts["cold_start"] = len(cold_ordered)
                source_top_scores["cold_start"] = tuple(cold_ordered)
                source_timings_ms["cold_start"] = 0.0
                source_stats["cold_start"] = {
                    "raw": len(cold_eligible),
                    "invalid_ids": 0,
                    "unique": len(cold_eligible),
                    "duplicates_removed": 0,
                    "quota": len(cold_ordered),
                    "quota_trimmed": max(0, len(cold_eligible) - len(cold_ordered)),
                    "seen_in_raw": sum(1 for item in cold_eligible if item in seen_items),
                    "seen_in_retrieved": sum(
                        1 for item_id, _ in cold_ordered if item_id in seen_items
                    ),
                }
                if raw_capture_limit > 0:
                    source_pre_quota_scores["cold_start"] = tuple(
                        (int(i), float(s)) for i, s in ranked_cold[:raw_capture_limit]
                    )
                fallback_used = True
        pool = sorted(merged.values(), key=lambda c: (-c.normalized_score, c.item_id))
        if profile.is_cold_start and (
            "cold_start" in retrieved_counts or "cold_start" in generated_counts
        ):
            fallback_used = True
        funnel = {
            "catalog": len(self._catalog),
            "eligible_catalog": len(eligible),
            "constraints_removed": len(self._catalog) - len(eligible),
            "source_raw_candidates": sum(row["raw"] for row in source_stats.values()),
            "source_candidates": sum(retrieved_counts.values()),
            "source_duplicates_removed": sum(
                row["duplicates_removed"] for row in source_stats.values()
            ),
            "source_quota_removed": sum(row["quota_trimmed"] for row in source_stats.values()),
            "source_seen_candidates": sum(
                row["seen_in_retrieved"] for row in source_stats.values()
            ),
            "deduped_candidates": len(pool),
        }
        return CandidateGenerationResult(
            candidates=tuple(pool),
            source_counts=retrieved_counts,
            funnel=funnel,
            profile=profile,
            fallback_used=fallback_used,
            generated_counts=generated_counts,
            source_top_scores=source_top_scores,
            source_timings_ms=source_timings_ms,
            source_pre_quota_scores=source_pre_quota_scores,
            source_stats=source_stats,
        )

    def recommend(
        self,
        user_id: str,
        events: Sequence[InteractionEvent | Mapping[str, Any]],
        *,
        as_of_ts: float | None = None,
        knowledge_ts: float | None = None,
        session_id: str | None = None,
        seed_item_id: int | None = None,
        context_features: Mapping[str, Any] | None = None,
        explicit_preferences: Sequence[str] | None = None,
        anonymous: bool = False,
        config: RecommendationExperienceConfig | None = None,
        request_id: str | None = None,
    ) -> RecommendationResult:
        """Retrieve, score, constrain and re-rank a personalized recommendation slate."""
        started = time.perf_counter()
        resolved = self._config(config)
        cutoff = time.time() if as_of_ts is None else _finite(as_of_ts, "as_of_ts")
        knowledge = cutoff if knowledge_ts is None else _finite(knowledge_ts, "knowledge_ts")
        if context_features is not None and not isinstance(context_features, Mapping):
            raise ValueError("context_features must be a mapping or null")
        context = dict(context_features or {})
        if request_id is None:
            req_id = f"rec_{uuid.uuid4().hex[:16]}"
        elif isinstance(request_id, str) and request_id.strip():
            req_id = request_id.strip()
        else:
            raise ValueError("request_id must be a non-empty string or null")
        generation = self.generate_candidates(
            user_id,
            events,
            as_of_ts=cutoff,
            knowledge_ts=knowledge,
            session_id=session_id,
            seed_item_id=seed_item_id,
            context_features=context,
            explicit_preferences=explicit_preferences,
            anonymous=anonymous,
            config=resolved,
        )
        profile = generation.profile
        constraints = resolved.hard_constraints
        excluded_ids = set(constraints.exclude_item_ids) | set(profile.excluded_items)
        blocked = (
            set(constraints.blocked_categories)
            | set(profile.excluded_categories)
            | set(_context_str_tuple(context, "blocked_categories"))
        )
        eligible_items = [
            item
            for item in self._catalog_list
            if self._passes_hard_constraints(item, constraints, excluded_ids, blocked)
        ]
        candidates = list(generation.candidates)
        weights = self._available_objective_weights(resolved.objective.normalized(), eligible_items)
        has_collaborative_signal = any(cand.collaborative_score > 0.0 for cand in candidates)
        if weights.get("collaborative", 0.0) > 0.0 and not has_collaborative_signal:
            # No retrieval index/collaborative candidates were available: renormalize the
            # remaining weights instead of diluting them with an unknown signal.
            remaining_weights = {
                name: value for name, value in weights.items() if name != "collaborative"
            }
            total = sum(remaining_weights.values())
            if total > 1e-12:
                weights = {name: value / total for name, value in remaining_weights.items()}
            else:
                weights = {"relevance": 1.0}
        affinity_max = max(
            (max(0.0, self._affinity_raw(item, profile)) for item in eligible_items), default=0.0
        )
        score_cache: dict[int, tuple[float, dict[str, float], dict[str, float], float]] = {}
        novelty_cache: dict[int, float] = {}
        # Vectorized familiarity for embedding catalogs: one matrix product per request
        # replaces k * history_len scalar similarity calls inside _item_novelty.
        if self._embeddings is not None and not profile.is_cold_start and candidates:
            recent_pos = [self._item_pos[i] for i in profile.recent_items if i in self._item_pos]
            recent_items = set(profile.recent_items)
            if recent_pos:
                novelty_candidates = [
                    cand
                    for cand in candidates
                    if cand.item_id in self._item_pos and cand.item_id not in recent_items
                ]
                if novelty_candidates:
                    positions = np.asarray(
                        [self._item_pos[cand.item_id] for cand in novelty_candidates],
                        dtype=np.int64,
                    )
                    sims = self._embeddings[positions] @ self._embeddings[recent_pos].T
                    max_sims = np.maximum(0.0, sims).max(axis=1)
                    for cand, familiarity in zip(
                        novelty_candidates, max_sims.tolist(), strict=True
                    ):
                        novelty_cache[cand.item_id] = float(max(0.0, min(1.0, 1.0 - familiarity)))
        collaborative_weight = float(weights.get("collaborative", 0.0))
        # Adaptive cold-start route: a no-history profile has no relevance signal,
        # so when the retrieval index provides time-decayed popularity, rank by
        # that measured baseline instead of applying constant relevance plus MMR.
        cold_time_popularity = self._time_popularity if profile.is_cold_start else None
        cold_start_route = bool(
            cold_time_popularity is not None and self._max_time_popularity > 1e-12
        )

        def scored(cand: Candidate) -> tuple[float, dict[str, float], dict[str, float], float]:
            if cold_start_route and cold_time_popularity is not None:
                popularity_value = float(
                    cold_time_popularity[self._item_pos[cand.item_id]] / self._max_time_popularity
                )
                return (
                    popularity_value,
                    {"popularity": popularity_value},
                    {"popularity": popularity_value},
                    1.0,
                )
            cached = score_cache.get(cand.item_id)
            if cached is None:
                cached = self._score_item(
                    self._catalog[cand.item_id],
                    profile,
                    weights,
                    affinity_max,
                    novelty_cache=novelty_cache,
                )
                score_cache[cand.item_id] = cached
            base_score, components, contributions, novelty = cached
            if collaborative_weight > 0.0 and cand.collaborative_score > 0.0:
                confidence = max(0.0, min(1.0, float(cand.collaborative_score)))
                components = dict(components)
                contributions = dict(contributions)
                components["collaborative"] = confidence
                contributions["collaborative"] = collaborative_weight * confidence
                base_score = float(base_score + collaborative_weight * confidence)
            return base_score, components, contributions, novelty

        funnel = dict(generation.funnel)
        fallback = generation.fallback_used
        repetition_fallback = False
        # Suppress items the user positively engaged with, not items that were merely
        # impressed. An impression is an offer, not consumption; hiding every item that
        # was ever displayed removes most of the catalog and makes repeat purchase or
        # delayed conversion impossible.
        policy = resolved.rerank.repetition_policy if resolved.rerank.suppress_repeated else "allow"
        consumed_last_ts: dict[int, float] = {}
        if policy in {"suppress_consumed", "decay"}:
            coerced_repetition = _coerce_events(events)
            visible_repetition, _ = _visible_events(coerced_repetition, cutoff, knowledge)
            for event in visible_repetition:
                if event.user_id == profile.user_id and event.event_type in POSITIVE_EVENT_TYPES:
                    consumed_last_ts[event.item_id] = max(
                        consumed_last_ts.get(event.item_id, -1.0), event.event_ts
                    )
        window = resolved.rerank.repetition_window_s
        repeated_items: set[int] = set()
        repetition_penalties: dict[int, float] = {}
        if policy == "suppress_recent":
            repeated_items = set(profile.recent_items)
        elif policy == "suppress_consumed":
            repeated_items = {
                item
                for item, last_ts in consumed_last_ts.items()
                if window is None or (cutoff - last_ts) <= window
            }
        elif policy == "decay":
            half_life = resolved.rerank.repetition_decay_half_life_s
            for item, last_ts in consumed_last_ts.items():
                if window is not None and (cutoff - last_ts) > window:
                    continue
                age = max(0.0, cutoff - last_ts)
                repetition_penalties[item] = float(resolved.rerank.repetition_penalty) * math.exp(
                    -math.log(2.0) * age / half_life
                )
        before_repetition = len(candidates)
        if policy in {"suppress_recent", "suppress_consumed"} and repeated_items:
            filtered = [cand for cand in candidates if cand.item_id not in repeated_items]
            if filtered:
                candidates = filtered
            elif candidates:
                fallback = True
                repetition_fallback = True
        funnel["repetition_removed"] = max(0, before_repetition - len(candidates))
        funnel["after_repetition"] = len(candidates)
        ranked_candidates = sorted(candidates, key=lambda cand: (-scored(cand)[0], cand.item_id))[
            : resolved.top_k_retrieve
        ]
        funnel["ranked_candidates"] = len(ranked_candidates)
        retrieval_pool = tuple(cand.item_id for cand in ranked_candidates)
        selected: list[RecommendationItem] = []
        selected_items: list[CatalogItem] = []
        selected_categories: set[str] = set()
        selected_tags: set[str] = set()
        category_counts: Counter[str] = Counter()
        seller_counts: Counter[str] = Counter()
        sponsored_count = 0
        remaining = list(ranked_candidates)
        mmr_embeddings = (
            self._embeddings
            if resolved.rerank.diversity_mode == "mmr" and not cold_start_route
            else None
        )
        mmr_similarity: dict[int, float] = {}
        for position in range(int(resolved.k)):
            if not remaining:
                break
            best: (
                tuple[
                    tuple[float, int],
                    int,
                    float,
                    float,
                    dict[str, float],
                    dict[str, float],
                    float,
                    float,
                    float,
                ]
                | None
            ) = None
            for idx, cand in enumerate(remaining):
                catalog_item = self._catalog[cand.item_id]
                if catalog_item.sponsored and sponsored_count >= constraints.max_sponsored:
                    continue
                if (
                    catalog_item.sponsored
                    and resolved.rerank.separate_sponsored
                    and resolved.rerank.sponsored_positions
                    and position not in resolved.rerank.sponsored_positions
                ):
                    continue
                if constraints.max_per_category is not None and any(
                    category_counts[category] >= constraints.max_per_category
                    for category in catalog_item.categories
                ):
                    continue
                if (
                    constraints.max_per_seller is not None
                    and catalog_item.seller is not None
                    and seller_counts[catalog_item.seller] >= constraints.max_per_seller
                ):
                    continue
                base_score, components, contributions, novelty = scored(cand)
                redundancy = 0.0
                if selected_items:
                    if resolved.rerank.diversity_mode == "mmr":
                        if mmr_embeddings is not None:
                            redundancy = mmr_similarity.get(catalog_item.item_id, 0.0)
                        else:
                            redundancy = max(
                                self._item_similarity(catalog_item, other)
                                for other in selected_items
                            )
                    else:
                        features = set(catalog_item.categories) | set(catalog_item.tags)
                        if features:
                            covered = selected_categories | selected_tags
                            redundancy = len(features & covered) / len(features)
                        else:
                            redundancy = max(
                                self._item_similarity(catalog_item, other)
                                for other in selected_items
                            )
                        redundancy *= resolved.rerank.xquad_redundancy_scale
                    redundancy = max(0.0, min(1.0, redundancy))
                adjustment = (
                    0.0
                    if cold_start_route
                    else (
                        -resolved.rerank.diversity_lambda * redundancy
                        + resolved.rerank.novelty_weight * novelty
                        + resolved.rerank.freshness_weight * catalog_item.freshness
                        - repetition_penalties.get(catalog_item.item_id, 0.0)
                    )
                )
                final_score = base_score + adjustment
                key = (-final_score, catalog_item.item_id)
                if best is None or key < best[0]:
                    best = (
                        key,
                        idx,
                        final_score,
                        base_score,
                        components,
                        contributions,
                        novelty,
                        redundancy,
                        adjustment,
                    )
            if best is None:
                break
            (
                _,
                chosen_idx,
                final_score,
                base_score,
                components,
                contributions,
                novelty,
                redundancy,
                adjustment,
            ) = best
            chosen = remaining.pop(chosen_idx)
            catalog_item = self._catalog[chosen.item_id]
            if mmr_embeddings is not None and remaining:
                chosen_vec = mmr_embeddings[self._item_pos[chosen.item_id]]
                positions = np.asarray(
                    [self._item_pos[cand.item_id] for cand in remaining], dtype=np.int64
                )
                similarities = mmr_embeddings[positions] @ chosen_vec
                for cand, value in zip(remaining, similarities.tolist(), strict=True):
                    similarity = max(0.0, min(1.0, float(value)))
                    if similarity > mmr_similarity.get(cand.item_id, 0.0):
                        mmr_similarity[cand.item_id] = similarity
            reasons: list[str] = [f"source:{chosen.source}"]
            if profile.is_cold_start:
                reasons.append("cold_start_profile")
            if cold_start_route:
                reasons.append("adaptive_route:time_popularity")
            if chosen.source == "cold_start":
                reasons.append("popularity_fallback")
            if repetition_fallback and catalog_item.item_id in repeated_items:
                reasons.append("repetition_fallback")
            strongest_category = ""
            strongest_value = 0.0
            for category in catalog_item.categories:
                value = float(profile.category_affinity.get(category, 0.0))
                if value > strongest_value:
                    strongest_value = value
                    strongest_category = category
            if strongest_category:
                reasons.append(f"category_affinity:{strongest_category}")
            if components.get("relevance", 0.0) >= 0.65:
                reasons.append("high_relevance")
            if redundancy > 1e-6 and resolved.rerank.diversity_lambda > 0.0:
                reasons.append(f"diversity_penalty:{redundancy:.2f}")
            if resolved.rerank.novelty_weight > 0.0 and novelty > 0.0:
                reasons.append(f"novelty_bonus:{novelty:.2f}")
            if repetition_penalties.get(catalog_item.item_id, 0.0) > 0.0:
                reasons.append(
                    f"repetition_penalty:{repetition_penalties[catalog_item.item_id]:.3f}"
                )
            top_components = sorted(contributions.items(), key=lambda row: (-row[1], row[0]))[:2]
            top_text = ", ".join(f"{name}={value:.3f}" for name, value in top_components)
            explanation = (
                f"Recommended by {chosen.source}. Top predicted contributions: {top_text}. "
                f"Predicted ranking score {final_score:.3f}; not a measured incremental outcome."
            )
            selected.append(
                RecommendationItem(
                    item_id=catalog_item.item_id,
                    rank=len(selected) + 1,
                    score=float(final_score),
                    base_score=float(base_score),
                    retrieval_score=float(chosen.raw_score),
                    source=chosen.source,
                    categories=catalog_item.categories,
                    seller=catalog_item.seller,
                    price=catalog_item.price,
                    sponsored=catalog_item.sponsored,
                    components=components,
                    contributions=contributions,
                    rerank_adjustment=float(adjustment),
                    novelty=float(novelty),
                    reasons=tuple(reasons),
                    explanation=explanation,
                )
            )
            selected_items.append(catalog_item)
            selected_categories.update(catalog_item.categories)
            selected_tags.update(catalog_item.tags)
            for category in catalog_item.categories:
                category_counts[category] += 1
            if catalog_item.seller is not None:
                seller_counts[catalog_item.seller] += 1
            if catalog_item.sponsored:
                sponsored_count += 1
        funnel["slate"] = len(selected)
        selected_counts = Counter(item.source for item in selected)
        source_order: list[str] = [source.source for source in resolved.candidate_sources]
        for source_name in generation.source_counts:
            if source_name not in source_order:
                source_order.append(source_name)
        source_order.extend(name for name in selected_counts if name not in source_order)
        contributions_rows: list[dict[str, Any]] = []
        for source_name in source_order:
            candidate_count = int(generation.source_counts.get(source_name, 0))
            selected_count = int(selected_counts.get(source_name, 0))
            if candidate_count == 0 and selected_count == 0:
                continue
            contributions_rows.append(
                {
                    "source": source_name,
                    "candidates": candidate_count,
                    "generated": int(generation.generated_counts.get(source_name, candidate_count)),
                    "selected": selected_count,
                    "share": (float(selected_count / len(selected)) if selected else 0.0),
                }
            )
        applied: list[str] = []
        if constraints.require_available:
            applied.append("require_available")
        if constraints.require_eligible:
            applied.append("require_eligible")
        if excluded_ids:
            applied.append("excluded_items")
        if blocked:
            applied.append("blocked_categories")
        if constraints.blocked_sellers:
            applied.append("blocked_sellers")
        if constraints.min_price is not None or constraints.max_price is not None:
            applied.append("price_range")
        if constraints.max_sponsored >= 0:
            applied.append("max_sponsored")
        if constraints.max_per_category is not None:
            applied.append("max_per_category")
        if constraints.max_per_seller is not None:
            applied.append("max_per_seller")
        if constraints.required_attributes:
            applied.append("required_attributes")
        if resolved.rerank.suppress_repeated:
            if resolved.rerank.repetition_policy == "decay":
                applied.append("repetition_decay")
            elif resolved.rerank.repetition_policy == "allow":
                applied.append("repetition_allowed")
            else:
                applied.append("repetition_suppression")
        if resolved.rerank.separate_sponsored and resolved.rerank.sponsored_positions:
            applied.append("sponsored_slot_separation")
        return RecommendationResult(
            request_id=req_id,
            experience_id=resolved.experience_id,
            user_id=profile.user_id,
            items=tuple(selected),
            personalization_mode=resolved.personalization_mode,
            cold_start=bool(profile.is_cold_start),
            fallback=fallback,
            funnel=funnel,
            source_contributions=tuple(contributions_rows),
            constraints_applied=tuple(applied),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            model_version=self.model_version,
            policy_version_id=self.policy_version_id,
            serving_artifact_digest=self.serving_artifact_digest,
            catalog_size=len(self._catalog),
            as_of_ts=cutoff,
            retrieval_pool=retrieval_pool,
            retrieval_index_version=(
                self._retrieval_index.version if self._retrieval_index is not None else None
            ),
        )

    def evaluate(
        self,
        events: Sequence[InteractionEvent | Mapping[str, Any]],
        *,
        as_of_ts: float | None = None,
        knowledge_ts: float | None = None,
        k: int | None = None,
        retrieval_k: int | None = None,
        max_users: int = 200,
        holdout_fraction: float = 0.25,
        attribution_window_s: float = 86400.0,
        evidence_status: str = "OBSERVED_OFFLINE",
        relevance: Mapping[str, Mapping[int, float]] | None = None,
        config: RecommendationExperienceConfig | None = None,
    ) -> dict[str, Any]:
        """Evaluate recommendation quality offline against temporal holdout interactions.

        For each user, the latest ``holdout_fraction`` of positive interactions is held
        out. Training events for that user are strictly earlier by ``(event_ts, event_id)``
        and the knowledge cutoff is capped at the split time, so no future event leaks.
        Popularity and cosine baselines use the same hard constraints and cutoff.
        """
        resolved = self._config(config)
        eval_k = resolved.k if k is None else k
        if isinstance(eval_k, bool) or not isinstance(eval_k, (int, np.integer)):
            raise ValueError("k must be a positive integer")
        eval_k = _metric_k(int(eval_k))
        if eval_k > MAX_K:
            raise ValueError(f"k must be at most {MAX_K}")
        eval_retrieval = resolved.top_k_retrieve if retrieval_k is None else retrieval_k
        if isinstance(eval_retrieval, bool) or not isinstance(eval_retrieval, (int, np.integer)):
            raise ValueError("retrieval_k must be a positive integer")
        eval_retrieval = int(eval_retrieval)
        if eval_retrieval < eval_k or eval_retrieval > MAX_TOP_K_RETRIEVE:
            raise ValueError(f"retrieval_k must be in [k, {MAX_TOP_K_RETRIEVE}]")
        if isinstance(max_users, bool) or not isinstance(max_users, (int, np.integer)):
            raise ValueError("max_users must be an integer in [1, 1000]")
        max_users = int(max_users)
        if max_users < 1 or max_users > 1000:
            raise ValueError("max_users must be an integer in [1, 1000]")
        fraction = _finite(holdout_fraction, "holdout_fraction")
        if not 0.0 < fraction < 1.0:
            raise ValueError("holdout_fraction must be in (0, 1)")
        if not isinstance(evidence_status, str) or not evidence_status.strip():
            raise ValueError("evidence_status must be a non-empty string")
        cutoff = time.time() if as_of_ts is None else _finite(as_of_ts, "as_of_ts")
        knowledge = cutoff if knowledge_ts is None else _finite(knowledge_ts, "knowledge_ts")
        if cutoff < 0.0 or knowledge < 0.0:
            raise ValueError("as_of_ts and knowledge_ts must be non-negative")
        if relevance is not None and not isinstance(relevance, Mapping):
            raise ValueError("relevance must be a mapping of user ids to item relevance maps")
        if relevance is not None:
            for raw_truth in relevance.values():
                if not isinstance(raw_truth, Mapping):
                    raise ValueError("relevance maps must map item ids to relevance values")
                for raw_item, raw_value in raw_truth.items():
                    if isinstance(raw_item, bool) or not isinstance(raw_item, (int, np.integer)):
                        raise ValueError("relevance item ids must be integers")
                    if _finite(raw_value, "relevance value") < 0.0:
                        raise ValueError("relevance values must be non-negative")
        coerced = _coerce_events(events)
        visible, _ = _visible_events(coerced, cutoff, knowledge)
        if eval_retrieval == resolved.top_k_retrieve and eval_k == resolved.k:
            eval_config = resolved
        else:
            eval_config = replace(resolved, k=eval_k, top_k_retrieve=eval_retrieval)
            eval_config.validate()
        positive_by_user: dict[str, list[InteractionEvent]] = defaultdict(list)
        for event in visible:
            if event.event_type in POSITIVE_EVENT_TYPES:
                positive_by_user[event.user_id].append(event)
        eligible_users = sorted(user for user, rows in positive_by_user.items() if len(rows) >= 2)
        selected_users = eligible_users[:max_users]

        def _average(values: Sequence[float]) -> float:
            return float(sum(values) / len(values)) if values else 0.0

        def _slate_ranking_metrics(
            slate_ids: Sequence[int], truth: Mapping[int, float]
        ) -> dict[str, float]:
            labels = [float(truth.get(item_id, 0.0)) for item_id in slate_ids]
            truth_values = [float(value) for value in truth.values()]
            total_rel = sum(1 for value in truth_values if value > 0.0)
            max_rel = max(truth_values, default=1.0)
            max_rel = max_rel if max_rel > 1e-12 else 1.0
            relevance_score = (
                sum(min(1.0, max(0.0, value) / max_rel) for value in labels[:eval_k]) / eval_k
            )
            return {
                "ndcg_at_k": ndcg_at_k_from_truth(labels, truth_values, eval_k),
                "mrr": mrr_at_k(labels, eval_k),
                "map": average_precision_at_k(labels, eval_k, total_relevant=total_rel),
                "precision_at_k": precision_at_k(labels, eval_k),
                "recall_at_k": float(
                    sum(1 for value in labels[:eval_k] if value > 0.0) / total_rel
                    if total_rel > 0
                    else 0.0
                ),
                "relevance": float(relevance_score),
            }

        def _baseline_slate(
            profile: UserProfile, eligible: Sequence[CatalogItem], kind: str
        ) -> list[int]:
            if kind == "cosine" and profile.embedding is not None:
                scored_items: list[tuple[float, int]] = []
                for item in eligible:
                    if item.embedding is None:
                        continue
                    vec = np.asarray(item.embedding, dtype=np.float64).reshape(-1)
                    norm = float(np.linalg.norm(vec))
                    cosine = float(vec @ profile.embedding / norm) if norm > 1e-12 else 0.0
                    scored_items.append((cosine, item.item_id))
                scored_items.sort(key=lambda row: (-row[0], row[1]))
                return [item_id for _, item_id in scored_items[:eval_k]]
            ordered = sorted(eligible, key=lambda item: (-item.popularity, item.item_id))
            return [item.item_id for item in ordered[:eval_k]]

        quality: dict[str, list[float]] = defaultdict(list)
        retrieval: dict[str, list[float]] = defaultdict(list)
        engine_ranking: dict[str, list[float]] = defaultdict(list)
        pop_ranking: dict[str, list[float]] = defaultdict(list)
        cosine_ranking: dict[str, list[float]] = defaultdict(list)
        auc_values: list[float] = []
        calibration_probs: list[float] = []
        calibration_labels: list[float] = []
        recommended_union: set[int] = set()
        candidate_union: set[int] = set()
        user_coverage_count = 0
        for user_id in selected_users:
            user_positives = sorted(
                positive_by_user[user_id], key=lambda event: (event.event_ts, event.event_id)
            )
            n_holdout = max(1, int(round(len(user_positives) * fraction)))
            n_holdout = min(n_holdout, len(user_positives) - 1)
            holdout_rows = user_positives[-n_holdout:]
            split_ts = holdout_rows[0].event_ts
            holdout_ids = {event.event_id for event in holdout_rows}
            train_events = [
                event
                for event in visible
                if event.event_ts < split_ts
                and not (event.user_id == user_id and event.event_id in holdout_ids)
            ]
            train_cutoff = split_ts
            train_knowledge = min(knowledge, split_ts)
            truth: dict[int, float] = {}
            if relevance is not None and user_id in relevance:
                raw_truth = relevance[user_id]
                if not isinstance(raw_truth, Mapping):
                    raise ValueError("relevance maps must map item ids to relevance values")
                for raw_item, raw_value in raw_truth.items():
                    if isinstance(raw_item, bool) or not isinstance(raw_item, (int, np.integer)):
                        raise ValueError("relevance item ids must be integers")
                    value = _finite(raw_value, "relevance value")
                    if value < 0.0:
                        raise ValueError("relevance values must be non-negative")
                    if int(raw_item) in self._catalog:
                        truth[int(raw_item)] = value
            else:
                for event in holdout_rows:
                    if event.item_id in self._catalog:
                        truth[event.item_id] = max(truth.get(event.item_id, 0.0), 1.0)
            result = self.recommend(
                user_id,
                train_events,
                as_of_ts=train_cutoff,
                knowledge_ts=train_knowledge,
                config=eval_config,
            )
            slate_ids = [item.item_id for item in result.items]
            pool_ids = list(result.retrieval_pool)
            relevant_ids = {item_id for item_id, value in truth.items() if value > 0.0}
            retrieval["recall_at_k"].append(
                retrieval_recall_at_k(pool_ids, relevant_ids, eval_retrieval)
            )
            retrieval["precision_at_k"].append(
                retrieval_precision_at_k(pool_ids, relevant_ids, eval_retrieval)
            )
            retrieval["hit_rate_at_k"].append(hit_rate_at_k(pool_ids, relevant_ids, eval_retrieval))
            candidate_union.update(pool_ids)
            for key, value in _slate_ranking_metrics(slate_ids, truth).items():
                engine_ranking[key].append(value)
            profile = build_user_profile(
                train_events,
                user_id,
                train_cutoff,
                knowledge_ts=train_knowledge,
                catalog=self._catalog,
                half_life_s=self.profile_half_life_s,
            )
            constraints = eval_config.hard_constraints
            excluded_ids = set(constraints.exclude_item_ids) | set(profile.excluded_items)
            blocked = set(constraints.blocked_categories) | set(profile.excluded_categories)
            eligible_items = [
                item
                for item in self._catalog_list
                if self._passes_hard_constraints(item, constraints, excluded_ids, blocked)
            ]
            pop_slate = _baseline_slate(profile, eligible_items, "popularity")
            cosine_slate = _baseline_slate(profile, eligible_items, "cosine")
            for key, value in _slate_ranking_metrics(pop_slate, truth).items():
                pop_ranking[key].append(value)
            for key, value in _slate_ranking_metrics(cosine_slate, truth).items():
                cosine_ranking[key].append(value)
            if slate_ids:
                user_coverage_count += 1
            recommended_union.update(slate_ids)
            if slate_ids:
                quality["diversity"].append(intra_list_diversity(slate_ids, self._catalog))
                quality["novelty"].append(novelty_score(slate_ids, self._catalog))
                quality["serendipity"].append(serendipity_score(slate_ids, truth, self._catalog))
                quality["popularity_bias"].append(popularity_bias(slate_ids, self._catalog))
                quality["long_tail_exposure"].append(long_tail_exposure(slate_ids, self._catalog))
                quality["freshness"].append(
                    _average([self._catalog[item_id].freshness for item_id in slate_ids])
                )
                train_seen = {event.item_id for event in train_events if event.user_id == user_id}
                quality["repetition"].append(
                    sum(1 for item_id in slate_ids if item_id in train_seen) / len(slate_ids)
                )
            else:
                for key in (
                    "diversity",
                    "novelty",
                    "serendipity",
                    "popularity_bias",
                    "long_tail_exposure",
                    "freshness",
                    "repetition",
                ):
                    quality[key].append(0.0)
            for item_id in slate_ids:
                item = self._catalog[item_id]
                if item.ctr_score is not None:
                    calibration_probs.append(float(item.ctr_score))
                    calibration_labels.append(1.0 if truth.get(item_id, 0.0) > 0.0 else 0.0)
            if len(self._catalog_list) <= 2000:
                weights = self._available_objective_weights(
                    eval_config.objective.normalized(), eligible_items
                )
                affinity_max = max(
                    (max(0.0, self._affinity_raw(item, profile)) for item in eligible_items),
                    default=0.0,
                )
                auc_labels: list[float] = []
                auc_scores: list[float] = []
                for item in self._catalog_list:
                    auc_labels.append(1.0 if truth.get(item.item_id, 0.0) > 0.0 else 0.0)
                    auc_scores.append(self._score_item(item, profile, weights, affinity_max)[0])
                auc_value = auc_score(auc_labels, auc_scores)
                if auc_value is not None:
                    auc_values.append(auc_value)
        has_calibration = bool(calibration_probs)
        evaluated = len(selected_users)
        catalog_size = len(self._catalog)
        concatenated_outcomes = Counter(event.event_type for event in visible)
        observed_revenue = sum(
            event.value for event in visible if event.event_type in {"purchase", "conversion"}
        )
        observed_impressions = int(concatenated_outcomes.get("impression", 0))
        observed_clicks = int(concatenated_outcomes.get("click", 0))
        observed_conversions = int(concatenated_outcomes.get("conversion", 0))
        business = {
            "observed": {
                "unique_users": len({event.user_id for event in visible}),
                "impressions": observed_impressions,
                "clicks": observed_clicks,
                "conversions": observed_conversions,
                "purchases": int(concatenated_outcomes.get("purchase", 0)),
                "revenue": float(observed_revenue),
                "ctr": float(observed_clicks / observed_impressions)
                if observed_impressions
                else 0.0,
                "conversion_rate": float(observed_conversions / observed_clicks)
                if observed_clicks
                else 0.0,
            },
            "feedback": summarize_feedback(
                coerced,
                attribution_window_s=attribution_window_s,
                as_of_ts=cutoff,
                knowledge_ts=knowledge,
            ),
            "note": (
                "Observed logged outcomes only. Incremental revenue or lift is not "
                "identified from these counts; use causal OPE or a controlled experiment."
            ),
        }
        quality_result: dict[str, Any] = {
            "ndcg_at_k": _average(engine_ranking["ndcg_at_k"]),
            "mrr": _average(engine_ranking["mrr"]),
            "map": _average(engine_ranking["map"]),
            "precision_at_k": _average(engine_ranking["precision_at_k"]),
            "recall_at_k": _average(engine_ranking["recall_at_k"]),
            "relevance": _average(engine_ranking["relevance"]),
            "auc": _average(auc_values) if auc_values else None,
            "diversity": _average(quality["diversity"]),
            "novelty": _average(quality["novelty"]),
            "serendipity": _average(quality["serendipity"]),
            "popularity_bias": _average(quality["popularity_bias"]),
            "long_tail_exposure": _average(quality["long_tail_exposure"]),
            "repetition": _average(quality["repetition"]),
            "freshness": _average(quality["freshness"]),
            "catalog_coverage": float(len(recommended_union) / catalog_size)
            if catalog_size
            else 0.0,
            "user_coverage": float(user_coverage_count / evaluated) if evaluated else 0.0,
            "calibration": {
                "samples": len(calibration_probs),
                "log_loss": log_loss(calibration_labels, calibration_probs)
                if has_calibration
                else None,
                "brier": brier_score(calibration_labels, calibration_probs)
                if has_calibration
                else None,
                "ece": expected_calibration_error(calibration_probs, calibration_labels)
                if has_calibration
                else None,
            },
        }
        baseline_keys = ("ndcg_at_k", "mrr", "map", "precision_at_k", "recall_at_k", "relevance")
        return {
            "evidence_status": evidence_status.strip(),
            "as_of_ts": cutoff,
            "k": eval_k,
            "retrieval_k": eval_retrieval,
            "users_evaluated": evaluated,
            "users_available": len(eligible_users),
            "holdout_fraction": fraction,
            "catalog_size": catalog_size,
            "quality": quality_result,
            "retrieval": {
                "recall_at_k": _average(retrieval["recall_at_k"]),
                "precision_at_k": _average(retrieval["precision_at_k"]),
                "hit_rate_at_k": _average(retrieval["hit_rate_at_k"]),
                "candidate_coverage": float(len(candidate_union) / catalog_size)
                if catalog_size
                else 0.0,
                "k": eval_retrieval,
            },
            "baselines": {
                "popularity": {key: _average(pop_ranking[key]) for key in baseline_keys},
                "cosine": {key: _average(cosine_ranking[key]) for key in baseline_keys},
            },
            "business": business,
            "assumptions": [
                "Users are independent; item interactions are treated as binary relevance for ranking metrics unless an explicit relevance map is supplied.",
                "The temporal split uses per-user positive events and caps the training cutoff and knowledge time at the first holdout event.",
                "Metrics use the configured hard constraints for the engine and both baselines; popularity is not personalized and cosine uses only embeddings.",
                "Calibration metrics use catalog ctr_score predictions when present; they are omitted (null) when no recommended item has a probability.",
                "Full-catalog AUC uses the engine base score over eligible catalog items and is skipped when both classes are absent.",
            ],
            "limitations": [
                "Offline temporal holdout evaluates ranking quality, not incremental business impact; use OPE or a randomized experiment for causal policy value.",
                "Small tenant histories produce high-variance estimates; no confidence intervals are reported by this evaluation helper.",
                "Popularity and cosine are reference baselines, not exhaustive state-of-the-art baselines.",
                "Synthetic or tenant-specific interaction logs may contain position bias, popularity bias or unobserved confounding.",
            ],
        }
