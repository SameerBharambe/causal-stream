"""Versioned learning-to-rank contract and CPU-first ranking models.

The module defines one candidate feature schema, a ``Ranker`` protocol, a pure
NumPy logistic ranker, and an optional LightGBM LambdaRank adapter. It does not
read labels or future events: callers supply candidate features built from
point-in-time inputs, and labels from a separate training window. Models are
serializable with a schema version and fail closed on feature mismatch.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "RANKING_FEATURE_NAMES",
    "RANKING_FEATURE_VERSION",
    "LightGBMRanker",
    "LogisticRanker",
    "XGBRanker",
    "Ranker",
    "RankerUnavailableError",
    "RankingCandidate",
    "RankingFeatureSpec",
    "build_ranking_features",
    "evaluate_ranker",
]

RANKING_FEATURE_VERSION = "causalstream.ranking_features.v1"
RANKING_FEATURE_NAMES: tuple[str, ...] = (
    "item_popularity_log",
    "item_time_popularity_log",
    "synergy_item_item_score",
    "synergy_transition_score",
    "synergy_two_tower_score",
    "synergy_content_score",
    "is_item_item",
    "is_transition",
    "is_two_tower",
    "is_popularity",
    "source_count",
    "item_degree_log",
    "history_len_log",
)


class RankerUnavailableError(RuntimeError):
    """Raised when an optional ranking backend is not installed."""


@dataclass(frozen=True)
class RankingFeatureSpec:
    """Immutable feature schema shared by training, serving and serialization."""

    name: str = RANKING_FEATURE_VERSION
    feature_names: tuple[str, ...] = RANKING_FEATURE_NAMES

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly feature schema."""
        return {"version": self.name, "feature_names": list(self.feature_names)}


@dataclass(frozen=True)
class RankingCandidate:
    """Candidate item with per-source raw retrieval scores."""

    item_id: int
    source_scores: Mapping[str, float] = field(default_factory=dict)


def _finite_score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def build_ranking_features(
    candidates: Sequence[RankingCandidate],
    *,
    item_popularity: Sequence[float] | np.ndarray,
    item_time_popularity: Sequence[float] | np.ndarray,
    item_degrees: Sequence[int] | np.ndarray,
    history_len: int,
    spec: RankingFeatureSpec | None = None,
) -> np.ndarray:
    """Build a ``(n_candidates, n_features)`` float64 matrix.

    All inputs must be computed from the training/inference cutoff only. Missing
    source scores are represented by zero and an explicit source-presence flag.
    """
    resolved = spec or RankingFeatureSpec()
    if resolved.name != RANKING_FEATURE_VERSION or resolved.feature_names != RANKING_FEATURE_NAMES:
        raise ValueError("unsupported ranking feature schema")
    popularity = np.asarray(item_popularity, dtype=np.float64)
    time_popularity = np.asarray(item_time_popularity, dtype=np.float64)
    degrees = np.asarray(item_degrees, dtype=np.float64)
    n_items = len(popularity)
    if n_items < 1 or len(time_popularity) != n_items or len(degrees) != n_items:
        raise ValueError("popularity, time_popularity and item_degrees must share a catalog size")
    if not (
        np.all(np.isfinite(popularity))
        and np.all(np.isfinite(time_popularity))
        and np.all(np.isfinite(degrees))
    ):
        raise ValueError("catalog feature arrays must be finite")
    if np.any(popularity < 0.0) or np.any(time_popularity < 0.0) or np.any(degrees < 0.0):
        raise ValueError("catalog feature arrays must be non-negative")
    if isinstance(history_len, bool) or not isinstance(history_len, (int, np.integer)):
        raise ValueError("history_len must be an integer")
    if int(history_len) < 0:
        raise ValueError("history_len must be non-negative")
    rows: list[list[float]] = []
    for candidate in candidates:
        if isinstance(candidate.item_id, bool) or not isinstance(candidate.item_id, int):
            raise ValueError("candidate item_id must be an integer")
        item_id = candidate.item_id
        if item_id < 0 or item_id >= n_items:
            raise ValueError("candidate item_id must be inside the catalog")
        scores = {
            str(source): _finite_score(value, f"source score {source!r}")
            for source, value in candidate.source_scores.items()
        }
        item_item = scores.get("item_item", 0.0)
        transition = scores.get("transition", 0.0)
        two_tower = scores.get("two_tower", 0.0)
        content = scores.get("content", 0.0)
        present = [name for name, value in scores.items() if value > 0.0]
        rows.append(
            [
                math.log1p(float(popularity[item_id])),
                math.log1p(float(time_popularity[item_id])),
                item_item,
                transition,
                two_tower,
                content,
                1.0 if item_item > 0.0 else 0.0,
                1.0 if transition > 0.0 else 0.0,
                1.0 if two_tower > 0.0 else 0.0,
                1.0 if scores.get("popularity", 0.0) > 0.0 else 0.0,
                float(len(present)),
                math.log1p(float(degrees[item_id])),
                math.log1p(float(int(history_len))),
            ]
        )
    if not rows:
        return np.zeros((0, len(RANKING_FEATURE_NAMES)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


@runtime_checkable
class Ranker(Protocol):
    """Common inference contract for ranking models."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def feature_names(self) -> tuple[str, ...]: ...

    def score(self, features: np.ndarray) -> np.ndarray: ...

    def to_dict(self) -> dict[str, Any]: ...


def _validate_feature_matrix(features: np.ndarray, feature_names: tuple[str, ...]) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names):
        raise ValueError(f"features must have shape (n, {len(feature_names)})")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("features must be finite")
    return matrix


# Booster adapters may be fitted with an extended/benchmark feature schema. The
# canonical schema keeps its original version label; any other valid feature-name
# tuple is serialized under this explicit custom-schema version so to_dict() /
# from_dict() round-trips without weakening canonical schema validation.
_CUSTOM_FEATURE_VERSION = "custom-feature-schema"


def _serialized_feature_version(feature_names: tuple[str, ...]) -> str:
    return (
        RANKING_FEATURE_VERSION
        if tuple(feature_names) == RANKING_FEATURE_NAMES
        else _CUSTOM_FEATURE_VERSION
    )


def _serialized_feature_names(data: Mapping[str, Any]) -> tuple[str, ...]:
    version = data.get("feature_version")
    raw_names = data.get("feature_names")
    if (
        not isinstance(raw_names, list)
        or not raw_names
        or not all(isinstance(name, str) and name.strip() for name in raw_names)
    ):
        raise ValueError("serialized ranker feature names are invalid")
    names = tuple(str(name) for name in raw_names)
    if len(set(names)) != len(names):
        raise ValueError("serialized ranker feature names must be unique")
    if version == RANKING_FEATURE_VERSION:
        if names != RANKING_FEATURE_NAMES:
            raise ValueError("serialized ranker feature names do not match the schema")
    elif version == _CUSTOM_FEATURE_VERSION:
        pass
    else:
        raise ValueError("serialized ranker feature version is not supported")
    return names


@dataclass(frozen=True)
class LogisticRanker:
    """L2-regularized logistic ranker with standardized features (pure NumPy)."""

    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    bias: float
    means: tuple[float, ...]
    scales: tuple[float, ...]
    model_version: str = "logistic-ranker-v1"
    training_rows: int = 0
    l2: float = 1.0

    @property
    def name(self) -> str:
        return "logistic"

    @property
    def version(self) -> str:
        return self.model_version

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: Sequence[float] | np.ndarray,
        *,
        feature_names: tuple[str, ...] = RANKING_FEATURE_NAMES,
        l2: float = 1.0,
        max_iter: int = 100,
        tol: float = 1e-8,
        model_version: str = "logistic-ranker-v1",
    ) -> LogisticRanker:
        """Fit binary logistic probabilities with deterministic Newton steps."""
        matrix = _validate_feature_matrix(features, feature_names)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        if matrix.shape[0] == 0 or len(y) != matrix.shape[0]:
            raise ValueError("features and labels must share a non-empty row count")
        if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("labels must be finite values in [0, 1]")
        if not np.isfinite(l2) or l2 < 0.0:
            raise ValueError("l2 must be finite and non-negative")
        if isinstance(max_iter, bool) or int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("tol must be positive and finite")
        means = matrix.mean(axis=0)
        scales = matrix.std(axis=0)
        scales = np.where(scales > 1e-12, scales, 1.0)
        standardized = (matrix - means) / scales
        design = np.column_stack([standardized, np.ones(len(y))])
        beta = np.zeros(design.shape[1], dtype=np.float64)
        reg = np.diag([float(l2)] * design.shape[1])
        reg[-1, -1] = 0.0
        for _ in range(int(max_iter)):
            logits = np.clip(design @ beta, -40.0, 40.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            gradient = design.T @ (probs - y) + reg @ beta
            weights = np.maximum(probs * (1.0 - probs), 1e-9)
            hessian = design.T @ (design * weights[:, None]) + reg + 1e-8 * np.eye(len(beta))
            step = np.linalg.solve(hessian, gradient)
            beta = beta - step
            if float(np.max(np.abs(step))) < float(tol):
                break
        return cls(
            feature_names=tuple(feature_names),
            weights=tuple(float(v) for v in beta[:-1]),
            bias=float(beta[-1]),
            means=tuple(float(v) for v in means),
            scales=tuple(float(v) for v in scales),
            model_version=model_version,
            training_rows=int(len(y)),
            l2=float(l2),
        )

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return logistic probabilities in [0, 1] for a feature matrix."""
        matrix = _validate_feature_matrix(features, self.feature_names)
        if len(self.weights) != matrix.shape[1]:
            raise ValueError("model weights do not match the feature schema")
        means = np.asarray(self.means, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        if np.any(scales <= 0.0):
            raise ValueError("model scales must be positive")
        standardized = (matrix - means) / scales
        logits = standardized @ np.asarray(self.weights, dtype=np.float64) + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters and schema metadata."""
        return {
            "kind": "logistic",
            "model_version": self.model_version,
            "feature_version": RANKING_FEATURE_VERSION,
            "feature_names": list(self.feature_names),
            "weights": list(self.weights),
            "bias": self.bias,
            "means": list(self.means),
            "scales": list(self.scales),
            "training_rows": self.training_rows,
            "l2": self.l2,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogisticRanker:
        """Rebuild a logistic ranker after validating schema and numeric arrays."""
        if data.get("kind") != "logistic":
            raise ValueError("serialized ranker kind must be 'logistic'")
        if data.get("feature_version") != RANKING_FEATURE_VERSION:
            raise ValueError("serialized ranker feature version is not supported")
        raw_names = data.get("feature_names")
        if not isinstance(raw_names, list) or tuple(str(x) for x in raw_names) != (
            RANKING_FEATURE_NAMES
        ):
            raise ValueError("serialized ranker feature names do not match the schema")
        weights = np.asarray(data.get("weights", []), dtype=np.float64)
        means = np.asarray(data.get("means", []), dtype=np.float64)
        scales = np.asarray(data.get("scales", []), dtype=np.float64)
        n_features = len(RANKING_FEATURE_NAMES)
        for name, array in (("weights", weights), ("means", means), ("scales", scales)):
            if array.shape != (n_features,) or not np.all(np.isfinite(array)):
                raise ValueError(f"serialized {name} must have {n_features} finite values")
        if np.any(scales <= 0.0):
            raise ValueError("serialized scales must be positive")
        bias = float(data.get("bias", float("nan")))
        if not math.isfinite(bias):
            raise ValueError("serialized bias must be finite")
        l2 = float(data.get("l2", 1.0))
        if not math.isfinite(l2) or l2 < 0.0:
            raise ValueError("serialized l2 must be non-negative")
        return cls(
            feature_names=tuple(RANKING_FEATURE_NAMES),
            weights=tuple(float(v) for v in weights),
            bias=bias,
            means=tuple(float(v) for v in means),
            scales=tuple(float(v) for v in scales),
            model_version=str(data.get("model_version", "logistic-ranker-v1")),
            training_rows=int(data.get("training_rows", 0)),
            l2=l2,
        )


@lru_cache(maxsize=8)
def _cached_booster(model_str: str) -> Any:
    """Parse one booster string per model version; boosters are read-only here."""
    lightgbm = LightGBMRanker._load_backend()
    return lightgbm.Booster(model_str=model_str)


@dataclass(frozen=True)
class LightGBMRanker:
    """Optional LightGBM LambdaRank adapter serialized as a booster string."""

    feature_names: tuple[str, ...]
    model_str: str
    model_version: str
    training_rows: int
    training_groups: int
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "lightgbm_lambdarank"

    @property
    def version(self) -> str:
        return self.model_version

    @staticmethod
    def _load_backend() -> Any:
        try:
            import lightgbm
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RankerUnavailableError(
                "LightGBM ranking requires the optional 'lightgbm' package"
            ) from exc
        return lightgbm

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: Sequence[float] | np.ndarray,
        group_sizes: Sequence[int] | np.ndarray,
        *,
        feature_names: tuple[str, ...] = RANKING_FEATURE_NAMES,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 5,
        reg_lambda: float = 1.0,
        max_depth: int | None = None,
        seed: int = 42,
        model_version: str = "lightgbm-lambdarank-v1",
    ) -> LightGBMRanker:
        """Fit a LambdaRank booster with deterministic CPU settings."""
        lightgbm = cls._load_backend()
        matrix = _validate_feature_matrix(features, feature_names)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        groups = np.asarray(group_sizes, dtype=np.int64).reshape(-1)
        if matrix.shape[0] == 0 or len(y) != matrix.shape[0] or len(groups) == 0:
            raise ValueError("features, labels and groups must be non-empty and aligned")
        if int(groups.sum()) != matrix.shape[0] or np.any(groups <= 0):
            raise ValueError("group_sizes must be positive and sum to the number of rows")
        if not np.all(np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError("labels must be finite non-negative relevance grades")
        if isinstance(n_estimators, bool) or int(n_estimators) < 1:
            raise ValueError("n_estimators must be >= 1")
        if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        if max_depth is not None and (isinstance(max_depth, bool) or int(max_depth) < 1):
            raise ValueError("max_depth must be >= 1 when provided")
        params: dict[str, Any] = {
            "objective": "lambdarank",
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
            "reg_lambda": float(reg_lambda),
            "random_state": int(seed),
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": 1,
            "verbose": -1,
        }
        if max_depth is not None:
            params["max_depth"] = int(max_depth)
        model = lightgbm.LGBMRanker(**params)
        model.fit(matrix, y, group=groups.tolist())
        booster = model.booster_
        return cls(
            feature_names=tuple(feature_names),
            model_str=booster.model_to_string(),
            model_version=model_version,
            training_rows=int(matrix.shape[0]),
            training_groups=int(len(groups)),
            params=params,
        )

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return LambdaRank scores for a feature matrix."""
        matrix = _validate_feature_matrix(features, self.feature_names)
        if matrix.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        lightgbm = self._load_backend()
        del lightgbm
        booster = _cached_booster(self.model_str)
        prediction = np.asarray(booster.predict(matrix), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(prediction)):
            raise ValueError("LightGBM returned non-finite scores")
        return prediction

    def to_dict(self) -> dict[str, Any]:
        """Serialize booster text, parameters and schema metadata."""
        return {
            "kind": "lightgbm_lambdarank",
            "model_version": self.model_version,
            "feature_version": _serialized_feature_version(self.feature_names),
            "feature_names": list(self.feature_names),
            "model_str": self.model_str,
            "training_rows": self.training_rows,
            "training_groups": self.training_groups,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LightGBMRanker:
        """Rebuild a LightGBM ranker after validating schema metadata."""
        if data.get("kind") != "lightgbm_lambdarank":
            raise ValueError("serialized ranker kind must be 'lightgbm_lambdarank'")
        feature_names = _serialized_feature_names(data)
        model_str = data.get("model_str")
        if not isinstance(model_str, str) or not model_str.strip():
            raise ValueError("serialized LightGBM model_str is required")
        params = data.get("params", {})
        if not isinstance(params, Mapping):
            raise ValueError("serialized LightGBM params must be an object")
        return cls(
            feature_names=feature_names,
            model_str=model_str,
            model_version=str(data.get("model_version", "lightgbm-lambdarank-v1")),
            training_rows=int(data.get("training_rows", 0)),
            training_groups=int(data.get("training_groups", 0)),
            params=dict(params),
        )


@lru_cache(maxsize=8)
def _cached_xgb_booster(model_b64: str) -> Any:
    """Parse one XGBoost booster JSON blob; boosters are read-only here."""
    xgboost = XGBRanker._load_backend()
    booster = xgboost.Booster()
    booster.load_model(bytearray(base64.b64decode(model_b64.encode("ascii"))))
    return booster


@dataclass(frozen=True)
class XGBRanker:
    """Optional XGBoost histogram GBDT ranker adapter (``tree_method='hist'``).

    The adapter trains ``rank:ndcg`` with histogram tree construction, single-thread
    deterministic CPU settings, serializes the booster as base64-encoded JSON, and
    validates feature schema parity on load like the other rankers.
    """

    feature_names: tuple[str, ...]
    model_b64: str
    model_version: str
    training_rows: int
    training_groups: int
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "xgboost_ranker"

    @property
    def version(self) -> str:
        return self.model_version

    @staticmethod
    def _load_backend() -> Any:
        try:
            import xgboost
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RankerUnavailableError(
                "XGBoost ranking requires the optional 'xgboost' package"
            ) from exc
        return xgboost

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: Sequence[float] | np.ndarray,
        group_sizes: Sequence[int] | np.ndarray,
        *,
        feature_names: tuple[str, ...] = RANKING_FEATURE_NAMES,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        min_child_weight: float = 5.0,
        reg_lambda: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        seed: int = 42,
        tree_method: str = "hist",
        model_version: str = "xgboost-ranker-v1",
    ) -> XGBRanker:
        """Fit a regularized LambdaMART-style pointwise/grouped XGBoost ranker."""
        if tree_method != "hist":
            raise ValueError("XGBRanker supports only tree_method='hist'")
        xgboost = cls._load_backend()
        matrix = _validate_feature_matrix(features, feature_names)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        groups = np.asarray(group_sizes, dtype=np.int64).reshape(-1)
        if matrix.shape[0] == 0 or len(y) != matrix.shape[0] or len(groups) == 0:
            raise ValueError("features, labels and groups must be non-empty and aligned")
        if int(groups.sum()) != matrix.shape[0] or np.any(groups <= 0):
            raise ValueError("group_sizes must be positive and sum to the number of rows")
        if not np.all(np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError("labels must be finite non-negative relevance grades")
        if isinstance(n_estimators, bool) or int(n_estimators) < 1:
            raise ValueError("n_estimators must be >= 1")
        if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if isinstance(max_depth, bool) or int(max_depth) < 1:
            raise ValueError("max_depth must be >= 1")
        if not np.isfinite(min_child_weight) or float(min_child_weight) < 0.0:
            raise ValueError("min_child_weight must be finite and non-negative")
        if not np.isfinite(reg_lambda) or float(reg_lambda) < 0.0:
            raise ValueError("reg_lambda must be finite and non-negative")
        for name, value in (("subsample", subsample), ("colsample_bytree", colsample_bytree)):
            if not np.isfinite(value) or not 0.0 < float(value) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        params: dict[str, Any] = {
            "objective": "rank:ndcg",
            "tree_method": "hist",
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "max_depth": int(max_depth),
            "min_child_weight": float(min_child_weight),
            "reg_lambda": float(reg_lambda),
            "subsample": float(subsample),
            "colsample_bytree": float(colsample_bytree),
            "random_state": int(seed),
            "n_jobs": 1,
            "verbosity": 0,
        }
        model = xgboost.XGBRanker(**params)
        model.fit(matrix, y, group=groups)
        raw = model.get_booster().save_raw(raw_format="json")
        model_b64 = base64.b64encode(bytes(raw)).decode("ascii")
        return cls(
            feature_names=tuple(feature_names),
            model_b64=model_b64,
            model_version=model_version,
            training_rows=int(matrix.shape[0]),
            training_groups=int(len(groups)),
            params=params,
        )

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return XGBoost ranking scores for a feature matrix."""
        matrix = _validate_feature_matrix(features, self.feature_names)
        if matrix.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        xgboost = self._load_backend()
        booster = _cached_xgb_booster(self.model_b64)
        prediction = np.asarray(booster.predict(xgboost.DMatrix(matrix)), dtype=np.float64).reshape(
            -1
        )
        if not np.all(np.isfinite(prediction)):
            raise ValueError("XGBoost returned non-finite scores")
        return prediction

    def to_dict(self) -> dict[str, Any]:
        """Serialize booster JSON, parameters and schema metadata."""
        return {
            "kind": "xgboost_ranker",
            "model_version": self.model_version,
            "feature_version": _serialized_feature_version(self.feature_names),
            "feature_names": list(self.feature_names),
            "model_b64": self.model_b64,
            "training_rows": self.training_rows,
            "training_groups": self.training_groups,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> XGBRanker:
        """Rebuild an XGBoost ranker after validating schema metadata."""
        if data.get("kind") != "xgboost_ranker":
            raise ValueError("serialized ranker kind must be 'xgboost_ranker'")
        feature_names = _serialized_feature_names(data)
        model_b64 = data.get("model_b64")
        if not isinstance(model_b64, str) or not model_b64.strip():
            raise ValueError("serialized XGBoost model_b64 is required")
        params = data.get("params", {})
        if not isinstance(params, Mapping):
            raise ValueError("serialized XGBoost params must be an object")
        return cls(
            feature_names=feature_names,
            model_b64=model_b64,
            model_version=str(data.get("model_version", "xgboost-ranker-v1")),
            training_rows=int(data.get("training_rows", 0)),
            training_groups=int(data.get("training_groups", 0)),
            params=dict(params),
        )


def _ranking_metrics_for_group(
    ranked_items: Sequence[int], relevance: Mapping[int, float], k: int
) -> dict[str, float]:
    top = list(ranked_items[:k])
    labels = [max(0.0, float(relevance.get(item, 0.0))) for item in top]
    total_relevant = sum(1 for value in relevance.values() if value > 0.0)
    dcg = sum(label / math.log2(position + 2.0) for position, label in enumerate(labels))
    ideal = sorted((max(0.0, float(v)) for v in relevance.values()), reverse=True)[:k]
    idcg = sum(label / math.log2(position + 2.0) for position, label in enumerate(ideal))
    hits = [1 if label > 0.0 else 0 for label in labels]
    precision_sum = 0.0
    hit_count = 0
    for index, hit in enumerate(hits, start=1):
        if hit:
            hit_count += 1
            precision_sum += hit_count / index
    first_hit = next((index for index, hit in enumerate(hits, start=1) if hit), None)
    return {
        "ndcg": float(dcg / idcg) if idcg > 0.0 else 0.0,
        "mrr": float(1.0 / first_hit) if first_hit is not None else 0.0,
        "map": float(precision_sum / total_relevant) if total_relevant else 0.0,
        "recall": float(hit_count / total_relevant) if total_relevant else 0.0,
        "hit_rate": 1.0 if hit_count > 0 else 0.0,
    }


def evaluate_ranker(
    ranker: Ranker,
    feature_groups: Sequence[np.ndarray],
    candidate_groups: Sequence[Sequence[int]],
    relevance_groups: Sequence[Mapping[int, float]],
    *,
    k: int = 10,
) -> dict[str, float]:
    """Score identical candidate sets and return macro-averaged ranking metrics."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not (len(feature_groups) == len(candidate_groups) == len(relevance_groups)):
        raise ValueError("feature, candidate and relevance groups must be aligned")
    if not feature_groups:
        raise ValueError("at least one evaluation group is required")
    totals: dict[str, list[float]] = {
        "ndcg": [],
        "mrr": [],
        "map": [],
        "recall": [],
        "hit_rate": [],
    }
    matrices: list[np.ndarray] = []
    validated: list[tuple[list[int], Mapping[int, float], int, int]] = []
    offset = 0
    for features, candidates, relevance in zip(
        feature_groups, candidate_groups, relevance_groups, strict=True
    ):
        candidate_list = [int(item) for item in candidates]
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != len(candidate_list):
            raise ValueError("candidate ids must match feature rows")
        if not candidate_list:
            validated.append((candidate_list, relevance, 0, 0))
            continue
        if len(set(candidate_list)) != len(candidate_list):
            raise ValueError("candidate ids must be unique per group")
        matrices.append(matrix)
        validated.append((candidate_list, relevance, offset, offset + len(candidate_list)))
        offset += len(candidate_list)
    all_scores = (
        np.asarray(ranker.score(np.vstack(matrices)), dtype=np.float64).reshape(-1)
        if matrices
        else np.zeros(0, dtype=np.float64)
    )
    if len(all_scores) != offset:
        raise ValueError("ranker returned the wrong number of scores")
    for candidate_list, relevance, start, stop in validated:
        if not candidate_list:
            for values in totals.values():
                values.append(0.0)
            continue
        scores = all_scores[start:stop]
        order = sorted(
            range(len(candidate_list)), key=lambda index: (-scores[index], candidate_list[index])
        )
        ranked = [candidate_list[index] for index in order]
        metrics = _ranking_metrics_for_group(ranked, relevance, k)
        for name, value in metrics.items():
            totals[name].append(value)
    return {f"{name}@{k}": float(sum(values) / len(values)) for name, values in totals.items()}
