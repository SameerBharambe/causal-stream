"""Self-describing, deterministic model artifacts for offline and live ranking models.

Two model families are supported:

* ``dcnv2_mmoe``: the offline PyTorch ``TwoTowerMMoERanker``. Its weights are exported
  into a portable artifact and can be evaluated in pure NumPy with numerical parity
  against the PyTorch forward pass. The same artifact can rebuild the PyTorch module.
* ``numpy_serving_reranker``: the live NumPy two-stage causal reranker. The artifact
  stores the deterministic scoring weights and serving configuration so an approved
  policy version can bind to an exact, verifiable artifact digest.

The on-disk format is a deterministic zip archive (fixed timestamps, sorted entries)
with ``manifest.json`` and one ``weights/<name>.npy`` entry per tensor. Pickle loading
is disabled. ``artifact_digest`` is the SHA-256 of the canonical manifest with the
digest field removed; the manifest also records ``weights_digest`` and per-tensor
SHA-256 digests, so changing either weights or metadata fails verification.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from .recsys_ranker import RankedItem

ARTIFACT_FORMAT = "causalstream.model_artifact"
ARTIFACT_FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_ARTIFACT_ENTRIES = 512
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


class ModelArtifactError(ValueError):
    """Base error for malformed, incompatible or corrupted model artifacts."""


class ArtifactIntegrityError(ModelArtifactError):
    """Raised when an artifact digest or tensor layout is invalid."""


class ArtifactCompatibilityError(ModelArtifactError):
    """Raised when an artifact does not match the requested model or feature schema."""


@dataclass(frozen=True)
class ModelArtifact:
    """Verified model manifest plus named NumPy weight arrays."""

    manifest: dict[str, Any]
    weights: dict[str, np.ndarray]

    @property
    def artifact_digest(self) -> str:
        """Return the SHA-256 content digest of this artifact."""
        return str(self.manifest["artifact_digest"])

    @property
    def model_version(self) -> str:
        """Return the model version recorded in the manifest."""
        return str(self.manifest["model_version"])

    @property
    def model_family(self) -> str:
        """Return the artifact model family identifier."""
        return str(self.manifest["model_family"])

    @property
    def feature_schema(self) -> dict[str, Any]:
        """Return a copy of the ordered feature schema."""
        return json.loads(json.dumps(self.manifest["feature_schema"]))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _normalized_array(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in {"f", "i", "u"}:
        raise ArtifactIntegrityError("artifact tensors must be numeric arrays")
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ArtifactIntegrityError("artifact tensors must contain finite values")
    if arr.dtype.kind == "f":
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    else:
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(arr)


def _tensor_sha256(name: str, arr: np.ndarray) -> str:
    normalized = _normalized_array(arr)
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(normalized.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(_canonical_json(list(normalized.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(normalized.tobytes(order="C"))
    return digest.hexdigest()


def _weights_digest(weights: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_tensor_sha256(name, weights[name]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _artifact_digest(manifest: Mapping[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key != "artifact_digest"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _tensor_specs(weights: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for name in sorted(weights):
        arr = _normalized_array(weights[name])
        specs.append(
            {
                "name": name,
                "dtype": arr.dtype.str,
                "shape": [int(size) for size in arr.shape],
                "sha256": _tensor_sha256(name, arr),
            }
        )
    return specs


def _default_feature_schema(feature_count: int, prefix: str) -> dict[str, Any]:
    return {
        "version": 1,
        "embedding_fields": [f"{prefix}_{index}" for index in range(feature_count)],
        "embedding_dim": int(feature_count),
    }


def _validate_feature_schema(schema: Any, *, expected_dim: int) -> None:
    if not isinstance(schema, dict):
        raise ArtifactIntegrityError("feature_schema must be an object")
    if schema.get("version") != 1:
        raise ArtifactIntegrityError("unsupported feature_schema version")
    count = schema.get("embedding_dim")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ArtifactIntegrityError("feature_schema.embedding_dim must be a positive integer")
    if count != expected_dim:
        raise ArtifactIntegrityError(
            f"feature_schema embedding_dim {count} does not match model dimension {expected_dim}"
        )
    fields = schema.get("embedding_fields")
    if (
        not isinstance(fields, list)
        or len(fields) != count
        or any(not isinstance(name, str) or not name.strip() for name in fields)
    ):
        raise ArtifactIntegrityError(
            "feature_schema.embedding_fields must contain one non-empty name per dimension"
        )
    if len(set(fields)) != len(fields):
        raise ArtifactIntegrityError("feature_schema.embedding_fields must be unique")


def _ordered_feature_names(
    feature_names: Sequence[str] | None, *, expected_dim: int, prefix: str
) -> list[str]:
    if feature_names is None:
        return [f"{prefix}_{index}" for index in range(expected_dim)]
    names = [str(name) for name in feature_names]
    if len(names) != expected_dim:
        raise ModelArtifactError(f"expected {expected_dim} feature names, received {len(names)}")
    if any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ModelArtifactError("feature names must be non-empty and unique")
    return names


def _dcnv2_expected_shapes(
    feat_dim: int, emb_dim: int, n_experts: int
) -> dict[str, tuple[int, ...]]:
    base_dim = feat_dim * 2 + emb_dim * 3
    shapes: dict[str, tuple[int, ...]] = {
        "user_tower.0.weight": (32, feat_dim),
        "user_tower.0.bias": (32,),
        "user_tower.2.weight": (emb_dim, 32),
        "user_tower.2.bias": (emb_dim,),
        "item_tower.0.weight": (32, feat_dim),
        "item_tower.0.bias": (32,),
        "item_tower.2.weight": (emb_dim, 32),
        "item_tower.2.bias": (emb_dim,),
        "cross_w.weight": (base_dim, base_dim),
        "cross_w.bias": (base_dim,),
        "gate_ctr.weight": (n_experts, base_dim),
        "gate_ctr.bias": (n_experts,),
        "gate_uplift.weight": (n_experts, base_dim),
        "gate_uplift.bias": (n_experts,),
        "head_ctr.weight": (1, 24),
        "head_ctr.bias": (1,),
        "head_uplift.weight": (1, 24),
        "head_uplift.bias": (1,),
    }
    for expert in range(n_experts):
        shapes[f"experts.{expert}.0.weight"] = (48, base_dim)
        shapes[f"experts.{expert}.0.bias"] = (48,)
        shapes[f"experts.{expert}.2.weight"] = (24, 48)
        shapes[f"experts.{expert}.2.bias"] = (24,)
    return shapes


def _validate_architecture(manifest: Mapping[str, Any], weights: Mapping[str, np.ndarray]) -> None:
    family = manifest.get("model_family")
    architecture = manifest.get("architecture")
    config = manifest.get("config")
    if not isinstance(architecture, dict) or not isinstance(config, dict):
        raise ArtifactIntegrityError("architecture and config must be objects")
    if family == "dcnv2_mmoe":
        if architecture.get("name") != "TwoTowerMMoERanker":
            raise ArtifactIntegrityError("dcnv2_mmoe architecture name is invalid")
        feat_dim = config.get("feat_dim")
        emb_dim = config.get("emb_dim")
        n_experts = config.get("n_experts")
        for field_name, value in (
            ("feat_dim", feat_dim),
            ("emb_dim", emb_dim),
            ("n_experts", n_experts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ArtifactIntegrityError(f"config.{field_name} must be a positive integer")
        temperature = config.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) <= 0.0
        ):
            raise ArtifactIntegrityError("config.temperature must be finite and positive")
        feat_dim_i = cast(int, feat_dim)
        emb_dim_i = cast(int, emb_dim)
        n_experts_i = cast(int, n_experts)
        expected_base = feat_dim_i * 2 + emb_dim_i * 3
        if architecture.get("base_dim") != expected_base or config.get("base_dim") != expected_base:
            raise ArtifactIntegrityError("base_dim does not match feat_dim/emb_dim configuration")
        expected_shapes = _dcnv2_expected_shapes(feat_dim_i, emb_dim_i, n_experts_i)
        if set(weights) != set(expected_shapes):
            missing = sorted(set(expected_shapes) - set(weights))
            extra = sorted(set(weights) - set(expected_shapes))
            raise ArtifactIntegrityError(
                f"weight tensor keys do not match architecture (missing={missing}, extra={extra})"
            )
        for name, expected_shape in expected_shapes.items():
            if tuple(weights[name].shape) != expected_shape:
                raise ArtifactIntegrityError(
                    f"weight {name!r} shape {tuple(weights[name].shape)} != {expected_shape}"
                )
        _validate_feature_schema(manifest.get("feature_schema"), expected_dim=feat_dim_i)
        schema = manifest["feature_schema"]
        if schema.get("user_fields") != schema.get("embedding_fields") or schema.get(
            "item_fields"
        ) != schema.get("embedding_fields"):
            raise ArtifactIntegrityError("dcnv2_mmoe user/item feature order must match")
        return
    if family == "numpy_serving_reranker":
        if architecture.get("name") != "TwoStageCausalRanker":
            raise ArtifactIntegrityError("numpy_serving_reranker architecture name is invalid")
        embedding_dim = config.get("embedding_dim")
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ArtifactIntegrityError("config.embedding_dim must be a positive integer")
        if set(weights) != {"ctr_weights"}:
            raise ArtifactIntegrityError("numpy_serving_reranker must contain only ctr_weights")
        if tuple(weights["ctr_weights"].shape) != (embedding_dim,):
            raise ArtifactIntegrityError("ctr_weights shape must equal (embedding_dim,)")
        if weights["ctr_weights"].dtype.kind != "f" or not np.all(
            np.isfinite(weights["ctr_weights"])
        ):
            raise ArtifactIntegrityError("ctr_weights must be finite floating point values")
        eps = config.get("normalization_eps")
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(float(eps))
            or float(eps) <= 0.0
        ):
            raise ArtifactIntegrityError("config.normalization_eps must be finite and positive")
        for field_name, lower, upper in (
            ("default_uplift_lambda", 0.0, 1.0),
            ("default_mmr_diversity", 0.0, None),
        ):
            value = config.get(field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < lower
                or (upper is not None and float(value) > upper)
            ):
                raise ArtifactIntegrityError(f"config.{field_name} is outside its valid range")
        top_k = config.get("default_top_k_retrieve")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ArtifactIntegrityError("config.default_top_k_retrieve must be a positive integer")
        rounding = config.get("round_digits")
        if isinstance(rounding, bool) or not isinstance(rounding, int) or rounding < 0:
            raise ArtifactIntegrityError("config.round_digits must be a non-negative integer")
        _validate_feature_schema(manifest.get("feature_schema"), expected_dim=embedding_dim)
        return
    raise ArtifactIntegrityError(f"unsupported model_family {family!r}")


def verify_artifact(artifact: ModelArtifact) -> None:
    """Verify manifest schema, tensor layout, weight digest and artifact digest."""
    manifest = artifact.manifest
    if not isinstance(manifest, dict):
        raise ArtifactIntegrityError("manifest must be an object")
    if manifest.get("format") != ARTIFACT_FORMAT:
        raise ArtifactIntegrityError("manifest format is not a CausalStream model artifact")
    if manifest.get("format_version") != ARTIFACT_FORMAT_VERSION:
        raise ArtifactIntegrityError(
            f"unsupported artifact format_version {manifest.get('format_version')!r}"
        )
    if (
        not isinstance(manifest.get("model_version"), str)
        or not manifest["model_version"].strip()
        or len(manifest["model_version"]) > 128
    ):
        raise ArtifactIntegrityError("model_version must be a non-empty string (max 128 chars)")
    if not isinstance(artifact.weights, Mapping) or not artifact.weights:
        raise ArtifactIntegrityError("artifact must include at least one weight tensor")
    for name, value in artifact.weights.items():
        if not isinstance(name, str) or not name:
            raise ArtifactIntegrityError("weight tensor names must be non-empty strings")
        _normalized_array(value)
    _validate_architecture(manifest, artifact.weights)
    expected_specs = _tensor_specs(artifact.weights)
    if manifest.get("tensors") != expected_specs:
        raise ArtifactIntegrityError("manifest tensor metadata does not match artifact weights")
    expected_weights_digest = _weights_digest(artifact.weights)
    if manifest.get("weights_digest") != expected_weights_digest:
        raise ArtifactIntegrityError("weights_digest verification failed")
    expected_artifact_digest = _artifact_digest(manifest)
    if manifest.get("artifact_digest") != expected_artifact_digest:
        raise ArtifactIntegrityError("artifact_digest verification failed")
    if manifest.get("runtime") != "numpy":
        raise ArtifactIntegrityError("artifact runtime must be 'numpy'")
    if not isinstance(manifest.get("architecture"), dict) or not isinstance(
        manifest.get("config"), dict
    ):
        raise ArtifactIntegrityError("architecture and config must be objects")


def _build_artifact(
    *,
    model_family: str,
    architecture: dict[str, Any],
    config: dict[str, Any],
    feature_schema: dict[str, Any],
    model_version: str,
    source_runtime: str,
    weights: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any] | None,
) -> ModelArtifact:
    normalized_weights = {
        str(name): _normalized_array(value) for name, value in sorted(weights.items())
    }
    try:
        clean_metadata = json.loads(json.dumps(dict(metadata or {}), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ModelArtifactError("metadata must be finite JSON-serializable data") from exc
    manifest: dict[str, Any] = {
        "format": ARTIFACT_FORMAT,
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_family": model_family,
        "model_version": str(model_version).strip(),
        "architecture": architecture,
        "config": config,
        "feature_schema": feature_schema,
        "runtime": "numpy",
        "source_runtime": source_runtime,
        "supported_runtimes": ["numpy", "pytorch"] if model_family == "dcnv2_mmoe" else ["numpy"],
        "tensors": _tensor_specs(normalized_weights),
        "weights_digest": _weights_digest(normalized_weights),
        "metadata": clean_metadata,
    }
    if not manifest["model_version"]:
        raise ModelArtifactError("model_version must not be empty")
    manifest["artifact_digest"] = _artifact_digest(manifest)
    artifact = ModelArtifact(manifest=manifest, weights=normalized_weights)
    verify_artifact(artifact)
    return artifact


def export_dcnv2_mmoe(
    model: Any,
    *,
    model_version: str = "0.2.0",
    feature_names: Sequence[str] | None = None,
    temperature: float = 1.0,
    metadata: Mapping[str, Any] | None = None,
) -> ModelArtifact:
    """Export a PyTorch ``TwoTowerMMoERanker`` into a portable NumPy artifact."""
    if not all(hasattr(model, attr) for attr in ("feat_dim", "emb_dim", "n_experts", "state_dict")):
        raise ModelArtifactError("model must expose feat_dim, emb_dim, n_experts and state_dict")
    feat_dim = int(model.feat_dim)
    emb_dim = int(model.emb_dim)
    n_experts = int(model.n_experts)
    if feat_dim <= 0 or emb_dim <= 0 or n_experts <= 0:
        raise ModelArtifactError("model dimensions must be positive")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ModelArtifactError("temperature must be finite and positive")
    names = _ordered_feature_names(feature_names, expected_dim=feat_dim, prefix="feature")
    state = model.state_dict()
    expected_shapes = _dcnv2_expected_shapes(feat_dim, emb_dim, n_experts)
    if set(state) != set(expected_shapes):
        raise ModelArtifactError("model state_dict keys do not match the DCNv2-MMoE architecture")
    weights: dict[str, np.ndarray] = {}
    for name in sorted(state):
        tensor = state[name]
        arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
        arr = np.asarray(arr, dtype=np.float32)
        if tuple(arr.shape) != expected_shapes[name]:
            raise ModelArtifactError(f"state_dict tensor {name!r} has an unexpected shape")
        weights[name] = arr
    architecture = {
        "name": "TwoTowerMMoERanker",
        "base_dim": feat_dim * 2 + emb_dim * 3,
        "layers": [
            "user_tower: Linear(feat_dim,32)-SiLU-Linear(32,emb_dim)-L2Normalize",
            "item_tower: Linear(feat_dim,32)-SiLU-Linear(32,emb_dim)-L2Normalize",
            "cross: x0 * tanh(Linear(base_dim,base_dim)(x0)) + x0",
            f"experts: {n_experts} x Linear(base_dim,48)-SiLU-Linear(48,24)-SiLU",
            "gates: softmax(Linear(base_dim,n_experts)) per task",
            "heads: Linear(24,1) for CTR logit and uplift",
            "ctr_probability: sigmoid(ctr_logit / temperature)",
        ],
    }
    feature_schema = {
        "version": 1,
        "embedding_dim": feat_dim,
        "embedding_fields": names,
        "user_fields": list(names),
        "item_fields": list(names),
    }
    config = {
        "feat_dim": feat_dim,
        "emb_dim": emb_dim,
        "n_experts": n_experts,
        "base_dim": feat_dim * 2 + emb_dim * 3,
        "temperature": float(temperature),
        "normalization_eps": 1e-12,
    }
    return _build_artifact(
        model_family="dcnv2_mmoe",
        architecture=architecture,
        config=config,
        feature_schema=feature_schema,
        model_version=model_version,
        source_runtime="pytorch",
        weights=weights,
        metadata=metadata,
    )


def export_numpy_serving_ranker(
    *,
    embedding_dim: int | None = None,
    ctr_weights: Sequence[float] | np.ndarray | None = None,
    model_version: str = "0.2.0",
    feature_names: Sequence[str] | None = None,
    default_uplift_lambda: float = 0.35,
    default_mmr_diversity: float = 0.15,
    default_top_k_retrieve: int = 100,
    normalization_eps: float = 1e-8,
    round_digits: int = 4,
    metadata: Mapping[str, Any] | None = None,
) -> ModelArtifact:
    """Export the live NumPy two-stage causal reranker configuration and weights."""
    if ctr_weights is not None:
        weights_array = np.asarray(ctr_weights, dtype=np.float64).reshape(-1)
        if weights_array.size == 0 or not np.all(np.isfinite(weights_array)):
            raise ModelArtifactError("ctr_weights must be a non-empty finite vector")
        if embedding_dim is not None and int(embedding_dim) != len(weights_array):
            raise ModelArtifactError("embedding_dim does not match ctr_weights length")
        dim = len(weights_array)
    else:
        if embedding_dim is None or int(embedding_dim) <= 0:
            raise ModelArtifactError("embedding_dim or ctr_weights is required")
        dim = int(embedding_dim)
        weights_array = np.linspace(0.2, 0.8, dim, dtype=np.float64)
    names = _ordered_feature_names(feature_names, expected_dim=dim, prefix="embedding")
    architecture = {
        "name": "TwoStageCausalRanker",
        "algorithm": "two_stage_causal_numpy_reranker",
        "scoring": "(1-uplift_lambda)*sigmoid((l2_item * l2_user) @ ctr_weights) + uplift_lambda*uplift",
        "mmr_penalty": "max cosine similarity among already-selected items",
        "output_rounding_digits": int(round_digits),
    }
    feature_schema = {
        "version": 1,
        "embedding_dim": dim,
        "embedding_fields": names,
    }
    config = {
        "embedding_dim": dim,
        "normalization_eps": float(normalization_eps),
        "default_uplift_lambda": float(default_uplift_lambda),
        "default_mmr_diversity": float(default_mmr_diversity),
        "default_top_k_retrieve": int(default_top_k_retrieve),
        "round_digits": int(round_digits),
        "default_top_n_final": 10,
    }
    return _build_artifact(
        model_family="numpy_serving_reranker",
        architecture=architecture,
        config=config,
        feature_schema=feature_schema,
        model_version=model_version,
        source_runtime="numpy",
        weights={"ctr_weights": weights_array},
        metadata=metadata,
    )


def export_serving_ranker(
    ranker: Any,
    *,
    model_version: str = "0.2.0",
    feature_names: Sequence[str] | None = None,
    default_uplift_lambda: float = 0.35,
    default_mmr_diversity: float = 0.15,
    default_top_k_retrieve: int = 100,
    metadata: Mapping[str, Any] | None = None,
) -> ModelArtifact:
    """Export an existing ``TwoStageCausalRanker`` instance without duplicating settings."""
    if not hasattr(ranker, "ctr_weights") or not hasattr(ranker, "item_embs"):
        raise ModelArtifactError("ranker must expose ctr_weights and item_embs")
    weights = np.asarray(ranker.ctr_weights, dtype=np.float64).reshape(-1)
    dim = int(np.asarray(ranker.item_embs).shape[1])
    if len(weights) != dim:
        raise ModelArtifactError("ranker ctr_weights length must equal embedding dimension")
    return export_numpy_serving_ranker(
        embedding_dim=dim,
        ctr_weights=weights,
        model_version=model_version,
        feature_names=feature_names,
        default_uplift_lambda=default_uplift_lambda,
        default_mmr_diversity=default_mmr_diversity,
        default_top_k_retrieve=default_top_k_retrieve,
        metadata=metadata,
    )


def serialize_artifact(artifact: ModelArtifact) -> bytes:
    """Serialize a verified artifact into deterministic zip bytes."""
    verify_artifact(artifact)
    entries: list[tuple[str, bytes]] = [
        (MANIFEST_NAME, _canonical_json(artifact.manifest).encode("utf-8"))
    ]
    for name in sorted(artifact.weights):
        buf = io.BytesIO()
        np.save(buf, _normalized_array(artifact.weights[name]), allow_pickle=False)
        entries.append((f"weights/{name}.npy", buf.getvalue()))
    if len(entries) > MAX_ARTIFACT_ENTRIES:
        raise ModelArtifactError("artifact contains too many entries")
    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for entry_name, payload in entries:
            info = zipfile.ZipInfo(entry_name, date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    data = out.getvalue()
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ModelArtifactError("artifact exceeds maximum supported size")
    return data


def save_artifact(artifact: ModelArtifact, path: str | Path) -> Path:
    """Write a verified artifact to disk and return the written path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(serialize_artifact(artifact))
    return target


def _read_archive(source: str | Path | bytes) -> bytes:
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ArtifactIntegrityError("artifact exceeds maximum supported size")
    return data


def load_artifact(
    source: str | Path | bytes,
    *,
    expected_model_version: str | None = None,
    expected_model_family: str | None = None,
    expected_artifact_digest: str | None = None,
    expected_feature_names: Sequence[str] | None = None,
    expected_embedding_dim: int | None = None,
    required_runtime: str | None = None,
) -> ModelArtifact:
    """Load, verify and optionally check compatibility of a serialized artifact."""
    data = _read_archive(source)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data), mode="r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ArtifactIntegrityError("artifact is not a valid zip archive") from exc
    with archive:
        names = archive.namelist()
        if len(names) > MAX_ARTIFACT_ENTRIES:
            raise ArtifactIntegrityError("artifact contains too many entries")
        if len(names) != len(set(names)):
            raise ArtifactIntegrityError("artifact contains duplicate entries")
        if MANIFEST_NAME not in names:
            raise ArtifactIntegrityError("artifact is missing manifest.json")
        total_uncompressed = sum(info.file_size for info in archive.infolist())
        if total_uncompressed > MAX_ARTIFACT_BYTES:
            raise ArtifactIntegrityError("artifact uncompressed size exceeds the limit")
        try:
            manifest_raw = archive.read(MANIFEST_NAME)
        except (KeyError, zipfile.BadZipFile, OSError) as exc:
            raise ArtifactIntegrityError("cannot read artifact manifest") from exc
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError("artifact manifest is not valid UTF-8 JSON") from exc
        if not isinstance(manifest, dict):
            raise ArtifactIntegrityError("artifact manifest must be a JSON object")
        expected_entries: set[str] = {MANIFEST_NAME}
        weights: dict[str, np.ndarray] = {}
        for entry_name in names:
            if entry_name == MANIFEST_NAME:
                continue
            if not entry_name.startswith("weights/") or not entry_name.endswith(".npy"):
                raise ArtifactIntegrityError(f"unexpected artifact entry {entry_name!r}")
            tensor_name = entry_name[len("weights/") : -len(".npy")]
            if not tensor_name or "/" in tensor_name or "\\" in tensor_name or ".." in tensor_name:
                raise ArtifactIntegrityError(f"invalid weight entry name {entry_name!r}")
            expected_entries.add(entry_name)
            try:
                with archive.open(entry_name) as handle:
                    array = np.load(handle, allow_pickle=False)
            except (
                ValueError,
                OSError,
                RuntimeError,
                NotImplementedError,
                zipfile.BadZipFile,
            ) as exc:
                raise ArtifactIntegrityError(
                    f"cannot load weight tensor {entry_name!r} safely"
                ) from exc
            if not isinstance(array, np.ndarray) or array.dtype.hasobject:
                raise ArtifactIntegrityError(f"weight tensor {entry_name!r} is invalid")
            weights[tensor_name] = _normalized_array(array)
        if set(names) != expected_entries:
            raise ArtifactIntegrityError("artifact entries are inconsistent")
    artifact = ModelArtifact(manifest=manifest, weights=weights)
    verify_artifact(artifact)
    if (
        expected_artifact_digest is not None
        and artifact.artifact_digest != expected_artifact_digest
    ):
        raise ArtifactCompatibilityError("artifact_digest does not match the expected digest")
    check_compatibility(
        artifact,
        expected_model_version=expected_model_version,
        expected_model_family=expected_model_family,
        expected_feature_names=expected_feature_names,
        expected_embedding_dim=expected_embedding_dim,
        required_runtime=required_runtime,
    )
    return artifact


def check_compatibility(
    artifact: ModelArtifact,
    *,
    expected_model_version: str | None = None,
    expected_model_family: str | None = None,
    expected_feature_names: Sequence[str] | None = None,
    expected_embedding_dim: int | None = None,
    required_runtime: str | None = None,
) -> None:
    """Check an artifact against expected model, feature-order and runtime contracts."""
    verify_artifact(artifact)
    problems: list[str] = []
    if expected_model_version is not None and artifact.model_version != expected_model_version:
        problems.append(
            f"model_version {artifact.model_version!r} != expected {expected_model_version!r}"
        )
    if expected_model_family is not None and artifact.model_family != expected_model_family:
        problems.append(
            f"model_family {artifact.model_family!r} != expected {expected_model_family!r}"
        )
    schema = artifact.manifest["feature_schema"]
    if expected_embedding_dim is not None and schema["embedding_dim"] != int(
        expected_embedding_dim
    ):
        problems.append(
            f"embedding_dim {schema['embedding_dim']} != expected {int(expected_embedding_dim)}"
        )
    if expected_feature_names is not None:
        expected = [str(name) for name in expected_feature_names]
        if schema["embedding_fields"] != expected:
            problems.append("feature names or feature order do not match")
    if required_runtime is not None:
        supported = artifact.manifest.get("supported_runtimes", ["numpy"])
        if required_runtime not in supported:
            problems.append(f"runtime {required_runtime!r} is not supported by this artifact")
    if problems:
        raise ArtifactCompatibilityError("; ".join(problems))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    positive = values >= 0.0
    out = np.empty_like(values, dtype=np.float64)
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def _silu(values: np.ndarray) -> np.ndarray:
    return values * _sigmoid(values)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight.T + bias


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)


class DCNv2MMoENumPyModel:
    """Pure-NumPy inference for an exported PyTorch ``TwoTowerMMoERanker`` artifact."""

    def __init__(self, artifact: ModelArtifact) -> None:
        check_compatibility(artifact, expected_model_family="dcnv2_mmoe")
        self.artifact = artifact
        self.feat_dim = int(artifact.manifest["config"]["feat_dim"])
        self.temperature = float(artifact.manifest["config"]["temperature"])
        self.normalization_eps = float(artifact.manifest["config"]["normalization_eps"])
        self.weights = {
            name: np.asarray(value, dtype=np.float64) for name, value in artifact.weights.items()
        }

    @classmethod
    def from_artifact(
        cls,
        artifact: ModelArtifact,
        *,
        expected_model_version: str | None = None,
        expected_feature_names: Sequence[str] | None = None,
    ) -> DCNv2MMoENumPyModel:
        """Build a NumPy model after checking version and feature compatibility."""
        check_compatibility(
            artifact,
            expected_model_version=expected_model_version,
            expected_model_family="dcnv2_mmoe",
            expected_feature_names=expected_feature_names,
            expected_embedding_dim=None,
        )
        return cls(artifact)

    def _validate_inputs(self, user_x: Any, item_x: Any) -> tuple[np.ndarray, np.ndarray]:
        user = np.asarray(user_x, dtype=np.float64)
        item = np.asarray(item_x, dtype=np.float64)
        if user.ndim == 1:
            user = user.reshape(1, -1)
        if item.ndim == 1:
            item = item.reshape(1, -1)
        if user.ndim != 2 or item.ndim != 2:
            raise ModelArtifactError("user_x and item_x must be 1-D or 2-D arrays")
        if user.shape[1] != self.feat_dim or item.shape[1] != self.feat_dim:
            raise ModelArtifactError(f"inputs must have feature dimension {self.feat_dim}")
        if user.shape[0] != item.shape[0]:
            raise ModelArtifactError("user_x and item_x must have the same batch size")
        if not np.all(np.isfinite(user)) or not np.all(np.isfinite(item)):
            raise ModelArtifactError("inputs must contain finite values")
        return user, item

    def predict_logits(self, user_x: Any, item_x: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return CTR logits, uplift logits and tower dot products for a batch."""
        user, item = self._validate_inputs(user_x, item_x)
        w = self.weights
        u_hidden = _silu(_linear(user, w["user_tower.0.weight"], w["user_tower.0.bias"]))
        u_raw = _linear(u_hidden, w["user_tower.2.weight"], w["user_tower.2.bias"])
        i_hidden = _silu(_linear(item, w["item_tower.0.weight"], w["item_tower.0.bias"]))
        i_raw = _linear(i_hidden, w["item_tower.2.weight"], w["item_tower.2.bias"])
        u_norm = np.linalg.norm(u_raw, axis=-1, keepdims=True)
        i_norm = np.linalg.norm(i_raw, axis=-1, keepdims=True)
        u_emb = u_raw / np.maximum(u_norm, self.normalization_eps)
        i_emb = i_raw / np.maximum(i_norm, self.normalization_eps)
        hadamard = u_emb * i_emb
        dot = np.sum(hadamard, axis=-1)
        x0 = np.concatenate([user, item, u_emb, i_emb, hadamard], axis=-1)
        crossed = x0 * np.tanh(_linear(x0, w["cross_w.weight"], w["cross_w.bias"])) + x0
        n_experts = int(self.artifact.manifest["config"]["n_experts"])
        expert_outputs = np.stack(
            [
                _silu(
                    _linear(
                        _silu(
                            _linear(
                                crossed,
                                w[f"experts.{expert}.0.weight"],
                                w[f"experts.{expert}.0.bias"],
                            )
                        ),
                        w[f"experts.{expert}.2.weight"],
                        w[f"experts.{expert}.2.bias"],
                    )
                )
                for expert in range(n_experts)
            ],
            axis=1,
        )
        gate_ctr = _softmax(_linear(crossed, w["gate_ctr.weight"], w["gate_ctr.bias"]), axis=-1)
        gate_uplift = _softmax(
            _linear(crossed, w["gate_uplift.weight"], w["gate_uplift.bias"]), axis=-1
        )
        h_ctr = np.sum(expert_outputs * gate_ctr[:, :, None], axis=1)
        h_uplift = np.sum(expert_outputs * gate_uplift[:, :, None], axis=1)
        ctr_logits = _linear(h_ctr, w["head_ctr.weight"], w["head_ctr.bias"]).reshape(-1)
        uplift_logits = _linear(h_uplift, w["head_uplift.weight"], w["head_uplift.bias"]).reshape(
            -1
        )
        return ctr_logits, uplift_logits, dot

    def predict_proba(
        self, user_x: Any, item_x: Any, *, temperature: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return calibrated CTR probabilities, uplift predictions and dot products."""
        temp = self.temperature if temperature is None else float(temperature)
        if not math.isfinite(temp) or temp <= 0.0:
            raise ModelArtifactError("temperature must be finite and positive")
        ctr_logits, uplift_logits, dot = self.predict_logits(user_x, item_x)
        calibrated = 1.0 / (1.0 + np.exp(-np.clip(ctr_logits / temp, -60.0, 60.0)))
        return calibrated, uplift_logits, dot


class NumPyServingRankerModel:
    """Serving inference bound to a verified ``numpy_serving_reranker`` artifact."""

    def __init__(self, artifact: ModelArtifact) -> None:
        check_compatibility(artifact, expected_model_family="numpy_serving_reranker")
        self.artifact = artifact
        config = artifact.manifest["config"]
        self.embedding_dim = int(config["embedding_dim"])
        self.normalization_eps = float(config["normalization_eps"])
        self.ctr_weights = np.asarray(artifact.weights["ctr_weights"], dtype=np.float64).reshape(-1)
        self.default_uplift_lambda = float(config["default_uplift_lambda"])
        self.default_mmr_diversity = float(config["default_mmr_diversity"])
        self.default_top_k_retrieve = int(config["default_top_k_retrieve"])
        self.default_top_n_final = int(config.get("default_top_n_final", 10))
        self.round_digits = int(config["round_digits"])

    @classmethod
    def from_artifact(
        cls,
        artifact: ModelArtifact,
        *,
        expected_model_version: str | None = None,
        expected_feature_names: Sequence[str] | None = None,
        expected_embedding_dim: int | None = None,
    ) -> NumPyServingRankerModel:
        """Build a serving model after checking version, dimension and feature order."""
        check_compatibility(
            artifact,
            expected_model_version=expected_model_version,
            expected_model_family="numpy_serving_reranker",
            expected_feature_names=expected_feature_names,
            expected_embedding_dim=expected_embedding_dim,
        )
        return cls(artifact)

    @staticmethod
    def _validate_item_embeddings(item_embeddings: Any, dim: int) -> np.ndarray:
        embs = np.asarray(item_embeddings, dtype=np.float64)
        if embs.ndim != 2 or embs.shape[0] == 0 or embs.shape[1] != dim:
            raise ModelArtifactError(f"item_embeddings must have shape (n_items, {dim})")
        if not np.all(np.isfinite(embs)):
            raise ModelArtifactError("item_embeddings must contain finite values")
        return embs

    def _normalized_catalog(self, item_embeddings: Any) -> tuple[np.ndarray, np.ndarray]:
        raw = self._validate_item_embeddings(item_embeddings, self.embedding_dim)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / np.maximum(self.normalization_eps, norms), raw

    def _score_candidates(
        self,
        normalized_embs: np.ndarray,
        user_emb: np.ndarray,
        cand_idx: np.ndarray,
        item_uplifts: np.ndarray,
        uplift_lambda: float,
        mmr_diversity: float,
        top_n_final: int,
    ) -> list[RankedItem]:
        u = user_emb / max(self.normalization_eps, float(np.linalg.norm(user_emb)))
        sims = normalized_embs[cand_idx] @ u
        logits = (normalized_embs[cand_idx] * u) @ self.ctr_weights
        ctrs = 1.0 / (1.0 + np.exp(-logits))
        uplifts = item_uplifts[cand_idx]
        base_scores = (1.0 - uplift_lambda) * ctrs + uplift_lambda * uplifts
        cand_embs = normalized_embs[cand_idx]
        selected: list[int] = []
        available = np.ones(len(cand_idx), dtype=bool)
        max_similarity = np.full(len(cand_idx), -np.inf, dtype=np.float64)
        while len(selected) < top_n_final and bool(available.any()):
            if selected:
                max_similarity = np.maximum(max_similarity, cand_embs @ cand_embs[selected[-1]])
                mmr_values = base_scores - mmr_diversity * max_similarity
            else:
                mmr_values = base_scores
            masked = np.where(available, mmr_values, -np.inf)
            best_pos = int(np.argmax(masked))
            selected.append(best_pos)
            available[best_pos] = False
        return [
            RankedItem(
                item_id=int(cand_idx[pos]),
                retrieval_score=round(float(sims[pos]), self.round_digits),
                ctr_pred=round(float(ctrs[pos]), self.round_digits),
                uplift_score=round(float(uplifts[pos]), self.round_digits),
                combined_score=round(float(base_scores[pos]), self.round_digits),
            )
            for pos in selected
        ]

    def _validate_policy_parameters(
        self,
        *,
        uplift_lambda: float | None,
        mmr_diversity: float | None,
        top_n_final: int | None,
    ) -> tuple[float, float, int]:
        lam = self.default_uplift_lambda if uplift_lambda is None else float(uplift_lambda)
        mmr = self.default_mmr_diversity if mmr_diversity is None else float(mmr_diversity)
        top_n = self.default_top_n_final if top_n_final is None else int(top_n_final)
        if not math.isfinite(lam) or not 0.0 <= lam <= 1.0:
            raise ModelArtifactError("uplift_lambda must be finite and in [0, 1]")
        if not math.isfinite(mmr) or mmr < 0.0:
            raise ModelArtifactError("mmr_diversity must be finite and non-negative")
        if top_n < 0:
            raise ModelArtifactError("top_n_final must be non-negative")
        return lam, mmr, top_n

    def rank_candidates(
        self,
        item_embeddings: Any,
        user_emb: Any,
        candidate_ids: Sequence[int],
        item_uplifts: Any,
        *,
        top_n_final: int | None = None,
        uplift_lambda: float | None = None,
        mmr_diversity: float | None = None,
    ) -> list[RankedItem]:
        """Rerank explicit candidates exactly like ``TwoStageCausalRanker.rank_candidates``."""
        normalized, _ = self._normalized_catalog(item_embeddings)
        u = np.asarray(user_emb, dtype=np.float64).reshape(-1)
        if u.shape[0] != self.embedding_dim or not np.all(np.isfinite(u)):
            raise ModelArtifactError(f"user_emb must have {self.embedding_dim} finite values")
        uplifts = np.asarray(item_uplifts, dtype=np.float64).reshape(-1)
        if uplifts.shape != (normalized.shape[0],) or not np.all(np.isfinite(uplifts)):
            raise ModelArtifactError("item_uplifts must have one finite value per catalog item")
        cand_idx = np.asarray([int(c) for c in candidate_ids], dtype=np.int64)
        if len(cand_idx) == 0:
            return []
        if np.any(cand_idx < 0) or np.any(cand_idx >= normalized.shape[0]):
            raise ModelArtifactError("candidate_ids contain an out-of-range item index")
        lam, mmr, top_n = self._validate_policy_parameters(
            uplift_lambda=uplift_lambda, mmr_diversity=mmr_diversity, top_n_final=top_n_final
        )
        return self._score_candidates(normalized, u, cand_idx, uplifts, lam, mmr, top_n)

    def rank(
        self,
        item_embeddings: Any,
        user_emb: Any,
        item_uplifts: Any,
        *,
        top_k_retrieve: int | None = None,
        top_n_final: int | None = None,
        uplift_lambda: float | None = None,
        mmr_diversity: float | None = None,
    ) -> list[RankedItem]:
        """Two-stage retrieve-and-rerank path matching ``TwoStageCausalRanker.rank``."""
        normalized, _ = self._normalized_catalog(item_embeddings)
        u = np.asarray(user_emb, dtype=np.float64).reshape(-1)
        if u.shape[0] != self.embedding_dim or not np.all(np.isfinite(u)):
            raise ModelArtifactError(f"user_emb must have {self.embedding_dim} finite values")
        uplifts = np.asarray(item_uplifts, dtype=np.float64).reshape(-1)
        if uplifts.shape != (normalized.shape[0],) or not np.all(np.isfinite(uplifts)):
            raise ModelArtifactError("item_uplifts must have one finite value per catalog item")
        top_k = self.default_top_k_retrieve if top_k_retrieve is None else int(top_k_retrieve)
        if top_k <= 0:
            raise ModelArtifactError("top_k_retrieve must be positive")
        u_norm = u / max(self.normalization_eps, float(np.linalg.norm(u)))
        sims = normalized @ u_norm
        cand_idx = np.argsort(-sims)[:top_k]
        lam, mmr, top_n = self._validate_policy_parameters(
            uplift_lambda=uplift_lambda, mmr_diversity=mmr_diversity, top_n_final=top_n_final
        )
        return self._score_candidates(normalized, u, cand_idx, uplifts, lam, mmr, top_n)


def load_torch_model(
    artifact: ModelArtifact,
    *,
    expected_model_version: str | None = None,
    expected_feature_names: Sequence[str] | None = None,
) -> Any:
    """Rebuild and return an eval-mode PyTorch ``TwoTowerMMoERanker`` from an artifact."""
    check_compatibility(
        artifact,
        expected_model_version=expected_model_version,
        expected_model_family="dcnv2_mmoe",
        expected_feature_names=expected_feature_names,
    )
    import torch

    from .neural_ranker import TwoTowerMMoERanker

    config = artifact.manifest["config"]
    model = TwoTowerMMoERanker(
        feat_dim=int(config["feat_dim"]),
        emb_dim=int(config["emb_dim"]),
        n_experts=int(config["n_experts"]),
    )
    state_dict = {
        name: torch.from_numpy(np.array(value, dtype=np.float32, copy=True))
        for name, value in artifact.weights.items()
    }
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def replace_artifact_model_version(artifact: ModelArtifact, model_version: str) -> ModelArtifact:
    """Return a re-sealed copy with a new model version (digests are recomputed)."""
    manifest = json.loads(json.dumps(artifact.manifest))
    manifest["model_version"] = str(model_version).strip()
    manifest.pop("artifact_digest", None)
    manifest["artifact_digest"] = _artifact_digest(manifest)
    updated = replace(artifact, manifest=manifest)
    verify_artifact(updated)
    return updated
