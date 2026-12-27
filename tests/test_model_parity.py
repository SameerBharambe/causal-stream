from __future__ import annotations

import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from causal_stream.model_artifact import (
    ARTIFACT_FORMAT,
    ARTIFACT_FORMAT_VERSION,
    ArtifactCompatibilityError,
    ArtifactIntegrityError,
    DCNv2MMoENumPyModel,
    ModelArtifact,
    ModelArtifactError,
    NumPyServingRankerModel,
    check_compatibility,
    export_dcnv2_mmoe,
    export_numpy_serving_ranker,
    export_serving_ranker,
    load_artifact,
    load_torch_model,
    replace_artifact_model_version,
    save_artifact,
    serialize_artifact,
    verify_artifact,
)
from causal_stream.neural_ranker import TwoTowerMMoERanker, apply_temperature_scaling
from causal_stream.recsys_ranker import TwoStageCausalRanker


def _torch_model(feat_dim: int = 12, emb_dim: int = 8, n_experts: int = 2) -> TwoTowerMMoERanker:
    torch.manual_seed(11)
    model = TwoTowerMMoERanker(feat_dim=feat_dim, emb_dim=emb_dim, n_experts=n_experts)
    model.eval()
    return model


def _rewrite_zip(
    data: bytes,
    *,
    replace_entries: dict[str, bytes] | None = None,
    remove_entries: set[str] | None = None,
    extra_entries: dict[str, bytes] | None = None,
) -> bytes:
    out = io.BytesIO()
    replace_entries = replace_entries or {}
    remove_entries = remove_entries or set()
    extra_entries = extra_entries or {}
    with (
        zipfile.ZipFile(io.BytesIO(data), "r") as source,
        zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as target,
    ):
        for info in source.infolist():
            if info.filename in remove_entries:
                continue
            payload = replace_entries.get(info.filename, source.read(info.filename))
            target.writestr(info.filename, payload)
        for name, payload in extra_entries.items():
            target.writestr(name, payload)
    return out.getvalue()


def _npy_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def test_dcnv2_export_is_deterministic_and_self_describing(tmp_path: Path) -> None:
    model = _torch_model()
    feature_names = [f"user_item_signal_{index}" for index in range(12)]
    artifact = export_dcnv2_mmoe(
        model,
        model_version="mmoe-0.2.0",
        feature_names=feature_names,
        temperature=1.75,
        metadata={"training_seed": 42, "split": "expanding-walk-forward"},
    )
    serialized = serialize_artifact(artifact)
    assert serialized == serialize_artifact(artifact)
    assert load_artifact(serialized).artifact_digest == artifact.artifact_digest
    assert len(artifact.artifact_digest) == 64
    int(artifact.artifact_digest, 16)
    manifest = artifact.manifest
    assert manifest["format"] == ARTIFACT_FORMAT
    assert manifest["format_version"] == ARTIFACT_FORMAT_VERSION
    assert manifest["model_family"] == "dcnv2_mmoe"
    assert manifest["runtime"] == "numpy"
    assert manifest["source_runtime"] == "pytorch"
    assert manifest["supported_runtimes"] == ["numpy", "pytorch"]
    assert manifest["architecture"]["name"] == "TwoTowerMMoERanker"
    assert manifest["config"]["feat_dim"] == 12
    assert manifest["config"]["emb_dim"] == 8
    assert manifest["config"]["n_experts"] == 2
    assert manifest["config"]["temperature"] == pytest.approx(1.75)
    assert manifest["feature_schema"]["embedding_fields"] == feature_names
    assert manifest["feature_schema"]["user_fields"] == feature_names
    assert manifest["feature_schema"]["item_fields"] == feature_names
    assert manifest["metadata"] == {
        "training_seed": 42,
        "split": "expanding-walk-forward",
    }
    assert len(manifest["tensors"]) == 26
    assert all(len(spec["sha256"]) == 64 for spec in manifest["tensors"])

    path = tmp_path / "nested" / "model.csmodel"
    saved = save_artifact(artifact, path)
    assert saved == path
    assert path.read_bytes() == serialized
    loaded = load_artifact(path, expected_model_version="mmoe-0.2.0")
    assert loaded.artifact_digest == artifact.artifact_digest
    assert all(
        np.array_equal(loaded.weights[name], artifact.weights[name]) for name in artifact.weights
    )


def test_dcnv2_numpy_inference_matches_pytorch_and_roundtrip(tmp_path: Path) -> None:
    model = _torch_model(feat_dim=12, emb_dim=8, n_experts=3)
    artifact = export_dcnv2_mmoe(
        model,
        model_version="mmoe-0.2.0",
        feature_names=[f"feature_{i}" for i in range(12)],
        temperature=1.7,
    )
    loaded = load_artifact(serialize_artifact(artifact), required_runtime="pytorch")
    numeric = DCNv2MMoENumPyModel.from_artifact(
        loaded,
        expected_model_version="mmoe-0.2.0",
        expected_feature_names=[f"feature_{i}" for i in range(12)],
    )
    roundtrip = load_torch_model(
        loaded,
        expected_model_version="mmoe-0.2.0",
        expected_feature_names=[f"feature_{i}" for i in range(12)],
    )
    for name, value in model.state_dict().items():
        assert torch.equal(roundtrip.state_dict()[name], value)

    rng = np.random.default_rng(5)
    user_np = rng.normal(0.0, 1.3, size=(9, 12)).astype(np.float32)
    item_np = rng.normal(0.0, 1.3, size=(9, 12)).astype(np.float32)
    user_np[0] = 0.0
    item_np[1] = 0.0
    user_np[2] = np.abs(user_np[2]) * 3.0
    with torch.no_grad():
        ctr_t, uplift_t, dot_t = model(torch.from_numpy(user_np), torch.from_numpy(item_np))
        ctr_rt, uplift_rt, dot_rt = roundtrip(torch.from_numpy(user_np), torch.from_numpy(item_np))
    ctr_np, uplift_np, dot_np = numeric.predict_logits(user_np, item_np)
    np.testing.assert_allclose(ctr_np, ctr_t.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(uplift_np, uplift_t.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dot_np, dot_t.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ctr_rt.numpy(), ctr_t.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(uplift_rt.numpy(), uplift_t.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(dot_rt.numpy(), dot_t.numpy(), rtol=0.0, atol=0.0)

    proba_np, uplift_proba_np, dot_proba_np = numeric.predict_proba(user_np, item_np)
    expected_proba = apply_temperature_scaling(ctr_t.numpy(), 1.7)
    np.testing.assert_allclose(proba_np, expected_proba, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(uplift_proba_np, uplift_np)
    np.testing.assert_allclose(dot_proba_np, dot_np)
    override, _, _ = numeric.predict_proba(user_np, item_np, temperature=2.5)
    np.testing.assert_allclose(override, apply_temperature_scaling(ctr_t.numpy(), 2.5), atol=1e-6)

    # Single 1-D inputs are accepted and return one-element batches.
    single_ctr, single_up, single_dot = numeric.predict_logits(user_np[3], item_np[3])
    assert single_ctr.shape == (1,)
    assert single_up.shape == (1,)
    assert single_dot.shape == (1,)
    np.testing.assert_allclose(single_ctr, ctr_np[3:4], rtol=1e-5, atol=1e-5)


def test_dcnv2_feature_schema_and_version_compatibility() -> None:
    model = _torch_model(feat_dim=6, emb_dim=4, n_experts=1)
    names = [
        "context_age",
        "context_income",
        "context_region",
        "context_a",
        "context_b",
        "context_c",
    ]
    artifact = export_dcnv2_mmoe(model, model_version="mmoe-1.0", feature_names=names)
    data = serialize_artifact(artifact)
    check_compatibility(
        artifact,
        expected_model_version="mmoe-1.0",
        expected_model_family="dcnv2_mmoe",
        expected_feature_names=names,
        expected_embedding_dim=6,
        required_runtime="pytorch",
    )
    with pytest.raises(ArtifactCompatibilityError, match="feature names or feature order"):
        check_compatibility(artifact, expected_feature_names=list(reversed(names)))
    with pytest.raises(ArtifactCompatibilityError, match="model_version"):
        load_artifact(data, expected_model_version="mmoe-2.0")
    with pytest.raises(ArtifactCompatibilityError, match="model_family"):
        load_artifact(data, expected_model_family="numpy_serving_reranker")
    with pytest.raises(ArtifactCompatibilityError, match="embedding_dim"):
        load_artifact(data, expected_embedding_dim=7)
    with pytest.raises(ArtifactCompatibilityError, match="runtime"):
        load_artifact(data, required_runtime="onnx")
    with pytest.raises(ArtifactCompatibilityError, match="feature names or feature order"):
        DCNv2MMoENumPyModel.from_artifact(artifact, expected_feature_names=list(reversed(names)))
    with pytest.raises(ArtifactCompatibilityError, match="model_version"):
        load_torch_model(artifact, expected_model_version="mmoe-2.0")


def test_dcnv2_numpy_model_rejects_invalid_inputs() -> None:
    artifact = export_dcnv2_mmoe(_torch_model(feat_dim=8, emb_dim=4, n_experts=2))
    numeric = DCNv2MMoENumPyModel(artifact)
    good = np.zeros((3, 8), dtype=np.float32)
    with pytest.raises(ModelArtifactError, match="feature dimension"):
        numeric.predict_logits(np.zeros((3, 7)), good)
    with pytest.raises(ModelArtifactError, match="same batch size"):
        numeric.predict_logits(np.zeros((2, 8)), good)
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ModelArtifactError, match="finite"):
        numeric.predict_logits(bad, good)
    with pytest.raises(ModelArtifactError, match="temperature"):
        numeric.predict_proba(good, good, temperature=0.0)
    with pytest.raises(ModelArtifactError, match="1-D or 2-D"):
        numeric.predict_logits(np.zeros((1, 1, 8)), good)
    with pytest.raises(ArtifactCompatibilityError, match="model_family"):
        DCNv2MMoENumPyModel(export_numpy_serving_ranker(embedding_dim=8, model_version="0.2.0"))


def test_dcnv2_export_validation_errors() -> None:
    with pytest.raises(ModelArtifactError, match="expose"):
        export_dcnv2_mmoe(object())
    model = _torch_model(feat_dim=4, emb_dim=4, n_experts=1)
    with pytest.raises(ModelArtifactError, match="temperature"):
        export_dcnv2_mmoe(model, temperature=float("nan"))
    with pytest.raises(ModelArtifactError, match="feature names"):
        export_dcnv2_mmoe(model, feature_names=["a", "a", "b", "c"])
    with pytest.raises(ModelArtifactError, match="feature names"):
        export_dcnv2_mmoe(model, feature_names=["a", "b"])
    with pytest.raises(ModelArtifactError, match="model_version"):
        export_dcnv2_mmoe(model, model_version="   ")
    with pytest.raises(ModelArtifactError, match="metadata"):
        export_dcnv2_mmoe(model, metadata={"bad": float("nan")})
    with pytest.raises(ModelArtifactError, match="metadata"):
        export_dcnv2_mmoe(model, metadata={"bad": object()})

    class BadStateModel:
        feat_dim = 4
        emb_dim = 4
        n_experts = 1

        def state_dict(self) -> dict[str, Any]:
            return {}

    with pytest.raises(ModelArtifactError, match="state_dict keys"):
        export_dcnv2_mmoe(BadStateModel())


def test_artifact_integrity_detects_tampering_and_malformed_archives(tmp_path: Path) -> None:
    artifact = export_numpy_serving_ranker(embedding_dim=5, model_version="0.2.0")
    data = serialize_artifact(artifact)

    tampered_manifest = replace(
        artifact,
        manifest={**artifact.manifest, "model_version": "9.9.9"},
    )
    with pytest.raises(ArtifactIntegrityError, match="artifact_digest"):
        verify_artifact(tampered_manifest)

    tampered_weights = replace(
        artifact,
        weights={"ctr_weights": artifact.weights["ctr_weights"] + 1.0},
    )
    with pytest.raises(ArtifactIntegrityError, match="tensor metadata|weights_digest"):
        verify_artifact(tampered_weights)

    with pytest.raises(ArtifactIntegrityError, match="artifact_digest"):
        verify_artifact(replace(artifact, manifest={**artifact.manifest, "metadata": {"x": 1}}))

    # Manifest JSON altered inside an otherwise valid zip.
    altered_manifest = json.loads(
        zipfile.ZipFile(io.BytesIO(data)).read("manifest.json").decode("utf-8")
    )
    altered_manifest["model_version"] = "9.9.9"
    with pytest.raises(ArtifactIntegrityError, match="artifact_digest"):
        load_artifact(
            _rewrite_zip(
                data,
                replace_entries={
                    "manifest.json": json.dumps(altered_manifest).encode("utf-8"),
                },
            )
        )

    # Weight array altered inside an otherwise valid zip.
    tampered_array_data = _rewrite_zip(
        data,
        replace_entries={
            "weights/ctr_weights.npy": _npy_bytes(
                np.asarray(artifact.weights["ctr_weights"]) + 2.0
            ),
        },
    )
    with pytest.raises(ArtifactIntegrityError, match="tensor metadata|weights_digest"):
        load_artifact(tampered_array_data)

    with pytest.raises(ArtifactIntegrityError, match="not a valid zip"):
        load_artifact(b"this is not a zip archive")
    with pytest.raises(ArtifactIntegrityError, match="missing manifest"):
        load_artifact(_rewrite_zip(data, remove_entries={"manifest.json"}))
    with pytest.raises(ArtifactIntegrityError, match="valid UTF-8 JSON"):
        load_artifact(_rewrite_zip(data, replace_entries={"manifest.json": b"{broken"}))
    with pytest.raises(ArtifactIntegrityError, match="JSON object"):
        load_artifact(_rewrite_zip(data, replace_entries={"manifest.json": b"[]"}))
    with pytest.raises(ArtifactIntegrityError, match="unexpected artifact entry"):
        load_artifact(_rewrite_zip(data, extra_entries={"notes.txt": b"hello"}))
    with pytest.raises(ArtifactIntegrityError, match="invalid weight entry name"):
        load_artifact(
            _rewrite_zip(data, extra_entries={"weights/../evil.npy": _npy_bytes(np.zeros(1))})
        )
    with pytest.raises(ArtifactIntegrityError, match="at least one weight tensor"):
        load_artifact(_rewrite_zip(data, remove_entries={"weights/ctr_weights.npy"}))
    dcn_data = serialize_artifact(
        export_dcnv2_mmoe(_torch_model(feat_dim=4, emb_dim=4, n_experts=1))
    )
    with pytest.raises(ArtifactIntegrityError, match="weight tensor keys do not match"):
        load_artifact(_rewrite_zip(dcn_data, remove_entries={"weights/head_ctr.bias.npy"}))
    with pytest.raises(ArtifactIntegrityError, match="numeric arrays"):
        load_artifact(
            _rewrite_zip(
                data,
                replace_entries={"weights/ctr_weights.npy": _npy_bytes(np.asarray(["bad"]))},
            )
        )
    with pytest.raises(ArtifactIntegrityError, match="finite"):
        load_artifact(
            _rewrite_zip(
                data,
                replace_entries={
                    "weights/ctr_weights.npy": _npy_bytes(np.full(5, np.nan, dtype=np.float64))
                },
            )
        )
    object_buf = io.BytesIO()
    np.save(object_buf, np.asarray([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ArtifactIntegrityError, match="cannot load weight tensor"):
        load_artifact(
            _rewrite_zip(
                data,
                replace_entries={"weights/ctr_weights.npy": object_buf.getvalue()},
            )
        )

    with pytest.raises(ArtifactCompatibilityError, match="artifact_digest"):
        load_artifact(data, expected_artifact_digest="0" * 64)
    assert load_artifact(
        data, expected_artifact_digest=artifact.artifact_digest
    ).artifact_digest == (artifact.artifact_digest)
    path = tmp_path / "artifact.csmodel"
    path.write_bytes(data)
    with pytest.raises(ArtifactIntegrityError, match="manifest format"):
        verify_artifact(
            ModelArtifact(
                manifest={**artifact.manifest, "format": "other"},
                weights=artifact.weights,
            )
        )
    with pytest.raises(ArtifactIntegrityError, match="model_version"):
        verify_artifact(
            ModelArtifact(
                manifest={**artifact.manifest, "model_version": ""},
                weights=artifact.weights,
            )
        )


def test_serving_ranker_artifact_matches_live_numpy_ranker() -> None:
    rng = np.random.default_rng(21)
    embeddings = rng.normal(size=(30, 9))
    uplifts = rng.random(30)
    user = rng.normal(size=9)
    custom_weights = np.linspace(0.1, 0.9, 9)
    reference = TwoStageCausalRanker(embeddings, ctr_weights=custom_weights)
    artifact = export_serving_ranker(
        reference,
        model_version="serving-0.2.0",
        feature_names=[f"emb_{i}" for i in range(9)],
        default_uplift_lambda=0.4,
        default_mmr_diversity=0.2,
        default_top_k_retrieve=12,
    )
    assert artifact.model_family == "numpy_serving_reranker"
    assert artifact.manifest["architecture"]["name"] == "TwoStageCausalRanker"
    assert artifact.manifest["config"]["embedding_dim"] == 9
    assert artifact.manifest["config"]["round_digits"] == 4
    assert artifact.manifest["supported_runtimes"] == ["numpy"]
    assert artifact.manifest["feature_schema"]["embedding_fields"] == [f"emb_{i}" for i in range(9)]
    np.testing.assert_array_equal(artifact.weights["ctr_weights"], custom_weights)

    data = serialize_artifact(artifact)
    assert data == serialize_artifact(artifact)
    loaded = load_artifact(
        data,
        expected_model_version="serving-0.2.0",
        expected_model_family="numpy_serving_reranker",
        expected_feature_names=[f"emb_{i}" for i in range(9)],
        expected_embedding_dim=9,
        required_runtime="numpy",
    )
    model = NumPyServingRankerModel.from_artifact(loaded, expected_model_version="serving-0.2.0")
    assert model.embedding_dim == 9
    assert model.default_uplift_lambda == pytest.approx(0.4)
    assert model.default_mmr_diversity == pytest.approx(0.2)
    assert model.default_top_k_retrieve == 12

    candidates = [4, 17, 1, 28, 9, 3, 22, 0]
    for top_n, lam, mmr in ((5, 0.4, 0.2), (8, 0.0, 0.0), (3, 1.0, 1.5), (0, 0.35, 0.15)):
        expected = reference.rank_candidates(
            user,
            candidates,
            uplifts,
            top_n_final=top_n,
            uplift_lambda=lam,
            mmr_diversity=mmr,
        )
        actual = model.rank_candidates(
            embeddings,
            user,
            candidates,
            uplifts,
            top_n_final=top_n,
            uplift_lambda=lam,
            mmr_diversity=mmr,
        )
        assert actual == expected
    assert model.rank_candidates(embeddings, user, [], uplifts) == []

    expected_rank = reference.rank(
        user,
        uplifts,
        top_k_retrieve=12,
        top_n_final=10,
        uplift_lambda=0.4,
        mmr_diversity=0.2,
    )
    actual_rank = model.rank(embeddings, user, uplifts)
    assert actual_rank == expected_rank
    assert model.rank(embeddings, user, uplifts, top_n_final=6) == reference.rank(
        user,
        uplifts,
        top_k_retrieve=12,
        top_n_final=6,
        uplift_lambda=0.4,
        mmr_diversity=0.2,
    )
    assert model.rank_candidates(embeddings, user, candidates, uplifts) == (
        reference.rank_candidates(
            user,
            candidates,
            uplifts,
            top_n_final=10,
            uplift_lambda=0.4,
            mmr_diversity=0.2,
        )
    )
    zero_user = np.zeros(9)
    assert model.rank_candidates(embeddings, zero_user, candidates, uplifts) == (
        reference.rank_candidates(
            zero_user,
            candidates,
            uplifts,
            top_n_final=10,
            uplift_lambda=0.4,
            mmr_diversity=0.2,
        )
    )
    with pytest.raises(ArtifactCompatibilityError, match="runtime"):
        load_artifact(data, required_runtime="pytorch")
    with pytest.raises(ArtifactCompatibilityError, match="feature names or feature order"):
        NumPyServingRankerModel.from_artifact(
            loaded, expected_feature_names=list(reversed([f"emb_{i}" for i in range(9)]))
        )


def test_serving_ranker_default_weights_and_version_binding() -> None:
    artifact = export_numpy_serving_ranker(embedding_dim=6, model_version="0.2.0")
    np.testing.assert_allclose(artifact.weights["ctr_weights"], np.linspace(0.2, 0.8, 6))
    assert artifact.manifest["feature_schema"]["embedding_fields"] == [
        f"embedding_{i}" for i in range(6)
    ]
    assert artifact.manifest["config"]["default_top_k_retrieve"] == 100
    upgraded = replace_artifact_model_version(artifact, "0.2.1")
    assert upgraded.model_version == "0.2.1"
    assert upgraded.artifact_digest != artifact.artifact_digest
    np.testing.assert_array_equal(upgraded.weights["ctr_weights"], artifact.weights["ctr_weights"])

    data_v1 = serialize_artifact(artifact)
    data_v2 = serialize_artifact(upgraded)
    restored_v1 = load_artifact(
        data_v1,
        expected_model_version="0.2.0",
        expected_artifact_digest=artifact.artifact_digest,
    )
    restored_v2 = load_artifact(
        data_v2,
        expected_model_version="0.2.1",
        expected_artifact_digest=upgraded.artifact_digest,
    )
    assert restored_v1.artifact_digest != restored_v2.artifact_digest
    with pytest.raises(ArtifactCompatibilityError, match="model_version"):
        load_artifact(data_v2, expected_model_version="0.2.0")
    with pytest.raises(ArtifactCompatibilityError, match="artifact_digest"):
        load_artifact(data_v2, expected_artifact_digest=artifact.artifact_digest)

    with pytest.raises(ModelArtifactError, match="embedding_dim"):
        export_numpy_serving_ranker(embedding_dim=0)
    with pytest.raises(ModelArtifactError, match="ctr_weights"):
        export_numpy_serving_ranker(ctr_weights=[])
    with pytest.raises(ModelArtifactError, match="embedding_dim does not match"):
        export_numpy_serving_ranker(embedding_dim=4, ctr_weights=[1.0, 2.0])
    with pytest.raises(ModelArtifactError, match="ctr_weights"):
        export_numpy_serving_ranker(ctr_weights=[1.0, float("nan")])
    with pytest.raises(ModelArtifactError, match="feature names"):
        export_numpy_serving_ranker(embedding_dim=3, feature_names=["x", "x", "y"])
    with pytest.raises(ArtifactIntegrityError):
        export_numpy_serving_ranker(embedding_dim=3, default_uplift_lambda=1.5)
    with pytest.raises(ArtifactIntegrityError):
        export_numpy_serving_ranker(embedding_dim=3, default_mmr_diversity=-0.1)
    with pytest.raises(ArtifactIntegrityError):
        export_numpy_serving_ranker(embedding_dim=3, default_top_k_retrieve=0)
    with pytest.raises(ArtifactIntegrityError):
        export_numpy_serving_ranker(embedding_dim=3, normalization_eps=0.0)
    with pytest.raises(ArtifactIntegrityError):
        export_numpy_serving_ranker(embedding_dim=3, round_digits=-1)
    with pytest.raises(ModelArtifactError, match="model_version"):
        export_numpy_serving_ranker(embedding_dim=3, model_version="")
    with pytest.raises(ModelArtifactError, match="expose ctr_weights"):
        export_serving_ranker(object())


def test_serving_ranker_model_rejects_invalid_inputs() -> None:
    artifact = export_numpy_serving_ranker(
        embedding_dim=4,
        model_version="0.2.0",
        default_uplift_lambda=0.35,
        default_mmr_diversity=0.15,
    )
    model = NumPyServingRankerModel.from_artifact(artifact)
    embeddings = np.eye(4)
    user = np.ones(4)
    uplifts = np.ones(4)
    with pytest.raises(ModelArtifactError, match="item_embeddings"):
        model.rank_candidates(np.ones((4, 3)), user, [0], uplifts)
    with pytest.raises(ModelArtifactError, match="item_embeddings"):
        model.rank_candidates(np.ones((0, 4)), user, [0], uplifts)
    with pytest.raises(ModelArtifactError, match="item_embeddings"):
        model.rank_candidates(np.array([[np.nan, 0, 0, 0]]), user, [0], [1.0])
    with pytest.raises(ModelArtifactError, match="user_emb"):
        model.rank_candidates(embeddings, np.ones(3), [0], uplifts)
    with pytest.raises(ModelArtifactError, match="user_emb"):
        model.rank_candidates(embeddings, np.array([np.nan, 0, 0, 0]), [0], uplifts)
    with pytest.raises(ModelArtifactError, match="item_uplifts"):
        model.rank_candidates(embeddings, user, [0], np.ones(3))
    with pytest.raises(ModelArtifactError, match="item_uplifts"):
        model.rank_candidates(embeddings, user, [0], np.array([np.nan, 1, 1, 1]))
    with pytest.raises(ModelArtifactError, match="out-of-range"):
        model.rank_candidates(embeddings, user, [4], uplifts)
    with pytest.raises(ModelArtifactError, match="out-of-range"):
        model.rank_candidates(embeddings, user, [-1], uplifts)
    with pytest.raises(ModelArtifactError, match="uplift_lambda"):
        model.rank_candidates(embeddings, user, [0], uplifts, uplift_lambda=1.2)
    with pytest.raises(ModelArtifactError, match="mmr_diversity"):
        model.rank_candidates(embeddings, user, [0], uplifts, mmr_diversity=-1.0)
    with pytest.raises(ModelArtifactError, match="top_n_final"):
        model.rank_candidates(embeddings, user, [0], uplifts, top_n_final=-1)
    with pytest.raises(ModelArtifactError, match="top_k_retrieve"):
        model.rank(embeddings, user, uplifts, top_k_retrieve=0)
    with pytest.raises(ModelArtifactError, match="item_uplifts"):
        model.rank(embeddings, user, np.ones(2))
    with pytest.raises(ArtifactCompatibilityError, match="model_family"):
        NumPyServingRankerModel(export_dcnv2_mmoe(_torch_model()))
