# Model-Serving Parity Report

> **Historical report (release-hardening pass).** For the 2026-12-24 final completion pass, current numbers are **412 tests / 89.01% branch coverage**; this file is a historical 2026-12-23 report retained for detail. Current evidence is in `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/RELEASE_READINESS.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/UI_ACCEPTANCE_REPORT.md` and `docs/KNOWN_LIMITATIONS.md`. Statements below that cite 397/88.93%, 255/88.41%, old recommendation benchmark values or superseded statuses are historical. Quality elevation pass (2026-12-24 later): see `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md` and `docs/QUALITY_SCORECARD.md`; corrected benchmark NDCG@10 is 0.2222 vs cosine 0.1725, canonical locked final-test `engine_rank` is 0.2081, and production is not approved.


Date: 2026-12-23. Scope: independent inspection of `src/causal_stream/neural_ranker.py`,
`src/causal_stream/recsys_ranker.py`, `src/causal_stream/state.py` (read-only) and the
new `src/causal_stream/model_artifact.py`.

## 1. Finding before this pass

CausalStream had two distinct ranking implementations:

| Path | Implementation | Runtime | Where used |
| :--- | :--- | :--- | :--- |
| Offline neural ranker | `TwoTowerMMoERanker` (two towers, DCNv2-style residual cross, 3 MMoE experts, temperature scaling) | PyTorch | `train_and_evaluate_mmoe`, benchmarks, `TwoStageFunnel` |
| Live serving reranker | `TwoStageCausalRanker` (L2-normalized embeddings, linear CTR weights, sigmoid, uplift blend, MMR selection) plus `TwoTowerRetriever` | NumPy | `/v1/rank` through `PlatformState.rank` |

The two models are not the same model. Live responses always report
`serving_model = "two_stage_causal_numpy_reranker"` and `model_version = "0.2.0"`, while the
offline model was not exported, had no artifact digest and could not be loaded for serving.
Policy versions accepted an optional `artifact_digest`, but no code verified an artifact
against that digest or restored an exact approved model on rollback.

This pass makes that distinction explicit and verifiable, and closes the implementation
gap where feasible without adding an ONNX runtime dependency.

## 2. What changed

New module: `src/causal_stream/model_artifact.py`. `neural_ranker.py` did not need a change.

### 2.1 Deterministic artifact format (`causalstream.model_artifact`, version 1)

- A single `.csmodel` file is a zip archive with fixed timestamps and sorted entries:
  `manifest.json` plus `weights/<tensor>.npy`. No pickle is allowed
  (`allow_pickle=False`); loaded arrays must be finite numeric values.
- The manifest is self-describing: format and format version, `model_family`,
  `model_version`, architecture and layer description, ordered `feature_schema`,
  model `config`, `runtime` / `source_runtime` / `supported_runtimes`, per-tensor
  dtype/shape/SHA-256, `weights_digest`, metadata and `artifact_digest`.
- `artifact_digest` is SHA-256 over the canonical manifest without the digest field.
  `weights_digest` and per-tensor SHA-256 values cover the weight content. Changing either
  metadata or weights fails verification. Re-serializing the same artifact produces
  byte-identical output.
- Loading checks archive size, entry count, duplicate/unexpected entry names, path
  components in weight names, JSON/UTF-8 validity, required keys, feature schema,
  architecture-specific tensor names and shapes, finite numeric arrays, and digests.
- Compatibility checks reject a wrong `model_version`, `model_family`, embedding
  dimension, feature-name order, or unsupported runtime before inference.

### 2.2 Offline PyTorch model: export and NumPy parity

`export_dcnv2_mmoe(model, model_version, feature_names, temperature, metadata)` exports
all `TwoTowerMMoERanker` state-dict weights as float32 arrays with an exact layer manifest.
`DCNv2MMoENumPyModel` reimplements the forward pass in pure NumPy:

1. user/item towers: Linear(16→32), SiLU, Linear(32→emb_dim), L2 normalize;
2. Hadamard product and dot product; concatenate raw features, both embeddings and the
   Hadamard vector;
3. DCNv2-style cross: `x0 * tanh(W x0 + b) + x0`;
4. MMoE experts, per-task softmax gates, weighted expert sum, CTR/uplift heads;
5. calibrated CTR probability `sigmoid(ctr_logit / temperature)`.

`load_torch_model(artifact)` rebuilds the exact PyTorch module with `strict=True` state-dict
loading. Both directions were verified in tests.

Recorded parity on seed 11, `feat_dim=12`, `emb_dim=8`, `n_experts=3`, batch 9 with zero
vectors and a 3x-magnitude row (`torch.float32` inputs vs NumPy float64 inference):

| Output | Maximum absolute difference |
| :--- | :--- |
| CTR logits | `1.51e-08` |
| Uplift logits | `3.13e-08` |
| Tower dot product | `9.94e-08` |
| PyTorch round-trip via loaded model | `0.0` (bit-identical) |

Tests require `rtol=1e-5, atol=1e-5` for logits and `atol=1e-6` for calibrated
probabilities. Exported artifact size for this configuration is 63,163 bytes.

### 2.3 Live NumPy serving reranker artifact

`export_numpy_serving_ranker(...)` and `export_serving_ranker(ranker, ...)` export the
live reranker as a first-class `numpy_serving_reranker` artifact:

- weights: `ctr_weights` (model default `linspace(0.2, 0.8, embedding_dim)` or an explicit
  vector from a `TwoStageCausalRanker` instance);
- feature schema: ordered embedding field names and dimension;
- config: normalization epsilon, default uplift weight, default MMR diversity, default
  top-K retrieval, default top-N and rounding digits;
- architecture description: scoring formula, MMR penalty and output rounding.

`NumPyServingRankerModel` verifies the artifact and reproduces
`TwoStageCausalRanker.rank_candidates` and `rank` exactly (same scores, ordering and
rounding) on the same catalog embeddings, user vector, candidates and uplifts. Tests
compare exact `RankedItem` equality across several parameter combinations, a zero user
vector and the default artifact policy. Serving artifact size for 9 dimensions is 989
bytes.

`replace_artifact_model_version(artifact, version)` re-seals an artifact with a new
version and a new digest. Tests bind two versions to distinct digests, load each back with
its expected version and digest, and reject a version/digest mismatch. This is the
mechanism needed so rollback can restore an exact approved artifact rather than only a
policy config name.

## 3. Verification run

Commands:

```bash
.venv/bin/ruff format src/causal_stream/model_artifact.py tests/test_model_parity.py
.venv/bin/ruff check src/causal_stream/model_artifact.py src/causal_stream/neural_ranker.py tests/test_model_parity.py
.venv/bin/mypy src/causal_stream/model_artifact.py src/causal_stream/neural_ranker.py
.venv/bin/pytest -q tests/test_model_parity.py
```

Observed result: 9 tests passed; Ruff check/format passed; mypy passed on both source
files. Tests cover deterministic export/load, torch-vs-NumPy parity, torch round-trip,
feature-order/schema and version/runtime compatibility, live serving exact parity,
default weights, rollback/version-digest binding, invalid inputs, tampered manifests and
weights, missing/unexpected/path-traversal zip entries, malformed JSON, missing tensors,
non-finite arrays, object-array (pickle) rejection, and export validation.

## 4. State integration (implemented in this pass)

This workstream wrote the artifacts and tests first; the state owner then integrated them into `PlatformState`. The numbered notes below are kept as the implemented contract description:

1. **Policy registration / approval:** keep the existing normalized SHA-256
   `artifact_digest` field on `PolicyVersion`. When an artifact file is supplied or
   stored, load it with `load_artifact(path, expected_model_version=version.model_version,
   expected_artifact_digest=version.artifact_digest, expected_model_family="numpy_serving_reranker", expected_embedding_dim=embedding_dim,
   expected_feature_names=<tenant feature/embedding schema if defined>,
   required_runtime="numpy")`. Reject registration or gate passage if verification fails.
2. **Live serving:** export/load the serving artifact with
   `export_numpy_serving_ranker(embedding_dim=dim, ctr_weights=...,
   model_version=<serving model version>, feature_names=...)` and construct
   `NumPyServingRankerModel.from_artifact(artifact, expected_model_version=...,
   expected_embedding_dim=dim)`. Replace the `TwoStageCausalRanker` construction in
   `PlatformState.rank` with `model.rank_candidates(...)` using the same `catalog`
   embeddings and uplifts. This is behavior-preserving because the parity tests compare
   exact outputs. Include `artifact_digest` in rank responses and OPE report bindings.
3. **Rollback:** bind every policy version/approval/report to `version_digest`,
   `artifact_digest` and `model_version`. On rollback or restore, load the stored artifact
   for that exact version, verify `expected_artifact_digest` and
   `expected_model_version`, then set the serving model reference. If the artifact is
   missing or mismatched, fail the rollback/restore closed or stay on the last verified
   serving model; never silently label another model under the approved version.
4. **Feature schema:** catalog embeddings are still runtime inputs, not part of the
   serving artifact. Bind the embedding dimension/order through the feature contract or
   `feature_names`, and keep catalog size/contract hash in the promotion gate as today.
5. **Offline model:** after `train_and_evaluate_mmoe`, export with
   `export_dcnv2_mmoe(model, model_version=..., temperature=eval.temperature,
   feature_names=...)` and store the bytes/digest. Use `DCNv2MMoENumPyModel` for
   NumPy-only verification or `load_torch_model` for offline PyTorch evaluation. Do not
   label it as the live model unless the serving path actually loads that artifact.

## 5. Limits and unresolved items

- **Artifact storage is local and unencrypted.** `.csmodel` files live in a local directory; there is no object storage, shared registry, retention policy, KMS signature/attestation or access control beyond host permissions. Multiple replicas each need the same verified files. This is not an enterprise artifact registry.
- **No ONNX export.** `onnx`/`onnxruntime` are not installed and are not project
  dependencies. The native deterministic zip/NPZ artifact plus pure-NumPy inference gives
  numerical parity for the current DCNv2-MMoE graph without adding a runtime dependency;
  arbitrary future PyTorch layers would need explicit NumPy implementations or an ONNX
  path.
- **No production data validation.** Parity proves implementation equivalence between
  the offline PyTorch model and its exported NumPy inference. It does not prove that
  either model is accurate, calibrated or fair on real traffic.
- **State integration is complete for single-host serving.** `PlatformState` now serves a verified built-in NumPy serving artifact (`model_version 0.2.0`) through `NumPyServingRankerModel` instead of constructing `TwoStageCausalRanker` directly. When `CAUSALSTREAM_MODEL_ARTIFACT_DIR`/`model_artifact_dir` is configured, approving a version verifies its `.csmodel` file (missing/mismatched artifact returns HTTP 422), `/v1/rank` loads the exact verified artifact for the current baseline/candidate role version and fails closed with HTTP 503 if it is missing or tampered, and rank responses and decision logs carry `serving_artifact_digest`. OPE reports and evidence bind the verified target-role serving artifact (candidate when present, otherwise baseline) as `model_version` and `serving_artifact_digest`; the promotion gate records those fields, `_gate_matches_current` re-verifies the current artifact, and rollout advance/rollback/reset transitions and their audit entries carry the report id, model version, artifact digest and artifact role. A review probe found that reports originally hard-coded the default `0.2.0` metadata while custom artifacts were served; this is fixed and covered by `test_serving_artifact_verification_rollback_and_fail_closed`, which asserts report/evidence/gate digests equal the custom candidate artifact and rollback restores and records the baseline artifact. Without the artifact directory the built-in `0.2.0` artifact remains the default. Integration tests in `tests/test_integration_hardening.py` cover approval verification, tamper fail-closed, custom-artifact binding and rollback.
- **No shared artifact registry/KMS.** Files and digests are local; signature/KMS
  attestation and object-storage retention are separate gaps.
- **Catalog embeddings not artifactized.** The serving artifact covers deterministic
  model parameters and scoring configuration. Catalog embeddings, item IDs, uplifts and
  database snapshots must be bound separately through the feature contract/catalog
  digest.
- **Default feature names are positional.** If no explicit names are exported, names are
  generated (`feature_0…`, `embedding_0…`). Production callers should pass real ordered
  feature names so feature-order drift is detectable.
