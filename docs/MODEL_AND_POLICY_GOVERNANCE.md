# Model and Policy Governance

Date: 2026-12-24. Branch `v1.0-rc1-source`, baseline `9e9d06b`, recommendation fix and research harness `7a49768`, final local commits.

## 1. Policy lifecycle

- Ranker policies and immutable policy versions are registered per tenant. Version records include status (`pending`, `approved`, `rejected`), digests and actor/time metadata.
- With approval required, a candidate version must be approved by an admin before promotion. The promotion gate is fail-closed and binds the approved policy version, model/artifact provenance and OPE report.
- Rollout stages remain guarded (`shadow`, canary stages, `prod_100`, `rolled_back`); advance, rollback and reset require a reason and authorization. Automatic rollback/kill switch behavior from the baseline remains in place.
- Existing tests cover approval separation, concurrency and restart durability on the single-host snapshot. Opt-in separation of duties additionally prevents the creator from approving the same policy.

## 2. Model artifact and serving provenance

- The deterministic serving artifact is verified when `CAUSALSTREAM_MODEL_ARTIFACT_DIR` is set; missing or tampered artifacts fail closed. The NumPy serving path has tested parity with the deterministic export of the offline PyTorch ranker.
- Recommendation responses expose `model.version`, `serving_artifact_digest`, `policy_version_id` and `policy_name`. When no custom digest is configured, the API reports the built-in artifact rather than inventing one.
- Recommendation preview does not select or mutate a policy version; it serves the tenant's active/default model context and returns that context in each response.

## 3. Recommendation experience governance

- Each experience has an ID, name, template, status, version, timestamps and a validated config covering objective weights, constraints, candidate sources, re-ranking and retrieval depth.
- Creation requires admin scope. Preview is read-only; evaluation requires the appropriate evaluation scope. Inputs are validated server-side, including non-negative finite weights, K bounds, price/category limits, context features and exclude IDs.
- Configs are stored in tenant state and restored from SQLite snapshot after restart. The UI selects an active experience for previews/evaluation.
- Predictions are transparent: components, weighted contributions, source, constraints and fallback are returned. Explanations explicitly say that predicted scores are not measured incremental outcomes.
- Evaluation reports include report ID, tenant, experience ID, evidence status (`OBSERVED_OFFLINE` or `SYNTHETIC`), metrics, assumptions, limitations, model provenance and audit ID. Reports are stored with tenant state.

## 4. Quality gates and limitations

- The promotion gate for causal ranking/OPE is unchanged and remains the release's fail-closed quality gate.
- Recommendation evaluation is diagnostic and does **not** automatically promote a recommendation experience to production or alter rollout traffic.
- On the corrected synthetic homepage benchmark (60 users/120 items, seed 42, full-truth IDCG), the engine scores **NDCG@10 0.2222** vs pure-cosine **0.1725** and popularity **0.0356**; the older 0.3089/0.2414 values used slate-only IDCG and are superseded. Canonical 5-seed temporal validation: `engine_rank` **0.1702** vs cosine 0.1251 (+0.0450 [+0.0129, +0.0782]); locked final test: `engine_rank` **0.2081**, relevance-only 0.2309, cosine 0.1879, popularity 0.0408. The relevance-only vs default objective-weight result conflicts between validation (one relevant item/user) and multi-item/per-user labels; no default weight change was made after seeing the final test. A recommendation experience must not be treated as production-validated until evaluated on real data with business-aligned objectives and strong baselines; MMoE calibration is poor and cold-start final NDCG is 0.0540 vs popularity 0.0404.
- No model registry service, shared artifact store across replicas, KMS signing, drift-triggered auto-retraining or external approval workflow is included. Those require external infrastructure.

## 5. 2026-12-24 governance and browser verification update

- **Experience configuration:** default weights renormalize over available signals (`_available_objective_weights`); unavailable signals remain zero and labelled. Repetition suppression uses only `profile.recent_items`. These changes are in `recommendation.py` and were verified by unit/integration tests and the isolated research harness, not by production data.
- **Policy version approval:** `GET /v1/recommendations/overview` workflow copy now directs catalog setup to Features & Streams. In the cloud browser, candidate `pv_9c365992d1b3` moved from pending to approved via HTTP 200; pending Approve controls dropped to zero; read-only keys saw no approval controls.
- **Guarded rollout:** advance remained disabled without a passing gate; rollback required confirmation and returned HTTP 200, showing `rolled_back` and hiding advance; reset returned HTTP 200 and returned to shadow. Read-only keys saw notices and no key list. All transitions are audited.
- **Catalog governance:** catalog upsert is admin-scoped; Studio add/update form is admin-gated and the API validates embeddings and metadata. Read-only direct probes return 403.
- **Root causes of the earlier benchmark weakness:** recorded as ADR-009 and ADR-010, with exp-001 (pre-fix baseline 0.1168) and all rejected variants preserved in `research/autoresearch/results.tsv`.

## 6. Change control recommendations

1. Treat policy versions, model artifacts and recommendation configs as versioned assets; require review before changing default objective weights or constraints.
2. Bind production evaluations to the exact artifact/policy digest and retain reports with evidence bundles.
3. Use separation-of-duties mode for enterprise tenants and integrate with the corporate IdP/approval system.
4. Re-run the promotion gate after any material data, feature-contract, model or policy change; never reuse an old gate result.
