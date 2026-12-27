# Architecture Decisions

Date: 2026-12-24. Decisions below were made during the 2026-12-23 integration pass and the 2026-12-24 final completion pass. They preserve the existing architecture and avoid new third-party Python runtime dependencies.

## ADR-001 — Integrate new capabilities into existing state and API boundaries

**Decision:** Put recommendation orchestration, experiment analysis, durable ingestion status and security helpers behind existing `PlatformState` and FastAPI apps rather than creating separate services.

**Reason:** The repository is a single-process control plane with shared tenancy, audit, policy, evidence and persistence. Separate services would duplicate tenant and audit logic and create a second source of truth. Shared state also lets tests exercise real cross-module flows.

**Consequence:** `state.py` and `api.py` are large files. The standalone domain modules stay pure and unit-tested; state orchestrates and persists them.

## ADR-002 — Single-host SQLite is the local durable backend

**Decision:** Keep snapshot persistence and new durable ingestion/feature stores on SQLite for this release.

**Reason:** No external database is available; adding a fake in-memory store would overstate durability. SQLite survives restart, supports transactions and WAL and is testable in the VM.

**Consequence:** Durability claims apply to one process/host only. Shared multi-writer behavior, RLS, HA and multi-replica coordination remain blocked external dependencies. API status endpoints explicitly report `enabled: false` when stores are not configured.

## ADR-003 — Local OIDC verification is optional and fail-closed when configured

**Decision:** Support optional bearer-token verification through environment variables (`CAUSALSTREAM_OIDC_*`) for HS256 or JWKS-backed RS/ES tokens, with explicit issuer, audience, time and claim checks; keep API keys as the default local auth.

**Reason:** A real identity provider is unavailable, but implementing token verification locally lets integration tests prove claim mapping and failure paths without pretending an IdP exists.

**Consequence:** Key rotation, discovery hardening, logout/revocation and SCIM/SAML remain external. Insecure HTTP JWKS is refused unless explicitly allowed for local tests.

## ADR-004 — Process-local rate limits, backoff and TOTP replay guard

**Decision:** Add body-size middleware, sliding-window rate limits, failed-auth backoff and a TOTP replay guard inside the applications, with configurable environment limits.

**Reason:** Security review found missing abuse controls. These controls close local gaps without adding infrastructure.

**Consequence:** Counters and replay state are per process. A multi-replica deployment needs shared stores (Redis/database or gateway rate limiting) and external identity controls.

## ADR-005 — Recommendation scoring stays transparent and multi-objective

**Decision:** Score items with explicit normalized objective weights and return score components/contributions. Missing business prediction fields contribute zero and are labelled. Keep popularity fallback and cold-start provenance explicit.

**Reason:** Operators must see why an item ranked and must not confuse predicted scores with causal lift. Transparency also makes the recommendation and ranking paths auditable.

**Consequence:** The original default synthetic benchmark scored below the pure-cosine relevance baseline because of two implementation defects, not because multi-objective ranking is invalid. After ADR-009 and ADR-010, the corrected full-truth benchmark scores engine 0.2222 vs cosine 0.1725 and popularity 0.0356 (seed 42; old 0.3089/0.2414 used slate-only IDCG, fixed in `5f3ba6a`). Canonical 5-seed temporal evaluation: validation `engine_rank` 0.1702 vs cosine 0.1251; locked final test `engine_rank` 0.2081 vs relevance-only 0.2309 and cosine 0.1879. The relevance-weight conflict, cold-start weakness (final 0.0540 vs popularity 0.0404), poor MMoE calibration and synthetic-only evidence remain known limitations. No default weight was changed; see `RECOMMENDATION_BENCHMARK_RECONCILIATION.md`.

## ADR-006 — Recommendation evaluation uses temporal per-user holdout and shared constraints

**Decision:** Evaluate on each user's latest positive interactions, with training events strictly earlier by `(event_ts, event_id)` and knowledge cutoff capped at the split time. Popularity and cosine baselines use the same catalog constraints and cutoff.

**Reason:** Random splits leak future interactions and exaggerate quality. Shared constraints make comparison fairer.

**Consequence:** Sparse or empty interaction histories produce zero metrics and must be shown honestly. Baselines remain reference baselines, not exhaustive state-of-the-art comparisons.

## ADR-007 — Frontend adapts to the API template shape

**Decision:** The Studio normalizes both nested `{primary, weights}` and flat template weight maps returned by the API, maps API constraint/re-rank field names, and accepts arbitrary numeric objective weights (`step="any"`).

**Reason:** Browser acceptance exposed a runtime crash (`template.objective.primary` undefined) and HTML5 validation rejection of valid defaults such as `0.08` with `step=0.05`. Fixing the adapter preserves the API contract used by existing tests and clients.

**Consequence:** `titleCase` tolerates missing values. A contract test should be added in the frontend CI suite; until then the committed e2e script exercises this path.

## ADR-008 — C++ ring stays separate from Python control plane

**Decision:** Keep `cpp_engine/` as the zero-allocation streaming ring and bridge, tested independently with g++ in this VM; do not claim a full Flink/Kafka integration.

**Reason:** Repository convention requires strict separation between offline Python and C++ streaming path. No broker or stream cluster exists.

**Consequence:** C++ tests pass; Helm/Terraform/Docker validation and streaming-cluster integration remain external.

## ADR-009 — Repetition suppression removes only positively consumed items

**Decision:** Apply repetition suppression to `profile.recent_items` (positively consumed items), not to all `profile.seen_items` (which includes impressions).

**Reason:** The 0.1198 vs 0.2414 synthetic gap came partly from suppressing items that were only impressed before the temporal split; those items were valid holdout targets. Exp-003's 0.1168→0.2575 values used slate-only IDCG and are historical.

**Consequence:** Users may see an item again after an impression, which is standard for implicit feedback and click modeling. In the corrected exp-004 harness, ablation without repetition suppression scores 0.1390 vs default 0.1917 (-0.0527 [-0.0637, -0.0425]).

## ADR-010 — Objective weights renormalize over available signals

**Decision:** `RecommendationEngine._available_objective_weights` renormalizes configured objective weights over signals present for the profile. Unavailable business predictions remain zero and are labelled.

**Reason:** The default template lists 13 signals but the synthetic profile supplies only a subset. Counting missing signals as zero score diluted relevance and caused the engine to underperform cosine.

**Consequence:** Weight interpretation is conditional on available signals. On 5 seeds the legacy dilution variant scores 0.2464 (-0.0110 [-0.0235, 0.0016]). Synthetic-only validation and cold-start weakness remain; do not tune production on these numbers.

## ADR-011 — Flat, scope-aware enterprise design with catalog management in Features & Streams

**Decision:** Replace gradient/glow/card-heavy styling with flat graphite surfaces, 6 px radii, underline tabs, sentence-case labels, ordered-list checklists, visible focus and reduced-motion support. Put catalog list/add/update in Features & Streams inside an admin-gated form backed by existing `/v1/catalog/items`. Derive UI scope gates from `/v1/overview` caller metadata, with the API as enforcement.

**Reason:** Browser review found catalog setup was not tied to the workflow copy, read-only users saw actionable controls, and the visual system was generic. The existing API contract already supported catalog management and scope metadata.

**Consequence:** Read-only users see notices and disabled/hidden controls; direct API probes return 403. Vite bundles are split into react/charts/table/vendor chunks. The committed e2e invalid-key regex was corrected to match `Invalid or revoked API key`.

## ADR-012 — Isolated Autoresearch-style research harness

**Decision:** Adapt the Karpathy Autoresearch loop (baseline, one change, fixed seed/split/metric, keep/revert, immutable `results.tsv`) in `research/autoresearch/`. Do not copy nanochat or model-training code and do not make it a runtime dependency.

**Reason:** Recommendation quality needed a scientific, reproducible investigation rather than ad hoc weight tuning. The upstream project's benchmark is not relevant to CausalStream.

**Consequence:** `results.tsv` retains 22 rows including the pre-fix baseline (exp-001) and rejected variants. Harness per-user NDCG matches `RecommendationEngine.evaluate` exactly. Synthetic data only; public/real data validation remains blocked.

## ADR-013 — Use offline 21st.dev checks and manual design-taste application

**Decision:** Install 21st.dev and design-taste-frontend skills into ignored `.agents/skills` (record metadata in `skills-lock.json`). Use 21st offline `init --design-context` and `check`; do not add external component dependencies and do not run design-taste network scripts.

**Reason:** 21st live find/get requires a login token that is unavailable; the design-taste scripts were flagged for external URLs/Snyk warnings in source review. The offline checker and manual design review still provide useful guardrails without supply-chain or paid dependencies.

**Consequence:** 21st check reports 0 errors, 6 accepted table min-width warnings (tables scroll in wrappers), 158 info findings. Live component exploration stays a blocked external dependency.

## ADR-014 — Wire the durable decision/outcome ledger and make idempotency conflicts explicit

**Decision:** `PlatformState` opens `DurableDecisionOutcomeLog` when `outcome_db_path` or `CAUSALSTREAM_OUTCOME_DB_PATH` is configured. `/v1/rank` keys a decision row by `decision_id = request_id` with policy/model/artifact/feature-contract metadata and propensities. Client request identity is a SHA-256 digest of client-controlled inputs (stored in metadata and as `client_request_digest`); server `decision_ts` is excluded from decision identity. An identical live or restarted retry returns the stored/replayed 200 response; changed content for the same key returns HTTP 409 (and, for direct ledger writes, dead-letters a conflict). Events and outcomes use client-supplied fields only for hashing (server enrichment disappears on restart); event identity covers the full normalized envelope plus a client-timestamp provenance flag, and outcome identity covers outcome/decision/request/user/session/item/type/value/metadata. The durable event store classifies before in-memory mutation, so changed envelope fields under the same idempotency key dead-letter in-process and after restart. `POST /v1/ingestion/outcomes/attribution` (`ope` scope) joins outcomes to decisions by explicit `decision_id` or user/session inside the event-time window, checks selected-item membership, fails explicitly above `max_scan_rows=5000` rather than truncating, and accepts all `OUTCOME_TYPES` including `not_interested`. Responses expose additive conflict/dead-letter counts and warnings.

**Reason:** The previous pass's product matrix claimed decisions/outcomes were complete, but the durable ledger was never instantiated by the app. Silent duplicate treatment of conflicting payloads also hid data-integrity problems.

**Consequence:** Outcomes and decisions survive restart and are attributable in-product. The first implementation was challenged by the independent audit because the in-memory event set, online logger and server-generated timestamps bypassed or broke these rules; the final implementation and regression tests cover live and restarted identical retries (200 replay), live and restarted envelope/outcome conflicts with DLQ, changed-payload 409s, and attribution cap/filter (`tests/test_outcome_integration.py`, `tests/test_ingestion.py`). Limits remain: event log, outcome DB and control-plane snapshot are separate SQLite files with no cross-store transaction/outbox; there is no automatic reconciliation, no decision/outcome dead-letter list/replay API or UI; existing local outcome DBs are migrated with `response_json` / `ts_client_supplied` columns but pre-change rows' old hashes are not migrated; enabling the ledger adds a synchronous committed SQLite write per rank (measured ~+17 ms P50 / ~+47 ms P95).

## ADR-015 — Break the persistence/PostgreSQL import cycle with a shared snapshot contract

**Decision:** Move the shared snapshot codec/validation contract into `snapshot_contract.py`; `persistence.py` and `postgres_store.py` import it, and `persistence.py` continues to re-export the public names used by callers and tests.

**Reason:** Mutual imports between the control-plane store and PostgreSQL adapter made module import order fragile and blocked clean layering. The independent import-graph check reported one cycle before the fix and zero after.

**Consequence:** Import graph: 30 modules, 43 edges, 0 cycles. Public persistence API unchanged; full suite, mypy and Ruff pass.

## ADR-016 — Keep SQLite WAL as the local default; keep PostgreSQL optional and single-writer

**Decision:** Retain SQLite WAL with `synchronous=FULL`, `BEGIN IMMEDIATE` writes and guarded snapshot snapshots for local/single-host operation. Keep the PostgreSQL snapshot adapter and tenant-scoped RLS helper as an optional integration-tested component, not a claimed production control plane, until API handlers use tenant-bound persistence and deployment wiring exists.

**Reason:** The actual local workload is single-host; introducing a mandatory PostgreSQL cluster would add operational surface without fixing multi-process coherence unless handlers and deployments are migrated. Embedded PostgreSQL tests show the adapter works, but it is not wired into the API and remains single-writer snapshot.

**Consequence:** Multi-process Ops↔Customer state, HA, failover, connection pooling, PostgreSQL backup/PITR and migration down-rollback remain open high blockers (BLK-02/03/04). Revisit when shared runtime/tenant isolation becomes required.

## ADR-017 — Defer object storage, Redis, streaming engines and analytical storage adapters

**Decision:** Do not add object storage, Redis, Kafka/Flink/Redpanda or a warehouse as required runtime infrastructure. Local SQLite files and filesystem artifacts serve the current single-host workload; existing optional lakehouse/Redis adapters remain optional research code.

**Reason:** No actual workload in the supported scope needs distributed streaming or a warehouse, and no broker/cloud dependency is available. Adding them would create untested operational complexity and contradict the project rule to keep offline Python separate from the C++ ring. Technology evaluation in the architecture audit shows SQLite meets local durability semantics and exposes where it fails (multi-writer, horizontal scale).

**Consequence:** No new infrastructure dependencies were introduced. Streaming/warehouse requirements are documented as blockers only for future scale-out use cases; add them only with measured need and operational ownership.

## ADR-018 — Serve with NumPy/exact retrieval; keep FAISS and PyTorch offline/optional

**Decision:** Live serving stays on the NumPy/exact retrieval path with optional FAISS adapters exposed only through retrieval-backend configuration/status. The PyTorch DCNv2-MMoE ranker and Guo temperature scaling remain offline-training/benchmark artifacts with tested NumPy export parity; they are not wired into `/v1/rank`.

**Reason:** On the 87,585-item retrieval benchmark, exact NumPy achieved recall@K 1.0 at P50 1.893 ms; untuned FAISS HNSW reached P50 0.176 ms but recall@K 0.0473, and IVF recall 0.5836, so defaulting to ANN would silently degrade quality. Online ranking quality is weak and the neural ranker is not production-validated; serving it would overstate maturity.

**Consequence:** Small catalogs use exact retrieval; large-scale ANN needs tuned recall/latency benchmarks before being enabled. Real-data ranking quality remains a high blocker (BLK-05).

## ADR-019 — Add a guarded SQLite backup/verify/restore CLI with manifest integrity checks

**Decision:** Add `causal_stream.backup` and `python -m causal_stream.backup` supporting online SQLite backup, SHA-256 manifest with table counts and `PRAGMA integrity_check`, verify, and two-phase guarded restore. Restore requires `--force` for non-empty targets, refuses path traversal/symlink escapes, stages and fully validates (checksum/integrity/counts) every file in a sibling directory before touching the target, then applies files with `os.replace` while saving previous files and SQLite WAL/SHM/journal sidecars in a rollback directory; any copy or replace failure restores every touched file/sidecar.

**Reason:** The control-plane snapshot has write-time guards, but no tested way to recover the event/feature/outcome SQLite stores. Recovery behavior must be exercised; a manifest plus guard rails prevents silent partial/corrupt restores.

**Consequence:** Tests cover WAL crash recovery, uncommitted-transaction exclusion, tamper/truncation refusal, traversal refusal, stale-WAL cleanup, successful rollback drill, and injected staging-copy / commit-replace failures proving byte-identical target and sidecar preservation with no leftover `.restore-*` directories (`tests/test_backup.py`, 3 tests); CLI backup/verify/restore demo exited 0. The independent audit found the first restore was not atomic and overclaimed rollback; that is fixed. Limits: manual execution only, no scheduling/retention/offsite/encryption; manifest is unsigned against whole-backup replacement; `backup.py` branch coverage 76%; PostgreSQL backup/PITR remains open. See BLK-04/13.
