# CausalStream Product Specification

Date: 2026-12-24. Branch: `v1.0-rc1-source`. Baseline commit: `9e9d06b`; recommendation fix and research harness commit `7a49768`; final UI/docs/evidence local commits on this branch.

## 1. Product purpose

CausalStream is a causal decision-evaluation and policy-safety layer for real-time ranking and recommendations. It lets a customer team:

1. Ingest catalog, interaction and feature data with point-in-time correctness.
2. Retrieve and rank items with a configurable recommendation engine.
3. Log decisions with exact propensities and outcomes.
4. Evaluate policy value with paired off-policy evaluation (OPE) and statistical diagnostics.
5. Approve immutable policy versions and promote traffic through guarded rollout stages.
6. Produce verifiable evidence bundles, lineage records and an audit trail.
7. Operate customer tenants from a customer Studio and a separated internal Ops console.

The product is an evaluation and control plane. It is not a general feature store, warehouse, message broker or model-training platform. It integrates with those systems through APIs and explicit formats.

## 2. Users and surfaces

| User | Surface | Main jobs |
| :--- | :--- | :--- |
| Customer admin | Studio, Customer API | Catalog and feature contract setup, ranker registration, policy approval, recommendation experiences, rollout, keys |
| Customer analyst / operator | Studio, Customer API | Preview recommendations, run offline evaluations, run OPE, inspect evidence and metrics |
| Read-only viewer | Studio with `read` scope | Browse overview, previews, evaluations and reports without mutation |
| Platform engineer / SRE | Ops console, Ops API | Tenant health, stream status, kill switch, audit inspection, evidence verification |
| Data / ML engineer | API, Python modules | Durable ingestion, replay, feature history, experiments, offline benchmarking |

## 3. Functional scope

### 3.1 Recommendations

- Built-in templates cover homepage, related products, frequently bought together, similar items, personalized feed, search ranking, trending, next best action, content, cross-sell, sponsored ranking and notifications.
- An experience stores objective weights, hard constraints, candidate sources, re-ranking controls, slate size `K`, retrieval depth and personalization mode.
- The serving path is: user/context → profile and point-in-time-visible interactions → multi-source candidate retrieval (two-tower cosine, item-item, content, popularity, trending, cold-start) → hard filtering → multi-objective scoring → optional MMR/XQuAD diversity re-ranking → ranked slate with provenance and explanations.
- Preview is available to read-only callers and returns the candidate funnel, source contributions, score components and the explicit statement that predicted scores are not measured incremental outcomes.
- Evaluation uses a temporal per-user holdout, compares against popularity and embedding-cosine baselines under the same constraints, and reports retrieval, ranking, recommendation-quality, calibration, candidate-source and observed-business sections separately.
- Catalog, experiences, evaluations and ingestion state persist in the configured SQLite state database for this single-host deployment.
- Features & Streams includes catalog management: a sortable list plus an admin-gated add/update form backed by `GET/POST /v1/catalog/items` (client validation and server validation; read-only keys cannot save).
- Repetition suppression removes only positively consumed items (`recent_items`), not impressions. Objective weights renormalize over signals available on the profile; missing business predictions stay zero and are labelled.

### 3.2 Causal ranking and OPE

- The existing `/v1/rank` path uses two-stage retrieval/reranking, deterministic cold-start fallback and policy-version provenance.
- Logging carries exact action/slate propensities, model and policy identities, feature-contract hash and reward joins.
- OPE includes IPS, SNIPS, DR-OPE, shrinkage DRos, Switch-DR, bootstrap intervals, paired differences, effective sample size, support diagnostics, sensitivity checks and segment checks.
- The fail-closed promotion gate is unchanged from the prior release baseline; this pass adds integration coverage around new modules and does not weaken gate checks.

### 3.3 Experimentation and statistical methods

- `experimentation.py` provides SRM, sequential tests (empirical Bernstein and mSPRT), CUPED variance reduction, segment analysis, switchback analysis, Holm correction, power/MDE helpers and analysis reports.
- `/v1/experiments/analyze` exposes these methods with finite-number validation, 422 mapping for invalid inputs, and treatment/control validation.

### 3.4 Durable ingestion and feature history

- `ingestion.py` provides a SQLite-backed durable event log, dead-letter queue with replay, decision and outcome tables, and a bitemporal feature history store with availability/correction semantics and dead letters.
- `/v1/ingestion/status`, `/v1/ingestion/dead-letters`, `/v1/ingestion/dead-letters/replay`, `/v1/ingestion/replay` (consumer cursor replay) and `POST /v1/features/history/query` are wired to configured stores.
- When durable stores are not configured, status explicitly reports `enabled: false` with a reason instead of simulating durability.

### 3.5 Enterprise security controls

- Tenant API keys with scopes (`admin`, `read`, `rank`, `events`, `ope`, `features`), isolated Ops credentials and Ops TOTP with single-use replay protection.
- Optional local OIDC/JWT bearer verification configured by environment variables; HMAC, static JWKS, JWKS URL and claim mapping are supported.
- Request body size limit, per-client-address sliding-window rate limits for Customer and Ops APIs, failed-auth backoff and audit entries, CSV formula neutralization, opt-in separation of duties, tenant-isolation checks and evidence signing.
- Studio and Ops apply scope-aware UI gating (create, catalog save, bind, feature writes, evaluation, rollout, keys, OPE/slate, policy approval, kill switch) with inline notices; the API remains the enforcement point. Direct read-only probes return 403.
- These are local controls. External identity, KMS, SIEM and shared-database enforcement remain external dependencies.

## 4. Non-functional requirements

| Requirement | Local target | Status |
| :--- | :--- | :--- |
| Test coverage | ≥ 85% branch coverage | 89.01% observed (412 passed, 0 skipped; 1 Starlette/httpx deprecation warning) |
| Static quality | Ruff, format, mypy, Bandit clean | Pass |
| Repeatable dependencies | `uv lock --check` passes | Pass |
| Local persistence | Survive process restart with SQLite path | Implemented and tested on one host |
| Input safety | Bounded body/rate/number validation | Implemented and tested locally |
| Leakage safety | Point-in-time reads and temporal evaluation split | Implemented and tested locally |
| Browser UX | Desktop and 390 px mobile, loading/empty/error/read-only states | Verified in cloud browser 2026-12-24 for Studio (onboarding, recommendations, catalog add, preview, evaluation, read-only, policy approval, rollout/rollback/reset) and all Ops tabs (kill switch, audit filter/export, evidence input validation); 0 body overflow, 0 console errors. Error/Retry was not re-run this pass |
| Recommendation quality | Fair synthetic baseline comparison | Corrected full-truth benchmark: engine NDCG@10 0.2222 vs cosine 0.1725 and popularity 0.0356 (seed 42). Canonical 5-seed temporal validation: `engine_rank` 0.1702 vs cosine 0.1251 (+0.0450 [+0.0129, +0.0782]); locked final test: `engine_rank` 0.2081, relevance-only 0.2309, cosine 0.1879, popularity 0.0408. Synthetic only; objective-weight conflict unresolved, cold-start and MMoE calibration weak |
| Design tooling | Offline 21st.dev check plus direct design review | 0 errors, 6 accepted table min-width warnings, 158 info findings; live 21st component search blocked by missing login token |
| Production deployment | Multi-replica, HA, cloud apply | Blocked by external infrastructure |

## 5. Out of scope for this release

- Shared multi-writer transactional database, row-level security or multi-replica coordination.
- Kafka, Flink, Redpanda, warehouse-native connectors or a real-time feature store.
- External IdP/SAML/SCIM lifecycle, KMS/HSM asymmetric signing or immutable remote audit.
- Public-dataset or live-customer causal validation and fixed-hardware production SLO certification.
- A general model-training, model-registry or feature-store product.
