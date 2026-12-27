# API Reference

Date: 2026-12-25 (updated for the final product upgrade). Base paths: Customer API `/v1`, Ops API `/v1/ops`. OpenAPI is available from the FastAPI apps at `/docs` and `/openapi.json` when enabled. Exact schemas remain authoritative in `src/causal_stream/api.py` and `internal_api.py`.

Final-upgrade additions: verifiable `decision_record` on preview and rank responses, including degraded/fallback records; `evidence_source` and customer-facing `explanation` on OPE reports; feature contract lifecycle fields (`entity`, `owner`, `description`, `missing_value_policy`) plus `registry`/`freshness` diagnostics in `GET /v1/features`; optional `long_tail` candidate source and objective weight.

## 1. Authentication, scopes and limits

- Customer requests use `X-API-Key` or (when configured) `Authorization: Bearer <JWT>` verified by OIDC settings. Missing/invalid credentials return 401/403.
- Scopes: `admin`, `read`, `rank`, `events`, `ope`, `features`. Tenant override fields must match the authenticated tenant.
- Ops uses `X-Ops-Key` and optional `X-Ops-TOTP`; TOTP codes are single-use.
- Default body limit: 5 MiB (`CAUSALSTREAM_MAX_BODY_BYTES`), oversized requests return 413.
- Per-client-address rate limits apply (default 600/min; env `CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE`, `CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE`), returning 429. The address is derived from the trusted peer/proxy setting, not the presented credential. `/healthz` is exempt.
- Failed auth may trigger temporary per-client-address backoff (`CAUSALSTREAM_AUTH_FAILURE_THRESHOLD`, `CAUSALSTREAM_AUTH_FAILURE_WINDOW_SECONDS`, `CAUSALSTREAM_AUTH_BACKOFF_BASE_SECONDS`, `CAUSALSTREAM_AUTH_BACKOFF_MAX_SECONDS`) and writes audit events. Counters and backoff state are process-local.
- Error shape is FastAPI detail (`{"detail": "..."}`); validation failures return 422, not-found 404, unauthorized 401, forbidden 403, conflicts 409 where applicable.

## 2. Catalog management routes

### `GET /v1/catalog/items?limit=100`

Requires `read` scope. `limit` must be in `[1, 1000]`. Returns catalog items sorted by item ID: `tenant_id`, `count`, `total`, `items` with `item_id`, `embedding`, `features`, `uplift`, `popularity` and `metadata`.

### `POST /v1/catalog/items`

Requires `admin` scope (a read-only key receives HTTP 403). Upserts 1–1000 items.

```json
{
  "tenant_id": "acme",
  "items": [
    {
      "item_id": 999,
      "embedding": [0.1, 0.2, 0.3, 0.4],
      "features": [0.5],
      "uplift": 0.0,
      "popularity": 0.0,
      "metadata": {"name": "Example item", "category": "demo", "price": 42, "available": true}
    }
  ]
}
```

`item_id ≥ 0`; embedding length 1–512 with finite values; optional features length ≤ 128 with finite values; uplift and popularity finite. Metadata accepts name, categories/category, price, available/eligibility, sponsored and business signals used by recommendation constraints. Returns the upsert summary. The Studio Features & Streams catalog form calls this route for add/update.

## 3. Recommendation routes

### `GET /v1/recommendations/overview`

Requires `read` scope. Returns `templates` (flat template metadata including objective weights, constraints, rerank and candidate sources), `experiences`, `active_experience`, catalog counts, `workflow` steps (catalog step text now points to Features & Streams), `quality`, `funnel`, `candidate_sources`, `personalization_modes`, `model` (`version`, `serving_artifact_digest`, `policy_version_id`, `policy_name`) and `generated_at`. Studio also uses caller scope information from `/v1/overview` to gate controls; the API enforces scopes.

### `POST /v1/recommendations/experiences`

Requires `admin` scope.

```json
{
  "name": "Homepage personalization",
  "template_id": "homepage_personalization",
  "k": 10,
  "objective": {"primary": "conversion", "weights": {"relevance": 0.4, "conversion": 0.35, "revenue": 0.25}},
  "constraints": {"exclude_categories": ["restricted"], "min_price": 5, "max_price": 500, "sponsored_cap": 0.1, "max_per_category": 3},
  "rerank": {"diversity_weight": 0.15, "novelty_weight": 0.05}
}
```

`objective` also accepts a flat weight map, including optional `long_tail` (default `0.0`). `constraints` accepts `blocked_categories` as an alias for `exclude_categories`; `max_sponsored` is accepted. `candidate_sources` accepts `long_tail` with parameters `tail_fraction` in `[0.01, 0.99]` (default `0.5`) and `exploration_weight` in `[0, 1]` (default `0.2`); it selects items at or below the catalog popularity quantile, scoring a blend of seed/profile affinity and tail exploration. Returns `{"experience": {...}}`. Invalid template/config returns 422. New experiences persist in the tenant snapshot.

### `POST /v1/recommendations/preview`

Requires `read` or `rank` scope (read-only keys may preview).

```json
{
  "experience_id": "exp_...",
  "user_id": "u0",
  "session_id": "s1",
  "context_features": {"device": 1, "hour": 20},
  "k": 10,
  "exclude_item_ids": [103, 107]
}
```

Returns ranked `items` (rank, item ID, score, score components, contributions, source, categories, price, sponsored flag, explanation), `funnel`, `source_contributions`, `constraints_applied`, `fallback`, `model`, `latency_ms`, `retrieval_pool_size`, `retrieval_index_version`, `decision_record` and explicit non-incremental explanation text. Context values must be finite; malformed IDs/context return 422. Repetition suppression removes only positively consumed items (`recent_items`), not impressed items.

`decision_record` follows schema `causalstream.decision-record.v1`: `decision_id` (request ID), `tenant_id`, `project_id` (currently the tenant ID), `decision_type`, `context` (as-of, feature contract hash/version, context features, cold start, personalization mode), `candidates` (item, rank, source, score, components, contributions, explanation, propensity), `policy` (experience ID, policy version IDs, served/logging/target/baseline policy names, approval status/approved_by/approved_at, constraints, config digest), `model`, `propensity` (`available`, `values`, `note`), `provenance` (source contributions, retrieval pool size, index version, funnel), `execution` (`status`, `slate_item_ids`, `latency_ms`), `outcome_linkage`, `evaluation_eligibility` (`eligible_for_ope`, required flags, reasons), `immutable_evidence_refs` (stable identifiers, not stored WORM evidence), `answers` (`why`, `alternatives`, `evidence`, `risks_and_assumptions`, `approved_by`, `after_rollout`, `reproduce`) and `record_digest` (canonical strict-JSON SHA-256, an integrity checksum not a signature). Preview records use `execution.status` `preview_only` or `fallback` and are OPE-ineligible. `POST /v1/rank` responses use `execution.status` `served` with logged item propensities and are OPE-eligible when propensities are valid; degraded rank paths (`kill_switch_fallback`, `empty_catalog`, `no_candidates`, `timeout_fallback`) return a verified `decision_record` with `execution.status="fallback"` and are OPE-ineligible. Served rank records include the policy config/version IDs, approval metadata when a policy version exists, source contributions, retrieval pool/index version, constraints applied, per-item explanations and reproduction inputs (`user_id`, `k`, context, config, as-of). `answers.approved_by` is populated from an approved policy version when one exists and is otherwise `null`; outcomes and after-rollout results are linked later through `decision_id`/`request_id`, not at decision time. Identical request IDs replay the same record. Verify with `causal_stream.decision_lifecycle.verify_decision_record(record)`.

### `POST /v1/recommendations/evaluate`

Requires `ope` scope (a read-only key is denied; the Studio disables the control for non-`ope` keys).

```json
{"experience_id": "exp_...", "k": 10, "max_users": 200}
```

Returns a persisted report: `report_id`, `tenant_id`, `experience_id`, `status` (`OBSERVED_OFFLINE` or `SYNTHETIC`), `quality` (metrics, baselines, retrieval, calibration), `business` observed outcomes, `assumptions`, `limitations`, `k`, `users_evaluated`, `users_available`, `model`, `generated_at`, `audit_id`. Empty catalog returns 422. Reported outcomes are not incremental lift.

### `GET /v1/methods?family=&status=`

Requires `read` scope. Returns the unified method registry: `total`, `by_family`, `by_status`, `status_definitions` and `methods` (identifier, family, status, task/dataset compatibility, input schema, feature requirements, training/inference interfaces, evaluation protocol, hardware, latency/memory profile, artifact version, dependencies, license, reproduction status, evidence, limitations). Status values are `production_approved`, `native`, `integrated_adapter`, `experimental` and `external_reference`; external references are never reported as integrated.

### `GET /v1/recommendations/retrieval/status`

Requires `read` scope. Returns the tenant's retrieval configuration and index diagnostics: configured flag, index version/build time/age, backend, item and edge counts, configured candidate sources and repetition policy. When no retrieval index is loaded it reports `configured: false` and a reason; no latency or utilization values are fabricated.

## 4. Experimentation and ingestion routes

- `POST /v1/experiments/analyze` — accepts experiment ID, arms/counts, treatment/control arrays, optional pre-period arrays for CUPED, alpha, sequential method/threshold, segments (values as `[treatment, control]` or `{"treatment": [...], "control": [...]}`), `min_segment_size` (≥2), correction, switchback and power/MDE fields. Returns analysis diagnostics; invalid input returns 422.
- `GET /v1/ingestion/status` — returns `enabled`, store health/counts or disabled reason.
- `GET /v1/ingestion/dead-letters?scope=events|features|outcomes&limit=100` — lists dead letters for the configured durable event store, feature history or outcome log (requires `events` scope).
- `POST /v1/ingestion/dead-letters/replay?scope=events|features|outcomes&limit=...` — replays dead letters idempotently (requires `events` scope).
- `GET /v1/ingestion/replay?consumer=api&limit=100&reset=false` — replays durable tenant events from a named consumer cursor (requires `events` scope).
- `POST /v1/features/history/query` — bitemporal PIT feature-history query when configured; unconfigured stores report disabled (`409` where a write/query needs a store).

## 5. Existing route groups retained

- Health: `GET /healthz`.
- Overview, feature contracts/features, ranking, rankers/policies/approvals, events, OPE evaluate/logs/reports/evidence/slate evaluate, rollout, keys, experiments/OPE evidence, audit.
- `POST /v1/features/contract` accepts optional `entity` (default `entity`), `owner` (default empty), `description` (default empty) and `missing_value_policy` (`reject` default or `fill_zero` for numeric/bool features; string features reject `fill_zero`). `GET /v1/features` returns `registry` (entity, owner, schema, per-feature ownership/missing policy, dependencies) and `freshness` (fresh/stale entities, per-feature coverage and missing counts, mean/oldest entity age, freshness lag, lineage). Point-in-time `read_training`/`read_serving` and leakage-audit behavior are unchanged and tested.
- Ops (staff key): `GET /v1/ops/methods`, `GET /v1/ops/retrieval` (registry summary and per-tenant retrieval index health for the Models & Indices view), in addition to health, tenants, rollout/kill switch, stream health, audit (JSON/CSV/filter), audit integrity/lineage and evidence verify.

## 6. Environment variables

| Variable | Purpose |
| :--- | :--- |
| `CAUSALSTREAM_MAX_BODY_BYTES` | Request body limit (default 5 MiB) |
| `CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE` / `CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE` | Per-client-address rate limits |
| `CAUSALSTREAM_AUTH_FAILURE_THRESHOLD` / `_WINDOW_SECONDS` / `_BACKOFF_BASE_SECONDS` / `_BACKOFF_MAX_SECONDS` | Failed-auth backoff per client address |
| `CAUSALSTREAM_OIDC_ISSUER`, `_AUDIENCE`, `_JWKS_JSON`, `_JWKS_URL`, `_HMAC_SECRET`, `_ALLOW_INSECURE_HTTP`, `_LEEWAY_SECONDS`, claim env vars | Optional local OIDC/JWT verification |
| `CAUSALSTREAM_REQUIRE_SEPARATION_OF_DUTIES` | Opt-in creator/approver separation |
| `CAUSALSTREAM_STATE_DB_PATH` (or constructor `state_db_path`), `CAUSALSTREAM_INGESTION_DB_PATH`, `CAUSALSTREAM_FEATURE_HISTORY_DB_PATH` | Local SQLite durability |
| `CAUSALSTREAM_AUDIT_OUTBOX_DB_PATH` | Optional SQLite path for the durable tenant-audit mirror outbox when tenant audit mirroring is configured. If unset with SQLite state, defaults to `<state_db_path>.audit_outbox.sqlite3`; otherwise the outbox is process-memory. |

See `CUSTOMER_ONBOARDING.md` and `OPERATIONS_RUNBOOK.md` for workflow examples.

## 7. Ops ingestion and recovery routes (2026-12-25)

Staff authentication (`X-Ops-Key`, optional `X-Ops-TOTP`) is required. Successful cross-tenant reads and writes are recorded in the hash-chained audit log; failed tenant validation (for example an unknown tenant) returns an error before the dead-letter read audit entry is written.

- `GET /v1/ops/ingestion` — sanitized durable-ingestion status across tenants: store availability, fleet totals, per-tenant ingestion/dead-letter counters and recent queue/diagnostic fields; records audit action `ops.ingestion.list` (`scope: cross_tenant_read`). No raw tenant payloads are returned.
- `GET /v1/ops/ingestion/dead-letters?tenant_id=<id>&scope=events|features|outcomes&limit=100` — lists one tenant's open dead letters for triage (`tenant_id` 1-40 chars, `limit` 1-1000, default 100). Records audit action `ops.ingestion.dead_letter.list`.
- `POST /v1/ops/ingestion/dead-letters/replay` — body `{"tenant_id":"<id>","scope":"events|features|outcomes","limit":100}`; replays open dead letters idempotently for that tenant/scope and returns replay counts/failures. State layer records audit action `ingestion.dead_letters.replay` with the staff actor. Invalid input returns 422; unavailable durable stores return a clear state error (not fake success).

### Tenant-audit mirror outbox (2026-12-25)

When a PostgreSQL restricted-role tenant audit mirror (`TenantScopedStore`) is configured, each tenant-attributed audit entry is appended to the durable hash chain and enqueued in a SQLite outbox before ordered delivery in the request path. Delivery is at-least-once with an idempotent `(tenant_id, event_key)` upsert; rows are delivered in audit-id order per tenant with bounded exponential backoff, and exhausted rows move to dead letters. An unresolved dead-letter row blocks newer rows for the same tenant so later audits cannot overtake it; explicit dead-letter replay clears the block and drains in audit-id order. Pending, dead-lettered or unpersisted entries fail closed for tenant-scoped audit reads (`503`) and make `audit_integrity.valid` false. Unpersisted markers are durable gap records in the control-plane snapshot and survive restart. When an outbox enqueue fails, a direct mirror write is attempted only if the tenant has no pending, dead, older-gap or newer direct-write row; otherwise (or if the fallback fails) a durable gap is recorded. Delivered outbox rows are pruned with defaults of 10,000 rows retained per outbox and 7 days max age. Ops outbox read/retry staff actions are recorded globally (`tenant_id=null`) with `target_tenant_id` in the detail so polling a dead-lettered tenant does not grow its backlog. Historical `tenant_audit_write_errors` remain exposed but do not keep readiness invalid after the outbox drains.

- `GET /v1/ops/audit/outbox?tenant_id=<id>&limit=100` — Ops key (+ TOTP); returns `outbox` status (`enabled`, `backend`, `durable`, `pending`, `delivered`, `dead`, `retries`, `unpersisted`, `write_errors`) and `dead_letters` metadata (no payload bodies). Audited action `ops.audit.outbox.read`.
- `POST /v1/ops/audit/outbox/retry` — body `{"tenant_id": null, "include_dead": false}`; makes pending rows due, optionally replays dead letters with a fresh attempt budget, delivers them, and returns counts plus updated outbox status. Audited action `ops.audit.outbox.retry`. Returns HTTP 409 when tenant audit mirroring/outbox is not configured.

Customer equivalents remain `GET /v1/ingestion/status`, `GET/POST /v1/ingestion/dead-letters[/replay]` (events scope required; customer replay actor is `customer:<key_id>`). The Studio Features & Streams and Ops Stream Health tabs use these routes. `POST /v1/features/history/query` serves the durable feature-history panel when the feature store is configured.

### OPE strict overlap policy (2026-12-25)

`POST /v1/ope/evaluate` accepts `strict_overlap` (boolean, default `false`), `min_ess_fraction` (default `0.0`, also used by the promotion gate) and `evidence_source` in `synthetic|retrospective|prospective|unspecified` (default `unspecified`). The default mode keeps the report and emits warnings when rows fall below `support_floor`, when the ESS fraction is below `0.1`, or when weights are clipped. With `strict_overlap: true`, weak overlap (any active row with propensity below `support_floor`) or an ESS fraction below `max(0.1, min_ess_fraction)` returns HTTP 422 and no report/gate is stored. Invalid propensities (non-finite, zero/negative or outside `(0, 1]`) always return 422.

Final-upgrade reports also include `evidence_source` and `explanation`: `tested` (estimand, estimators, primary estimator/value and its role, separate `change_estimator`, baseline value/source), `data` (rows, clusters, bootstrap count, `origin_verified_by_server=false`), `change` (paired DRos delta or primary-minus-baseline, CI, status `improved|regressed|uncertain|not_computed`, interpretation), `confidence` (level, ESS, ESS fraction, overlap fraction, warnings, gate passed, failed checks), `supports`, `does_not_support` and `assumptions`. For a paired-DRos change, `supports` reports the paired difference and interval separately from the primary candidate policy-value estimate. The explanation states that synthetic/unspecified rows are not real-world causal evidence and that non-prospective reports are not randomized/online A/B evidence; `evidence_source` is caller-declared, not server-verified. Studio Experiments renders this explanation in the report panel.

Canonical evaluation protocol v2 and its artifact paths are documented in `docs/CANONICAL_EVAL_V2_PROTOCOL.md`; v1 evidence at `benchmarks/results/canonical_eval_*.json` remains frozen and must not be regenerated.
