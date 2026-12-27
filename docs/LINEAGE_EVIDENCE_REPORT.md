# Lineage and Evidence Integrity Report

> **Historical report (release-hardening pass).** For the 2026-12-24 final completion pass, current numbers are **412 tests / 89.01% branch coverage**; this file is a historical 2026-12-23 report retained for detail. Current evidence is in `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/RELEASE_READINESS.md`, `docs/SCIENTIFIC_VALIDATION.md`, `docs/SECURITY_ASSESSMENT.md`, `docs/UI_ACCEPTANCE_REPORT.md` and `docs/KNOWN_LIMITATIONS.md`. Statements below that cite 397/88.93%, 255/88.41%, old recommendation benchmark values or superseded statuses are historical. Quality elevation pass (2026-12-24 later): see `docs/QUALITY_BASELINE.md`, `docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md` and `docs/QUALITY_SCORECARD.md`; corrected benchmark NDCG@10 is 0.2222 vs cosine 0.1725, canonical locked final-test `engine_rank` is 0.2081, and production is not approved.


Date: 2026-12-23. Scope: `src/causal_stream/lineage.py`, `src/causal_stream/evidence.py`,
`src/causal_stream/internal_api.py`, `tests/test_lineage.py`, `tests/test_lineage_api.py`
and `tests/test_evidence_integrity.py`.

## 1. OpenLineage audit export

`GET /v1/ops/audit/lineage` projects hash-chained audit entries into an
OpenLineage-compatible `RunEvent` subset. The route stays Ops-only, audits the
export as `ops.audit.lineage_export`, and fails closed with HTTP 500 when any
selected audit entry cannot be projected. No entry is silently skipped by the
API.

Each event now carries:

| Field | Meaning |
| :--- | :--- |
| `run.runId` | Deterministic unique run id `causalstream:audit:<audit id>` |
| `job.namespace` / `job.name` | Logical namespace (`causalstream`) and audit action |
| `run.facets.causalstream_audit.audit_id` | Audit sequence or string id |
| `...prev_hash` / `...entry_hash` | Original SHA-256 chain values, never dropped or synthesized |
| `...detail` | Detached strict-JSON copy of the audit detail |
| `...lineage_schema_version` | `causalstream-lineage-1.0` |
| `...resource_type` / `...resource_id` | Parsed `kind:identifier` from the audit resource |
| `...relationships` | Stable relationship object: `tenant_id`, `resource_type`, `resource_id`, `report_id`, `policy_name`, `policy_role`, `policy_version_id`, `version_digest`, `artifact_digest`, `model_version`, `input_digest`, `decision`, `rollout_from`, `rollout_to` |

Relationship examples:

- `policy.register` on `policy:candidate_v2` with detail `version_id` links the
  tenant, policy name, role and policy version.
- `policy.approve` / `policy.reject` on `policy_version:<id>` links the decision
  and policy name/role from detail.
- `ope.evaluate` on `report:<id>` links `report_id` and `input_digest`; the
  following `rollout.advance` entry with detail `report_id` links to the same
  report and records `rollout_from` / `rollout_to`.
- Events without optional metadata keep the hash fields and emit `null` for
  absent relationship fields. Non-string optional metadata is preserved when it
  is strict JSON; core fields (`id`, finite `timestamp`, action, both hash
  fields and strict-JSON detail/metadata) fail closed when malformed.

`inputs` and `outputs` remain empty. CausalStream does not record dataset-level
inputs or outputs for these control-plane actions; emitting invented datasets
would be misleading. `project_audit_entries(..., strict=False)` is available to
offline consumers that need `(events, errors)` instead of fail-closed behavior.

## 2. Evidence bundle reproducibility and binding

The existing customer endpoint returns a report copy, binding summary, frozen
evaluation context, exploration-log summary and scoped audit trail. The
evaluation context (rollout stage/fraction, policy names, contract snapshot,
serving model version/artifact digest, policy-version snapshot, approval flag and
log counts) is captured when the report is evaluated and stored in the report.
It does not follow later ranking, logging, catalog or traffic activity. The
serving model version and artifact digest in the report, binding and evidence are
those of the verified target-role serving artifact actually used (candidate when
present, otherwise baseline), not hard-coded default metadata; gate records and
rollout transitions also carry that artifact binding. The evidence module adds
canonicalization and binding checks:

- `canonical_evidence_payload(bundle)` removes only `signature` and the volatile
  top-level `generated_at` / `generated_time` fields. All report, binding,
  evaluation-context, log-summary and audit-trail fields are covered.
- `evidence_content_digest(bundle)` returns `sha256:<hex>` over that canonical
  strict JSON. Repeated reads of the same stored report produce the same digest
  even though `generated_at` changes and unrelated activity occurs.
- The scoped audit trail is read live, but only entries bound to the report are
  included; an unrelated rank, event, catalog change or later policy registration
  does not enter it. A lifecycle event explicitly bound to the report (for example
  a later `rollout.advance` for that report id) appends an audit entry and changes
  the signed bundle as designed. Legacy reports created before the context freeze
  fall back to immutable report fields with no live counters.
- `verify_evidence_binding(bundle)` checks that the top-level `report_id`,
  `tenant_id`, `binding.audit_id`, `binding.input_digest`, policy snapshot,
  policy version records (IDs, version digests, artifact digests, model version,
  status), model/serving/evaluator versions, approval flag, rollout stage and
  eval audit reference match the embedded report. The audit trail must contain
  the matching `ope.evaluate` entry for `report:<report_id>` and
  `audit_trail_complete` must be true.

**Integration completed and hardened in the same pass:** `PlatformState.ope_evidence_bundle` builds the bundle from the frozen report evaluation context (`evaluation_context`) and returns `sign_evidence_bundle_if_configured(bundle)`. When the signing key is unset this returns an unsigned copy with no behavior change; when configured, the returned bundle includes a `signature` object. The digest, audit trail, policy versions/artifact digests, model version and serving artifact digest are bound into verification. The downloaded evidence artifact in `docs/acceptance/downloads/studio-evidence-download.json` has `audit_trail_complete: true` (6 entries) and verified `valid/signature_valid/binding.valid = true` in the browser flow; it remains verifiable after the context-freeze change because canonicalization is unchanged. `test_evidence_evaluation_context_is_frozen_against_unrelated_activity` verifies that a rank plus completed event batch between two evidence reads leaves the digest and context unchanged.

## 3. Optional HMAC signing and key rotation

Environment contract:

| Variable | Purpose |
| :--- | :--- |
| `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` | Active HMAC-SHA256 secret. Minimum 16 characters. Empty/unset means signing is off. |
| `CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID` | Optional key id (1-64 chars: letters, digits, `.`, `_`, `-`). Default is a non-secret fingerprint `key-<12 hex>`. |
| `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS` | Optional JSON object `{"key_id": "secret", ...}` for rotation. Old keys verify old bundles; the active signing key is included automatically. |

A signed bundle contains:

```json
{
  "signature": {
    "algorithm": "HMAC-SHA256",
    "schema_version": "causalstream-evidence-signature-v1",
    "key_id": "primary-2026",
    "content_digest": "sha256:<64 hex>",
    "signed_at": 1700000200.0,
    "signature": "<64 lowercase hex>"
  }
}
```

HMAC-SHA256 covers the canonical payload plus the signature metadata. Verification
uses constant-time comparison and returns structured errors for missing
signature, unknown key, malformed metadata, digest/signature mismatch and
binding mismatch. Signing fails closed when the key is missing, shorter than
16 characters, or settings conflict.

Rotation procedure:

1. Add the old key to `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS`.
2. Set the new key in `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` and a new key id in
   `CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID`.
3. Restart processes. New bundles use the new key id; old bundles verify until
   the old entry is removed from the verify keyring.

The Ops endpoint `POST /v1/ops/evidence/verify` accepts
`{"bundle_json": "<raw downloaded JSON text>", "require_signature": true, "require_binding": true}` (preferred, because it preserves exact numeric tokens such as `1.0` and `-0.0`) or the legacy `{"bundle": {...}}` object form. It limits the bundle to 5 MB, rejects invalid/non-finite JSON and non-object bundles with HTTP 422, returns the verification result with HTTP 200 (including `valid: false` for tampering), and audits `ops.evidence.verify` with tenant, report resource, validity, signature state, key id, binding state and error count. It does not log the bundle or secret.

**Browser acceptance defect fixed:** Studio originally parsed and re-serialized the downloaded bundle in JavaScript, normalizing integral floats and `-0.0`, which changed the canonical digest and made a genuine downloaded bundle fail verification in Ops (`content_digest` and signature invalid). Studio now downloads the raw response bytes via `apiFetchText`, Ops sends the raw textarea as `bundle_json`, and the endpoint strict-parses it. Regression test `test_ops_verify_raw_bundle_json_preserves_numeric_tokens` verifies the raw bundle passes, a JS-normalized numeric variant fails, and malformed/missing/non-object payloads return 422. Ops UI and Studio UI are in `frontend-ops/src/tabs/IncidentTab.tsx` and `frontend/src/tabs/ExperimentsTab.tsx`; screenshots and artifacts are under `docs/acceptance/` and described in [`UI_ACCEPTANCE_REPORT.md`](UI_ACCEPTANCE_REPORT.md).

## 4. Tests and observed limits

Focused tests cover deterministic ids/digests, cross-event relationship
extraction, missing/partial metadata, malformed entries and fail-closed batch
projection, missing/malformed signature metadata, tamper detection, key
rotation, key-id conflict, missing/short keys, exact policy/model/evaluation
binding, real PlatformState evidence reproducibility, raw `bundle_json` numeric
token preservation, and the Ops verification endpoint with audit-chain checks.
Focused evidence/integration/security coverage includes raw `bundle_json`, frozen
context reproducibility and custom-artifact binding tests; the full integrated
suite passed 255 tests at 88.41% branch coverage. Ops evidence verification also
passed in the browser for valid, tampered and empty inputs; OpenLineage download
and 11-event relationship inspection were exercised in the same flow.

Open limits (not claimed as production-ready):

- HMAC signing is symmetric and application-managed. It is not KMS-backed
  asymmetric signing, does not prove timestamp freshness to a third party, and
  requires protecting the shared secret on both signing and verification hosts.
- Evidence is still generated from process-local control-plane state and is not
  stored in an immutable external evidence store. `generated_at` is volatile and
  outside the signed payload by design.
- Audit-chain external anchoring, tail-truncation detection, retention/legal
  hold and SIEM forwarding remain open.
- OpenLineage export remains local JSON. There is no OpenLineage backend
  transport, dataset-level input/output lineage or parent/child run graph.
- Dataset inputs/outputs stay empty until real dataset artifacts are recorded.
