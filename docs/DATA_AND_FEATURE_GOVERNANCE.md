# Data and Feature Governance

Date: 2026-12-24. Applies to the local single-host release on branch `v1.0-rc1-source` (baseline `9e9d06b`, recommendation fix and research harness `7a49768`, final local commits).

## 1. Data domains

| Domain | Examples | Owner | Local storage |
| :--- | :--- | :--- | :--- |
| Tenant and identity metadata | Tenant, API key hashes/scopes, Ops keys, audit | Platform admin | State snapshot SQLite + audit JSONL |
| Catalog | Item ID, embeddings, categories, price, availability, popularity, quality/business signals | Customer data/ML | Tenant state and snapshot |
| Interaction/exposure events | Impression, click, conversion, purchase, skip, reward/value, timestamps, session/user | Customer app/analytics | State plus optional durable SQLite event log |
| Outcomes and decisions | Logged decision rows, predicted values, propensities, reward joins | Platform / customer | State plus optional durable SQLite tables |
| Feature history | Entity, event time, availability time, correction sequence, features | Customer data engineering | Optional durable SQLite feature history |
| Derived models/reports | OPE reports, evidence bundles, recommendation evaluations | Platform governance | State snapshot and downloadable artifacts |

## 2. Point-in-time and leakage policy

- Feature reads are bounded by both valid time and knowledge cutoff: records satisfy `event_ts <= as_of_ts` and `available_at <= knowledge_ts`. Late or corrected records are appended with later sequence/availability and do not rewrite history.
- Duplicate event IDs are idempotent/deduplicated per tenant in the durable log; rejected records go to a dead-letter queue with reason and payload.
- Catalog and event timestamps supplied to recommendation preview/evaluation must be finite. The evaluation split uses each user's latest positive rows held out by `(event_ts, event_id)` and never trains on rows at or after the split.
- Preview and evaluation do not silently fill interaction history with future or cross-user events.

## 3. Feature contracts

- Existing feature-contract API stores schema, transform spec, dependencies, version and staleness TTL, and binds a hash to decisions and evidence.
- Tests verify stale reads fail and that contract changes produce a new hash. Cross-tenant feature events are isolated.
- For recommendations, catalog embeddings (length 1–512, finite) and metadata are validated at ingest through `POST /v1/catalog/items` (admin scope, batch 1–1000). Studio **Features & Streams** exposes catalog listing for read keys and an admin-gated add/update form; the form sends the same API payload and does not bypass validation. The serving response exposes model version, artifact digest and policy identity; it does not claim a feature-contract hash unless one is bound by the existing rank path.
- Catalog items can be updated by item ID; replacement semantics apply. Ingestion of real data requires an explicit retention and correction policy before a pilot.

## 4. Durable ingestion and replay semantics

- Durable event log status exposes counts/health through `/v1/ingestion/status`. DLQ listing and replay are explicit; replay is bounded and idempotent by event ID.
- Durable feature history exposes point-in-time query routes and feature dead letters.
- When durable stores are not configured, status returns `enabled: false` with a reason. Callers must not infer durability from the in-memory state store.
- **Boundary:** SQLite is local/host-local durability. Kafka, Flink, Redpanda, warehouse ingestion, retention policies and multi-replica consumers are not present.

## 5. Data quality and validation

- API models reject non-finite floats, unknown fields where strict models are used, oversized context, out-of-range K/max_users and malformed segment structures.
- Catalog items require item IDs and valid embeddings/metadata; constraints and evaluation depend on availability/eligibility flags being explicit.
- Recommendation evaluation reports data sufficiency through `users_evaluated`, `users_available`, empty-metric behavior and explicit status/limitations fields. Sparse seeded histories can yield zero ranking metrics; the UI shows that rather than inventing values.
- Recommendation repetition suppression uses only positively consumed history (`recent_items`); impressed-only items remain eligible. Evaluation splits are strictly temporal and cap the knowledge cutoff at split time.

## 6. Privacy, retention and deletion

- The local demo uses synthetic data only. No PII classification, data-subject deletion workflow, field-level encryption or retention scheduler is implemented in this release.
- Audit records are append-only in local JSONL; deletion is not silently supported. A production deployment needs documented retention, legal hold, deletion and PII-minimization policies integrated with the chosen store and SIEM.
- Public datasets and customer production data were not ingested in this pass; privacy and licensing review remains required before any real-data pilot. Prior exploratory public slices (if referenced in README) are historical and were not re-run.
