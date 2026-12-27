# Final Release Recommendation — 2026-12-25

## Decision

**Classification: INTERNAL DEVELOPMENT READY.**

CausalStream is **not** production release ready, **not** controlled customer beta ready, and **not** private alpha ready for external customers. It is suitable for single-host internal development, demos, method research and small bounded internal evaluations under the scope below. This decision follows the evidence in the 12 companion deliverables and the independent audit follow-up recorded in [CHANGE_LOG_20261225.md](CHANGE_LOG_20261225.md).

## 1. Supported scope today

| Item | Supported | Not supported |
| :--- | :--- | :--- |
| Customers | Internal engineers, applied scientists, operators using the repository locally | External customers, regulated enterprises, paying tenants |
| Use cases | Local end-to-end demos; PIT feature history evaluation; OPE/statistical method research; policy-gate/rollout workflow walkthroughs; controlled synthetic benchmarks; single-host triage/replay | Commercial recommendation/ranking claims; production causal/uplift/CTR claims; ad serving/fraud/risk decisions; high-traffic serving |
| Workloads | Single process with SQLite; bounded catalogs (synthetic 10K/64-item demo targets); low concurrency (45 s probe at 2 VUs passed; prior 5 VU steady missed 500 ms P95 target); manual backups | Multi-replica, HA, high concurrency, full-catalog pure-Python ranking at real-time SLO, long-running soak (≥24 h) |
| Deployment environments | Local workstation/cloud sandbox, demo stack, single Uvicorn process owning each SQLite DB; Chromium/Firefox | Kubernetes/cloud production, multi-process shared Ops+customer state, Docker/registry deployed images, WebKit-certified UI |
| Data | Synthetic fixtures; frozen public research datasets under their licenses for non-commercial research | Customer personal data without DPIA; licensed commercial datasets; PII/regulated data at scale |
| Security posture | Local API keys/scopes, staff key+TOTP, audit log, app-level hardening, guards on new backup CLI | External SSO/SAML/SCIM/RBAC, KMS/HSM, SIEM/WORM, independent penetration test, encrypted/offsite backups |

## 2. Evidence-backed separation of maturity

### Implemented in the product
- Bitemporal feature history with PIT contracts, schema validation, DLQ/replay and history query.
- Two-stage retrieval/ranking, recommendation experiences/preview/evaluation, rerank constraints, bandits with exact-slate propensity logging.
- OPE estimators/diagnostics, paired evidence bundles, fail-closed promotion gate, rollout stages/rollback, kill switch.
- **New this pass:** durable decision/outcome ledger wired into rank, event ingestion, attribution API, status APIs and Studio; full-envelope/outcome identity digests with live and restart conflict handling, stored rank-response replay for identical retries and 409 for changed payloads; bounded attribution (explicit failure above `max_scan_rows=5000`, `not_interested` supported); atomic SQLite backup/verify/guarded-restore CLI with rollback; import-cycle removal and store lifecycle cleanup.
- Studio (7 tabs) and Ops (5 tabs), 38 customer + 15 Ops `/v1/` routes (including new attribution route), audit hash chain/JSONL, OpenLineage subset, observability hooks.

### Independently verified (local, automated/independent-agent scope)
- Full suite **487 passed, 1 skipped, 88.61% branch coverage** with embedded PostgreSQL tests (fresh post-audit rerun — see evidence logs); Ruff check/format, mypy (31 files), Bandit (0 medium/high), `uv lock --check`.
- Fresh `run_bench.py`, `verify_artifacts.py` (11 artifacts, 22 manifests, 34 dataset hashes, 98 matching code hashes, 60 disclosed drift entries, **0 failures**).
- New regression tests for outcome integration (live and restarted identical retries, changed-payload 409, envelope-only conflict, attribution cap/filter), backup/verify/restore (WAL crash, uncommitted isolation, tamper/traversal guards, rollback drill, injected copy/replace rollback failures), conflict dead-letter/409, and attribution scope.
- Fresh Chromium **17/17** and Firefox **17/17** browser acceptance on a fresh demo stack, rerun after the post-audit backend fixes; Studio build/typecheck; Helm lint/template; Terraform fmt/validate; import graph 0 cycles.
- New local HTTP 45 s soak probe: 1,035 requests, 0 failures, P95 209.57/P99 326.93 ms; new ledger overhead measured (+~17 ms P50/+~47 ms P95 on a 200-item in-process rank).
- One independent agent audit executed after the first commit series; all five findings (live-path event/decision idempotency, envelope identity, stored replay/409, atomic restore rollback, attribution cap/empty slate) were fixed and rechecked (see change log §4). **Not** an external human security, legal, accessibility or data-science audit.

### Benchmarked competitively (including negative results)
- Frozen real-data head-to-head against repository baselines: Last.fm/MovieLens/Amazon/cross-category mostly lose; KuaiRec sampled-candidate positive but full pipeline 0.0000 NDCG@10; MovieLens full pipeline 0.0222 NDCG@10.
- Causal/statistical: OBP fixture parity 2.22e-16; OBD men uniform self-check exact; empirical greedy ESS 0.045 with estimator disagreement; synthetic DML refutations pass.
- Synthetic stage benchmarks: two-stage 10K final post-audit P50 5.98/P99 13.75 ms (range across pass reruns 5.68–9.19 / 11.67–16.29; prior pass 5.06/9.97; shared-host variance), DCN-MMoE offline NDCG 0.8342, feature microbench 26.6k writes/s, retrieval exact vs FAISS recall/latency.
- **No competitor runtime comparison or online A/B was run; no competitive quality win is claimed.**

### Production hardened
- Only narrow local controls: SQLite WAL `synchronous=FULL`, snapshot optimistic guard/checksum, audit hash chain + fsynced JSONL, scope checks, security headers, `uv.lock`, Helm/Terraform static hardening, embedded PG RLS helper tests.
- **Not production hardened:** shared runtime, RLS wiring into API, HA/failover, PostgreSQL backup/PITR/migration rollback, in-memory rollback on partial failure, enterprise identity/KMS/SIEM, performance SLOs, outcome DLQ triage, deployment application. Backup restore is now atomic for the staged SQLite set, but backup remains manual/unsigned/unencrypted with no offsite retention.

### Experimental / offline
- PyTorch DCNv2-MMoE + temperature scaling (offline only, not `/v1/rank`), lakehouse adapters, C++ ring acceleration (prior verified, not rerun this pass), explorer/teacher-forcing features, slate OPE (advisory/API-only), real-data research runners.

## 3. Why not a higher classification

| Classification | Blocking reason |
| :--- | :--- |
| **Private alpha ready** | Requires external users to operate in a coherent shared environment with acceptable basic security/terms and usable evidence. Currently Ops/customer separate processes diverge, RLS is not wired, no external pen test/SSO, no manual accessibility/WebKit, no SDK/glossary, outcome DLQ cannot be triaged, and the product's core ranking claim fails real-data head-to-head. |
| **Controlled customer beta ready** | Requires production-ish tenancy isolation, shared state/HA or clear single-tenant shape, tested backup/restore/failover, fixed-hardware SLO, accessible certified UI, and at least credible recommendation/causal evidence for the supported use case. All are missing. |
| **Production release ready** | All critical gates G1–G8 fail (security, tenant isolation, persistence/recovery, performance, deployment, observability operations, accessibility, scientific validity). |

## 4. Unresolved risks (owned by blocker register)

- **High:** BLK-01 enterprise security/pen test; BLK-02 RLS unwired/app-only isolation; BLK-03 no shared multi-writer state/HA; BLK-04 non-atomic cross-store writes + no in-memory rollback + no PG PITR/down migrations; BLK-05 weak real-data ranking/full pipeline; BLK-06 no production causal validity; BLK-07 stress P99 ~15 s, full pipeline ~1 s, no fixed-hardware/24 h soak; BLK-08 no Docker/cloud deploy application.
- **Medium:** BLK-09 accessibility manual scope; BLK-10 outcome DLQ triage/Ops columns missing; BLK-11 no SDK/glossary; BLK-12 dataset breadth/licenses; BLK-13 state.py coupling/coverage/indexes; **Low:** BLK-14 historical doc drift.
- Full acceptance criteria: [RELEASE_BLOCKER_REGISTER_20261225.md](RELEASE_BLOCKER_REGISTER_20261225.md).

## 5. Conditions to re-evaluate

1. Close BLK-02/03/04 with a shared transactional store, API-wired tenant isolation, failure-injection tests for all mutating routes, and tested backup/PITR/rollback.
2. Close BLK-05/06 with a diagnosed/fixed full pipeline and locked real-data head-to-heads against strong baselines; real randomized causal validation — or narrow the product promise to a non-quality-claim prototyping tool.
3. Close BLK-07/08 with fixed-hardware load/stress/24 h soak meeting explicit SLOs, Docker build/scan, staging apply/rollback, deployed collector/alerts.
4. Close BLK-01/09 via independent pen test and manual accessibility audit (plus WebKit where supported).
5. Re-run this scorecard and an independent audit on the resulting evidence before any external alpha/beta.

**Do not use these results for external customer, security, accessibility, ranking-quality or causal-impact claims.** The honest strengths are the integrated OPE/policy-gate workflow, PIT feature semantics, reproducible negative-result reporting, and the local audit/backup discipline added this pass.
