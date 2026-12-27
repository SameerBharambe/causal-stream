# Code Changes and Local Commits — 2026-12-25

**Branch:** `v1.0-rc1-source`  
**Starting HEAD:** `6673b9b` ("Update reports and evidence after independent uplift audit")  
**Recovery tag:** `baseline-pre-uplift-20261225` at `d32709d` (pre-existing, unchanged)  
**Policy:** local commits only; nothing pushed, merged, published or deployed.  
**Classification:** Internal development ready (see [FINAL_RELEASE_RECOMMENDATION_20261225.md](FINAL_RELEASE_RECOMMENDATION_20261225.md)).

## 1. Commit series

| Commit | Message | Contents |
| :--- | :--- | :--- |
| `7b334ca` | Wire durable outcome ledger and add SQLite backup tooling | Code, tests, Studio status types/card |
| `fd0ed7e` | Record architecture/product audit, certification deliverables and evidence | 14 markdown deliverables + README/ARCHITECTURE/ADR/matrix updates + 30 evidence files |
| `ddf4d8c` | Record change log and independent audit follow-up | Initial change log |
| `c432bdd` | Harden idempotency, decision replay, and atomic backup restore after audit | Post-audit fixes in 4 source files + 3 test files + regenerated evidence logs (§4) |
| `HEAD` (final docs sync commit; `git rev-parse HEAD` at handoff) | Reconcile docs with post-audit fixes, final test counts and evidence | README, ADRs, architecture, 13 audit/certification documents, this change log |

All commits are local on `v1.0-rc1-source` on top of `6673b9b`. Nothing was pushed, merged, published or deployed.

## 2. Source, frontend and test changes

| File | Change | Why / defect addressed | Regression / verification |
| :--- | :--- | :--- | :--- |
| `src/causal_stream/ingestion.py` | `_record_digest` and `_DECISION_IDENTITY_FIELDS`; full-envelope event identity (`_EVENT_IDENTITY_FIELDS`, client-timestamp provenance flag stored as `ts_client_supplied`); client-only outcome identity; `DurableEventLog.classify_event`; conflict dead-lettering for event/feature/decision/outcome writes; decision identity excludes server `decision_ts`; persisted `decisions.response_json` with `get_decision`/`set_decision_response`; attribution scan cap (`max_scan_rows=5000`) with explicit truncation failure, empty-slate guard and all `OUTCOME_TYPES`; schema migrations for new columns. | Idempotency key reuse with changed payload previously looked like a duplicate (ARC-02); independent audit found live-path, envelope-hash, server-timestamp and attribution-cap gaps (§4). | `tests/test_ingestion.py`; `tests/test_outcome_integration.py`; full suite **487 passed, 1 skipped, 88.61% branch coverage**. |
| `src/causal_stream/state.py` | Initialize `DurableDecisionOutcomeLog` via `outcome_db_path` or `CAUSALSTREAM_OUTCOME_DB_PATH`; `/v1/rank` appends decision row keyed by `request_id`/`decision_id` with policy/model/artifact/feature-contract metadata and propensities; client request digest excludes `decision_ts`; identical live/restart rank retries replay the stored 200 response and changed payloads return 409 (in-memory logger duplicate handled); live event staging classifies/conflict-DLQs by durable digests (409 when no durable store); event ingestion appends outcome rows with stable `outcome_id = event_id`; `attribute_outcomes`; ingestion/Ops status include `outcome_log`; `close()` closes durable events/features/outcomes. | Durable ledger was never instantiated despite matrix claim (ARC-01); stores leaked handles (ARC-04); live idempotency/replay gaps found by independent audit (§4). | `tests/test_outcome_integration.py`; updated `tests/test_ingestion.py`; targeted 57 passed then full suite 487 passed; browser e2e 17/17 ×2 on final code. |
| `src/causal_stream/api.py` | Added optional `decision_id` to `EventIn`; added `OutcomeAttributionRequest`; added `POST /v1/ingestion/outcomes/attribution` with `ope` scope and validation; accepts `not_interested`. | Expose outcome→decision attribution and explicit decision linkage; accept all defined outcome types. | `tests/test_outcome_integration.py` (allowed + 403 scope denial + filter/cap); full API suite. |
| `src/causal_stream/backup.py` (new) | Online SQLite backup of control-plane/event/feature/outcome DBs with `manifest.json` (SHA-256, sizes, table counts, `PRAGMA integrity_check`), verify command, two-phase guarded restore (target-inside-check, traversal/symlink refusal, overwrite guard, stages/validates all files in sibling dir, saves originals and WAL/SHM/journal sidecars in rollback dir, replaces with rollback on any failure, cleans staging), CLI `python -m causal_stream.backup`. | No tested recovery path for product SQLite files (ARC-06); independent audit found initial restore non-atomic (§4). | `tests/test_backup.py` 3 passed (WAL crash, uncommitted exclusion, tamper/truncation/traversal, rollback drill, injected staging-copy and commit-replace failure rollback); CLI backup/verify/restore demo exit 0; `backup.py` branch coverage 76%; Bandit `# nosec` B608 justified. |
| `src/causal_stream/snapshot_contract.py` (new) | Shared snapshot codec/validation contract extracted from persistence. | Remove `persistence ↔ postgres_store` import cycle (ARC-03). | Import graph: 30 modules, 43 edges, 0 cycles; mypy/Ruff/full suite pass. |
| `src/causal_stream/persistence.py` | Uses `snapshot_contract`; remains public re-export surface; SQLite behavior unchanged. | Break import cycle without breaking callers/tests. | Embedded PostgreSQL tests pass; full suite. |
| `src/causal_stream/postgres_store.py` | Imports shared snapshot contract from `snapshot_contract`. | Same as above. | `tests/test_postgres_store.py` pass in full suite. |
| `tests/test_ingestion.py` | Updated duplicate/conflict expectations; added event content-conflict dead-letter test; added full-envelope event identity test; feature conflict assertions. | Lock new conflict and identity semantics. | Passes; included in full suite. |
| `tests/test_outcome_integration.py` (new/updated) | End-to-end API/state tests for decision metadata, event outcome logging, attribution (explicit id/fallback window/membership), Ops/Studio status, restart duplicate/conflict, live duplicate/conflict, live + restart rank retry replay (200) and changed-payload 409, conflict dead-letter, attribution scan cap/filter and empty slate, `ope` scope denial. | Regression coverage for ARC-01/02 wiring and post-audit fixes. | Passes; included in full suite. |
| `tests/test_backup.py` (new/updated) | Backup/verify/restore tests incl. WAL crash recovery, uncommitted transaction exclusion, tamper/truncation refusal, path traversal, overwrite guard, successful rollback drill, manifest counts, injected copy-failure staging cleanup, and injected replace-failure byte-identical target/sidecar rollback. | Regression coverage for backup tooling and atomic restore fix. | 3 passed; full suite passes. |
| `frontend/src/types.ts` | Added `IngestionOutcomeLogStatus` and optional `outcome_log` in ingestion status type. | Surface new ledger status. | Studio typecheck/build passed (final backend-only fixes did not touch frontend). |
| `frontend/src/tabs/FeaturesTab.tsx` | Added decision/outcome ledger stats and unconfigured-ledger notice in the existing Ingestion & recovery card using existing `Stat`/`Notice` components. | Surface ledger status without redesign. | Typecheck/build passed; fresh Chromium/Firefox e2e passed (card rendered); not separately axe/screenshot-reviewed. |
| `research/_inspect/demo_stack.py` (ignored, not committed) | Local demo launcher sets `outcome_db_path` to `/tmp/causalstream_demo_final/outcomes.sqlite3`. | Exercise new ledger in fresh browser acceptance. | Directory is git-ignored; reproduction note in browser report (§1). |

**No changes** to: frozen v1/v2 canonical evidence, `benchmarks/run_canonical_eval.py`, datasets/per-user artifacts, `cpp_engine/`, recommendation/ranking algorithms, metric definitions, Helm/Terraform templates, dependency lockfile, approved design system/CSS.

## 3. Documentation and evidence changes

| File | Change |
| :--- | :--- |
| `docs/AUDIT_AND_RELEASE_CERTIFICATION_20261225.md` (new) | Deliverables index + one-screen verdict; reconciled to 487/88.61% and post-audit fixes. |
| `docs/PRODUCT_FEATURE_INVENTORY_20261225.md` (new) | 62-capability feature audit with source/integration/frontend/persistence/tests/competitive/docs columns; updated backup/ledger/browser rows. |
| `docs/COMPETITIVE_CAPABILITY_MATRIX_20261225.md` (new) | 14 official-doc researched alternatives × 14 dimensions; narrow niche, no parity claims; final bench range. |
| `docs/HEAD_TO_HEAD_BENCHMARK_REPORT_20261225.md` (new) | Fresh synthetic + frozen real-data head-to-head with negative results, stage metrics, limits; final post-audit bench reading. |
| `docs/SCIENTIFIC_VALIDATION_REPRODUCIBILITY_20261225.md` (new) | Estimator correctness, fixture parity, ledger/provenance (live/restart identity/replay, attribution cap), final rerun evidence (487/88.61%), limits. |
| `docs/ARCHITECTURE_DATABASE_AUDIT_20261225.md` (new) | Reverse-engineered architecture, Mermaid diagrams, ERDs, schemas/transactions, ARC-01..14, post-change audit follow-up, scorecard 63/100, evidence ledger (487/88.61%, final bench, 3 backup tests). |
| `docs/SECURITY_RELIABILITY_AUDIT_20261225.md` (new) | Security/reliability control audit, fresh Bandit/tests, post-audit rollback evidence, open enterprise/recovery blockers. |
| `docs/CUSTOMER_JOURNEY_BROWSER_ACCEPTANCE_20261225.md` (new) | 11-stage journey, fresh post-audit two-engine browser results 17/17 each, UI/a11y audit, gaps. |
| `docs/PERFORMANCE_SCALABILITY_REPORT_20261225.md` (new) | Final post-audit bench rerun (P50 5.98/P99 13.75 ms; pass range 5.68–9.19 / 11.67–16.29 ms), ledger overhead, 45 s soak, feature/retrieval data, SLO assessment. |
| `docs/RELEASE_BLOCKER_REGISTER_20261225.md` (new) | 10 fixes traced (FIX-01..10 incl. post-audit fixes), 14 open blockers (8 High, 5 Medium, 1 Low), gate statuses (G1–G8 FAIL; G9 PASS local agent scope), closure criteria. |
| `docs/FINAL_QUALITY_SCORECARD_20261225.md` (new) | 19 dimensions with baseline/current/evidence/defects/severity/remediation/retest; mean 71.8 informational; production gates fail. |
| `docs/FINAL_RELEASE_RECOMMENDATION_20261225.md` (new) | **Internal development ready** classification, supported scope, maturity separation, risks, re-evaluation conditions. |
| `docs/CHANGE_LOG_20261225.md` (new) | This file: file-level changes, commit hashes, independent audit findings/fixes/retests. |
| `docs/ARCHITECTURE.md` | Section 9 audit addendum: new modules, Mermaid decision→outcome→attribution flow, storage/transaction boundaries table, post-audit follow-up (coverage 88.61%, 487 tests). |
| `docs/ARCHITECTURE_DECISIONS.md` | ADR-014 ledger/idempotency/replay/attribution; ADR-015 snapshot contract; ADR-016 SQLite default/PostgreSQL optional; ADR-017 defer object storage/Redis/streaming/warehouse; ADR-018 NumPy serving, FAISS/PyTorch offline; ADR-019 two-phase backup CLI. |
| `docs/PRODUCT_COMPLETION_MATRIX.md` | 2026-12-25 audit update superseding row 8/readiness/validation rows; final counts, live/restart semantics, atomic backup, remaining blockers. |
| `README.md` | Badges 487/88.61%; authoritative top audit block with classification/evidence; table row counts and post-audit follow-up. |
| `docs/acceptance/architecture-product-audit-20261225/` | Logs regenerated for final pytest/coverage, benchmark, verifier, static checks, backup CLI demo, outcome-log overhead, 45 s soak, and post-audit Chromium/Firefox acceptance; earlier check logs retained where still relevant. |

## 4. Independent audit follow-up

The mandatory independent `independent-auditor` review ran once after commits `7b334ca`, `fd0ed7e` and `ddf4d8c`. It examined the actual working code and challenged the claimed fixes. It confirmed the classification remained **Internal development ready** and raised five actionable findings (plus advisory points). All five were fixed in `c432bdd` and rechecked; advisory points are disclosed below.

| # | Auditor finding | Verified fix (`c432bdd`) | Regression / retest |
| ---: | :--- | :--- | :--- |
| 1 | Live-path event idempotency bypassed durable conflict checks: in-memory staging deduped so a changed envelope under the same `event_id` never reached dead letters; event identity hashed only payload/metadata, not envelope, and server-filled timestamps could break retry identity. | `DurableEventLog.classify_event`; event identity hashes full normalized client envelope with `ts_client_supplied` provenance flag; live staging classifies/conflict-DLQs by digest; without durable store changed duplicate returns 409; client-only fields persisted in state. | New `test_event_log_envelope_fields_are_part_of_identity`, live duplicate/conflict and restart tests in `tests/test_outcome_integration.py` / `tests/test_ingestion.py` pass. |
| 2 | Decision identity included server-generated `decision_ts`; live duplicate returned 409 instead of replaying, and the replay response after restart differed from the first live response. | Client request digest excludes `decision_ts`; `decisions.response_json` migration + `get_decision`/`set_decision_response`; identical live and restart retries return the stored 200 response; changed client payloads return 409; in-memory logger duplicate handled. | New live/restart rank retry + changed-payload 409 + Ops status test passes; existing outcome integration tests pass. |
| 3 | `restore_backup` copied/replaced files sequentially; a failure mid-swap could leave a mixed target and no rollback, contradicting the claimed rollback evidence. | Stage and validate all files in sibling dir; move originals and WAL/SHM/journal sidecars into rollback dir; replace all; rollback any failure, wrap errors in `BackupError`, clean staging/rollback dirs. | New injected staging-copy and commit-replace failure test proves byte-identical target and sidecars and no `.restore-*` leftovers; CLI backup/verify/restore exit 0. |
| 4 | Attribution scan silently truncated at 5000 rows; API filtered out valid `not_interested` outcomes; empty slate could match items via blank comparison. | Explicit failure above `max_scan_rows=5000` with `truncated`/scan metadata; API accepts all `OUTCOME_TYPES`; empty slate returns no matches; shared outcome digest helper. | New attribution cap/filter and empty-slate tests pass. |
| 5 | Docs still claimed state-phase behavior and counts that did not match final code/tests; change log had placeholder/pending audit text. | This commit series updates all 2026-12-25 deliverables, README/ADR/architecture/matrix with final 487/88.61% counts, final bench range, post-audit browser rerun, 3 backup tests, 76% `backup.py` coverage, FIX-07..10 and G9 local-agent status. | Docs cross-checked against final evidence logs; no placeholders remain. |

**Re-run after `c432bdd`**

- `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 .venv/bin/python -m pytest -q --cov=causal_stream --cov-report=term-missing` → **487 passed, 1 skipped, 88.61% branch coverage** in 115.42 s (`pytest_coverage.log`). One skip is Docker smoke (no Docker daemon).
- Targeted affected tests earlier: `tests/test_ingestion.py tests/test_outcome_integration.py tests/test_backup.py tests/test_security_isolation.py tests/test_serving_api.py` → 57 passed.
- `uv lock --check`, Ruff check/format (`src tests benchmarks`), mypy (31 files), Bandit `-r src/ -ll` (0 medium/high; 2 low pre-existing), `benchmarks/run_bench.py`, `verify_artifacts.py` (0 failures), backup CLI backup/verify/restore → exit 0.
- Fresh post-audit browser e2e on freshly reset demo state: Chromium **17/17**, Firefox **17/17** (`browser_{chromium,firefox}_acceptance.log`).
- Helm/Terraform and Studio typecheck/build were verified earlier in the pass; no changes after those checks touched templates or frontend source.
- `git diff --check` clean; working tree clean after final docs sync.

**Advisory points not changed (disclosed, not blockers for internal use):**

- Manifest signing/authentication against whole-backup replacement and optional rollback-dir failure branches remain untested; backup remains manual, unsigned, unencrypted, with no retention/offsite policy (BLK-04/13).
- `state.py` god-object refactor, background ingestion/outbox worker, outcome DLQ list/replay API/UI, and direct competitor runtime runs remain open as documented in the blocker register and scorecard.
- External human security/accessibility/data-science audits, Docker build/scan, cloud/Kubernetes apply and WebKit remain unavailable or unperformed; no such claim is made.

## 5. Advanced uplift pass — 2026-12-26 (`91ffdd7`)

Baseline `5fd06b8`; local commit `91ffdd7`; no push, merge or deploy. Details and exact
measurements are in `docs/acceptance/advanced-uplift-20261226/REPORT.md` and the adjacent
before/after JSON diagnostics. Frozen final artifacts and the final-test ledger were not
rewritten or rerun.

| Area | Change | Verification |
| :--- | :--- | :--- |
| `src/causal_stream/retrieval_backends.py` | Added training-only `build_retrieval_index` (count/time-decayed popularity, directed transitions, symmetric co-visitation, deterministic top-k CSR, cutoff enforcement via rejecting timestamps after cutoff, mapping/dedup options). | New builder/round-trip/future-cutoff/mapping tests in `tests/test_retrieval_and_funnel.py`; validation diagnostics. |
| `src/causal_stream/recommendation.py` | Collaborative candidate score preserved across source merge; additive `ObjectiveWeights.collaborative` (homepage 0.20) with no-signal renormalization; time-aware popularity + `suppress_consumed` template; warm-profile cold-start skip; user-scoped repetition filtering fix. | New recommendation tests; targeted/full suite; diagnostics show raise in pool truth and zero repetition violations. |
| `research/benchmarks/*` | Wired index build and engine config into MovieLens/KuaiRec runners, added `diagnose_full_pipeline.py` (validation-only, oracle-rank corrected before final evidence), disclosed drift entries in `verify_artifacts.py`, added `retrieval_backends.py` to runner `CODE_PATHS`, and exposed KuaiRec index/objective config in manifest. | Diagnose JSONs; `verify_artifacts.py` VERIFIED (0 failures); py_compile/ruff touched files. |
| `src/causal_stream/causal_dml.py`, `state.py` | Added influence-function standard error, normal CI and optional cluster-robust SE; OPE payload exposes `ate_se`, CI bounds, `n_clusters`. Auditor found the first draft divided variance by `n^2`; fixed to `sum(psi^2)`/cluster-sum squared with small-sample correction. | Calibration test added (ratio/CI coverage); 40-rep synthetic probe ratio 0.951, coverage 92.5%; full suite. |
| `src/causal_stream/ingestion.py`, `state.py`, `api.py`, `internal_api.py` | Added decision/outcome dead-letter inspection and replay under `scope=outcomes` with tenant scoping, payload classification guard, in-process lock around precheck/record/mark, and no duplicate DLQ rows for terminal conflicts. | New direct ledger test and Customer/Ops API scope=outcomes assertions in `tests/test_platform_integration_new.py`; full suite. |
| `src/causal_stream/method_registry.py` | Updated retrieval/DML entries and registered collaborative candidate boost with interfaces, evidence and limitations. | Method registry tests in full suite. |
| `research/references_supplement_20261226.json` | Pinned GitHub metadata/license checks for 10 additional requested repositories (metadata-only, not source-inspected). | Report table and limitations; no dependency added. |
| `docs/acceptance/advanced-uplift-20261226/` | Report, KuaiRec and MovieLens before/after validation diagnostics. | Validation-only evidence; locked final artifacts untouched. |

**Measured validation outcome (seed 7, small samples; not final-test claims):**
KuaiRec 20-user engine NDCG@10 `0.004257 → 0.056105`, Recall@50 `0.004945 → 0.050064`,
repetition violations/user `6.85 → 0`; MovieLens 30-user NDCG@10 `0.043796 → 0.092068`,
Recall@50 `0.055339 → 0.144372`, repetition violations/user `2.77 → 0`. Absolute KuaiRec
quality remains weak; no external superiority claim is made.

**Final checks on the committed tree (prior to the changelog-only follow-up commit):**
- `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 .venv/bin/python -m pytest -q --cov=causal_stream --cov-report=term-missing` → **492 passed, 1 skipped, 88.51% branch coverage** (skip: Docker smoke test, no Docker).
- `uv lock --check` exit 0 (130 packages); Ruff check/format clean; mypy 31 files clean; Bandit `-r src/ -ll` exit 0 (0 medium/high); `benchmarks/run_bench.py` exit 0; `verify_artifacts.py` VERIFIED failures `[]`; `git diff --check` clean.
- Independent `independent-auditor` review identified the DML SE scaling defect, missing cutoff guard, weak DLQ coverage/classification, and runner manifest gaps; DML scaling, cutoff rejection, classifier, in-process replay lock, API/Ops outcome scope tests and CODE_PATHS/config were fixed and rechecked before commit (no second auditor run).

**Still open / not delivered:** PostgreSQL RLS enforcement in every handler, cross-store
outbox/atomicity, migration rollback, offsite backup/restore drills, PostgreSQL HA/PITR,
full observability/drift integration, broad LightGBM/neural reranker benchmarks, source
inspection of the 10 newly supplemented repositories, frontend/Ops UI controls for outcome
DLQs, and production-readiness classification (remains **Internal development ready**).

---

## Ultimate Engineering Uplift + Advanced Recommendation Science, Production Engineering and Final Integration Pass (2026-12-25)

**Git history (local only; no push/merge/deploy):**
- Starting HEAD: `207f9d4` ("Record uplift change log and verification evidence").
- Implementation + initial evidence/reports: `c34a942` ("Add retrieval diagnostics, versioned rankers and RLS tenant audit path").
- Independent-audit fixes + corrected reports/evidence: `67f2bb2` ("Fix audit findings: RLS newest reads and role checks, causal OBP parity, leakage-free ranker training path").
- Final changelog-only commit follows `67f2bb2`; final HEAD is the HEAD of branch `v1.0-rc1-source` after this file is committed.

**Delivered implementation (summary; detailed evidence index in `docs/acceptance/ultimate-uplift-20261225/REPORT.md`):**
- Retrieval diagnostics: per-source candidate capture/scores/timings, source overlap/contribution, activity/popularity/cold-start cohorts, catalog coverage, diversity/novelty, funnel, bootstrap CIs, JSON reports (`src/causal_stream/retrieval_diagnostics.py`, `recommendation.py` source capture + `seed_window`; diagnostics runner `research/benchmarks/run_advanced_uplift.py`).
- Ranking contract: versioned 13-feature schema `causalstream.ranking_features.v1`, pure-NumPy logistic ranker, optional LightGBM LambdaRank adapter, serialization, evaluation, registry entries (`src/causal_stream/ranking.py`, `method_registry.py`).
- Homepage template and top-K 100 alignment; retrieval quota/timings exposed; existing frozen artifacts untouched.
- RLS tenant audit path: PostgreSQL RLS forced policy, restricted-role DSN via `CAUSALSTREAM_TENANT_RLS_DSN`, tenant-bound store, newest-first `list_recent`, runtime rejection of superuser/BYPASSRLS DSNs, fail-closed reads/readiness, Customer+Ops handler isolation tests (`postgres_store.py`, `state.py`).
- Causal: DML clustered inference calibration, OPE comparison with OBP 0.4.1 (identical propensity clipping), uplift oracle/noisy/random AUUC/Qini with corrected fields (`run_causal_validation.py`).
- Studio outcome dead-letter scope (`scope=outcomes`) in Features tab and e2e; 25-repo pinned reference matrix and adoption decisions.

**Measured evidence (validation-only; not final-test or competitive proof):**
- KuaiRec 600 users / MovieLens 200 users (200 not 600 due runtime): best source `item_item_w50` R@50 0.0803 / 0.1529, R@500 0.2853 / 0.5376; engine NDCG@10 0.03893 / 0.08781, repetition 0. Engine latency p50/p95 200.4/347.7 ms (KuaiRec), 847.1/1582.7 ms (MovieLens); MovieLens index 35.7 s, peak RSS 5488.9 MB.
- Identical-pool 5-seed NDCG@10: KuaiRec ItemKNN 0.03596 > popularity 0.02709 > LightGBM 0.02250 > logistic 0.02037 > BPR 0.01760 > content/two-tower 0.00226; MovieLens ItemKNN 0.08768 > logistic 0.08090 > LightGBM 0.06587 > BPR 0.04795 > popularity 0.04323 > content/two-tower 0.00227. **Audit caveat:** committed learned-ranker artifacts came from a runner whose pseudo-label training features used full-band structures (temporal leakage); runner now fixed to strict pre-boundary prefix scope and smoke-tested, artifacts not regenerated. Learned rankers remain non-default.
- Causal (synthetic/fixtures only): clustered SE coverage 0.917–0.950 vs naive 0.517–0.750; OPE vs OBP ≤4.44e-16 in all four scenarios after same clipping (runtime 7.01 s); poor-overlap ESS 0.222, max raw weight 49.9, IPS coverage 0.60; uplift AUUC oracle/noisy/random 0.0937/0.0906/0.0506, Qini 0.8279/0.7585/-0.1367.
- Performance (4 vCPU/15 GiB shared host): k6 steady 2 VUs/20 s 553 req, 0 failures, preview p95 216 ms, exit 0; stress 25→50 VUs exit 99, preview p95 3244 ms/p99 3291 ms, HTTP p95 30.4 s, 0 errors. No fixed-hardware SLO claim.
- Browser/a11y: Chromium 17/17, Firefox 17/17; axe 114 runs/engine, 0 violations/failed/severe/overflow/page errors, 77 color-contrast incomplete per engine; WebKit not re-verified.

**Independent audit (spawned once at `c34a942`; see `AUDIT_REPORT.md`):** scores Spec 4/10, Design 5/10, Correctness 5/10, Quality 5/10. Fixed/retested: RLS oldest-first read bug, privileged-role acceptance, causal OBP same-estimand clipping, duplicate AUUC oracle field, dead runner expression, retrieval micro-ratio CI helper, report overclaims/scoping. Fixed in runner but artifacts not regenerated: learned-ranker training-feature temporal leakage. Disclosed open: partial mirror failure silent audit omission/out-of-order concurrent mirror writes, no outbox/reconcile, 322/600 and 71/200 fitted groups, missing external baselines, recovery/HA/PITR/pooling, new OTel/Evidently integration, populated outcome-DLQ replay UI test.

**Final checks on audit-fix commit `67f2bb2` (plus this changelog commit):**
- Embedded PostgreSQL full suite: **504 passed, 1 skipped (Docker smoke), 88.56% branch coverage** (85% gate), log `docs/acceptance/ultimate-uplift-20261225/pytest_coverage.log`.
- `uv lock --check` exit 0; Ruff check/format clean; mypy 33 source files clean; Bandit `-r src/ -ll` 0 medium/high; `verify_artifacts.py` VERIFIED 0 failures; `benchmarks/run_bench.py` exit 0; `git diff --check` clean.
- Studio and Ops frontend builds passed at `c34a942`; no frontend files changed since (no rebuild rerun).

**Final classification: Internal development ready.** Not private alpha, controlled customer beta or production release ready; critical gates G1–G9 fail. Unweighted 24-dimension scorecard mean 65.1/100 (`SCORECARD.md`). See `BLOCKER_REGISTER.md` for closure requirements.
