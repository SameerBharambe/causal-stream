# Customer Journey and Browser Acceptance Report — 2026-12-25

**Surfaces:** Studio (7 tabs: Overview, Features & Streams, Rankers & Retrieval, Recommendations, Methods & Retrieval, Experiments & OPE, Rollout & API Keys) and Ops (5 tabs: Overview, Tenants, Stream Health, Kill Switch & Audit, Models & Indices). The approved flat "lab instrument / editorial ledger" design is preserved; the only UI change in this pass adds decision/outcome ledger status stats and an unconfigured-ledger notice inside the existing Features & Streams "Ingestion & recovery" card using existing `Stat`/`Notice` components.

## 1. Browser runs and environment

**Fresh post-audit run (2026-12-25, after all backend fixes):** these logs were regenerated on the final code; the same 17 checks passed in both engines.

- Demo stack: `CAUSALSTREAM_DEMO_SEED_DLQ=1 .venv/bin/python research/_inspect/demo_stack.py`. The local, git-ignored inspection launcher (`research/_inspect/` is excluded by `.gitignore`) now sets `outcome_db_path=/tmp/causalstream_demo_final/outcomes.sqlite3` so the new ledger is exercised; customer API 8100, Ops API 8101 in the same process. Reproducing this exact browser ledger state needs that local one-line helper change, or pass `CAUSALSTREAM_OUTCOME_DB_PATH` when launching an equivalent demo server.
- Studio dev server: `frontend` Vite on 3001 proxying to 8100. Ops dev server: `frontend-ops` Vite on 5274 proxying to 8101.
- Engines: Playwright Chromium headless shell and Firefox with runtime libraries under `/tmp/pwlibs`; committed suite `frontend/e2e/acceptance.mjs`.
- **Chromium: 17/17 checks passed, exit 0** — [browser_chromium_acceptance.log](acceptance/architecture-product-audit-20261225/browser_chromium_acceptance.log).
- **Firefox: 17/17 checks passed, exit 0** — [browser_firefox_acceptance.log](acceptance/architecture-product-audit-20261225/browser_firefox_acceptance.log).
- Both runs used a freshly reset demo state (the first Chromium attempt in this pass failed only because the Studio Vite app was mistakenly started on the Ops port; the correct `frontend-ops` server was started and the fresh runs passed 17/17 in both engines; this was an orchestration error, not a product defect).
- **Not rerun in this pass:** the 114-run axe accessibility matrix, screenshots, WebKit, manual screen-reader/zoom review. The committed axe evidence from `docs/acceptance/production-uplift-20261225/browser/` remains the source for automated accessibility claims and predates the small ledger-status addition. The fresh e2e run did exercise basic keyboard/landmark checks, tablet/mobile overflow checks, and both engines' rendering of the Features & Streams card containing the new stats.
- **Unavailable:** WebKit (WPE MiniBrowser failed with `Could not create EGL display: no supported platform available`); no native screen reader; no literal browser 200% zoom test.

## 2. End-to-end customer journey audit

| # | Journey stage | What works and was verified | Evidence / test | Gaps and honest limits |
| :--- | :--- | :--- | :--- | :--- |
| 1 | First visit and onboarding | Studio and Ops connect gates load; invalid key shows an error; setup guide present; one `h1`, skip link and `<main>`; theme toggle; fresh workspace empty states | Fresh e2e Chromium/Firefox steps "connect with invalid key", "Studio connect gate…", "fresh workspace onboarding…", "Ops connect gate…"; prior screenshots/a11y | No self-serve signup, billing or invite flow; operator-provisioned tenants/keys |
| 2 | Creating and configuring a workspace | Ops tenant creation, list/detail; tenant quotas/QPS/storage; key creation/scopes; API keys in Studio Rollout & API Keys | Prior browser acceptance of Ops tenant creation; backend tests; fresh e2e Ops tabs/read-only checks | Ops and customer services in separate processes do not share live state; no shared multi-process runtime; no quota self-service UI |
| 3 | Connecting data | Catalog items added via Studio form or API; events ingested via `POST /v1/events`; event/feature/outcome stores configured; dead-letter list/replay | Fresh e2e "seed catalog and events through the customer API", "Features & Streams exposes durable ingestion, dead letters and history queries"; API tests | Webhook/batch only; no Kafka/Flink connector or background ingestion worker; data must be pushed or scripted |
| 4 | Creating and validating features | Versioned feature contract, feature writes, PIT query and bitemporal durable history form; ingestion status cards show event log, feature history and (new) decision/outcome ledger | Fresh e2e Features & Streams step passes in both engines; prior history-query browser flow; `tests/test_platform_integration_new.py`; new `tests/test_outcome_integration.py` | New ledger stats card was not separately screenshot-reviewed or covered by a dedicated axe run this pass; no feature transformation DSL/backfill generator |
| 5 | Configuring retrieval and ranking | Rankers & Retrieval tab: method catalog, retrieval status, serving artifact/ranker approval; FAISS/exact adapters; catalog management | Prior full browser flow plus backend/API tests; fresh e2e recommendation experience/preview uses real catalog and rank path | No teacher forcing for arbitrary third-party models; full-catalog pure-Python ranking is slow; FAISS recall tuning not production-proven |
| 6 | Creating a recommendation policy | Recommendations tab: create experience from template, rerank controls (freshness, repetition policy/penalty/decay half-life), inline validation, preview against real API; read-only key can preview but cannot create | Fresh e2e "create a recommendation experience from a template", "preview validation rejects malformed context", "preview calls the real API…", "read-only key can preview but cannot create an experience" | No visual policy builder beyond templates; policy version approval via API/Rollout tab, not inline in recommendation screen |
| 7 | Running an evaluation or experiment | Recommendations evaluation calls real API and renders metrics/observed outcomes; Experiments & OPE tab runs OPE analysis/loads logs; backend methods for CUPED/sequential/SRM/switchback/segment regression | Fresh e2e "evaluation calls the real API and renders metrics and observed outcomes"; prior OPE browser flow; `tests/test_experimentation*.py` | Evaluation on demo data is not statistical evidence of production uplift; promotion gate intentionally fails closed without fresh evaluation/exact-slate OPE rows |
| 8 | Understanding results and evidence | Metrics, confidence intervals, diagnostics, observed outcomes, OPE evidence bundles, signed-bundle verification, audit JSON/CSV and OpenLineage exports | Prior browser flow (audit filter/Details/exports, valid signed bundle verify); fresh e2e evaluation step; docs metrics definitions | Dense statistical terms still require documentation; no in-app glossary; no live explanation for every diagnostic |
| 9 | Approving and rolling out a policy | Policy approval with optional separation of duties; rollout stages shadow → canary_5 → canary_25 → prod_100 gated by fresh bound evaluation; rollback/reset; kill switch | Prior browser acceptance: ranker approval, rollout rollback/reset, kill-switch engage/release; backend tests; fresh e2e Ops tabs load | Fresh e2e does not re-walk every approval/rollout step; no multi-process propagation of approval/rollback between Ops and customer services |
| 10 | Monitoring performance | Overview/Stream Health/Ops dashboards, latency/drift/stream trackers, `/readyz`, structured logs, W3C trace/OTLP bridge; ledger counts in ingestion status and Ops status API | Fresh e2e all Ops tabs load with real data; prior browser runs; new integration test verifies Ops totals; prior observability tests | No deployed collector, alert routing, SLO dashboards or SIEM; Ops Stream Health UI does not yet display the new outcome-ledger columns (API returns them); outcome DLQ has no UI |
| 11 | Detecting and resolving failures | Dead-letter load/replay for events and features (Studio + Ops, audited, scope-gated); network failure Retry; kill switch; rollout rollback; SQLite backup/verify/restore CLI with WAL crash tests | Fresh e2e network-failure Retry + dead-letter replay; new `tests/test_backup.py`; prior browser Ops dead-letter replay; `tests/test_governance_durability.py` | Outcome/decision dead letters are counted/warned but cannot be listed/replayed via API/UI; partial-failure in-memory rollback open; no automated restore schedule; backup CLI not surfaced in UI |

## 3. UI quality and control audit

| Area | Finding | Status |
| :--- | :--- | :--- |
| Dead buttons / misleading controls | Prior browser audit and fresh 17-step acceptance found none in exercised workflows; read-only controls are disabled with scope notices | Verified in exercised scope |
| Mock data presented as live | No mock data presented as live. The demo stack seeds a local dead letter only when `CAUSALSTREAM_DEMO_SEED_DLQ=1`; acceptance requires that flag. Ledger stats come from actual SQLite status | Verified |
| Loading/empty/success/failure states | Loading blocks, empty-state onboarding, inline validation, error blocks with Retry, notices; fresh e2e covers invalid key, malformed context, network failure Retry | Verified in exercised scope |
| Permissions/read-only | Read-only key disables experience creation, evaluation run, dead-letter load/replay and catalog admin controls; outcome attribution requires `ope` scope (403 tested) | Verified |
| Responsive desktop/tablet/mobile | Prior matrix verified 1440/768/390 and 640×512 reflow with zero body overflow; fresh e2e checks Studio tablet/mobile and Ops desktop/tablet/mobile overflow | Verified; no new screenshots this pass |
| Keyboard/accessibility | Skip links, command palette keyboard navigation, landmarks, basic accessibility assertions passed fresh e2e; prior axe matrix: **114 runs, 0 violations of any impact** in Chromium and Firefox, 0 failed keyboard/dialog/form/reduced-motion checks, 0 overflow, 0 page errors; incomplete color-contrast nodes (Chromium 77 runs/13,015; Firefox 77 runs/12,545 in prior uplift evidence) still need manual review | Automated scope verified; **not WCAG certified**; no manual screen-reader/zoom/WebKit |
| Terminology unexplained | Statistically dense screens (OPE diagnostics, ESS, DRos, conformal) rely on docs; no in-app glossary/help drawer | Open UX debt (Low/Medium) |
| Visual consistency | Approved design preserved; new ledger stats use existing `Stat` and `Notice` patterns; Studio typecheck/build passed; no CSS/token changes | Code/build verified; new card not visually inspected via screenshot |
| Ops coverage of new feature | Ops ingestion API includes outcome ledger counts and totals; Ops UI type/columns were not extended; outcome DLQ triage does not exist | Partial; gap recorded |
| Unlabelled controls / page errors | Zero unlabelled controls and zero uncaught console/page errors in fresh e2e; prior axe runs likewise | Verified in exercised scope |

## 4. Defects and residual UX risks

| ID | Severity | Finding | Status |
| :--- | :--- | :--- | :--- |
| UX-01 | Medium | Outcome/decision ledger has no triage UI or API for its dead letters; only counts/warnings exposed. | **OPEN** |
| UX-02 | Medium | Ops and customer services have no shared live state; separate deployments can show divergent tenants/rollout/kill-switch state. | **OPEN (architecture blocker)** |
| UX-03 | Low | New ledger stats in Features & Streams were exercised by e2e/API and build, but not separately screenshot-reviewed or axe-scanned this pass. | **Partially verified** |
| UX-04 | Low | No in-app glossary for OPE/statistical diagnostics; no onboarding product tour. | **OPEN** |
| UX-05 | Medium | Automated accessibility only; no manual screen-reader, native 200% zoom, WebKit/Safari verification or WCAG certification. | **OPEN** |
| UX-06 | Low | Some legacy loading/error returns can lack a page `h1` during transition (prior audit note). | **Known** |

## 5. Customer-journey scorecard

| Dimension | Baseline | Current | Evidence | Remaining defect severity | Retest |
| :--- | ---: | ---: | :--- | :--- | :--- |
| Studio UX | 82 | **82** | Fresh e2e Chromium/Firefox 17/17 rerun on post-audit code; prior browser/a11y matrix; build passes; new ledger stats integrated into existing card | Low: new card not screenshot-reviewed; no glossary | Fresh e2e passed both engines |
| Ops UX | 82 | **82** | Fresh e2e Ops sign-in + all 5 tabs in both engines; prior browser Ops triage/replay; API outcome status | Medium: outcome DLQ has no UI; separate-process state limitation | Fresh e2e passed both engines |
| Accessibility (automated scope) | 72 | **72** | Prior axe 114 runs × 2 engines, 0 violations; fresh e2e landmark/keyboard/overflow checks; WebKit blocked, manual review absent | Medium: no manual screen-reader/zoom/WebKit; incomplete contrast nodes | No new axe run this pass |

**Verdict:** the single-host customer journey is usable and browser-verified for demos/internal evaluation in Chromium and Firefox. It is not certified accessible, not shared-runtime consistent, and not ready for external customers. See [FINAL_RELEASE_RECOMMENDATION_20261225.md](FINAL_RELEASE_RECOMMENDATION_20261225.md).
