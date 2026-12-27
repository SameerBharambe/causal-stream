# Release Readiness

Date: 2026-12-24. Branch: `v1.0-rc1-source`. Original HEAD at start of this pass: `c5f4370`. Code commits: `06119ef` (API security headers + Studio reranking controls), `6690d65` (pre-run final-test reservation across all seven runners) and `a1237cb` (post-audit manifest freeze/metadata binding, Studio penalty gating and stale-doc fixes). Documentation and audit commits also follow locally. Nothing was pushed, merged or deployed. The authoritative A–H report is [`FINAL_RELEASE_REPORT.md`](FINAL_RELEASE_REPORT.md).

## 1. Recommendation

**Functional integrated product (release-candidate state). Not approved for production deployment.** Local correctness, static checks, builds, browser workflows, benchmarks and artifact verification pass on the final code. Shared multi-writer infrastructure, external enterprise identity/KMS/SIEM, deployment execution, fixed-hardware SLO certification, real-data full-pipeline validation, browser CI and independent security/accessibility review remain open.

## 2. Fresh evidence in this pass

| Check | Result |
| :--- | :--- |
| Full pytest + branch coverage | **423 passed, 1 skipped, 1 warning** (Starlette/httpx deprecation), **88.83%** branch coverage (85% gate) in 36.73 s (post-audit fix run) |
| Research toolkit tests | **14 passed** (`research/benchmarks/csbench/tests_core.py`): reservation lifecycle, pre-run reuse refusal, concurrent writers, verifier links/unfinished reservations, manifest freeze, manifest-digest/metadata binding and tampered-completion rejection |
| `uv lock --check` | Pass (176 packages resolved) |
| Ruff check / format | Pass (60 files checked; 60 formatted) |
| Mypy | Pass (27 source files) |
| Bandit (`-r src/ -ll`) | Exit 0; 0 medium/high severity; 2 low-severity/high-confidence baseline findings; 8 documented `#nosec` SQL/URL annotations |
| `verify_artifacts.py` | Exit 0, `VERIFIED`: 10/10 completed artifacts, 20/20 manifests, 34 dataset hashes verified, 8 dataset hashes not verifiable from manifest paths, 82 code hashes matching, 58 disclosed post-run drift entries; manifest-digest checks: 0 (legacy entries predate manifest pinning) |
| `benchmarks/run_bench.py` | Exit 0; PIT RMSE 2.6664 vs leaky 8.5424; two-stage P50 5.71 ms / P99 9.81 ms, NDCG@10 0.9292, DR-OPE 0.7388; MMoE NDCG@10 0.8342, ECE 0.3645 → 0.1279 |
| Studio build | Pass (`tsc --noEmit` + Vite; longest chunk charts 323.64 kB) |
| Ops build | Pass (`tsc --noEmit` + Vite; longest chunk charts 323.56 kB) |
| Dependency audit | `npm audit --omit=dev`: 0 vulnerabilities in both frontends |
| C++20 ring | Direct `g++ -std=c++20 -O2 -pthread` build; `5/5` tests pass; no C++ changes this pass |
| Cloud-browser acceptance (final code) | Studio 7 tabs and Ops 5 tabs at 1440/768/390 px: one h1 each, 0 unlabeled controls/fields, no body overflow, no console/page errors. Functional flows: rerank controls create/preview/evaluate, read-only gating, ranker approval, OPE logs + evaluate (gate blocked as expected), rollback/reset, read-only key creation, Ops kill-switch engage/release, audit filter/Details/JSON export, OpenLineage export, valid signed-bundle verification, tenant creation. Evidence: `docs/acceptance/release-candidate-20261224/` |
| Committed Playwright suite | **Not executed locally**: no Playwright Chromium and `libglib-2.0.so.0` absent. Cloud-browser runs are manual scripts, not the committed runner |
| Helm / Terraform / Docker / remote CI | Not run here (tools or targets absent); historical Helm/Terraform checks only |

## 3. Changes in this pass

- **Security headers:** both APIs send `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Cross-Origin-Resource-Policy: same-origin`; JSON responses get `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'; base-uri 'none'` and HTML docs get `frame-ancestors 'none'; base-uri 'none'`; `/v1/` responses get `Cache-Control: no-store`; headers also apply to 401/404 and unhandled 500 responses. Tests in `tests/test_observability.py`.
- **Studio reranking controls:** Recommendations form exposes freshness weight, repetition policy (`suppress_recent`, `suppress_consumed`, `decay`, `allow`), repetition penalty and decay half-life (days), with inline validation, API payload fields and card summary. Post-audit fix: penalty and half-life are enabled and sent only for `decay`; cards show freshness, penalty and half-life values. Tested by `test_recommendation_experience_rerank_controls_via_http` and browser flows (pre-polish); the post-audit UI polish was built but not re-viewed in the cloud browser.
- **Pre-run final-test reservation, manifest freeze and metadata binding:** each runner builds its manifest before reservation; `reserve_final_test(...)` freezes `manifest.json` and pins its canonical digest in the hash-chained reservation before protected evaluation, and finalization copies metadata from the ledger reservation (caller copies are ignored) and requires the same manifest digest. Reuse is refused at reservation time across output paths/experiments; an open reservation can resume for the same experiment/path; concurrent `reserve_final_test`/`write_experiment_artifact` writers serialize under a POSIX advisory lock (direct `FinalTestRegistry` calls must lock themselves); `verify_artifacts.py` reports unfinished reservations and checks completion-vs-reservation metadata, `benchmark_family`, and manifest digests. Train-only preparation (split construction, Open Bandit reward table, cross-category source ridge prior) finishes before reservation; all model fitting/scoring runs after it. Frozen 2026-12-24 artifacts predate this change and remain legacy post-run entries; disclosed code drift is recorded.
- **Evidence and docs:** RC browser screenshots/exports added; stale counts and tab inventories reconciled in README, HANDOFF, scorecard, completion matrix, limitations and frontend acceptance report.

## 4. Science status after this pass

- Ten frozen final-test artifacts remain unchanged and verify against the ledger and manifests (10 completed legacy entries, sequences 1–10). No new final-test key was consumed in this pass.
- Upgrade validation results remain single-seed validation-only; the frozen ItemKNN harness weighting is non-cosine and preserved.
- Objective-weight conflict between validation and multi-item final test remains unresolved; no post-hoc default change was made.
- Real-data full-pipeline behavior is weak on MovieLens/KuaiRec (low retrieval recall and view-history repetition in the prior default retriever; fixed in validation when the retrieval index and `suppress_consumed` are enabled). Real-data engine ranking uses shared sampled candidates and does not exercise the default retriever at full scale.

## 5. Blocking production approval (unchanged)

- No shared multi-writer transactional database/RLS/HA; state is process-local memory or single-host SQLite. No backup/restore drill with measured RPO/RTO.
- No external OIDC/SAML/SCIM IdP, key rotation lifecycle, KMS/HSM asymmetric evidence signing, external immutable audit/SIEM or independent penetration test.
- No Kafka/Flink/Redpanda streaming or warehouse integration validated; no live Redis/Iceberg test.
- No Docker/Helm/Terraform validation or cloud deployment in this VM; no remote CI execution.
- No fixed-hardware production load/SLO certification; no axe/WCAG or screen-reader certification; committed Playwright suite not runnable locally.
- Canonical evaluation (`benchmarks/run_canonical_eval.py`) still uses only a per-output-path file lock and is not routed through the global final-test ledger; routing it through the ledger requires a new canonical protocol revision. This is an open acceptance blocker for complete final-test governance.
- Real-data evidence is research-grade with non-commercial dataset licenses for several datasets; no customer data or independent third-party reproduction; no SOTA or production-uplift claim.

## 6. Independent audit follow-up

The single independent `independent-auditor` pass ran on the release-candidate code and found no blocking behavior defect in exercised surfaces, with must-fix documentation and ledger-binding findings. The fixes (manifest freeze/digest binding, reservation-owned metadata, verifier checks, UI penalty gating/card fields, stale-doc reconciliation) and remaining gaps are recorded in the audit addendum of [`FINAL_RELEASE_REPORT.md`](FINAL_RELEASE_REPORT.md) and in `git log`.

## 7. Design upgrade pass — AI-slop removal (2026-12-24)

Source guidance: [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design). Scope: both frontends only; no backend, API or permission change. Full rationale and screenshot index: [`DESIGN_UPGRADE_AI_SLOP_PASS.md`](DESIGN_UPGRADE_AI_SLOP_PASS.md); evidence: `docs/acceptance/design-upgrade-20261224/`.

- **Changed:** flat "lab instrument / editorial ledger" system in Studio and Ops: identical shared CSS with neutral green-grey dark/light tokens; flat cards and connect gates (no radial gradient, card/lift shadows, backdrop blur or palette animations); plain `StatusText` with square dots (unused pill badge component/CSS and unused icon paths removed); hairline `.metric-strip` grids; dense rows instead of nested cards; sentence-case labels/statuses; decorative nav/rail icons removed; Recharts entry animations disabled; zero-traffic rollout bar fixed; Ops "Internal" sentence case and pluralisation/grammar fixes; mobile headers tightened.
- **Checks on final files:** `frontend/scripts/design-check.mjs` → `ok=true`, 0 findings (2 allowed loading-spinner exceptions), 36 files / 10,792 lines, Studio/Ops CSS identical; contrast recomputed with every text/status/accent token ≥4.5:1 in both themes (worst 5.50:1 dark, 4.72:1 light); `node --check frontend/e2e/acceptance.mjs` → exit 0; both `npm run build` (`tsc --noEmit && vite build`) → exit 0; `git diff --check` clean; mandatory Python checks unchanged and pass (423 passed, 1 skipped, 88.83% coverage; Ruff/format, mypy, Bandit, `uv lock --check`, `benchmarks/run_bench.py`).
- **Cloud browser on final UI:** Studio connect (light/dark 1440, light 768/390) and Ops connect (light/dark 1440, light 390); loaded views of all 7 Studio tabs and all 5 Ops tabs at 1440 light/dark and 390 light: one `h1`, zero unlabeled controls/fields, zero badges/uppercase leaf labels/nav icons, card shadows `none`, no horizontal overflow (early loading panels can briefly lack an `h1`). Studio flows: seeded catalog/events, decay-policy experience create, preview/evaluation charts without animation, aborted-overview Retry recovery, palette keyboard navigation, ranker candidate registration. Ops flows: palette, tenant form open/close, Models search, audit filter/Details, CSV and OpenLineage downloads. No unexpected console errors. Independent audit follow-up: recaptured stale Ops and seeded Studio captures, removed unused icon/badge scaffolding, fixed the 0% rollout bar, narrowed checker docs to implemented rules and corrected design-doc measurements; builds and design-check re-passed on the trimmed code.
- **Not verified / limits:** committed Playwright suite not run locally (missing Chromium and `libglib-2.0.so.0`); connected tabs not re-audited at 768 px; dark Ops screenshots viewed only for Overview and Incident (Tenants/Stream Health/Models dark states audited but screenshots not viewed); no axe/WCAG/screen-reader/Firefox/Safari/200% zoom test; rollout advance stayed gate-disabled as expected. Canonical-eval M5 blocker remains open; production approval blockers in section 5 are unchanged; readiness stays **2 — Functional integrated product (release-candidate state)**.

## 8. Final completion pass (2026-12-25)

**Recommendation: 2 — Functional integrated product (release-candidate state). Not approved for production deployment.** Branch `v1.0-rc1-source`; start HEAD `f7a0ba7`; code commit `7bd7a42`; v2 evidence commit `9ea3c9b`; docs/audit commits follow locally (nothing pushed, merged, published or deployed).

| Check (final code) | Observed result |
| :--- | :--- |
| pytest + branch coverage | **428 passed, 1 skipped, 1 warning, 88.85%** branch coverage (85% gate), 66.27 s |
| Ruff check / format, mypy, Bandit, `uv lock --check` | Pass; 62 files, 27 mypy files; Bandit 0 medium/high, 2 low/high-confidence; lock resolves 176 packages |
| `verify_artifacts.py` | Exit 0, `failures: []`: 11/11 artifacts, 22 manifests, 34 dataset hashes verified, 98 code hashes matching, 60 disclosed drift entries (58 legacy + 2 post-run v2 hardening); historical v1 verified; canonical v2 1 reservation / 1 completion / 1 final / 1 validation / 0 unledgered |
| `benchmarks/run_bench.py` | Exit 0; PIT RMSE 2.6664 vs leaky 8.5424; P50 6.09 ms/P99 10.04 ms; NDCG@10 0.9292; MMoE NDCG@10 0.8342, ECE 0.3645 → 0.1279 |
| Studio/Ops builds + design-check | Both builds pass; design-check `ok=true`, 0 findings, 36 files (2 allowed spinner exceptions) |
| Committed Playwright e2e | Passes locally on fresh demo stack, 17/17 results (including new ingestion/dead-letter/feature-history/Ops triage flows; connected first-Tab skip-link check via same-tab reload with active-tab restoration) |
| Axe/keyboard/responsive matrix | 114 runs across Studio/Ops, connect gates, 12 tabs, palette, light/dark, 1440/768/390 and 640×512 reflow: **0 violations of any impact (gate fails on any axe violation), 0 failed checks, 0 overflow failures, 0 page errors**; 77 runs had incomplete contrast checks (12,635 nodes, scroll-clipped rows and SVG chart ticks), not violations; no WCAG certification |
| Canonical v2 (M5) | Validation-only artifact (`git_dirty: false`, manifest `55ce81cf…`) wrote no ledger entry; final artifact (manifest `79a79b17…`, ledger reserve seq 11 / complete seq 12, key `5d1a4d06…`, artifact `b3375eb0…`) matches v1 point estimates because scoring is unchanged; final `git_dirty: true` only due to untracked validation output; all code hashes match |
| Local performance smoke | 200 sequential + 240 concurrent read/rank requests (8 workers), 0 HTTP 5xx; `/v1/rank` returned expected HTTP 429 rate limits; 200 concurrent successes / 0.799 s ≈ 250.4 req/s, p50 26.5 ms / p95 39.1 ms / p99 59.0 ms; synthetic local fixture, not an SLO |

Changes: M5 closed after audit follow-up with versioned v2 protocol, canonical ID regex, CLI override removal, repo-ledger binding, all-directory verifier scan and ledger-linked final; Studio Features & Streams and Ops Stream Health ingestion/dead-letter/recovery/feature-history UI and Ops routes; replay actor auditing; loading/error `h1`; accessible palette names; focusable scroll regions; rollout contrast and Ops header landmark fixes; committed local e2e and axe evidence.

Remaining blockers for pilot/production: shared multi-writer DB/RLS/HA, external IdP/SSO/SAML/SCIM, KMS/WORM/SIEM, Docker/Helm/Terraform/cloud execution, fixed-hardware SLO certification, independent penetration test, production/customer data validation, real-data quality gaps, Firefox/WebKit and native screen-reader testing, WCAG certification. Evidence: `docs/FINAL_COMPLETION_REPORT_20261225.md`, `docs/CANONICAL_EVAL_V2_PROTOCOL.md`, `docs/EXECUTION_LEDGER_20261225.md`, `docs/acceptance/final-completion-20261225/`.

### Independent audit follow-up

A single independent audit after commit `582127c` supported **level 2** and reported no missing core capability. Actionable findings were fixed and re-checked: v2 unit fixture (H1), v2 runner/verifier bypass hardening with disclosed post-run drift (H2), axe gate on any violation (M2), connected-page first-Tab skip-link check via same-tab reload with tab restoration (M3), Ops dead-letter audit ordering (L1), and verifier completeness (L2). The v2 final artifact's `git_dirty: true` provenance (M1) is accepted and disclosed because rerunning would consume the protected key. A second audit pass on the follow-up worktree found no new high/medium defect; its low-severity refinements were applied (negative audit assertion for failed tenant reads, verifier classification of numeric v2 versions and invalid canonical artifacts, precise protocol wording). Final observed checks: pytest 428 passed / 1 skipped / 88.85% branch coverage in 66.27 s, `verify_artifacts.py` exit 0 (98 matching code hashes, 60 disclosed drift entries, 0 failures), 114 axe runs with 0 any-impact violations and 77/12,635 incomplete contrast nodes, e2e 17/17. Production blockers are unchanged; readiness remains **2**.
