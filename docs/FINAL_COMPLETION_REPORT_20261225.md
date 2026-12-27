# CausalStream Final Completion Report — 2026-12-25

This is the authoritative evidence-based report for the 2026-12-25 completion pass. Everything below was run locally in the workspace. Nothing was pushed, merged, published, deployed or billed. Prior reports remain historical where not contradicted here.

## A. Repository

- **Start HEAD:** `f7a0ba7` ("Trim dead UI scaffolding and align evidence after design audit"), with `f3eb27d` retained in history and all earlier commits and historical evidence preserved.
- **Branch:** `v1.0-rc1-source`.
- **Local commits in this pass:**
  - `7bd7a42` — Close ingestion/recovery gaps, add canonical eval v2 and browser acceptance.
  - `9ea3c9b` — Record canonical evaluation v2 validation and ledger-linked final test.
  - Documentation/audit-fix commits follow on the same branch; the final HEAD is reported in the handoff message and `git log --oneline -6`.
- **Changed files in code commit `7bd7a42` (24 modified + new files):** backend `api.py`, `internal_api.py`, `state.py`; new `benchmarks/run_canonical_eval_v2.py`; extended `research/benchmarks/verify_artifacts.py`; new `tests/test_canonical_eval_v2.py`; extended `tests/test_platform_integration_new.py`; Studio and Ops `types.ts`, `App.tsx`, tab components and `frontend/src/components/ui.tsx`; e2e `acceptance.mjs`, new `accessibility.mjs`, `package.json`/lock (axe-core 4.14.1 dev dependency); acceptance evidence under `docs/acceptance/final-completion-20261225/`. Commit `9ea3c9b` adds v2 artifacts and ledger entries. Docs commit follows.
- **Working tree:** clean after each commit; `git diff --check` exit 0 on the code commit. No historical evidence file was reset, rewritten or deleted.

## B. Feature completion inventory

| Capability / workflow | Backend, persistence, authorization | UI and verification | State |
| :--- | :--- | :--- | :--- |
| M5 canonical temporal evaluation protocol | `benchmarks/run_canonical_eval_v2.py`; global hash-chained ledger reservation/finalization; manifest freeze; hardened canonical experiment-ID regex, CLI override removal and repository ledger binding; verifier pins v1, scans all experiment dirs for v2 and checks manifests/receipts. | CLI artifacts `research/experiments/canonical-eval-v2-*`; independent `verify_artifacts.py` exit 0 (0 failures; 60 disclosed drift entries including 2 post-run v2 runner-hardening entries). | **Complete and verified** (synthetic protocol; M5 closed after audit follow-up). |
| Durable ingestion status, dead letters and replay | Customer routes `GET /v1/ingestion/status`, `GET/POST /v1/ingestion/dead-letters[/replay]` (`events` scope); new Ops routes `GET /v1/ops/ingestion`, `GET /v1/ops/ingestion/dead-letters`, `POST /v1/ops/ingestion/dead-letters/replay` (staff auth); SQLite single-host store; replay audit records actor (`customer:<key_id>` / staff actor). | Studio Features & Streams "Ingestion & recovery" card; Ops Stream Health "Durable ingestion & recovery" card; committed e2e covers status, load DLQ, replay, notices and audit; reader-scope controls disabled. | **Complete and verified** for single-host SQLite; no Kafka/Flink/shared stream (external blocker). |
| Durable point-in-time feature history | `POST /v1/features/history/query` (bitemporal store, `features` scope); SQLite feature-history DB optional; contract-bound writes. | Studio "Durable feature history" form, validation error alert, query result; e2e + axe form-error check. | **Complete and verified** for single-host; no distributed feature store. |
| Studio Overview, Rankers, Recommendations, Methods, Experiments & OPE, Rollout & API Keys | Existing APIs, policy versions/approvals, OPE estimators/gate, rollout state machine, keys/audit. | All 7 tabs loaded in e2e and axe matrix; loading/error states now render `h1`. Prior release-candidate and design evidence covers preview/evaluate, ranker approval, OPE load/evaluate, rollback/reset, key creation and read-only gating. | **Complete and browser-verified**; production blockers remain (shared state, IdP, SLO). |
| Ops Overview, Tenants, Stream Health, Kill Switch & Audit, Models & Indices | Existing Ops APIs plus new ingestion routes; tenant isolation and audit chain; staff key/TOTP; CSV/OpenLineage/evidence downloads. | All 5 tabs loaded in e2e and axe matrix; Ops ingestion triage/replay exercised in e2e; prior evidence covers kill switch, tenant create, audit filter/Details/exports and evidence verify. | **Complete and browser-verified**; no external SIEM/KMS/shared DB. |
| Recommendation decision pipeline | Catalog → PIT features → retrieval → ranking/rerank → constraints → propensity logging → feedback → OPE → approval → rollout → rollback. | Existing full pytest suite (428 passed) plus synthetic bench; e2e preview/decision path; local `/v1/rank` smoke probe (HTTP 200 and expected 429 rate limits). | **Implemented and tested**; real-data full-pipeline quality remains weak on MovieLens/KuaiRec (documented). |
| Competitive research program | Frozen real-data artifacts (MovieLens 32M, Last.fm 2K, KuaiRec v2, Open Bandit men, 4 Amazon categories, 1 Criteo shard, cross-category pilot). | `verify_artifacts.py`: 11/11 checked artifacts, 22 manifests, 34 dataset hashes, 60 disclosed drift entries (58 legacy + 2 post-run v2 hardening), 0 failures. | **Preserved**; MIND/Yelp/full Criteo blocked; no new real-data runs this pass. |
| Production enterprise features (shared DB/RLS/HA, SSO/SAML/SCIM, KMS/SIEM/WORM, cloud deployment, fixed-hardware SLO, independent pen test) | Not implemented or externally blocked. | Documented below and in `KNOWN_LIMITATIONS.md`. | **Unavailable / blocked**; not claimed. |

## C. Frontend

- **Design preservation:** frozen 2026-12-24 flat "lab instrument / editorial ledger" design was kept. `frontend/scripts/design-check.mjs` reports `ok=true`, 0 tell findings on 36 files (2 allowed loading-spinner exceptions), CSS parity preserved. Changes in this pass are targeted functional/accessibility corrections, not a redesign.
- **Committed browser acceptance:** `frontend/e2e/acceptance.mjs` passed locally on a fresh demo stack (Chromium headless shell from `/tmp/pwlibs`), 17/17 results. Log: `docs/acceptance/final-completion-20261225/e2e_acceptance.log` (exit 0; Studio connect, all 7 Studio tabs, viewport overflow checks, ingestion/dead letters/history, command palette, read-only gating, Ops connect, Ops tabs with ingestion triage/replay, and zero uncaught browser errors). The connected-workspace first-Tab check reloads the same tab (sessionStorage preserves the connection), asserts the skip link is first in tab order, then restores the active tab by accessible label.
- **Accessibility matrix:** `frontend/e2e/accessibility.mjs` ran 114 axe-core 4.14.1 scans across Studio and Ops, both themes, all screens including connect gates and the open command palette, at 1440, 768, 390 and 640×512 (reflow viewport equivalent to 200% zoom on a 1280×1024 window). Result: **0 violations of any impact (the gate fails on any axe violation), 0 failed keyboard/dialog/form/reduced-motion checks, 0 overflow failures, 0 page errors**. Evidence: `axe_report.json`, `axe_summary.txt`, `axe_run.log`, 42 screenshots in `screens/` (light/dark, desktop/mobile).
- **Keyboard/dialog/semantics checks observed:** fresh-page first Tab lands on "Skip to main content" with visible 2px focus outline; Enter moves focus to `<main>`; reverse Tab from first nav item reaches skip link; forward Tab returns to Overview; command palette opens as modal dialog with focus in the search combobox, Tab stays inside, Escape closes and restores focus to trigger, Ctrl+K opens/Escape closes; invalid durable-history query announces `role="alert"`; reduced-motion media query applied with transition/animation durations 0; loading/initial-error states include an `h1`.
- **Defects found and fixed from axe/browser runs:** palette button label-in-name mismatch; scrollable method/table/code regions not keyboard focusable; rollout active-step card contrast (3.61:1/4.27:1) replaced with an inset ring; Ops desktop top bar moved into `<header>`; early loading/error states lacked `h1`.
- **Residual accessibility limits:** axe returned **incomplete** `color-contrast` checks (not violations) on 77 runs / 12,635 nodes, dominated by rows clipped inside scrollable method/audit lists and Recharts SVG tick text whose background axe cannot compute. Token contrast is documented at ≥4.5:1, but clipped/SVG text still needs manual review. Firefox/WebKit, native screen readers and a literal browser zoom control were not tested. The axe gate now fails on any axe violation (not only serious/critical). Manual visual review covered the two new light 1440 screenshots (`studio-features-streams-light-1440.png`, `ops-stream-health-light-1440.png`); the other 40 automated screenshots were not manually reviewed. **No WCAG certification is claimed.**

## D. Science

- **Datasets and licenses:** unchanged frozen real-data program (MovieLens 32M research/citation; Last.fm/HetRec research; KuaiRec strictest CC BY-SA 4.0; Amazon Reviews 2023 research-only as no explicit license in README; Criteo CC BY-NC-SA 4.0; Open Bandit men campaign research policy data). MIND requires Microsoft Research License acceptance; Yelp returned 403/terms; full Criteo (~1 TB) exceeds local disk. No unofficial mirrors used.
- **Reproduced / existing baselines:** preserved frozen real-data artifacts (10 legacy + canonical v1 = 11 ledger-linked artifacts checked). No new MIND/Yelp/real-data evaluation was possible this pass; no competitive-win claim is made. Existing mixed/negative findings stand: CausalStream engine loses to ItemKNN on Last.fm shared sampled candidates and to target popularity in the cross-category pilot; loses on MovieLens sampled candidates; full retrieval-to-slate pipeline has low recall and repetition issues on MovieLens/KuaiRec; Open Bandit empirical-greedy target has poor overlap.
- **New canonical v2 results (SYNTHETIC):** validation (clean commit `7bd7a42`, no ledger write) and protected final test (reservation seq 11, completion seq 12) reproduce v1 point estimates because v2 changes governance, not scoring: validation `engine_rank` NDCG@10 `0.1702` / recall `0.3767` vs cosine `0.1251` / `0.2600` and popularity `0.0339` / `0.0667`; final `engine_rank` `0.2081` / `0.3411`, relevance-only `0.2309` / `0.3969`, full pipeline `0.1975` / `0.3228`, cosine `0.1879` / `0.3117`, popularity `0.0408` / `0.0694`. Full table and artifact hashes: `docs/CANONICAL_EVAL_V2_PROTOCOL.md`.
- **Uncertainty and limitations:** v2 reuses v1's pooled bootstrap 95% CIs over 300 user-seed rows, which ignore seed clustering; shared candidate-list consistency is asserted by construction; dataset is synthetic; binary holdout labels; single recorded final test per protocol. Existing ablation and real-data evidence is frozen, not rerun.
- **Immutable artifact references:** v1 frozen files unchanged (manifest file `51fece4e…`, final `61fe83417…`, validation `6f062d63…`); v2 validation `research/experiments/canonical-eval-v2-validation-20261225/validation.json` and final `research/experiments/canonical-eval-v2-final-20261225/final.json` (file `56f57667…`), ledger entries 11–12. `verify_artifacts.py` exit 0 with 0 failures. Provenance note: v2 final records `git_dirty: true` only because the validation output directory was untracked at final start; all protected code matched `7bd7a42`; see protocol doc.

## E. Security

- **Scans:** Bandit `-r src/ -ll` exit 0: 0 high, 0 medium, 2 low severity / high confidence (documented baseline; no new findings); 8 `#nosec` SQL/URL annotations remain documented. Ruff/mypy pass. No dependency audit was rerun in this pass; prior `npm audit --omit=dev` 0 vulnerabilities remains historical.
- **Tests:** full pytest **428 passed, 1 skipped** includes authorization, tenant isolation, security/audit, governance durability, evidence integrity, OPE, observability, the new Ops ingestion/replay audit test and v2 protocol/verifier bypass tests. Backend enforces scopes; browser read-only checks only hide/disable controls as UX hints. New Ops read/triage routes require staff auth; dead-letter reads are audited only after tenant validation succeeds, and replay audit attributes actor (`customer:<key_id>` or staff). Rate limiting was observed live: local `/v1/rank` probe returned HTTP 429 under rapid requests, with no 5xx.
- **Tenant isolation:** Ops ingestion status is sanitized and cross-tenant reads/triage/replay are audited; existing cross-tenant API tests pass. Single-host SQLite and process-local counters only.
- **Remaining risks:** no shared multi-writer DB/RLS/HA, no external IdP/SSO/SAML/SCIM, no KMS/HSM or WORM/SIEM audit anchoring, no independent penetration test, no backup/restore drill, symmetric app-managed HMAC evidence signing, TOTP replay handling not independently tested here. These are explicit production blockers, not claimed controls.

## F. Engineering

| Check | Observed result |
| :--- | :--- |
| `uv lock --check` | Exit 0 (176 packages resolved) |
| `ruff check src tests benchmarks` / `ruff format --check src tests benchmarks` | Exit 0; 62 files checked/formatted |
| `mypy src/causal_stream` | Exit 0; no issues in 27 source files |
| `bandit -r src/ -ll` | Exit 0; 0 medium/high; 2 low/high-confidence; 0 skipped files |
| `pytest -q --cov=causal_stream --cov-report=term-missing` | **428 passed, 1 skipped, 1 warning in 66.27 s; 88.85% branch coverage** (85% gate) |
| `benchmarks/run_bench.py` | Exit 0: PIT RMSE 2.6664 vs leaky 8.5424; P50 6.09 ms/P99 10.04 ms; NDCG@10 0.9292; MMoE NDCG@10 0.8342, ECE 0.3645 → 0.1279; etc. |
| `verify_artifacts.py` | Exit 0, `failures: []`: ledger valid; 11/11 artifacts; 1 reservation/1 linked; 22 manifests; 34 dataset hashes verified; 98 matching code hashes; 60 disclosed drift entries (58 legacy + 2 post-run v2 runner hardening); v1 verified; v2 1 reservation / 1 completion / 1 final / 1 validation / 0 unledgered |
| Studio build / Ops build | Both exit 0 (`tsc --noEmit && vite build`) |
| `design-check.mjs` | Exit 0: `ok=true`, 0 findings, 36 files, 2 allowed spinner exceptions |
| `node --check` e2e scripts | Exit 0 for `acceptance.mjs` and `accessibility.mjs` |
| Playwright acceptance | Exit 0, 17/17 results pass on fresh demo stack; connected-page first-Tab check uses same-tab reload (sessionStorage) and restores the active tab |
| Axe/keyboard/responsive matrix | 114 runs, 0 violations of any impact (gate fails on any axe violation), 0 failed checks, 0 overflow failures, 0 page errors (77 runs with 12,635 incomplete contrast nodes noted above) |
| Local performance smoke | 200 sequential + 240 concurrent (8 workers) read/rank requests: 0 HTTP 5xx; `/v1/rank` returned expected 429s; concurrent 200 successes/0.799 s ≈ 250.4 successful req/s, p50 26.5 ms / p95 39.1 ms / p99 59.0 ms. Synthetic local fixture only, **not an SLO**. |
| C++20 ring / Helm / Terraform / Docker / remote CI | Not rerun this pass (no C++ or deploy changes; tools/targets absent); prior results remain historical |
| `research/benchmarks/csbench/tests_core.py` | Not rerun separately this pass; `tests/test_canonical_eval_v2.py` ran inside the full suite |

## G. Release readiness

**Classification: 2 — Functional integrated product (release-candidate state). Not approved for production deployment.**

Evidence supporting level 2: M5 is now closed with a versioned, ledger-linked, independently verified v2 canonical protocol; Studio and Ops ingestion/recovery workflows are connected to persisted backend behavior with audited replay; committed Playwright acceptance passes across all Studio/Ops tabs and workflows; 114 axe runs pass every screen/theme/viewport with zero serious/critical findings; full backend suite, coverage gate, typecheck, lint, security scan, builds, benchmark harness and artifact verifier all pass on the final code.

Why not level 3/4/5: no shared multi-writer database with RLS/HA, no external IdP/SSO/SAML/SCIM, no KMS/WORM/SIEM integration, no Docker/Helm/Terraform/cloud execution, no fixed-hardware production load/SLO or independent penetration test, no production/customer data validation, real-data engine results are mixed and partly weak, MIND/Yelp/full Criteo remain blocked, and browser coverage is Chromium-only without native screen-reader review or WCAG certification.

## H. Final handoff

### Run the application (from repo root)

```bash
# 1. Environment (required; use strong secrets)
export CAUSALSTREAM_OPS_API_KEY='replace-with-ops-key-8plus-chars'
export CAUSALSTREAM_API_KEYS='acme:replace-with-customer-key-8plus-chars'
# Optional single-host durability:
# export CAUSALSTREAM_STATE_DB_PATH=/var/lib/causalstream/state.db
# export CAUSALSTREAM_INGESTION_DB_PATH=/var/lib/causalstream/ingestion.db
# export CAUSALSTREAM_FEATURE_HISTORY_DB_PATH=/var/lib/causalstream/features.db
export CAUSALSTREAM_CORS_ORIGINS='http://localhost:5173'
export CAUSALSTREAM_OPS_CORS_ORIGINS='http://localhost:5174'

# 2. APIs
.venv/bin/uvicorn causal_stream.api:app --host 0.0.0.0 --port 8000
.venv/bin/uvicorn causal_stream.internal_api:create_app --factory --host 0.0.0.0 --port 8001

# 3. Frontends (separate terminals)
cd frontend && npm ci && npm run dev       # http://localhost:5173, proxies /api -> :8000
cd frontend-ops && npm ci && npm run dev   # http://localhost:5174, proxies /ops-api -> :8001
```

The two Uvicorn processes do not share in-memory mutations; use the shared-state factory pattern or configure the optional single-host SQLite paths. Required services: Python 3.12 `.venv` with locked dependencies, Node/npm for UIs. No external service is required for local single-host use; Redis (`CAUSALSTREAM_REDIS_URL`) and FAISS are optional. Production needs a shared database/IdP/KMS/SIEM/deployment platform that are **not** included here.

### Tests and checks

```bash
uv lock --check
.venv/bin/ruff check src tests benchmarks
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy src/causal_stream
.venv/bin/bandit -r src/ -ll
.venv/bin/python -m pytest -q --cov=causal_stream --cov-report=term-missing
.venv/bin/python benchmarks/run_bench.py
.venv/bin/python research/benchmarks/verify_artifacts.py

# Frontends
cd frontend && npm run build && node scripts/design-check.mjs
cd frontend-ops && npm run build

# Committed browser suites (Chromium + local Chromium libs required)
cd frontend && npm run test:e2e
cd frontend && STUDIO_URL=http://127.0.0.1:3001 OPS_URL=http://127.0.0.1:5274 npm run test:a11y
```

For local e2e, set `STUDIO_URL`, `API_URL`, `OPS_URL` to the running demo/API instances; the local demo fixture used in this pass is `research/_inspect/demo_stack.py` (ignored helper, not a product component).

### Benchmarks and artifacts

```bash
# Canonical protocol v2 (do not rerun the consumed final-test key)
.venv/bin/python benchmarks/run_canonical_eval_v2.py --experiment-id canonical-eval-v2-validation-<new-date>
.venv/bin/python research/benchmarks/verify_artifacts.py
```

The final-test key is consumed (ledger sequences 11–12); reruns of `canonical-eval-v2-final-20261225 --evaluate-final-test` must be refused. New final-test evidence requires a new protocol version/identifier and new pre-registration. Existing frozen v1 files must not be edited. Other synthetic/real-data research commands are documented in `README.md` and `HANDOFF.md`.

### Environment variables (see `docs/API_REFERENCE.md`)

Required: `CAUSALSTREAM_OPS_API_KEY`, `CAUSALSTREAM_API_KEYS` (plus `CAUSALSTREAM_CORS_ORIGINS`/`CAUSALSTREAM_OPS_CORS_ORIGINS` for local UIs). Common optional: `CAUSALSTREAM_STATE_DB_PATH`, `CAUSALSTREAM_INGESTION_DB_PATH`, `CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`, `CAUSALSTREAM_AUDIT_LOG_PATH`, `CAUSALSTREAM_MODEL_ARTIFACT_DIR`, `CAUSALSTREAM_REDIS_URL`, `CAUSALSTREAM_REQUIRE_POLICY_APPROVAL`, `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` (+ key id / verify keys), `CAUSALSTREAM_TRUST_PROXY_HEADERS`, rate-limit/body-limit/auth-backoff and optional OIDC variables.

### Known limitations

Summarized in section G and fully in `docs/KNOWN_LIMITATIONS.md`; M5 v2 details in `docs/CANONICAL_EVAL_V2_PROTOCOL.md`; pass ledger in `docs/EXECUTION_LEDGER_20261225.md`; browser/axe evidence in `docs/acceptance/final-completion-20261225/`.

### Independent audit

A single independent `independent-auditor` pass was run after documentation commit `582127c`; all actionable findings were fixed and re-checked locally. Details are in the audit addendum below.

## Independent audit addendum (after commit 582127c)

An independent `independent-auditor` pass reviewed the repository at `582127c`. It supported readiness classification 2 and reported no missing core product capability, with the defects below. All actionable findings were fixed and re-checked locally. A second audit pass on the follow-up worktree is recorded after the table.

| Finding | Disposition | Observed evidence after fix |
| :--- | :--- | :--- |
| **H1** v2 unit fixture used a historical ledger entry that did not exist, so the new test failed at HEAD | **Fixed** | `tests/test_canonical_eval_v2.py` now seeds a real hash-chained ledger with canonical IDs and adds bypass/verifier tests; 5 targeted tests passed; full suite 428 passed, 1 skipped. |
| **H2** M5 v2 runner accepted alternate paths/ledger via CLI and arbitrary IDs; verifier scanned only `canonical-eval-v2-*` dirs | **Fixed** (hardening after official run, disclosed drift) | Runner enforces `^canonical-eval-v2-[a-z0-9][a-z0-9-]{0,79}$`, removes CLI `--artifact-root`/`--ledger-path`, and binds repository-root final runs to the repo ledger; verifier scans every experiment dir for v2 artifacts and checks protocol/version/schema/stage/manifest-copy/digest/receipt/historical binding. Official artifacts were not modified; verifier reports 98 matching code hashes, 60 disclosed drift entries (including 2 entries for `benchmarks/run_canonical_eval_v2.py`), 0 failures. |
| **M1** official v2 final artifact records `git_dirty: true` | **Accepted, disclosed; not rerun** | Rerunning would consume the protected final key. Provenance was the untracked validation output directory only; all protected manifest code matched `7bd7a42`. Future workflow: commit validation before final. |
| **M2** axe gate failed only on serious/critical violations | **Fixed** | `accessibility.mjs` `ok` requires zero violations of any impact. Rerun: 114 runs, 0 any-violation runs, 0 failed checks, 0 overflow, 0 page errors (77 runs / 12,635 incomplete contrast nodes). |
| **M3** connected-page skip-link assertion was skipped or navigated away | **Fixed** | `acceptance.mjs` checks the connected first-Tab skip link via same-tab reload and restores the active tab; final fresh-stack run passes 17/17. |
| **L1** Ops dead-letter read audit ran before tenant validation | **Fixed** | `state.ingestion_dead_letters(...)` now runs before `state.audit(...)`; targeted test passes. |
| **L2** verifier v2 checks were incomplete | **Fixed** | Full-directory v2 scan with manifest copy/digest, protocol/version/schema/stage, historical reference and receipt-field checks; bypass unit test passes. |

**Second audit pass (follow-up worktree):** the auditor reported no new high- or medium-severity defect and confirmed H1/H2/M2/M3/L1/L2 fixed or properly disclosed. Three low-severity refinements were applied before commit: (a) the Ops test now asserts that the failed unknown-tenant dead-letter read adds no audit entry, (b) the verifier treats numeric `protocol_version: 2` as v2 and fails on invalid JSON or non-object artifacts in canonical v2 directories, with coverage added to the existing verifier test, and (c) the protocol doc now states precisely that `run_protocol` overrides are refused only for repository-root runs. After these edits: targeted tests 5 passed; full pytest 428 passed, 1 skipped, 88.85% branch coverage in 66.27 s; `verify_artifacts.py` exit 0 with 98 matching code hashes, 60 disclosed drift entries and 0 failures; Ruff/format, mypy and Bandit pass. The second auditor did not rerun full pytest, e2e or axe; the full pytest log was refreshed after the edits, while e2e/axe were last run on unchanged frontend code.

Residual limits are unchanged and disclosed: synthetic-only v2 data, local single-host ledger and SQLite, pooled bootstrap ignoring seed clusters, Chromium-only browser checks, incomplete axe contrast nodes, no manual review of 40 of 42 new screenshots, and the production blockers in section G. No WCAG certification or production readiness is claimed.
