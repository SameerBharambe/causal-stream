# Execution Ledger — 2026-12-25

Branch: `v1.0-rc1-source`. Start HEAD: `f7a0ba7` (containing `f3eb27d`). No push, merge, publish, deploy or customer-infrastructure change. All work is local.

## Completed and verified

| Area | Work | Evidence |
| :--- | :--- | :--- |
| M5 canonical protocol | Added `benchmarks/run_canonical_eval_v2.py` (protocol v2, schema 2, dataset version/preprocessing fields, global ledger reservation before scoring, manifest freeze, receipt). Preserved v1 files untouched. Post-audit hardening: canonical experiment-ID regex, removal of CLI artifact-root/ledger-path overrides, repository-root ledger binding; two official v2 manifests disclose post-run runner drift. | `tests/test_canonical_eval_v2.py` (5 targeted tests incl. bypass tests; full suite 428 passed); official validation/final at `7bd7a42`; `verify_artifacts.py` exits 0. |
| M5 verifier | `research/benchmarks/verify_artifacts.py` pins v1 manifest/final/validation file hashes and canonical digest, verifies historical copies, requires v2 finals to be ledger-linked, scans every experiment directory for v2 artifacts, checks protocol/version/schema/stage/manifest-copy/digest/receipt binding, and rejects unledgered or non-canonical v2 finals. | `verify_artifacts.py` output in `docs/acceptance/final-completion-20261225/verify_artifacts.log`: historical v1 verified; v2 1 reservation / 1 completion / 1 final / 1 validation / 0 unledgered; 98 code hashes matching; 60 disclosed drift entries (58 legacy + 2 post-run v2 hardening); 0 failures. |
| Ops ingestion/recovery | Added `GET /v1/ops/ingestion`, `GET /v1/ops/ingestion/dead-letters`, `POST /v1/ops/ingestion/dead-letters/replay`; sanitized cross-tenant status, tenant/scope/limit triage, audited reads and replay with staff actor; dead-letter read audit is written only after tenant validation succeeds. | `tests/test_platform_integration_new.py::test_ops_ingestion_status_dead_letter_triage_and_audit`; browser e2e Ingestion & recovery Ops step. |
| Studio ingestion/recovery | Features & Streams now exposes ingestion status, dead-letter scope/load/replay, notices/failures, and durable feature-history query; dead-letter actions require `events` scope and are disabled for read-only keys. | Committed e2e step "Features & Streams exposes durable ingestion, dead letters and history queries"; axe matrix screen pass; reader-scope controls checked in e2e. |
| Replay auditing fix | `replay_ingestion_dead_letters` now requires an actor, records `ingestion.dead_letters.replay` with actor; customer calls pass `customer:<key_id>`, Ops passes `staff_ops`. ValueError maps to StateError 422. | Full pytest; new Ops test asserts audit entries. |
| Accessibility defect | Loading/initial-error states of all Studio and Ops tabs now render `PageHeader` (`h1`) instead of bare loading/error blocks. | E2E checks headings on every tab/connect gate; axe matrix 0 violations. |
| Accessibility fixes from axe run | Fixed label-in-name mismatch on palette triggers (accessible names include visible label and shortcut; shortcut `kbd` hidden from accessible text); made scrollable table/list/code regions keyboard focusable with labels; removed success-tint contrast failure on active rollout card; changed Ops desktop top bar to a `<header>` landmark. | Axe report after audit-fix rerun: 114 runs, 0 any-impact violations, 0 failed checks, 0 overflow failures, 0 page errors (77/12,635 incomplete contrast nodes). |
| Browser acceptance | Extended `frontend/e2e/acceptance.mjs` for new Studio/Ops ingestion, dead-letter, feature-history and reader-gating flows; connected-page first-Tab check reloads same tab (sessionStorage preserves connection) and restores the active tab by accessible label. Added `accessibility.mjs` axe/keyboard/dialog/form/reduced-motion/responsive matrix and `test:a11y`. | `e2e_acceptance.log` exit 0 (17/17 results pass on fresh demo stack); `axe_report.json`, `axe_summary.txt`, `screens/` (42 PNGs). |
| Local performance smoke | Read/rank probe against the local demo fixture: 200 sequential + 240 concurrent mixed requests at 8 workers, 0 HTTP 5xx; `/v1/rank` hit expected HTTP 429 rate limiting. | `performance_probe.json` (explicit synthetic/local classification, nearest-rank percentiles over HTTP 200). |
| Documentation | Added this ledger, `CANONICAL_EVAL_V2_PROTOCOL.md`, `FINAL_COMPLETION_REPORT_20261225.md`; updated README/HANDOFF/readiness/limitations/matrix/API/scientific/frontend/design docs with dated 2026-12-25 sections. | This documentation commit and links. |

## Failed, found and fixed

| Defect | Impact | Fix |
| :--- | :--- | :--- |
| M5 canonical protocol bypass (per-output-path lock only) | Final-test key could be reused through another output path/runner. | Versioned v2 runner with global ledger reservation before scoring and verifier rejection of unledgered canonical finals; v1 frozen. |
| Ops had no ingestion/dead-letter triage endpoints or UI; Studio had no ingestion recovery/history panel | Operator and customer recovery workflows were incomplete in the UI. | Added endpoints, persistence-backed state methods, Studio/Ops panels, e2e coverage. |
| Replay audit omitted actor | Audit entry could not attribute customer vs staff replay. | Actor argument threaded through state/API/Ops; new audit test. |
| No `h1` in early loading/error states | Semantic heading gap while tabs loaded or failed. | `PageHeader` rendered in loading/error returns of all affected tabs. |
| Audit H1: v2 unit fixture used an invalid historical ledger entry, failing at HEAD | Test defect blocked green suite at HEAD. | Rewrote fixture with real hash-chained ledger entries and canonical IDs; added bypass/verifier tests. |
| Audit H2: M5 v2 runner exposed CLI path/ledger overrides and arbitrary IDs; verifier scanned only prefixed dirs | Final-test protection could be bypassed through alternate paths/IDs or unlisted directories. | Canonical ID regex; removed CLI `--artifact-root`/`--ledger-path`; repository-root runs bound to repo ledger; verifier scans all experiment dirs and checks manifest/receipt/protocol binding; 2 v2 post-run drift entries disclosed. |
| Audit M2: axe `ok` ignored moderate/minor violations | Gate could pass with non-serious axe violations. | `ok` now requires zero violations of any impact; rerun 114 runs, 0 anyViolationRuns. |
| Audit M3: connected-page skip-link step navigated away | E2E skipped or broke the connected first-Tab assertion. | Same-tab reload preserves connection; verifies first Tab lands on skip link, then restores active tab; 17/17 pass. |
| Audit L1: Ops dead-letter read audit ran before tenant validation | Failed tenant reads could write audit entries. | `state.ingestion_dead_letters(...)` now before `state.audit(...)`; targeted test passes and the test now asserts the failed unknown-tenant read adds no audit entry. |
| Second audit low-severity refinements | Numeric v2 protocol versions or broken artifacts in non-canonical/canonical dirs could be skipped; protocol wording imprecise; README gate wording stale. | Verifier classifies numeric `protocol_version: 2`, fails on invalid JSON/non-object artifacts, and the existing verifier test covers both; protocol doc wording corrected; README gate wording updated. Full re-check: 428 passed / 1 skipped / 88.85% in 66.27 s; verify 98 matching / 60 drift / 0 failures. |
| Palette trigger accessible name mismatch (axe serious) | Visible text was not contained in accessible name. | Names now include visible label and shortcut text; whitespace added between label and shortcut; axe passes. |
| Scrollable regions not keyboard focusable (axe serious) | Keyboard users could not scroll method lists, tables or code blocks. | Focusable labeled regions / `tabIndex=0` on scrollable containers. |
| Active rollout step contrast 3.61:1 / 4.27:1 | Text contrast fell below 4.5:1 on tinted card. | Replaced tint with inset ring; targeted contrast check in axe passes. |
| Ops desktop content outside landmark (axe moderate) | Top bar content was not inside a landmark. | Changed desktop top bar wrapper to `<header>`. |
| E2E test defects (first Tab sequencing, duplicate locator, heading role) | Tests could fail on correct UI. | Corrected test harness only; product defects fixed separately (no assertion weakening). |
| Audit M1: v2 final artifact records `git_dirty: true` | Provenance not clean at final start (untracked validation directory). | Accepted and disclosed in protocol/report; not rerun because the key is consumed; future workflow commits validation before final. |

## Blocked (external or infrastructure)

- **MIND:** official Microsoft Research License acceptance required; unofficial mirrors not used.
- **Yelp:** HTTP 403 / terms required; not acquired.
- **Full Criteo:** ~1 TB exceeds local storage; only one 93 MB shard used in frozen program.
- **Shared multi-writer DB/RLS/HA, SSO/SAML/SCIM, cloud KMS/HSM/SIEM, WORM audit anchoring:** no managed infrastructure or identity provider available; local SQLite snapshot and HMAC signing remain single-host/application-managed.
- **Docker/Helm/Terraform/cloud deployment, remote CI, fixed-hardware production load/SLO, independent penetration test, third-party rerun:** tools/targets absent or out of scope (no push/deploy/cost).
- **Browser engines:** Firefox/WebKit and real screen-reader testing not available; axe + Chromium headless-shell only.

## Unverified or residual limitations

- Axe `color-contrast` returned **incomplete** on 77 runs / 12,635 nodes (not violations). Breakdown from probes: rows clipped inside the scrollable method-registry/audit lists and SVG chart tick labels (Recharts background cannot be determined). Token contrast was computed manually and all automated contrast checks that could run returned 0 violations; manual review of the clipped/SVG text remains advisable at release time. **No WCAG certification is claimed.**
- Local performance probe is a single-host synthetic demo fixture, not production load/SLO certification; `/v1/rank` 429s are expected rate-limit responses.
- Canonical v2 final artifact records `git_dirty: true` because the validation output directory was untracked when final started; all protected code matched commit `7bd7a42` and the verifier passes. Commit validation artifacts before future final runs.
- Real-data research artifacts remain frozen historical evidence; this pass did not rerun MIND/Yelp/real-data benchmarks or change their conclusions.
- Production readiness remains **2 — Functional integrated product (release-candidate state)**.

## Local commits in this pass

- `7bd7a42` — Close ingestion/recovery gaps, add canonical eval v2 and browser acceptance.
- `9ea3c9b` — Record canonical evaluation v2 validation and ledger-linked final test.
- `582127c` — Add final completion, canonical v2 protocol and execution-ledger documentation with acceptance evidence.
- Audit-fix commit follows on the same branch (H1/H2/M2/M3/L1/L2 fixes, refreshed evidence and document counts); final HEAD is reported in the handoff message.
