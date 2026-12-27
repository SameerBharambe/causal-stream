# Frontend Acceptance Report

Date: 2026-12-24 · Branch: `v1.0-rc1-source` · Baseline: `72c63de`

This report records the verification of the Studio and Ops brand, design-system and frontend redesign. It states what was executed, what passed, and what could not be executed in this environment. See [FRONTEND_DESIGN_AUDIT.md](FRONTEND_DESIGN_AUDIT.md) for the before/after analysis, [BRAND_GUIDELINES.md](BRAND_GUIDELINES.md) and [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md) for the system itself. Production readiness is not claimed.

## 1. Summary

| Item | Result |
| :--- | :--- |
| Studio + Ops brand, tokens, shells, tabs and shared components | Implemented; backend untouched |
| Studio production build + typecheck | Pass |
| Ops production build + typecheck | Pass |
| `frontend/e2e/acceptance.mjs` syntax (`node --check`) | Pass (selectors updated to "Connect workspace") |
| Python test suite | 423 passed, 1 skipped, 1 warning, 88.83% coverage (85% gate) |
| Ruff check / format, mypy, Bandit, `uv lock --check` | Pass |
| Cloud-browser acceptance-equivalent flows | Pass for the Studio flows listed in section 4; Ops read/navigation/a11y/responsive and audit-detail checks pass; no Ops mutations issued this pass |
| Responsive checks at 1440, 768, 390 px | No page-body horizontal overflow; Studio mobile header/status row and Ops mobile section rail fit; mobile Studio connect shows the connection card before the hero copy |
| Accessibility checks (DOM + keyboard skip link) | Pass for shells, connect screens and loaded main views; no automated axe/WCAG or screen-reader run |
| Local `npm run test:e2e` | **Not run** — Playwright Chromium is not installed and system `libglib-2.0` is unavailable in this VM |
| 21st.dev live search | **Blocked** — `TWENTYFIRST_TOKEN` absent; offline `21st check` ran (65 findings, reviewed) |
| Commits | Local only; no push, merge or deploy |

## 2. Environment

- Workspace: `/workspace/chats/f3a691ddde0f7b623df581ce`.
- Cloud Chromium via Playwright (`preview_playwright`) against Vite dev servers on reserved port 3001 with proxies to a local demo stack (Studio API `http://127.0.0.1:8100`, Ops API `http://127.0.0.1:8101`, shared in-process `PlatformState`). Each app was run on port 3001 in turn because only that preview port is exposed through the preview proxy.
- Demo data in this pass: pre-seeded `acme` tenant (17 catalog items, 2 policies, chart history), plus fresh tenants created during verification (`acme-ui-check3` was used for the full acceptance-equivalent flow).
- Desktop 1440 × 1000, tablet 768 × 1024, mobile 390 × 844. Full-page screenshots at 1440 px unless noted.

## 3. Route-by-route acceptance matrix

"Verified" means checked in the cloud browser during this redesign pass. "Not re-run" means the surface was visually inspected or covered by existing tests, but its write action was not executed in this pass.

### Studio

| # | Surface / route | What was checked | Themes / widths | Status | Evidence |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Connect your CausalStream workspace** | Exact heading, supporting sentence, primary "Connect workspace", secondary "View API setup guide", state "Not connected", success "Workspace connected"; guide toggle; show/hide key; invalid key error and retry; valid key validates `/v1/overview`, shows success then opens workspace; compact trust note; no fake data before connection; first-focus skip link moves to `#studio-connect-main`; card comes first on mobile | Dark 1440, light 1440, mobile 390 (card top at y=80, hero heading at y=665; body overflow ≤ 0) | Verified | [after-connect](acceptance/redesign/after-studio-connect.png), [light](acceptance/redesign/after-studio-connect-light.png), [mobile](acceptance/redesign/after-studio-connect-mobile.png), [error](acceptance/redesign/after-studio-connect-error.png), [rejected key](acceptance/redesign/after-studio-connection-rejected.png); before in audit |
| 2 | **Overview** (incl. customer diagnostics, drift, guardrails, alerts) | Real `/v1/overview` values; metric strip; "Next best actions" checklist; activity chart with theme tokens; active rankers/policies; guardrails, drift and alerts panels; empty states; light theme; mobile status row and navigation | Dark 1440, light 1440, mobile 390 (overflow pass); 768 overflow pass | Verified (read); chart data from API | [after-overview](acceptance/redesign/after-studio-overview.png), [light](acceptance/redesign/after-studio-overview-light.png), [mobile](acceptance/redesign/after-studio-overview-mobile.png) |
| 3 | **Features & Streams** (catalog, contracts, point-in-time reads, provenance) | Catalog table with real items; contract form and JSON labels; point-in-time guarantees; empty catalog ("Catalog is empty"); admin catalog add reflected 16 → 17 items in prior run and fresh-tenant 16-item seed refreshed to "16 catalog items"; read-only notice | Dark 1440; 390/768 overflow pass | Verified (read + empty state + refresh count in acceptance-equivalent run); catalog add not re-run this pass (previous pass evidence in `UI_ACCEPTANCE_REPORT.md`) | [after-features](acceptance/redesign/after-studio-features-streams.png) |
| 4 | **Rankers & Retrieval** (policies, parameters, policy approvals, offline evidence) | Baseline/candidate policy cards; stage cards; empty evidence state; register candidate form labels; policy version/approval list with written statuses; no clipping; alignment fixed with `items-start` | Dark/light 1440; 390/768 overflow pass | Verified (read); approval mutation not re-run this pass (backend policy tests pass; prior browser run recorded) | [after-rankers](acceptance/redesign/after-studio-rankers-retrieval.png) (light) |
| 5 | **Recommendations** (experience setup, candidate sources, ranker provenance, preview, objective, evaluation) | Empty state: "Catalog is empty", preview disabled, required "Catalog items are required before previewing."; created `UI Acceptance Experience` ("Recommendation experience created."); seeded 16 items + 56 events through API; Refresh shows `16 catalog items`; malformed context rejected inline; real preview 200 with candidate funnel, source contributions, ranking provenance and "not a measured incremental outcome"; real evaluation 200 with NDCG@K against baselines, observed outcomes and "Evaluated"; simulated network failure shows error + Retry, Retry recovers; read-only key shows "Read-only key: experience creation requires admin scope", disabled Create, required evaluation-scope notice and disabled Run evaluation, preview still 200; charts use semantic `Cell` colours and legends | Dark 1440; light tokens checked in CSS; 390/768 overflow pass, tab switching and `h1` on all 6 tabs | Verified (full flow on fresh tenant `acme-ui-check3`) | [after-recommendations](acceptance/redesign/after-studio-recommendations.png) |
| 6 | **Experiments & OPE** (evidence, OPE report, gate criteria, advisory slate OPE) | Two-column layout; Steps 1–2 left, Step 3/result right; "Promotion gate criteria" shown while no OPE report is stored (listing the configured checks) and replaced by the report once one exists; advisory slate OPE separated and labelled advisory; evidence download present; error/empty nodes aligned | Dark 1440; 390/768 overflow pass | Verified (layout, copy, overflow, provenance labels); OPE form submission not re-run this pass (backend OPE/evidence tests pass; prior browser run recorded) | [after-experiments](acceptance/redesign/after-studio-experiments-ope.png) |
| 7 | **Rollout & API Keys** (governance, rollout keys, key scopes, SDK) | Stage header, gate summary and action row; rollout keys rendered as list rows with no clipping; traffic-split copy; key scope labels; SDK configuration; statuses written in words | Dark 1440; 390/768 overflow pass | Verified (read); advance/rollback/reset not re-run this pass (backend rollout tests pass; prior browser run recorded) | [after-rollout](acceptance/redesign/after-studio-rollout-api-keys.png) |

Governance, policy approvals, evidence, lineage and customer diagnostics are capabilities inside these existing tabs, not missing routes. Ops exposes lineage/evidence verification for staff.

### Ops

| # | Surface / route | What was checked | Themes / widths | Status | Evidence |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 8 | **Staff sign-in** | Compact brand, "Enter Ops console", key show/hide, error copy, theme toggle, first-focus skip link to `#ops-connect-main`; no truncated header | Dark 1440; overflow pass 390/768 | Verified | [after-ops-connect](acceptance/redesign/after-ops-connect.png) |
| 9 | **Overview** | 220 px numbered rail, internal badge, command bar, endpoint/staff card (brand no longer truncated); dense operational metrics, tenants, incidents and audit summary from real Ops API; empty panel handling | Dark 1440, light 1440; 768/390 pass | Verified (read) | [after-ops-overview](acceptance/redesign/after-ops-overview.png), [light](acceptance/redesign/after-ops-overview-light.png) |
| 10 | **Tenants & quotas** | Tenant table, pluralized row/key counts, no TanStack/dev copy, quota and resource values, empty/error states | Dark 1440; 768/390 pass | Verified (read) | [after-ops-tenants](acceptance/redesign/after-ops-tenants.png) |
| 11 | **Stream & engine health** | Explicit health labels; empty latency card no longer stretches; chart tokens; queue/worker/ingestion/feature-store panels | Dark 1440; 768/390 pass | Verified (read) | [after-ops-stream-health](acceptance/redesign/after-ops-stream-health.png) |
| 12 | **Kill Switch & Audit** (incidents, audit logs, security events, model/policy oversight, lineage, recovery) | Kill-switch panel with current state; incident summary; audit filter and table (min width scrolls locally); JSON export; evidence verification and OpenLineage export surfaces; "Tenant rollout states" label and Acme tenant text present; widened audit table no longer clipped; each audit row has a keyboard-accessible Details button (`aria-expanded`/`aria-controls`) that reveals the full timestamp, actor, action, tenant, client IP, entry hash, resource and pretty-printed detail | Dark 1440; 768/390 pass | Verified (read, labels, table, filter present; Details row toggled on 53 entries and full 1,024 px-wide detail block shown without page overflow); kill-switch engage/release, evidence verifier and lineage export not re-run this pass (backend tests pass; prior browser run recorded) | [after-ops-incident-audit](acceptance/redesign/after-ops-incident-audit.png) |

## 4. Verification evidence

### 4.1 Builds, types and static checks

Commands were run on the final code (repeated after the last CSS/token and tab edits; see commit log for the corresponding commits):

| Check | Command | Result |
| :--- | :--- | :--- |
| Studio typecheck | `cd frontend && npm run typecheck` | Pass (exit 0) |
| Studio build | `cd frontend && npm run build` | Pass; 638 modules; `index` JS 175.44 kB (gzip 44.43 kB), charts chunk 323.64 kB (gzip 82.92 kB), CSS 37.02 kB (gzip 7.29 kB) |
| Ops typecheck | `cd frontend-ops && npm run typecheck` | Pass (exit 0) |
| Ops build | `cd frontend-ops && npm run build` | Pass; 638 modules; `index` JS 62.89 kB (gzip 17.31 kB), charts chunk 323.56 kB (gzip 82.66 kB), CSS 30.96 kB (gzip 6.17 kB) |
| Acceptance script syntax | `node --check frontend/e2e/acceptance.mjs` | Pass |
| Python tests (historical redesign pass) | `uv run pytest -q --cov=causal_stream --cov-report=term-missing` | **412 passed**, 1 warning, 81.0 s; **89.01%** branch coverage, 85% gate met; release-candidate final pass: **423 passed, 1 skipped, 88.83%** |
| Ruff lint | `uv run ruff check src tests benchmarks` | Pass |
| Ruff format | `uv run ruff format --check src tests benchmarks` | Pass, 57 files formatted |
| Mypy | `uv run mypy src/causal_stream` | Pass, 25 source files |
| Bandit | `uv run bandit -r src/ -ll` | Exit 0 under repository configuration (2 High findings reported in baseline code; no Python files changed in this pass) |
| Lockfile | `uv lock --check` | Pass |
| 21st offline check | `npx -y @21st-dev/cli check <4 files>` | Completed; 65 findings: 2 warnings, 63 info; 0 auto-fixed |

The Bandit output reports `High: 2` with exit code 0; this is the baseline configuration, not introduced by frontend work (no Python files changed).

### 4.2 Cloud-browser Studio acceptance-equivalent flow

Executed in the cloud browser against the final Studio code and the demo stack, on fresh tenant `acme-ui-check3` (empty catalog at start). Steps and observed results:

1. **Invalid API key** → inline "Connection failed" with API detail "Invalid or revoked API key"; workspace did not open.
2. **Valid admin key connect** → validation succeeded, "Workspace connected" appeared, then Overview loaded `h1` and real empty-workspace metrics.
3. **Recommendations empty state** → created experience `UI Acceptance Experience`, saw "Recommendation experience created."; empty state showed "Catalog is empty", preview disabled, and "Catalog items are required before previewing."
4. **Seed via API** (16 items, 56 events) → clicked Refresh → catalog count showed `16 catalog items`.
5. **Malformed context** → rejected inline before any API call.
6. **Preview** → real API 200; funnel and source contributions rendered; explicit "not a measured incremental outcome" disclosure visible.
7. **Evaluation** → real API 200; NDCG@K against baselines, observed business outcomes and "Evaluated" status visible.
8. **Network failure** → blocked the next request; error state with "Could not refresh recommendations" and a Retry button appeared; restoring the network and clicking Retry recovered.
9. **Read-only key** (`cs_live_Q6-…`, tenant `acme-ui-check3`) → "Read-only key: experience creation requires admin scope" shown, Create experience disabled, `/Running an evaluation requires the/i` notice shown, Run evaluation disabled, preview and catalog read returned 200.
10. **Responsive sweep** → 390 px and 768 px on all six Studio tabs: zero page horizontal overflow (measured `scrollWidth − innerWidth = −10`, that is less than the viewport), an `h1` present on each tab.
11. **Accessibility audit (Recommendations)** → `lang="en"`, one `h1`, skip link, `<main id="main">`, labelled navs, zero unlabelled buttons/links, zero unlabelled form fields, zero images without `alt`. On a fresh reload, the first Tab focused `.skip-link` ("Skip to main content"); Enter moved focus to `#main`. Earlier failure to see skip-link first was a focus-history artifact after clicks, not a DOM defect.
12. **Connect screen after post-audit fixes** → skip link present (`a.skip-link[href="#studio-connect-main"]`), first Tab focused `.skip-link`, Enter moved focus to `#studio-connect-main`; DOM audit showed 1 `h1`; at 390 px the connection card occupied y=80–601 and the hero `h1` began at y=665 (card first), with zero page horizontal overflow.
13. **Revoked-key shell after post-audit fix** → replaced the stored Studio key with a revoked value and reloaded; shell showed "API key rejected", "API unavailable" and "Access unavailable", main panel showed "API key rejected / Invalid or revoked API key" with Retry and Reconnect; "Workspace connected" and "Live API data" were absent (`after-studio-connection-rejected.png`). Restoring a valid key restored "Workspace connected".

### 4.3 Cloud-browser Ops checks

On the final Ops code with the demo stack:

- Staff sign-in with cleared session storage: skip link present, first Tab focused `.skip-link` ("Skip to main content"), Enter moved focus to `#ops-connect-main`; placeholder computed colour was `rgb(128, 150, 156)` (full faint ink, no alpha).
- Signed in through the redesigned staff page; Overview, Tenants, Stream Health and Kill Switch & Audit rendered real Ops data; active tab underline and written statuses visible.
- DOM audit on fresh load: `lang="en"`, 1 `h1`, skip link present, `<main id="main">`, both navs labelled "Ops sections", 0 unlabelled controls, 0 unlabelled fields, 0 images without alt. First Tab focused the skip link.
- "Kill Switch & Audit" view showed "Tenant rollout states" and Acme tenant text; clicking the first audit **Details** button expanded the row with `aria-expanded="true"`, `aria-controls` resolving to a row containing Actor and a 1,024 px-wide pretty-printed Detail block (53 Details buttons present); page overflow stayed zero.
- Light theme on final Ops build: `data-theme="light"` persisted on reload, Overview showed "Session verified" with no rejected label and zero overflow; `after-ops-overview-light.png` was recaptured from this run.
- Revoked Ops session: replacing the stored key and reloading removed "Session verified" and "Authenticated staff session" and showed "Staff session not verified" / "Staff session rejected" with the API error in the panel (`after-ops-connection-rejected.png`); restoring the key returned "Session verified".
- Ops mobile header now renders only the symbol and "CausalStream" wordmark (minimal lockup); mobile Overview screenshot captured (`after-ops-overview-mobile.png`). Stream Health with zero latency samples collapses to one full-width column (`grid-template-columns: 1154px`) instead of leaving a blank left column.
- Responsive: 768 and 390 px page overflow negative (≤ viewport). The mobile section tab rail initially cut 6 px of the last tab at 390 px; after reducing mobile tab padding and type size, the last tab ("Kill Switch & Audit") ends at x = 362 within 390 px and the rail scroll width is 380 px, so it fits without clipping.
- Screenshots recaptured after the final copy, column and brand fixes for Overview, Tenants, Stream Health, Incident/Audit and the light Overview.
- **Post-audit fixes (2026-12-24):** `after-ops-overview-light.png` was recaptured from the final Ops build in light mode after an independent audit found the earlier file was a pre-redesign capture. The Studio and Ops shells now derive connection/session labels from a real API check; a revoked Studio key was tested and the shell showed "API key rejected" / "API unavailable" / "Access unavailable" with no green "Workspace connected" or "Live API data" text, and a revoked Ops key showed "Staff session not verified" / "Staff session rejected" with no "Session verified" or "Authenticated staff session" text. Connect screens gained first-focus skip links (`#studio-connect-main`, `#ops-connect-main`); Studio connect was reordered so the card precedes the hero on mobile; input placeholder contrast was raised; Ops audit rows gained the Details drill-down; Stream Health collapses to one column when no latency samples exist; Studio and Ops chrome copy was corrected (hero claim, "entity coverage" removed, mobile Ops header now symbol + wordmark only). Fresh captures: `after-studio-connect*.png`, `after-studio-connection-rejected.png`, `after-ops-overview-light.png`, `after-ops-overview.png`, `after-ops-overview-mobile.png`, `after-ops-stream-health.png`, `after-ops-incident-audit.png` (expanded row), `after-ops-connection-rejected.png`.

### 4.4 Contrast

Computed from the final palette values with the WCAG relative-luminance formula (full table in `DESIGN_SYSTEM.md`). Every tested text token is ≥ 4.5:1 on both `surface` and `sunken` in both themes, including light-theme faint ink (5.44:1 on sunken), accent (4.57:1 on sunken), success (4.59:1), warning (5.45:1), danger (5.53:1), info (5.46:1) and white on accent (5.63:1). Light tokens were darkened after an initial calculation showed faint on sunken at 4.30:1 and accent on sunken at 3.95:1. Input placeholders now use the full faint ink (`.input` `placeholder:text-faint`), which is 6.30:1 dark and 5.44:1 light on the `sunken` input background; the previous 70% alpha placeholder measured 3.61:1 dark and about 2.97:1 light.

### 4.5 21st.dev and Taste Skill

- Skill instructions were inspected before use; no third-party packages were added. Components and layout follow the existing React + Tailwind + Recharts stack with shared primitives.
- `npx -y @21st-dev/cli check` ran on `frontend/src/tabs/OverviewTab.tsx`, `frontend/src/components/ConnectScreen.tsx`, `frontend/src/components/ui.tsx` and `frontend-ops/src/tabs/OpsOverviewTab.tsx`: 65 findings (2 warning `responsive-min-width`, 63 info for arbitrary type sizes and hard-coded chart tooltip colours). Both warnings are minimum widths inside local `overflow-x-auto` table wrappers; page overflow at 390 px is zero. Info findings are intentional: explicit type sizes for dense data UI and CSS-variable/tooltip colour literals in Recharts config. No automatic fixes were applied.
- Live `find`/`get` calls against 21st.dev remain blocked without `TWENTYFIRST_TOKEN`.

## 5. Limitations and unverified items

- **Committed Playwright suite not executed locally.** `npm run test:e2e` requires a Chromium binary and system libraries (`libglib-2.0.so.0`, `ldconfig` shows it absent; no sudo). `node --check` passes, and the connect selectors were updated to "Connect workspace". Cloud-browser scripts covered the same critical flow and more, but they are not the committed runner.
- **Cloud-browser runs are manual scripts**, not CI. They were not saved as a headless test artifact.
- **Ops mutations** (engage/release kill switch, evidence verify, lineage export, audit export, tenant filter/search), **Rankers approval**, **OPE evaluation**, **catalog add** and **rollout advance/rollback/reset** were not re-executed after the redesign; they were inspected visually, their wiring is unchanged, and backend tests cover them. Prior browser evidence is in `docs/UI_ACCEPTANCE_REPORT.md`. The new audit **Details** drill-down was exercised, but the audit filter and export buttons were not clicked in this pass.
- **Shell status scope:** Studio shell status is driven by `/v1/overview`; Ops shell status is driven by `/v1/ops/health`. Tabs still perform their own requests and show their own errors; a tab-level 401 after initial shell verification (for example a key revoked while the page stays open) is handled by that tab's error block, not by a live shell re-check.
- **Accessibility** coverage is DOM/label/landmark checks on the loaded views, keyboard skip-link verification (shells and both connect screens) and computed colour contrast. Early loading/error returns inside some tabs render without an `h1`; chart containers carry `role="img"` and text summaries but were not inspected with a screen reader. No axe-core scan, formal WCAG audit, screen-reader pass or zoom/reflow test at 200% was run.
- **Visual review** covered the routes and themes listed with screenshots; not every empty/error state of every tab was visually captured (for example Ops error states and malformed evidence). Screenshots are Chromium-only; Firefox and Safari were not tested.
- **Light-theme evidence:** Studio connect/overview light screenshots, the Rankers screenshot and `after-ops-overview-light.png` were captured with the final light tokens and post-audit code.
- **21st.dev live search** was unavailable (no token); no external component collection was used.
- No Lighthouse/performance score, bundle-size budget check, or cross-browser check was added. Build output shows the Recharts vendor chunk remains ~324 kB and its size warning is suppressed by chunk splitting already present before this pass.
- Backend and security boundaries were not weakened: no Python, API, permission or data-contract file changed.

## 6. How to reproduce

```bash
# Frontends
cd frontend && npm run typecheck && npm run build && node --check e2e/acceptance.mjs
cd frontend-ops && npm run typecheck && npm run build

# Local dev servers with a demo API (two terminals + API stack)
cd frontend     && VITE_API_PROXY_TARGET=http://127.0.0.1:8100 npm run dev -- --host 0.0.0.0 --port 3001
cd frontend-ops && VITE_OPS_PROXY_TARGET=http://127.0.0.1:8101 npm run dev -- --host 0.0.0.0 --port 3001

# Backend checks (from repo root)
uv lock --check
uv run ruff check src tests benchmarks
uv run ruff format --check src tests benchmarks
uv run mypy src/causal_stream
uv run bandit -r src/ -ll
uv run pytest -q --cov=causal_stream --cov-report=term-missing
```

The committed Playwright suite (`frontend/e2e/acceptance.mjs`, `npm run test:e2e` in `frontend/`) needs a working Playwright Chromium installation; it was not runnable in this VM.

## 7. Artifact index

All captures are under `docs/acceptance/redesign/`:

- **Brand and typography:** `brand-board.png`, `font-comparison.png`.
- **Studio before:** `before-studio-connect.png`, `before-studio-overview.png`, `before-studio-features-streams.png`, `before-studio-rankers-retrieval.png`, `before-studio-recommendations.png`, `before-studio-experiments-ope.png`, `before-studio-rollout-api-keys.png`.
- **Studio after:** `after-studio-connect.png`, `after-studio-connect-light.png`, `after-studio-connect-mobile.png`, `after-studio-connect-error.png`, `after-studio-connection-rejected.png`, `after-studio-overview.png`, `after-studio-overview-light.png`, `after-studio-overview-mobile.png`, `after-studio-features-streams.png`, `after-studio-rankers-retrieval.png`, `after-studio-recommendations.png`, `after-studio-experiments-ope.png`, `after-studio-rollout-api-keys.png`.
- **Ops before:** `before-ops-connect.png`, `before-ops-overview.png`, `before-ops-tenants.png`, `before-ops-stream-health.png`, `before-ops-incident-audit.png`.
- **Ops after:** `after-ops-connect.png`, `after-ops-overview.png`, `after-ops-overview-light.png`, `after-ops-overview-mobile.png`, `after-ops-tenants.png`, `after-ops-stream-health.png`, `after-ops-incident-audit.png`, `after-ops-connection-rejected.png`.

Related documents: [BRAND_GUIDELINES.md](BRAND_GUIDELINES.md), [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md), [FRONTEND_DESIGN_AUDIT.md](FRONTEND_DESIGN_AUDIT.md), [UI_ACCEPTANCE_REPORT.md](UI_ACCEPTANCE_REPORT.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## 8. Command palette and connection resilience pass (2026-12-24)

### What changed

- **Command palette (Studio and Ops):** `Cmd/Ctrl+K` opens a dialog with grouped commands: navigate to any view (with per-view shortcuts `Cmd/Ctrl+1..n`), switch theme, reload the current view (remounts the active tab so its API resources refetch; also retries a rejected connection/session), and disconnect/sign out. Supports type-to-filter over titles, hints, groups and keywords; ArrowUp/ArrowDown/Home/End selection with wrap; Enter to run; Escape or backdrop click to close; focus returns to the previous element; body scroll is locked while open. ARIA combobox/listbox/option roles with `aria-activedescendant`; `Tab` is trapped in the dialog.
- **Visible triggers:** sidebar/rail "Command menu" button with a `⌘K`/`Ctrl K` key hint; mobile header "Commands" button; desktop top-bar "Commands" button.
- **Shortcut safety:** global `Cmd/Ctrl+1..n` view shortcuts are ignored while the palette is open and while focus is in an input, textarea, select or contenteditable element, so typing in forms does not switch views; `Cmd/Ctrl+K` still toggles the palette.
- **Connection and offline banners:** Studio shows a role="alert" banner when `/v1/overview` is rejected or `navigator.onLine` is false, with "Retry connection" and "Disconnect"; Ops shows the same for a rejected staff session or offline state, with "Retry session check" and "Sign out". Online/offline events update the banner live.
- **Styling:** added token-based `.kbd`, `.cmd-trigger`, `.conn-banner`, `.palette-*` rules in both `index.css` files using the existing semantic color tokens; reduced-motion rules apply to the palette animations; mobile hides item hints and caps palette height.
- **No backend or API contract changes.** Existing tabs, forms, navigation and design system are preserved; tabs are wrapped in a keyed container only so "Reload current view" can remount them.

### Verification observed

- `frontend`: `npm run build` (`tsc --noEmit && vite build`) exits 0; `frontend-ops`: `npm run build` exits 0.
- `node --check frontend/e2e/acceptance.mjs` passes (existing Playwright acceptance script syntax; it was not executed in this pass because local Chromium is not installed).
- The command palette and banners were **not visually inspected** in a browser in this pass: local Playwright Chromium is unavailable, and a cloud-browser attempt against the preview hostname failed with a SOCKS connection error (the service proxy rejected the VM loopback address). The existing committed screenshots predate this pass. Keyboard flows, focus handling and banner copy should be checked manually in the Browser panel against a connected workspace and a rejected/offline state before release sign-off.

## 9. Release-candidate acceptance on final code (2026-12-24)

This pass ran after the next changes: security headers on both APIs, Studio freshness/repetition/decay reranking controls, and pre-run final-test reservation in the research toolkit. Evidence is under [`docs/acceptance/release-candidate-20261224/`](acceptance/release-candidate-20261224/).

- **Environment:** cloud Chromium via `preview_playwright` against Vite dev servers on reserved port 3001 and a local shared-state demo stack (customer `127.0.0.1:8100`, Ops `127.0.0.1:8101`). Studio and Ops ran in turn because only port 3001 is proxied.
- **Studio:** all 7 tabs (Overview, Features & Streams, Rankers & Retrieval, Recommendations, Methods & Retrieval, Experiments & OPE, Rollout & API Keys) checked at 1440/768/390 px: one `h1` each, zero unlabeled controls/fields, no horizontal body overflow, no console/page errors. Functional flows: catalog add (item 999, 17 items), new reranking form inline validation (half-life 0 blocked before POST), experience `exp_0e028e024b` created with `diversity_lambda 0.2`, `novelty_weight 0.05`, `freshness_weight 0.1`, `repetition_policy decay`, `repetition_penalty 0.35`, `repetition_decay_half_life_s 1209600`; preview 200 (10 items, `repetition_penalty:0.349` in reasons); evaluation 200 report `rpe_7f412ccc9d39` (NDCG@K 0.7153 vs popularity 0.1865 / cosine 0.4307); read-only key disables rerank controls/Create and shows notices; `rc_candidate` registered and `pv_71c86f529853` approved; Methods & Retrieval shows 49 methods (21 approved, 4 adapters, 8 experimental, 16 external), FAISS available, search and repetition policies; OPE logged 112 rows/28 decisions/0 dropped, run returned report `ope_ea1151810b9c` with `two_model` and gate blocked (ESS 0, expected); read-only key `rc-readonly` created; rollback/reset returned to shadow.
- **Ops:** all 5 tabs (Overview, Tenants & quotas, Stream Health, Kill Switch & Audit, Models & Indices) checked at 1440/768/390 px: one `h1` each, zero unlabeled controls/fields, no overflow, no console/page errors, real `acme` data. Functional flows: tenant kill switch engage (200, reason recorded) and release (200, cleared); audit filter `kill_switch` → "2 of 28 shown", row Details expanded with Actor + Entry hash; audit JSON download 15,818 bytes / 36 entries; OpenLineage download 75,739 bytes / 38 events; malformed evidence rejected client-side and valid signed bundle verified ("Signature and binding valid"); tenant `rc-pilot` created (POST 200, secret shown once), Models & Indices updated `0 / 2`.
- **Screenshots:** `studio-overview-1440.png`, `studio-methods-1440.png`, `studio-recommendations-created-1440.png`, `studio-recommendations-preview-1440.png`, `studio-recommendations-evaluated-1440.png`, `studio-features-1440.png`, `studio-rankers-1440.png`, `studio-rankers-approved-1440.png`, `studio-experiments-1440.png`, `studio-experiments-ope-1440.png`, `studio-rollout-1440.png`, `studio-rollout-keys-1440.png`, `ops-overview-1440.png`, `ops-tenants-1440.png`, `ops-tenants-created-1440.png`, `ops-stream-health-1440.png`, `ops-kill-switch-audit-1440.png`, `ops-incident-audit-1440.png`, `ops-models-indices-1440.png`; exports `ops-audit-export.json`, `ops-lineage-export.json`.
- **Not verified in this pass:** committed `frontend/e2e/acceptance.mjs` still cannot run locally (no Playwright Chromium / `libglib-2.0.so.0`); no axe/WCAG or screen-reader audit; network-error/Retry was verified only in the prior redesign pass; rollout advance remained gate-disabled; first `waitForResponse` on `/v1/ope/logs` timed out once in automation while the server returned 200 and UI completed (not reproduced as a product defect).

## 10. Methods & Retrieval and Models & Indices tabs (2026-12-24)

### What changed

- **Studio (`frontend/src/tabs/MethodsTab.tsx`):** new "Methods & Retrieval" tab (`methods` view, icon `rankers`, added to the App tab list and command palette navigation) with status and family filters, status definition cards, method cards showing family, status, protocol, hardware profile, license, dependencies, evidence, limitations and reproduction status, plus tenant retrieval diagnostics (configured vs not configured, index version/build time/age, item-item and transition edge counts, and a read-only badge list labelled "Supported repetition policies"). The tab does not edit repetition or diversity settings; those are configured through the recommendation-experience API. Data comes from `GET /v1/methods` and `GET /v1/recommendations/retrieval/status`.
- **Ops (`frontend-ops/src/tabs/ModelsTab.tsx`):** new "Models & Indices" tab (`models` view, code `05`, icon `overview`) with registry summary, filterable method table and per-tenant retrieval index health (configured state, version, age, backend, edge counts) from `GET /v1/ops/methods` and `GET /v1/ops/retrieval`.
- **Types:** `MethodSpec`, `MethodsSnapshot`, `RetrievalDiagnostics` (Studio) and `OpsMethodSummary`, `OpsMethodSpec`, `OpsMethodsResponse`, `OpsRetrievalResponse` (Ops).
- **No fabricated metrics:** if a tenant has no retrieval index, the UI states "Not configured"; no latency or utilization values are synthesized. Existing tabs and API contracts are unchanged.

### Verification observed

- `frontend`: `npm run build` (`tsc --noEmit && vite build`) exits 0.
- `frontend-ops`: `npm run build` (`tsc --noEmit && vite build`) exits 0.
- The new tabs were **not visually inspected** in a browser in that pass; they were inspected and accepted on final code in section 10 below. Existing screenshots from the redesign pass predate these tabs.

## 11. Design upgrade pass — AI-slop removal (2026-12-24)

This pass applied [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design) to both apps and finished the remaining design recommendations from the prior redesign. Full details are in [`DESIGN_UPGRADE_AI_SLOP_PASS.md`](DESIGN_UPGRADE_AI_SLOP_PASS.md); evidence is under [`docs/acceptance/design-upgrade-20261224/`](acceptance/design-upgrade-20261224/).

- **What changed:** unified flat "lab instrument / editorial ledger" system in both apps: neutral green-grey dark/light tokens, identical shared CSS, flat cards and connect gates (no radial gradient, no card/lift shadows, no backdrop blur or palette animation), plain `StatusText` with square dots (unused pill badge component/CSS removed, along with unused nav icon paths), hairline `.metric-strip` grids, dense `divide-y` rows instead of nested cards, sentence-case labels and statuses, decorative nav/rail icons removed, Recharts series animations disabled, Studio and Ops mobile headers tightened, zero-traffic rollout bar corrected to 0% width, pluralisation and Ops grammar/case fixes. No backend/API change.
- **Automated tell check:** new `frontend/scripts/design-check.mjs` scans 36 source files / 10,792 lines plus Studio/Ops CSS parity: `ok=true`, 0 findings, 2 allowed loading-spinner exceptions (report: `design_check.json`). Both `npm run build` (`tsc --noEmit && vite build`) exit 0: Studio CSS 39.85 kB, index JS 195.73 kB, charts 323.64 kB; Ops CSS 35.30 kB, index JS 78.34 kB, charts 323.56 kB.
- **Cloud-browser verification (Chromium via `preview_playwright`, Vite on 3001, demo stack on 8100/8101):**
  - Studio connect light/dark 1440, light 768 and 390: one 34 px left-aligned `h1`, flat form, guide toggle, first-Tab skip link, mobile form before intro, no overflow. Ops connect light/dark 1440 and light 390: same gate contract, brand not truncated at 390.
  - Studio connected, loaded views of all 7 tabs at 1440 light and dark and at 390 light: one `h1`, zero unlabeled controls/fields, zero badges, zero uppercase leaf labels, card shadows `none`, no body overflow. Ops connected, loaded views of all 5 tabs at 1440 light and dark and 390 light: same audits pass, zero nav icons, Tenants 390 scroll width equals viewport. Early loading states can briefly show a spinner without an `h1` (known limitation).
  - Studio flows: seeded catalog/events; created experience with `decay` repetition policy (penalty/half-life enabled only for `decay`); card summary and preview (10 items) verified; evaluation rendered 3 Recharts surfaces with no animation attributes; aborted overview request showed "Could not refresh recommendations" and Retry recovered; Ctrl+K palette keyboard navigation to Rankers and Escape close; candidate `design_candidate` registered (Pending).
  - Ops flows: palette to Tenants; New tenant form open/close; Models search "two-tower" → "1 shown"; audit filter "acme" narrowed rows; Details expanded; CSV and OpenLineage downloads completed; no unexpected console errors.
  - Visual review: Studio connect light/dark/mobile, all 7 Studio tabs light at 1440 and 390 (plus seeded, evaluation and dark captures), Ops connect light/390, Ops Overview light/390/dark, Incident light/390/dark, Stream Health and Models light. Ops Tenants, Stream Health and Models dark states were DOM-audited but only light screenshots were viewed.
- **Contrast:** recomputed from new tokens; all text/status/accent pairs ≥4.5:1 on canvas/surface/elevated/sunken in both themes (worst dark 5.50:1, light 4.72:1; on-accent 10.29:1 dark / 5.63:1 light).
- **Audit follow-up:** the independent audit was followed by a truth-and-trim pass: recaptured the stale Ops connect/Overview light captures and seeded Studio Overview light/dark captures from final code, fixed the 0% rollout bar (`width: 0%`), removed unused `Brand.tsx` icon paths, the unused pill `Badge`/`Dot` primitives and `.badge` CSS, removed the dead `bare` branch in `RankersTab.tsx`, narrowed the checker documentation to the implemented rules, corrected design-doc measurements (connect display sizes, 24 px metric value, Ops `Internal` placement), and qualified loaded-view `h1` claims. Studio seeded 0% bar, lighter builds and design-check were re-verified after these fixes; mandatory Python checks were unchanged.
- **Not verified in this pass:** committed `frontend/e2e/acceptance.mjs` extended for connect gates, palette and all Ops tabs and `node --check` passes, but local Playwright execution is still blocked by missing Chromium / `libglib-2.0.so.0`; connected tabs at 768 px were not re-audited in the cloud browser; no axe/WCAG, screen-reader, Firefox/Safari or 200% zoom test. Rollout advance remained gate-disabled as expected. Transient tab loading panels can render without an `h1` (known limitation). The canonical-eval ledger gap (M5) remains open because changing `benchmarks/run_canonical_eval.py` breaks the frozen manifest digest protocol.

## 12. Final completion pass — local browser and axe acceptance (2026-12-25)

- **Design:** frozen design preserved; `design-check.mjs` `ok=true`, 0 findings (36 files, 2 allowed spinner exceptions). Only targeted functional/accessibility corrections were applied.
- **Committed e2e:** `frontend/e2e/acceptance.mjs` now runs locally and passes on a fresh demo stack, 17/17 results (including Studio ingestion/dead-letter/history, reader-scope disabled controls, Ops ingestion triage/replay). The connected-workspace first-Tab check reloads the same tab (sessionStorage preserves the connection), asserts the skip link is first in tab order, then restores the active tab by accessible label. Log: `docs/acceptance/final-completion-20261225/e2e_acceptance.log`.
- **Axe/keyboard/responsive:** new `frontend/e2e/accessibility.mjs` ran 114 axe-core 4.14.1 scans across Studio/Ops connect gates, all 12 tabs, open command palette, light/dark, 1440/768/390 and 640×512 reflow (200%-zoom equivalent): **0 violations of any impact (gate fails on any axe violation), 0 failed keyboard/dialog/form/reduced-motion checks, 0 overflow failures, 0 page errors**. 42 screenshots saved in `docs/acceptance/final-completion-20261225/screens/`; report/summary in the same folder. Two new light 1440 screenshots (Studio Features & Streams, Ops Stream Health) were visually reviewed; the other 40 were not manually reviewed.
- **Fixes:** loading/error states now render `PageHeader` (`h1`); palette accessible names include visible labels and shortcut text; scrollable lists/tables/code regions are focusable labeled regions; rollout active-step tint contrast failure removed (inset ring); Ops desktop top bar is a `<header>` landmark.
- **Caveats:** axe returned incomplete `color-contrast` on 77 runs / 12,635 nodes (scroll-clipped method/audit rows and SVG chart ticks), not violations; manual contrast review remains advisable. Chromium-only; no native screen-reader, Firefox/WebKit or literal browser zoom test; **no WCAG certification claimed**.
