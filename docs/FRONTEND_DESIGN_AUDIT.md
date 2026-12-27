# Frontend Design Audit

Date: 2026-12-24 · Baseline commit: `72c63de` · Branch: `v1.0-rc1-source`

This audit covers every screen in both frontends before the redesign, the changes made, and the evidence used. A separate route-by-route verification matrix is in [FRONTEND_ACCEPTANCE_REPORT.md](FRONTEND_ACCEPTANCE_REPORT.md). No backend contract, route, permission or API shape was changed.

> **Later design upgrade pass (2026-12-24):** after this audit the UI received the AI-slop removal pass (flat lab-instrument family, neutral green-grey tokens, no gradients/shadows/blur/chart animation, dense rows, sentence-case labels, decorative nav icons removed). That pass and its browser evidence supersede the visual details below where they differ: see [`DESIGN_UPGRADE_AI_SLOP_PASS.md`](DESIGN_UPGRADE_AI_SLOP_PASS.md) and `FRONTEND_ACCEPTANCE_REPORT.md` §11. This document remains the historical baseline audit.

## 1. Scope and method

Inspected:

- **Studio** (`frontend/`): connect/onboarding screen, shell and navigation, Overview, Features & Streams, Rankers & Retrieval, Recommendations, Experiments & OPE, Rollout & API Keys, and all shared UI primitives.
- **Ops** (`frontend-ops/`): staff sign-in, shell and navigation, Overview, Tenants & quotas, Stream & engine health, Kill switch & audit (including incidents, audit export, evidence verification and lineage export), and shared UI primitives.
- Every user-visible string in both apps, including error, empty, loading, permission and confirmation states.
- Brand assets, favicon, icons, fonts, colour tokens and Tailwind configuration.

Method:

1. Captured baseline screenshots of the main routes in the running apps (`docs/acceptance/redesign/before-*.png`).
2. Read every tab and shared component and recorded visual, copy and interaction defects.
3. Inspected the installed 21st.dev and Taste Skill instructions. 21st live search requires `TWENTYFIRST_TOKEN`, which is absent; offline `npx -y @21st-dev/cli check` was used after implementation. Taste Skill principles (restraint, hierarchy, no generic AI patterns, typographic discipline) were applied manually. No external component package or network script was imported.
4. Rendered Geist Sans + Geist Mono against Inter + IBM Plex Mono in the real connect layout and chose Geist (`docs/acceptance/redesign/font-comparison.png`).
5. Rebuilt the design system and shells, then each tab, checking with real API data in dark and light themes at 1440, 768 and 390 px.
6. Ran interaction, permission, error-recovery and accessibility checks in a cloud Chromium session, and ran typecheck, build, backend and static checks.

The committed Playwright script (`frontend/e2e/acceptance.mjs`) could not run in this VM because no Playwright Chromium binary is installed and system `libglib-2.0` is absent; equivalent flows were run through the cloud browser. This limitation is repeated in the acceptance report.

## 2. Cross-cutting findings

| Area | Baseline problem | Change |
| :--- | :--- | :--- |
| Brand mark | Generic circular "C" glyph with a teal arrow; no distinct symbol, tile or app icon set | Original three-channel-to-outcome-node symbol; horizontal, compact, standalone, tile and dark/light variants; favicon, ICO, 32/192/512 PNG, Apple touch icon; inline `BrandSymbol`/`BrandLockup` used in both apps |
| Colour and tokens | Ad-hoc Tailwind palette (`zinc`, `emerald`, `amber`, `red`, `sky`) and raw white overlays; no theme support | Semantic CSS-variable tokens mapped into Tailwind; dark charcoal-navy and warm light themes; persisted toggle with pre-paint boot script |
| Typography | Default system sans mixed with system monospace; uneven heading weights and arbitrary sizes | Self-hosted Geist Sans + Geist Mono (SIL OFL 1.1), documented scale, tabular figures for data, consistent tracking |
| Visual language | Flat near-black panels with saturated emerald pills, inconsistent borders/radii, many explanatory paragraphs | Restrained teal accent, 1 px bordered surfaces, consistent radii/shadows, tighter hierarchy; cards only around real objects/tasks |
| Navigation | One flat tab bar; mobile tabs overflowed; no landmark structure, no active-state semantics | Studio 252 px grouped sidebar with workspace/status card; Ops 220 px numbered rail with internal badge and command bar; mobile headers with status row and scrollable rail; labelled `<nav>`, `aria-current` |
| Accessibility | No skip link, missing labels on some controls, charts low-contrast, no theme support, no reduced-motion handling | Skip link, single `h1`, labelled nav/regions, labels and descriptions on inputs, `aria-current`, `aria-live` loading, `role="alert"` errors, focus rings, higher-contrast tokens, reduced-motion rule |
| Copy | Implementation notes, developer labels, defensive paragraphs and generic claims mixed with customer text | Full copy pass in every tab (section 4); truthful limits kept in compact notes |

## 3. Route-by-route findings and redesign

### Studio

| Route / area | Baseline issues found | Implemented redesign |
| :--- | :--- | :--- |
| **Connect / onboarding** | Long bold implementation disclaimer ("Studio shows only data returned by your CausalStream API. Nothing is pre-filled or simulated.") was the visual centre; form lacked complete guide, show/hide key, progress and success hierarchy; trust message looked unfinished | Two-column layout with brand lockup, exact required copy ("Connect your CausalStream workspace", supporting sentence, "Connect workspace", "View API setup guide", state "Not connected", success "Workspace connected"), compact trust note, collapsible setup guide with endpoints and cURL, show/hide key, inline validation, loading, failure with API detail, retry, and 500 ms success state before the workspace opens. First-focus skip link targets the connect main region. On screens below `lg` the connection card appears before the hero copy so the primary task is visible first. Hero copy avoids overstating causality ("Make every ranking decision reviewable before it reaches traffic."). Verified in dark, light, mobile, error and rejected-session states. |
| **Shell / Overview** | Metric cards, checklist, chart and diagnostic tables competed in one long stack; chart labels low contrast; duplicate panels; no clear next step; static green "connected" chrome could outlive a rejected key | Shell connection status is now derived from the `/v1/overview` check (verifying / verified / rejected), so the sidebar card, mobile status row and top bar never claim a healthy connection after a 401 or network failure. Metric strip first, then a task card ("Next best actions"), activity chart and active rankers/policies on the left; guardrails, drift and alerts in a narrower right column; explicit empty states; mono IDs shortened only for display with full values available; all values from `/v1/overview` |
| **Features & Streams** | Verbose contract section; default browser inputs; catalog table dense but headers weak; event/log tables visually heavy; no clear separation between catalog, contract binding, ingestion and reads | Catalog card with item count and compact disclosure form; two-column contract and point-in-time guarantees below; contract form with labelled JSON examples; tightened streaming and point-in-time read sections; honest note that only webhook ingestion is configured (no Kafka consumer claim) |
| **Rankers & Retrieval** | Long stage explanation text, policy parameters in dense inline rows, eval evidence and policy registry visually entangled; raw scrollbar-heavy blocks | Three stage cards (two-tower retrieval, causal reranker, rerank + PBM guard) with concise scope; baseline/candidate policy cards with metric tiles and short badges; offline evidence card with honest "No ranking evaluation stored yet" state; separate register/update form and version/approval list; policy IDs and digests truncated with copy affordance; approval status written in words |
| **Recommendations** | Six-step workflow collapsed into one dense screen with weak step hierarchy; chart axes and bars used low-contrast colours and charts had no text alternative; dev-style notices; result tables and panels competed; no clear candidate-source/ranking-model provenance grouping | Ordered workflow rail (1 setup, 2 catalog/events, 3 context, 4 preview, 5 evaluate, 6 compare); experience header with stage and status badges; grouped preview result with funnel, candidate-source contributions, ranking-model provenance and explicit non-incremental disclosure; horizontal bar charts with semantic `Cell` colours, legends and `role="img"` text summaries; evaluation result card with NDCG@K baselines, observed outcomes, policy comparison and promotion-boundary note; empty states tuned for first run; read-only notice preserved |
| **Experiments & OPE** | Multi-column form and result cards broke on smaller desktop; registry/promotion panels far from the gate; advisory slate OPE mixed with gating OPE; placeholder examples verbose | Left column Steps 1–2 (context inputs and bundle); right column Step 3/result, history and a "Promotion gate criteria" card shown while no OPE report is stored (listing the configured checks); once a report exists the report panel replaces the empty card; advisory slate-level OPE stacked separately with clear "advisory only, never opens the gate" wording; shortened placeholder text; evidence download actions grouped with the report |
| **Rollout & API Keys** | Rollout key/status table clipped names on narrow widths; stage controls crowded; API key scopes and SDK notes hard to scan; read-only behavior implied only by disabled buttons | Stage header with state words and gate summary; action row (advance, rollback/reset with confirmation, refresh); rollout keys rendered as responsive list rows rather than a clipped table; traffic split explained in plain text; clearly separated API key table and SDK configuration; read-only keys see explicit notice and disabled controls |
| **Governance, policy approvals, evidence, lineage, customer diagnostics** | Present but scattered and visually inconsistent; approval/evidence/lineage actions buried in mixed panels | Kept within their authoritative surfaces instead of inventing parallel routes: policy versions and approvals in Rankers; evidence download and verified OPE bundle in Experiments; drift/guardrails/alerts diagnostics in Overview and Rollout; lineage and evidence verification in Ops Kill Switch & Audit. All labels, empty states and disclosures were rewritten and aligned to the design system |

### Ops

| Route / area | Baseline issues found | Implemented redesign |
| :--- | :--- | :--- |
| **Staff sign-in** | Header logo was clipped by the narrow shell; form looked like the customer connect screen; no theme control | Dedicated staff access page: compact brand, "Enter Ops console", show/hide key, error and loading states, theme toggle, internal-use note, first-focus skip link to `#ops-connect-main`; distinct from Studio |
| **Shell / Overview** | Visually almost identical to Studio; sidebar brand truncated; navigation labels long and unnumbered; flat operational summary with large cards; static "Session verified" text without a health check | Separate console shell: 220 px rail with numbered mono sections, internal badge, compact command bar, endpoint and staff card; session status now derives from `/v1/ops/health` (verifying / verified / rejected) and never shows green after a rejected key; the mobile header uses the minimal symbol + wordmark lockup. Overview is a dense operational board: platform status, queue/worker/rollout figures, active tenants, incidents, audit and quick jumps, with empty cards collapsed (`items-start`) |
| **Tenants & quotas** | TanStack table headers and helper text referenced implementation details; singular/plural counts wrong ("1 rows", "1 keys"); wide table scrolled with no compact context | Dense tenant table with pluralized row/key counts; storage/queue/quota values tabular; no library/implementation copy; empty and error states aligned with shared components; tenant data remains scoped by the server key |
| **Stream & engine health** | Empty latency card stretched to match tall neighbours, creating a giant blank panel; chart ticks low contrast; health status relied on colour | `items-start` grid so the empty latency card collapses to its honest message, and the layout falls back to one full-width column when no latency samples exist; theme-aware chart tokens; text-labelled health, queue, ingestion and feature-store status; compact diagnostic tiles |
| **Kill Switch & Audit** | Long form labels and nested cards; audit table cramped and clipped actions; evidence/lineage actions visually hidden; copy inconsistent | Kill-switch control with explicit current state and an audited reason field — submitting the form calls the API directly and records an audit entry; there is no separate confirmation dialog; incident/audit summary; audit filter + readable table with wider minimum width inside a scroll container and an Inspect column: each row has a Details button (`aria-expanded`/`aria-controls`) that expands full actor, action, tenant, timestamp, resource, client IP, hash and pretty-printed detail; JSON audit export; evidence verification with clear valid/invalid results; OpenLineage export; "Tenant rollout states" table kept under its exact label |

## 4. Copy audit

Every visible string was reviewed. Representative changes:

| Where | Removed / rewritten | New copy and reason |
| :--- | :--- | :--- |
| Connect panel | "Studio shows only data returned by your CausalStream API. Nothing is pre-filled or simulated." as the highlighted centrepiece; implementation framing | Heading "Connect your CausalStream workspace"; supporting "Connect your API to start exploring your features, recommendations and experiments."; compact note "This workspace reads live API data only. Nothing is shown until a workspace is connected." States: "Not connected", "Workspace connected". Exact required copy; trust kept, unfinished highlight removed |
| Connect error | Raw exception text alone | "Connection failed" + API detail (for example "Invalid or revoked API key"), plus retry guidance; 401 framed as rejected key |
| Studio Overview | Long descriptions of what dashboards show; duplicate metric explanation | Short labels, task-oriented checklist, honest empty states; "Next best actions" and "Refresh" preserved for tests |
| Recommendations | Developer phrasing around candidate generation and OPE; duplicated instructions | Ordered steps with one-line purpose; disclosure "Estimates are observational, not a measured incremental outcome"; clear "Evaluated" status; read-only message preserved exactly |
| Experiments / OPE | Verbose placeholders and repeated explanations of gate parameters | Shorter placeholders with realistic shapes; conditional gate card; slate OPE marked advisory only; preserved truthful spillover and fail-closed disclosures |
| Rollout & keys | Implementation wording about traffic splits and key storage; raw labels | Plain stage/traffic sentences; "Admin access" and "Read-only key: experience creation requires admin scope"; scope names kept exact |
| Features & Streams | Paragraphs describing internal ingestion behaviour without stating what is deployed | Short contract/read guarantees; explicit statement that only webhook ingestion is configured in this deployment; no Kafka claim |
| Rankers | Descriptive essay per stage; long caveats | Stage title + 1–2 lines + scope chips; approval and policy status in words; "No ranking evaluation stored yet" |
| Ops Tenants | Library names (`TanStack`), "1 rows / 1 keys" | Correct pluralization and operational wording only; no frontend library names exposed |
| Ops Stream Health | Empty latency card with placeholder-like space | Honest empty message when no samples exist; no invented latency numbers |
| Ops Kill Switch & Audit | Mixed internal phrasing and long unwieldy labels | "Kill switch & audit" title; short form labels; explicit "engage/release" state; audit and evidence copy aligned with Studio |

Truthful disclosures were preserved, not removed: non-incremental nature of OPE/observational estimates, spillover and support caveats, read-only scope limits, webhook-only ingestion, approval/gate requirements, internal-only Ops access, and error details returned by the API.

## 5. Before / after comparison

Most images are full-page captures in `docs/acceptance/redesign/`; `after-studio-overview-mobile.png` and `after-ops-overview-mobile.png` are viewport captures at 390 px. "Before" images were captured from commit `72c63de` with the same demo data; "after" images were captured from the redesigned apps using real API data.

| Surface | Before | After |
| :--- | :--- | :--- |
| Studio connect | [before-studio-connect.png](acceptance/redesign/before-studio-connect.png) | [after-studio-connect.png](acceptance/redesign/after-studio-connect.png) · [light](acceptance/redesign/after-studio-connect-light.png) · [mobile](acceptance/redesign/after-studio-connect-mobile.png) · [error](acceptance/redesign/after-studio-connect-error.png) · [rejected key](acceptance/redesign/after-studio-connection-rejected.png) |
| Studio Overview | [before-studio-overview.png](acceptance/redesign/before-studio-overview.png) | [after-studio-overview.png](acceptance/redesign/after-studio-overview.png) · [light](acceptance/redesign/after-studio-overview-light.png) · [mobile](acceptance/redesign/after-studio-overview-mobile.png) |
| Features & Streams | [before-studio-features-streams.png](acceptance/redesign/before-studio-features-streams.png) | [after-studio-features-streams.png](acceptance/redesign/after-studio-features-streams.png) |
| Rankers & Retrieval | [before-studio-rankers-retrieval.png](acceptance/redesign/before-studio-rankers-retrieval.png) | [after-studio-rankers-retrieval.png](acceptance/redesign/after-studio-rankers-retrieval.png) (light capture, current tokens) |
| Recommendations | [before-studio-recommendations.png](acceptance/redesign/before-studio-recommendations.png) | [after-studio-recommendations.png](acceptance/redesign/after-studio-recommendations.png) |
| Experiments & OPE | [before-studio-experiments-ope.png](acceptance/redesign/before-studio-experiments-ope.png) | [after-studio-experiments-ope.png](acceptance/redesign/after-studio-experiments-ope.png) |
| Rollout & API Keys | [before-studio-rollout-api-keys.png](acceptance/redesign/before-studio-rollout-api-keys.png) | [after-studio-rollout-api-keys.png](acceptance/redesign/after-studio-rollout-api-keys.png) |
| Ops sign-in | [before-ops-connect.png](acceptance/redesign/before-ops-connect.png) | [after-ops-connect.png](acceptance/redesign/after-ops-connect.png) |
| Ops Overview | [before-ops-overview.png](acceptance/redesign/before-ops-overview.png) | [after-ops-overview.png](acceptance/redesign/after-ops-overview.png) · [light](acceptance/redesign/after-ops-overview-light.png) · [mobile](acceptance/redesign/after-ops-overview-mobile.png) · [rejected session](acceptance/redesign/after-ops-connection-rejected.png) |
| Ops Tenants & quotas | [before-ops-tenants.png](acceptance/redesign/before-ops-tenants.png) | [after-ops-tenants.png](acceptance/redesign/after-ops-tenants.png) |
| Ops Stream & engine health | [before-ops-stream-health.png](acceptance/redesign/before-ops-stream-health.png) | [after-ops-stream-health.png](acceptance/redesign/after-ops-stream-health.png) |
| Ops Kill Switch & Audit | [before-ops-incident-audit.png](acceptance/redesign/before-ops-incident-audit.png) | [after-ops-incident-audit.png](acceptance/redesign/after-ops-incident-audit.png) |
| Brand | Old text/icon mark only | [brand-board.png](acceptance/redesign/brand-board.png) |
| Font study | System stack | [font-comparison.png](acceptance/redesign/font-comparison.png) |

Note: `after-studio-rankers-retrieval.png` was recaptured after the final light token update and layout fix, so that single image shows the light theme; the other Studio "after" captures are dark unless stated. `after-ops-overview-light.png` was recaptured from the final Ops build in light mode after the audit. Before screenshots for Studio were captured at the available viewport of the earlier baseline and may be narrower than the 1440 px after captures; this does not affect the findings, which are also based on source inspection.

## 6. Remaining limits of this audit

- No external 21st.dev component was fetched because live search needs a token; offline `21st check` reported 65 findings across the four checked files (63 info, 2 warnings). The two warnings are `min-w-*` on tables inside `overflow-x-auto` wrappers, which do not cause page overflow (verified at 390 px). The info findings are arbitrary type sizes and hard-coded chart/tooltip colour values inside chart config, both intentional.
- No screen-reader session, automated axe/WCAG scan or formal contrast tool was run. Contrast values in the design-system document are computed from the palette with the WCAG relative-luminance formula; DOM label/landmark checks and keyboard skip-link checks were executed on shells, both connect screens and loaded tab views. An independent audit found placeholder text at 70% alpha failed contrast (3.61:1 dark, ~2.97:1 light); `.input` now uses full faint ink (6.30:1 / 5.44:1). Early tab loading/error returns may render without an `h1`.
- Local Playwright execution is blocked by the environment; cloud-browser checks are manual scripts against the running apps.
- Ops valid signed-bundle verification, kill-switch actions, audit filter/export and lineage export in the browser were not re-run in this pass; the surface was verified for layout, labels, error/empty copy, read-only audit table with Details drill-down, and backend tests pass.
- The apps remain local single-host demos; production readiness is not claimed.
