# CausalStream Design Upgrade — AI-Slop Removal Pass (2026-12-24)

Source guidance: [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design). Scope: CausalStream Studio (`frontend/`) and CausalStream Ops (`frontend-ops/`). No backend, API contract or permission change was made.

This pass removed generic "AI-generated website" habits from the existing redesigned product and tightened the visual language around one deliberate family: a **lab instrument / editorial ledger**. The product is a dense data tool, so the design now uses a quiet frame, flat surfaces, hairline rules, tabular data, plain sentence-case labels and minimal motion. It does not copy marketing-page patterns.

## 1. Article tells: what changed

| Tell from the article | Before in Studio/Ops | After in this pass |
| :--- | :--- | :--- |
| Icon-card grids and repeated cards for every item | Overview and Ops panels wrapped metrics and rows in separate cards, some with helper icon tiles | Metrics use one hairline-grid `.metric-strip` surface; lists use dense `divide-y` rows; cards remain only for distinct objects or tasks |
| One generic icon library everywhere | Custom SVG icons still appeared in sidebar/rail navigation, connect feature lists, mobile headers and helper boxes | Decorative icons removed; icons remain only on functional controls with accessible names (theme, password visibility, close, copy, download, spinner) |
| Default palette (purple/blue gradients, pure black, stark white) | Dark charcoal-navy and warm cream palettes; a faint radial accent wash sat behind the Studio connect screen | Both apps share neutral green-grey tokens: dark `#0A0F12` canvas / `#0F161A` surface, light `#F1F3F0` canvas / `#FBFCFA` surface, teal accent `#63D8CC` dark / `#06746D` light; the radial gradient is removed |
| Default font stack (Inter or no font choice) | Already self-hosted Geist Sans + Geist Mono | Kept; both faces remain self-hosted (SIL OFL 1.1) and are part of the intentional product identity |
| Accent word in the headline | Connect and page headings used accent-coloured words or decorative emphasis | Headings use strong ink; accent is reserved for primary actions, active navigation, focus and one data series |
| Centered hero and pill badge above the headline | Connect screens used a soft hero treatment; some statuses were rounded pills with dots | Connect is a flat two-column workspace gate with a left-aligned `h1`, a single bordered form panel and no eyebrow; status labels are plain sentence-case text with a 6 px square dot, and the unused pill badge component and CSS were removed |
| Scroll fade-up and entrance animations | Panels and chart series could animate in | Recharts series animations are disabled (`isAnimationActive={false}`); no entrance, hover-lift, count-up, typing or glow effects; smooth scrolling removed |
| Tiny uppercase wide-tracked eyebrow labels | Section, table and nav labels used uppercase mono tracking in places | Labels are sentence-case sans (mono reserved for identifiers, keys, digests and figures); Ops "Internal" and nav group labels follow the same rule |
| "AI" iconography and sparkle marks | No sparkle icons were present; a few decorative markers/dots remained | Palette marker, command-trigger dot and nav marker dots removed; status dots are 6 px squares and never the only signal |
| Decorative shadows, blur and glows | `.card` used a top-light shadow; connect cards had `shadow-lift`; palette used backdrop blur/animation | `.card` is flat `border border-line bg-surface`; Tailwind exposes only an `overlay` shadow token for the command palette; palette backdrop blur and animations removed |

## 2. Intentional signs kept

- **Geist Sans + Geist Mono:** distinctive, self-hosted, good at dense 10–13 px table and figure sizes.
- **Teal accent:** restrained function-only use.
- **Custom symbol:** the original three-channel CausalStream mark stays in both apps and favicons.
- **Functional icons only:** the theme toggle uses the only shared `Icon` glyphs (sun and moon); other controls use text labels. The automated check allows only the two loading spinner rings as rounded-full exceptions.
- **Light/dark toggle:** user-controlled, persisted under `causalstream.theme`.
- **Recharts:** charts stay because they show real API series, not decoration; they render without entry animation.

## 3. Tokens, layout and components

Shared CSS in `frontend/src/index.css` and `frontend-ops/src/index.css` is byte-identical; `design-check.mjs` fails on drift.

| Token | Dark | Light |
| :--- | :--- | :--- |
| Canvas | `#0A0F12` | `#F1F3F0` |
| Surface | `#0F161A` | `#FBFCFA` |
| Elevated | `#151F24` | `#FFFFFF` |
| Sunken | `#070B0E` | `#E8ECE8` |
| Line / line strong | `#233037` / `#384B53` | `#D0D6D0` / `#AAB5AD` |
| Strong / body / muted / faint ink | `#F2F7F6` / `#D5E0E1` / `#9EB0B4` / `#84979C` | `#0E1F26` / `#1F333B` / `#4F6269` / `#4C5F65` |
| Accent / hover / soft / on-accent | `#63D8CC` / `#80E5DB` / `#0F2E30` / `#041C1C` | `#06746D` / `#056660` / `#DDF1ED` / `#FFFFFF` |
| Success / warning / danger / info | `#6BD4B1` / `#E8B45A` / `#F07D79` / `#76B7E5` | `#157556` / `#805204` / `#A6302C` / `#21608D` |
| Sidebar | `#080D10` | `#F6F8F5` |

- **Contrast:** recomputed from the rendered palette; every text, status and accent token pair is at least 4.5:1 on canvas, surface, elevated and sunken in both themes. Worst cases: dark faint ink `5.50:1`, light accent `4.72:1`; on-accent on accent is `10.29:1` dark and `5.63:1` light.
- **Radius and elevation:** cards `10 px`; buttons and inputs `6 px`; badges `4 px`; no card shadow, no lift shadow, no blur; overlay shadow only for the command palette.
- **Metric strip:** `.metric-strip` is one bordered grid with 1 px `bg-line` gaps and `.metric-cell` children; the `Stat` component accepts `bare` for use inside it.
- **Dense rows:** `.th`/`.td` and list dividers replace nested cards; counts and method names are plain text or mono terms, not chip clouds.
- **Status text:** `StatusText` renders sentence-case status in semantic colour with a 6 px square dot alongside tables and rows. The old pill `Badge` primitive and `.badge` class had no call sites and were removed.
- **Empty, notice and error states:** flat left-rule notices and empty states; no dashed callout boxes with oversized padding.
- **Navigation:** no decorative nav icons; Studio sidebar has a 2 px inset accent line on the active item; Ops rail uses numbered sections; group labels are sentence case.
- **Connect gates:** `ConnectScreen.tsx` and `OpsConnect.tsx` are two-column gates (intro left, form right) that collapse to form-first on mobile; required copy, skip links, setup-guide toggle, heading and ARIA contracts are preserved.
- **Copy:** sentence case for statuses, badges and method labels; pluralisation fixed ("1 policy", "1 tenant"); Ops brand shows "CausalStream | Ops" and "Internal" in sentence case.

## 4. Automated tell check

Script: `frontend/scripts/design-check.mjs` (no dependencies). Run from the repository root:

```bash
node frontend/scripts/design-check.mjs
```

It scans `.tsx`/`.ts` source and both `tailwind.config.js` files, then checks `index.css` separately. The implemented rules are:

- **TS/TSX/Tailwind:** `no-marketing-gradient` (gradient utilities or gradient text), `no-glass-blur` (backdrop blur and blur utilities), `no-lift-or-glow-shadows` (`shadow-card`/`shadow-lift`/ordinary shadows, hover shadows, hover translate/scale), `no-generic-icon-cards` (imports of Lucide, Heroicons, react-icons or Font Awesome), `no-default-font-stack` (Inter or CDN font imports), `no-decorative-uppercase` (`uppercase` or wide tracking utilities), `no-scroll-or-loop-motion` (bounce/pulse/ping, `scroll-smooth`, `transition-all`, 700/1000 ms durations), `no-chart-entry-animation` (every Recharts `Area`/`Bar`/`Line`/`Pie`/`Scatter` tag must include `isAnimationActive={false}`) and `no-pill-badges` (`rounded-full`, except the two loading spinner lines).
- **CSS:** `css-no-gradients`, `css-no-blur`, `css-no-smooth-scroll`, `css-no-keyframes` and `css-no-lift-shadow`; `css-parity` requires Studio and Ops `index.css` to be byte-identical.

The checker does not inspect every semantic pattern (for example accent words in headings, count-up/typing hooks, decorative SVG paths or palette markers); those removals were verified by code review and the cloud-browser DOM audits below.

Latest result (saved at [`docs/acceptance/design-upgrade-20261224/design_check.json`](acceptance/design-upgrade-20261224/design_check.json)): `ok: true`, **0 findings**, 2 allowed loading-spinner exceptions, 36 files / 10,792 lines scanned, Studio/Ops CSS identical.

## 5. Verification observed

- **Builds:** `frontend` and `frontend-ops` `npm run build` (`tsc --noEmit && vite build`) both exit 0 on the final files (see `FRONTEND_ACCEPTANCE_REPORT.md` section 11 for final output sizes).
- **Browser script syntax:** `node --check frontend/e2e/acceptance.mjs` exits 0. The script now covers both connect gates, setup-guide toggle, Studio command palette keyboard navigation, all Ops tabs and Ops palette navigation.
- **Cloud browser (Chromium via `preview_playwright` against Vite port 3001 and the local demo stack on 8100/8101):**
  - **Studio connect:** light/dark at 1440, light at 768 and 390. One left-aligned `h1` at 34 px, form panel shadow `none` with radius `0` on the outer box, setup guide expands/collapses, skip link receives first Tab focus, mobile shows the form before the intro, no horizontal overflow.
  - **Studio connected (admin key `cs_demo_acme_key_12345678`, 7 tabs: Overview, Features & Streams, Rankers & Retrieval, Recommendations, Methods & Retrieval, Experiments & OPE, Rollout & API Keys):** all 7 tabs at 1440 light and dark, and at 390 light. DOM audit on each loaded view: one `h1`, zero unlabeled visible controls or fields, zero `.badge` elements, zero uppercase leaf labels, card shadows `["none"]`, no body overflow (390 px scroll width 380). Early loading panels can briefly render a spinner without an `h1` (known limitation). Overview, Recommendations, Rankers, Methods, Features, Experiments and Rollout screenshots were viewed.
  - **Studio flows:** seeded 16 catalog items and 56 events via API; created experience "Design Check Experience" (`exp_5d7dcfa270`) with `repetition_policy=decay`, penalty and half-life fields enabled only for `decay`; card summary showed "repetition decay (penalty 0.25, half-life 30d)"; preview returned 10 items; evaluation rendered three Recharts surfaces with no animation style attributes and the headings "NDCG@K against baselines" / "Observed business outcomes"; aborting `/api/v1/recommendations/overview` showed "Could not refresh recommendations" and Retry recovered (only the intentional `net::ERR_FAILED` console entry); Ctrl+K palette navigated to Rankers via keyboard, Escape closed it; registered candidate `design_candidate` (Pending). No other console errors.
  - **Ops connect:** light/dark at 1440, light at 390; same gate contract; brand not truncated at 390 px.
  - **Ops connected (ops key `ops_demo_key_12345678`, 5 tabs: Overview, Tenants, Stream Health, Kill Switch & Audit, Models & Indices):** all 5 tabs at 1440 light and dark, and at 390 light. Audits pass on all loaded views (one `h1`, zero unlabeled controls, zero badges, zero nav icons, zero card shadows, no overflow; Tenants 390 px scroll width equals viewport 390 px); early loading states can briefly lack an `h1` (known limitation). Screenshots viewed: Ops connect light/390, Overview light/390/dark, Incident light/390/dark, Stream, Models.
  - **Ops flows:** palette Ctrl+K opened Tenants; New tenant form labels/buttons and Close worked; Models search "two-tower" showed "1 shown"; audit filter "acme" narrowed rows; Details expanded first row; Export CSV downloaded `causalstream-audit-20261225T003504Z.csv`; Download lineage JSON downloaded `causalstream-openlineage.json`; no unexpected console errors.
- **Screenshots and JSON:** all new evidence is under [`docs/acceptance/design-upgrade-20261224/`](acceptance/design-upgrade-20261224/):
  - `studio-connect-{light,dark}-1440.png`, `studio-connect-guide-light-1440.png`, `studio-connect-light-768.png`, `studio-connect-light-390.png`
  - `studio-{overview,features,rankers,recommendations,methods,experiments,rollout}-light-1440.png` and `...-light-390.png`
  - `studio-overview-seeded-{light,dark}-1440.png`, `studio-recommendations-seeded-light-1440.png`, `studio-recommendations-evaluated-{light,dark}-1440.png`, `studio-rankers-candidate-light-1440.png`, `studio-methods-dark-1440.png`
  - `ops-connect-{light,dark}-1440.png`, `ops-connect-light-390.png`, `ops-{overview,tenants,stream,incident,models}-light-1440.png` and `...-light-390.png`, `ops-overview-dark-1440.png`, `ops-incident-dark-1440.png`
  - `design_check.json`
  - Note: the unseeded `studio-overview-light-1440.png` and `studio-rankers-light-1440.png` captures predate the last small wording/type edits (pluralisation, sentence-case labels); seeded captures and later dark/390 captures reflect the final copy. The Ops connect and Ops Overview light captures were recaptured from final code after the independent audit; all Ops screenshots now reflect the final copy. The Studio Overview seeded light/dark captures were also recaptured after the zero-traffic bar fix: at 0% candidate traffic the bar now renders at `width: 0%` (empty track, client width 0).

## 6. Limits and open items

- The committed Playwright runner (`frontend/e2e/acceptance.mjs`) was **not executed locally**: Playwright Chromium and `libglib-2.0.so.0` are missing in this VM. `node --check` passes; the cloud-browser runs above are verification scripts, not CI tests.
- Connected Studio/Ops tabs at 768 px were not re-audited in the cloud browser in this pass (the committed e2e script contains a 768 px check, and connect gates were checked at 768 px). Early loading returns in some tabs render without an `h1` until data arrives.
- Dark-mode screenshots exist for all Studio tabs and for Ops Overview/Incident; Ops Tenants, Stream Health and Models & Indices were audited in dark mode but only their light screenshots were viewed.
- No axe/WCAG or screen-reader certification; no Firefox/Safari/200% zoom test. Rollout advance stayed gate-disabled (expected) and was not exercised.
- The canonical-evaluation ledger gap (`benchmarks/run_canonical_eval.py` per-output-path lock only, documented as M5) remains open because changing that script breaks the frozen manifest digest protocol; `benchmarks/run_canonical_eval.py` and `benchmarks/results/canonical_eval_manifest.json` were not edited.
- Production blockers from `FINAL_RELEASE_REPORT.md` section G are unchanged. Readiness stays **2 — Functional integrated product (release-candidate state)**, not approved for production deployment.

## 2026-12-25 addendum — design preservation during completion pass

The frozen 2026-12-24 design was not redesigned. Targeted corrections required by verified defects/accessibility: loading and initial-error states of Studio/Ops tabs render `PageHeader` (`h1`); palette triggers use accessible names that include the visible label/shortcut text; scrollable tables, method lists and code blocks are keyboard-focusable labeled regions; the active rollout step card uses an inset ring instead of a low-contrast green tint; the Ops desktop top bar is a `<header>` landmark. Studio/Ops ingestion and recovery cards use the existing flat `Card`, `StatusText`, table and form primitives. `design-check.mjs` remains `ok=true`, 0 findings, 36 files (2 allowed spinner exceptions); both frontend builds pass. Axe evidence and screenshots: `docs/acceptance/final-completion-20261225/`.
