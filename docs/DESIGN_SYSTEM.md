# CausalStream Design System

Version 1.1 · 2026-12-24 · Implemented in `frontend/` and `frontend-ops/`

> **Design upgrade pass (2026-12-24):** Studio and Ops now use the flat "lab instrument / editorial ledger" system described here. The full rationale, AI-slop removal checklist, `design-check.mjs` result and browser evidence are in [DESIGN_UPGRADE_AI_SLOP_PASS.md](DESIGN_UPGRADE_AI_SLOP_PASS.md). Values below reflect the current implementation.

The design system is implemented as CSS variables plus Tailwind colour mappings (`src/index.css`, `tailwind.config.js`) and shared React primitives (`src/components/ui.tsx`, `src/components/Brand.tsx`). Studio and Ops share one visual language but use different densities and shells.

## 1. Typography

### Evaluation and decision

Two pairings were rendered side by side in a stand-alone type specimen using the product's dark tokens and UI scale at 1440 × 1000: [font comparison screenshot](acceptance/redesign/font-comparison.png) (Geist on the left, Inter + IBM Plex Mono on the right). The specimen uses sample copy and illustrative metrics/identifiers; it is not a product screenshot and none of its numbers are API data.

| Criterion | Geist Sans + Geist Mono | Inter + IBM Plex Mono |
| :--- | :--- | :--- |
| Rendering in product UI | Tighter counters, calmer rhythm at 13–14 px; mono figures sit cleanly beside sans labels | Slightly wider body; Plex Mono has softer, less technical figures |
| Readability | Clear at small sizes; distinct 1/l and 0/O in identifiers | Clear, but headings need more tracking correction |
| Distinctiveness | Less common in enterprise dashboards; feels purpose-built | Very common; reads as a generic dashboard default |
| Licensing | SIL OFL 1.1; variable WOFF2 self-hosted with licence text shipped in `public/fonts/OFL-Geist.txt` | SIL OFL 1.1; self-hosted variable WOFF2 |
| Decision | **Selected** | Not selected |

### Families and loading

| Token | Family | Files | Use |
| :--- | :--- | :--- | :--- |
| `font-sans` | Geist, system fallback | `/fonts/geist-sans-variable.woff2` | All interface text |
| `font-mono` | Geist Mono, system fallback | `/fonts/geist-mono-variable.woff2` | Keys, IDs, digests, metrics, Ops chrome |

Both files are declared with `@font-face` (weight 100–900, `font-display: swap`), preloaded in `index.html`, and shipped with `OFL-Geist.txt`. No Google Fonts or other network request is used. Fonts and evidence are recorded for both applications.

### Scale (implemented values)

All labels, statuses and badges use sentence case; there are no uppercase wide-tracked eyebrow labels. Mono is reserved for identifiers, keys, digests and figures.

| Role | Size / line height | Weight | Tracking | Examples |
| :--- | :--- | :--- | :--- | :--- |
| Display (connect) | 28 px mobile → 34 px Studio / 32 px Ops desktop / 1.14 | 600 | −0.03 em | Connect heading |
| Page title | 28–30 px / 1.1 | 600 | −0.035 em | Studio `PageHeader` |
| Ops page title | 23 px / tight | 600 | −0.03 em | Ops `PageHeader` |
| Section title | 13–13.5 px | 600 | −0.01 em | Card titles |
| Body | 12.5–13 px / relaxed | 400 | 0 | Descriptions, table cells |
| Small / hint | 11–11.5 px / relaxed | 400–500 | 0 | Helper text, table labels, status text |
| Metric value | 24 px / 1 | 600 | −0.02 em | `Stat`, `.metric-value` |
| Mono | 10–12 px | 400–500 | 0, tabular | Keys, digests, IDs, Ops labels |

## 2. Colour tokens

Tokens are stored as space-separated RGB channels and exposed to Tailwind with alpha support, for example `rgb(var(--cs-canvas) / <alpha-value>)`. Theme is selected by `data-theme="dark" | "light"` on `<html>`, persisted in `localStorage` under `causalstream.theme`, and applied before first paint by an inline script in both `index.html` files to avoid a flash.

| Token | CSS variable | Dark (RGB → hex) | Light (RGB → hex) | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| Canvas | `--cs-canvas` | 10 15 18 → `#0A0F12` | 241 243 240 → `#F1F3F0` | App background |
| Surface | `--cs-surface` | 15 22 26 → `#0F161A` | 251 252 250 → `#FBFCFA` | Cards and panels |
| Elevated | `--cs-elevated` | 21 31 36 → `#151F24` | 255 255 255 → `#FFFFFF` | Hover, nested blocks, active nav |
| Sunken | `--cs-sunken` | 7 11 14 → `#070B0E` | 232 236 232 → `#E8ECE8` | Code, inputs, inset tiles |
| Line | `--cs-line` | 35 48 55 → `#233037` | 208 214 208 → `#D0D6D0` | Default borders and dividers |
| Line strong | `--cs-line-strong` | 56 75 83 → `#384B53` | 170 181 173 → `#AAB5AD` | Hover and focus-adjacent borders |
| Strong ink | `--cs-text-strong` | 242 247 246 → `#F2F7F6` | 14 31 38 → `#0E1F26` | Titles, values |
| Body ink | `--cs-text` | 213 224 225 → `#D5E0E1` | 31 51 59 → `#1F333B` | Primary reading text |
| Muted ink | `--cs-text-muted` | 158 176 180 → `#9EB0B4` | 79 98 105 → `#4F6269` | Descriptions |
| Faint ink | `--cs-text-faint` | 132 151 156 → `#84979C` | 76 95 101 → `#4C5F65` | Labels, hints, metadata |
| Accent | `--cs-accent` | 99 216 204 → `#63D8CC` | 6 116 109 → `#06746D` | Primary actions, active nav, focus |
| Accent hover | `--cs-accent-hover` | 128 229 219 → `#80E5DB` | 5 102 96 → `#056660` | Hover |
| Accent soft | `--cs-accent-soft` | 15 46 48 → `#0F2E30` | 221 241 237 → `#DDF1ED` | Soft accent fills |
| On accent | `--cs-accent-ink` | 4 28 28 → `#041C1C` | 255 255 255 → `#FFFFFF` | Text/icons on accent |
| Success | `--cs-success` | 107 212 177 → `#6BD4B1` | 21 117 86 → `#157556` | Passed, active, healthy |
| Warning | `--cs-warning` | 232 180 90 → `#E8B45A` | 128 82 4 → `#805204` | Needs attention, canary, caveats |
| Danger | `--cs-danger` | 240 125 121 → `#F07D79` | 166 48 44 → `#A6302C` | Errors, blocked, destructive |
| Info | `--cs-info` | 118 183 229 → `#76B7E5` | 33 96 141 → `#21608D` | Baseline, informational |

Chart tokens: `--cs-chart-accent`, `--cs-chart-info`, `--cs-chart-warning`, `--cs-chart-danger`, `--cs-chart-muted`, `--cs-chart-grid`, `--cs-chart-tick` and `--cs-tooltip-bg` are defined per theme. Recharts axes, grids, tooltips and series read these variables so charts follow the theme without re-rendering logic.

### Contrast verification (calculated from rendered palette values)

Every text, status and accent token pair was recomputed for this palette and is at least 4.5:1 against canvas, surface, elevated and sunken in both themes. Worst-case pairs: faint ink on sunken `5.50:1` (dark) and accent on sunken `4.72:1` (light); on-accent on accent is `10.29:1` (dark) and `5.63:1` (light). Borders and decorative chart grid lines are non-text graphics; they are not used as the only indicator of state.

### Status without colour

- `StatusText` renders a sentence-case text label plus a 6 px square status dot; the text label carries the meaning.
- `Notice` and inline errors use titles such as "Connection failed", "Gate blocked" or "Read-only key" and `role="alert"` for errors.
- Charts include a text legend and labelled axes; tables always include a status column in words.
- Kill-switch, rollout and gate state always show words ("Serving active", "Shadow", "Gate not ready") next to tone.

## 3. Spacing, grid and layout

Base unit: **4 px**. Implemented steps: 1 = 4, 2 = 8, 2.5 = 10, 3 = 12, 3.5 = 14, 4 = 16, 5 = 20, 6 = 24, 8 = 32, 10 = 40 px.

| Rule | Studio | Ops |
| :--- | :--- | :--- |
| Shell | 252 px fixed sidebar on `lg+`; sticky header with scrollable tab rail below | 220 px numbered left rail on `lg+`; compact top command bar on desktop and dense header/tab rail on smaller screens |
| Content width | `max-w-[1440px]`, padding 16 → 32 px | `max-w-[1500px]`, padding 16 → 28 px |
| Card padding | 16–20 px | 16 px |
| Page title | 28–30 px | 23 px |
| Tables | `.th` / `.td`, wrapped in local `overflow-x-auto`; min widths only inside scroll containers | Same, with compact 2 px Y padding and sans headers |
| Radius scale | 6 px buttons/inputs, 4 px badges, 10 px cards (`rounded-card`) | Same |
| Borders | 1 px `--cs-line`; semantic notice borders at 30–35% alpha | Same |
| Shadows | Flat cards; overlay shadow only for the command palette | Same |

Breakpoints follow Tailwind defaults: `sm` 640, `md` 768, `lg` 1024, `xl` 1280. Below `lg` both apps replace the sidebar with a sticky top bar and a contained horizontal section rail; page body never scrolls horizontally.

Layout principles:
- One primary task per screen, with the next action placed at the decision point (Connect, Step 1–6 actions, gate criteria beside the OPE form, promotion controls beside rollout state).
- Cards are used for distinct objects or tasks, not for every row of text. Overview opens with a compact metric strip, then a task list and activity; secondary diagnostics sit in a narrower rail.
- Empty states are short: one title, one sentence, an optional action. No oversized blank cards: cards in two-column grids use `items-start` where content height differs, and empty charts collapse to their message.
- No gradients, glass blur, glow, hover lifts, scroll/entrance animations or decorative charts; no fake or placeholder values. Cards and connect panels are flat with 1 px borders.

## 4. Surfaces and elevation

1. **Canvas** — page background.
2. **Surface** — primary cards and panels; 1 px line, no shadow.
3. **Elevated** — selected nav items, hover rows, active experience row.
4. **Sunken** — inputs, code blocks, inset diagnostic tiles, flat left-rule empty states.
5. **Overlay** — command palette only, with the single `overlay` shadow token; no other modal dialogs exist.

Related metrics share one `.metric-strip` surface (`bg-line` with 1 px gaps and `.metric-cell` children) instead of separate cards.

## 5. Components

Shared primitives live in `src/components/ui.tsx` in both apps.

| Component / class | Contract |
| :--- | :--- |
| `PageHeader` | One `h1` per view, short description, right-aligned actions; bottom rule. Titles and descriptions are audited copy. |
| `Card` | `section.card` with optional title, subtitle and action in `.card-header`; body `p-4 sm:p-5` (Studio) or `p-4` (Ops). |
| `Stat` | Compact metric cell (`bare` variant renders inside `.metric-strip`): label, tabular value, hint; no icon. Tone never replaces the label. |
| `.metric-strip` / `.metric-cell` | One bordered hairline-grid surface for related metrics. |
| `StatusText` | Sentence-case status label in semantic colour with a 6 px square dot, used in dense rows and tables. The old pill `Badge` component and `.badge` class were removed; no badge markup remains. |
| `Notice` | Inline status banner; red tone sets `role="alert"`, others `role="status"`. Title optional. |
| `ErrorBlock` | `Notice`-based error with optional Retry and Reconnect; 401 is framed as rejected key/credentials. |
| `LoadingBlock` | Inline spinner with `role="status"` and `aria-live="polite"`; label names what is loading. |
| `EmptyState` | Flat left-rule region with title, short body, optional action. |
| `CopyButton` | Copies text to clipboard and shows "Copied" for 1.5 s. |
| `CodeBlock` / `JsonBlock` | Scrollable `.code-surface` using Geist Mono; never wraps secrets into page body overflow. |
| `.btn`, `.btn-primary`, `.btn-ghost`, `.btn-quiet`, `.btn-danger` | Minimum 32 px height, 6 px radius, visible focus ring; disabled state dims and blocks interaction. One primary button per form. |
| `.input`, `.label`, `.field-hint` | Labelled fields only; error/status text sits beside the control; focus uses accent border and ring. Placeholders use full `faint` ink (not alpha-reduced) so they meet 4.5:1 on `sunken` in both themes. |
| `.th` / `.td` | Table header and cell styling; tables live inside `overflow-x-auto`. Ops adds TanStack Table for tenant and audit grids. |
| `.nav-item` / `.nav-item-active` | Sidebar/rail navigation: text label only (no decorative icons), `aria-current="page"` on active, inset 2 px accent line on the active item. Ops adds numbered index; Studio groups sections (Workspace, Optimization, Validation) with sentence-case labels. |
| `.tab` / `.tab-active` | Horizontal section rail below the mobile header; underline marks the active section. |
| `.theme-toggle` | 32 px (Studio) / 28 px (Ops) icon button with explicit `aria-label` ("Switch to light theme" / "Switch to dark theme"). |
| `BrandSymbol`, `BrandLockup`, `ThemeToggle` | Inline brand mark, responsive lockup and shared theme switch. |
| `Icon` | Small custom stroke icon set (no icon dependency); always `aria-hidden`, with visible text labels. |
| Charts | Recharts only; area/line/bar charts are tied to real API series and render with `isAnimationActive={false}`. Tooltips use theme variables; horizontal bar charts include labelled categories and explicit legends. |

### States

- **Not connected / connected:** Studio connect card shows "Not connected" with a neutral dot → "Checking connection" with warning dot → "Workspace connected" with success dot and an explicit success banner before the workspace opens. The sidebar and mobile status row keep "Workspace connected" visible in the app.
- **Loading:** `LoadingBlock` with task-specific label; buttons disable and show progress text ("Checking connection…", "Refreshing…", "Evaluating…").
- **Empty:** Catalog empty, no logs loaded, no OPE report, no preview, no evaluation, no alerts, no audit matches, no latency samples — each names the real next step without fake numbers.
- **Error:** Invalid key shows "Connection failed" and the API reason (for example "Invalid or revoked API key") with the form ready to retry. Network failures show a Retry button; 401 responses offer Reconnect.
- **Permission limits:** Read-only keys see explicit notices and disabled mutation buttons; keys/scopes are enforced server-side regardless.

## 6. Accessibility

- Every view has `lang="en"`. The signed-in shells and both connect screens expose one `h1`, a `<main>` landmark, labelled `<nav>` where navigation exists, and a first-focus skip link (to `#main` in the shells, `#studio-connect-main` or `#ops-connect-main` on connect screens). Loaded tab views render an `h1`; some early tab loading/error returns show only a shared loading or error block without a page `h1`.
- All controls have accessible names. Icon-only controls (`ThemeToggle`, Show/Hide key) carry `aria-label`; icons are `aria-hidden`.
- Form fields have visible labels bound with `for`/`id`; hints and errors are linked with `aria-describedby` on the connect forms.
- Focus uses a 2 px accent outline with offset; the active section marks `aria-current="page"`.
- The setup guide toggle exposes `aria-expanded` and `aria-controls`; the guide is a labelled region.
- Motion is minimal and disabled under `prefers-reduced-motion: reduce`.
- Tested in the cloud browser: landmark/label audit zero findings on Studio Recommendations and Ops Overview; first Tab focuses the skip link on fresh loads for both connect screens and both shells, and Enter activates the main target; all Studio tabs plus Ops have zero horizontal page overflow at 390 px and 768 px. Connect-screen skip-link checks and the mobile card-first ordering were verified after the independent audit.

## 7. Icons and imagery

There is no icon library dependency. `Icon` in each app defines only the sun and moon glyphs used by `ThemeToggle` (24 × 24 stroke, 1.6 stroke, round joins, `aria-hidden`). Other controls use text labels; navigation, helper boxes and connect feature lists have no icons. The loading indicator is a CSS ring, not an icon. Brand imagery is vector only; no stock photos or generated illustrations are used inside the product.

## 8. Source map

| Concern | Files |
| :--- | :--- |
| Tokens, typography, component classes | `frontend/src/index.css`, `frontend-ops/src/index.css` |
| Tailwind semantic mapping | `frontend/tailwind.config.js`, `frontend-ops/tailwind.config.js` |
| Brand mark, icons, theme toggle | `frontend/src/components/Brand.tsx`, `frontend-ops/src/components/Brand.tsx` |
| Theme state | `frontend/src/theme.ts`, `frontend-ops/src/theme.ts` |
| Shared primitives | `frontend/src/components/ui.tsx`, `frontend-ops/src/components/ui.tsx` |
| Shells | `frontend/src/App.tsx`, `frontend-ops/src/App.tsx` |
| Connection flows | `frontend/src/components/ConnectScreen.tsx`, `frontend-ops/src/components/OpsConnect.tsx` |
| Fonts and brand assets | `frontend/public/fonts/`, `frontend/public/brand/`, mirrored in `frontend-ops/public/` |
