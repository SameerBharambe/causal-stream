# CausalStream Brand Guidelines

Version 1.0 · 2026-12-24 · Applies to Studio (`frontend/`) and Ops (`frontend-ops/`)

![CausalStream brand board](acceptance/redesign/brand-board.png)

## 1. Brand idea

CausalStream makes ranking decisions legible and safe. The identity expresses one idea: **separate signals flow in, and one accountable outcome comes out.**

- **Intelligent** — structured, evidence-led, never ornamental.
- **Trustworthy** — calm surfaces, explicit state, no hype.
- **Precise** — measured spacing, tabular figures and technical labels.
- **Research-driven** — confidence, constraints and provenance are visible.
- **Enterprise-grade** — high legibility in dense screens for long working sessions.

The product voice is direct and specific. It reports what the API and the workspace state actually are. It does not invent outcomes, use superlatives or explain implementation details to customers when a plain statement is enough.

## 2. The symbol

The symbol is built on a 40 × 40 grid. Three channels enter from the left:

1. A top channel starts light, bends down toward the centre and joins the outcome line.
2. A middle channel runs straight into the outcome.
3. A bottom channel starts in the teal accent, bends up toward the centre and joins the same outcome.
4. A compact rounded-square **outcome node** sits on the right where the channels converge.

The curves are mirrored around the horizontal centre line. The symbol works as the letter **C** opening toward the decision node without spelling a literal letter.

| Property | Value |
| :--- | :--- |
| Canvas | 40 × 40 |
| Channel stroke | 2.8, round caps |
| Outcome node | 7.2 × 7.2, radius 2.2 |
| Top channel | light ink (`--cs-brand-top`: `#E9F2F3` dark / `#132A33` light) |
| Middle channel | muted slate (`--cs-brand-mid`: `#78949C` dark / `#5E7B84` light) |
| Bottom channel + node | accent teal (`--cs-accent`: `#63D8CC` dark / `#06746D` light) |

Use the symbol at 16 px or larger. At 16–24 px use the standalone symbol or tile, never the full horizontal lockup. The favicon uses the same paths so it stays legible in a 16 px browser tab.

### Do not

- Do not use brains, robot heads, sparkle marks, circular node clusters or gradient blobs.
- Do not add glows, gradients, shadows or outlines to the symbol.
- Do not rotate, stretch, crop or re-colour individual channels.
- Do not place the dark-background mark on a light surface or the light-background mark on a dark surface.
- Do not typeset the wordmark in all caps or with additional letter spacing.

## 3. Asset system

Every asset exists in both applications so Studio and Ops never diverge:

| Asset | Path in each app | Use |
| :--- | :--- | :--- |
| Standalone symbol, dark | `public/brand/causalstream-symbol-dark.svg` | Dark surfaces, icons, avatars |
| Standalone symbol, light | `public/brand/causalstream-symbol-light.svg` | Light surfaces |
| Symbol tile, dark | `public/brand/causalstream-symbol-tile-dark.svg` | App launchers, tiles on dark |
| Symbol tile, light | `public/brand/causalstream-symbol-tile-light.svg` | App launchers, tiles on light |
| Horizontal logo, dark | `public/brand/causalstream-logo-horizontal-dark.svg` | Documents, headers, dark backgrounds |
| Horizontal logo, light | `public/brand/causalstream-logo-horizontal-light.svg` | Documents, warm light backgrounds |
| Compact sidebar logo, dark/light | `public/brand/causalstream-logo-compact-dark.svg`, `...-light.svg` | Narrow navigation rails and mobile headers |
| App icon | `public/app-icon.svg`, `public/causalstream-app-icon.svg` | Source vector for platform icons |
| Rendered app icons | `public/app-icon-192.png`, `public/app-icon-512.png`, `public/apple-touch-icon.png` | PWA/install and touch icons |
| Favicon | `public/favicon.svg`, `public/favicon.ico`, `public/favicon-32.png` | Browser tabs and bookmarks |

Both `index.html` files reference the SVG favicon, ICO, 32 px PNG and Apple touch icon. `site.webmanifest` is kept beside the icons for deployments that link it.

The in-app mark is the React component `BrandSymbol` and the lockup is `BrandLockup`, both in `src/components/Brand.tsx` for each application. They use the same geometry and CSS colour variables as the SVG files, so theme changes update the mark automatically. The theme toggle is separate (`ThemeToggle`).

### Lockup construction

- `BrandLockup` places the 32 px symbol (28 px compact) before the **CausalStream** wordmark.
- The wordmark uses Geist Sans semibold at −0.035 em tracking. It is a live text mark, not an image, so it scales sharply and remains selectable.
- A thin divider separates the product label: **Studio** for the customer product, **Ops** with an `Internal` tag (sentence case, not uppercase) for the staff console. In the 220 px Ops rail, the `minimal` lockup shows "CausalStream | Ops" without the Internal tag; the mobile Ops header uses the same minimal lockup (product suffix visible from `sm` up); the Ops connect screen keeps the Internal label. The desktop Ops command bar has no brand lockup.
- Clear space around the mark equals the height of the outcome node (about 0.2 × symbol size) on every side. Do not crowd it with borders or controls.

## 4. Colour

Colour is defined once as semantic CSS custom properties and mapped into Tailwind tokens (`canvas`, `surface`, `elevated`, `sunken`, `line`, `strong`, `body`, `muted`, `faint`, `accent`, `success`, `warning`, `danger`, `info`). See [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md).

| Role | Dark | Light |
| :--- | :---: | :---: |
| Canvas | `#0A0F12` | `#F1F3F0` (neutral green-grey) |
| Surface | `#0F161A` | `#FBFCFA` |
| Elevated | `#151F24` | `#FFFFFF` |
| Accent (teal) | `#63D8CC` | `#06746D` |
| Primary ink | `#F2F7F6` | `#0E1F26` |

- **Dark theme** is a deep neutral green-charcoal, not pure black. Surfaces separate by small lightness steps and 1 px lines.
- **Light theme** is a neutral green-grey off-white, not stark white. Borders and sunken fills are green-grey neutrals.
- **Accent teal** is reserved for primary actions, active navigation, focus and one data series. It is never a decorative wash or an accent word in a heading.
- **Semantic colours** carry meaning: success green-teal, warning amber, danger coral, information muted blue. Status always includes a text label supported by a small square dot; the old pill badge component was removed. Colour is never the only signal.
- **Charts** use a separate chart token set so light and dark series stay legible. No gradients, glow, backdrop blur or chart entry animation are used.

## 5. Typography

| Face | Role | Source |
| :--- | :--- | :--- |
| Geist Sans (variable 100–900) | Interface, headings, body, buttons, tables | Self-hosted `public/fonts/geist-sans-variable.woff2` |
| Geist Mono (variable 100–900) | Identifiers, keys, digests, figures, Ops chrome | Self-hosted `public/fonts/geist-mono-variable.woff2` |

Both fonts are under SIL Open Font License 1.1; the licence text ships next to them as `public/fonts/OFL-Geist.txt`. No external font request is made. Headlines are semibold with tight tracking (−0.03 to −0.04 em); body text is 12–14 px with generous line height; numeric data uses tabular figures (`font-variant-numeric: tabular-nums`).

## 6. Product naming and voice

- **CausalStream** is one word, capital C and S. Products are **CausalStream Studio** (customer) and **CausalStream Ops** (internal staff).
- Studio copy uses "workspace", "your API", "your features", "your recommendations".
- Ops copy uses "control plane", "staff", "tenant", "audit", "incident".
- Prefer verbs and outcomes: "Connect workspace", "Run evaluation", "Register candidate", "Reset to shadow".
- State facts plainly: "Not connected", "Workspace connected", "Gate blocked", "No OPE report stored yet".
- Keep trust notes short: "This workspace reads live API data only. Nothing is shown until a workspace is connected."
- Preserve honest limits: unsupported deployment options (for example no Kafka consumer or durable online store) are disclosed briefly where they matter, without defensive wording such as "Studio does not invent placeholder numbers".

## 7. Usage examples

- **Studio sidebar:** symbol + "CausalStream | Studio", connected workspace card, grouped section navigation, theme toggle and Disconnect.
- **Studio connect screen:** brand lockup at top left, product promise and plain capability list on the left, flat bordered workspace gate form on the right (no hero card, gradient or pill). Required copy lives in `ConnectScreen.tsx`.
- **Ops rail:** symbol + "CausalStream" product lockup, "Staff control plane" label, numbered console sections, endpoint block, Sign out and theme toggle. The `Internal` tag is sentence case and appears on the Ops connect screen; the rail and mobile header use the minimal lockup without it.
- **Favicon and app icon:** the symbol tile is used at full bleed so the three channels and teal node stay visible at 16 px.

## 8. Governance

- Brand tokens live in `src/index.css` (`--cs-brand-*`, `--cs-accent`) and must be changed in both apps together.
- SVG brand files are source assets; do not edit rendered PNGs by hand. Regenerate PNG icons from `app-icon.svg`/`favicon.svg` if the geometry changes.
- New components must use semantic tokens and the shared `BrandSymbol`/`BrandLockup` components rather than hard-coded colours or a new mark.
