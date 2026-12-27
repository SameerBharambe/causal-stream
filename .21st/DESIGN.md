# CausalStream design context

Curated for CausalStream Studio (customer) and CausalStream Ops (internal staff). The generated
inventory is in `design.json`; this file records the design decisions actually implemented.

## Product surfaces

- **Studio** (`frontend/`): tenant-scoped recommendation, ranking, OPE, rollout and catalog workspace.
- **Ops** (`frontend-ops/`): separate staff control plane for tenants, stream health, incidents,
  audit exports and evidence verification.
- **Visual language**: flat graphite panels on a near-black canvas. No page gradients, glow shadows,
  translucent headers, gradient logos or decorative illustrations.
- **Type**: Inter for product copy; system monospace for IDs, digests, snippets and metrics.
  Numerals use tabular figures. Labels use sentence case, not all caps.
- **Color**: neutral zinc text; emerald is Studio's only action/active accent; amber separates Ops
  and signals warnings. Blue is reserved for secondary chart series. Red is reserved for errors,
  destructive controls and incident state.
- **Density**: 7xl max-width work surface, 6px panel/control radii, thin one-pixel borders, 8px
  spacing grid, compact tables with horizontal scroll only inside their card.
- **Navigation**: sticky flat header with underline tabs; skip link to main content; horizontal tab
  strip on narrow screens. Current tab uses `aria-current="page"`.
- **Accessibility**: visible `:focus-visible` outlines, semantic headings/lists/tables, labels tied to
  inputs, status/alert roles on notices, loading indicators with `role="status"`, disabled controls
  for missing scopes, and `prefers-reduced-motion` support.

## Layout and component rules

- `Card` is a bordered panel with a header row; `Stat` is a compact metric panel; `Notice` carries
  inline feedback; `EmptyState` explains the next action; `ErrorBlock` exposes Retry/Reconnect.
- Onboarding and launch checklists are ordered lists with a state badge and next-step action, not
  grids of equal cards. Details are never truncated.
- Forms validate before calling the API, keep submit actions disabled while busy or without scope,
  and show server errors verbatim.
- Charts are flat fills with real API data only; empty states explain how to produce data.
- Wide content (tables, code, JSON, audit details) sits in local `overflow-x-auto` wrappers so the
  page never scrolls horizontally at 390 px.

## Must

- Show real API state; never invent placeholder metrics or demo values in the UI.
- Treat `/v1/overview` caller metadata as an affordance only; the API remains the enforcement point.
- Gate catalog mutation on admin scope, feature contract/event writes on features scope, OPE runs on
  ope scope, and rollout/key mutations on admin scope, with an inline explanation.
- Explain catalog location (Features & Streams) consistently in empty states, checklists and docs.
- Keep customer and staff surfaces visually and functionally separate.
- Use shadcn-style composition only where it fits the existing React/Tailwind stack; no large
  component frameworks were added.

## Avoid

- Gradient text, gradient buttons, glow shadows, glassmorphism, animated decoration, uppercase
  eyebrow labels, rounded-full cards, and arbitrary one-off colors outside the documented tokens.
- Truncated checklist titles, stacked card grids for sequential steps, or decorative charts.
- Showing staff controls (kill switch, cross-tenant audit, evidence verify) in the customer Studio.

## Decisions

1. Adopted 21st.dev guidance offline (`21st init --design-context`, `21st check`); live component
   search/fetch needs a 21st login token, so no external components were imported.
2. Adopted the design-taste-frontend principles (deliberate palette, restrained type, task-first
   density, no AI-slop decoration) without running its network scripts. Installed skill source is
   ignored under `.agents/` and metadata is recorded in `skills-lock.json`.
3. Replaced the old card-grid onboarding with ordered lists in Overview and Recommendations so
   sequential steps scan top-to-bottom and never truncate.
4. Added catalog management directly to Features & Streams so the data → experience → preview →
   evaluation → approval → rollout journey does not require a separate API call for a single item.
5. Added scope-aware UI states and disabled controls for read-only keys; read-only keys can inspect
   catalog, policies and rollout state and can preview, but cannot mutate or run OPE.
6. Split frontend bundles by vendor group (React, Recharts charts, TanStack table, vendor) so each
   production chunk stays below Vite's 500 kB warning threshold.
7. 21st check reports remaining info-level items (arbitrary type sizes, token hex values in chart
   configs) and specific warnings tracked in the release readiness report; no unresolved error
   blocks keyboard focus or responsive layout.

## Evidence

- Screenshots and audit export under `docs/acceptance/` (dated 2026-12-24).
- `frontend/src/index.css`, `frontend-ops/src/index.css`, `components/ui.tsx`, both `App.tsx`.
- `docs/UI_ACCEPTANCE_REPORT.md` for the browser-verified flows, states and limits.
