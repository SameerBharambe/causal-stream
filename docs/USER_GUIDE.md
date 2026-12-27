# CausalStream User Guide

Date: 2026-12-24. Audience: customer Studio users and internal Ops users.

## 1. Studio sections

| Tab | What you can do |
| :--- | :--- |
| Overview | Tenant status, ordered Next best actions checklist, traffic/event activity, active rankers, rollout guardrails, drift/alerts, incremental lift (or "Not measured") |
| Features & Streams | Catalog list and admin-gated add/update form, feature contracts, schema/staleness, point-in-time feature reads/ingestion and durable ingestion status |
| Rankers & Retrieval | Ranker policies, policy versions with history and admin-only approve/reject, retrieval/ranking details (catalog management moved to Features & Streams) |
| Recommendations | Create experiences from templates, preview personalized slates with provenance/funnel, run offline evaluation and inspect observed outcomes |
| Experiments & OPE | Run experiment diagnostics, load logged OPE data, run OPE/gate evaluation, run advisory slate OPE, inspect/download reports and evidence |
| Rollout & API Keys | Advance/rollback/reset guarded rollout; view/create/revoke scoped tenant API keys (admin only) |

## 2. Features & Streams catalog

- The **Catalog** card lists items sorted by ID with name, category, price and availability when present.
- Admin keys see an **Add or update catalog item** form inside a collapsed details section: item ID, embedding JSON array, and optional metadata JSON (name, categories/category, price, available, sponsored).
- Client validation requires a non-negative integer ID, a valid JSON array of 1–512 finite numbers, and a JSON object for metadata. The save button posts to `/v1/catalog/items`, shows `Catalog item saved.`, and refreshes the list and overview counts.
- Read-only keys see `Read-only key: catalog items require admin scope` and no save form.
- Feature contract binding and feature writes are disabled with inline notices for non-`features` keys. The API remains the enforcement point.

## 3. Recommendations tab walkthrough

1. **Launch checklist** — ordered list of six steps: connect catalog/item understanding, capture interaction and feedback, define experience, evaluate quality, approve serving policy, deploy and measure outcomes. Steps derive from real tenant state. The empty-catalog state points to **Features & Streams**.
2. **Experiences** — lists saved experiences with selected/active badges, template name, version and K. Select one to use for the next preview/evaluation.
3. **Serving provenance** — shows model version, policy name/version ID and serving artifact digest with copy control.
4. **Create an experience form** — template selector, objective weight inputs, primary objective selector and advanced constraints/re-ranking. Template defaults populate the form; groups with no values stay blank. Creation requires admin scope.
5. **Preview** — enter user ID (required), optional session ID, context JSON, K override and excluded IDs. Results show:
   - fallback/model-ranked badge, constraints applied and latency;
   - ranked item cards with score, source, item ID, categories, price, explanation and score components/contributions;
   - candidate funnel stages and candidate-source contribution charts;
   - "Predicted ranking score ... not a measured incremental outcome" on every preview.
6. **Quality and business outcome evaluation** — select **Run evaluation**. Shows evidence status, report ID, offline quality metrics, NDCG comparison chart, retrieval/ranking metrics, recommendation-quality diagnostics, calibration and observed business outcomes with an explicit "Observed · not incremental" badge. Requires `ope` scope; other keys see a disabled button and notice.
7. Empty catalog, malformed inputs and read-only states are explained inline. The page has no horizontal overflow at 390 px.

## 4. Rollout, Experiments and Rankers gating

- **Rollout & API Keys**: admin keys see rollout action buttons, the reason field and API keys. Read-only keys see notices, no key list and disabled advance/rollback/reset. When the rollout is `rolled_back`, the advance action is hidden and reset is offered; rollback asks for confirmation before calling the API. A gate is required before advancing from shadow.
- **Experiments & OPE**: `ope` is required to run item OPE or slate OPE evaluation and to read OPE report history or evidence bundles (`/v1/ope/history`, `/v1/ope/reports/{id}/evidence`); other keys see notices and disabled controls and receive 403 from those routes.
- **Rankers & Retrieval**: only admin keys see Register/Approve/Reject controls. Pending versions show Approve/Reject; approved versions show history instead.

## 5. Read-only users

A key with only `read` scope can connect, browse, preview recommendations and view reports. Create experience, catalog save, bind contract, feature writes, rollout mutations, key management, OPE/slate actions and policy approval are hidden or disabled with explanations. The API is the source of truth and returns 403 if called directly (for example, `/v1/keys` and `/v1/catalog/items` POST).

## 6. Ops console

- Sign in at the separate Ops URL with the Ops key and TOTP when enabled. Customer keys are rejected with `Invalid or missing ops key`.
- **Overview** shows fleet health and rollout positions.
- **Tenants** is a cross-tenant inventory; cross-tenant reads are audited.
- **Stream Health** shows background guardrails/stream state.
- **Kill Switch & Audit** manages tenant kill switches (engage/release with confirmation and notices), shows rollout states, filters audit entries by action, exports JSON/CSV audit records, and validates/verifies evidence bundles. Empty or invalid JSON shows inline validation before any API call.
- TOTP codes are single-use; every Ops action is separate from Studio.

## 7. Interpreting results responsibly

- Offline NDCG/precision/recall measure ranking against held-out interactions; they do not prove incremental business gain.
- Observed revenue/CTR comes from logged events but is not causal lift.
- Use OPE or a controlled experiment and check support/ESS/uncertainty before claiming impact.
- A passing local test or preview does not replace production validation on real data and infrastructure.
