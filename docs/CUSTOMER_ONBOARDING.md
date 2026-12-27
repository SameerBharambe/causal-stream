# Customer Onboarding

Date: 2026-12-24. This guide follows the local demo and Studio flow that was exercised in the cloud browser on 2026-12-24.

## 1. Local environment

1. Install dependencies from the lockfile (`uv sync` or the existing `.venv`). For the lakehouse extra, `pyarrow==27.0.0` is in the locked `scale` extra.
2. Start the Customer API and Ops API with one shared `PlatformState` for a live cross-surface demo (separate uvicorn processes do not share mutations). Example local stack:
   - Customer API on `http://127.0.0.1:8100`
   - Ops API on `http://127.0.0.1:8101`
   - Studio Vite on the reserved preview port `3001` with `VITE_API_PROXY_TARGET=http://127.0.0.1:8100`
   - Ops Vite on `5274` with `VITE_OPS_PROXY_TARGET=http://127.0.0.1:8101`
3. Demo tenant: `acme`; Customer key `cs_demo_acme_key_12345678`; Ops key `ops_demo_key_12345678`. These are local demo credentials and must never be used in production.
4. Set `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` and key ID for signed evidence. Use a secret manager in real deployments.

## 2. Connect Studio

1. Open Studio.
2. Keep API base URL `/api` when using the dev proxy.
3. Paste a tenant API key and select **Connect**.
4. Studio validates the key against `/api/v1/overview`; an invalid key shows `Invalid or revoked API key` and does not store a session.
5. The **Overview** tab shows **Next best actions** as an ordered checklist, including configuring recommendations.

## 3. Prepare data

1. Open **Features & Streams** and use the **Catalog** card to add or update catalog items, or call `POST /v1/catalog/items`. Include item IDs, finite embeddings (length 1–512), categories, price and availability metadata. The catalog table lists current items and refreshes after save.
2. Bind a feature contract so online/offline features share a versioned schema.
3. Send real exposure/click/conversion/purchase events to `POST /v1/events`. Use consistent `user_id` values and timestamps; logs need enough history for evaluation. If many items are needed for a demo, use the API with a 1–1000 item batch.
4. If enterprise security is enabled, connect the external identity provider and configure OIDC/JWKS environment values; local API keys remain the demo default.

## 4. Configure recommendations

1. Open **Recommendations**.
2. The launch checklist shows catalog, feedback, experience, evaluation, policy approval and deploy steps. The empty-catalog state links to **Features & Streams** for catalog setup.
3. Choose a template (12 templates are returned). The Studio shows the template's primary objective and weights.
4. Adjust experience name, slate size K, primary objective, objective weights and optional advanced constraints/re-ranking. Objective weights accept any non-negative finite number.
5. Select **Create experience**. The experience appears in the list and is selected for preview/evaluation. Admin scope is required; read-only keys see the form disabled with `Read-only key: experience creation requires admin scope`.

## 5. Preview and evaluate

1. Enter a user ID. Optionally add session ID, context features JSON (finite numbers), K override and excluded item IDs.
2. Select **Preview recommendations**. Inspect the slate, rank, score components, contributions, source, constraints, fallback status, funnel and candidate-source chart.
3. Review the explanation: predicted scores are not measured incremental outcomes.
4. Select **Run evaluation**. The report compares temporal holdout ranking against popularity and cosine baselines and shows observed business outcomes separately. Empty histories can yield zero metrics; do not invent data. Read-only keys cannot run evaluation (requires `ope` scope).
5. Read all assumptions and limitations in the report before drawing conclusions.

## 6. Causal evaluation and safe rollout

1. Open **Rankers & Retrieval** and register a candidate ranker policy and immutable version. A pending version has **Approve** / **Reject** controls for admin keys only.
2. Have an admin approve the version when approval is required. With separation of duties enabled, the creator cannot approve.
3. Collect logged decisions and outcomes with real propensities, then run `/v1/ope/evaluate` through the Experiments & OPE tab or API. OPE controls require `ope` scope.
4. Promotion requires a passing fail-closed gate (paired lower bounds, ESS, support, ECE, refutations, spillover and optional segment checks).
5. Open **Rollout & API Keys**. Advance only after a passing gate; rollback and reset require a reason. A `rolled_back` state hides the advance action and offers reset. Read-only keys see notices, no key list and disabled actions.
6. Download evidence from the report and verify it in Ops.

## 7. Troubleshooting

- **Invalid or revoked API key** — confirm the key is active and sent only to the intended Customer/Ops origin.
- **Preview disabled** — the catalog is empty; add items in Features & Streams and refresh.
- **Preview validation error** — context must be valid JSON of finite numbers; excluded IDs must be non-negative integers.
- **Evaluation returns zeros** — ensure several distinct users have at least two positive interactions (click/conversion/purchase) with realistic timestamps.
- **Read-only key controls disabled** — request an admin key for creation or `ope` scope for evaluation.
- **429/413** — wait for the rate-limit window or reduce payload size.
- **External dependencies** — shared database, IdP, KMS, Kafka and cloud deployment are not included in the local demo; use `KNOWN_LIMITATIONS.md`.
