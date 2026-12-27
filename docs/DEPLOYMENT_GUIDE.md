# Deployment Guide

Date: 2026-12-24. Branch `v1.0-rc1-source`, baseline `9e9d06b`.

## 1. What can be run locally now

- Python API apps: `causal_stream.api:app` (Customer) and `causal_stream.internal_api:create_app --factory` (Ops), or a shared-state local launcher for cross-surface demos.
- Studio and Ops frontends via Vite dev/preview or production `dist/` after `npm run build`. Both builds pass on the final code; Vite manual chunks split react/charts/table/vendor and remove the large-chunk warning.
- C++ ring: compile `cpp_engine/test_ring.cpp` with `cpp_engine/ring_c_api.cpp` using `g++ -std=c++20 -O2 -pthread -Icpp_engine`; 5/5 tests pass in this VM. CMake is not installed.
- Benchmarks and Playwright acceptance script (`frontend/e2e/acceptance.mjs`, needs a Chromium runtime with system libs). The script passes `node --check`; it was not executed locally because Chromium lacks `libglib-2.0.so.0`. The equivalent Studio and Ops flows passed in the cloud browser on 2026-12-24.

## 2. Local demo topology

- Customer API `0.0.0.0:8100`; Ops API `0.0.0.0:8101` (shared state in the 2026-12-24 acceptance run).
- Studio Vite on the reserved preview port `3001` with `VITE_API_PROXY_TARGET=http://127.0.0.1:8100` and the preview hostname in `VITE_ALLOWED_HOSTS`.
- Ops Vite also served on `3001` for browser acceptance after stopping Studio, with `VITE_OPS_PROXY_TARGET=http://127.0.0.1:8101` and the preview hostname allowed; default dev port is `5274`.
- Demo state and audit files under `/tmp` in the test environment; replace with managed paths and secrets for any shared environment.

## 3. Production deployment templates (not validated this pass)

- `Dockerfile` exists. Docker daemon is unavailable in this VM, so image build/import smoke **was not executed**.
- `deploy/helm/causalstream/` chart exists. `helm` is not installed here, so `helm lint`/`template` **were not executed** in this pass. Prior baseline reported passing; treat that as historical, not fresh evidence.
- `deploy/terraform/` definitions exist. `terraform` is not installed here, so `fmt/init/validate` **were not executed** in this pass. Cloud apply was not attempted.
- Kubernetes probes, PDB, ingress/TLS, secrets management and multi-replica shared state are not verified.
- The committed Node Playwright suite still needs a runner with Chromium system libraries and a fresh empty tenant; add it to CI before relying on browser regression coverage.

## 4. Required production dependencies before deployment

1. Shared transactional database with row-level/tenant enforcement (or equivalent service isolation) and coordinated multi-writer state.
2. External identity provider (OIDC/SAML/SCIM), secret manager and KMS/HSM for evidence signing.
3. External immutable audit/SIEM integration and retention policy.
4. Durable streaming/event bus and feature store integration if ingestion volume exceeds local SQLite limits.
5. Managed container registry, Kubernetes/cloud account, DNS/TLS, monitoring and backup/DR.
6. Fixed-hardware load/SLO validation and real-data causal validation.

## 5. Configuration and security checks

- Set strong, unique keys via secrets; never use demo credentials.
- Set `CAUSALSTREAM_OPS_API_KEY`, Ops TOTP secret, evidence keys, body/rate limits, OIDC issuer/audience/JWKS and artifact directory.
- Decide whether `CAUSALSTREAM_REQUIRE_SEPARATION_OF_DUTIES` is required and integrate approvals with the corporate identity workflow.
- Ensure prompt injection/unsafe content are outside this product's scope; CausalStream does not call LLMs.
- Verify admin-only Studio controls do not replace API enforcement: test read-only keys against `/v1/catalog/items` POST, `/v1/keys`, `/v1/recommendations/evaluate` and rollout actions.

## 6. Post-deploy verification checklist

- `/healthz` and authenticated overview/health.
- Tenant isolation smoke with two tenants and read-only/admin keys.
- Catalog add/list in Features & Streams or API, events ingest, preview and evaluation with realistic data.
- OPE run and fail-closed gate behavior; evidence download and independent verification.
- Ops kill switch, rollback, audit filter/export and evidence verification.
- Monitor errors, latency, DLQ and drift; confirm backup/restore drill.
