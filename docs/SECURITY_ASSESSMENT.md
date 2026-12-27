# Security Assessment

Date: 2026-12-24. Scope: local working tree on branch `v1.0-rc1-source` (baseline `9e9d06b`, recommendation fix `7a49768`, final local commits). This is an engineering self-assessment, not a third-party penetration test or certification.

## 1. Controls added or verified in this pass

| Control | Implementation | Evidence |
| :--- | :--- | :--- |
| Scoped tenant API keys | Existing scopes `admin`, `read`, `rank`, `events`, `ope`, `features`; recommendation create requires `admin`, preview allows `read`, evaluate requires `ope`; catalog GET requires `read`, catalog POST requires `admin` | Integration tests and browser read-only flow (2026-12-24) |
| Cross-tenant isolation | Tenant IDs come from authenticated context; claim mismatch rejected; store keys tenant-scoped | New integration tests for recommendation overview/evaluation/event isolation |
| Optional OIDC/JWT bearer auth | `CAUSALSTREAM_OIDC_*` env config, HS256 or JWKS (JSON or URL), issuer/audience/expiry/leeway, claim mapping, HTTPS enforcement for JWKS unless explicitly allowed for local tests | Integration tests for valid token, bad token, config errors, HTTP JWKS rejection |
| Ops authentication and MFA | Separate Ops key; optional TOTP; TOTP codes are single-use | Existing Ops tests plus updated replay test (second use returns 401) |
| Failed-auth backoff and audit | Per-client-address failure tracking (trusted peer/proxy-derived address), temporary rejection, audit events `auth.failed` and `auth.ops_failed`; rotating invalid keys does not bypass backoff | Integration tests with rotated keys |
| Request body limit | Middleware rejects oversized requests with 413; default 5 MiB, env `CAUSALSTREAM_MAX_BODY_BYTES` | Integration test with 200-byte limit |
| Rate limiting | Sliding-window per-client-address limits for Customer and Ops routes; env `CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE`, `CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE`; `/healthz` excluded | Integration test confirms rotated keys from the same address still receive 429 |
| CSV export injection | Cells beginning with spreadsheet formula characters are neutralized on export | Integration tests and recommendation/audit export |
| Separation of duties | Optional env `CAUSALSTREAM_REQUIRE_SEPARATION_OF_DUTIES` / constructor flag prevents the same caller from creating and approving a policy | Integration test |
| Evidence signing and audit | Existing HMAC-SHA256 evidence binding and hash-chained JSONL audit preserved | Existing tests; prior browser verification |
| Static analysis | Ruff, mypy and Bandit `-r src/ -ll` clean. Bandit SQL warnings are annotated `# nosec B608` because clauses are fixed internal fragments with bound parameters; the URL fetch annotation documents the scheme check before `urlopen` | Fresh static check output |

## 2. Findings fixed during this pass

1. **TOTP replay** — Ops accepted a previously used TOTP code. Added a replay guard and changed the test to assert the second request is rejected.
1a. **Rotating-key abuse bypass (found by independent audit)** — Rate limiting and failed-auth backoff were keyed on the presented secret, so changing the key string bypassed both. Both Customer and Ops middleware/backoff now key on the trusted client address; audit still records a non-reversible attempted-credential fingerprint. Tests rotate invalid keys and assert 429. Behind shared NAT this can block other clients from the same address during backoff; production should combine gateway/client identity and global rate limits.
2. **Studio recommendation crash** — template objective shape mismatch caused a blank page. Frontend now normalizes both nested and flat objective shapes and tolerates missing labels.
3. **Studio numeric weight validation** — `step="0.05"` blocked valid template weights such as `0.08` and `0.03`. Changed to `step="any"`.
4. **Bandit SQL annotations** — six dynamic-looking SQL strings are built only from fixed internal clause fragments; annotated with justification. URL call annotated after verifying scheme allow-list.
5. **Recommendation input validation** — experiment segment payloads are normalized and invalid payloads map to 422; preview context and exclude IDs validated in UI and API.

## 3. Residual risks and blockers

- Rate limits, failed-auth backoff and TOTP replay state are **process-local**. Multiple replicas require shared gateway/database enforcement. Proxy headers are trusted only when `CAUSALSTREAM_TRUST_PROXY_HEADERS` (or equivalent trusted-proxy config) is enabled; otherwise the direct peer address is used.
- OIDC implementation is local verification only. No external IdP, discovery hardening, key rotation, SAML, SCIM provisioning, session revocation or MFA policy engine exists.
- API keys are stored hashed in state, but key rotation/expiry policy and external secret manager integration are not implemented.
- SQLite has no row-level security. Isolation relies on application checks and is not validated under concurrent multi-process writes.
- Evidence signing uses application-managed symmetric HMAC keys. There is no KMS/HSM asymmetric signing or external timestamping.
- Audit is a local hash-chained JSONL file and local export. There is no WORM/SIEM forwarding or external anchoring.
- No independent penetration test, threat model review by a second party, dependency CVE audit or browser CSP/security-header audit was run in this pass.
- Studio stores the API key in `sessionStorage` by design; XSS protection depends on React escaping and served-content hygiene.
- Body limit default and rate limits should be tuned per deployment; local defaults are not production capacity guarantees.

## 4. 2026-12-24 final-pass verification addendum

- **Read-only scope gating in Studio:** read-only key saw disabled experience creation, evaluation, feature contract binding, feature writes, rollout advance/rollback/reset, policy approval and OPE/slate controls; key list was hidden; catalog form absent; inline notices shown. Direct `GET /api/v1/keys` returned 403. No uncaught console errors.
- **Catalog write boundary:** item creation succeeds only with `admin` scope via `POST /v1/catalog/items`; UI form validates non-negative integer ID, finite 1–512 embedding array and metadata object before calling the API. Read-only keys receive 403 at the API.
- **Admin policy/rollout actions verified in browser:** candidate version approval returned 200 and removed pending Approve controls; rollback returned 200 with confirmation, showed `rolled_back` and hid advance; reset returned 200 and returned to shadow; A gate-free advance remained disabled.
- **Ops actions verified in browser:** wrong customer key rejected (`Invalid or missing ops key`); Ops key sign-in; tenant kill switch engage and release returned 200 and wrote audit entries; audit filter reduced 19 entries to 2 for `kill_switch`; JSON export downloaded with 22 entries carrying `prev_hash`/`entry_hash`; evidence empty/malformed input blocked client-side with inline messages.
- **Valid signed-bundle verification:** covered by API tests and the prior browser pass; not re-run in this final browser pass. Ops/Studio build and typecheck pass on final code.
- **Static security checks:** Bandit `-r src/ -ll` exit 0 with no issues; full pytest **412 passed at 89.01% branch coverage** (includes 9 observability tests); `git diff --check` clean.
- **Structured access logs and correlation (quality pass, 2026-12-24):** both APIs emit single-line JSON access logs with method, path (no query string), status, latency, peer hash, request ID and safe error type only; API keys, request bodies, raw IPs and exception messages are omitted. Incoming `X-Request-ID` is validated (printable ASCII, 1–128 chars) or generated; response echoes it. Access logging can be disabled with `CAUSALSTREAM_ACCESS_LOG=0`. `/readyz` reports 503 if audit-chain integrity fails or audit writes have errors. These do not change authentication, scopes or tenant boundaries. Residual risk: logs stay on stderr with no external collector/SIEM; tenant audit entries do not include request IDs; default API documentation routes and CSP headers remain as previously assessed.
- **Design tooling supply chain:** 21st.dev and design-taste-frontend skills were inspected and installed under ignored `.agents/skills` (122 MB, not committed) with metadata in `skills-lock.json`. No external component packages were added. Design-taste network scripts were not run after source review flagged `sites.json` and external URLs. 21st live API requires login (`TWENTYFIRST_TOKEN`) and was not used; offline `check` reports 0 errors.
- **Unchanged residual risks and external blockers:** all items in section 3 remain. No external SIEM/KMS/IdP/shared-DB validation was added.
