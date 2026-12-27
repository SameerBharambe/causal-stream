# CausalStream

[![CI](https://github.com/SameerBharambe/causal-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/causal-stream/actions/workflows/ci.yml)
[![License: Evaluation Only](https://img.shields.io/badge/License-All_Rights_Reserved_(Eval_Only)-red.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Lock--Free-orange.svg)](cpp_engine/)
[![pytest](https://img.shields.io/badge/pytest-622%20passed%20(7%20skipped)-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-87.0%25%20branch-brightgreen.svg)](pyproject.toml)
[![mypy](https://img.shields.io/badge/mypy-passing-brightgreen.svg)](pyproject.toml)
[![Frontends](https://img.shields.io/badge/Studio%20%2B%20Ops-typecheck%20%26%20build%20pass-brightgreen.svg)](frontend/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

> **2026-12-27 v1.0-rc1 CI-gate and handoff update (authoritative; supersedes older status paragraphs below).** Classification stays **Code-complete release candidate — not production-ready**. Branch `v1.0-rc1-source` holds all work locally (ahead of `origin/main`; nothing pushed, merged or deployed); annotated tag `v1.0-rc1` marks the final commit. Fresh end-to-end checks on this tree: **626 passed, 3 skipped, 87.93% branch coverage** (embedded PostgreSQL plus optional research dependencies; 201 s); clean CI-replica environment (dev + postgres + CPU PyTorch + pgserver) **622 passed, 7 skipped, 87.0% branch coverage** (87.02–87.06% across clean runs); Ruff/format (98 files), mypy (42 source files), Bandit (0 medium/high), `uv lock --check`, `run_bench.py`, synthetic public-eval schema smoke, `verify_artifacts.py` (`VERIFIED`, 0 failures), C++20 ASan/UBSan and Release builds (5/5 tests, ctypes bridge), Helm lint/template (426 lines), Terraform fmt/init/validate, Studio/Ops typecheck/build, Studio `design-check` (0 findings), `npm audit --omit=dev` (0 vulnerabilities) and `actionlint` all pass. CI fixes: on a clean runner the test job could not pass (pytest collection needed `scipy`; the 85% coverage gate failed at 81.82% without the PostgreSQL tests), and the lint job's mypy failed on a dev-only install (unused ignore for the optional `psycopg_pool` import). `scipy>=1.17.1` is now in the `dev` extra, both lint and test jobs sync `--extra dev --extra postgres`, the test job installs CPU PyTorch and pinned `pgserver==0.1.4`, runs embedded PostgreSQL and verifies frozen artifacts, the frontends job runs `design-check`, and a small `_load_connection_pool()` helper in `postgres_store.py` makes mypy pass with or without the postgres extra. `.github/CODEOWNERS`, commit/branch conventions, PR template and contributor setup were added or aligned. One independent audit ran on clean commit `360387b` and its lint-job finding was fixed; tag `v1.0-rc1` covers this pass. Not run here: Docker build (no Docker binary), browser e2e/axe (no Playwright browser libraries), cloud/Kubernetes apply and production data. Evidence: [`docs/acceptance/competitive-uplift-20261226/REPORT.md`](docs/acceptance/competitive-uplift-20261226/REPORT.md) §10, [`docs/RELEASE_BLOCKER_REGISTER_20261226.md`](docs/RELEASE_BLOCKER_REGISTER_20261226.md) FIX-48 and [`HANDOFF.md`](HANDOFF.md).

> **2026-12-25 architecture and product audit update (historical; superseded by the 2026-12-27 update above).** Final classification: **Internal development ready** — **not** production-, controlled-beta- or private-alpha-ready for external customers. Verified code changes: durable decision/outcome ledger wired into rank, event ingestion, attribution API and Studio/Ops status; content-hash idempotency conflict handling/409 semantics; persistence↔PostgreSQL import-cycle removal via `snapshot_contract.py`; durable store shutdown; SQLite backup/verify/guarded-restore CLI (`python -m causal_stream.backup`); Studio ledger status. Fresh checks: **487 passed, 1 skipped, 88.61% branch** (embedded PostgreSQL); Ruff/format, mypy (31 files), Bandit (0 medium/high), `uv lock --check`, `run_bench.py`, verifier (11 artifacts/22 manifests/34 dataset hashes/98 matching code hashes/60 disclosed drift/0 failures), Studio typecheck/build, Helm/Terraform validation, Chromium **17/17** and Firefox **17/17** e2e (rerun after audit fixes), backup CLI demo and 3 backup tests (including injected copy/replace failure rollback), and a 45 s k6 soak (1,035 requests, 0 failures) all passed. One independent agent audit ran after the first commit series; its actionable findings (live-path event/decision idempotency, envelope digests, atomic restore rollback, attribution scan cap) were fixed and rechecked — see `docs/CHANGE_LOG_20261225.md` §4. Real-data ranking remains weak/mixed-to-negative; causal validity is not production-proven; multi-writer/HA/RLS-wired API and enterprise security, deployment, manual accessibility and fixed-hardware SLO evidence are missing. Full evidence, 19-dimension scorecard, blockers and 13 deliverables: [`docs/AUDIT_AND_RELEASE_CERTIFICATION_20261225.md`](docs/AUDIT_AND_RELEASE_CERTIFICATION_20261225.md). WebKit, Docker build/scan, cloud/K8s apply and manual screen-reader review were not available/performed. Nothing pushed, merged or deployed.

**A causal decision-evaluation and policy-safety layer for real-time ranking and recommendations.** CausalStream combines point-in-time feature contracts, logged exploration propensities, paired off-policy evaluation and a fail-closed promotion gate so a ranking policy can be checked before it reaches live traffic. It is designed to integrate with existing feature stores, warehouses, event systems and experimentation tools, not to replace an entire ML infrastructure stack.

| Subsystem | Status in this repository |
| :--- | :--- |
| Python tests | **626 passed**, 3 skipped on 2026-12-27 (`pytest -q` with embedded PostgreSQL and optional research dependencies); **87.93% branch coverage** (85% gate). Clean CI replica (dev + postgres + CPU PyTorch + pgserver): 622 passed, 7 skipped, 87.0% branch (87.02–87.06% across clean runs). Historical passes: 619/87.93%, 487/88.61%, 480/89.06%, 428/88.85%, 423/88.83%, 412/89.01% |
| Static checks | **ruff check**, **ruff format --check** (98 files), **mypy** (42 source files), **bandit -r src/ -ll** (0 medium/high), **uv lock --check** and `research/benchmarks/verify_artifacts.py` (`VERIFIED`, 0 failures) pass |
| C++20 ring | **5/5 tests pass** under ASan/UBSan and Release on 2026-12-27 (CMake 4.5.1, g++); ctypes bridge verified against the release library |
| Frontends | **2026-12-27:** Studio/Ops TypeScript typecheck + Vite production builds and `design-check` (0 findings) pass; browser e2e/axe were not rerun in this pass. Historical: Studio (7 tabs) and Ops (5 tabs) pass typecheck + build; Vite chunks are split (largest ~324 kB); cloud-browser acceptance on the release-candidate code covered all 7 Studio tabs and all 5 Ops tabs at 1440/768/390 px with zero body overflow, zero unlabeled controls and no console/page errors; functional flows included rerank controls, ranker approval, OPE load/run, read-only gating, key creation, rollout rollback/reset, kill-switch engage/release, audit filter/Details/exports, valid signed-bundle verification and tenant creation. Committed `frontend/e2e/acceptance.mjs` and `frontend/e2e/accessibility.mjs` now run locally and pass (all e2e steps; 114 axe runs, 0 violations of any impact (gate fails on any axe violation)); see the 2026-12-25 update below. See [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md), [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md) and [`docs/FRONTEND_ACCEPTANCE_REPORT.md`](docs/FRONTEND_ACCEPTANCE_REPORT.md) |
| Deploy templates | **2026-12-27:** Helm lint/template (426 rendered lines) and Terraform fmt/init/validate passed statically. Docker build/scan, cloud/Kubernetes apply and production PostgreSQL/shared-state/backup wiring are not executed or absent; see the release-blocker register |
| CI/CD | GitHub Actions pipeline with 6 jobs: lint/types/lock/SAST, Python tests + benchmarks, frontends, C++ sanitizers/Release, Helm/Terraform validation and Docker image smoke (imports both apps and checks the native bridge). **Updated 2026-12-27:** `scipy` is in the `dev` extra; both lint and test jobs sync `--extra dev --extra postgres`; the test job installs CPU PyTorch and pinned `pgserver==0.1.4`, runs embedded PostgreSQL so the 85% coverage gate passes (clean-env replica: 622 passed, 7 skipped, 87.0% branch) and runs `verify_artifacts.py`; the frontends job runs `design-check`; `actionlint` passes. The workflow has not yet run on GitHub (branch unpushed). Actions are SHA-pinned and core tool versions are pinned; there is no deploy job because no deployment target is configured |

> **2026-12-25 final completion update (authoritative; supersedes older status paragraphs below).** Branch `v1.0-rc1-source`; start HEAD `f7a0ba7`; code commit `7bd7a42`; v2 evidence commit `9ea3c9b`; documentation/audit commits follow locally (nothing pushed, merged or deployed). **M5 is closed:** `benchmarks/run_canonical_eval_v2.py` adds protocol v2 with global ledger reservation before scoring, manifest freeze, refusal of alternate IDs/output paths/reruns, and independent v1+v2 verification; official v2 validation wrote no ledger entry and final test reserved sequence 11 / completed 12 from clean code commit `7bd7a42` (`git_dirty: true` only because the validation output directory was untracked; all protected code hashes match). Historical v1 files and hashes are unchanged. Studio and Ops now include connected durable ingestion/recovery, dead-letter triage/replay and feature-history workflows with audited replay actors. Checks on final code: **428 passed, 1 skipped, 88.85% branch coverage**; Ruff/format (62 files), mypy (27), Bandit (exit 0; 0 medium/high), `uv lock --check`, `run_bench.py`, `verify_artifacts.py` (0 failures: 11/11 artifacts, 22 manifests, 34 dataset hashes, 98 matching code hashes, 60 disclosed drift entries (58 legacy + 2 post-run v2 hardening), historical v1 verified, v2 linked), both frontend builds, `design-check` (0 findings, 36 files), committed Playwright e2e (passes), and axe/keyboard/responsive matrix (114 runs, 0 any-impact violations via tightened gate, 0 failed checks, 0 overflow, 0 page errors). A single independent audit after `582127c` supported readiness 2; actionable findings (v2 fixture, CLI/verifier bypass, axe gate, connected skip-link check, dead-letter audit order, verifier completeness) were fixed and re-checked; `git_dirty: true` provenance is accepted and disclosed. Proof: `docs/CANONICAL_EVAL_V2_PROTOCOL.md`, `docs/FINAL_COMPLETION_REPORT_20261225.md`, `docs/EXECUTION_LEDGER_20261225.md`, `docs/acceptance/final-completion-20261225/`. Readiness remains **2 — Functional integrated product (release-candidate state)**, not production approved. Nothing was pushed, merged or deployed.
>
> **2026-12-24 design upgrade — AI-slop removal (authoritative for the UI).** Studio and Ops now use a flat "lab instrument / editorial ledger" system from [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design): identical shared CSS with neutral green-grey dark/light tokens; flat cards and connect gates (no radial gradient, card/lift shadows, blur or palette animation); plain status text with square dots (unused pill badge component/CSS and unused icon paths removed); hairline metric strips and dense rows; sentence-case labels/statuses with decorative nav icons removed; chart entry animations disabled; zero-traffic rollout bar fixed. New `frontend/scripts/design-check.mjs` reports 0 findings over 36 files / 10,792 lines (2 allowed spinner exceptions), with Studio/Ops CSS parity; contrast is ≥4.5:1 in both themes. Both frontend builds pass; cloud-browser acceptance on the final UI covered both connect gates, loaded views of all 7 Studio tabs and 5 Ops tabs at 1440 light/dark and 390 light, Studio reranking/preview/evaluation/Retry/palette/ranker coverage and Ops tenant/search/audit/download flows. `frontend/e2e/acceptance.mjs` was extended and passes `node --check`, but was not run locally (Chromium/`libglib-2.0.so.0` absent). Backend checks are unchanged (423 passed, 1 skipped, 88.83% coverage). Canonical-eval ledger gap M5 remains open; readiness stays **2**. Details: [`docs/DESIGN_UPGRADE_AI_SLOP_PASS.md`](docs/DESIGN_UPGRADE_AI_SLOP_PASS.md), [`docs/FRONTEND_ACCEPTANCE_REPORT.md`](docs/FRONTEND_ACCEPTANCE_REPORT.md) §11 and [`docs/acceptance/design-upgrade-20261224/`](docs/acceptance/design-upgrade-20261224/). Nothing was pushed, merged or deployed.
>
> **2026-12-24 release-candidate final update (authoritative).** Branch `v1.0-rc1-source`; original HEAD at start of this pass `c5f4370`; code commits `06119ef` (API security headers + Studio reranking controls), `6690d65` (pre-run final-test reservation across all seven real-data runners) and `a1237cb` (post-audit manifest-freeze/metadata-binding fixes, Studio penalty gating and stale-doc corrections); documentation/audit commits follow locally. Nothing was pushed, merged or deployed. **423 passed, 1 skipped, 1 warning, 88.83% branch coverage**; Ruff/format (60 files), mypy (27 source files), Bandit (exit 0; 0 medium/high), `uv lock --check`, core benchmark, `verify_artifacts.py` (`VERIFIED`: 10 artifacts, 20 manifests, 34 dataset hashes, 82 matching code hashes, 58 disclosed drift entries), C++ ring direct g++ `5/5`, `npm audit --omit=dev` (0 vulnerabilities both frontends) and Studio/Ops builds pass. New: both APIs send security headers (nosniff, DENY framing, no-referrer, Permissions-Policy, same-origin CORP, strict JSON CSP / HTML docs CSP, `Cache-Control: no-store` on `/v1/`); Studio's Recommendations form exposes freshness weight and repetition policy/penalty/decay half-life with inline validation; final-test keys are reserved in the hash-chained ledger before protected evaluation and the manifest is frozen and pinned at reservation; finalization copies metadata from the reservation and binds the artifact hash; reuse is refused at reservation time and the verifier checks links, metadata equality and manifest digests (14 csbench tests). Train-only preparation (split construction, Open Bandit reward table, cross-category source ridge prior) finishes before reservation; all scoring runs after it. Studio repetition penalty is enabled only for `decay`, and experience cards show freshness, penalty and half-life values. Cloud-browser acceptance on final code covered 7 Studio tabs (including Methods & Retrieval) and 5 Ops tabs (including Models & Indices), rerank create/preview/evaluate, ranker approval, OPE logs/run, key creation, rollback/reset, kill-switch engage/release, audit filter/Details/JSON export, OpenLineage export, valid signed-bundle verification, and tenant creation; evidence is under `docs/acceptance/release-candidate-20261224/`. The committed Playwright suite was still not run locally (Chromium system libraries missing). Production readiness remains **not approved**; shared DB/RLS/HA, external identity/KMS/SIEM, deployment, fixed-hardware SLO, real-data full-pipeline validation, browser CI and independent security/accessibility review remain open. Full A–H report: [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md).
>
> **2026-12-24 quality elevation update (historical pass; superseded by the release-candidate final update above).** Branch `v1.0-rc1-source`; start-of-pass baseline `5a31a03`; quality commits `5f3ba6a`..`8c452b4`; final-test artifact commit `f6dbe04`; docs are local commits. Nothing was pushed, merged or deployed. **412 passed / 89.01% branch coverage**; Ruff/format (57 files), mypy (25 source files), Bandit, `uv lock --check`, `git diff --check`, core benchmark, and Studio/Ops typecheck+build pass. Corrected synthetic recommendation benchmark (full-truth IDCG): engine NDCG@10 **0.2222** vs popularity 0.0356 and cosine 0.1725; old 0.3089/0.2414/0.0499 were inflated by slate-only IDCG (fixed in `5f3ba6a`). Canonical temporal 5-seed protocol: validation `engine_rank` 0.1702 vs cosine 0.1251 (+0.0450 [+0.0129, +0.0782]); one recorded final-test artifact `engine_rank` 0.2081, relevance-only 0.2309, cosine 0.1879, popularity 0.0408; leakage and construction-level candidate checks clean (audit found the no-overwrite guard is per output path; bootstrap ignores seed clustering). Objective-weight conflict between validation and multi-item final test is unresolved; no post-hoc default change. Research harness exp-004 (corrected metric): default 0.1917 vs cosine 0.1329; relevance-only 0.2218 (+0.0301 [+0.0047, +0.0551]). Synthetic recsys ranking 0.2041 vs Stage-1 retrieval order 0.0740 (legacy key `baseline_cosine_ndcg_at_10` was misnamed; artifact now also exposes `baseline_stage1_retrieval_ndcg_at_10`). Both APIs now emit single-line JSON access logs, validate/generate `X-Request-ID`, and expose `/readyz` based on audit-chain integrity and write health. Playwright acceptance was extended with basic accessibility and tablet/mobile overflow checks, but was **not executed locally** (Chromium lacks `libglib-2.0.so.0`); only `node --check` passed. Prior cloud-browser Studio/Ops acceptance artifacts remain under `docs/acceptance/`. OPE validation rerun is identical. Production readiness is **not approved**: public/real-data validation, shared DB/RLS/HA, external IdP/SAML/SCIM/KMS/SIEM, Kafka/Flink, deployment, browser-runner and accessibility/pen-test gates remain. See [`docs/QUALITY_BASELINE.md`](docs/QUALITY_BASELINE.md), [`docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md`](docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md), [`docs/QUALITY_SCORECARD.md`](docs/QUALITY_SCORECARD.md), [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md) and [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md). Details below dated 2026-12-23 are retained as historical where not contradicted by this block.

> **2026-12-24 frontend design transformation (historical pass; superseded for status/counts by the release-candidate final update above).** All frontend work is local on branch `v1.0-rc1-source` on top of `72c63de`; nothing was pushed, merged or deployed. New original three-channel brand symbol, full lockup/icon/favicon set, self-hosted Geist Sans + Geist Mono (SIL OFL 1.1), semantic dark charcoal-navy and warm light themes, and redesigned Studio (connect flow, shell, Overview, Features & Streams, Rankers & Retrieval, Recommendations, Experiments & OPE, Rollout & API Keys) and Ops (staff sign-in, numbered rail, Overview, Tenants & quotas, Stream & health, Kill Switch & Audit) surfaces. The connect screen now uses the exact required copy ("Connect your CausalStream workspace", "Connect workspace", "View API setup guide", "Not connected", "Workspace connected"). All values come from real API responses; backend code, APIs and permissions are unchanged. Studio and Ops typecheck and production builds pass; **412 tests / 89.01% coverage**, Ruff, mypy, Bandit and `uv lock --check` still pass. A manual cloud-browser pass verified the full Studio Recommendations flow on a fresh tenant (invalid key, empty state, create experience, seed, malformed input, preview, evaluation, network error + Retry, read-only gating), Studio/Ops responsive overflow at 390/768 px, Ops tabs with real data, and DOM/keyboard accessibility checks. The committed Playwright suite was syntax-checked and its connect selectors updated, but **was not executed locally** (Chromium not installed and `libglib-2.0` absent); 21st.dev live search was unavailable without `TWENTYFIRST_TOKEN` (offline `21st check` ran). Ops mutations, Rankers approval, OPE submission and rollout actions were visually inspected but not re-executed in this pass. Post-audit fixes: shell connection/session labels now come from real API checks (a revoked key never shows green), both connect screens have skip links, the mobile Studio connect card precedes the hero copy, input placeholder contrast meets AA, Ops audit rows have a Details drill-down, Stream Health collapses to one column without latency samples, and the Ops light Overview screenshot was recaptured from final code. See [`docs/FRONTEND_ACCEPTANCE_REPORT.md`](docs/FRONTEND_ACCEPTANCE_REPORT.md), [`docs/FRONTEND_DESIGN_AUDIT.md`](docs/FRONTEND_DESIGN_AUDIT.md), [`docs/BRAND_GUIDELINES.md`](docs/BRAND_GUIDELINES.md), [`docs/DESIGN_SYSTEM.md`](docs/DESIGN_SYSTEM.md) and before/after evidence under `docs/acceptance/redesign/`. Production readiness is **not approved**.

---

## What CausalStream Is (Plain English)

CausalStream provides one API plus Studio and Ops surfaces for the decision-evaluation and safe-promotion workflow:

1. **Bitemporal point-in-time features.** Every feature record carries valid time (`event_ts`), ingestion time (`ingested_at`) and availability time (`available_at`); reads bound both valid time and the knowledge cutoff (`knowledge_ts`). The cutoff defaults to the current wall clock (and is capped at it), so not-yet-available records cannot leak into serving or default replay; pass an earlier `knowledge_ts` to replay a historical decision. A versioned `FeatureContract` hashes schema, transform spec and dependencies, and a staleness TTL fails stale reads safely.
2. **Two-stage retrieval and ranking.** Stage 1 retrieves top-K candidates with normalized Two-Tower embeddings, cosine search, LogQ popularity correction and deterministic cold-start fallback. Stage 2 reranks with the causal uplift policy and MMR diversity using a lightweight NumPy path in live serving, loaded from a verified deterministic serving artifact (`0.2.0` by default; with `CAUSALSTREAM_MODEL_ARTIFACT_DIR` the approved policy version's artifact is verified and missing/tampered artifacts fail closed). The PyTorch DCNv2-MMoE ranker with full-corpus IDCG and Guo temperature scaling is available for offline training and benchmarks; its deterministic export has tested NumPy parity, but it is not the model served by `/v1/rank`.
3. **Complete decision logging and exact propensities.** Greedy, LinUCB and Thompson Sampling policies return a slate with per-position `p(a|x)` and the joint ordered-slate propensity. The logger records policy ID/version, eligible candidates, policy config hash, feature-contract hash, model version, separate logged-action and target-direct predictions plus target/baseline action matches per item, fallback flags, reward events and reward timestamps. The export carries `logged_predicted_reward`/`target_predicted_reward` and matching baseline fields, and `/v1/ope/evaluate` accepts the two-model contract.
4. **Paired causal proof before promotion.** OPE reports clipped IPS, SNIPS, DR-OPE, shrinkage DRos and Switch-DR with bootstrap confidence intervals, paired candidate-minus-baseline differences on the same rows/clusters, ESS/ESS-fraction, top-row influence shares, per-segment diagnostics, support and importance-weight diagnostics, clipping/shrinkage sensitivity and an explicit spillover/SUTVA warning. The default fail-closed promotion gate requires paired baseline arrays, paired DR and DRos lower confidence bounds above the configured practical gain, ESS (optionally ESS/n), bounded support violations/weights, target overlap and action coverage above configurable thresholds, ECE within threshold, three causal refutation gates (Placebo, Random Common Cause, Subset) and handled spillover; an optional segment-safety check fails closed on segment regression or missing eligible segments. DRos now receives separate target direct-value and logged-action Q predictions (the earlier single-vector bias is fixed in the two-model contract; legacy payloads are labelled and warned). Reports bind immutable policy-version IDs/digests, model/artifact provenance and an input digest; `GET /v1/ope/reports/{report_id}/evidence` returns an audit-ready bundle (raw JSON downloaded from Studio, optionally HMAC-SHA256 signed, verifiable in Ops) and `POST /v1/ops/evidence/verify` checks signature and exact binding. Advisory slate-level IIPS/RIPS/Cascade-DR run through `POST /v1/ope/slate/evaluate` with explicit propensities and paired slate bootstrap; an optional approval gate (`CAUSALSTREAM_REQUIRE_POLICY_APPROVAL=1`) requires approved current baseline and candidate versions. The synthetic known-ground-truth study (`benchmarks/run_ope_validation.py`), its DRos model-dependence limits and the full validation report are documented in [`docs/OPE_EVALUATION.md`](docs/OPE_EVALUATION.md) and [`docs/SCIENTIFIC_VALIDATION_REPORT.md`](docs/SCIENTIFIC_VALIDATION_REPORT.md).
5. **Safe rollout and traffic health.** Policies advance only through `shadow → canary_5 → canary_25 → prod_100`. Each stage needs a fresh passing gate bound to the current candidate, baseline, catalog and feature contract; one evaluation cannot unlock multiple stages. Per-stage assignment counts feed a sample-ratio-mismatch (SRM) check in `/v1/rollout` and Ops. OPE log export records decision-time predictions instead of leaking the later reward, and timeout fallbacks are recorded in the latency drift window. Drift guardrails (PSI, ECE, CTR, p99 latency) can trigger auto-rollback to the baseline on critical alerts, and Ops can force rollback or engage a kill switch at any time.
6. **Auditable operations.** Customer and Ops actions write hash-chained audit entries with actor, resource, detail and client IP (trusted-proxy aware). An optional append-only JSONL sink (`CAUSALSTREAM_AUDIT_LOG_PATH`) fsyncs each entry and is verified at startup; Ops health and `/v1/ops/audit/integrity` report chain validity, missing-file detection and write errors. `GET /v1/ops/audit/lineage` (and the Ops UI download button) projects audit entries into an OpenLineage-compatible RunEvent subset with hash fields preserved and extracted report/policy/model/rollout relationships in a custom facet. Optional SQLite control-plane persistence (`CAUSALSTREAM_STATE_DB_PATH`) restores tenants, keys, policies/versions/approvals, rollout, reports and audit across a single-host restart with checksum/revision validation. This is single-host durability and local metadata export, not a replacement for a shared multi-writer database, enterprise SSO or an external immutable audit store/lineage backend; tail truncation or whole-file replacement is undetectable without an external head anchor.

| Buyer | What they get |
| :--- | :--- |
| VP Growth / Head of Marketplace | DRos incremental reward lift versus baseline, gated by confidence bounds and refutations, before promo budget or traffic is committed. |
| Staff ML / RecSys Engineer | One feature contract for train and serve, point-in-time joins with fuzz tests, a C++20 lock-free ingestion ring, and fast REST serving. |
| Applied Scientist | Calibrated probabilities (ECE), NDCG@10, Recall@50/100, SNIPS/DR-OPE/DRos intervals, paired differences, support/weight diagnostics, clipping/shrinkage sensitivity, spillover warnings and benchmark manifests. |

### Product Surfaces

| Surface | Stack | Tabs / purpose |
| :--- | :--- | :--- |
| **CausalStream Studio** (`frontend/`) | React + TypeScript + Tailwind + Vite + Recharts + TanStack Table | 1. Overview · 2. Features & Streams (with Catalog management) · 3. Rankers & Retrieval · 4. Recommendations (with reranking controls) · 5. Methods & Retrieval · 6. Experiments & OPE · 7. Rollout & API Keys |
| **CausalStream Ops** (`frontend-ops/`, separate build/auth) | Same stack | 1. Overview · 2. Tenants & quotas · 3. Stream Health · 4. Kill Switch & Audit · 5. Models & Indices |

Both frontends show honest empty, offline and auth-error states. They never display placeholder metrics: every number comes from the connected API, and the charts only plot real returned series or samples collected while the page is open.

---

## Architecture

### High-Level Design

```mermaid
flowchart LR
    subgraph Clients["Customer and staff surfaces"]
        STUDIO["CausalStream Studio<br/>7-tab customer SPA"]
        OPSUI["CausalStream Ops<br/>5-tab staff SPA"]
        SDK["SDK / curl / webhook clients"]
    end

    subgraph APIs["Separate API deployments"]
        CAPI["Customer API<br/>FastAPI · X-API-Key · tenant scopes"]
        OAPI["Ops API<br/>FastAPI · X-Ops-Key + optional TOTP"]
    end

    subgraph Core["Platform core (PlatformState)"]
        AUTH["Auth, scopes, token-bucket rate limit, quotas, usage meter"]
        ROLL["Rollout state machine<br/>shadow → 5% → 25% → 100% / rollback"]
        RET["Stage 1 · TwoTowerRetriever<br/>cosine top-K · LogQ · cold-start"]
        RANK["Stage 2 · causal rerank + MMR<br/>PBM helper · uplift weight"]
        BAND["Exploration<br/>LinUCB · Thompson Sampling"]
        LOG["Online logger<br/>slate + joint propensity · provenance · rewards"]
        PIT["Bitemporal feature store<br/>event/ingested/available · knowledge_ts · contract hash · TTL"]
        OPE["Paired OPE + promotion gate<br/>IPS/SNIPS/DR/DRos/Switch · ESS/n · influence · segments · spillover"]
        DRIFT["Drift monitor<br/>PSI · ECE · CTR · p99"]
        RING["C++20 lock-free SPSC/MPMC ring<br/>ctypes bridge"]
        AUDIT["Hash-chained audit log + IP + optional JSONL + alerts"]
    end

    subgraph Adapters["Storage adapters"]
        REDIS["Redis online cache"]
        PARQUET["Parquet offline store"]
        ICE["Iceberg adapter<br/>optional pyiceberg"]
    end

    subgraph Offline["Offline training and benchmarks"]
        MMOE["PyTorch DCNv2-MMoE + temperature scaling<br/>full-corpus IDCG"]
        BENCH["benchmarks/run_recsys_public_eval.py"]
        DML["Causal DML + refutations + Qini/AUUC"]
    end

    STUDIO --> CAPI
    SDK --> CAPI
    OPSUI --> OAPI
    CAPI --> AUTH --> PIT
    AUTH --> ROLL --> RET --> RANK --> BAND --> LOG
    RANK --> RING
    LOG --> OPE
    OPE -->|"gate result"| ROLL
    DRIFT -->|"critical alert → auto-rollback"| ROLL
    RANK --> DRIFT
    OAPI --> AUTH
    OAPI --> ROLL
    OAPI --> AUDIT
    PIT --> REDIS
    PIT --> PARQUET
    PIT -.-> ICE
    MMOE --> BENCH
    DML --> OPE
    BENCH --> OPE
```

**Deployment note:** `PlatformState` is in-memory per process (Redis stores the online feature cache only). When the customer API and Ops API run as two separate Uvicorn processes, each starts its own control plane from the same environment bootstrap; mutations made in one process are not visible in the other. Tests mount both apps over one shared `PlatformState`. See [Known limits](#known-limits-and-honest-scope-labels).

### Rank Request Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Studio / SDK
    participant API as Customer API
    participant ST as PlatformState
    participant FS as PointInTimeFeatureStore
    participant RR as Retrieval + Rerank
    participant BL as Bandit + Logger
    participant RING as C++20 SPSC ring
    C->>API: POST /v1/rank (X-API-Key, user_id, k, exploration_policy)
    API->>ST: Authenticate key, check rank scope, rate limit, tenant claim
    alt Kill switch engaged or no catalog
        ST-->>API: Deterministic top-popular fallback slate (degraded=true)
    else Normal path
        ST->>ST: Choose baseline/candidate by deterministic rollout split
        ST->>RR: Two-Tower top-K retrieval (+ optional feature/TTL read)
        RR->>FS: Serving read enforces contract hash and max feature age
        FS-->>RR: Features or degraded stale result
        RR->>RR: Causal rerank + MMR (numpy serving path)
        opt exploration_policy is linucb or thompson
            RR->>BL: Slate decision with propensities p(a|x) ≥ p_min
            BL-->>RR: Chosen slate + logged propensities
        end
        ST->>RING: try_push + try_pop via ctypes (lock-free handoff)
        ST->>ST: Evaluate drift; critical alert may auto-rollback candidate
        ST-->>API: items, propensities, rollout_stage, degraded flags
    end
    API-->>C: Ranking response with request_id and latency_ms
```

### OPE, Promotion and Rollout Sequence

```mermaid
sequenceDiagram
    autonumber
    participant SCI as Scientist in Studio
    participant API as Customer API
    participant LOG as Exploration logs + rewards
    participant GATE as OPE / Promotion Gate
    participant SM as Rollout State Machine
    participant OPS as Staff in CausalStream Ops
    SCI->>LOG: POST /v1/events (click/conversion/purchase/skip)
    SCI->>API: POST /v1/ope/evaluate (rewards, propensities, paired baseline arrays, ECE, refutations)
    API->>GATE: IPS/SNIPS/DR/DRos + paired diff CI + support/weight diagnostics + sensitivity
    Note over GATE: Pass requires paired DR and DRos lower CI > practical gain,<br/>ESS ≥ min_ess, support/weight checks, ECE ≤ threshold,<br/>3/3 refutations, spillover handled
    GATE-->>API: Report stored with gate.passed and failed_checks
    alt Gate passed
        loop shadow → canary_5 → canary_25 → prod_100
            SCI->>API: POST /v1/rollout/advance (reason)
            API->>SM: Check fresh gate bound to policy/catalog/contract, then advance one stage
        end
    else Gate blocked
        API-->>SCI: Promotion blocked (HTTP 409 for advance; traffic unchanged)
    end
    Note over SM: Critical drift alert during rank/event → auto-rollback to baseline
    OPS->>API: Ops API rollback tenant or engage global/tenant kill switch
    API->>SM: Rollback / fallback state change (written to audit log)
```

---

## The 15 Core Features — Scope and Status

| # | Feature | Status in this build | Honest detail |
| :--- | :--- | :--- | :--- |
| 1 | C++20 lock-free ingestion ring + ctypes | **Implemented & tested** | SPSC + 4P/4C MPMC with cache-line alignment, C ABI shared library, CTest target, always-on checks in Release and ASan/UBSan. |
| 2 | Bitemporal point-in-time feature store | **Implemented & tested** | `event_ts <= as_of_ts` plus bitemporal `ingested_at`/`available_at` fields and `knowledge_ts` cutoff (defaults to current time, capped at now so future-available records never leak); randomized PIT fuzz tests, contract SHA-256 covering schema/transforms/dependencies, TTL staleness degradation, leakage audit, atomic batch writes, data-watermark lag and Parquet field propagation. History is memory-resident by default; optional single-host SQLite durable feature history (`CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`) persists bitemporal records and dead letters, without multi-replica support. |
| 3 | Two-stage RecSys funnel | **Implemented** | `TwoTowerRetriever` (normalized embeddings, exact cosine top-K, LogQ loss, cold-start fallback) → `TwoTowerMMoERanker` (DCNv2, 3 experts, MMoE gates, full-corpus IDCG) for offline/tests/benchmarks. The live `/v1/rank` handler uses a fast NumPy two-stage retrieval and causal rerank path backed by a verified NumPy serving artifact (built-in `0.2.0`; an optional `CAUSALSTREAM_MODEL_ARTIFACT_DIR` verifies the approved `.csmodel` artifact and fails closed 503 if missing/tampered), not the PyTorch network. Deterministic export of the PyTorch DCNv2-MMoE has tested NumPy parity, but `/v1/rank` does not serve that network. |
| 4 | Temperature scaling + IDCG + split conformal | **Implemented (extended baseline)** | Guo temperature scaling and full-corpus IDCG in the ranker; existing conformal forecasting tests still pass. |
| 5 | Causal DML + refutations + paired DR-OPE | **Implemented & tested; DRos two-model contract, Q-misspecification caveat** | Cross-fitted DML, Placebo/RCC/Subset gates, Qini/AUUC, IPS/SNIPS/DR-OPE/shrinkage DRos/Switch-DR, paired candidate-minus-baseline bootstrap differences on shared rows/clusters, ESS/ESS-fraction, top-row influence shares, segment diagnostics and optional segment-regression gate (missing/undersized/regressing segments fail closed), support/overlap and weight quantiles, clipping/shrinkage sensitivity, Bonferroni `n_comparisons`, configurable practical gain, overlap/action-coverage thresholds (default overlap ≥ 0.5, coverage ≥ 0.05), spillover `W` warning and cluster aggregation. Default gate requires paired arrays; scalar baseline is legacy/reporting only. Server-computed refutations override caller booleans, and `CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS=1` rejects caller-only booleans. Advisory slate IIPS/RIPS/Cascade-DR run through `POST /v1/ope/slate/evaluate`. The earlier DRos bias was caused by reusing one target-direct prediction vector as the logged-action Q; the runtime logger/export/API/Studio now use separate `target_predicted_rewards` and `logged_predicted_rewards` (with baseline equivalents), and the live report shows `input_contract: two_model`. Runtime `/v1/ope/logs` rows use joint ordered-slate propensities and exact target/baseline slate matching with `ope_eligible` flags (Studio loads only complete non-fallback slates), so conditional position propensities are never used alone; under randomized logging exact-slate overlap can be small and the gate fails closed. One-sided explicit payloads without a legacy vector return HTTP 422. The synthetic 9-scenario study records DRos oracle-Q bias approx. `-0.0012/+0.0004/-0.0013` (moderate/weak/very weak) but also `+0.0466` bias and `0.10` coverage under misspecified Q; DRos is not doubly robust and real-data validation is pending. See [`docs/OPE_EVALUATION.md`](docs/OPE_EVALUATION.md) and [`docs/SCIENTIFIC_VALIDATION_REPORT.md`](docs/SCIENTIFIC_VALIDATION_REPORT.md). |
| 6 | Public benchmark CLI + manifests + tests | **Implemented & run** | Synthetic default (CPU-safe CI), explicit `--dataset` choices `movielens_1m`, `criteo_uplift` and `obp`, plus `benchmarks/run_ope_validation.py` known-ground-truth OPE Monte Carlo with recorded artifact (`ope_validation_2026-12-24.json`); **423 tests** (1 skipped) in the current suite (historical passes: 412, 397, 255, original 6). Every output includes a manifest (git commit/dirty, UTC time, actual argv command, seed, sample size, dataset SHA/revision/source, config, model version, Python/platform/packages, split description) and an explicit status. Real dataset slices listed below are historical and were not rerun in the final pass. |
| 7 | Online exploration logger | **Implemented & tested** | LinUCB + Thompson Sampling contextual policies, finite positive per-position and joint slate propensities, bounded decision log, policy/version/config hash, eligible candidates, feature-contract hash, model version, serving artifact digest, separate per-item target-direct and logged-action predictions plus action matches, baseline equivalents, fallback flags and reward timestamps. Advisory slate OPE consumes explicit propensity/Q matrices through `/v1/ope/slate/evaluate`; automatic wiring from logged joint propensities is not implemented yet. |
| 8 | Multi-tenant auth, isolation, limits | **Implemented & tested** | SHA-256-hashed API keys shown once, tenant scopes, admin/read/rank/events/ope/features, token-bucket QPS, monthly event quota, usage meter. Redis cache keys are tenant-scoped. Immutable policy versions and approvals persist via an optional single-host SQLite snapshot (`CAUSALSTREAM_STATE_DB_PATH`); not a shared multi-writer database. |
| 9 | FastAPI serving endpoints | **Implemented & tested** | `/v1/rank`, `/v1/events`, `/v1/ope/evaluate`, `/v1/ope/slate/evaluate`, `/v1/rankers/versions`, `/v1/rankers/approve`, `/v1/features/*`, `/v1/rollout/*`, `/v1/keys`, `/healthz`; strict Pydantic schemas; timeout fallback and graceful degradation. |
| 10 | CausalStream Studio | **Implemented; browser-accepted** | Seven tabs (including Recommendations with rerank controls and catalog management in Features & Streams, and Methods & Retrieval) with connect screen, Recharts activity/latency charts, TanStack Table grids, OPE CI bars and rollout/key controls. Scope-aware gating hides/disables controls for read-only or non-ope keys. The Experiments tab can fill paired baseline arrays from logged baseline fields (or accept CSV), exposes practical-gain/support/weight/overlap/coverage/comparison settings, ESS/n, Switch-DR threshold and segment inputs, shows Switch-DR, influence shares, segment diagnostics, paired differences, support diagnostics and sensitivity grids, optional PBM counts, spillover `W`, causal JSON, an advisory slate OPE JSON panel and a Download evidence button. Rankers shows immutable policy-version provenance and pending-version approve/reject controls plus artifact/model-version/notes inputs. Rollout shows traffic health/SRM status. Cloud-browser acceptance on the release-candidate code covered all 7 Studio tabs and all 5 Ops tabs at 1440/768/390 px with zero body overflow and zero console/page errors, including rerank create/preview/evaluate, ranker approval, OPE log load/evaluate, read-only gating, rollout rollback/reset, kill-switch engage/release, audit filter/Details/JSON export, OpenLineage export, valid signed-bundle verification and tenant creation; see [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md), [`docs/FRONTEND_ACCEPTANCE_REPORT.md`](docs/FRONTEND_ACCEPTANCE_REPORT.md) and `docs/acceptance/release-candidate-20261224/`. Committed `frontend/e2e/acceptance.mjs` passes syntax check but was not run locally (Chromium system libraries missing); no accessibility/cross-browser audit exists. |
| 11 | Position-bias + spillover slate evaluation | **Implemented as diagnostics + advisory slate OPE; scoped** | OPE accepts an optional `position_bias` block (clicks/impressions by position) and reports examination propensities, raw/debiased CTR and IPW weights as a diagnostic; Studio exposes those inputs. PBM correction is not automatically applied to OPE reward weights. Slate-level IIPS/RIPS/Cascade-DR are implemented in `slate_ope.py` on explicit caller payloads and are advisory only; logged joint slate propensities are not consumed automatically yet. OPE warns when `W` has off-diagonal weight and switches to cluster-weighted point estimates and cluster bootstrap when `clusters` are supplied. `W` is not estimated from a graph, and cluster/switchback/two-sided experiment design is not implemented. |
| 12 | Redis + Parquet/Iceberg lakehouse | **Adapters implemented, scoped** | Tenant-scoped Redis online cache and Parquet offline reader/writer implemented. Iceberg adapter requires optional `pyiceberg` and raises a clear `IcebergUnavailable` error when absent. Point-in-time history is process-local memory, not a durable multi-replica feature store. |
| 13 | Separate Ops console, MFA, audit export | **Implemented, scoped** | Ops UI, separate `CAUSALSTREAM_OPS_API_KEY`, optional RFC 6238 TOTP (`CAUSALSTREAM_OPS_TOTP_SECRET`), JSON/CSV audit export with captured client IP, SHA-256 hash chain (`prev_hash`/`entry_hash`), optional append-only JSONL (`CAUSALSTREAM_AUDIT_LOG_PATH`) verified at startup with missing-file detection, `/v1/ops/audit/integrity`, `/v1/ops/audit/lineage` (OpenLineage-compatible audit projection with deterministic run ids and resource relationships; local export only), and `/v1/ops/evidence/verify` (raw `bundle_json` signature/binding verification). Optional SQLite state snapshot and HMAC-SHA256 evidence signing (rotation keyring) are available; signing is symmetric/application-managed, not KMS/asymmetric. Local JSONL is single-process only and cannot detect tail truncation or whole-file replacement without an external head anchor. Built-in SSO/passkeys are **not** implemented; put Ops behind an identity-aware proxy. |
| 14 | Auto-rollback + drift detection | **Implemented & tested** | PSI/ECE/CTR/p99 drift checks, alerts, rollback recommendations, automatic rollback on critical drift alerts during rank/event handling for canary/prod candidates, and rollout traffic-health/SRM diagnostics. Manual rollback and global/tenant kill switch are also available. |
| 15 | Helm/Terraform VPC + usage metering | **Templates implemented & statically validated; deploy not executed** | Helm chart for customer + internal Ops APIs (`helm lint` and `helm template` pass); Terraform creates VPC, public customer ALB, internal Ops ALB, ECS Fargate services, logs, circuit breakers and optional TLS (`terraform fmt -check`, `init -backend=false` and `validate` pass). `UsageMeter` reports billable units (`ranked_items_served + events_ingested + ope_evaluations`), not currency. No `terraform plan/apply` or cloud deployment ran here. |

---

## Verified Results

### How to Read These Tables

- **`SYNTHETIC`** means computed by the deterministic generator in `benchmarks/run_recsys_public_eval.py`.
- **`MEASURED`** means computed from a downloaded public dataset with the recorded revision/hash and seed.
- **`NOT_EXECUTED`** means not run here (or unsupported for that dataset and reported as such rather than filled with proxy numbers).
- Every new benchmark run writes a machine-readable `manifest` with git commit/dirty state, UTC timestamp, command, dataset, status, sample size, seed, split description, Python/platform/packages and a hardware note (record the physical CPU and load separately).
- **Current 2026-12-24 quality-pass results are in [`docs/QUALITY_BASELINE.md`](docs/QUALITY_BASELINE.md), [`docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md`](docs/RECOMMENDATION_BENCHMARK_RECONCILIATION.md) and [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md).** Corrected recommendation benchmark (seed 42, 60 users/120 items, full-truth IDCG): engine NDCG@10 **0.2222**, popularity 0.0356, cosine 0.1725; P50 28.81 ms. Canonical 5-seed temporal protocol: validation `engine_rank` 0.1702 vs cosine 0.1251 (+0.0450 [+0.0129, +0.0782]); locked final test `engine_rank` 0.2081, relevance-only 0.2309, cosine 0.1879, popularity 0.0408. Synthetic recsys evaluation (`benchmarks/results/recsys_synthetic.json`): ranking NDCG@10 0.2041 vs Stage-1 order 0.0740; retrieval recall@50 0.6219, recall@100 1.0. Research harness exp-004 (corrected metric): default 0.1917 vs cosine 0.1329; relevance-only 0.2218 (+0.0301 [+0.0047, +0.0551]). OPE validation rerun: `benchmarks/results/ope_validation_2026-12-24.json` (identical 9 scenarios).
- **The tables in this section dated 2026-12-23 are a historical snapshot and were not re-run in the 2026-12-24 pass.** They use different seeds/sizes and must not be mixed with the current numbers above. See [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md) for the evidence matrix and [`docs/OPE_EVALUATION.md`](docs/OPE_EVALUATION.md) for OPE assumptions.

### Historical 2026-12-23 synthetic public-eval snapshot (superseded, not rerun)

Command: `.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset synthetic --seed 42 --json-out /tmp/recsys-synthetic.json`
Provenance: `sample_size=8000` synthetic interactions, `seed=42`, `max_rows=30000`, `n_bootstrap=200`, dataset revision `synthetic-recrsys-v1:61f95ca096ade7a1`.

| Section | Metric | Result |
| :--- | :--- | :--- |
| Stage-1 retrieval (`SYNTHETIC`) | Recall@50 / Recall@100 / MRR@100 | **0.1313 / 0.2656 / 0.0447** (80 users, 350 catalog items, 0 cold-start fallbacks) |
| Stage-2 ranking (`SYNTHETIC`) | NDCG@10 vs cosine baseline | **0.0981 vs 0.0098** (40 users, Stage-1 top-100, full-corpus IDCG) |
| Calibration (`SYNTHETIC`) | ECE before → after temperature scaling | **0.3773 → 0.3207** (temperature 0.5636, 4,000 samples) |
| OPE (`SYNTHETIC`, n=2,000) | IPS / SNIPS / DR / DRos value | **0.7603 / 0.7546 / 0.7451 / 0.7201** |
| OPE spread (95% bootstrap CI) | IPS | std 0.0152 · CI [0.7288, 0.7876] |
| OPE spread (95% bootstrap CI) | SNIPS | std 0.0095 · CI [0.7358, 0.7707] |
| OPE spread (95% bootstrap CI) | DR-OPE | std 0.0102 · CI [0.7248, 0.7634] |
| OPE spread (95% bootstrap CI) | DRos | std 0.0088 · CI [0.7031, 0.7362] |
| OPE sample health | ESS / spillover warning | **ESS 1659.93** · no network-interference warning (off-diagonal weight 0) |
| Causal DML (`SYNTHETIC`, n=2,000) | ATE (true 1.8) / Placebo / RCC / Subset | **1.7956** / -0.0437 / 1.8105 / 1.7935 · `refutation_passed=true` |
| Uplift ranking (`SYNTHETIC`) | AUUC / Qini | **1.3916 / 0.1543** |

### Historical 2026-12-23 public dataset slices (not rerun in the 2026-12-24 pass)

| Dataset & revision | Sample / seed | MEASURED results | NOT_EXECUTED sections |
| :--- | :--- | :--- | :--- |
| **Open Bandit Dataset** `obd/random/all/all.csv` · sha256 `7168295b…812f1` | 5,000 held-out impressions (from `--max-rows 10000`), seed 42, 50 bootstrap resamples | OPE: IPS **0.00382** (std 0.00080, CI [0.00287, 0.00569]); SNIPS **0.00382** (std 0.00080, CI [0.00286, 0.00569]); DR **0.00362** (std 0.00080, CI [0.00266, 0.00549]); DRos **0.00367** (std 0.00072, CI [0.00281, 0.00537]); ESS **4996.19** | Retrieval, ranking, calibration, uplift: logs contain one logged action per impression, no catalog labels, propensities only planned for OPE comparison, no treatment labels. |
| **MovieLens-1M** `ml-1m.zip` · sha256 `a6898adb…54e20` | 100,000 parsed rating rows (first `--max-rows 100000`), seed 42 | Retrieval: Recall@50 **0.0140**, Recall@100 **0.0269**, MRR@100 **0.0395** (60 users, 2,893 catalog items). Ranking: NDCG@10 **0.00734 vs cosine 0.00611** (30 users). Calibration: ECE **0.4534 → 0.3848** (temperature 0.3292, 3,000 samples). | OPE (no logged behavior propensities), uplift (no treatment/outcome labels). This is an early prefix slice with sparse positives; absolute ranking quality is low and is not representative of the full 1M-rating dataset. |
| **Criteo Uplift v2.1** `criteo-research-uplift-v2.1.csv.gz` · sample sha256 `f541b5a3…978634` | 6,000 rows reservoir-sampled 50/50 by treatment arm across the full stream, seed 42 (3,000 treated / 3,000 control; outcome = visit) | Calibration: ECE **0.0109 → 0.0140** (temperature 0.8959, 1,500 test samples); **temperature scaling worsened ECE** on this slice, so this is not a calibration win. Uplift T-learner: AUUC **0.0076**, Qini **0.468**, estimated ATE **0.00275**, visit rate 0.0528 treated vs 0.0420 control. | Retrieval, ranking, OPE: user-level uplift data has no catalog or behavior propensities. The public file starts with ~5.57M treated-only rows, so the loader reads the full ~311MB stream once and draws a treatment-stratified reservoir; the sample's treated share (0.492) differs from the raw file. |

**What these results do not prove:** the synthetic numbers validate implementation behavior, not real-world quality. MovieLens is a sparse 100K-row prefix, OBP is a 5K-impression slice without known-policy-value coverage tests, and Criteo is a 6K-row sample without strong uplift baselines. None of these is `PRODUCTION VALIDATED` evidence, and no claim of full-dataset or production performance is made.

### C++20 Ring Verification (run this session)

| Check | Result |
| :--- | :--- |
| Release build tests (`ctest` / `./build-rel/test_ring`) | **5/5 passed** (always-on `CHECK` macro, not `assert`) |
| ASan + UBSan build tests (`ASAN_OPTIONS=detect_leaks=0 ./build-asan/test_ring`) | **5/5 passed** |
| ctypes bridge against `libcausal_ring_c.so` | Native library loaded; push/pop round-trip passed |
| Release benchmark (this VM) | SPSC **26.65 Mops/s** · 4P/4C MPMC lock-free **11.05 Mops/s** vs mutex **5.83 Mops/s** · mutex deque SPSC baseline **8.68 Mops/s** |

### Upstream Baseline vs Upgrade (different runs; not a controlled A/B)

The original repository README recorded the following baseline benchmarks. They were **not re-measured in this upgrade run** and use different datasets/splits than the new tables above, so do not subtract them from the new numbers as if they were a controlled comparison.

| Item | Historical upstream baseline (original README; not rerun here) | Upgrade verification in this run |
| :--- | :--- | :--- |
| Pytest suite | 6 tests | **423 passed at 88.83% branch coverage (1 skipped)** (historical passes: 412/89.01%, 397/88.93%, 255/88.41%). Coverage includes PIT fuzz, bitemporal knowledge cutoff, paired OPE gate, DRos/SNIPS/ESS, spillover clusters, bandits, tenant isolation, audit chain, SRM, slate IIPS/RIPS/Cascade-DR, policy versions/approvals, OpenLineage export, recommendation engine (including repetition suppression and weight renormalization), experimentation, durable ingestion/features and security controls) |
| Leakage defense (baseline data) | PIT RMSE 2.6664 vs leaky 8.5424 (-68.8% synthetic); NYC TLC 30K RMSE 2.5193 vs 5.7014 (-55.8%) | Existing PIT invariant preserved and fuzz-tested; new contract/TTL checks tested |
| Ranking / calibration (baseline data) | PyTorch DCNv2-MMoE NDCG@10 0.8342; ECE 0.3645 → 0.1279 | New two-stage synthetic NDCG@10 0.0981 vs cosine 0.0098; ECE 0.3773 → 0.3207; public MovieLens/Criteo results listed above |
| Causal / OPE (baseline data) | DML ATE 2.1152 (true 2.2); Zipfian DR-OPE std 0.1039 vs raw IPS 0.2123 (-51.1%) | New OPE estimators with bootstrap CIs + ESS + spillover gate; synthetic DRos std 0.0088 vs IPS 0.0152 |
| C++20 ingestion | 22.14 Mops/s SPSC, 14.40 Mops/s 4P/4C MPMC (upstream Linux CI) | 26.65 Mops/s SPSC, 11.05 Mops/s 4P/4C MPMC (this VM; different host and run) |
| Serving API / multi-tenancy / UIs | Not present | FastAPI Customer + Ops APIs, **423 tests at 88.83% branch coverage (1 skipped)**. Studio (7 tabs) and Ops (5 tabs) typecheck/build. Cloud-browser acceptance on the release-candidate code covered all Studio/Ops tabs and the functional flows in `docs/FINAL_RELEASE_REPORT.md` (rerank controls, ranker approval, OPE, key creation, rollback/reset, kill switch, audit/lineage exports, valid signed-bundle verification, tenant creation); the committed Playwright suite was not run locally, and deployment/cloud states remain unverified. See [`docs/PRODUCT_COMPLETION_MATRIX.md`](docs/PRODUCT_COMPLETION_MATRIX.md) and [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md) |
| Deploy templates | Not present | Historical release-hardening pass: Helm lint + template render pass (314 rendered lines); Terraform fmt/init/validate pass. Not rerun in 2026-12-23 or 2026-12-24 passes because tools are absent |

---

## Known Limits and Honest Scope Labels

**Implemented and verified by automated checks (2026-12-24 fresh run):** bitemporal PIT store and fuzz tests; feature contract hash/dependencies and TTL; retrieval/LogQ/cold-start/funnel; PyTorch MMoE offline training smoke; two-model paired IPS/SNIPS/DR/DRos/Switch-DR gate with ESS fraction, influence rows, segment safety, support diagnostics, sensitivity and spillover warning; deterministic `.csmodel` artifact export and PyTorch↔NumPy parity plus live serving artifact verification/rollback; OPE evidence bundles with optional HMAC signing, Ops verification and lineage export; advisory slate IIPS/RIPS/Cascade-DR; recommendation engine with catalog management, repetition suppression over positively consumed items and available-signal objective normalization (423 tests, 1 skipped, 88.83% branch coverage); experiment diagnostics; durable SQLite ingestion/feature history; immutable policy versions/approvals and optional single-host SQLite restart/corruption/concurrency tests; slate provenance logging and bandit propensities; tenant auth/scope isolation and bounded inputs; customer and Ops API routes; SRM traffic health; hash-chained audit with IP capture and optional JSONL persistence; C++ ring direct g++ build 5/5; frontend typecheck/build with split chunks; cloud-browser acceptance of Studio and Ops on 2026-12-24; synthetic known-ground-truth OPE study rerun 2026-12-24; synthetic recommendation and recsys benchmarks with manifests; historical public slices are not re-run in this pass and are not full-dataset evidence.

**Implemented but not fully verified here:** React UIs (typecheck/build pass; Studio and Ops passed cloud-browser acceptance on 2026-12-24 at 1440/390 px with zero body overflow and zero console/page errors; see [`docs/UI_ACCEPTANCE_REPORT.md`](docs/UI_ACCEPTANCE_REPORT.md). Committed `frontend/e2e/acceptance.mjs` passes syntax check but was not run locally because Chromium lacks `libglib-2.0.so.0`; no accessibility or Firefox/WebKit audit; on the final code the cloud browser verified all 7 Studio tabs, all 5 Ops tabs and the functional flows in [`docs/FINAL_RELEASE_REPORT.md`](docs/FINAL_RELEASE_REPORT.md), including valid signed-bundle verification, tenant creation, kill switch, audit/lineage exports, evidence and rerank controls; network-error/Retry was verified in the prior redesign pass only); Dockerfile (Docker is not installed here, so `docker build` is `NOT_EXECUTED`); Helm chart (`helm lint` and `helm template` passed in a historical pass with Helm v3.16.4, but no cluster install ran and it was not rerun in this pass); Terraform stack (`terraform fmt -check`, `init -backend=false` and `validate` passed in a historical pass with Terraform v1.9.8; no credentials, not rerun in this pass, and `plan`/`apply`/cloud deployment are `NOT_EXECUTED`).

**Known architecture limits (not hidden):**
- `PlatformState` (tenants, keys, catalog, policies/versions/approvals, rollout, OPE reports, audit) is process-local memory. An optional single-host SQLite WAL snapshot (`CAUSALSTREAM_STATE_DB_PATH`) restores selected control-plane data with checksum/revision/integrity checks across restart, and audit entries can optionally append to a local fsynced JSONL file via `CAUSALSTREAM_AUDIT_LOG_PATH`; neither shares live mutations across replicas; exploration buffers/bandits are not persisted, while durable feature history is an optional separate SQLite store (`CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`). A failed persistence write does not roll back the in-memory mutation. Redis only caches online feature values under tenant-scoped keys. Running customer and Ops APIs as separate processes or multiple replicas does not share mutations. A shared transactional control-plane backend with row-level tenant isolation is not implemented.
- Iceberg requires optional `pyiceberg`; live managed Redis/Iceberg integration was not run here. The PIT history itself is in memory. Serving reconciles the online cache with newer local memory and clears the degraded flag after recovery; if neither path has a record, it fails safe.
- Caller-supplied refutation booleans are an attestation path for trusted callers. Use `CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS=1` to require server-computed DML refutations on `causal_data`.
- The default promotion gate requires paired baseline arrays (`baseline_predicted_rewards`, `baseline_action_match`); a scalar baseline is reporting/legacy only and fails closed. It also requires target overlap fraction ≥ `min_overlap_fraction` (default 0.5) and action coverage ≥ `min_action_coverage` (default 0.05), alongside support-violation and weight caps. These thresholds are conservative and configurable; paired intervals depend on logged overlap and are not valid outside the logged support region. ESS is a configurable diagnostic, not a safety guarantee.
- PBM examination estimates are reported as a diagnostic; they are not folded into OPE reward weights automatically. The logger records per-position and joint slate propensities, but automatic slate OPE from logged joint propensities is not wired; advisory slate IIPS/RIPS/Cascade-DR are implemented on explicit caller matrices and verified in the browser. Switch-DR and two-model DRos are implemented; the synthetic known-ground-truth study was rerun in the 2026-12-24 pass with identical scenarios in `benchmarks/results/ope_validation_2026-12-24.json` (historical: `ope_validation_2026-12-23.json`), but full real-data (OBD) validation, MRDR and PBM-integrated OPE are not implemented. Segment safety is a point-estimate heuristic without per-segment confidence intervals (cluster-weighted segments renormalize row weights per segment); SRM is diagnostic, not an automatic rollback rule, and request-level counts assume independent requests (repeated users can skew the test). `W` is caller-supplied, not learned from a graph; cluster/switchback/two-sided experiment design is not implemented.
- Bitemporal reads default `knowledge_ts` to the current wall clock and never reveal a record before its `available_at`; pass an earlier `knowledge_ts` to replay a historical decision. Feature history is memory-resident by default; optional single-host SQLite durable feature history (`CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`) provides bitemporal persistence and dead letters, but there is no multi-replica feature store or distributed timeline. Parquet is a helper store. Serving uses the NumPy reranker, not the PyTorch model. Local deterministic `.csmodel` artifacts are digest-verified with optional rollback to the baseline version/artifact; there is no shared artifact registry/object store, KMS attestation, ONNX export or arbitrary-layer equivalence.
- Serving uses exact cosine retrieval and a fast numpy rerank; no ANN index library, TorchRec sharding, ONNX or Triton runtime is included. PyTorch MMoE is used offline, in tests and benchmarks.
- No Kafka/Flink/Redpanda consumer, outbound webhook delivery or shared multi-writer stream is included. Local SQLite durable ingestion does include a dead-letter queue and idempotent replay (`/v1/ingestion/dead-letters`, `/v1/ingestion/replay`); feature ingestion is webhook/REST and exploration rewards arrive through `/v1/events`.
- No built-in SSO/RBAC/SCIM or key rotation; Ops relies on an identity-aware proxy in front of its own key + optional TOTP. Client IP capture trusts `X-Forwarded-For` only when `CAUSALSTREAM_TRUST_PROXY_HEADERS=1`; do not enable it without a trusted proxy. The local audit hash chain is tamper-evident only where an attacker cannot rewrite both the file and its verifier; deleting an initialized file is detected as invalid, but tail truncation or whole-file replacement needs an external head anchor/key, and the file must not be shared by customer and Ops processes without locking. An external immutable store is still required for enterprise retention. No encrypted PII-at-rest layer is implemented for an external database or lakehouse.
- `UsageMeter` reports billable units, not currency invoices. No pricing or payment provider is integrated.
- No production load test was run; `<20 ms p99` is a documented SLO and drift/rollout guardrail, not a measured fleet guarantee.

### Explicit `NOT_EXECUTED` List for This Run

- `docker build` / container runtime test (Docker unavailable in this environment).
- `helm install` into a live Kubernetes cluster (chart was linted and rendered locally only).
- `terraform plan` / `apply` and a live AWS deployment (Terraform validated locally with `init -backend=false`; no AWS credentials or remote state were used).
- Live managed Redis, Parquet-on-S3 and Iceberg catalog integration tests (adapter unit tests only; external services not provisioned).
- Full-dataset OPE accuracy/CI-coverage validation (synthetic known-ground-truth item+slate validation reran on 2026-12-24; see `benchmarks/results/ope_validation_2026-12-24.json` and `benchmarks/results/ope_validation_2026-12-23.json`), full MovieLens-1M/Criteo training, strong retrieval/uplift baselines, MRDR, and automatic slate OPE from logged joint propensities.
- Fresh public-dataset runs: the 2026-12-24 pass ran synthetic datasets only; public slices in this README are historical.
- Live 21st.dev component search/fetch (`TWENTYFIRST_TOKEN` absent); only offline design context and check were used.
- Remote GitHub Actions execution from this branch (the branch has not been pushed) and any cloud/cluster deployment.
- Full MovieLens-1M training (ran on the first 100,000 rating rows), full Criteo Uplift training (ran on a 6,000-row stratified reservoir sample), and full Open Bandit run (ran 5,000 held-out impressions).
- Local execution of committed `frontend/e2e/acceptance.mjs` (Chromium system library missing); accessibility audit and Firefox/WebKit coverage. Cloud-browser Playwright acceptance did run on 2026-12-24 and in earlier passes at 1440/390 px for Studio and Ops workflows; screenshots and downloads are in `docs/acceptance/` with results in [`docs/UI_ACCEPTANCE_REPORT.md`](docs/UI_ACCEPTANCE_REPORT.md). Valid signed-bundle verification and network-error/Retry were not re-run on the final code.
- Production-scale latency/load testing for the `<20 ms p99` SLO.
- Real SSO/passkey flow, SOC 2 audit, Kafka/Flink stream ingestion, outbound webhooks and external durable queues (local SQLite DLQ/replay exists).
- The upstream NYC TLC benchmark and original benchmark numbers were not re-executed in this upgrade run.

---

## Quickstart

### 1. Python environment

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# CPU PyTorch is needed for the neural ranker tests/benchmarks:
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
# Optional durable adapters:
# .venv/bin/pip install -e ".[scale]"
```

### Final-upgrade customer demo and guided workflow

```bash
# Synthetic end-to-end lifecycle: features -> catalog/events -> preview/rank
# decision records -> slate comparison -> synthetic OPE + explanation -> approval
# -> safe rollout -> outcomes/audit. Exit 0 required.
.venv/bin/python research/demo/run_customer_demo.py \
  --output-dir docs/acceptance/final-upgrade-20261225
```

See `docs/acceptance/final-upgrade-20261225/CUSTOMER_DEMO_GUIDE.md` for the
guided walkthrough, `API_DEVELOPER_QUICKSTART.md` for the new feature
lifecycle, `decision_record`, `long_tail` and `evidence_source`/`explanation`
API fields, and `docs/API_REFERENCE.md` for exact route behavior.

### 2. Configure environment (never commit real secrets)

```bash
export CAUSALSTREAM_OPS_API_KEY='choose-an-ops-key-8plus-chars'
export CAUSALSTREAM_API_KEYS='acme:choose-an-acme-key-8plus-chars'
# Optional:
export CAUSALSTREAM_OPS_TOTP_SECRET=''            # Base32 secret enables TOTP MFA
export CAUSALSTREAM_REDIS_URL=''                   # e.g. redis://127.0.0.1:6379/0
export CAUSALSTREAM_RANK_TIMEOUT_MS=20
export CAUSALSTREAM_AUDIT_LOG_PATH=''           # optional append-only fsynced audit JSONL (single host)
export CAUSALSTREAM_TRUST_PROXY_HEADERS=0         # set 1 only behind a trusted proxy for X-Forwarded-For
export CAUSALSTREAM_REQUIRE_POLICY_APPROVAL=0     # set 1 to require approved current baseline/candidate versions in the gate
export CAUSALSTREAM_CORS_ORIGINS='http://localhost:5173'
export CAUSALSTREAM_OPS_CORS_ORIGINS='http://localhost:5174'
```

### 3. Run the two APIs

```bash
# Customer API on :8000 (use your tenant key from CAUSALSTREAM_API_KEYS)
.venv/bin/uvicorn causal_stream.api:app --host 0.0.0.0 --port 8000

# Internal Ops API on :8001 (requires CAUSALSTREAM_OPS_API_KEY; separate credentials)
.venv/bin/uvicorn causal_stream.internal_api:create_app --factory --host 0.0.0.0 --port 8001
```

> In-memory control-plane caveat: these two Uvicorn processes do not share mutations. Run them with a shared external state backend (not included) or use the test/app-factory pattern with one shared `PlatformState` when you need live cross-surface visibility.

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/v1/overview -H "X-API-Key: $CAUSALSTREAM_ACME_KEY"
curl -s http://127.0.0.1:8001/v1/ops/health -H "X-Ops-Key: $CAUSALSTREAM_OPS_API_KEY"
```

### 4. Run the frontends

```bash
# Studio: http://localhost:5173  (Vite proxies /api → http://127.0.0.1:8000)
cd frontend && npm ci && npm run dev

# Ops: http://localhost:5174     (Vite proxies /ops-api → http://127.0.0.1:8001)
cd frontend-ops && npm ci && npm run dev
```

Studio connects with the API base URL (`/api`) and a tenant key. Ops connects with `/ops-api`, the staff ops key, and a TOTP code when the server has `CAUSALSTREAM_OPS_TOTP_SECRET` set. Build with `npm run build`; each produces a static `dist/` SPA.

### 5. Tests, lint, C++ and benchmarks

```bash
uv lock --check
.venv/bin/ruff check src tests benchmarks
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy src/causal_stream
.venv/bin/bandit -r src/ -ll
.venv/bin/python -m pytest -q --cov=causal_stream --cov-report=term-missing

# Synthetic benchmark (CPU-safe CI default)
.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --n-bootstrap 25 --seed 7 --json-out /tmp/recsys.json

# Known-ground-truth OPE Monte Carlo (fast smoke defaults; recorded study uses 100 replications)
.venv/bin/python benchmarks/run_ope_validation.py --json-out /tmp/ope_validation.json

# Real public datasets only when explicitly requested (heavy; network required)
.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset obp --max-rows 10000 --n-bootstrap 50 --seed 42
.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset movielens_1m --max-rows 100000 --n-bootstrap 50 --seed 42
.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset criteo_uplift --max-rows 6000 --n-bootstrap 50 --seed 42

# C++20 build, tests and sanitizer run (cmake is available from pip in .venv)
.venv/bin/cmake -S cpp_engine -B build-rel -DCMAKE_BUILD_TYPE=Release
.venv/bin/cmake --build build-rel -j
ctest --test-dir build-rel --output-on-failure
./build-rel/bench_ring
.venv/bin/cmake -S cpp_engine -B build-asan -DENABLE_SANITIZERS=ON
.venv/bin/cmake --build build-asan -j
ASAN_OPTIONS=detect_leaks=0 ./build-asan/test_ring
```

CI runs these checks in six jobs in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (lint/types/lock/SAST, Python tests and benchmarks with the 85% branch coverage gate, Studio and Ops builds, C++ ASan/UBSan and Release, Helm/Terraform validation, and Docker image building plus an import smoke test for the customer API, Ops API and native C++ bridge). The workflow uses read-only permissions, SHA-pinned action versions with version comments, pinned uv 0.14.0/Node 24/Python 3.12/Helm/Terraform versions, concurrency cancellation and timeouts. Dependabot covers `uv`, both npm apps, GitHub Actions, Docker and Terraform; see [`.github/dependabot.yml`](.github/dependabot.yml).

### 6. Deployment templates

- **Docker:** `docker build -t causalstream:0.2.0 .` (API image with native C++ ring; build the frontends separately as static SPAs).
- **Helm:** `deploy/helm/causalstream/` deploys separate customer and Ops API deployments/ingresses from an existing secret. See [`deploy/helm/causalstream/README.md`](deploy/helm/causalstream/README.md).
- **Terraform (AWS VPC):** `deploy/terraform/` creates a VPC, public customer ALB, internal Ops ALB, ECS Fargate services, logs, circuit breakers and optional TLS. See [`deploy/terraform/README.md`](deploy/terraform/README.md).

---

## API and Environment Reference

| Endpoint | Method | Scope | Purpose |
| :--- | :--- | :--- | :--- |
| `/healthz` | GET | none | Liveness for customer API (`/healthz` on Ops returns service health too) |
| `/v1/overview` | GET | `read` | Tenant KPI strip, activity series, rollout, drift, alerts, last OPE |
| `/v1/features`, `/v1/features/contract`, `/v1/features/events`, `/v1/features/query` | GET / POST | `read` / `features` | Contract binding, feature ingestion, as-of/serving reads |
| `/v1/catalog/items`, `/v1/rankers`, `/v1/rankers/versions`, `/v1/rankers/approve` | GET / POST | `read` / `admin` | Catalog upsert, immutable baseline/candidate policy version registration, version history, pending-version approve/reject |
| `/v1/rank` | POST | `rank` | Two-stage retrieval + rerank, exploration, fallback, drift guardrail |
| `/v1/events` | POST | `events` | Impression/click/conversion/purchase/skip events joined to logged decisions |
| `/v1/ope/logs`, `/v1/ope/evaluate`, `/v1/ope/history`, `/v1/ope/reports/{report_id}/evidence`, `/v1/ope/slate/evaluate` | GET / POST | `ope` | Exploration logs, item-level OPE + causal gate, stored reports, evidence bundle, advisory slate IIPS/RIPS/Cascade-DR |
| `/v1/rollout`, `/v1/rollout/advance`, `/v1/rollout/rollback`, `/v1/rollout/reset` | GET / POST | `read` / `admin` | Shadow-first state machine and instant rollback |
| `/v1/keys`, `/v1/keys/{key_id}` | GET / POST / DELETE | `admin` | Scoped tenant key lifecycle (secret shown once) |
| `/v1/ops/health`, `/v1/ops/tenants`, `/v1/ops/tenants/{id}`, `/v1/ops/tenants/{id}/rollback` | GET / POST | Ops key (+ TOTP) | Fleet health, tenant list/detail, forced rollback |
| `/v1/ops/tenants`, `/v1/ops/kill-switch`, `/v1/ops/audit`, `/v1/ops/audit/integrity`, `/v1/ops/audit/outbox`, `/v1/ops/audit/outbox/retry`, `/v1/ops/audit/lineage`, `/v1/ops/evidence/verify` | POST / POST / GET | Ops key (+ TOTP) | Tenant creation, global/tenant kill switch, audit JSON/CSV export, audit hash-chain verification, tenant-audit mirror outbox status/retry with dead-letter replay, OpenLineage-compatible audit projection, evidence signature/binding verification (raw `bundle_json` or legacy `bundle`, 5 MB cap, audited) |

| Environment variable | Used by | Meaning |
| :--- | :--- | :--- |
| `CAUSALSTREAM_API_KEYS` | Customer | `tenant:key` pairs, comma-separated (keys min 8 chars), bootstraps tenants/keys |
| `CAUSALSTREAM_TENANTS_JSON` | Customer | Optional JSON tenant definitions (regions, quotas, QPS, storage) |
| `CAUSALSTREAM_OPS_API_KEY` | Ops | Required staff key, min 8 chars; never accepted on the customer API |
| `CAUSALSTREAM_OPS_TOTP_SECRET` | Ops | Optional Base32 TOTP secret; when set, `X-Ops-TOTP` is required |
| `CAUSALSTREAM_REDIS_URL` | Both | Optional Redis online feature cache; failure marks online store degraded |
| `CAUSALSTREAM_RANK_TIMEOUT_MS` | Customer | Per-request ranking timeout budget (default 20 ms) with fallback |
| `CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS` | Both | Set to `1`/`true` to reject caller-supplied refutation booleans; promotion then requires server-computed DML on `causal_data` |
| `CAUSALSTREAM_REQUIRE_POLICY_APPROVAL` | Customer | Set to `1`/`true` to add a fail-closed `policy_approval` gate check: current baseline and candidate versions must both be approved |
| `CAUSALSTREAM_STATE_DB_PATH` | Both | Optional single-host SQLite WAL control-plane snapshot with checksum/revision checks and startup restore of tenants, keys, policies/versions/approvals, rollout, OPE reports and audit chain. Not a shared multi-writer database; feature history/exploration buffers/bandits are not persisted |
| `CAUSALSTREAM_MODEL_ARTIFACT_DIR` | Both | Optional directory of deterministic `.csmodel` serving artifacts keyed by artifact digest. When set, approval verifies the version's artifact (HTTP 422 on failure), `/v1/rank` fails closed with HTTP 503 if missing/tampered, and rollback restores the baseline version/artifact |
| `CAUSALSTREAM_EVIDENCE_SIGNING_KEY` / `CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID` | Customer | Optional HMAC-SHA256 evidence signing key (min 16 chars) and key id. Unset leaves evidence bundles unsigned; signing is symmetric/application-managed, not KMS/asymmetric |
| `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS` | Ops | Optional JSON `{"key_id":"secret",...}` keyring for verifying bundles signed with rotated-out keys; active signing key is included automatically |
| `CAUSALSTREAM_AUDIT_LOG_PATH` | Both | Optional append-only audit JSONL path; each entry is fsynced and the chain is verified at startup (tampered files fail startup; deleting an active file is reported invalid). Use one owning process only; not for shared customer/Ops processes |
| `CAUSALSTREAM_AUDIT_OUTBOX_DB_PATH` | Both | Optional SQLite outbox path for the tenant-audit PostgreSQL RLS mirror (defaults to `<state_db_path>.audit_outbox.sqlite3` with SQLite state; process-memory otherwise). Pending/dead/unpersisted rows fail closed for tenant-scoped audit reads and readiness. Unpersisted gaps are stored in the state snapshot so they survive restart; direct fallback is used only when no pending/dead/older-gap row exists; delivered rows are pruned with 10,000-row / 7-day defaults |
| `CAUSALSTREAM_TRUST_PROXY_HEADERS` | Both | Set to `1`/`true` to capture the first `X-Forwarded-For` hop as audit client IP; only enable behind a trusted proxy |
| `CAUSALSTREAM_CORS_ORIGINS` / `CAUSALSTREAM_OPS_CORS_ORIGINS` | Customer / Ops | Comma-separated browser origins |
| `VITE_API_PROXY_TARGET` / `VITE_OPS_PROXY_TARGET` | Frontend dev/preview | Override Vite proxy targets (defaults `:8000` and `:8001`) |
| `VITE_ALLOWED_HOSTS` | Frontend dev/preview | Optional comma-separated hostnames allowed by Vite when serving through a preview/forwarding hostname; strict by default |

Security properties: keys are stored and compared as SHA-256 hashes with constant-time comparison; revoked-key resurrection races and replay-at-quota defects are fixed; cross-tenant claims are rejected; Ops uses separate credentials and is isolated from customer auth; OPE/causal inputs are bounded; audit exports include actor, action, tenant, resource, detail and captured client IP, and JSON audit entries carry `prev_hash` / `entry_hash` chain fields with optional local JSONL persistence, `/v1/ops/audit/integrity` and OpenLineage relationship projection; evidence bundles can be HMAC-SHA256 signed and verified in Ops; no secrets are committed in the repository or chart values.

---

## Documentation Index

- **Handoff (what was built, hardening changes, gaps and next steps):** [`HANDOFF.md`](HANDOFF.md)
- **OPE research note (formulas, gate rules, assumptions and limits):** [`docs/OPE_EVALUATION.md`](docs/OPE_EVALUATION.md)
- **Market gap analysis and roadmap (verified sources, gap matrix, priorities):** [`docs/GAP_ANALYSIS.md`](docs/GAP_ANALYSIS.md)
- **External references and product research (32 reference reviews, 12-product design benchmark, dependency and methodology traceability):** [`docs/EXTERNAL_REFERENCES_AND_RESEARCH.md`](docs/EXTERNAL_REFERENCES_AND_RESEARCH.md)
- **Release readiness (current status matrix, evidence, unresolved P0/P1/P2 and recommendation):** [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md)
- **Scientific validation report (DRos fix, item/slate bias/coverage study, assumptions and limits):** [`docs/SCIENTIFIC_VALIDATION_REPORT.md`](docs/SCIENTIFIC_VALIDATION_REPORT.md)
- **Security and tenant-isolation report:** [`docs/SECURITY_TENANT_ISOLATION_REPORT.md`](docs/SECURITY_TENANT_ISOLATION_REPORT.md)
- **Model-serving parity report:** [`docs/MODEL_SERVING_PARITY_REPORT.md`](docs/MODEL_SERVING_PARITY_REPORT.md)
- **Governance and durability report:** [`docs/GOVERNANCE_DURABILITY_REPORT.md`](docs/GOVERNANCE_DURABILITY_REPORT.md)
- **Lineage and evidence integrity report:** [`docs/LINEAGE_EVIDENCE_REPORT.md`](docs/LINEAGE_EVIDENCE_REPORT.md)
- **UI acceptance report and artifacts (browser flows, screenshots, downloads):** [`docs/UI_ACCEPTANCE_REPORT.md`](docs/UI_ACCEPTANCE_REPORT.md)
- **Contributing guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **Security policy:** [`SECURITY.md`](SECURITY.md) · **Agent/repo instructions:** [`AGENTS.md`](AGENTS.md)
- **Research Paper:** [`docs/PAPER.md`](docs/PAPER.md) · [`docs/paper.tex`](docs/paper.tex)
- **Architecture Decision Records:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Required release docs (2026-12-24):** [`PRODUCT_SPECIFICATION.md`](docs/PRODUCT_SPECIFICATION.md) · [`PRODUCT_COMPLETION_MATRIX.md`](docs/PRODUCT_COMPLETION_MATRIX.md) · [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`ARCHITECTURE_DECISIONS.md`](docs/ARCHITECTURE_DECISIONS.md) · [`SCIENTIFIC_VALIDATION.md`](docs/SCIENTIFIC_VALIDATION.md) · [`BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) · [`SECURITY_ASSESSMENT.md`](docs/SECURITY_ASSESSMENT.md) · [`DATA_AND_FEATURE_GOVERNANCE.md`](docs/DATA_AND_FEATURE_GOVERNANCE.md) · [`MODEL_AND_POLICY_GOVERNANCE.md`](docs/MODEL_AND_POLICY_GOVERNANCE.md) · [`LINEAGE_AND_EVIDENCE.md`](docs/LINEAGE_AND_EVIDENCE.md) · [`API_REFERENCE.md`](docs/API_REFERENCE.md) · [`CUSTOMER_ONBOARDING.md`](docs/CUSTOMER_ONBOARDING.md) · [`USER_GUIDE.md`](docs/USER_GUIDE.md) · [`OPERATIONS_RUNBOOK.md`](docs/OPERATIONS_RUNBOOK.md) · [`INCIDENT_RESPONSE.md`](docs/INCIDENT_RESPONSE.md) · [`DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md) · [`RELEASE_READINESS.md`](docs/RELEASE_READINESS.md) · [`KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) · [`EXTERNAL_REFERENCES_AND_RESEARCH.md`](docs/EXTERNAL_REFERENCES_AND_RESEARCH.md)
- **Research harness (isolated):** [`research/autoresearch/`](research/autoresearch/) — `program.md`, `results.tsv`, baseline config, manifests and accepted/rejected summary
- **Benchmark scripts:** [`benchmarks/run_recsys_public_eval.py`](benchmarks/run_recsys_public_eval.py) · [`benchmarks/run_recommendation_bench.py`](benchmarks/run_recommendation_bench.py) · [`benchmarks/run_ope_validation.py`](benchmarks/run_ope_validation.py) · recorded OPE validation artifact [`benchmarks/results/ope_validation_2026-12-24.json`](benchmarks/results/ope_validation_2026-12-24.json) (historical: [`ope_validation_2026-12-23.json`](benchmarks/results/ope_validation_2026-12-23.json))
- **Helm chart:** [`deploy/helm/causalstream/`](deploy/helm/causalstream/) · **Terraform stack:** [`deploy/terraform/`](deploy/terraform/)
- **Frontends:** [`frontend/`](frontend/) (Studio) · [`frontend-ops/`](frontend-ops/) (Ops)
- **Milestone notes:** [`001 Spatial DML & C++20`](docs/lab-updates/001-v0.1-spatial-dml-and-cpp20.md) · [`002 MMoE Calibration & IDCG Fix`](docs/lab-updates/002-v0.2-mmoe-calibration-and-asan.md)

## Real-data benchmark and reproducibility program (2026-12-24)

- **Dataset registry, checksums and licenses:** [`research/datasets/registry.yaml`](research/datasets/registry.yaml) · [`DATASET_CATALOG.md`](research/datasets/DATASET_CATALOG.md) · [`DATASET_LICENSES.md`](research/datasets/DATASET_LICENSES.md) · [`DATASET_ACQUISITION.md`](research/datasets/DATASET_ACQUISITION.md) · per-dataset manifests in `research/datasets/manifests/`
- **Benchmark matrix and protocols:** [`research/benchmarks/BENCHMARK_MATRIX.md`](research/benchmarks/BENCHMARK_MATRIX.md)
- **Research toolkit (isolated from the runtime):** `research/benchmarks/csbench/` — clustered/seed-aware statistics, leakage checks, content-addressed global final-test ledger (`research/manifests/final_test_ledger.json`), immutable experiment manifests, a POSIX-locked ledger writer, and a shared engine bridge for the real CausalStream recommender. Unit tests: `.venv/bin/python -m pytest -q research/benchmarks/csbench/tests_core.py` (10 passed, including three concurrent final writers). Independent artifact verifier: `.venv/bin/python research/benchmarks/verify_artifacts.py` (recomputes the ledger chain, artifact canonical hashes, receipts, dataset file hashes and manifest code hashes).
- **Runners (real data only):** `run_lastfm.py`, `run_movielens.py`, `run_kuairec.py`, `run_amazon.py`, `run_cross_category.py`, `run_open_bandit.py`, `run_criteo.py`; reports are regenerated from frozen artifacts by `build_reports.py`.
- **Reports:** [`COMPETITIVE_BENCHMARK_REPORT.md`](docs/COMPETITIVE_BENCHMARK_REPORT.md) · [`PUBLICATION_REPRODUCIBILITY_REPORT.md`](docs/PUBLICATION_REPRODUCIBILITY_REPORT.md) · [`DATASET_COVERAGE_REPORT.md`](docs/DATASET_COVERAGE_REPORT.md) · [`MULTI_DOMAIN_GENERALIZATION.md`](docs/MULTI_DOMAIN_GENERALIZATION.md) · [`INDUSTRY_BENCHMARK_POSITIONING.md`](docs/INDUSTRY_BENCHMARK_POSITIONING.md)
- **Autoresearch real-data adapter:** [`research/autoresearch/REAL_DATA_ADAPTER.md`](research/autoresearch/REAL_DATA_ADAPTER.md) and `real_data_gate.py` (refuses protected final-test artifacts).
- **Frontends:** Studio and Ops now include a keyboard command palette (`Cmd/Ctrl+K`), tab shortcuts (`Cmd/Ctrl+1..n`), a visible Commands trigger, "Reload current view" actions, and offline/API-failure banners with retry. See [`docs/FRONTEND_ACCEPTANCE_REPORT.md`](docs/FRONTEND_ACCEPTANCE_REPORT.md).
- **Claim boundary:** evidence categories A-E are kept separate. Results are mixed and dataset-dependent; the program does not claim superiority over published state of the art, FAANG or top labs. Raw data stays in gitignored `research/cache/`; MovieLens, Amazon, Criteo and other flagged datasets are research-only and carry no commercial-claim permission.

## Advanced recommendation, retrieval, causal AI and research engine upgrade (2026-12-24)

- **Runtime additions:** versioned retrieval index artifact and pluggable exact/FAISS embedding backends, RRF fusion (duplicate ids within one source ignored after first occurrence), optional retrieval-index sources in the engine, tenant index registration/persistence (`PlatformState.set_retrieval_index`, `load_retrieval_index`), four configurable repetition policies, a 49-entry method registry (`GET /v1/methods`, `GET /v1/ops/methods`), retrieval health endpoints (`GET /v1/recommendations/retrieval/status`, `GET /v1/ops/retrieval`), and the Studio "Methods & Retrieval" and Ops "Models & Indices" tabs. Repetition, freshness and diversity settings are configured in Studio's Recommendations form and through the recommendation-experience API; the Methods & Retrieval tab lists supported repetition policies read-only. Tests: `.venv/bin/python -m pytest -q tests/test_advanced_platform.py`.
- **Research harness (isolated, optional extras):** `research/requirements-optional.txt` (faiss-cpu, lightgbm, scikit-learn, scipy, obp) is not part of `pyproject.toml`; adapters live in `research/benchmarks/csbench/advanced_models.py`; validation runners are `run_movielens_upgrade.py`, `run_kuairec_upgrade.py`, `run_causal_reference.py`, `bench_serving.py`, `bench_features.py`. All new model-quality runs are validation-only and leave the final-test ledger unchanged.
- **Ten upgrade reports:** [`ADVANCED_RECOMMENDATION_ARCHITECTURE.md`](docs/ADVANCED_RECOMMENDATION_ARCHITECTURE.md) · [`OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md`](docs/OPEN_SOURCE_TECHNOLOGY_ASSESSMENT.md) · [`RETRIEVAL_ENGINE_EVALUATION.md`](docs/RETRIEVAL_ENGINE_EVALUATION.md) · [`RANKING_MODEL_COMPARISON.md`](docs/RANKING_MODEL_COMPARISON.md) · [`SEQUENTIAL_RECOMMENDATION_REPORT.md`](docs/SEQUENTIAL_RECOMMENDATION_REPORT.md) · [`SLATE_OPTIMIZATION_REPORT.md`](docs/SLATE_OPTIMIZATION_REPORT.md) · [`CAUSAL_METHODS_VALIDATION.md`](docs/CAUSAL_METHODS_VALIDATION.md) · [`FEATURE_INFRASTRUCTURE_ASSESSMENT.md`](docs/FEATURE_INFRASTRUCTURE_ASSESSMENT.md) · [`RECOMMENDATION_SERVING_BENCHMARK.md`](docs/RECOMMENDATION_SERVING_BENCHMARK.md) · [`INTEGRATION_AND_DEPENDENCY_REGISTER.md`](docs/INTEGRATION_AND_DEPENDENCY_REGISTER.md). Generated from measured JSON by `research/benchmarks/build_advanced_reports.py`.
- **Disclosed defect:** the frozen research `csbench.models.ItemKNN` applies extra inverse-degree weighting (not true cosine); old artifacts were preserved and upgrade tables use corrected cosine KNN. `verify_artifacts.py` records disclosed code drift for `src/causal_stream/recommendation.py` in the 16 frozen manifests and for the additive `importance_weighted_policy_value` helper in `src/causal_stream/recsys_ranker.py` in the two frozen Open Bandit manifests; the verifier passes with these expected entries and no failures.
- **Experiment register:** [`research/experiments/UPGRADE_VALIDATION_REGISTER.md`](research/experiments/UPGRADE_VALIDATION_REGISTER.md) lists each validation experiment with hypothesis, baseline, controlled change, split, seed, runtime, metrics, CI availability, keep/discard decision and `results.json` hash.
- **Serving finding:** on the 87,585-item MovieLens genre matrix, vectorised exact NumPy search measured 1.89 ms/query; FAISS flat (2.53 ms) matched tie-aware recall but was not faster, and default HNSW/IVF had low tie-aware recall. Exact NumPy stays the default; FAISS remains optional. End-to-end engine p50 was 0.54-0.65 s, dominated by per-call Python work over the catalog (open serving task).
- **Causal and feature evidence:** the OBD validation comparison now executes runtime `recsys_ranker` estimators (IPS, SNIPS, DR, DRos lambda 10) against Open Bandit Pipeline 0.4.1: max abs difference 4.67e-5, bounded by the 4-decimal rounding of the runtime DR helper (IPS/SNIPS/DRos agree to floating point). A synthetic in-process feature PIT microbenchmark (`bench_features.py`, 2,000 events, 1,000 reads) measured p50 0.025 ms / p95 0.040 ms / p99 0.099 ms with 0 future leaks and 0 latest-event mismatches; it is not an HTTP or external-store measurement. No new validation runs were made on Amazon, Last.fm or Criteo; multi-objective and bandit changes were not newly measured.

## 2026-12-25 final completion addendum

- **Canonical protocol v2 / M5:** versioned runner `benchmarks/run_canonical_eval_v2.py`; artifacts `research/experiments/canonical-eval-v2-validation-20261225/validation.json` and `research/experiments/canonical-eval-v2-final-20261225/final.json`; ledger sequences 11–12. Historical v1 files at `benchmarks/results/canonical_eval_*.json` are pinned and untouched. `verify_artifacts.py` exits 0 with `failures: []`. Results remain synthetic; v2 changes governance, not scoring, so point estimates match v1. See `docs/CANONICAL_EVAL_V2_PROTOCOL.md`.
- **Ingestion and recovery:** Ops routes `GET /v1/ops/ingestion`, `GET /v1/ops/ingestion/dead-letters`, `POST /v1/ops/ingestion/dead-letters/replay`; Studio Features & Streams "Ingestion & recovery" and "Durable feature history"; Ops Stream Health "Durable ingestion & recovery". Replay audits record actor (`customer:<key_id>` or staff). See `docs/API_REFERENCE.md` §7.
- **Accessibility and browser evidence:** committed e2e passes (17 steps); axe-core matrix passes 114 runs across both apps, both themes, 1440/768/390 and 640×512 reflow, with 0 violations of any impact (the gate fails on any axe violation). Evidence and 42 screenshots: `docs/acceptance/final-completion-20261225/`. Axe returned 12,635 incomplete contrast nodes on 77 runs (scroll-clipped list rows and SVG chart ticks), not violations; no WCAG certification is claimed.
- **Performance smoke:** local demo fixture probe (not an SLO): 200 sequential + 240 concurrent read/rank requests at 8 workers, 0 HTTP 5xx; `/v1/rank` returned expected HTTP 429 rate-limit rejections. Details: `docs/acceptance/final-completion-20261225/performance_probe.json`.
- **Run/test commands:** see `HANDOFF.md` §6 and §10 and `docs/FINAL_COMPLETION_REPORT_20261225.md` §H. Final-test key for v2 is consumed; reruns must be refused.

## 2026-12-25 production uplift addendum

This branch adds a verified production-uplift layer on top of `d32709d`; see
[`docs/UPGRADE_COMPLETION_REPORT_20261225.md`](docs/UPGRADE_COMPLETION_REPORT_20261225.md),
[`docs/PRODUCTION_QUALITY_SCORECARD.md`](docs/PRODUCTION_QUALITY_SCORECARD.md) and
[`docs/DEFECT_REGISTER_20261225.md`](docs/DEFECT_REGISTER_20261225.md). Highlights:

- **PostgreSQL persistence + RLS:** optional `postgres` extra (`psycopg[binary]`), `postgresql://`
  DSN selection in `StateStore`, migrations in `deploy/postgres/`, 14 real-PostgreSQL tests
  (embedded `pgserver` for local runs). It is a single-writer snapshot store and is **not**
  wired into Helm/Terraform; see [`docs/PRODUCTION_PERSISTENCE.md`](docs/PRODUCTION_PERSISTENCE.md).
- **Tracing:** zero-dependency W3C Trace Context + optional OTLP/HTTP JSON export
  (`CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT`), SERVER spans and access-log trace IDs;
  see `src/causal_stream/tracing.py` and `tests/test_tracing.py`.
- **Deployment hardening:** Terraform now requires TLS (`certificate_arn`), disables ECS Exec
  by default, removes tenant keys from the Ops task, adds Flow Logs and narrow egress; Helm
  uses `/readyz`, no token automount, NetworkPolicy and conditional PDB. Still no shared
  multi-process state and no cloud/Docker run in this environment.
- **Security tooling evidence:** Trivy/gitleaks/pip-audit/npm audit/SBOM and Helm/Terraform
  validation results are in [`docs/SECURITY_ASSESSMENT_20261225.md`](docs/SECURITY_ASSESSMENT_20261225.md)
  with raw evidence under `docs/acceptance/production-uplift-20261225/`. Default production
  dependencies have 0 advisories; open optional/dev findings are listed in the register.
- **Load baseline:** k6 scripts and measured p50/p95/p99/throughput/recovery results in
  [`docs/LOAD_AND_RELIABILITY_REPORT.md`](docs/LOAD_AND_RELIABILITY_REPORT.md); pre-set preview
  P95 thresholds were missed at 5–10 VUs, so this is not an SLO certification.
- **Science and references:** OPE fixture agreement with Open Bandit Pipeline (max delta
  2.22e-16) and a 21-repository integration matrix in
  [`docs/OPEN_SOURCE_REFERENCE_INTEGRATION.md`](docs/OPEN_SOURCE_REFERENCE_INTEGRATION.md).
- **Browser:** committed suites accept `PW_BROWSER=chromium|firefox|webkit`; Chromium and
  Firefox pass acceptance 17/17 and axe 114 runs with 0 violations; WebKit is blocked by
  the sandbox EGL/WPE display. Evidence: `docs/acceptance/production-uplift-20261225/browser/`.
- **Release classification remains 2 — Functional integrated product (release candidate).**
  Production approval is still **not** granted.

```bash
# Full verification after this uplift
CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --extra dev --extra postgres pytest -q --cov=causal_stream --cov-report=term-missing
# (embedded mode requires the test-only `pgserver` package: uv pip install pgserver)
uv run python research/benchmarks/run_ope_fixture_reference.py
uv run python benchmarks/run_bench.py
uv run python research/benchmarks/verify_artifacts.py
```
