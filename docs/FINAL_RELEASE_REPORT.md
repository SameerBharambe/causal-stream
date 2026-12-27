# CausalStream — Final Release Report (2026-12-24)

> **2026-12-25 final completion update (authoritative; supersedes status/blockers in this 2026-12-24 report).** M5 is closed via versioned canonical protocol v2 with ledger-linked final test and pinned historical v1 evidence; Studio/Ops ingestion, dead-letter recovery and durable feature-history workflows are integrated and browser-tested; loading/error states now render `h1`; palette label-in-name, focusable scroll regions, rollout contrast and Ops header landmark fixes pass axe. Final pass evidence: **428 passed, 1 skipped, 88.85% branch coverage**; Ruff/format 62 files; mypy 27; Bandit 0 medium/high; `verify_artifacts.py` exit 0 with 0 failures; both frontend builds; design-check 0 findings; committed Playwright e2e passes; axe matrix 114 runs with 0 violations of any impact (gate fails on any axe violation), 0 failed checks, 0 overflow, 0 page errors (77 runs / 12,635 incomplete contrast nodes noted). A single independent audit after `582127c` supported readiness 2; actionable findings (v2 fixture, CLI/verifier bypass hardening with disclosed post-run drift, axe gate on any violation, connected skip-link check via same-tab reload, dead-letter audit order, verifier completeness) were fixed and re-checked, while `git_dirty: true` provenance is accepted and disclosed. Readiness stays **2 — Functional integrated product (release-candidate state)**, not production approved. See [`FINAL_COMPLETION_REPORT_20261225.md`](FINAL_COMPLETION_REPORT_20261225.md), [`CANONICAL_EVAL_V2_PROTOCOL.md`](CANONICAL_EVAL_V2_PROTOCOL.md), [`EXECUTION_LEDGER_20261225.md`](EXECUTION_LEDGER_20261225.md) and `docs/acceptance/final-completion-20261225/`. Nothing pushed, merged or deployed.


This is the authoritative release-candidate report for the final local pass on branch `v1.0-rc1-source`. It covers what is implemented, what was verified on this code, what is only validation evidence, and what blocks production approval. Nothing was pushed, merged, published or deployed.

> **Design upgrade addendum (2026-12-24, later pass):** sections A–H below record the release-candidate pass. A subsequent UI-only pass applied the article [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design) to both frontends; see "Design upgrade pass addendum" at the end of this report. Backend, API and science results below are unchanged.

## A. Repository

| Item | Value |
| :--- | :--- |
| Branch | `v1.0-rc1-source` |
| Original HEAD at start of this pass | `c5f4370` ("Wire tenant retrieval index persistence and close validation gaps") |
| Code commits in this pass | `06119ef` ("Add API security headers and Studio reranking controls"), `6690d65` ("Reserve final-test keys before scoring across benchmark runners"), `a1237cb` ("Bind final-test manifests, own reservation metadata and fix audit docs") |
| Documentation / audit commits | `bc6042c` (release-candidate docs and browser evidence) and the addendum commit on top of `a1237cb`; final HEAD is the last commit returned by `git log -1 --oneline` |
| Working tree | Clean after the documentation commit (no uncommitted product changes; no push) |
| Prior local history preserved | `978dba5` (retrieval backends, method registry, repetition controls), `6aa992a` (validation harness), `7308644` (validation reports/serving benchmark), `c5f4370` (tenant retrieval index persistence) |

Changed files in the two code commits:

- Security headers: `src/causal_stream/observability.py`, `src/causal_stream/api.py`, `src/causal_stream/internal_api.py`, `tests/test_observability.py`.
- Studio reranking controls and types: `frontend/src/types.ts`, `frontend/src/tabs/RecommendationsTab.tsx`, `tests/test_advanced_platform.py` (post-audit polish in `RecommendationsTab.tsx`: penalty/half-life enabled only for `decay`; cards show freshness, penalty and half-life).
- Pre-run final-test reservation, manifest freeze and metadata binding: `research/benchmarks/csbench/lock.py`, `research/benchmarks/csbench/experiment.py`, `research/benchmarks/csbench/tests_core.py`, all seven `research/benchmarks/run_*.py` real-data runners, `research/benchmarks/verify_artifacts.py`.
- Documentation and browser evidence added in this pass: `docs/FINAL_RELEASE_REPORT.md`, browser captures and downloads under `docs/acceptance/release-candidate-20261224/`, and updates to `README.md`, `HANDOFF.md`, `SECURITY.md`, `docs/RELEASE_READINESS.md`, `docs/PRODUCT_COMPLETION_MATRIX.md`, `docs/QUALITY_SCORECARD.md`, `docs/KNOWN_LIMITATIONS.md`, `docs/FRONTEND_ACCEPTANCE_REPORT.md`, `docs/QUALITY_BASELINE.md` (pass note), and `research/experiments/UPGRADE_VALIDATION_REGISTER.md` (note only).

## B. Product

### Completed customer and operator workflows (verified in the cloud browser on this code)

Cloud Chromium was driven through Playwright against the demo stack on final code. Studio ran on the preview port with `/api → 127.0.0.1:8100`; Ops ran on the same preview port with `/ops-api → 127.0.0.1:8101` (only port 3001 is proxied, so the two Vite servers ran in turn).

**Studio (7 tabs: Overview, Features & Streams, Rankers & Retrieval, Recommendations, Methods & Retrieval, Experiments & OPE, Rollout & API Keys)**

- Connect: English `lang`, one `h1`, skip link takes first Tab focus, invalid key shows an error, valid admin key opens Overview with real API metrics and no page errors.
- All 7 tabs: one `h1` each, zero unlabeled controls/fields, no horizontal body overflow at 1440, 768 and 390 px, no console or page errors.
- Features & Streams: seeded 16 catalog items and 56 events; added item 999 through the admin form (200; "Catalog item saved."; table showed 17 items).
- Recommendations: created experience `RC Rerank Experience` (`exp_0e028e024b`) through the new reranking form with `diversity_lambda=0.2`, `novelty_weight=0.05`, `freshness_weight=0.1`, `repetition_policy=decay`, `repetition_penalty=0.35`, `repetition_decay_half_life_s=1209600` (14 days). Inline validation blocks half-life `0` with "Decay half-life must be greater than 0 days." before any POST. The card shows `repetition decay`. Preview returned 200 with 10 items, reasons including `repetition_penalty:0.349`, and the non-incremental-outcome disclosure. Evaluation returned 200, report `rpe_7f412ccc9d39`, NDCG@K `0.7153` vs popularity `0.1865` vs cosine `0.4307` (8 users).
- Read-only key (`scopes: ["read"]`): rerank inputs and Create are disabled, read-only and evaluation-scope notices are shown; admin session restored afterwards.
- Rankers & Retrieval: registered candidate `rc_candidate` (200) and approved pending version `pv_71c86f529853` (200, status approved).
- Methods & Retrieval: registry shows 49 methods (21 production-approved, 4 adapters, 8 experimental, 16 external); FAISS reported available; search "lambda" narrows to 2 methods; repetition policies listed; tenant index shown "not configured".
- Experiments & OPE: generated 28 LinUCB rank decisions (`k=4`) and 112 click events; "Load logs" completed with 112 rows, 28 logged decisions, 0 dropped; baseline CSV populated; ECE `0.05`; refutations checked; evaluation returned 200 report `ope_ea1151810b9c` with `input_contract: two_model`; promotion gate blocked with failed checks `Ess`, `Paired Ci Lower Above Threshold`, `Overlap Support` (ESS `0`); evidence download present.
- Rollout & API Keys: created read-only key `rc-readonly` (200, `scopes: ["read"]`, secret returned once); rollback returned 200; reset returned 200 and restored `shadow`; rollout-scoped key creation works.

**Ops (5 tabs: Overview, Tenants, Stream Health, Kill Switch & Audit, Models & Indices)**

- Wrong customer key rejected on sign-in; ops key signed in; all 5 tabs show a heading, zero unlabeled controls/fields, no overflow at 1440/768/390 px, no console/page errors, real `acme` data.
- Models & Indices: 49 methods, FAISS available, `Indexes configured 0 / 1` (then `0 / 2` after tenant creation), tenant row present, search "faiss" narrows to 2 methods.
- Kill Switch & Audit: engaged tenant kill switch for `acme` with reason "RC browser acceptance test" (200; tenant `kill_switch=true` via API); released (200; `kill_switch=false`); both notices shown.
- Audit log: filter `kill_switch` showed "2 of 28 shown"; row Details toggled with `aria-expanded` and revealed Actor and Entry hash; audit JSON download saved (`ops-audit-export.json`, 15,818 bytes, 36 entries with `prev_hash`/`entry_hash`); OpenLineage download saved (`ops-lineage-export.json`, 75,739 bytes, 38 RunEvent objects).
- Evidence verification: malformed JSON rejected client-side ("Evidence bundle must be valid JSON"); the signed bundle from Studio for `ope_ea1151810b9c` verified in Ops with "Signature and binding valid" and no errors.
- Tenants: created tenant `rc-pilot` ("RC Pilot") through the Ops form (POST 200, default admin secret returned once); API tenant list showed `acme` and `rc-pilot`; Models & Indices updated to `0 / 2`.

Screenshots and downloads are in [`docs/acceptance/release-candidate-20261224/`](acceptance/release-candidate-20261224/). The committed `frontend/e2e/acceptance.mjs` was not executed locally because Playwright Chromium and `libglib-2.0.so.0` are missing in this VM; cloud-browser scripts are not committed as CI tests.

### APIs, integrations and genuinely functional capabilities

- Customer and Ops FastAPI apps with separate credentials, tenant scopes, quotas/rate limits, audit chain, OPE/promotion gate, rollout state machine, kill switch, evidence bundles/HMAC verification, OpenLineage audit export and optional single-host SQLite persistence.
- Point-in-time feature store, retrieval/ranking pipeline, 49-entry unified method registry consumed by Studio/Ops APIs, four repetition policies, optional FAISS adapter, and seven real-data benchmark runners with a global final-test ledger.
- New in this pass: baseline security headers on both APIs (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cross-Origin-Resource-Policy: same-origin`); strict JSON CSP (`default-src 'none'; frame-ancestors 'none'; base-uri 'none'`) and HTML CSP (`frame-ancestors 'none'; base-uri 'none'`) for `/docs`; `Cache-Control: no-store` on `/v1/`; headers present on 401/404/500 responses.
- New in this pass: Studio exposes freshness weight and repetition policy/penalty/decay half-life with inline validation and card summaries. Post-audit polish (built, not re-viewed in the cloud browser): penalty and half-life are enabled and sent only for `decay`, and cards show freshness, penalty and half-life values.
- New in this pass: all seven runners build their manifest before reservation; final-test keys are reserved in the hash-chained ledger before protected evaluation and the manifest is frozen with its canonical digest pinned in the reservation; finalization copies metadata from the reservation, requires the same manifest digest and records the artifact hash; reuse is refused at reservation time across output paths and experiment ids; `verify_artifacts.py` checks reservation/completion links, metadata equality, `benchmark_family` and manifest digests, and reports unfinished reservations. Train-only preparation (split construction, Open Bandit reward table, cross-category source ridge prior) finishes before reservation; all model fitting/scoring runs after it.

### Remaining product limitations

- No shared multi-writer transactional control plane/RLS/HA; state is process-local memory or single-host SQLite. Single-host durability only.
- No external IdP/SSO/SAML/SCIM, key rotation lifecycle, KMS/HSM signing, WORM audit or SIEM forwarding.
- No Kafka/Flink/Redpanda or warehouse connectors; no live Redis/Iceberg integration test.
- No Docker/Helm/Terraform/cloud deployment executed here; no remote CI run.
- Ops has no full dedicated browser suite; committed Playwright suite is not run in this VM; no axe/WCAG or screen-reader certification.
- Ops target-policy/audit/evidence actions and tenant creation are now browser-verified, but there is no service worker/offline mode, no multi-language UI, and no background shell re-check when a key is revoked while a page stays open.
- First-click `waitForResponse` on `/v1/ope/logs` timed out once in the automation harness while the server returned 200 and UI completed; not reproduced as a product defect.

## C. Research

### Datasets acquired, versions and licenses

| Dataset | Scope used | License / terms recorded |
| :--- | :--- | :--- |
| MovieLens 32M | 32,000,204 ratings, 87,585 items; 600-user cohort (seed 7); per-user three-band temporal split | GroupLens usage license: research only; no commercial/revenue-bearing use without permission |
| HetRec 2011 Last.fm 2K | 92,834 user-artist rows, 1,892 users, 17,632 artists; grouped non-temporal 80/10/10 split (no timestamps) | HetRec 2011 / GroupLens research terms; non-commercial |
| KuaiRec v2.0 | 12,530,806 big-matrix rows + 4,676,570 small-matrix rows; global 80/90 percentile temporal cutoffs; 600-user cohort | Repository LICENSE says CC BY-SA 4.0 while Zenodo lists CC BY 4.0; stricter CC BY-SA 4.0 recorded |
| Open Bandit Dataset (men) | 452,949 random/men rows; train days 0–2, eval days 3–6 (258,892 eval rows; 3 positions × 34 actions); logged propensities | CC BY 4.0 per paper (Saito et al. 2020); men campaign only |
| Amazon Reviews 2023 — Digital_Music, Gift_Cards, Magazine_Subscriptions, Subscription_Boxes | 130,434 / 152,410 / 71,497 / 16,216 review rows; per-user leave-last-two; cohorts ≤400 users | No explicit license in README; research terms only, no commercial claims |
| Criteo 1TB — one parquet shard day 2015-02-15 part-00015 | 1,529,035 rows; 70/15/15 row-order split (chronological proxy; no timestamp column) | CC BY-NC-SA 4.0; partial scope only |

Blocked or not acquired: MIND (Microsoft Research License acceptance required), Yelp (HTTP 403 and terms), full 24-day Criteo (size), KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket and Netflix (terms/size/registration). The other 29 Amazon categories are uncovered.

### Baselines, methods and reproduction status

- **Independent reimplementations (not exact reproductions of published papers):** compact BPR-MF, cosine ItemKNN, Two-Tower, SASRec-style, GRU4Rec, BERT4Rec, LightGCN (KuaiRec only), LightGBM LambdaMART, DCNv2-MMoE, IPS/SNIPS/DR/DRos/Switch-DR/DM, and the CausalStream engine/bridge. No published leaderboard number was reproduced on an identical protocol; no SOTA or superiority claim is made.
- **Exact implementation-agreement check:** CausalStream inline OPE formulas and runtime functions agree with Open Bandit Pipeline 0.4.1 on OBD men days 0–2 validation rows (inline max abs delta `5.204e-18`; runtime max abs delta `4.668e-05`, bounded by the 4-decimal DR helper). This is an estimator equivalence check on validation rows, not a reproduction of a published policy result.
- **Integrated runtime methods:** exact NumPy retrieval, optional FAISS adapter (`faiss-cpu` 1.16.1), optional sklearn/LightGBM/scipy/OBP research dependencies, four repetition policies, 49-entry method registry, and the new Studio rerank controls. TorchRec, Merlin, Vespa, Qdrant, Feast, EconML, CausalML and Vowpal Wabbit were assessed only and not integrated.
- **Single-seed validation-only upgrade experiments:** MovieLens validation pipeline NDCG@10 `0.0414 → 0.0506`, retrieval Recall@50 `0.0557 → 0.1524`, repetition violations `140 → 0`; KuaiRec validation pipeline NDCG@10 `0.0019 → 0.0130`, Recall@50 `0.0026 → 0.0250`, repetition `301 → 0`; MovieLens Recall@100 best cosine ItemKNN `0.3248` vs content genre `0.0111`; LambdaMART all-features `0.9282` vs cosine ItemKNN `0.9325` (delta `-0.0043`, 95% CI `[-0.0120, +0.0031]`); KuaiRec Recall@100 time-popularity `0.0377`, BPR `0.0299`, content `0.0204`, LightGCN `0.0195`. These are validation-only, seed 7; no protected final-test key was consumed and the frozen final artifacts were not changed.

## D. Performance

### Core benchmark (`.venv/bin/python benchmarks/run_bench.py`, exit 0)

| Section | Observed result |
| :--- | :--- |
| PIT vs leaky join | RMSE `2.6664` vs `8.5424` |
| Walk-forward forecast | SM RMSE `2.4215` (MAPE `0.0141`) vs TSFM `2.5667` (`0.0159`), 7 folds |
| Split conformal 90% | `q_hat=3.6618`, empirical coverage `0.93` |
| Causal DML | ATE `2.1152` (true `2.2`), placebo `-0.1231`, RCC `2.1002`, subset/refutations pass, AUUC `1.8649` |
| Two-stage retrieval 10K | P50 `5.71 ms`, P99 `9.81 ms`, full-pool NDCG@10 `0.9292`, DR-OPE `0.7388` |
| Zipfian OPE std (30 runs) | raw IPS `0.2123` vs DR `0.1039` |
| PyTorch DCN-MMoE | NDCG@10 `0.8342` (3-seed `0.8494 ± 0.0749`; cosine `0.5276`); ECE `0.3645 → 0.1279` (mean `0.1044`); AUUC `0.769` |

### Synthetic recommendation benchmarks (corrected full-truth IDCG)

- Seed-42, 60 users / 120 items: engine NDCG@10 `0.2222` vs cosine `0.1725` and popularity `0.0356`; recall@50 `0.8833`; P50 `28.81 ms`, P99 `53.42 ms`, 32.8 req/s. Baselines rank the full eligible catalog; engine uses retrieval top-50 then rerank, so pools differ.
- Canonical 5-seed temporal protocol: validation `engine_rank` `0.1702` vs cosine `0.1251` (delta `+0.0450`, 95% CI `[+0.0129, +0.0782]`); locked final test `engine_rank` `0.2081`, relevance-only `0.2309`, cosine `0.1879`, popularity `0.0408`; final `engine_rank` vs cosine `+0.0202` CI `[-0.0048, +0.0452]`; relevance-only vs `engine_rank` `+0.0229` CI `[+0.0025, +0.0427]`. Final-test latency P50 `21.69 ms`, P95 `29.94 ms`, P99 `43.93 ms`.
- Research harness exp-004: default `0.1917` vs cosine `0.1329`; relevance-only `0.2218` (`+0.0301`, 95% CI `[+0.0047, +0.0551]`); no repetition suppression `-0.0527` (`[-0.0637, -0.0425]`). Conflicting relevance-weight conclusion remains unresolved; no post-hoc default change.
- Synthetic recsys evaluation: NDCG@10 `0.2041` vs Stage-1 retrieval order `0.0740`; retrieval Recall@50 `0.6219`, Recall@100 `1.0`; OPE ESS `1615.35`, DRos `0.6776`; calibration ECE `0.4376 → 0.4278`.

### Real-data locked final-test artifacts (mean of seeds 7/13/42, NDCG@10 unless noted)

| Benchmark | Engine default | Engine relevance | Notable baselines | Other observed results |
| :--- | ---: | ---: | :--- | :--- |
| Last.fm 2K | `0.6840` | `0.6909` | BPR `0.1280`, ItemKNN `0.1483`, popularity `0.0444`, two-tower `0.0003` | Full-catalog for CF baselines; engine on shared sampled candidates |
| MovieLens 32M | `0.5906` | `0.3419` | ItemKNN `0.9212`, popularity `0.8875`, BPR `0.8864`, time-pop `0.8376` | Full pipeline `0.0222`; 600 users, shared sampled candidates |
| KuaiRec v2 | `0.1259` | `0.1740` | time-pop `0.1006`, SASRec `0.0810`, BPR `0.0525`, popularity `0.0398` | Full pipeline `0.0000`; 600 users, 199 sampled negatives |
| Amazon Digital_Music | `0.2457` | `0.1884` | BPR `0.2533`, ItemKNN `0.2519`, popularity `0.1828` | Full pipeline `0.0214` |
| Amazon Gift_Cards | `0.4017` | `0.2571` | Popularity `0.5469`, ItemKNN `0.4429`, time-pop `0.4345` | Full pipeline `0.2374` |
| Amazon Magazine_Subscriptions | `0.3163` | `0.2080` | Popularity `0.3667`, ItemKNN `0.3071`, BPR `0.2999` | Full pipeline `0.0563` |
| Amazon Subscription_Boxes | `0.1755` | `0.1215` | ItemKNN `0.2746`, BPR `0.2286`, popularity `0.1898` | Full pipeline `0.0749`; 85 users |
| Cross-category (zero-shot) | Gift `0.2764`; Magazine `0.1150` | Gift `0.0836`; Magazine `0.0479` | Target popularity `0.7745` / `0.3213`; transfer cosine `0.0351` / `0.0599` | Pilot cohorts: 25 and 66 shared users |
| Open Bandit (men) | — | — | — | Empirical greedy target ESS fraction `0.0447`, max weight `27.4`; IPS `0.00585`, SNIPS `0.00598`, DR `0.00604`, DRos `0.01172`, Switch `0.01180`, DM `0.01190`; uniform target ESS `1.0`, estimates `0.00503–0.00510`. Low overlap; no policy-win claim |
| Criteo one shard | — | — | Best calibrated model `wide_logreg_hashed` | AUC `0.7246`, log loss `0.1272`, pooled ECE15 `0.000611`, Brier `0.0290`; partial shard only |

Real-data runner runtimes recorded: Last.fm `307.6 s`, MovieLens `797.7 s`, KuaiRec `313.3 s`, Amazon Digital_Music `410.6 s`, Gift_Cards `84.0 s`, Magazine_Subscriptions `142.3 s`, Subscription_Boxes `206.5 s`, cross-category `9.5 s`, Open Bandit `10.0 s`, Criteo `54.9 s`.

### Serving, feature and upgrade measurements (validation/microbenchmarks, not SLOs)

- 87,585-item MovieLens genre-embedding catalog: exact NumPy vector search P50 `1.89 ms` (tie-aware Recall@100 `1.0`), FAISS flat `2.53 ms` (tie-aware `1.0`, strict `0.7088`), FAISS HNSW `0.18 ms` (tie-aware `0.1439`), IVF `0.21 ms` (`0.9192`). End-to-end engine P50 `646.4 ms` exact vs `538.6 ms` HNSW because per-call Python work dominates. Exact NumPy remains the default.
- Feature PIT microbenchmark (synthetic in-process, memory store only): P50 `0.025 ms`, P95 `0.040 ms`, P99 `0.099 ms`, 0 future leaks, 0 latest-event mismatches, 20/20 `as_of` parity. Not a capacity plan.
- Upgrade validation pipeline latencies were slower than the prior engine (MovieLens P50 `1,167.5` vs `893.5 ms`; KuaiRec `265.3` vs `200.0 ms`); no latency-improvement claim.
- C++20 ring: direct g++ build passes `5/5` tests (no new C++ changes this pass); prior Release/ASan/UBSan and ctypes bridge results remain historical.

## E. Science

- **Frozen final-test protocol:** ten real-data final artifacts were produced on 2026-12-24 under content-addressed `EvaluationKey`s in the append-only, hash-chained global ledger `research/manifests/final_test_ledger.json` (10 legacy completed entries, sequences 1–10; 20 manifests including validation). Validation runs never touch the ledger. The ledger is local, tamper-evident file discipline, not an external service.
- **Pre-run reservation, manifest freeze and metadata binding (new code):** each of the seven runners builds split hashes, train-only preparation (split construction; Open Bandit train-only reward table; cross-category source-only ridge prior) and the manifest before calling `reserve_final_test(..., manifest=manifest)`; reservation freezes `manifest.json` on disk and pins its canonical SHA-256 in the hash-chained ledger entry before protected evaluation. Model fitting and scoring run after reservation. `finalize()` copies metadata from the ledger reservation (caller copies are ignored), requires the same manifest digest and records the artifact hash linked to the reservation; reuse is refused at reservation time across output paths and experiment ids; cross-process `reserve_final_test`/`write_experiment_artifact` writers serialize under a POSIX advisory lock (direct `FinalTestRegistry` calls must lock externally); `verify_artifacts.py` flags unfinished reservations and checks completion-vs-reservation metadata, `benchmark_family`, and manifest digests. The frozen 2026-12-24 artifacts predate this change and remain legacy post-run entries without `manifest_sha256`; their recomputed split hashes still match the frozen manifests for the structurally refactored cross-category and Open Bandit runners. `benchmarks/run_canonical_eval.py` is not routed through the global ledger (blocker in section G).
- **Artifact verification (`verify_artifacts.py`, exit 0, `VERIFIED`):** 10/10 completed artifacts checked against ledger hashes and receipts; 20/20 manifests parsed; 34 dataset file hashes verified; 8 recorded dataset hashes have no path in manifests and are listed as not verifiable; 82 manifest code hashes match; 58 disclosed post-run drift entries across the seven runners, `csbench/lock.py`, `recommendation.py` (16 manifests) and `recsys_ranker.py` (2 Open Bandit manifests); manifest-digest checks: 0 because the 10 legacy ledger entries predate manifest pinning (the new path is covered by csbench tests). Old artifacts were not rewritten.
- **Leakage checks:** split builders raise/assert on history–truth overlap; final artifacts report `total_leakage: 0` where recorded (MovieLens, KuaiRec, Amazon ×4, cross-category); canonical final test reports 0 temporal violations, 0 truth items missing from candidates and identical shared candidate sets; Last.fm is explicitly non-temporal because the source has no timestamps. Details of literal-vs-recomputed provenance are in `docs/KNOWN_LIMITATIONS.md`.
- **Statistical methodology:** paired bootstrap CIs on shared candidates (user-level or hierarchical where implemented), impression-cluster and row-block bootstrap for OBD/Criteo, 3 seeds per ranking run with hierarchical seed-bootstrap intervals in advanced validation; canonical locked final-test CIs pool 300 user-seed rows and do not model seed clustering (disclosed). p-values are unadjusted; seed-level inference with 3 seeds is exploratory.
- **Failed, negative or inconclusive results preserved:** objective-weight conflict (validation vs multi-item final test); cold-start NDCG below/near popularity; MMoE calibration poor (temperature clamped at 0.05); OBD empirical-greedy target has poor overlap and estimators disagree; DRos biased and low coverage under misspecified Q; MovieLens/KuaiRec full-pipeline retrieval is weak with near-zero recall and history-repetition issues in the prior pipeline (fixed in validation when `suppress_consumed` + retrieval index are enabled); LambdaMART does not beat cosine ItemKNN on validation; LightGCN compact CPU config below BPR; GRU4Rec/BERT4Rec low full-catalog recall; new upgrade results are single-seed validation-only; real-data engine ranking uses shared sampled candidates and does not exercise the default retriever at full scale.
- **No SOTA or production-uplift claim:** baseline models are compact, untuned reference implementations; dataset licenses restrict commercial use for MovieLens, Criteo, Last.fm and Amazon; no independent third-party reproduction exists.

## F. Engineering quality

| Check | Result on final code |
| :--- | :--- |
| `uv lock --check` | Exit 0 (176 packages resolved) |
| `ruff check src tests benchmarks` | All checks passed |
| `ruff format --check src tests benchmarks` | 60 files already formatted |
| `mypy src/causal_stream` | Success: no issues in 27 source files |
| `bandit -r src/ -ll` | Exit 0; 0 medium/high severity; 2 low-severity/high-confidence baseline findings; 8 `#nosec` annotations in SQL/URL code |
| `pytest -q --cov=causal_stream --cov-report=term-missing` | **423 passed, 1 skipped, 1 warning** (Starlette/httpx deprecation); **88.83% branch coverage** (85% gate) in 36.73 s (post-audit fix run) |
| `pytest -q research/benchmarks/csbench/tests_core.py` | **14 passed** (reservation lifecycle, pre-run reuse refusal, concurrent writers, verifier links/unfinished reservations, manifest freeze, manifest-digest/metadata binding, tampered-completion rejection) |
| `python benchmarks/run_bench.py` | Exit 0; results in section D |
| `python research/benchmarks/verify_artifacts.py` | Exit 0, `VERIFIED`; 10 artifacts, 20 manifests, 34 dataset hashes, 82 matching code hashes, 58 disclosed drift entries; 0 manifest-digest checks (legacy entries) |
| `frontend` build (`tsc --noEmit && vite build`) | Exit 0 (post-audit polish); index JS 197.48 kB (gzip 50.43 kB), charts 323.64 kB (gzip 82.92 kB), CSS 41.38 kB |
| `frontend-ops` build | Exit 0; index JS 77.15 kB (gzip 21.34 kB), charts 323.56 kB (gzip 82.66 kB), CSS 35.58 kB |
| `npm audit --omit=dev` (both frontends) | 0 vulnerabilities |
| C++20 direct build + ring test | `g++ -std=c++20 -O2 -pthread cpp_engine/test_ring.cpp cpp_engine/ring_c_api.cpp`; tests pass `5/5` |
| Cloud-browser acceptance | Studio 7 tabs and Ops 5 tabs at 1440/768/390 px; functional flows listed in section B; screenshots/downloads saved; no console/page errors |
| Committed Playwright suite | Not executed locally (no Chromium binary; `libglib-2.0.so.0` absent); `node --check` previously passed; cloud-browser scripts are manual |
| Accessibility | DOM checks in cloud browser: `lang="en"`, one `h1`, skip link, zero unlabeled interactive controls/fields, focus order on connect screens; **no axe/WCAG or screen-reader certification** |
| Docker / Helm / Terraform / remote CI | Not run here (tools or targets absent); historical Helm/Terraform checks only |

Independent audit: `independent-auditor` was not respawned from the prior pass; one audit pass on this pass's changes is recorded in the addendum below.

## G. Production readiness

**Classification: 2 — Functional integrated product (release-candidate state). Not approved for production deployment; external blockers also prevent the next level.**

Why level 2 is justified: the customer Studio, internal Ops, customer/Ops APIs, feature/PIT store, recommendation engine, OPE/promotion gate, rollout/kill switch, audit/evidence/lineage controls, method registry, frontend build, real-data benchmark toolkit and automated checks are integrated and exercised end-to-end locally, including real browser workflows on the final code. The product is more than a research prototype.

What blocks level 3 (customer-pilot candidate) and above:

1. **Shared infrastructure:** no shared multi-writer transactional database/RLS/HA, no backup/restore drill with measured RPO/RTO, and no multi-replica validation. Control-plane/enrichment stores are single-host SQLite or process-local.
2. **Identity and enterprise security:** no external OIDC/SAML/SCIM IdP, key rotation lifecycle, KMS/HSM asymmetric evidence signing, external immutable audit/SIEM forwarding, or independent penetration test. Rate limits/backoff/TOTP state are process-local.
3. **Deployment execution:** Docker build/import smoke, Helm lint/template, Terraform validate/plan/apply, cloud staging deployment and remote CI were not executed in this VM.
4. **Browser/accessibility certification:** the committed Playwright suite cannot run in this VM (missing Chromium system libraries), there is no dedicated Ops browser suite in CI, and no axe/WCAG or screen-reader audit exists.
5. **Performance certification:** no fixed-hardware load/SLO test with concurrency, memory and error-rate measurement; the real-data serving path has high per-call latency and no production SLO evidence.
6. **Data and science for customer use:** no customer or approved real production dataset; real-data engine full-pipeline behavior is weak on MovieLens/KuaiRec with the default retriever; objective-weight conflict is unresolved; benchmark licenses are research-only for most datasets; no independent reproduction.
7. **Streaming and integrations:** no Kafka/Flink/Redpanda or warehouse connector validated; Redis/Iceberg integrations are optional adapters not tested against live services.
8. **Final-test governance for canonical evaluation:** `benchmarks/run_canonical_eval.py` still uses only a per-output-path manifest/no-overwrite lock and is not routed through the global final-test ledger. A second output path can bypass that local guard. Routing it through the ledger changes the frozen canonical protocol and requires a new protocol revision; until then, final-test governance is complete only for the seven real-data runners.

## H. Final handoff

### Local run commands

```bash
# Python environment (from repo root)
uv sync --frozen --extra dev
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r research/requirements-optional.txt

# Frontends
cd frontend && npm ci && npm run dev        # Studio; proxy /api to the customer API
cd frontend-ops && npm ci && npm run dev    # Ops; proxy /ops-api to the Ops API

# APIs (separate processes; do not share mutations without a shared state backend)
export CAUSALSTREAM_API_KEYS='acme:<tenant-key-min-8-chars>'
export CAUSALSTREAM_OPS_API_KEY='<ops-key-min-8-chars>'
.venv/bin/uvicorn causal_stream.api:app --host 0.0.0.0 --port 8000
.venv/bin/uvicorn causal_stream.internal_api:create_app --factory --host 0.0.0.0 --port 8001

# Local single-process demo stack used for browser acceptance (shared PlatformState)
.venv/bin/python research/_inspect/demo_stack.py   # customer :8100, ops :8101; demo keys only
```

### Exact test and verification commands

```bash
uv lock --check
.venv/bin/ruff check src tests benchmarks
.venv/bin/ruff format --check src tests benchmarks
.venv/bin/mypy src/causal_stream
.venv/bin/bandit -r src/ -ll
.venv/bin/pytest -q --cov=causal_stream --cov-report=term-missing
.venv/bin/python -m pytest -q research/benchmarks/csbench/tests_core.py
.venv/bin/python benchmarks/run_bench.py
.venv/bin/python research/benchmarks/verify_artifacts.py
(cd frontend && npm run build && npm audit --omit=dev)
(cd frontend-ops && npm run build && npm audit --omit=dev)
g++ -std=c++20 -O2 -pthread cpp_engine/test_ring.cpp cpp_engine/ring_c_api.cpp -o /tmp/test_ring && /tmp/test_ring
```

### Benchmark reproduction commands (require the licensed raw/processed caches)

```bash
# Real-data runners build and freeze the manifest, reserve the final-test key before protected evaluation, and finalize after scoring; validation never touches the ledger.
# Frozen 2026-12-24 final keys are already consumed, so do not rerun --stage final for these protocols.
.venv/bin/python research/benchmarks/run_lastfm.py --stage validation
.venv/bin/python research/benchmarks/run_movielens.py --stage validation
.venv/bin/python research/benchmarks/run_kuairec.py --stage validation
.venv/bin/python research/benchmarks/run_amazon.py --category Digital_Music --stage validation
.venv/bin/python research/benchmarks/run_cross_category.py --stage validation
.venv/bin/python research/benchmarks/run_open_bandit.py --stage validation
.venv/bin/python research/benchmarks/run_criteo.py --stage validation

# Synthetic/core/OPE/recommendation benchmarks
.venv/bin/python benchmarks/run_bench.py
.venv/bin/python benchmarks/run_recommendation_bench.py --json-out benchmarks/results/recommendation_bench.json
.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25 --json-out benchmarks/results/recsys_synthetic.json
.venv/bin/python benchmarks/run_ope_validation.py --replications 100 --samples 800 --slates 150 --n-bootstrap 150 --seed 42 --json-out benchmarks/results/ope_validation_2026-12-24.json
```

### Required and optional environment variables

- Required to start: `CAUSALSTREAM_API_KEYS` (`tenant:key` pairs, keys ≥8 chars), `CAUSALSTREAM_OPS_API_KEY` (ops key ≥8 chars; never accepted on the customer API).
- Optional security/state/ops: `CAUSALSTREAM_OPS_TOTP_SECRET`, `CAUSALSTREAM_TENANTS_JSON`, `CAUSALSTREAM_STATE_DB_PATH`, `CAUSALSTREAM_FEATURE_HISTORY_DB_PATH`, `CAUSALSTREAM_AUDIT_LOG_PATH`, `CAUSALSTREAM_EVIDENCE_SIGNING_KEY`, `CAUSALSTREAM_EVIDENCE_SIGNING_KEY_ID`, `CAUSALSTREAM_EVIDENCE_VERIFY_KEYS`, `CAUSALSTREAM_REQUIRE_POLICY_APPROVAL`, `CAUSALSTREAM_REQUIRE_COMPUTED_REFUTATIONS`, `CAUSALSTREAM_TRUST_PROXY_HEADERS`, `CAUSALSTREAM_REDIS_URL`, `CAUSALSTREAM_MODEL_ARTIFACT_DIR`, `CAUSALSTREAM_RANK_TIMEOUT_MS`, `CAUSALSTREAM_CORS_ORIGINS`, `CAUSALSTREAM_OPS_CORS_ORIGINS`, `CAUSALSTREAM_ACCESS_LOG`, `CAUSALSTREAM_API_RATE_LIMIT_PER_MINUTE`, `CAUSALSTREAM_OPS_RATE_LIMIT_PER_MINUTE`, `CAUSALSTREAM_MAX_BODY_BYTES`.
- Benchmark/cache configuration is documented in `research/datasets/registry.yaml` and the runner help; raw and processed caches are local and gitignored.
- Optional services: Redis (online feature cache), Iceberg catalog via optional `pyiceberg` (not installed), FAISS (`faiss-cpu`, optional adapter), LightGBM/scikit-learn/scipy/OBP (`research/requirements-optional.txt`).

### Known limitations (summary; full list in `docs/KNOWN_LIMITATIONS.md`)

- Single-host SQLite/process-local state; no shared multi-writer DB/HA/RLS; no backup/restore drill.
- No SSO/SAML/SCIM, external identity, key rotation, KMS/HSM, WORM/SIEM audit, or penetration test.
- No Docker/Helm/Terraform/cloud execution, remote CI, or production load/SLO certification.
- Real-data engine full-pipeline behavior is weak on MovieLens/KuaiRec (low retrieval recall, view-history repetition in the default retriever); real-data engine ranking uses shared sampled candidates; upgrade evidence is single-seed validation-only; frozen ItemKNN harness weighting is non-cosine and preserved.
- Objective-weight conflict unresolved; cold-start and MMoE calibration weak; DRos not doubly robust under Q misspecification; OBD empirical-greedy target has poor overlap; Criteo is one shard; cross-category cohort sizes are small; MIND/Yelp/full Criteo and other datasets remain blocked.
- Frozen final artifacts predate the new reservation/manifest-freeze code; ledger entries for them are legacy post-run completed entries without manifest digests, and 58 disclosed code-hash drift entries explain the delta.
- `benchmarks/run_canonical_eval.py` is not routed through the global final-test ledger (per-output-path lock only); this is an open final-test governance blocker for a future protocol revision.
- Committed Playwright browser suite is not executable in this VM; no axe/WCAG or screen-reader certification; Ops lacks a full dedicated browser suite. The post-audit Studio polish was built but not re-viewed in the cloud browser.
- First-run `waitForResponse` timeout on `/v1/ope/logs` occurred once in automation while server and UI succeeded; not reproduced as a product defect.

### Local commits created in this pass

- `06119ef` — Add API security headers and Studio reranking controls.
- `6690d65` — Reserve final-test keys before scoring across benchmark runners.
- `bc6042c` — Document release-candidate acceptance and verification evidence.
- `a1237cb` — Bind final-test manifests, own reservation metadata and fix audit docs.
- The addendum commit containing this final report update (final local HEAD); documentation/evidence commits only. Nothing was pushed, merged, published or deployed.

---

## Independent audit addendum

One `independent-auditor` pass ran on the release-candidate code through `bc6042c` (clean worktree; the auditor made no edits). The auditor ran 33 targeted tests (`tests/test_observability.py`, `tests/test_advanced_platform.py`, `research/benchmarks/csbench/tests_core.py`), ran `verify_artifacts.py` (exit 0, matched counts), probed security headers/CORS/rerank/forged reservations, and validated the evidence files. Verdict: acceptable as a functional integrated release candidate with documented limits, but not ready for final handoff as-is; no blocking behavior defect was found in the exercised surfaces. The findings and their disposition:

| Finding | Severity | Disposition after `a1237cb` |
| :--- | :--- | :--- |
| M1 — docs claimed all seven runners reserve before any fitting; Open Bandit fits its train-only reward table and cross-category fits its source-only ridge prior before reserving | Medium | **Fixed in docs.** All release docs now state that split construction and train-only preparation finish before reservation and that all model fitting/scoring runs after it, naming the Open Bandit and cross-category exceptions. No code change was needed because their split payloads depend on those train-fit values; protected evaluation runs after reservation. |
| M2 — manifests/code hashes were frozen at artifact write after scoring | Medium | **Fixed in code.** All seven runners build their manifest before reservation; `reserve_final_test(..., manifest=manifest)` freezes `manifest.json` on disk and pins its canonical SHA-256 in the hash-chained reservation before scoring. `finalize()` requires the same digest, and `verify_artifacts.py` recomputes manifest digests against ledger entries. Covered by csbench tests. |
| M3 — `finalize()` accepted caller-supplied metadata, and the verifier did not compare completion metadata to reservation metadata or check `benchmark_family`; a tampered completion could still verify | Medium | **Fixed in code.** `finalize()` no longer accepts caller metadata; it copies metadata from the ledger reservation. Completion entries repeat the reservation's manifest digest. `verify_artifacts.py` now requires completion metadata == reservation metadata, checks `benchmark_family` against `key_payload` for reservations and completions, and checks manifest digests against frozen manifests. Tests: `test_reservation_freezes_manifest_and_owns_metadata`, `test_verifier_rejects_tampered_completion_metadata`. |
| M4 — stale contradictions in HANDOFF, publication report/generator, completion matrix, scorecard and the pending addendum | Medium | **Fixed in docs.** HANDOFF governance/top/section 9, completion matrix rows 2/30/31, scorecard counts, `docs/PUBLICATION_REPRODUCIBILITY_REPORT.md` and its `research/benchmarks/build_reports.py` templates were corrected; this addendum replaces "Pending". |
| M5 — `benchmarks/run_canonical_eval.py` uses only a per-output-path guard and can be bypassed via another output path; no global ledger | Medium | **Open blocker, not fixed.** Documented explicitly in section G (item 8), `KNOWN_LIMITATIONS.md`, `RELEASE_READINESS.md`, `README.md`, `HANDOFF.md`, the completion matrix and the publication report. Routing it through the global ledger changes the frozen canonical protocol and needs a new protocol revision; the docs no longer imply complete final-test governance for all final tests. |
| m1 — Studio repetition penalty enabled for non-`decay` policies; cards hid freshness/penalty/half-life values | Minor | **Fixed in code; not re-viewed.** Penalty and half-life inputs are enabled and sent only for `decay`; experience cards show freshness and, for `decay`, penalty and half-life. Studio typecheck/build pass. This post-audit UI polish was not re-viewed in the cloud browser; browser evidence above is for the pre-polish code. |
| m2 — lock note did not say only `reserve_final_test`/`write_experiment_artifact` take the POSIX lock | Minor | **Fixed in docs.** HANDOFF, limitations and readiness now state that direct `FinalTestRegistry.reserve/finalize` callers must lock externally. |

**Checks observed after the fixes (`a1237cb`):** `pytest -q research/benchmarks/csbench/tests_core.py` → **14 passed**; full `pytest -q --cov=causal_stream --cov-report=term-missing` → **423 passed, 1 skipped, 1 warning, 88.83% branch coverage** in 36.73 s (application source unchanged by the fix commit); `ruff check src tests benchmarks` and `ruff format --check src tests benchmarks` → pass (60 files); `mypy src/causal_stream` → pass (27 files); `bandit -r src/ -ll` → exit 0; `uv lock --check` → exit 0; `verify_artifacts.py` → exit 0, `VERIFIED` (10 legacy artifacts, 20 manifests, 34 dataset hashes, 82 matching code hashes, 58 disclosed drift entries, 0 manifest-digest checks because the legacy entries predate pinning); Studio build (`tsc --noEmit && vite build`) → exit 0; `git diff --check` → clean. Not rerun after the fix: the seven real-data validation runners (missing-cache runs were not re-executed; they were syntax-compiled and the new reserve/manifest path is covered by csbench tests), `benchmarks/run_bench.py` (core sources unchanged), Ops build (untouched), browser acceptance (UI polish not re-viewed), and the independent auditor (one pass only, as required).

**Remaining open items after the audit:** the canonical-eval per-output-path lock gap (M5) remains an explicit blocker for complete final-test governance; the ten frozen final artifacts remain legacy post-run ledger entries without manifest digests; the ledger is still local file-based tamper-evident accounting, not an external service; the post-audit Studio polish is built but not visually verified; and all production blockers in section G remain. Readiness classification is unchanged: **2 — Functional integrated product (release-candidate state), not approved for production deployment**.

---

## Design upgrade pass addendum (2026-12-24)

Source guidance: [Fix AI slop website design](https://buildtolaunch.substack.com/p/fix-ai-slop-website-design). Scope: both frontends only (`frontend/`, `frontend-ops/`, shared CSS/tokens, e2e script, new design checker and evidence). No backend source, API contract or permission changed. Full rationale and screenshot index: [`DESIGN_UPGRADE_AI_SLOP_PASS.md`](DESIGN_UPGRADE_AI_SLOP_PASS.md); evidence: [`docs/acceptance/design-upgrade-20261224/`](acceptance/design-upgrade-20261224/).

- **What changed:** a unified flat "lab instrument / editorial ledger" system in Studio and Ops: identical shared CSS with neutral green-grey dark/light tokens; flat cards and connect gates (radial gradient, card/lift shadows, backdrop blur and palette animation removed); plain `StatusText` with square dots (unused pill badge component/CSS and unused icon paths removed); hairline `.metric-strip` grids; dense `divide-y` rows instead of nested cards; sentence-case labels, statuses and Ops "Internal" tag; decorative sidebar/rail/connect icons removed; the theme toggle keeps the only shared icon glyphs; Recharts entry animations disabled; zero-traffic rollout bar fixed to 0% width; Ops grammar/pluralisation fixes; mobile Studio header tightened so the wordmark no longer truncates at 390 px.
- **Automated tell check:** `node frontend/scripts/design-check.mjs` → `ok=true`, 0 findings, 2 allowed loading-spinner exceptions, 36 files / 10,792 lines scanned, Studio/Ops CSS identical. Report saved at `docs/acceptance/design-upgrade-20261224/design_check.json`.
- **Contrast:** recomputed from new tokens; every text/status/accent token pair is ≥4.5:1 on canvas/surface/elevated/sunken in both themes (worst case 5.50:1 dark, 4.72:1 light; on-accent 10.29:1 dark / 5.63:1 light).
- **Builds and static checks:** both `npm run build` (`tsc --noEmit && vite build`) exit 0; `node --check frontend/e2e/acceptance.mjs` exits 0; `git diff --check` clean; mandatory Python checks unchanged and pass (423 passed, 1 skipped, 88.83% branch coverage; Ruff/format, mypy, Bandit, `uv lock --check`, `benchmarks/run_bench.py`).
- **Cloud browser on final UI:** Studio connect (light/dark 1440, light 768/390) and Ops connect (light/dark 1440, light 390); all 7 Studio tabs and all 5 Ops tabs at 1440 light/dark and 390 light. Every audited loaded view had one `h1`, zero unlabeled controls/fields, zero `.badge` elements, zero uppercase leaf labels, zero nav icons, card shadows `none`, and no horizontal body overflow; early loading panels can briefly render without an `h1` (known limitation). Studio flows re-verified: seeded catalog/events, decay-policy experience create (penalty/half-life enabled only for `decay`), card summary, preview (10 items), evaluation with 3 non-animated Recharts surfaces, aborted-overview Retry recovery, palette keyboard navigation to Rankers and Escape close, candidate `design_candidate` registration. Ops flows re-verified: palette to Tenants, New tenant form open/close, Models search ("1 shown"), audit filter "acme", Details expansion, CSV and OpenLineage downloads. No unexpected console errors.
- **Visual review:** Studio connect light/dark/mobile, all 7 Studio tabs light at 1440 and 390 plus seeded/evaluation/dark captures; Ops connect light/390, Overview light/390/dark, Incident light/390/dark, Stream Health and Models light. Ops Tenants, Stream Health and Models dark states were DOM-audited; their dark screenshots were not viewed.
- **Audit follow-up (truth-and-trim):** after the single independent audit, recaptured the stale Ops connect/Overview light captures and seeded Studio Overview light/dark captures from final code, fixed the 0% rollout bar, removed unused icon paths, the unused pill `Badge`/`Dot` primitives and `.badge` CSS, removed the dead `bare` prop in `RankersTab.tsx`, narrowed the checker doc to the implemented rules, corrected design-doc measurements, and qualified loaded-view `h1` claims. Final builds after the trim: Studio CSS 39.85 kB, index JS 195.73 kB, charts 323.64 kB; Ops CSS 35.30 kB, index JS 78.34 kB, charts 323.56 kB. Mandatory Python checks were not affected.
- **Not verified / limits:** committed Playwright suite not run locally (missing Chromium system libraries / `libglib-2.0.so.0`); connected tabs not re-audited at 768 px in the cloud browser; no axe/WCAG, screen-reader, Firefox/Safari or 200% zoom test; rollout advance stayed gate-disabled as expected. The M5 canonical-eval ledger gap remains open; `benchmarks/run_canonical_eval.py` and its frozen manifest were not edited. All production blockers in section G and the eleven earlier known-limitation sections remain.
- **Readiness:** unchanged at **2 — Functional integrated product (release-candidate state), not approved for production deployment**.
