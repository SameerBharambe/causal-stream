# CausalStream Quality Baseline

Date: 2026-12-24. Branch: `v1.0-rc1-source`. This document records what was actually verified in the working tree, how it differs from the reported baseline, and which defects were found before quality work began. It is an engineering baseline, not a production-readiness approval.

## 1. Reported baseline versus verified working tree

The program brief reported commit `45c47f4`, 397 tests, 88.93% branch coverage, recommendation engine NDCG@10 0.1198 versus cosine 0.2414, a separate synthetic ranking result of 0.2041 versus 0.0740, and no production approval. Those values were treated as claims to reproduce, not as facts.

The working tree at the start of this pass was already at commit `5a31a03` (after commits `7a49768`, `8abda6a`, `deea16d`, `2f7eb29`). The earlier recommendation defects (repetition suppression removing pre-split impressed items, missing-signal weight dilution, and the all-unavailable-weight fallback) were already fixed and committed there. The table below separates the reported baseline, the fresh start-of-pass reproduction, and the final verified state.

| Item | Reported baseline (`45c47f4`) | Fresh start reproduction (`5a31a03`) | Final verified state (this pass) |
| :--- | :--- | :--- | :--- |
| Python tests | 397 passing | **399 passed, 0 skipped, 1 warning** | **412 passed, 0 skipped, 1 warning** |
| Branch coverage | 88.93% | **88.95%** (85% gate) | **89.01%** (85% gate) |
| Recommendation benchmark NDCG@10 (seed 42) | 0.1198 (pre-fix) | **0.3089** engine / 0.2414 cosine / 0.0499 popularity (old slate-only IDCG) | **0.2222** engine / 0.1725 cosine / 0.0356 popularity (full ground-truth IDCG) |
| Synthetic recsys ranking NDCG@10 | 0.2041 vs 0.0740 | 0.2041 MMoE vs 0.073957 Stage-1 retrieval order (legacy key named `baseline_cosine_ndcg_at_10`) | Same values, artifact now names the baseline honestly with `baseline_stage1_retrieval_ndcg_at_10` |
| Canonical temporal validation NDCG@10 (5 seeds) | Not present | Not present | **0.1702** engine rank / 0.1251 cosine / 0.0339 popularity |
| Canonical final-test NDCG@10 (5 seeds; one recorded run, file-based output lock) | Not present | Not present | **0.2081** engine rank / 0.1879 cosine / 0.0408 popularity; **0.2309** relevance-only engine rank |
| Production readiness | Not approved | Not approved | **Not approved** (see `docs/QUALITY_SCORECARD.md`) |

Start-of-pass reproduction commands and observations (no source edits yet):

- `.venv/bin/pytest -q`: 399 passed, 0 skipped, 1 Starlette/httpx deprecation warning, 88.95% branch coverage.
- `.venv/bin/python benchmarks/run_recommendation_bench.py`: engine NDCG@10 0.3089, popularity 0.0499, cosine 0.2414; retrieval recall@50 0.8833, hit rate@50 0.9667, candidate coverage 1.0; fresh latency P50 30.393 ms (artifact 28.80 ms; host-load variance).
- `.venv/bin/python benchmarks/run_recsys_public_eval.py --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25`: retrieval recall@50 0.621875, recall@100 1.0, MRR@100 0.150818; ranking 0.204107 versus 0.073957; ECE 0.4376 → 0.4278; OPE ESS 1615.354; uplift ATE 1.8047 versus true 1.8; refutations passed.
- `benchmarks/results/ope_validation_2026-12-24.json` was already identical to the 2026-12-23 OPE validation artifact; OPE validation was not used to claim customer lift.

## 2. Defect found during baseline verification

The recommendation evaluation computed NDCG@10 with IDCG taken only from the returned slate labels (`ndcg_at_k(labels[:k])`). In the seed-42 benchmark, **47 of 60 users have two held-out relevant items** and 13 have one. When only one of two relevant items appears in the top 10, slate-only IDCG treats one relevant item as the ideal and can report 1.0. That inflated both the engine and the baselines.

The recsys synthetic evaluation used `recsys_ranker.ndcg_at_k` over the full relevance vector, so it did not have this ideal-DCG defect. Both implementations use binary relevance and `log2(rank + 1)` discounts, but they are separate implementations with different rounding and corpus scopes.

Fix in commit `5f3ba6a`:

- Added `ndcg_at_k_from_truth(slate_relevances, all_relevances, k)` in `src/causal_stream/recommendation.py`. It computes DCG from the returned slate and IDCG from all ground-truth relevances truncated at k, as standard NDCG@k requires.
- `RecommendationEngine.evaluate` now uses the corrected metric for engine and baseline slate metrics.
- The research harness now uses the same helper; historical exp-001..exp-003 rows remain unchanged and are explicitly marked as slate-IDCG history. A corrected rerun was appended as `exp-004-full-idcg`.
- A regression test checks that one relevant item at rank 1 with two ground-truth relevant items gives `1 / (1 + 1/log2(3))`, not 1.0, plus graded-relevance and empty cases.
- Fresh seed-42 benchmark moved from 0.3089/0.2414/0.0499 to **0.2222/0.1725/0.0356** (engine/popularity/cosine). The engine still leads cosine by 0.0497 absolute on that seed.

## 3. Repository baseline by area

The repository contains a substantial Python platform (`src/causal_stream/`: 25 modules including recommendation, retrieval, neural ranker, recsys ranker, experimentation/OPE, bandits, causal DML, forecasting, ingestion, lakehouse, lineage, evidence, model artifact, rollout, monitoring, security, persistence, state, customer API, internal Ops API), two React/Vite frontends (Studio and Ops), a native C++ ring buffer, benchmarks, and a research harness. The baseline assessment is limited to what can be executed in this VM.

| Area | Verified baseline at start | Main gaps found or confirmed |
| :--- | :--- | :--- |
| Recommendation engine | Synthetic benchmark and engine tests pass; prior fixes already in `5a31a03` | Slate-only IDCG inflated reported NDCG; two evaluation protocols were not comparable; no shared candidate-pool protocol; cold-start and calibration weaknesses were not measured on a common protocol |
| Scientific validity | Multiple synthetic artifacts, OPE known-ground-truth validation, research harness | Mixed split definitions and candidate pools; misnamed recsys baseline key; metric defect; no locked final test; no paired CIs across a common protocol |
| Data / features | PIT feature history, feature contracts, ingestion tests pass | Synthetic-only evidence; SQLite/control-plane persistence is single-host; no external feature store/Kafka/warehouse validation |
| Serving performance | Benchmark records ~29 ms P50 on synthetic catalog in local VM | No production hardware/load certification; MMoE temperature hit lower clamp 0.05; no horizontal scaling test |
| Product completeness | Studio (6 tabs) and Ops (4 tabs) build/typecheck; prior browser pass recorded | Several major Studio workflows were only partially covered by committed automation; Ops has no committed standalone e2e suite; no signed-bundle re-verification in the final prior browser pass |
| Studio design / usability | Redesigned flat graphite panels, skip links, focus-visible styles, responsive checks recorded | Automated accessibility checks were absent; committed Playwright suite could not run locally due missing Chromium system libraries |
| Ops operability | Ops API with tenants, stream health, kill switch, audit chain, latency and alert views | No request correlation/structured access logs; readiness probe absent; no external SIEM/WORM/shared IdP/KMS |
| Security / tenant isolation | Scoped keys, tenant checks, rate limits by client address, auth backoff, body limit, OIDC local verifier, TOTP replay guard, audit chain; tests pass | Process-local rate limits/backoff/TOTP state; no external IdP/SAML/SCIM/KMS/key rotation; no independent penetration test |
| Reliability / recovery | SQLite persistence, audit JSONL recovery, kill switch/rollback, timeout fallback tests | Single-host persistence; no HA/multi-writer/RLS; failure recovery not tested against real infrastructure |
| Observability | Counters, latency tracker, stream health, alerts, audit chain, monitoring module | Python source had no structured logging or request correlation IDs; only `/healthz` liveness, no readiness probe |
| Documentation | 19+ documents, README, HANDOFF, acceptance artifacts | Contradictory old numbers (397/88.93, 0.3089/0.2414, "cosine" recsys baseline) and missing quality baseline/reconciliation/scorecard docs |

## 4. What this baseline does and does not prove

Verified:

- The listed commands executed locally and their exit codes/results were observed.
- The metric defect is reproducible from the code and user holdout counts.
- The canonical protocol detects temporal leakage, candidate-eligibility violations and identity failures in tests.
- The final-test manifest locks dataset hashes, split hashes, protocol configuration and source hashes for the evaluation files.

Not verified / not claimed:

- No real-customer or public dataset validation; all recommendation results are `SYNTHETIC`.
- No production SLO or capacity certification; latency is a single-process VM snapshot.
- No distributed database, external queue, IdP, KMS, SIEM or cloud deployment validation.
- No independent security audit or automated axe/WCAG audit run in this pass.
- The final-test guard is file-based and per output path: the audit reproduced that a second run to a different `--json-out` with the same manifest succeeds. The artifact reported here remains the single recorded run on clean commit `9bcd2b1`; a persistent lock/ledger is not implemented.
- Bootstrap intervals treat 300 pooled user-seed rows as independent and ignore seed clustering; per-seed standard deviations are reported separately.
- No claim that production readiness is approved.

## 5. Next acceptance criteria from the baseline

1. Run the canonical protocol on an approved real or public dataset with a pre-registered relevance definition and a fresh untouched final-test manifest.
2. Resolve the objective-weight conflict between validation and final-test multi-item labels using a new prospective validation set, not post-hoc tuning on the locked final test.
3. Add a browser runner with Chromium system libraries and execute the committed Studio/Ops acceptance and accessibility checks across desktop, tablet and mobile.
4. Add shared infrastructure integration evidence (external transactional store with tenant isolation, external IdP, KMS/HSM signing, SIEM/WORM audit forwarding) before any production approval claim.
5. Define and measure tested SLOs on fixed production-like hardware, including recommendation-stage latency, error rate, queue lag and recovery time.
6. Add a persistent final-test consumption ledger so any second final evaluation is refused across output paths, and report seed-clustered or hierarchical confidence intervals.

> **Release-candidate final pass note (2026-12-24):** this baseline documents the earlier quality pass. Current counts and evidence are **423 passed, 1 skipped, 88.83% branch coverage**, 12 research-toolkit tests, `verify_artifacts.py` VERIFIED, final-code cloud-browser acceptance of 7 Studio tabs and 5 Ops tabs, API security headers and Studio reranking controls. Item 6 is now addressed in the real-data research toolkit: an append-only hash-chained global ledger existed with 10 frozen entries, and the release-candidate runners reserve keys before scoring and finalize them after scoring (frozen artifacts predate reservation and remain legacy entries). The 2026-12-24 canonical-eval script still has only its per-output-path guard. See [`FINAL_RELEASE_REPORT.md`](FINAL_RELEASE_REPORT.md).
