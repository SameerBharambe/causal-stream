# Industry Benchmark Positioning

Generated at 2026-12-24T07:23:01Z.

## Position statement

CausalStream now has a research-grade, multi-domain, real-data evaluation harness with a global final-test lock, clustered uncertainty, a canonical protocol per dataset, an auditable license/checksum registry, real-propensity OPE diagnostics, and probability calibration. It does **not** have evidence that it beats FAANG, top-lab systems or published state-of-the-art records. Every claim below is tied to an evidence category, and category B numbers are context only.

## How the protocols align with community practice

| Dataset / domain | Community practice (category B context) | Protocol used here | Alignment and differences |
|---|---|---|---|
| MovieLens 32M | Leave-one-out or temporal splits; full-catalog ranking is standard in papers (e.g., SASRec/Sequential rec literature) | Per-user chronological three-band split with strict timestamp bands, 600-user cohort, shared sampled candidates (positives + 99 negatives), 3 seeds | Uses canonical per-user temporal evaluation but sampled candidates and a cohort, so numbers are not comparable to full-catalog leaderboards. |
| Last.fm HetRec 2011 | Grouped per-user 80/10/10 splits; full-catalog NDCG in content/CF papers | Grouped non-temporal 80/10/10, 3 seeds, full-catalog for popularity/ItemKNN/BPR/TwoTower, shared sampled for engine rankers | No timestamps exist in the dataset, so a non-temporal grouped split is the standard defensible choice; the mixed full/sampled scopes are labeled. |
| KuaiRec v2.0 | Temporal splits on big_matrix; watch_ratio labels; dense small_matrix used for unbiased evaluation | Global 80/90-percentile timestamp cutoffs, 600-user cohort, watch_ratio>=2 binary relevance, 3 seeds, shared sampled candidates + full-catalog subset + dense small-matrix diagnostic | Follows KuaiRec's binary watch_ratio convention and uses both matrices, but the dense diagnostic is not a temporal holdout and full-catalog ranking is partial. |
| Amazon Reviews 2023 | Per-user chronological leave-last-out on 5-core categories | Deduplicated (user,item) leave-one-out holding out last two items, train support >=5, cohort <=400, shared sampled candidates, 3 seeds | Aligns with leave-one-out practice; cohort size and sampled candidates differ from full-catalog papers. |
| Criteo 1TB | Day-level train/test splits, AUC and log loss (e.g., DeepFM/DCN papers) | One shard (1,529,035 rows), row-index 70/15/15 split, hashed wide logistic + numeric logistic + compact MLP, validation-fit temperature scaling, block bootstrap | Far smaller scope than published 7-day/24-day benchmarks; calibration metrics (ECE, Brier) are the emphasis; shard-only label is mandatory in any citation. |
| Open Bandit Dataset | OPE with known propensities (IPS/SNIPS/DR/DRos/Switch-DR), cluster bootstrap | Men campaign random/men days 0-2 fit, days 3-6 eval, two known-propensity target policies, unique-timestamp cluster bootstrap, overlap/ESS diagnostics | Follows OBD pipeline conventions (Saito et al. 2020); context-free reward model and one campaign limit scope; no production policy claims. |
| MIND, Yelp, full Criteo, KuaiRand, KuaiSAR, YOOCHOOSE, Retailrocket, Netflix | Standard benchmarks in news, local reviews, CTR, randomized short-video and session domains | Not acquired (license, 403, size, registration) | Registered as blocked with reasons; no numbers exist and no claims are made. |

## Evidence category scorecard

| Category | What exists in this repository | Strength | Main gap |
|---|---|---|---|
| A - direct real-data head-to-head | 10 final locked artifacts across movies, music, short video, 4 Amazon categories, cross-category transfer, OBD, Criteo; 12+ open baselines; paired cluster/hierarchical bootstrap; global final lock | Real data, frozen manifests, honest negative results, exact protocol equality within each table | Baselines are compact in-repo implementations; engine ranking is on sampled candidates for most datasets; no third-party reproduction |
| B - published/leaderboard context | Cited dataset papers and protocol conventions; no reproduced leaderboard numbers | Transparent context | No direct SOTA comparison is possible without matched protocols; not claimed |
| C - single-system descriptive | CTR calibration metrics and temperature-scaling deltas; OPE estimator diagnostics; full-pipeline latency/funnel on small subcohorts | Operationally useful, reproducible | Small subcohorts, CPU-only timing, no traffic-level service metrics |
| D - synthetic/controlled | Existing unit tests, failure injection, stress and simulated benchmarks; research toolkit tests | Kept separate, not mixed into real-data claims | Not evidence of real-world performance |
| E - unverified/external | No external audit or independent rerun yet | None claimed | Third-party rerun and publication peer review are future work |

## Where the program is competitive (as engineering practice)

- **Evaluation governance**: a content-addressed global final-test ledger that refuses reuse across output paths, serialized ledger writers, immutable manifests, split-time leakage guards in the ranking runners (history/truth overlap assertions or by-construction exclusion plus band/window checks), and validation artifacts that never touch the ledger. The ledger is consumed at artifact write after scoring rather than reserved pre-run (see `PUBLICATION_REPRODUCIBILITY_REPORT.md` for exact scope), which is still stronger than typical ad-hoc benchmark scripts and is useful for publication review.
- **Statistical hygiene**: clustered bootstrap (users, impressions, row blocks) and hierarchical seed bootstrap, with explicit warnings for 3-seed inference, plus unadjusted p-values labeled descriptive.
- **Coverage breadth**: five distinct task families on real data: sequential ranking, implicit CF, short-video watch-ratio ranking, off-policy evaluation with real propensities, CTR probability calibration, and cross-category zero-shot transfer.
- **License and provenance discipline**: 17 registered dataset records, checksums for raw and processed files, explicit commercial-claim flags, blocked datasets recorded rather than hidden.
- **Honest reporting**: negative results are reported (engine below ItemKNN on Last.fm sampled scope; target popularity beating zero-shot transfer; estimator disagreement under poor OPE overlap; weak compact SASRec/two-tower baselines).

## Gaps versus top labs / FAANG-style benchmark programs

- **Scale**: no billion-row training, no GPU models, no large deep ranking architectures (DLRM/DCN/DeepFM at scale), no full 1 TB Criteo, no full-catalog engine evaluation on 87k-200k item catalogs.
- **Dataset access**: MIND, Yelp, KuaiRand, full Criteo and others are blocked or out of budget; news, local reviews, randomized-exposure and search+recommendation domains are uncovered.
- **Baselines**: compact reference implementations rather than tuned official codebases; results cannot support claims about the best achievable performance of SASRec, BPR, two-tower or deep CTR families.
- **Online evidence**: no A/B tests, no live traffic, no production latency SLAs; OPE is limited to research policies on one campaign.
- **Default pipeline readiness**: the full retrieval-to-slate engine shows low NDCG@10, weak retrieval recall and repeat-exposure violations on the MovieLens and KuaiRec seed-7 subcohorts (view history is not suppressed, and large-catalog retrieval misses positives); Amazon subcohorts perform better. Fixing view-history repeat suppression and vectorized full-catalog retrieval is required before any production-readiness claim.
- **Independent verification**: no external replication, no peer-reviewed publication, no leaderboard submission.

## Market-ready claims allowed by this evidence

- Allowed: "CausalStream includes an auditable multi-domain real-data evaluation harness with a global final-test lock, clustered statistics, license registry and reproducible artifacts, and reports mixed, dataset-dependent ranking results against open baselines."
- Allowed (with labels): dataset-specific observed results, with partial-scope and license qualifiers (e.g., one Criteo shard; OBD men campaign; four Amazon categories; research-only datasets).
- Not allowed: "CausalStream beats FAANG / top labs / published state of the art", "state-of-the-art NDCG/AUC", "production CTR uplift", "full Criteo/Amazon/MovieLens leaderboard result", or any commercial/revenue claim derived from MovieLens, Amazon, Criteo or other non-commercial-flagged datasets.

## Recommended next steps (in priority order)

1. Independent rerun from the published manifests and report on a second machine; publish per-user arrays or a verification script for the ledger hash chain.
2. Full-catalog engine evaluation at MovieLens/KuaiRec scale (vectorized scoring) to remove the sampled-candidate caveat.
3. Acquire MIND under a user-accepted license, full Criteo with adequate storage, and KuaiRand for randomized-exposure validation.
4. Replace compact baselines with tuned reference implementations (e.g., official SASRec, LightGCN, DeepFM/DCN) under identical protocols.
5. Increase seeds (>=10) and cohort sizes where budget allows; apply multiplicity control for confirmatory comparisons.
