# CausalStream Research Agent Instructions

You are the research agent for the CausalStream recommendation engine.
Read `README.md` first. This workspace is isolated from production code.

## Goal

Find reproducible, scientifically defensible improvements to CausalStream's
recommendation retrieval, ranking, re-ranking, calibration, cold-start and
causal-evaluation behavior. Do not optimize a single synthetic number at the
cost of product honesty.

## Fixed protocol

1. Baseline: `default` configuration in `configs/baseline.json` on seed 42,
   plus seeds 7, 13, 101 and 2024 for paired uncertainty. Do not use seeds to
   tune a final test set; seeds are evaluation replicates.
2. Change exactly one thing per experiment row. Write the hypothesis and the
   exact change before running.
3. Use the same dataset generator, split rule, eligibility rules, `k=10` and
   candidate budget unless the hypothesis is about one of those.
4. Record in `results.tsv`: experiment id, hypothesis, change, seeds, baseline
   metric, result metric, delta, 95% CI, runtime, status (`keep`, `discard` or
   `crash`), decision and notes.
5. Keep an improvement only when the paired difference versus the baseline is
   positive across seeds with a 95% interval that excludes zero, or when the
   change fixes a clear correctness/fairness defect (for example, missing
   signals diluting available weights). Never keep a regression.
6. Port a kept change to `src/causal_stream/` only if it is general (not tied
   to the synthetic generator), documented, and covered by tests. Re-run the
   benchmark and the repository checks after porting.
7. Update the summary of accepted and rejected experiments in
   `results/accepted_rejected.md`.

## Metrics

- Retrieval: Recall@K, hit rate@K, candidate union coverage.
- Ranking: NDCG@K with full-ground-truth IDCG@K, MRR, MAP, Recall@K, Precision@K, AUC.
- Calibration: Brier, log loss, ECE.
- Quality: diversity, novelty, catalog coverage, repetition.
- Serving: P50/P95/P99 latency and throughput on the documented host.
- OPE: IPS, SNIPS, DR, DRos, Switch-DR, ESS, support and coverage diagnostics.
  OPE validation lives in `benchmarks/run_ope_validation.py`.

## Budget

Each run must finish under 60 seconds on 2 logical CPUs. No GPU, no paid API,
no network dataset download, no changes to the protected working tree.

## Scope mapping (12 research areas)

The isolated harness is intentionally narrow; validation for the other areas lives in the repository benchmark suite and tests, and is not claimed as harness coverage:

| Area | Where validated |
| :--- | :--- |
| 1. Candidate retrieval quality | Harness (`harness.py`: recall@10, pool recall@50, union recall, candidate funnel) |
| 2. Ranking quality | Harness per-user NDCG@10, MRR/MAP/precision/recall/AUC via engine parity check (`engine.evaluate`) |
| 3. Multi-objective ranking | Harness (`default_multi_objective`, `relevance_only`, weight sensitivity, legacy dilution ablation) |
| 4. Re-ranking and diversity | Harness (`relevance_no_rerank`, repeat-suppression ablation, engine quality metrics) |
| 5. Calibration | Repository `benchmarks/run_bench.py` and `benchmarks/run_recsys_public_eval.py` (ECE, temperature scaling) |
| 6. Cold-start behavior | Harness cold-start NDCG slice and engine tests |
| 7. Feature freshness / point-in-time correctness | Repository tests (`tests/test_recommendation.py`, feature/PIT tests) and `run_bench.py` PIT vs leaky check |
| 8. Serving latency and throughput | Harness P50/P95/P99 latency; `benchmarks/run_recommendation_bench.py` and `run_bench.py` throughput/latency |
| 9. Counterfactual evaluation (OPE) | `benchmarks/run_ope_validation.py` (9 known-ground-truth scenarios) and `run_recsys_public_eval.py` |
| 10. Propensity estimation | Repository exploration/bandit tests and OPE log contract; not measured by this harness |
| 11. Policy robustness | Repository OPE gate/refutation tests and `run_ope_validation.py` bias/coverage scenarios; not measured by this harness |
| 12. Safety and fairness constraints | Repository recommendation constraint tests (sponsored caps, exclusions, category/seller limits) and segment-safety tests; not measured by this harness |

## Provenance note

`results.tsv` has no `git_dirty` column. Rows for exp-002 and exp-003 record `git_commit=45c47f4` because the fixed engine was still uncommitted on that base commit at run time; the fixes were committed in `7a49768`. Benchmark JSON manifests separate from the harness record `git_dirty: true` where applicable. The TSV is retained without rewriting as the experiment history.

**Metric correction:** exp-001 through exp-003 used slate-only IDCG (the ideal DCG was computed from the returned top-10 labels, not all held-out relevant items). A 2026-12-24 audit found that 47 of 60 users have two holdout relevant items, so those NDCG values were inflated. The harness now calls `ndcg_at_k_from_truth` and the corrected rerun is appended as exp-004; older rows are kept unchanged as historical records. Do not compare exp-004 values directly with exp-001..003 values.

## Decision rule

If the cosine baseline remains better on NDCG@10 for the default
multi-objective configuration, report that finding. An honest negative result
is a valid research outcome. Show whether a relevance-first configuration
closes the gap and explain the trade-off.
