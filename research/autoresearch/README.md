# CausalStream Autoresearch Workspace

This directory adapts the controlled autonomous research loop from
[Karpathy's `autoresearch`](https://github.com/karpathy/autoresearch)
(commit `228791fb499afffb54b46200aca536f79142f117`, cloned locally under
`upstream/`, untracked) to CausalStream. The upstream project trains a small
language model on a GPU. CausalStream does not copy its model or training code.
It reuses the method: a reproducible baseline, one bounded change at a time,
a fixed evaluation protocol, an immutable experiment log, and a keep/discard
decision.

## Isolation

- This workspace is research-only. It is not a runtime dependency.
- `upstream/` holds the unmodified upstream checkout for reference and is
  ignored by Git (the upstream repository declares no license file).
- Experiments never edit the production engine directly. A candidate change is
  first measured through a configuration or a subclass in this workspace.
  Only a reproducible improvement with a clear product rationale is ported to
  `src/causal_stream/` with normal tests and review.
- No GPU, paid compute or external service is used. Runs take seconds on CPU.

## Files

| File | Purpose |
| :--- | :--- |
| `program.md` | Instructions for the research agent: protocol, budget, decision rule. |
| `prepare.py` | Writes the fixed dataset and split manifest (`results/dataset_manifest.json`). |
| `harness.py` | Runs the experiment matrix, paired bootstrap intervals and weight sensitivity; appends to `results.tsv` and writes JSON artifacts. |
| `results.tsv` | Append-only experiment history. Never edit earlier rows. |
| `results/` | Raw run records, manifests and the latest summary. |
| `configs/baseline.json` | Frozen baseline configuration and protocol constants. |

## Dataset and protocol

- Generator: `benchmarks/run_recommendation_bench.py::_synthetic_dataset` with
  60 users, 120 items, embedding dimension 8, 6 categories (fixed by the
  benchmark script). It is synthetic; no real customer data is used.
- Seeds: 7, 13, 42, 101, 2024. Seed 42 is the published benchmark seed; the
  others are only for variance and confidence intervals, not for tuning.
- Split: per-user temporal holdout (`holdout_fraction=0.25`), strict
  `event_ts < split_ts`, knowledge time capped at the split time.
- Primary metric: NDCG@10. Secondary: Recall@10, MRR, retrieval recall,
  candidate coverage, diversity and latency.
- Comparators: popularity and full-catalog embedding-cosine baselines under the
  same constraints. The engine is also compared with the default
  multi-objective configuration, availability-renormalized weights,
  relevance-only weights, and diagnostic subclass scorers.

## Run

```bash
.venv/bin/python research/autoresearch/prepare.py
.venv/bin/python research/autoresearch/harness.py
```

The harness refuses to overwrite an existing experiment id unless `--force` is
passed. Use a new `--experiment-id` for each new hypothesis.

## Upstream method note

Upstream `autoresearch` uses one editable file (`train.py`), a fixed wall-clock
budget, and `val_bpb` as the single metric, and logs to `results.tsv`. This
adaptation keeps the fixed evaluation protocol and the one-change-per-row rule
but uses task-specific metrics instead of one universal metric, as required for
recommendation and causal evaluation.

## Real-data adaptation

The synthetic harness above is unchanged. The same keep/discard discipline is
applied to real-data validation artifacts by
[`real_data_gate.py`](real_data_gate.py), documented in
[`REAL_DATA_ADAPTER.md`](REAL_DATA_ADAPTER.md), with an append-only log at
`results_real.tsv`. The gate refuses protected final-test artifacts, so
autoresearch decisions can never be steered by the global final-test set.
