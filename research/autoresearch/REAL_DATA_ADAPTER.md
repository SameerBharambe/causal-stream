# Real-Data Adaptation of the Isolated Autoresearch Loop

The upstream `autoresearch` method is preserved unchanged under `results/` and
`results.tsv` for synthetic, CPU-second experiments. This file records how the
same controlled loop is applied to real data without contaminating protected
test evidence.

## Separation rules

1. The real-data research toolkit lives in `research/benchmarks/csbench/` and
   the runners in `research/benchmarks/run_*.py`. It is research-only and is not
   imported by `src/causal_stream/`.
2. Autoresearch decisions on real data may read **validation artifacts only**.
   `research/autoresearch/real_data_gate.py` refuses any artifact whose stage is
   `final_test`, that carries a `final_test_lock` receipt, or whose path contains
   `final`.
3. Real-data runs use fixed datasets, splits and seeds (7, 13, 42) recorded in
   immutable manifests and a global final-test ledger. A candidate change is
   evaluated on a validation split; the protected final test is consumed once by
   the benchmark runner, never during iteration.
4. The gate writes an append-only log at `research/autoresearch/results_real.tsv`
   with one row per candidate comparison and a conservative keep/discard rule:
   keep only if the candidate improves on the baseline and the seed-level 95%
   hierarchical interval supports the improvement; otherwise discard.
5. Production code is never edited by this loop. A candidate that survives must
   still be ported to `src/causal_stream/` with normal tests and review.

## First recorded real-data gate

```
.venv/bin/python research/autoresearch/real_data_gate.py \
  --artifact research/experiments/lastfm2k-validation-20261224/validation.json \
  --candidate cs_engine_relevance --baseline cs_engine_default \
  --note "relevance-only objective vs default multi-objective"
```

The row appended to `results_real.tsv` is the real-data equivalent of an
autoresearch keep/discard decision. On the Last.fm validation artifact the
relevance-only objective does not clear the conservative seed-interval rule, so
it is discarded as a research-loop "improvement" even though the final test
later shows a small positive paired difference on sampled candidates. This is
intentional: validation noise must not promote changes.

## Relationship to the synthetic harness

- Synthetic harness: `harness.py`, `prepare.py`, `configs/baseline.json`,
  `results.tsv` (fixed 60-user/120-item generator; category D evidence).
- Real-data toolkit: `research/benchmarks/` runners with frozen manifests,
  leakage checks, clustered statistics and the global final-test lock
  (categories A/C evidence).
- Synthetic and real artifacts are never merged into the same table; see
  `research/benchmarks/BENCHMARK_MATRIX.md`.
