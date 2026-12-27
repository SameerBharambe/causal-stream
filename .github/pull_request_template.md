## Summary

Briefly describe the change and the problem it solves.

## Type of Change

- [ ] Bug fix
- [ ] New feature or model upgrade
- [ ] Refactor or documentation only
- [ ] Benchmark or metric update (include dataset, sample size, seed and status)

## Verification

- [ ] `uv lock --check`
- [ ] `uv run ruff check src tests benchmarks`
- [ ] `uv run ruff format --check src tests benchmarks`
- [ ] `uv run mypy src/causal_stream`
- [ ] `uv run bandit -r src/ -ll`
- [ ] `CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q --cov=causal_stream --cov-report=term-missing` (needs `--extra postgres` and `pgserver==0.1.4`; see `CONTRIBUTING.md`)
- [ ] `uv run --no-sync python benchmarks/run_bench.py` (when models, ranking or evaluation changed)
- [ ] `uv run --no-sync python research/benchmarks/verify_artifacts.py`
- [ ] `cd frontend && npm run typecheck && npm run build && node scripts/design-check.mjs` (when Studio or Ops changed)
- [ ] `cd frontend-ops && npm run typecheck && npm run build` (when Ops changed)
- [ ] C++ build and tests (when `cpp_engine/` changed)
- [ ] Helm and Terraform validation (when `deploy/` changed)

## Safety and Compatibility

- [ ] No secrets, real user data or unverified benchmark numbers are included.
- [ ] Public APIs and existing C++/Python baseline behavior remain backward-compatible, or the change is documented.
- [ ] Rollout, feature-store, or tenant-isolation behavior is covered by tests when changed.
- [ ] Documentation and the handoff file are updated when scope or limits change.
