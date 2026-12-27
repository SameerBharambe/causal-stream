# AGENTS.md — CausalStream

Repository conventions for contributors and AI coding agents:

- **Split architecture:** Keep offline PIT/forecasting/DML/ranking modules (`src/causal_stream/`) strictly separated from the zero-allocation C++20 online streaming path (`cpp_engine/lockfree_ring.hpp`).
- **Leakage invariants:** All feature store reads must enforce `event_ts <= as_of_ts`; all time-series benchmarks must use expanding walk-forward splits.
- **Mandatory checks:** `uv lock --check`, `uv run ruff check src tests benchmarks`, `uv run ruff format --check src tests benchmarks`, `uv run mypy src/causal_stream`, `uv run bandit -r src/ -ll`, `uv run pytest -q --cov=causal_stream --cov-report=term-missing`, and `uv run python benchmarks/run_bench.py`. The coverage gate is 85% branch coverage in `pyproject.toml`. For touched surfaces also run frontend typecheck/build, C++ CMake build/tests, Helm/Terraform validation, or Docker build/import smoke as described in `CONTRIBUTING.md` and `.github/workflows/ci.yml`.
