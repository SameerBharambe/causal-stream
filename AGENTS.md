# AGENTS.md — GeoCausalEngine

Repository conventions for contributors and AI coding agents:

- **Split architecture:** Keep offline spatial/forecasting/DML modules (`src/geo_causal_engine/`) strictly separated from the zero-allocation C++20 online hot path (`cpp_engine/lockfree_ring.hpp`).
- **Leakage invariants:** All feature store reads must enforce `event_ts <= as_of_ts`; all time-series benchmarks must use expanding walk-forward splits.
- **Mandatory checks:** `uv run pytest -v`, `uv run bandit -r src/ -ll`, `uv run python benchmarks/run_bench.py`, and `cmake -S cpp_engine -B build && cmake --build build`.
