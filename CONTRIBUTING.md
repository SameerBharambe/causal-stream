# Contributing to CausalStream

## Set up the environment

Use Python 3.12 and `uv` for reproducible installs from `uv.lock`:

```bash
uv python install 3.12
uv sync --frozen --extra dev --extra postgres
```

CPU PyTorch is needed for neural-ranker tests and benchmarks:

```bash
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
```

The full coverage gate includes PostgreSQL-backed tests. Install the test-only
embedded PostgreSQL package (pinned; it is not part of `uv.lock`):

```bash
uv pip install --python .venv/bin/python pgserver==0.1.4
```

## Quality gates

Run the same checks as CI before you open a pull request:

```bash
uv lock --check
uv run --frozen ruff check src tests benchmarks
uv run --frozen ruff format --check src tests benchmarks
uv run --frozen mypy src/causal_stream
uv run --frozen bandit -r src/ -ll
CAUSALSTREAM_TEST_POSTGRES_EMBEDDED=1 uv run --no-sync pytest -q --cov=causal_stream --cov-report=term-missing
uv run --no-sync python benchmarks/run_bench.py
uv run --no-sync python research/benchmarks/verify_artifacts.py
```

The synthetic public benchmark is CPU-safe and does not download external data:

```bash
uv run --no-sync python benchmarks/run_recsys_public_eval.py \
  --dataset synthetic --max-rows 4000 --seed 7 --n-bootstrap 25 \
  --json-out /tmp/recsys.json
```

Heavy public datasets (`movielens_1m`, `criteo_uplift`, `obp`) download only when you pass `--dataset` explicitly. Record the dataset revision, sample size, seed and status (`MEASURED`, `SYNTHETIC` or `NOT_EXECUTED`) for every reported metric. Never add unverified numbers.

When a change touches the other surfaces, also run:

```bash
# Frontends
cd frontend && npm ci && npm run typecheck && npm run build && node scripts/design-check.mjs
cd frontend-ops && npm ci && npm run typecheck && npm run build

# C++20 ring (ASan/UBSan and Release)
cmake -S cpp_engine -B build-asan -DENABLE_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
cmake -S cpp_engine -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j
ctest --test-dir build-rel --output-on-failure

# Deploy templates
helm lint deploy/helm/causalstream
helm template causalstream deploy/helm/causalstream > /tmp/causalstream-rendered.yaml
terraform fmt -check -recursive deploy/terraform
terraform -chdir=deploy/terraform init -backend=false -input=false
terraform -chdir=deploy/terraform validate
```

## Code conventions

- Python is formatted by Ruff (line length 100) and type-checked by mypy. Add type hints to public functions and keep docstrings on public modules, classes and routes.
- TypeScript is strict. Do not use `any` or disable type checks without a comment that explains why.
- Keep the offline Python plane and the zero-allocation C++20 ring (`cpp_engine/`) separate.
- Feature reads must enforce `event_ts <= as_of_ts`. Promotion gates must fail closed and bind to current policy, catalog and contract state.
- Do not commit secrets, local environment files, virtual environments, build folders or generated datasets. Use environment variables for credentials.
- Follow `.editorconfig` and keep files UTF-8 with LF line endings.
- Keep comments short and factual. Explain why a decision is needed, not what the next line does.

## Commit and branch conventions

- Write short imperative subjects in the present tense, at most 72 characters, with no trailing period (for example, `Fix coverage gate in CI`).
- Keep one logical change per commit. Use the body to state why the change is needed, the risk and the verification run.
- Reference issue or register IDs (for example, `FIX-48` or `BLK-05`) when a commit closes or updates one.
- Branch from `main` with a descriptive name (`fix/...`, `feat/...`, `docs/...`, `release/...`). Do not rewrite shared history or force-push `main`.
- Prefer squash merge for a pull request so `main` keeps one commit per change.
- Never commit secrets, credentials, local environment files, datasets, logs outside acceptance evidence or build output.

## Pull request process

1. Keep one logical change per pull request and describe risk, rollout impact and rollback.
2. Complete the pull request template and include tests for behavior changes.
3. Update `README.md` / `HANDOFF.md` when scope, limits, endpoints or benchmark results change.
4. All six CI jobs must pass: lint/types/lock/SAST, Python tests and benchmarks, frontends, C++ sanitizers, deploy validation and Docker smoke.
5. Security issues go through the private process in [SECURITY.md](SECURITY.md), not a public issue.
6. Repository settings on `main` should require a pull request, all CI checks, CODEOWNERS review (`.github/CODEOWNERS`) and no force pushes.
