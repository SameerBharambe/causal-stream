# Local load-test profiles

These files run local load checks against a seeded, single-host CausalStream
API. They are test fixtures, not production deployment configuration.

## Files

- `local_target.py` — starts the customer API (default `127.0.0.1:8100`) and
  Ops API (`127.0.0.1:8101`) with SQLite state in `/tmp/causalstream_load_target`,
  one synthetic tenant, a 64-item synthetic catalog and 64 seeded interaction
  events. It disables the generic HTTP rate limiter and sets the tenant QPS
  limit high for load generation. It prints `{"status":"ready", ...}` after
  readiness checks pass and writes `ready.json` in the state directory.
- `k6_read_path.js` — k6 scenario for a mixed read/rank workload. Environment
  variables: `BASE_URL` (default `http://127.0.0.1:8100`), `API_KEY` (default
  is the synthetic load-test key printed in `local_target.py`), `SCENARIO`
  (`smoke`, `steady`, `stress`; default `steady`), `VUS`, `DURATION`,
  `SUMMARY_OUT` (path for the k6 JSON summary), `TRACE_CHECK` (default `1`).
  Custom metrics: `preview_duration`, `rank_duration`, `overview_duration`,
  `health_duration`, `business_errors`, `rate_limited`, `trace_header_present`.

## Run

```bash
.venv/bin/python deploy/load/local_target.py &
curl -s http://127.0.0.1:8100/readyz

# k6 v2.4.0 binary is not vendored. Download it into /tmp and run:
/tmp/k6bin/k6-v2.4.0-linux-amd64/k6 run \
  -e SCENARIO=steady -e VUS=10 -e DURATION=30s \
  -e SUMMARY_OUT=/tmp/k6_steady.json \
  deploy/load/k6_read_path.js

kill %1   # stop the local target
```

The seeded tenant and API key are synthetic test values and must never be used
outside a local test target. See `docs/LOAD_AND_RELIABILITY_REPORT.md` for
measured results and limits.
