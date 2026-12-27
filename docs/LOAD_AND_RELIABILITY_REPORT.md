# Load and Reliability Report — 2026-12-25

This report records local load, stress and restart checks for the CausalStream
customer API. **It is a single-host synthetic baseline, not a production SLO
certification and not evidence of high availability.** All runs were local,
loopback-only, and cost nothing. Nothing was deployed or published.

## Claim boundary and environment

| Item | Value |
| --- | --- |
| Target | `deploy/load/local_target.py`: one customer API process and one Ops API process (uvicorn, single process each) |
| State | SQLite control-plane snapshot, audit JSONL, durable ingestion and feature-history DBs in `/tmp/causalstream_load_target` |
| Tenant | One synthetic tenant `acme`, per-key QPS limit 100,000, monthly quota 10,000,000, generic HTTP rate limiter disabled |
| Seed data | 64 synthetic catalog items (8 groups), 8 synthetic users, 64 synthetic impression/click events |
| Host | Shared Linux VM, 4 logical CPUs, 15 GiB RAM, x86_64, Python 3.12.3; API on `127.0.0.1:8100`, plain HTTP, no TLS |
| Load generator | k6 v2.4.0 (`commit/dd9395906d`, `go1.26.11`, linux/amd64), tarball SHA-256 `5a5ecf23529ccf93135bc7e5b0c1cd5126ecf5f2672e22eed1556a0ab74abb87`; run on the same VM as the target |
| Tracing | Enabled with W3C `traceparent` generation; no OTLP collector endpoint configured during these runs |
| Host contention | **Present.** The VM was shared with parallel build, scan and test processes from other workstreams. `load average` was 5.24 (1 min) at the end of the stress run on a 4-CPU host. Latency numbers are indicative and are not a fixed-hardware benchmark. |

## Workload

`deploy/load/k6_read_path.js` cycles each iteration through a fixed mix:
3/20 `GET /healthz`, 4/20 `GET /v1/overview`, 4/20
`GET /v1/recommendations/overview`, 6/20
`POST /v1/recommendations/preview` (`user_id=uN`, `k=10`, two context features)
and 3/20 `POST /v1/rank` (`user_id=uN`, `k=10`, two context features), with
10 ms sleep per iteration. Every authenticated request sends `X-API-Key`; the
script checks HTTP 200, JSON shape, expected payload fields, business errors,
and presence of the response `traceparent` header. Pre-set k6 thresholds:
steady (`http_req_failed<1%`, `checks>99%`, `business_errors<1`,
`preview_duration`/`rank_duration` p95<500 ms and p99<1000 ms, `overview_duration`
p95<250 ms); stress (`http_req_failed<2%`, `checks>98%`, `business_errors<5`,
`preview_duration`/`rank_duration` p95<1500 ms and p99<3000 ms). Thresholds were
not relaxed after observing results.

Exact commands (k6 binary downloaded to `/tmp`, not committed):

```bash
.venv/bin/python deploy/load/local_target.py &      # waits for /healthz and seeds data
K6=/tmp/k6bin/k6-v2.4.0-linux-amd64/k6
$K6 run -e SCENARIO=smoke  -e SUMMARY_OUT=.../k6_smoke.json      deploy/load/k6_read_path.js
$K6 run -e SCENARIO=steady -e VUS=5  -e DURATION=30s -e SUMMARY_OUT=.../k6_steady_5vus.json deploy/load/k6_read_path.js
$K6 run -e SCENARIO=steady -e VUS=10 -e DURATION=30s -e SUMMARY_OUT=.../k6_steady.json      deploy/load/k6_read_path.js
$K6 run -e SCENARIO=stress -e SUMMARY_OUT=.../k6_stress.json     deploy/load/k6_read_path.js
```

Raw summaries and logs: `docs/acceptance/production-uplift-20261225/load/`
(`k6_*.json`, `k6_*.log`, `k6_version.txt`, `recovery_check.json`,
`target_access_log_phase1.log`, `target_access_log_restart.log`,
`cpu_samples.txt`).

## Measured results

Latency values are k6 HTTP duration in milliseconds across all requests in the
scenario (client-observed, includes localhost stack and k6 overhead). The
"k6 exit" column is the k6 process exit code; 99 means at least one pre-set
threshold was crossed.

| Scenario | VUs / shape | Requests | Throughput | P50 | P95 | P99 | Max | HTTP fail | Business errors | Rate-limited | k6 exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke | 1 VU, 3 s | 133 | 44.1 req/s | 10.39 | 23.65 | 34.43 | 179.22 | 0.0% | 0 | 0 | 0 |
| Steady A | 5 VUs, 30 s | 796 | 26.1 req/s | 66.16 | 599.26 | 772.39 | 2,885.04 | 0.0% | 0 | 0 | 99 |
| Steady B | 10 VUs, 30 s | 1,343 | 44.3 req/s | 120.45 | 533.61 | 756.07 | 5,229.49 | 0.0% | 0 | 0 | 99 |
| Stress | ramp 0→25 (10 s)→50 (20 s)→0 (10 s) | 361 | 361 requests in the 40 s scenario (7.2 req/s reported over the 50 s run including ramp-down) | 1,038.31 | 4,318.77 | 15,120.25 | 19,736.19 | 0.0% | 0 | 0 | 99 |

Per-endpoint latency (ms):

| Scenario | `preview` P50 / P95 / P99 | `rank` P50 / P95 / P99 | `overview`+`recommendations_overview` P95 | `healthz` P95 |
| --- | --- | --- | --- | --- |
| Smoke | 18.16 / 33.25 / 34.40 | 13.73 / 17.13 / 18.04 | 14.24 | 5.68 |
| Steady A (5 VUs) | 409.66 / 692.33 / 796.32 | 89.40 / 168.05 / 203.56 | 119.43 | 44.59 |
| Steady B (10 VUs) | 390.53 / 641.54 / 749.30 | 140.95 / 269.34 / 331.64 | 228.27 | 119.24 |
| Stress | 2,260.53 / 16,098.64 / 18,828.26 | 1,054.33 / 5,794.59 / 6,458.32 | 4,273.42 | 2,177.20 |

- **Trace propagation:** `trace_header_present` rate was 1.00 in every scenario
  (every authenticated response carried a syntactically valid `traceparent`).
  The access log recorded `trace_id`, `span_id`, `trace_flags` and
  `trace_sampled` for requests; no access-log line was dropped in the load
  target log.
- **Correctness under load:** zero HTTP failures, zero business/validation
  errors, zero 429 responses across all runs (rate limiting was disabled in
  this isolated target; per-tenant quotas are not exercised here).
- **Threshold outcome:** Steady A and B stayed error-free but crossed the
  pre-set `preview_duration` p95<500 ms threshold (692 ms and 642 ms).
  Stress crossed `preview_duration` and `rank_duration` thresholds. These are
  reported as failures against the intended operating envelope, not hidden.
- **CPU and memory (sampled from `/proc/<pid>/stat` and `/proc/<pid>/status`):**
  Steady A used 34.43 CPU-seconds over 30 s (about 1.15 of one core) with VmRSS
  about 123 MB. Stress used 66.65 CPU-seconds over 49 s (about 1.36 of one
  core) and VmRSS rose to about 256 MB. Steady B CPU sampling was invalidated by
  a leftover sampler window and is not reported. RSS growth is reported as an
  observation from one short run; it is not evidence of a leak.
- **Host contention:** other workstream processes were active during these
  runs (load average 5.24 on 4 vCPUs at the end of stress). The 5-VU run had
  higher tail latency than the 10-VU run, consistent with host contention plus
  queueing; ordering is not interpreted as a capacity curve.

## Degraded and recovery behavior

Process-kill check (`docs/acceptance/production-uplift-20261225/load/recovery_check.json`):

1. The load target was stopped. A probe to `GET /readyz` failed with
   `URLError` in 0.274 s, confirming the endpoint was not served.
2. The target was restarted. `/readyz` returned 200 after 5.239 s.
3. The first `POST /v1/recommendations/preview` returned 200 with 10 items in
   0.100 s and included a `traceparent` response header.

The launcher recreates its synthetic SQLite files on restart, so this check
proves process restart and readiness recovery, not durable state recovery. The
existing pytest suite covers SQLite control-plane persistence, revision
conflicts and audit recovery separately.

## Observations and risks

1. **The preview path is the CPU bottleneck.** It is single-process Python and
   becomes the dominant latency source above a few concurrent clients. Even at
   5 VUs the pre-set preview P95 target (500 ms) was crossed on this host.
2. **Head-of-line blocking affects health checks.** Under stress, `/healthz`
   P95 rose to 2.18 s because liveness shares the saturated API process. A
   production deployment should separate liveness/readiness from the serving
   pool at the orchestration layer (process/worker isolation) and size workers
   from a fixed-hardware test.
3. **Throughput collapses under overload.** The stress ramp drove mean preview
   latency to 5.9 s and P99 to 15.1 s. The k6 thresholds correctly failed.
   Admission control, bounded concurrency in the API process and horizontal
   replication with a shared database are needed before making capacity claims.
4. **No 429 responses were observed** because the generic limiter was disabled
   and the tenant QPS limit was set high for load generation. Rate-limit
   behavior is covered by existing tests, not by this load report.
5. **Trace export overhead was not measured** because no OTLP collector was
   configured. Export failure isolation and payload format are covered by
   `tests/test_tracing.py`; production export overhead needs a pilot
   measurement.

## Proposed SLO targets (targets only, not certified)

These are engineering targets to validate on fixed hardware after scaling
work, derived from the observed bottleneck. They are not met by the current
single-process configuration.

| Workload | Target | Measurement gate |
| --- | --- | --- |
| Read/rank mix (10 VUs, 30 min) | HTTP error rate < 0.5%; `preview` P95 ≤ 500 ms, P99 ≤ 1000 ms; `rank` P95 ≤ 300 ms | k6 steady scenario with thresholds on fixed hardware and no co-tenant build load |
| Burst (ramp to 2× steady VUs, 10 min) | HTTP error rate < 1%; no sustained throughput collapse; recovery to steady latency within 60 s | k6 stress scenario plus host CPU/memory capture |
| Overload protection | 429 responses only above configured quotas; `Retry-After` present; no 5xx | k6 spike scenario against enabled limiter |
| Health isolation | `/healthz` and `/readyz` P95 ≤ 100 ms under peak serving load | separate health probe measurement |
| Restart/recovery | Time to ready ≤ 30 s with `readyz` 200; no audit-integrity regression | kill/restart check on persistent state |
| OTLP export | exporter failure rate 0% at pilot volume; request P95 delta ≤ 5% with export enabled | A/B run with local collector |

## Tracing bridge added with this workstream

`src/causal_stream/tracing.py` adds a zero-dependency OpenTelemetry-compatible
bridge used by `install_request_observability`:

- One SERVER span per request with W3C `traceparent` continuation, a new unique
  span id, low-cardinality route template (`http.route`), method, scheme, status
  code, request id and error type only. Child spans (`recommendation.rank`,
  `recommendation.preview`) are created with the `span(...)` context manager.
- JSON access logs include `trace_id`, `span_id`, `trace_flags` and
  `trace_sampled`. Responses carry `traceparent` (and validated `tracestate`)
  when tracing is enabled.
- `CAUSALSTREAM_TRACING=0` disables tracing while keeping `X-Request-ID`.
- Export is opt-in: `CAUSALSTREAM_OTEL_EXPORTER_OTLP_ENDPOINT` (base URL,
  `/v1/traces` appended when absent), or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
  (full URL), or `OTEL_EXPORTER_OTLP_ENDPOINT` (base URL). Optional variables:
  `CAUSALSTREAM_OTEL_SERVICE_NAME`, `CAUSALSTREAM_OTEL_SAMPLE_RATIO`
  (0–1, default 1.0), `CAUSALSTREAM_OTEL_EXPORT_TIMEOUT_SECONDS` (default 2.0),
  `CAUSALSTREAM_OTEL_QUEUE_SIZE` (default 2048), `CAUSALSTREAM_OTEL_MAX_BATCH_SIZE`
  (default 64), `CAUSALSTREAM_OTEL_SCHEDULE_DELAY_SECONDS` (default 0.5).
- Spans are batched to an OTLP/HTTP JSON collector from one daemon worker with a
  bounded queue (new spans are dropped and counted when full). Exporter failures
  and non-2xx responses are counted and never propagate to requests. Endpoints
  must be `http(s)` URLs without embedded credentials, query or fragment.
- Request bodies, query strings, headers, credentials and raw user identifiers
  are never added to spans. URLs with credentials or malformed schemes are
  rejected and tracing falls back to no export.
- Documented limits: OTLP/HTTP JSON only (no gRPC, no `OTEL_EXPORTER_OTLP_HEADERS`
  auth header forwarding), one exporter batch per service/scope group, tracing
  export overhead not measured under load, and in-process spans are not durable
  telemetry.

Tests: `tests/test_tracing.py` (33 tests) covers parsing/validation (including
future-version flags), sampling, shutdown flush,
child-span linkage, middleware headers/logs and route templates, secret
non-leakage, local mock OTLP collector payload, HTTP 500 collector and raising
exporter isolation, queue overflow, disabled mode, and both real apps.

## Limitations

- Synthetic catalog of 64 items; large-catalog retrieval and ANN performance
  are not measured here.
- Short runs (3–40 s), no soak test, no multi-hour memory/queue observation.
- Single host, loopback, no TLS, no reverse proxy, no shared Postgres, no
  multiple replicas, no database contention beyond local SQLite writes from
  the synthesized tenant bootstrap.
- Host was shared with other build/scan workstreams; absolute latency may
  overstate or understate a quiet VM.
- k6 and the API share the same 4 vCPUs, so the load generator competes with
  the target.
- No failure injection beyond a process kill; no network partition, disk
  exhaustion, collector outage or database failover was exercised.
- This report does not certify SLOs, high availability, production capacity or
  production readiness.
