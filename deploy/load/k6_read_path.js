import http from "k6/http";
import { check, sleep } from "k6";
import { Counter, Rate, Trend } from "k6/metrics";

// Local read/rank load profile for CausalStream. It is a baseline test profile,
// not a production SLO certification. Configure with environment variables:
//   BASE_URL, API_KEY, SCENARIO=steady|stress|smoke, SUMMARY_OUT, TRACE_CHECK=1
const BASE_URL = (__ENV.BASE_URL || "http://127.0.0.1:8100").replace(/\/$/, "");
const API_KEY = __ENV.API_KEY || "cs_load_test_key_12345678";
const SCENARIO = __ENV.SCENARIO || "steady";
const SUMMARY_OUT = __ENV.SUMMARY_OUT || "";
const TRACE_CHECK = (__ENV.TRACE_CHECK || "1") !== "0";

const headers = {
  "X-API-Key": API_KEY,
  "Content-Type": "application/json",
};

const scenarios = {
  smoke: {
    executor: "constant-vus",
    vus: 1,
    duration: "3s",
    gracefulStop: "5s",
  },
  steady: {
    executor: "constant-vus",
    vus: Number(__ENV.VUS || 10),
    duration: __ENV.DURATION || "30s",
    gracefulStop: "10s",
  },
  stress: {
    executor: "ramping-vus",
    startVUs: 0,
    stages: [
      { target: 25, duration: "10s" },
      { target: 50, duration: "20s" },
      { target: 0, duration: "10s" },
    ],
    gracefulRampDown: "10s",
    gracefulStop: "10s",
  },
};

const thresholdsByScenario = {
  smoke: {
    http_req_failed: ["rate<0.01"],
    checks: ["rate>0.99"],
    business_errors: ["count<1"],
  },
  steady: {
    http_req_failed: ["rate<0.01"],
    checks: ["rate>0.99"],
    business_errors: ["count<1"],
    preview_duration: ["p(95)<500", "p(99)<1000"],
    rank_duration: ["p(95)<500", "p(99)<1000"],
    overview_duration: ["p(95)<250"],
  },
  stress: {
    http_req_failed: ["rate<0.02"],
    checks: ["rate>0.98"],
    business_errors: ["count<5"],
    preview_duration: ["p(95)<1500", "p(99)<3000"],
    rank_duration: ["p(95)<1500", "p(99)<3000"],
  },
};

export const options = {
  scenarios: { [SCENARIO]: scenarios[SCENARIO] || scenarios.steady },
  thresholds: thresholdsByScenario[SCENARIO] || thresholdsByScenario.steady,
  summaryTrendStats: ["avg", "min", "med", "max", "p(90)", "p(95)", "p(99)"],
};

const healthDuration = new Trend("health_duration", true);
const overviewDuration = new Trend("overview_duration", true);
const previewDuration = new Trend("preview_duration", true);
const rankDuration = new Trend("rank_duration", true);
const businessErrors = new Counter("business_errors");
const rateLimited = new Counter("rate_limited");
const traceHeaderPresent = new Rate("trace_header_present");

function getJson(path, duration, label, withAuth = true) {
  const params = { headers: withAuth ? headers : {}, tags: { endpoint: label } };
  const response = http.get(`${BASE_URL}${path}`, params);
  duration.add(response.timings.duration, { endpoint: label });
  if (response.status === 429) {
    rateLimited.add(1);
  }
  if (withAuth && TRACE_CHECK) {
    const traceHeader = response.headers["Traceparent"] || response.headers["traceparent"];
    traceHeaderPresent.add(Boolean(traceHeader));
  }
  const ok = check(response, {
    [`${label}: status 200`]: (r) => r.status === 200,
    [`${label}: JSON body`]: (r) => {
      try {
        return typeof r.json() === "object" && r.json() !== null;
      } catch (_err) {
        return false;
      }
    },
  });
  if (!ok) businessErrors.add(1);
  return response;
}

function postJson(path, payload, duration, label) {
  const params = { headers, tags: { endpoint: label } };
  const response = http.post(`${BASE_URL}${path}`, JSON.stringify(payload), params);
  duration.add(response.timings.duration, { endpoint: label });
  if (response.status === 429) {
    rateLimited.add(1);
  }
  if (TRACE_CHECK) {
    const traceHeader = response.headers["Traceparent"] || response.headers["traceparent"];
    traceHeaderPresent.add(Boolean(traceHeader));
  }
  const ok = check(response, {
    [`${label}: status 200`]: (r) => r.status === 200,
    [`${label}: expected JSON field`]: (r) => {
      try {
        const body = r.json();
        if (label === "preview") return Array.isArray(body.items) && Array.isArray(body.funnel);
        return Array.isArray(body.items) || Array.isArray(body.slate) || typeof body === "object";
      } catch (_err) {
        return false;
      }
    },
  });
  if (!ok) businessErrors.add(1);
  return response;
}

export function setup() {
  const ready = http.get(`${BASE_URL}/readyz`, { tags: { endpoint: "readyz" } });
  const health = http.get(`${BASE_URL}/healthz`, { tags: { endpoint: "healthz" } });
  if (ready.status !== 200 || health.status !== 200) {
    throw new Error(`target not ready: readyz=${ready.status} healthz=${health.status}`);
  }
  return { startedAt: new Date().toISOString() };
}

export default function () {
  const slot = __ITER % 20;
  const user = `u${(__VU + __ITER) % 8}`;
  if (slot < 3) {
    getJson("/healthz", healthDuration, "healthz", false);
  } else if (slot < 7) {
    getJson("/v1/overview", overviewDuration, "overview");
  } else if (slot < 11) {
    getJson("/v1/recommendations/overview", overviewDuration, "recommendations_overview");
  } else if (slot < 17) {
    postJson(
      "/v1/recommendations/preview",
      { user_id: user, context_features: { device: 1, hour: 20 }, k: 10 },
      previewDuration,
      "preview",
    );
  } else {
    postJson(
      "/v1/rank",
      { user_id: user, context_features: { device: 1, hour: 20 }, k: 10 },
      rankDuration,
      "rank",
    );
  }
  sleep(0.01);
}

function metricValue(data, name, key) {
  const metric = data.metrics[name];
  if (!metric) return "n/a";
  const values = metric.values || {};
  const value = values[key];
  return typeof value === "number" ? value.toFixed(2) : "n/a";
}

export function handleSummary(data) {
  const lines = [
    `scenario=${SCENARIO}`,
    `iterations=${metricValue(data, "iterations", "count")}`,
    `http_reqs=${metricValue(data, "http_reqs", "count")}`,
    `http_req_failed=${metricValue(data, "http_req_failed", "rate")}`,
    `http_req_duration_p50=${metricValue(data, "http_req_duration", "med")}`,
    `http_req_duration_p95=${metricValue(data, "http_req_duration", "p(95)")}`,
    `http_req_duration_p99=${metricValue(data, "http_req_duration", "p(99)")}`,
    `preview_p95=${metricValue(data, "preview_duration", "p(95)")}`,
    `preview_p99=${metricValue(data, "preview_duration", "p(99)")}`,
    `rank_p95=${metricValue(data, "rank_duration", "p(95)")}`,
    `rank_p99=${metricValue(data, "rank_duration", "p(99)")}`,
    `business_errors=${metricValue(data, "business_errors", "count")}`,
    `rate_limited=${metricValue(data, "rate_limited", "count")}`,
    `trace_header_present=${metricValue(data, "trace_header_present", "rate")}`,
  ];
  const summary = lines.join("\n") + "\n";
  const result = { stdout: summary };
  if (SUMMARY_OUT) {
    result[SUMMARY_OUT] = JSON.stringify(data, null, 2);
  }
  return result;
}
