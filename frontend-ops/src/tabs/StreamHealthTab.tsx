import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { opsFetch } from "../api";
import { useOpsAction, useOpsApi } from "../hooks";
import type {
  OpsDeadLetterEntry,
  OpsDeadLetterList,
  OpsDeadLetterReplayResult,
  OpsHealth,
  OpsIngestionResponse,
} from "../types";
import type { OpsTabProps } from "../App";
import {
  Card,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  Stat,
  StatusText,
  formatFixed,
  formatNumber,
  formatTime,
} from "../components/ui";

type Sample = {
  label: string;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  lag: number | null;
};

const tooltipStyle = {
  backgroundColor: "var(--cs-tooltip-bg)",
  border: "1px solid rgb(var(--cs-line))",
  borderRadius: "10px",
  fontSize: "12px",
  color: "rgb(var(--cs-text-strong))",
};

export function StreamHealthTab({ conn, onDisconnect }: OpsTabProps) {
  const { data, loading, error, status, refresh } = useOpsApi<OpsHealth>(conn, "/v1/ops/health", 5000);
  const ingestionApi = useOpsApi<OpsIngestionResponse>(conn, "/v1/ops/ingestion");
  const deadAction = useOpsAction();
  const replayAction = useOpsAction();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [selectedTenant, setSelectedTenant] = useState("");
  const [dlqScope, setDlqScope] = useState<"events" | "features">("events");
  const [dlqLimit, setDlqLimit] = useState("50");
  const [deadLetters, setDeadLetters] = useState<OpsDeadLetterList | null>(null);
  const [replayResult, setReplayResult] = useState<OpsDeadLetterReplayResult | null>(null);

  useEffect(() => {
    if (!ingestionApi.data) return;
    const rows = ingestionApi.data.tenants;
    if (rows.length === 0) return;
    if (!selectedTenant || !rows.some((row) => row.tenant_id === selectedTenant)) {
      setSelectedTenant(rows[0].tenant_id);
    }
  }, [ingestionApi.data, selectedTenant]);

  useEffect(() => {
    if (!data) return;
    setSamples((current) => {
      const next = [
        ...current,
        {
          label: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
          p50: data.latency.p50_ms,
          p95: data.latency.p95_ms,
          p99: data.latency.p99_ms,
          lag: data.stream.lag_s,
        },
      ];
      return next.slice(-40);
    });
  }, [data]);

  if (loading && !data) {
    return (
      <div>
        <PageHeader
          title="Stream & engine health"
          description="Ring-buffer handoff, drop rate, stream lag and rank latency. Snapshot polls every 5 seconds."
        />
        <LoadingBlock label="Loading stream and engine health…" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div>
        <PageHeader
          title="Stream & engine health"
          description="Ring-buffer handoff, drop rate, stream lag and rank latency. Snapshot polls every 5 seconds."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!data) return null;

  function parseDlqLimit(): number | null {
    const value = Number(dlqLimit);
    if (!Number.isInteger(value) || value < 1 || value > 1000) return null;
    return value;
  }

  async function loadOpsDeadLetters() {
    const limitValue = parseDlqLimit();
    if (!selectedTenant || limitValue === null) {
      await deadAction.run(async () => {
        throw new Error("Select a tenant and a whole-number limit between 1 and 1000.");
      });
      return;
    }
    const result = await deadAction.run(() =>
      opsFetch<OpsDeadLetterList>(
        conn,
        `/v1/ops/ingestion/dead-letters?tenant_id=${encodeURIComponent(selectedTenant)}&scope=${dlqScope}&limit=${limitValue}`,
      ),
    );
    if (result) {
      setDeadLetters(result);
      setReplayResult(null);
    }
  }

  async function replayOpsDeadLetters() {
    const limitValue = parseDlqLimit();
    if (!selectedTenant || limitValue === null) {
      await replayAction.run(async () => {
        throw new Error("Select a tenant and a whole-number limit between 1 and 1000.");
      });
      return;
    }
    const result = await replayAction.run(() =>
      opsFetch<OpsDeadLetterReplayResult>(conn, "/v1/ops/ingestion/dead-letters/replay", {
        method: "POST",
        body: { tenant_id: selectedTenant, scope: dlqScope, limit: limitValue },
      }),
    );
    if (result) {
      setReplayResult(result);
      ingestionApi.refresh();
      if (deadLetters) {
        const refreshed = await deadAction.run(() =>
          opsFetch<OpsDeadLetterList>(
            conn,
            `/v1/ops/ingestion/dead-letters?tenant_id=${encodeURIComponent(selectedTenant)}&scope=${dlqScope}&limit=${limitValue}`,
          ),
        );
        if (refreshed) setDeadLetters(refreshed);
      }
    }
  }

  const s = data.stream;
  const lat = data.latency;
  const hasLatency = lat.count > 0 && lat.p99_ms !== null;
  const chartData = samples.filter((sample) => sample.p99 !== null);

  return (
    <div>
      <PageHeader
        title="Stream & engine health"
        description="Ring-buffer handoff, drop rate, stream lag and rank latency. Snapshot polls every 5 seconds."
        actions={
          <>
            <StatusText tone={s.native_cpp_loaded ? "green" : "amber"}>
              {s.native_cpp_loaded ? "Native C++20 ring loaded" : "Python deque fallback"}
            </StatusText>
            <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
              {loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      {error ? <div className="mb-5"><ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} /></div> : null}
      {!s.native_cpp_loaded ? (
        <div className="mb-5">
          <Notice tone="amber" title="Native C++20 ring not loaded">
            The ctypes bridge fell back to a Python deque. Events still flow and are counted, but throughput is not the
            lock-free path. Build <span className="mono">cpp_engine</span> and make the native library discoverable at startup.
          </Notice>
        </div>
      ) : null}

      <div className="metric-strip grid-cols-2 xl:grid-cols-5">
        <Stat bare label="Engine" value={<span className="text-[16px]">{s.engine}</span>} hint={`Handoff: ${s.handoff_mode}`} tone={s.native_cpp_loaded ? "green" : "amber"} />
        <Stat bare label="Processed events" value={formatNumber(s.processed_events, 0)} hint={`${formatNumber(s.dropped_events, 0)} dropped`} />
        <Stat bare label="Drop rate" value={`${(s.drop_rate * 100).toFixed(4)}%`} hint="Dropped / (processed + dropped)" tone={s.drop_rate > 0 ? "amber" : "green"} />
        <Stat bare label="Queue depth" value={formatNumber(s.queue_depth, 0)} hint={`Ring capacity ${formatNumber(s.ring_capacity, 0)}`} />
        <div className="col-span-2 min-w-0 xl:col-span-1">
          <Stat bare label="Lag since last event" value={s.lag_s === null ? <span className="text-[16px]">No events</span> : `${formatFixed(s.lag_s, 2)} s`} hint={s.last_event_ts ? formatTime(s.last_event_ts) : "No stream events yet"} tone={s.lag_s !== null && s.lag_s > 5 ? "amber" : "zinc"} />
        </div>
      </div>

      <div className={`mt-5 grid items-start gap-5 ${hasLatency ? "xl:grid-cols-[1.35fr_1fr]" : ""}`}>
        <Card
          title="Latency history"
          subtitle="Observed while this page is open"
          action={
            <span className="num text-[11.5px] text-faint">
              {lat.count} measured {lat.count === 1 ? "request" : "requests"}
            </span>
          }
        >
          {!hasLatency ? (
            <EmptyState title="No ranking latency samples yet">
              No ranking traffic has been measured yet. Percentiles appear after <span className="mono">POST /v1/rank</span>{" "}
              requests reach a tenant.
            </EmptyState>
          ) : (
            <>
              <div className="metric-strip mb-4 grid-cols-2 sm:grid-cols-4">
                <Metric label="p50" value={`${formatFixed(lat.p50_ms, 2)} ms`} />
                <Metric label="p95" value={`${formatFixed(lat.p95_ms, 2)} ms`} />
                <Metric label="p99" value={`${formatFixed(lat.p99_ms, 2)} ms`} tone={lat.p99_ms !== null && lat.p99_ms > 20 ? "text-warning" : "text-strong"} />
                <Metric label="max" value={`${formatFixed(lat.max_ms, 2)} ms`} />
              </div>
              {chartData.length >= 2 ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 6, right: 10, left: -12, bottom: 0 }}>
                      <CartesianGrid stroke="var(--cs-chart-grid)" vertical={false} />
                      <XAxis dataKey="label" tick={{ fill: "var(--cs-chart-tick)", fontSize: 10 }} tickLine={false} axisLine={false} minTickGap={28} />
                      <YAxis tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} unit=" ms" />
                      <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: "rgb(var(--cs-text-muted))" }} />
                      <Line type="monotone" dataKey="p50" name="p50 ms" stroke="var(--cs-chart-accent)" strokeWidth={1.5} dot={false} connectNulls isAnimationActive={false} />
                      <Line type="monotone" dataKey="p95" name="p95 ms" stroke="var(--cs-chart-warning)" strokeWidth={1.5} dot={false} connectNulls isAnimationActive={false} />
                      <Line type="monotone" dataKey="p99" name="p99 ms" stroke="var(--cs-chart-danger)" strokeWidth={1.5} dot={false} connectNulls isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <EmptyState title="Collecting samples…">
                  One snapshot is recorded. The next 5-second poll adds a second point and starts the chart. History begins
                  when this page opens.
                </EmptyState>
              )}
              <p className="mt-3 text-[11px] leading-relaxed text-faint">
                SLO guardrail: p99 &lt; 20 ms for <span className="mono">/v1/rank</span>. The p99 value turns amber above it.
              </p>
            </>
          )}
        </Card>

        <div className="min-w-0 space-y-5">
          <Card title="Ring buffer & handoff" subtitle="Native SPSC ring-buffer diagnostics">
            <dl className="space-y-3 text-sm">
              <Row label="Native library loaded" value={s.native_cpp_loaded ? "Yes" : "No (fallback)"} />
              <Row label="Engine path" value={s.engine} mono />
              <Row label="Ring capacity" value={formatNumber(s.ring_capacity, 0)} mono />
              <Row label="Queue depth" value={formatNumber(s.queue_depth, 0)} mono />
              <Row label="Handoff mode" value={s.handoff_mode} mono />
              <Row label="Processed events" value={formatNumber(s.processed_events, 0)} mono />
              <Row label="Dropped events" value={formatNumber(s.dropped_events, 0)} mono />
              <Row label="Drop rate" value={`${(s.drop_rate * 100).toFixed(4)}%`} mono />
              <Row label="Last event" value={s.last_event_ts ? formatTime(s.last_event_ts) : "No events yet"} />
            </dl>
          </Card>
          <Card title="Alert conditions" subtitle="Current threshold checks">
            <div className="divide-y divide-line text-xs">
              <CheckRow label="p99 latency above 20 ms" tripped={lat.p99_ms !== null && lat.p99_ms > 20} value={lat.p99_ms === null ? "No samples" : `${formatFixed(lat.p99_ms, 2)} ms`} />
              <CheckRow label="Any dropped events" tripped={s.dropped_events > 0} value={formatNumber(s.dropped_events, 0)} />
              <CheckRow label="Native ring unavailable" tripped={!s.native_cpp_loaded} value={s.native_cpp_loaded ? "Loaded" : "Fallback active"} />
              <CheckRow label="Stream lag above 5 s" tripped={s.lag_s !== null && s.lag_s > 5} value={s.lag_s === null ? "No events" : `${formatFixed(s.lag_s, 2)} s`} />
            </div>
          </Card>
        </div>
      </div>

      <div className="mt-5">
        <Card
          title="Durable ingestion & recovery"
          subtitle="Per-tenant event log, feature history and dead-letter triage · cross-tenant actions are audited"
          action={
            <div className="flex items-center gap-2">
              <span className="num text-[11.5px] text-faint">
                {ingestionApi.data
                  ? `${ingestionApi.data.total} ${ingestionApi.data.total === 1 ? "tenant" : "tenants"}`
                  : ""}
              </span>
              <button
                type="button"
                className="btn-ghost"
                onClick={ingestionApi.refresh}
                disabled={ingestionApi.loading}
              >
                {ingestionApi.loading ? "Refreshing…" : "Refresh ingestion"}
              </button>
            </div>
          }
        >
          {ingestionApi.error ? (
            <ErrorBlock
              message={ingestionApi.error}
              status={ingestionApi.status}
              onRetry={ingestionApi.refresh}
              onDisconnect={onDisconnect}
            />
          ) : ingestionApi.loading && !ingestionApi.data ? (
            <LoadingBlock label="Loading durable ingestion status…" />
          ) : ingestionApi.data ? (
            <>
              {(!ingestionApi.data.durable_event_log_configured ||
                !ingestionApi.data.durable_feature_history_configured) && (
                <div className="mb-4">
                  <Notice tone="amber" title="Durable ingestion partially configured">
                    Event log:{" "}
                    {ingestionApi.data.durable_event_log_configured ? "configured" : "not configured"}. Feature history:{" "}
                    {ingestionApi.data.durable_feature_history_configured ? "configured" : "not configured"}. Dead-letter
                    actions for an unconfigured store return HTTP 409.
                  </Notice>
                </div>
              )}
              <div className="metric-strip grid-cols-1 sm:grid-cols-3">
                <Stat
                  bare
                  label="Events stored"
                  value={formatNumber(ingestionApi.data.totals.events_stored, 0)}
                  hint="Durable SQLite event log across all tenants"
                />
                <Stat
                  bare
                  label="Open dead letters"
                  value={formatNumber(ingestionApi.data.totals.dead_letters_open, 0)}
                  hint="Events + feature history awaiting triage or replay"
                  tone={ingestionApi.data.totals.dead_letters_open > 0 ? "amber" : "green"}
                />
                <Stat
                  bare
                  label="Feature records"
                  value={formatNumber(ingestionApi.data.totals.feature_records, 0)}
                  hint="Bitemporal feature history rows across all tenants"
                />
              </div>
              <p className="mt-2 text-[11px] text-faint">{ingestionApi.data.note}</p>

              {ingestionApi.data.tenants.length === 0 ? (
                <div className="mt-4">
                  <EmptyState title="No tenants to inspect">
                    Create a tenant first. Durable ingestion status appears per tenant after the first write.
                  </EmptyState>
                </div>
              ) : (
                <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Durable ingestion table">
                  <table className="w-full min-w-[980px] border-collapse">
                    <thead>
                      <tr>
                        <th className="th">Tenant</th>
                        <th className="th">Event log</th>
                        <th className="th">Events</th>
                        <th className="th">Open DLQ</th>
                        <th className="th">Feature history</th>
                        <th className="th">Feature records</th>
                        <th className="th">Accepted</th>
                        <th className="th">Duplicates</th>
                        <th className="th">Late</th>
                        <th className="th">Event lag</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ingestionApi.data.tenants.map((row) => (
                        <tr key={row.tenant_id}>
                          <td className="td mono text-strong">{row.tenant_id}</td>
                          <td className="td">
                            <StatusText tone={row.event_log_enabled ? "green" : "zinc"}>
                              {row.event_log_enabled ? "Ready" : "Off"}
                            </StatusText>
                          </td>
                          <td className="td mono">{formatNumber(row.event_count ?? 0, 0)}</td>
                          <td className="td mono">
                            {formatNumber(
                              (row.dead_letters_open ?? 0) + (row.feature_dead_letters_open ?? 0),
                              0,
                            )}
                          </td>
                          <td className="td">
                            <StatusText tone={row.feature_history_enabled ? "green" : "zinc"}>
                              {row.feature_history_enabled ? "Ready" : "Off"}
                            </StatusText>
                          </td>
                          <td className="td mono">{formatNumber(row.feature_records ?? 0, 0)}</td>
                          <td className="td mono">{formatNumber(row.accepted_total ?? 0, 0)}</td>
                          <td className="td mono">{formatNumber(row.duplicates_total ?? 0, 0)}</td>
                          <td className="td mono">{formatNumber(row.late_total ?? 0, 0)}</td>
                          <td className="td mono">
                            {row.watermark_lag_s === null || row.watermark_lag_s === undefined
                              ? "—"
                              : `${formatFixed(row.watermark_lag_s, 2)} s`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="mt-5 border-t border-line pt-4">
                <h3 id="ops-dlq-heading" className="text-[13px] font-semibold text-strong">
                  Dead-letter triage
                </h3>
                <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
                  Load open dead letters for one tenant, then replay them. Replay retries each entry, records an audit
                  event, and keeps entries that remain invalid open with the validation reason.
                </p>
                <div className="mt-3 grid gap-3 md:grid-cols-[minmax(0,1fr)_170px_150px_auto_auto] md:items-end">
                  <div>
                    <label className="label" htmlFor="ops-dlq-tenant">
                      Tenant
                    </label>
                    <select
                      id="ops-dlq-tenant"
                      className="input"
                      value={selectedTenant}
                      onChange={(e) => {
                        setSelectedTenant(e.target.value);
                        setDeadLetters(null);
                        setReplayResult(null);
                      }}
                      disabled={deadAction.busy || replayAction.busy}
                    >
                      {(ingestionApi.data?.tenants ?? []).map((row) => (
                        <option key={row.tenant_id} value={row.tenant_id}>
                          {row.tenant_id}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="label" htmlFor="ops-dlq-scope">
                      Scope
                    </label>
                    <select
                      id="ops-dlq-scope"
                      className="input"
                      value={dlqScope}
                      onChange={(e) => {
                        setDlqScope(e.target.value as "events" | "features");
                        setDeadLetters(null);
                        setReplayResult(null);
                      }}
                      disabled={deadAction.busy || replayAction.busy}
                    >
                      <option value="events">Events</option>
                      <option value="features">Feature history</option>
                    </select>
                  </div>
                  <div>
                    <label className="label" htmlFor="ops-dlq-limit">
                      Limit (1–1000)
                    </label>
                    <input
                      id="ops-dlq-limit"
                      className="input mono"
                      value={dlqLimit}
                      onChange={(e) => setDlqLimit(e.target.value)}
                      inputMode="numeric"
                      disabled={deadAction.busy || replayAction.busy}
                    />
                  </div>
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={loadOpsDeadLetters}
                    disabled={deadAction.busy || replayAction.busy || !selectedTenant}
                  >
                    {deadAction.busy ? "Loading…" : "Load dead letters"}
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={replayOpsDeadLetters}
                    disabled={deadAction.busy || replayAction.busy || !selectedTenant}
                  >
                    {replayAction.busy ? "Replaying…" : "Replay dead letters"}
                  </button>
                </div>
                {deadAction.error ? (
                  <div className="mt-3">
                    <Notice tone="red">{deadAction.error}</Notice>
                  </div>
                ) : null}
                {replayAction.error ? (
                  <div className="mt-3">
                    <Notice tone="red">{replayAction.error}</Notice>
                  </div>
                ) : null}
                {replayResult ? (
                  <div className="mt-3">
                    <Notice tone={replayResult.failed.length > 0 ? "amber" : "green"}>
                      Dead-letter replay finished for {replayResult.tenant_id}: {replayResult.replayed} replayed,{" "}
                      {replayResult.failed.length} still invalid.
                    </Notice>
                  </div>
                ) : null}
                {replayResult && replayResult.failed.length > 0 ? (
                  <ul className="mt-2 space-y-1 text-[11.5px] text-muted">
                    {replayResult.failed.map((item) => (
                      <li key={item.id}>
                        <span className="mono text-faint">#{item.id}</span> {item.reason}
                      </li>
                    ))}
                  </ul>
                ) : null}
                {deadLetters ? (
                  deadLetters.count === 0 ? (
                    <div className="mt-3">
                      <EmptyState title="No open dead letters">
                        Tenant {deadLetters.tenant_id} has no rejected {deadLetters.scope === "events" ? "events" : "feature records"} waiting.
                      </EmptyState>
                    </div>
                  ) : (
                    <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Dead-letter entries table">
                      <table className="w-full min-w-[620px] border-collapse">
                        <thead>
                          <tr>
                            <th className="th">ID</th>
                            <th className="th">Target</th>
                            <th className="th">Reason</th>
                            <th className="th">Failed</th>
                          </tr>
                        </thead>
                        <tbody>
                          {deadLetters.entries.map((entry: OpsDeadLetterEntry) => (
                            <tr key={entry.id}>
                              <td className="td mono">{entry.id}</td>
                              <td className="td mono">
                                {entry.event_id ??
                                  ([entry.entity_id, entry.feature_name].filter(Boolean).join(" / ") || "—")}
                              </td>
                              <td className="td">{entry.reason}</td>
                              <td className="td mono">{formatTime(entry.failed_at)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )
                ) : (
                  <p className="mt-3 text-[11.5px] text-faint">
                    Select a tenant and load dead letters to inspect the open queue.
                  </p>
                )}
              </div>
            </>
          ) : null}
        </Card>
      </div>
    </div>
  );
}

function Metric({ label, value, tone = "text-strong" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="metric-cell !p-3">
      <div className="text-[11.5px] font-medium text-faint">{label}</div>
      <div className={`num mono mt-1 text-[15px] ${tone}`}>{value}</div>
    </div>
  );
}

function Row({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex justify-between gap-3">
      <dt className="text-faint">{label}</dt>
      <dd className={`text-right text-body ${mono ? "mono" : ""}`}>{value}</dd>
    </div>
  );
}

function CheckRow({ label, tripped, value }: { label: string; tripped: boolean; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3 py-2.5 first:pt-0 last:pb-0">
      <span className="text-muted">{label}</span>
      <span className="flex items-center gap-2.5">
        <span className="mono text-[11px] text-faint">{value}</span>
        <StatusText tone={tripped ? "amber" : "green"}>{tripped ? "Tripped" : "OK"}</StatusText>
      </span>
    </div>
  );
}
