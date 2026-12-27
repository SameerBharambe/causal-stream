import { useOpsApi } from "../hooks";
import type { OpsHealth } from "../types";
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
  formatUptime,
  titleCase,
  type Tone,
} from "../components/ui";

export function stageTone(stage: string): Tone {
  if (stage === "prod_100") return "green";
  if (stage === "rolled_back") return "red";
  if (stage === "shadow") return "zinc";
  return "amber";
}

export function OpsOverviewTab({ conn, onDisconnect }: OpsTabProps) {
  const { data, loading, error, status, refresh } = useOpsApi<OpsHealth>(conn, "/v1/ops/health", 10000);

  if (loading && !data) {
    return (
      <div>
        <PageHeader
          title="Platform overview"
          description="Tenant health, rollout state and background guardrails across the platform. Updates every 10 seconds."
        />
        <LoadingBlock label="Loading platform health…" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div>
        <PageHeader
          title="Platform overview"
          description="Tenant health, rollout state and background guardrails across the platform. Updates every 10 seconds."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!data) return null;
  const h = data;
  const kill = h.global_kill_switch.engaged;
  const stages = Object.entries(h.rollouts.by_stage).sort((a, b) => b[1] - a[1]);

  return (
    <div>
      <PageHeader
        title="Platform overview"
        description="Tenant health, rollout state and background guardrails across the platform. Updates every 10 seconds."
        actions={
          <>
            <StatusText tone={kill || h.status !== "ok" ? "red" : "green"}>
              {kill ? "Global kill switch engaged" : h.status === "ok" ? "Platform healthy" : "Platform degraded"}
            </StatusText>
            <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
              {loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      {error ? <div className="mb-5"><ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} /></div> : null}
      {kill ? (
        <div className="mb-5">
          <Notice tone="red" title="Global kill switch engaged">
            Every tenant receives the deterministic top-popular fallback slate. Reason: {h.global_kill_switch.reason || "none recorded"}.
          </Notice>
        </div>
      ) : null}

      <div className="metric-strip grid-cols-2 xl:grid-cols-5">
        <Stat
          bare
          label="Tenants"
          value={formatNumber(h.tenants.total, 0)}
          hint={`${h.tenants.active} active · ${h.tenants.suspended} suspended`}
          tone={h.tenants.suspended > 0 ? "amber" : "zinc"}
        />
        <Stat
          bare
          label="Rank requests"
          value={formatNumber(h.traffic.requests_total, 0)}
          hint={`${formatNumber(h.traffic.errors_total, 0)} error responses`}
        />
        <Stat
          bare
          label="p99 rank latency"
          value={h.latency.p99_ms === null ? "No samples" : `${formatFixed(h.latency.p99_ms, 2)} ms`}
          hint={h.latency.p99_ms === null ? "No rank calls yet" : `${h.latency.count} requests measured`}
          tone={h.latency.p99_ms !== null && h.latency.p99_ms > 20 ? "amber" : "zinc"}
        />
        <Stat
          bare
          label="Stream engine"
          value={<span className="text-[16px]">{h.stream.native_cpp_loaded ? "C++20 ring" : "Python fallback"}</span>}
          hint={`${formatNumber(h.stream.processed_events, 0)} processed · ${formatNumber(h.stream.dropped_events, 0)} dropped`}
          tone={h.stream.native_cpp_loaded ? "green" : "amber"}
        />
        <div className="col-span-2 min-w-0 xl:col-span-1">
          <Stat
            bare
            label="Audit entries"
            value={formatNumber(h.audit_entries, 0)}
            hint={`${h.audit_integrity.valid ? "Hash chain valid" : "Hash chain INVALID"} · ${h.audit_integrity.persisted ? "JSONL persisted" : "in-memory"} · uptime ${formatUptime(h.uptime_s)}`}
            tone={h.audit_integrity.valid ? "zinc" : "red"}
          />
        </div>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1.15fr_1fr]">
        <div className="min-w-0 space-y-5">
          <Card
            title="Rollouts by stage"
            subtitle="Tenant rollout position and latest gate state"
            action={
              <span className="text-[11.5px] text-faint">
                {h.tenants.total} {h.tenants.total === 1 ? "tenant" : "tenants"}
              </span>
            }
          >
            {h.rollouts.rows.length === 0 ? (
              <EmptyState title="No tenants exist yet">
                Create the first tenant from the Tenants tab, then issue customer keys for Studio.
              </EmptyState>
            ) : (
              <>
                <div className="mb-4 flex flex-wrap items-baseline gap-x-6 gap-y-2 border-b border-line pb-3">
                  {stages.map(([stage, count]) => (
                    <div key={stage} className="flex items-baseline gap-2">
                      <span className="text-[11.5px] text-faint">{titleCase(stage)}</span>
                      <span className="num text-[15px] font-semibold text-strong">{count}</span>
                    </div>
                  ))}
                </div>
                <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Rollout states table">
                  <table className="w-full min-w-[520px] border-collapse">
                    <thead>
                      <tr>
                        <th className="th">Tenant</th>
                        <th className="th">Stage</th>
                        <th className="th">Candidate policy</th>
                        <th className="th">Last gate</th>
                        <th className="th">Kill switch</th>
                      </tr>
                    </thead>
                    <tbody>
                      {h.rollouts.rows.map((row) => (
                        <tr key={row.tenant_id}>
                          <td className="td mono font-medium text-strong">{row.tenant_id}</td>
                          <td className="td"><StatusText tone={stageTone(row.stage)}>{titleCase(row.stage)}</StatusText></td>
                          <td className="td mono">{row.candidate_policy ?? "—"}</td>
                          <td className="td">
                            {row.last_gate ? (
                              <StatusText tone={row.last_gate.passed ? "green" : "red"}>
                                {row.last_gate.passed ? "Passed" : "Blocked"}
                              </StatusText>
                            ) : (
                              <span className="text-faint">None</span>
                            )}
                          </td>
                          <td className="td">
                            <StatusText tone={row.kill_switch ? "red" : "zinc"}>{row.kill_switch ? "Engaged" : "Off"}</StatusText>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </Card>

          <Card title="Stream and serving snapshot" subtitle="Live snapshot; see Stream Health for sampling history">
            <div className="metric-strip grid-cols-2 sm:grid-cols-4">
              <Metric label="Engine" value={h.stream.engine} small />
              <Metric label="Ring capacity" value={formatNumber(h.stream.ring_capacity, 0)} />
              <Metric label="Queue depth" value={formatNumber(h.stream.queue_depth, 0)} hint={h.stream.handoff_mode} />
              <Metric label="Drop rate" value={`${(h.stream.drop_rate * 100).toFixed(4)}%`} tone={h.stream.drop_rate > 0 ? "text-warning" : "text-body"} />
              <Metric label="p50 latency" value={h.latency.p50_ms === null ? "—" : `${formatFixed(h.latency.p50_ms, 2)} ms`} />
              <Metric label="p95 latency" value={h.latency.p95_ms === null ? "—" : `${formatFixed(h.latency.p95_ms, 2)} ms`} />
              <Metric label="p99 latency" value={h.latency.p99_ms === null ? "—" : `${formatFixed(h.latency.p99_ms, 2)} ms`} />
              <Metric label="Engine lag" value={h.stream.lag_s === null ? "No events" : `${formatFixed(h.stream.lag_s, 2)} s`} hint="Since last stream event" />
            </div>
            <p className="mt-4 text-[11px] leading-relaxed text-faint">{h.uptime_note}.</p>
          </Card>
        </div>

        <div className="min-w-0 space-y-5">
          <Card
            title="Recent platform alerts"
            subtitle="Last 25 alerts across all tenants"
            action={
              <span className={`num text-[11.5px] font-medium ${h.alerts.length > 0 ? "text-warning" : "text-faint"}`}>
                {h.alerts.length} alerts
              </span>
            }
          >
            {h.alerts.length === 0 ? (
              <EmptyState title="No alerts recorded">
                Kill-switch activations, drift alerts and rollback events appear here when they happen.
              </EmptyState>
            ) : (
              <ul className="divide-y divide-line">
                {[...h.alerts].reverse().map((alert, index) => (
                  <li key={`${alert.id ?? alert.code}-${index}`} className="py-3 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                        <StatusText tone={alert.severity === "critical" ? "red" : "amber"}>{titleCase(alert.code)}</StatusText>
                        <span className="mono text-[10.5px] text-faint">{alert.tenant_id ?? "global"}</span>
                      </div>
                      <span className="text-[11px] text-faint">{formatTime(alert.timestamp)}</span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-muted">{alert.message}</p>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <Card title="Audit mirror & telemetry" subtitle="Live outbox and OpenTelemetry bridge state">
            <dl className="space-y-2.5 text-sm">
              <Row
                label="Audit mirror store"
                value={h.audit_integrity.tenant_audit_rls_enabled ? "PostgreSQL RLS enabled" : "Not configured"}
              />
              <Row
                label="Outbox"
                value={
                  h.audit_integrity.tenant_audit_outbox_enabled
                    ? `${h.audit_integrity.tenant_audit_outbox_durable ? "SQLite durable" : "in-memory"} · ${formatNumber(h.audit_integrity.tenant_audit_outbox_pending ?? 0, 0)} pending · ${formatNumber(h.audit_integrity.tenant_audit_outbox_dead ?? 0, 0)} dead`
                    : "Not active"
                }
              />
              <Row
                label="Outbox deliveries"
                value={`${formatNumber(h.audit_integrity.tenant_audit_outbox_delivered ?? 0, 0)} delivered · ${formatNumber(h.audit_integrity.tenant_audit_outbox_retries ?? 0, 0)} retry attempts`}
              />
              <Row
                label="Mirror consistency"
                value={
                  (h.audit_integrity.tenant_audit_unpersisted ?? 0) > 0
                    ? `${formatNumber(h.audit_integrity.tenant_audit_unpersisted ?? 0, 0)} unpersisted entries`
                    : h.audit_integrity.tenant_audit_ok
                      ? "Drained"
                      : "Pending delivery or dead letters"
                }
              />
              <Row
                label="OpenTelemetry bridge"
                value={
                  h.telemetry
                    ? h.telemetry.recording
                      ? "Recording via configured provider"
                      : "No-op bridge (no recording provider)"
                    : "Unavailable"
                }
              />
              <Row
                label="Telemetry activity"
                value={
                  h.telemetry
                    ? `${formatNumber(h.telemetry.spans_started, 0)} spans · ${formatNumber(h.telemetry.spans_errored, 0)} errored · ${formatNumber(h.telemetry.counters_recorded, 0)} counter writes`
                    : "—"
                }
              />
            </dl>
          </Card>

          <Card title="Service facts" subtitle="Snapshot metadata from the Ops API">
            <dl className="space-y-2.5 text-sm">
              <Row label="Service" value={h.service} mono />
              <Row label="Snapshot time" value={new Date(h.time).toLocaleString()} />
              <Row label="Status" value={titleCase(h.status)} />
              <Row label="Requests measured" value={formatNumber(h.latency.count, 0)} mono />
              <Row label="Last stream event" value={h.stream.last_event_ts ? formatTime(h.stream.last_event_ts) : "No events yet"} />
            </dl>
          </Card>
        </div>
      </div>
    </div>
  );
}

function Metric({ label, value, hint, small = false, tone = "text-body" }: { label: string; value: string; hint?: string; small?: boolean; tone?: string }) {
  return (
    <div className="metric-cell !p-3">
      <div className="text-[11.5px] font-medium text-faint">{label}</div>
      <div className={`num mono mt-1 break-words ${small ? "text-[12px]" : "text-[13px]"} ${tone}`}>{value}</div>
      {hint ? <div className="mt-1 text-[10.5px] text-faint">{hint}</div> : null}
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
