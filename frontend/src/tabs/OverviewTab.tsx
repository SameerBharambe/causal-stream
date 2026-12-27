import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useApi } from "../hooks";
import type { Overview, RankersSnapshot, RecommendationsOverview } from "../types";
import type { TabKey, TabProps } from "../App";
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
  formatPct,
  formatTime,
  titleCase,
} from "../components/ui";

const tooltipStyle = {
  backgroundColor: "var(--cs-tooltip-bg)",
  border: "1px solid rgb(var(--cs-line))",
  borderRadius: "10px",
  fontSize: "12px",
  color: "rgb(var(--cs-text-strong))",
};

type OnboardingStatus = "complete" | "action_required" | "pending";

type OnboardingStep = {
  key: string;
  title: string;
  detail: string;
  status: OnboardingStatus;
  tab: TabKey;
  action: string;
};

function buildOnboardingSteps(
  o: Overview,
  rankers: RankersSnapshot | null,
  recommendations: RecommendationsOverview | null,
  recommendationsLoading: boolean,
  recommendationsError: boolean,
): OnboardingStep[] {
  const catalogReady = o.catalog_size > 0;
  const contractReady = Boolean(o.features.contract);
  const dataComplete = catalogReady && contractReady;
  const candidate = rankers?.candidate_policy ?? o.rollout.candidate_policy;
  const approvalRequired = rankers?.approval_required ?? o.last_ope?.approval_required ?? false;
  const candidateVersion = rankers?.current_policy_versions?.candidate ?? o.last_ope?.policy_versions?.candidate ?? null;
  const candidateApproved = candidateVersion ? candidateVersion.status === "approved" : !approvalRequired;
  const policyComplete = Boolean(candidate) && candidateApproved;
  let policyDetail = `Candidate ${candidate} is registered and ready for evaluation.`;
  if (!candidate) {
    policyDetail = "Register a candidate ranker policy so it can be compared with the baseline.";
  } else if (candidateVersion?.status === "pending") {
    policyDetail = `Candidate ${candidate} is pending approval. An admin must approve the immutable version before promotion.`;
  } else if (candidateVersion?.status === "rejected") {
    policyDetail = `Candidate ${candidate} was rejected. Register a new version before evaluation.`;
  } else if (approvalRequired && !candidateVersion) {
    policyDetail = "Policy approval is required. Register a version and have an admin approve it.";
  } else if (!approvalRequired) {
    policyDetail = `Candidate ${candidate} registered. Policy approval is off for this tenant; enable the approval gate for stricter governance.`;
  }

  let recommendationStatus: OnboardingStatus = "pending";
  let recommendationDetail = "Loading recommendation experiences…";
  if (!recommendationsLoading && recommendationsError && !recommendations) {
    recommendationStatus = "action_required";
    recommendationDetail = "Open Recommendations and configure an experience from a template.";
  } else if (recommendations) {
    if (recommendations.experiences.length > 0) {
      recommendationStatus = "complete";
      recommendationDetail = `${recommendations.experiences.length} experience${recommendations.experiences.length === 1 ? "" : "s"} configured${recommendations.active_experience ? ` · active: ${recommendations.active_experience.name}` : ""}.`;
    } else {
      recommendationStatus = "action_required";
      recommendationDetail = "Choose a template, create a recommendation experience, then preview ranked slates.";
    }
  }

  const lastOpe = o.last_ope;
  const evaluationComplete = Boolean(lastOpe?.gate.passed);
  const failedChecks = lastOpe?.gate.failed_checks?.map((item) => titleCase(item)).join(", ");
  const evaluationDetail = !lastOpe
    ? "Load completed logs and run OPE to measure policy value and check the promotion gate."
    : evaluationComplete
      ? `Gate passed for report ${lastOpe.report_id}.`
      : `Gate blocked${failedChecks ? `: ${failedChecks}` : " by one or more checks"}. Resolve the failed checks before rollout.`;

  const stage = o.rollout.stage;
  const rolloutAdvanced = ["canary_5", "canary_25", "prod_100"].includes(stage);
  let rolloutDetail = "Traffic is in shadow. Advance after a passing gate to test the candidate safely.";
  if (rolloutAdvanced) {
    rolloutDetail = `Rollout is at ${titleCase(stage)} with ${formatFixed(o.rollout.traffic_percent, 0)}% candidate traffic.`;
  } else if (stage === "rolled_back") {
    rolloutDetail = "The experiment rolled back to baseline. Inspect alerts, fix the cause, then reset to shadow.";
  } else if (lastOpe?.gate.passed) {
    rolloutDetail = "A passing gate is ready. Advance the rollout from shadow when you are ready.";
  }

  const evidenceComplete = Boolean(lastOpe?.report_id && lastOpe.gate.passed);
  const evidenceDetail = !lastOpe?.report_id
    ? "Run an OPE evaluation to create a bound, downloadable evidence bundle."
    : evidenceComplete
      ? `Evidence bundle ${lastOpe.report_id} is available to download and verify in Ops.`
      : "An evidence bundle exists, but promotion is blocked. Resolve the gate checks before rollout.";

  return [
    {
      key: "data",
      title: "Connect data & features",
      detail: dataComplete
        ? `${formatNumber(o.catalog_size, 0)} catalog items and feature contract ${o.features.contract?.version ?? ""} are ready.`
        : !catalogReady
          ? "Add catalog items in Features & Streams so retrieval has candidates to rank."
          : "Bind a feature contract so online and offline features use one versioned schema.",
      status: dataComplete ? "complete" : "action_required",
      tab: "features",
      action: "Open features",
    },
    {
      key: "policy",
      title: "Register & approve a policy",
      detail: policyDetail,
      status: policyComplete ? "complete" : "action_required",
      tab: "rankers",
      action: "Open rankers",
    },
    {
      key: "recommendations",
      title: "Configure recommendations",
      detail: recommendationDetail,
      status: recommendationStatus,
      tab: "recommendations",
      action: "Open recommendations",
    },
    {
      key: "evaluation",
      title: "Run causal evaluation",
      detail: evaluationDetail,
      status: evaluationComplete ? "complete" : "action_required",
      tab: "experiments",
      action: lastOpe ? "Review OPE" : "Run OPE",
    },
    {
      key: "rollout",
      title: "Roll out safely",
      detail: rolloutDetail,
      status: rolloutAdvanced ? "complete" : "action_required",
      tab: "rollout",
      action: "Open rollout",
    },
    {
      key: "evidence",
      title: "Verify evidence & monitor",
      detail: evidenceDetail,
      status: evidenceComplete ? "complete" : "action_required",
      tab: "experiments",
      action: "Open evidence",
    },
  ];
}

function statusTone(status: OnboardingStatus): "green" | "amber" | "zinc" {
  if (status === "complete") return "green";
  if (status === "action_required") return "amber";
  return "zinc";
}

function statusLabel(status: OnboardingStatus): string {
  if (status === "complete") return "Done";
  if (status === "action_required") return "Action needed";
  return "Pending";
}

export function OverviewTab({ conn, onDisconnect, onNavigate }: TabProps) {
  const { data, loading, error, status, refresh } = useApi<Overview>(conn, "/v1/overview");
  const rankersApi = useApi<RankersSnapshot>(conn, "/v1/rankers");
  const recommendationsApi = useApi<RecommendationsOverview>(conn, "/v1/recommendations/overview");

  if (loading && !data) {
    return (
      <div>
        <PageHeader
          title="Workspace overview"
          description="Tenant status, live usage, rollout state and operational next steps."
        />
        <LoadingBlock label="Loading workspace overview…" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div>
        <PageHeader
          title="Workspace overview"
          description="Tenant status, live usage, rollout state and operational next steps."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!data) return null;

  const o = data;
  const series = o.series.map((point) => ({
    ...point,
    label: new Date(point.bucket_start * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  }));
  const hasActivity = series.some((point) => point.requests + point.events > 0);
  const stage = o.rollout.stage;
  const stageTone = stage === "prod_100" ? "green" : stage === "rolled_back" ? "red" : stage === "shadow" ? "zinc" : "amber";
  const killEngaged = o.kill_switch.global_engaged || o.kill_switch.tenant_engaged;
  const onboardingSteps = buildOnboardingSteps(
    o,
    rankersApi.data,
    recommendationsApi.data,
    recommendationsApi.loading,
    Boolean(recommendationsApi.error),
  );
  const onboardingDone = onboardingSteps.filter((step) => step.status === "complete").length;

  return (
    <div>
      <PageHeader
        title={o.name}
        description={`Tenant ${o.tenant_id} · ${o.region} · ${titleCase(o.status)}`}
        actions={
          <>
            {killEngaged ? (
              <StatusText tone="red">Kill switch engaged</StatusText>
            ) : (
              <StatusText tone="green">Serving active</StatusText>
            )}
            <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
              {loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      {killEngaged ? (
        <div className="mb-5">
          <Notice tone="red" title="Kill switch engaged">
            Ranking requests return the deterministic top-popular fallback slate. Reason:{" "}
            {o.kill_switch.reason || "recorded in CausalStream Ops"}.
          </Notice>
        </div>
      ) : null}

      <div className="metric-strip grid-cols-2 xl:grid-cols-5">
        <Stat
          bare
          label="Rank requests"
          value={formatNumber(o.usage.rank_requests, 0)}
          hint={`${formatNumber(o.usage.ranked_items_served, 0)} items served`}
        />
        <Stat
          bare
          label="Events ingested"
          value={formatNumber(o.events_total, 0)}
          hint={`${formatNumber(o.usage.monthly_event_remaining, 0)} left in monthly quota`}
        />
        <Stat
          bare
          label="Catalog items"
          value={formatNumber(o.catalog_size, 0)}
          hint={`${o.active_rankers.length} configured ranker ${o.active_rankers.length === 1 ? "policy" : "policies"}`}
        />
        <Stat
          bare
          label="Rollout stage"
          value={<span className="text-[20px]">{titleCase(stage)}</span>}
          hint={`${formatFixed(o.rollout.traffic_percent, 0)}% candidate traffic`}
          tone={stageTone}
        />
        <div className="col-span-2 min-w-0 xl:col-span-1">
          <Stat
            bare
            label="Incremental lift"
            value={
              o.incremental_lift === null ? (
                <span className="text-[20px] text-faint">Not measured</span>
              ) : (
                <span className={o.incremental_lift >= 0 ? "text-accent" : "text-danger"}>
                  {o.incremental_lift >= 0 ? "+" : ""}
                  {formatFixed(o.incremental_lift, 4)}
                </span>
              )
            }
            hint={
              o.incremental_lift === null
                ? "Run an OPE evaluation to measure lift"
                : `DRos − baseline · ${o.incremental_lift_unit.replace(/_/g, " ")}`
            }
            tone={o.incremental_lift !== null && o.incremental_lift > 0 ? "green" : "zinc"}
          />
        </div>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1.6fr)_minmax(320px,1fr)]">
        <div className="min-w-0 space-y-5">
          <Card
            title="Next best actions"
            subtitle="Six steps from connected data to an evidence-backed rollout"
            action={
              <span className={`num text-[11.5px] font-medium ${onboardingDone === onboardingSteps.length ? "text-success" : "text-faint"}`}>
                {onboardingDone}/{onboardingSteps.length} done
              </span>
            }
          >
            <ol className="divide-y divide-line">
              {onboardingSteps.map((step, index) => (
                <li
                  key={step.key}
                  className="flex min-w-0 flex-col gap-2 py-2.5 first:pt-0 last:pb-0 sm:flex-row sm:items-start sm:justify-between sm:gap-5"
                >
                  <div className="flex min-w-0 items-start gap-3">
                    <span className="mono mt-0.5 w-5 shrink-0 text-[11px] text-faint">{String(index + 1).padStart(2, "0")}</span>
                    <div className="min-w-0">
                      <h3 className="text-[13px] font-medium text-strong">{step.title}</h3>
                      <p className="max-w-2xl text-[11.5px] leading-relaxed text-muted">{step.detail}</p>
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-2.5 pl-8 sm:pl-0">
                    <StatusText tone={statusTone(step.status)}>{statusLabel(step.status)}</StatusText>
                    <button
                      type="button"
                      className="btn-ghost !min-h-7 !px-2.5 !py-1 !text-[11.5px]"
                      onClick={() => onNavigate(step.tab)}
                    >
                      {step.action}
                    </button>
                  </div>
                </li>
              ))}
            </ol>
          </Card>

          <Card
            title="Request and event activity"
            subtitle="API traffic in the last 60 minutes · 5-minute buckets"
            action={
              <span className="flex items-center gap-3 text-[11px] text-faint">
                <span className="flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-accent" aria-hidden="true" />
                  Rank requests
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-info" aria-hidden="true" />
                  Events
                </span>
              </span>
            }
          >
            {hasActivity ? (
              <div
                className="h-56"
                role="img"
                aria-label="Activity chart: rank requests and events per 5-minute bucket over the last 60 minutes. Totals are listed below the chart."
              >
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={series} margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke="var(--cs-chart-grid)" vertical={false} />
                    <XAxis dataKey="label" tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} minTickGap={24} />
                    <YAxis allowDecimals={false} tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} />
                    <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: "rgb(var(--cs-text-muted))" }} />
                    <Area type="monotone" dataKey="requests" name="Rank requests" stroke="var(--cs-chart-accent)" strokeWidth={1.5} fill="var(--cs-chart-accent)" fillOpacity={0.12} isAnimationActive={false} />
                    <Area type="monotone" dataKey="events" name="Events" stroke="var(--cs-chart-info)" strokeWidth={1.5} fill="var(--cs-chart-info)" fillOpacity={0.1} isAnimationActive={false} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <EmptyState title="No API traffic in the last 60 minutes">
                Ranking and event calls will appear here after they reach the API.
              </EmptyState>
            )}
            <div className="mt-4 grid grid-cols-2 gap-3 border-t border-line pt-4 text-[11.5px] text-faint sm:grid-cols-4">
              <div>
                <div>p50 latency</div>
                <div className="mono mt-1 text-body">{o.latency.p50_ms === null ? "—" : `${formatFixed(o.latency.p50_ms, 2)} ms`}</div>
              </div>
              <div>
                <div>p95 latency</div>
                <div className="mono mt-1 text-body">{o.latency.p95_ms === null ? "—" : `${formatFixed(o.latency.p95_ms, 2)} ms`}</div>
              </div>
              <div>
                <div>p99 latency</div>
                <div className="mono mt-1 text-body">{o.latency.p99_ms === null ? "—" : `${formatFixed(o.latency.p99_ms, 2)} ms`}</div>
              </div>
              <div>
                <div>Billable units</div>
                <div className="mono mt-1 text-body">{formatNumber(o.usage.billable_units, 0)}</div>
              </div>
            </div>
          </Card>

          <Card
            title="Active rankers"
            subtitle="Two-stage serving funnel"
            action={
              <span className="text-[11.5px] text-faint">
                {o.active_rankers.length} {o.active_rankers.length === 1 ? "policy" : "policies"}
              </span>
            }
          >
            <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Active rankers table">
              <table className="w-full min-w-[520px] border-collapse">
                <thead>
                  <tr>
                    <th className="th">Policy</th>
                    <th className="th">Role</th>
                    <th className="th">Top-K retrieve</th>
                    <th className="th">Uplift weight</th>
                    <th className="th">MMR diversity</th>
                  </tr>
                </thead>
                <tbody>
                  {o.active_rankers.map((policy) => (
                    <tr key={policy.name}>
                      <td className="td font-medium text-strong">{policy.name}</td>
                      <td className="td text-muted">
                        {policy.name === o.rollout.baseline_policy
                          ? "Baseline"
                          : policy.name === o.rollout.candidate_policy
                            ? "Candidate"
                            : "Stored"}
                      </td>
                      <td className="td mono">{policy.top_k_retrieve}</td>
                      <td className="td mono">{formatFixed(policy.uplift_lambda, 2)}</td>
                      <td className="td mono">{formatFixed(policy.mmr_diversity, 2)}</td>
                    </tr>
                  ))}
                  {o.active_rankers.length === 0 ? (
                    <tr>
                      <td className="td text-faint" colSpan={5}>
                        No active ranker policies.
                      </td>
                    </tr>
                  ) : null}
                </tbody>
              </table>
            </div>
          </Card>
        </div>

        <div className="min-w-0 space-y-5">
          <Card
            title="Rollout guardrails"
            subtitle="Shadow-first promotion · instant baseline fallback"
            action={<StatusText tone={stageTone}>{titleCase(stage)}</StatusText>}
          >
            <div className="mb-4 h-1.5 overflow-hidden bg-elevated">
              <div
                className={`h-full ${stage === "rolled_back" ? "bg-danger" : "bg-success"}`}
                style={{ width: `${Math.min(100, Math.max(0, o.rollout.traffic_percent))}%` }}
              />
            </div>
            <dl className="space-y-2.5 text-[12.5px]">
              <div className="flex justify-between gap-3">
                <dt className="text-faint">Candidate traffic</dt>
                <dd className="mono text-body">{formatFixed(o.rollout.traffic_percent, 0)}%</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="text-faint">Baseline policy</dt>
                <dd className="mono text-body">{o.rollout.baseline_policy}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="text-faint">Candidate policy</dt>
                <dd className="mono text-body">{o.rollout.candidate_policy ?? "Not registered"}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="text-faint">Last promotion gate</dt>
                <dd>
                  {o.rollout.last_gate ? (
                    <StatusText tone={o.rollout.last_gate.passed ? "green" : "red"}>
                      {o.rollout.last_gate.passed ? "Passed" : "Blocked"}
                    </StatusText>
                  ) : (
                    <span className="text-faint">No evaluation</span>
                  )}
                </dd>
              </div>
            </dl>
            {o.last_ope ? (
              <div className="mt-4 border-l-2 border-line pl-3 text-[11.5px] leading-relaxed text-faint">
                Last OPE: DRos CI [{formatFixed(o.last_ope.ope.estimators.dros.ci_lower, 4)},{" "}
                {formatFixed(o.last_ope.ope.estimators.dros.ci_upper, 4)}] · ESS {formatNumber(o.last_ope.ope.ess, 1)} ·{" "}
                {formatTime(o.last_ope.timestamp)}
              </div>
            ) : (
              <div className="mt-4 border-l-2 border-line pl-3 text-[11.5px] leading-relaxed text-faint">
                No off-policy evaluation yet. Run OPE to populate the promotion gate.
              </div>
            )}
          </Card>

          <Card title="Candidate drift" subtitle="PSI, ECE, CTR and p99 latency guardrails">
            <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-line bg-line">
              <DriftItem label="PSI" value={o.drift.psi === null ? "Not enough data" : formatFixed(o.drift.psi, 4)} />
              <DriftItem label="ECE" value={o.drift.ece === null ? "Not enough data" : formatFixed(o.drift.ece, 4)} />
              <DriftItem label="CTR" value={o.drift.ctr === null ? "Not enough data" : formatPct(o.drift.ctr, 2)} />
              <DriftItem
                label="p99 latency"
                value={o.drift.latency_p99_ms === null ? "Not enough data" : `${formatFixed(o.drift.latency_p99_ms, 2)} ms`}
              />
            </div>
            <div className="mt-4">
              {o.drift.alerts.length === 0 ? (
                <div className="flex flex-wrap items-center gap-2.5 text-[11px] text-faint">
                  <StatusText tone="green">No active drift alerts</StatusText>
                  <span>{o.drift.samples} labeled candidate samples</span>
                </div>
              ) : (
                <div className="space-y-2">
                  {o.drift.alerts.map((alert) => (
                    <div key={alert.code} className="border-l-2 border-warning bg-warning/5 px-3 py-2 text-[11.5px] text-warning">
                      <span className="font-medium">{titleCase(alert.code)}</span> · {alert.message}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Card>

          <Card title="Alerts" subtitle="Kill switches, rollbacks and drift events">
            {o.alerts.length === 0 ? (
              <EmptyState title="No alerts recorded">Incidents and automatic rollbacks appear here when they happen.</EmptyState>
            ) : (
              <ul className="divide-y divide-line">
                {[...o.alerts].reverse().map((alert, index) => (
                  <li key={`${alert.id ?? alert.code}-${index}`} className="py-3 first:pt-0 last:pb-0">
                    <div className="flex items-center justify-between gap-2">
                      <StatusText tone={alert.severity === "critical" ? "red" : "amber"}>{titleCase(alert.code)}</StatusText>
                      <span className="text-[11px] text-faint">{formatTime(alert.timestamp)}</span>
                    </div>
                    <p className="mt-1 text-[11.5px] leading-relaxed text-muted">{alert.message}</p>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}

function DriftItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 bg-surface px-3 py-2.5">
      <div className="text-[11px] text-faint">{label}</div>
      <div className="num mono mt-1 text-[12px] text-body">{value}</div>
    </div>
  );
}
