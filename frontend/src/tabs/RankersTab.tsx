import { useState, type FormEvent } from "react";
import { apiFetch } from "../api";
import { useAction, useApi } from "../hooks";
import type { Policy, PolicyVersion, RankersSnapshot } from "../types";
import type { TabProps } from "../App";
import {
  Card,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  StatusText,
  formatFixed,
  formatNumber,
  formatTime,
  titleCase,
} from "../components/ui";

export function RankersTab({ conn, onDisconnect, canAdmin }: TabProps) {
  const { data, loading, error, status, refresh } = useApi<RankersSnapshot>(conn, "/v1/rankers");
  const registerAction = useAction();
  const approvalAction = useAction();
  const [name, setName] = useState("candidate_v2");
  const [role, setRole] = useState<"candidate" | "baseline">("candidate");
  const [upliftLambda, setUpliftLambda] = useState("0.5");
  const [mmr, setMmr] = useState("0.15");
  const [topK, setTopK] = useState("100");
  const [artifactDigest, setArtifactDigest] = useState("");
  const [modelVersion, setModelVersion] = useState("0.2.0");
  const [notes, setNotes] = useState("");

  if (loading && !data) {
    return (
      <div>
        <PageHeader
          title="Rankers & Retrieval"
          description="Inspect the two-stage retrieval and ranking funnel, compare policies and review evaluation evidence."
        />
        <LoadingBlock label="Loading ranker policies…" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div>
        <PageHeader
          title="Rankers & Retrieval"
          description="Inspect the two-stage retrieval and ranking funnel, compare policies and review evaluation evidence."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!data) return null;
  const snap = data;
  const baseline = snap.policies.find((p) => p.name === snap.baseline_policy);
  const candidate = snap.candidate_policy
    ? snap.policies.find((p) => p.name === snap.candidate_policy) ?? null
    : null;
  const lastOpe = snap.last_ope;
  const currentVersions = snap.current_policy_versions ?? { baseline: null, candidate: null };
  const versions = [...(snap.policy_versions ?? [])].reverse();

  async function registerPolicy(event: FormEvent) {
    event.preventDefault();
    const lambda = Number(upliftLambda);
    const diversity = Number(mmr);
    const retrieve = Number(topK);
    if (!name.trim() || !Number.isFinite(lambda) || !Number.isFinite(diversity) || !Number.isFinite(retrieve)) {
      await registerAction.run(async () => {
        throw new Error("Name and numeric policy parameters are required.");
      });
      return;
    }
    const result = await registerAction.run(
      () =>
        apiFetch(conn, "/v1/rankers", {
          method: "POST",
          body: {
            name: name.trim(),
            role,
            uplift_lambda: lambda,
            mmr_diversity: diversity,
            top_k_retrieve: Math.round(retrieve),
            artifact_digest: artifactDigest.trim() || undefined,
            model_version: modelVersion.trim() || undefined,
            notes: notes.trim(),
          },
        }),
      (role === "candidate"
        ? "Candidate version registered. Rollout reset to shadow and prior gate cleared."
        : "Baseline version registered. Prior gate cleared.") +
        (snap.approval_required ? " New version is pending approval." : ""),
    );
    if (result) refresh();
  }

  async function decideVersion(versionId: string, decision: "approve" | "reject") {
    const result = await approvalAction.run(
      () =>
        apiFetch(conn, "/v1/rankers/approve", {
          method: "POST",
          body: { version_id: versionId, decision },
        }),
      decision === "approve" ? "Policy version approved." : "Policy version rejected.",
    );
    if (result) refresh();
  }

  return (
    <div>
      <PageHeader
        title="Rankers & Retrieval"
        description="Inspect the two-stage retrieval and ranking funnel, compare policies and review evaluation evidence."
        actions={
          <>
            <span className="num text-[11.5px] text-faint">{formatNumber(snap.catalog_size, 0)} catalog items</span>
            <span className="num text-[11.5px] text-faint">
              {snap.embedding_dim === null ? "Embedding dim —" : `${snap.embedding_dim}-d embeddings`}
            </span>
            <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
              {loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      <Card
        title="Serving funnel"
        subtitle="Three stages from catalog retrieval to guarded reranking"
        className="mb-5"
      >
        <div className="grid gap-5 lg:grid-cols-3 lg:gap-0 lg:divide-x lg:divide-line">
          <FunnelStep
            step="Stage 1"
            title="Two-Tower retrieval"
            detail="Exact cosine top-K over normalized embeddings, with a popularity correction and a deterministic cold-start fallback."
            terms={["Recall@50 / @100", "MRR@K", "LogQ", "Cold start"]}
          />
          <FunnelStep
            step="Stage 2"
            title="Causal reranker · serving and offline"
            detail="Serving blends retrieval score, causal uplift weight and MMR diversity. Offline training and benchmarks use the calibrated DCNv2-MMoE ranker."
            terms={["Serving rerank", "DCNv2-MMoE offline", "Temperature scaling", "ECE"]}
          />
          <FunnelStep
            step="Stage 3"
            title="Causal rerank + PBM guard"
            detail="Uplift-weighted reranking with MMR diversity. Position-based diagnostics report examination propensities and debiased CTR during OPE."
            terms={["Uplift weight", "MMR", "PBM IPW"]}
          />
        </div>
      </Card>

      <div className="grid gap-5 xl:grid-cols-2">
        <PolicyCard
          title="Baseline policy"
          subtitle="Serves 100% of traffic in shadow and after rollback"
          policy={baseline}
          version={currentVersions.baseline}
        />
        {candidate ? (
          <PolicyCard
            title="Candidate policy"
            subtitle={`Rollout stage: ${snap.rollout.stage.replace(/_/g, " ")} · ${formatFixed(snap.rollout.traffic_percent, 0)}% traffic`}
            policy={candidate}
            version={currentVersions.candidate}
          />
        ) : (
          <Card title="Candidate policy" subtitle="Register a challenger before running shadow or canary traffic">
            <EmptyState title="No candidate policy registered">
              Only the baseline policy exists. Register a candidate below, then run OPE and pass the promotion gate before
              advancing rollout.
            </EmptyState>
          </Card>
        )}
      </div>

      <div className="mt-5 grid items-start gap-5 xl:grid-cols-[1.2fr_1fr]">
        <Card
          title="Offline evaluation evidence"
          subtitle="Results appear after an offline benchmark or OPE evaluation"
          action={
            lastOpe ? (
              <StatusText tone={lastOpe.gate.passed ? "green" : "red"}>
                {lastOpe.gate.passed ? "Gate passed" : "Gate blocked"}
              </StatusText>
            ) : (
              <span className="text-[11.5px] text-faint">No evaluation</span>
            )
          }
        >
          {!lastOpe ? (
            <EmptyState title="No ranking evaluation stored yet">
              NDCG@10, ECE and OPE confidence intervals appear after you run the reproducibility benchmark or an OPE
              evaluation.
            </EmptyState>
          ) : (
            <div className="space-y-4">
              <div className="metric-strip grid-cols-2 sm:grid-cols-4">
                <Metric label="NDCG@10" value="Not stored" hint="Run the reproducibility benchmark" />
                <Metric label="ECE (gate input)" value={lastOpe.ece === null ? "Not provided" : formatFixed(lastOpe.ece, 4)} hint={`Threshold ${lastOpe.ece_threshold}`} />
                <Metric label="ESS" value={formatNumber(lastOpe.ope.ess, 1)} hint={`${lastOpe.ope.n} logged samples`} />
                <Metric label="Evaluated" value={formatTime(lastOpe.timestamp)} hint={lastOpe.report_id} small />
              </div>
              <div className="grid gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-2">
                <EstimatorMini label="DR-OPE" value={lastOpe.ope.estimators.dr.value} lower={lastOpe.ope.estimators.dr.ci_lower} upper={lastOpe.ope.estimators.dr.ci_upper} />
                <EstimatorMini label="DRos (two-model shrinkage)" value={lastOpe.ope.estimators.dros.value} lower={lastOpe.ope.estimators.dros.ci_lower} upper={lastOpe.ope.estimators.dros.ci_upper} />
              </div>
              <p className="text-xs leading-relaxed text-faint">
                ECE is stored as a single gate metric. The API does not keep binned predictions, so Studio reports ECE
                without a calibration curve.
              </p>
            </div>
          )}
        </Card>

        {canAdmin ? (
        <Card title="Register or update a policy" subtitle="Baseline locks after rollout starts; candidate locks during canary and production">
          <form className="space-y-4" onSubmit={registerPolicy}>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="label" htmlFor="policy-name">Policy name</label>
                <input id="policy-name" className="input mono" value={name} onChange={(e) => setName(e.target.value)} />
              </div>
              <div>
                <label className="label" htmlFor="policy-role">Role</label>
                <select id="policy-role" className="input" value={role} onChange={(e) => setRole(e.target.value as "candidate" | "baseline")}>
                  <option value="candidate">Candidate</option>
                  <option value="baseline">Baseline</option>
                </select>
              </div>
            </div>
            <div className="grid gap-4 sm:grid-cols-3">
              <div>
                <label className="label" htmlFor="policy-lambda">Uplift weight</label>
                <input id="policy-lambda" className="input mono" value={upliftLambda} onChange={(e) => setUpliftLambda(e.target.value)} />
              </div>
              <div>
                <label className="label" htmlFor="policy-mmr">MMR diversity</label>
                <input id="policy-mmr" className="input mono" value={mmr} onChange={(e) => setMmr(e.target.value)} />
              </div>
              <div>
                <label className="label" htmlFor="policy-topk">Top-K retrieve</label>
                <input id="policy-topk" className="input mono" value={topK} onChange={(e) => setTopK(e.target.value)} />
              </div>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="label" htmlFor="policy-artifact">Model artifact digest (optional)</label>
                <input id="policy-artifact" className="input mono" value={artifactDigest} onChange={(e) => setArtifactDigest(e.target.value)} placeholder="sha256:… or 64 hex" />
              </div>
              <div>
                <label className="label" htmlFor="policy-model-version">Model version</label>
                <input id="policy-model-version" className="input mono" value={modelVersion} onChange={(e) => setModelVersion(e.target.value)} placeholder="0.2.0" />
              </div>
            </div>
            <div>
              <label className="label" htmlFor="policy-notes">Change notes (optional)</label>
              <input id="policy-notes" className="input" value={notes} onChange={(e) => setNotes(e.target.value)} maxLength={500} placeholder="Why this immutable version was created" />
            </div>
            {registerAction.error ? <Notice tone="red">{registerAction.error}</Notice> : null}
            {registerAction.message ? <Notice tone="green">{registerAction.message}</Notice> : null}
            <button type="submit" className="btn-primary" disabled={registerAction.busy}>
              {registerAction.busy ? "Saving…" : role === "candidate" ? "Register candidate" : "Update baseline"}
            </button>
          </form>
        </Card>
        ) : (
          <Card title="Read-only policy access" subtitle="Registering and approving policy versions needs admin scope">
            <Notice tone="amber" title="Admin scope required">
              This key can view ranker policies and evaluation evidence, but it cannot register or approve policy versions.
            </Notice>
          </Card>
        )}
      </div>

      <div className="mt-5">
        <Card
          title="Policy versions & approvals"
          subtitle="Immutable configurations with approval state tied to OPE evidence"
          action={
            snap.approval_required ? (
              <StatusText tone="amber">Approval gate required</StatusText>
            ) : (
              <span className="text-[11.5px] text-faint">Approval gate off</span>
            )
          }
        >
          {snap.approval_required ? (
            <div className="mb-3">
              <Notice tone="amber" title="Approval gate is enabled">
                Baseline and candidate versions must both be approved before an OPE report can pass the gate. Each
                registration creates a new pending version.
              </Notice>
            </div>
          ) : null}
          {!canAdmin ? (
            <div className="mb-3">
              <Notice tone="amber">
                Read-only session: approval controls are hidden. Ask a tenant admin to approve or reject pending versions.
              </Notice>
            </div>
          ) : null}
          {approvalAction.error ? <div className="mb-3"><Notice tone="red">{approvalAction.error}</Notice></div> : null}
          {approvalAction.message ? <div className="mb-3"><Notice tone="green">{approvalAction.message}</Notice></div> : null}
          {versions.length === 0 ? (
            <EmptyState title="No immutable policy versions yet">
              Register a baseline or candidate policy above to create the first version record.
            </EmptyState>
          ) : (
            <ul className="divide-y divide-line">
              {versions.map((version) => (
                <li key={version.version_id} className="py-3 first:pt-0 last:pb-0">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="mono text-xs font-medium text-strong">
                          {version.policy_name} v{version.version_number}
                        </span>
                        <span className="text-[11px] text-muted">{titleCase(version.role)}</span>
                        <StatusText tone={policyVersionStatusTone(version.status)}>{titleCase(version.status)}</StatusText>
                        <span className="mono text-[10px] text-faint">{version.version_id}</span>
                      </div>
                      <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-faint">
                        <span>λ {formatFixed(version.config.uplift_lambda, 2)}</span>
                        <span>MMR {formatFixed(version.config.mmr_diversity, 2)}</span>
                        <span>top-K {formatNumber(version.config.top_k_retrieve, 0)}</span>
                        <span>model {version.model_version}</span>
                        <span title={version.artifact_digest ?? undefined}>
                          artifact {version.artifact_digest ? `${version.artifact_digest.slice(0, 23)}…` : "not supplied"}
                        </span>
                      </div>
                      <div className="text-[11px] text-faint">
                        Created {formatTime(version.created_at)} by {version.created_by}
                        {version.approved_at ? ` · decided ${formatTime(version.approved_at)} by ${version.approved_by ?? "unknown"}` : ""}
                      </div>
                      {version.notes ? <div className="text-[11px] text-faint">Notes: {version.notes}</div> : null}
                      {version.approval_note ? <div className="text-[11px] text-faint">Decision note: {version.approval_note}</div> : null}
                      <div className="break-all font-mono text-[10px] text-faint" title={version.version_digest}>
                        digest {version.version_digest}
                      </div>
                    </div>
                    {version.status === "pending" && canAdmin ? (
                      <div className="flex shrink-0 gap-2">
                        <button
                          type="button"
                          className="btn-primary !px-3 !py-1.5 !text-xs"
                          disabled={approvalAction.busy}
                          onClick={() => decideVersion(version.version_id, "approve")}
                        >
                          Approve
                        </button>
                        <button
                          type="button"
                          className="btn-ghost !px-3 !py-1.5 !text-xs"
                          disabled={approvalAction.busy}
                          onClick={() => decideVersion(version.version_id, "reject")}
                        >
                          Reject
                        </button>
                      </div>
                    ) : null}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}

function FunnelStep({
  step,
  title,
  detail,
  terms,
}: {
  step: string;
  title: string;
  detail: string;
  terms: string[];
}) {
  return (
    <div className="min-w-0 lg:px-5 lg:first:pl-0 lg:last:pr-0">
      <div className="text-[11px] font-medium text-accent">{step}</div>
      <h3 className="mt-1 text-[13.5px] font-semibold text-strong">{title}</h3>
      <p className="mt-2 text-[12px] leading-relaxed text-muted">{detail}</p>
      <div className="mono mt-3 text-[10.5px] leading-relaxed text-faint">{terms.join(" · ")}</div>
    </div>
  );
}

function policyVersionStatusTone(status: PolicyVersion["status"]): "green" | "red" | "amber" {
  if (status === "approved") return "green";
  if (status === "rejected") return "red";
  return "amber";
}

function PolicyCard({
  title,
  subtitle,
  policy,
  version,
}: {
  title: string;
  subtitle: string;
  policy: Policy | undefined;
  version: PolicyVersion | null;
}) {
  return (
    <Card title={title} subtitle={subtitle}>
      {policy ? (
        <>
          <div className="metric-strip grid-cols-3">
            <Metric label="Top-K retrieve" value={formatNumber(policy.top_k_retrieve, 0)} hint="Stage-1 candidates" />
            <Metric label="Uplift weight λ" value={formatFixed(policy.uplift_lambda, 2)} hint="CTR vs uplift blend" />
            <Metric label="MMR diversity" value={formatFixed(policy.mmr_diversity, 2)} hint="Relevance vs novelty" />
          </div>
          {version ? (
            <div className="mt-3 flex flex-wrap items-center gap-x-2.5 gap-y-1 border-l-2 border-line pl-3 text-[11px] text-faint">
              <StatusText tone={policyVersionStatusTone(version.status)}>{titleCase(version.status)}</StatusText>
              <span className="mono text-body">
                {version.policy_name} v{version.version_number}
              </span>
              <span>model {version.model_version}</span>
              {version.artifact_digest ? (
                <span className="mono" title={version.artifact_digest}>
                  artifact {version.artifact_digest.slice(0, 19)}…
                </span>
              ) : (
                <span>no artifact digest</span>
              )}
              <span className="mono text-faint">{version.version_id}</span>
            </div>
          ) : (
            <div className="mt-3 border-l-2 border-line pl-3 text-[11px] text-faint">Baseline uses a legacy configuration without a version record.</div>
          )}
        </>
      ) : (
        <div className="text-sm text-faint">Policy configuration is not available.</div>
      )}
    </Card>
  );
}

function Metric({
  label,
  value,
  hint,
  small = false,
}: {
  label: string;
  value: string;
  hint?: string;
  small?: boolean;
}) {
  return (
    <div className="metric-cell !p-3">
      <div className="text-[11.5px] font-medium text-faint">{label}</div>
      <div className={`num mono mt-1 text-strong ${small ? "text-[11.5px] leading-5" : "text-[15px]"}`}>{value}</div>
      {hint ? <div className="mt-1 text-[11px] leading-snug text-faint">{hint}</div> : null}
    </div>
  );
}

function EstimatorMini({ label, value, lower, upper }: { label: string; value: number; lower: number; upper: number }) {
  return (
    <div className="min-w-0 bg-surface px-3 py-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-faint">{label}</span>
        <span className="mono text-xs text-body">{formatFixed(value, 4)}</span>
      </div>
      <div className="mono mt-1.5 text-[11px] text-faint">
        {formatFixed(lower, 4)} — {formatFixed(upper, 4)}
      </div>
    </div>
  );
}
