import { useState, type FormEvent } from "react";
import { apiFetch } from "../api";
import { useAction, useApi } from "../hooks";
import type { ApiKeyRecord, Rollout } from "../types";
import type { TabProps } from "../App";
import {
  Card,
  CodeBlock,
  CopyButton,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  StatusText,
  formatFixed,
  formatTime,
  titleCase,
} from "../components/ui";

const STAGES = ["shadow", "canary_5", "canary_25", "prod_100"] as const;
const STAGE_LABELS: Record<string, string> = {
  shadow: "Shadow",
  canary_5: "Canary 5%",
  canary_25: "Canary 25%",
  prod_100: "Production 100%",
  rolled_back: "Rolled back",
};

const ALL_SCOPES = ["read", "rank", "events", "ope", "features", "admin"] as const;

export function RolloutTab({ conn, onDisconnect, canAdmin }: TabProps) {
  const rollout = useApi<Rollout>(conn, "/v1/rollout");
  // Key listing requires admin scope; do not trigger a guaranteed 403 for viewers.
  const keys = useApi<{ keys: ApiKeyRecord[]; count: number }>(conn, canAdmin ? "/v1/keys" : null);
  const action = useAction();
  const keyAction = useAction();
  const [reason, setReason] = useState("Approved in Studio");
  const [confirmRollback, setConfirmRollback] = useState(false);
  const [keyName, setKeyName] = useState("ci-reader");
  const [scopes, setScopes] = useState<string[]>(["read", "rank", "events", "ope"]);
  const [newSecret, setNewSecret] = useState<string | null>(null);
  const [newKeyName, setNewKeyName] = useState("");

  if (rollout.loading && !rollout.data) {
    return (
      <div>
        <PageHeader
          title="Rollout & API Keys"
          description="Promote the candidate only after a passing gate. Rollback returns all traffic to the baseline immediately."
        />
        <LoadingBlock label="Loading rollout state and API keys…" />
      </div>
    );
  }
  if (rollout.error && !rollout.data) {
    return (
      <div>
        <PageHeader
          title="Rollout & API Keys"
          description="Promote the candidate only after a passing gate. Rollback returns all traffic to the baseline immediately."
        />
        <ErrorBlock message={rollout.error} status={rollout.status} onRetry={rollout.refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!rollout.data) return null;
  const r = rollout.data;
  const currentIndex = STAGES.indexOf(r.stage as (typeof STAGES)[number]);
  const gateReady = Boolean(r.rollout_gate_ready);
  const nextStage = r.next_stage;

  async function advance() {
    if (!reason.trim()) {
      await action.run(async () => {
        throw new Error("Enter a promotion reason.");
      });
      return;
    }
    const result = await action.run(
      () => apiFetch(conn, "/v1/rollout/advance", { method: "POST", body: { reason: reason.trim() } }),
      `Advanced to ${titleCase(nextStage ?? "")}.`,
    );
    if (result) rollout.refresh();
  }

  async function rollback() {
    const result = await action.run(
      () => apiFetch(conn, "/v1/rollout/rollback", { method: "POST", body: { reason: reason.trim() || "Emergency rollback from Studio" } }),
      "Rolled back. 100% of traffic now uses the baseline policy.",
    );
    setConfirmRollback(false);
    if (result) rollout.refresh();
  }

  async function resetShadow() {
    const result = await action.run(
      () => apiFetch(conn, "/v1/rollout/reset", { method: "POST", body: { reason: reason.trim() || "Start a new experiment" } }),
      "Reset to shadow. The previous gate was cleared.",
    );
    if (result) rollout.refresh();
  }

  async function createKey(event: FormEvent) {
    event.preventDefault();
    if (!keyName.trim() || scopes.length === 0) {
      await keyAction.run(async () => {
        throw new Error("Enter a key name and select at least one scope.");
      });
      return;
    }
    const result = await keyAction.run(
      () =>
        apiFetch<{ key: ApiKeyRecord; secret: string }>(conn, "/v1/keys", {
          method: "POST",
          body: { name: keyName.trim(), scopes },
        }),
    );
    if (result) {
      setNewSecret(result.secret);
      setNewKeyName(result.key.name);
      keys.refresh();
    }
  }

  async function revokeKey(keyId: string) {
    const result = await keyAction.run(
      () => apiFetch(conn, `/v1/keys/${keyId}`, { method: "DELETE" }),
      "API key revoked.",
    );
    if (result) keys.refresh();
  }

  const apiBase = conn.baseUrl.startsWith("/") ? `${window.location.origin}${conn.baseUrl}` : conn.baseUrl;
  const curlSnippet = `curl -X POST "${apiBase}/v1/rank" \\
  -H "X-API-Key: $CAUSALSTREAM_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"user_id": "user-42", "k": 5}'`;
  const jsSnippet = `const res = await fetch("${apiBase}/v1/rank", {
  method: "POST",
  headers: {
    "X-API-Key": process.env.CAUSALSTREAM_API_KEY,
    "Content-Type": "application/json",
  },
  body: JSON.stringify({ user_id: "user-42", k: 5 }),
});
const ranking = await res.json();`;
  const pySnippet = `import os, requests

res = requests.post(
    "${apiBase}/v1/rank",
    headers={"X-API-Key": os.environ["CAUSALSTREAM_API_KEY"]},
    json={"user_id": "user-42", "k": 5},
    timeout=1.0,
)
ranking = res.json()`;

  return (
    <div>
      <PageHeader
        title="Rollout & API Keys"
        description="Promote the candidate only after a passing gate. Rollback returns all traffic to the baseline immediately."
        actions={
          <button type="button" className="btn-ghost" onClick={() => { rollout.refresh(); keys.refresh(); }} disabled={rollout.loading}>
            {rollout.loading ? "Refreshing…" : "Refresh"}
          </button>
        }
      />

      {r.stage === "rolled_back" ? (
        <div className="mb-5">
          <Notice tone="red" title="Rollout is rolled back">
            Candidate traffic is 0%. Production serves the baseline policy. Reset to shadow and pass a new OPE gate
            before promoting again.
          </Notice>
        </div>
      ) : null}

      <Card
        title="Promotion state machine"
        subtitle="Shadow → canary 5% → canary 25% → production 100%"
        action={
          <StatusText tone={gateReady ? "green" : r.stage === "rolled_back" ? "red" : "amber"}>
            {gateReady ? "Gate ready" : "Gate not ready"}
          </StatusText>
        }
      >
        {!canAdmin ? (
          <div className="mb-4">
            <Notice tone="amber" title="View-only rollout access">
              Admin scope is required to change rollout state or manage API keys. This key can inspect traffic,
              history and the latest gate.
            </Notice>
          </div>
        ) : null}
        <div className="metric-strip grid-cols-1 sm:grid-cols-2 md:grid-cols-4">
          {STAGES.map((stage, index) => {
            const done = r.stage !== "rolled_back" && currentIndex > index;
            const active = r.stage === stage;
            const percent = stage === "shadow" ? 0 : stage === "canary_5" ? 5 : stage === "canary_25" ? 25 : 100;
            return (
              <div key={stage} className={`metric-cell !p-3.5 ${active ? "ring-1 ring-inset ring-success/40" : ""}`}>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-faint">Step {index + 1}</span>
                  {active ? (
                    <StatusText tone="green">Active</StatusText>
                  ) : done ? (
                    <span className="text-[11px] text-muted">Done</span>
                  ) : (
                    <span className="text-[11px] text-faint">Waiting</span>
                  )}
                </div>
                <div className="mt-1.5 text-[13px] font-semibold text-strong">{STAGE_LABELS[stage]}</div>
                <div className="mono mt-0.5 text-[11px] text-faint">{percent}% candidate traffic</div>
              </div>
            );
          })}
        </div>

        {r.traffic_health ? (
          <div className="mt-5 border-y border-line py-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-body">Traffic split health</span>
              <StatusText tone={r.traffic_health.srm_detected ? "red" : r.traffic_health.underpowered ? "zinc" : "green"}>
                {r.traffic_health.srm_detected ? "Split imbalanced" : r.traffic_health.underpowered ? "Underpowered window" : "Traffic balanced"}
              </StatusText>
            </div>
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-muted">
              <span>observed baseline {r.traffic_health.observed.baseline} · candidate {r.traffic_health.observed.candidate}</span>
              <span>expected candidate {(r.traffic_health.expected_candidate_fraction * 100).toFixed(2)}% ({formatFixed(r.traffic_health.expected.baseline, 1)} / {formatFixed(r.traffic_health.expected.candidate, 1)})</span>
              <span>p {r.traffic_health.p_value === null ? "—" : formatFixed(r.traffic_health.p_value, 4)} · alpha {r.traffic_health.threshold}</span>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-faint">
              Counts reset on each stage change, candidate change, rollback or reset. Small windows are marked
              underpowered. Repeat users can skew the split test, so treat this check as diagnostic.
            </p>
          </div>
        ) : null}

        <div className="mt-5 grid gap-4 lg:grid-cols-[1fr_auto]">
          <div className="metric-strip grid-cols-1 sm:grid-cols-3">
            <Info label="Baseline policy" value={r.baseline_policy} />
            <Info label="Candidate policy" value={r.candidate_policy ?? "Not registered"} />
            <Info
              label="Last gate"
              value={r.last_gate ? (r.last_gate.passed ? "Passed" : `Blocked: ${(r.last_gate.failed_checks ?? []).join(", ")}`) : "No evaluation yet"}
            />
          </div>
          <div className="flex flex-col gap-2 sm:min-w-[300px]">
            <label className="label" htmlFor="rollout-reason">Reason / audit note</label>
            <input
              id="rollout-reason"
              className="input"
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              disabled={!canAdmin}
            />
            <div className="mt-1 flex flex-wrap gap-2">
              {r.stage !== "rolled_back" ? (
                <button
                  type="button"
                  className="btn-primary"
                  disabled={action.busy || !gateReady || !nextStage || !r.candidate_policy || !canAdmin}
                  onClick={advance}
                  title={!gateReady ? "Run a passing OPE gate first" : undefined}
                >
                  {nextStage ? `Advance to ${titleCase(nextStage)}` : "Production live"}
                </button>
              ) : null}
              {r.stage !== "rolled_back" ? (
                <button type="button" className="btn-danger" disabled={action.busy || !canAdmin} onClick={() => setConfirmRollback(true)}>
                  Rollback
                </button>
              ) : null}
              {r.stage !== "shadow" ? (
                <button type="button" className="btn-ghost" disabled={action.busy || !canAdmin} onClick={resetShadow}>
                  Reset to shadow
                </button>
              ) : null}
            </div>
            {!gateReady && r.stage !== "rolled_back" ? (
              <p className="text-[11px] text-faint">
                Advance unlocks after the latest OPE passes every gate check. Rollback is always available.
              </p>
            ) : null}
            {confirmRollback ? (
              <div className="mt-1 border-l-2 border-danger bg-danger/10 px-3 py-2.5 text-xs text-danger">
                <div className="font-medium">Rollback immediately?</div>
                <p className="mt-1 text-danger/80">All traffic will use {r.baseline_policy}. This does not delete the candidate.</p>
                <div className="mt-2.5 flex gap-2">
                  <button type="button" className="btn-danger !px-2.5 !py-1 !text-xs" onClick={rollback} disabled={action.busy}>
                    Confirm rollback
                  </button>
                  <button type="button" className="btn-ghost !px-2.5 !py-1 !text-xs" onClick={() => setConfirmRollback(false)}>
                    Cancel
                  </button>
                </div>
              </div>
            ) : null}
          </div>
        </div>

        {action.error ? <div className="mt-4"><Notice tone="red">{action.error}</Notice></div> : null}
        {action.message ? <div className="mt-4"><Notice tone="green">{action.message}</Notice></div> : null}

        {r.history.length > 0 ? (
          <div className="mt-5 border-t border-line pt-4">
            <div className="label">Transition history</div>
            <div className="space-y-1.5">
              {[...r.history].reverse().map((item, index) => (
                <div key={`${item.timestamp}-${index}`} className="flex flex-wrap items-center gap-2 text-xs text-faint">
                  <span className="mono text-muted">{titleCase(item.from_stage)} → {titleCase(item.to_stage)}</span>
                  <span>· {item.actor}</span>
                  <span>· {item.reason}</span>
                  <span className="text-faint">· {formatTime(item.timestamp)}</span>
                </div>
              ))}
            </div>
          </div>
        ) : null}
      </Card>

      <div className="mt-5 grid items-start gap-5 xl:grid-cols-[1.15fr_1fr]">
        <Card
          title="Tenant API keys"
          subtitle="Secrets are hashed at rest and shown once at creation."
          action={
            <span className="num text-[11.5px] text-faint">
              {canAdmin ? (keys.data ? `${keys.data.count} total` : "—") : "Admin scope required"}
            </span>
          }
        >
          {!canAdmin ? (
            <Notice tone="amber" title="Tenant API keys are hidden">
              Listing, creating and revoking keys requires admin scope. Use an admin key to manage keys.
            </Notice>
          ) : keys.error ? (
            <ErrorBlock message={keys.error} status={keys.status} onRetry={keys.refresh} onDisconnect={onDisconnect} />
          ) : keys.loading && !keys.data ? (
            <LoadingBlock label="Loading keys…" />
          ) : (
            <>
              {newSecret ? (
                <div className="mb-4 border-l-2 border-success bg-success/[0.06] px-3.5 py-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-xs font-medium text-success">New key “{newKeyName}” · copy it now</div>
                    <CopyButton text={newSecret} label="Copy secret" />
                  </div>
                  <div className="mono mt-2 break-all border border-line bg-sunken px-2.5 py-2 text-[11px] text-success">
                    {newSecret}
                  </div>
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <span className="text-[11px] text-accent/80">Only a hash is stored. This secret cannot be shown again.</span>
                    <button type="button" className="text-[11px] text-muted underline-offset-2 hover:underline" onClick={() => setNewSecret(null)}>
                      Hide
                    </button>
                  </div>
                </div>
              ) : null}
              <ul className="divide-y divide-line">
                {(keys.data?.keys ?? []).map((key) => (
                  <li
                    key={key.key_id}
                    className={`flex min-w-0 flex-col gap-2.5 py-3 first:pt-0 sm:flex-row sm:items-start sm:justify-between sm:gap-4 ${key.revoked ? "opacity-55" : ""}`}
                  >
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2.5">
                        <span className="text-[13px] font-medium text-strong">{key.name}</span>
                        <StatusText tone={key.revoked ? "red" : "green"}>{key.revoked ? "Revoked" : "Active"}</StatusText>
                      </div>
                      <div className="mono mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10.5px] text-faint">
                        <span className="text-muted">{key.prefix}…{key.last4}</span>
                        <span>{key.key_id}</span>
                        <span>Created {formatTime(key.created_at)}</span>
                      </div>
                      <div className="mono mt-1.5 text-[10.5px] text-faint">{key.scopes.join(" · ")}</div>
                    </div>
                    {!key.revoked ? (
                      <button
                        type="button"
                        className="btn-ghost shrink-0 !px-2.5 !py-1 !text-[11.5px]"
                        onClick={() => revokeKey(key.key_id)}
                        disabled={keyAction.busy}
                      >
                        Revoke
                      </button>
                    ) : null}
                  </li>
                ))}
                {(keys.data?.keys ?? []).length === 0 ? (
                  <li className="py-2 text-[12px] text-faint">No API keys yet. Create a scoped key below.</li>
                ) : null}
              </ul>
              <form className="mt-5 space-y-3 border-t border-line pt-4" onSubmit={createKey}>
                <div className="grid gap-3 sm:grid-cols-[1fr_auto]">
                  <div>
                    <label className="label" htmlFor="key-name">New key name</label>
                    <input id="key-name" className="input" value={keyName} onChange={(e) => setKeyName(e.target.value)} />
                  </div>
                  <div className="flex items-end">
                    <button type="submit" className="btn-primary w-full sm:w-auto" disabled={keyAction.busy}>
                      {keyAction.busy ? "Creating…" : "Create scoped key"}
                    </button>
                  </div>
                </div>
                <div className="flex flex-wrap gap-x-4 gap-y-2">
                  {ALL_SCOPES.map((scope) => (
                    <label key={scope} className="flex cursor-pointer items-center gap-1.5 text-xs text-muted">
                      <input
                        type="checkbox"
                        className="h-3.5 w-3.5 accent-accent"
                        checked={scopes.includes(scope)}
                        onChange={(event) =>
                          setScopes((current) =>
                            event.target.checked ? [...current, scope] : current.filter((item) => item !== scope),
                          )
                        }
                      />
                      <span className="mono">{scope}</span>
                    </label>
                  ))}
                </div>
                {keyAction.error ? <Notice tone="red">{keyAction.error}</Notice> : null}
                {keyAction.message ? <Notice tone="green">{keyAction.message}</Notice> : null}
              </form>
            </>
          )}
        </Card>

        <div className="min-w-0 space-y-5">
          <Card title="SDK snippets" subtitle="Copy-ready calls for the ranking endpoint. Keep keys in environment variables.">
            <div className="space-y-4">
              <Snippet title="cURL" code={curlSnippet} />
              <Snippet title="JavaScript / TypeScript" code={jsSnippet} />
              <Snippet title="Python" code={pySnippet} />
            </div>
          </Card>
          <Card title="Other tenant endpoints" subtitle="Each key reaches only the surfaces allowed by its scopes">
            <div className="divide-y divide-line text-xs text-muted">
              <Endpoint method="POST" path="/v1/events" note="Click, conversion, purchase, skip and impression logs" />
              <Endpoint method="POST" path="/v1/ope/evaluate" note="DR-OPE / SNIPS / DRos + promotion gate" />
              <Endpoint method="POST" path="/v1/features/events" note="Point-in-time feature stream" />
              <Endpoint method="GET" path="/v1/overview" note="Live tenant KPI and drift snapshot" />
            </div>
            <p className="mt-4 text-[11px] leading-relaxed text-faint">
              No outbound webhooks are configured. Send events to <span className="mono">/v1/events</span> or poll OPE history.
            </p>
          </Card>
        </div>
      </div>
      <p className="mt-4 text-[11px] text-faint">
        Baseline policy: <span className="mono">{r.baseline_policy}</span> · Current stage:{" "}
        <span className="mono">{r.stage}</span> · Candidate traffic: <span className="mono">{formatFixed(r.traffic_percent, 0)}%</span>
      </p>
    </div>
  );
}

function Info({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric-cell !p-3">
      <div className="text-[11.5px] font-medium text-faint">{label}</div>
      <div className="mono mt-1 break-words text-[11.5px] text-body">{value}</div>
    </div>
  );
}

function Snippet({ title, code }: { title: string; code: string }) {
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted">{title}</span>
        <CopyButton text={code} />
      </div>
      <CodeBlock code={code} />
    </div>
  );
}

function Endpoint({ method, path, note }: { method: string; path: string; note: string }) {
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-2 first:pt-0 last:pb-0">
      <span className="mono w-8 shrink-0 text-[10px] text-accent">{method}</span>
      <span className="mono text-body">{path}</span>
      <span className="text-[11px] text-faint">— {note}</span>
    </div>
  );
}
