import { Fragment, useMemo, useState, type FormEvent } from "react";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from "@tanstack/react-table";
import { opsDownload, opsFetch } from "../api";
import { useOpsAction, useOpsApi } from "../hooks";
import type { AuditEntry, AuditResponse, OpsHealth, OpsTenantsResponse } from "../types";

type LineageExport = {
  schema: string;
  lineage_schema_version: string;
  count: number;
  events: unknown[];
};

type EvidenceVerifyResult = {
  valid: boolean;
  signed?: boolean;
  signature_valid?: boolean;
  key_id?: string | null;
  binding?: { valid: boolean; errors?: string[] };
  errors?: string[];
};
import type { OpsTabProps } from "../App";
import { stageTone } from "./OpsOverviewTab";
import {
  StatusText,
  Card,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  formatNumber,
  titleCase,
} from "../components/ui";

const auditColumns: ColumnDef<AuditEntry>[] = [
  {
    id: "time",
    header: "Time",
    cell: ({ row }) => <span className="whitespace-nowrap text-[11px] text-faint">{new Date(row.original.time).toLocaleString()}</span>,
  },
  {
    id: "actor",
    header: "Actor",
    cell: ({ row }) => <span className="mono text-xs text-body">{row.original.actor}</span>,
  },
  {
    id: "action",
    header: "Action",
    cell: ({ row }) => <span className="mono text-[11px] text-warning/90">{row.original.action}</span>,
  },
  {
    id: "tenant",
    header: "Tenant",
    cell: ({ row }) => <span className="mono text-xs text-muted">{row.original.tenant_id ?? "—"}</span>,
  },
  {
    id: "resource",
    header: "Resource",
    cell: ({ row }) => (
      <span className="mono block max-w-[150px] truncate text-[11px] text-muted" title={row.original.resource ?? undefined}>
        {row.original.resource ?? "—"}
      </span>
    ),
  },
  {
    id: "detail",
    header: "Detail",
    cell: ({ row }) => {
      const detail = row.original.detail;
      const text = typeof detail === "string" ? detail : JSON.stringify(detail);
      return (
        <span className="mono block max-w-[210px] truncate text-[11px] text-faint" title={text}>
          {text ?? "—"}
        </span>
      );
    },
  },
];

export function IncidentTab({ conn, onDisconnect }: OpsTabProps) {
  const health = useOpsApi<OpsHealth>(conn, "/v1/ops/health", 8000);
  const tenants = useOpsApi<OpsTenantsResponse>(conn, "/v1/ops/tenants");
  const audit = useOpsApi<AuditResponse>(conn, "/v1/ops/audit?limit=200");
  const killAction = useOpsAction();
  const rollbackAction = useOpsAction();
  const exportAction = useOpsAction();
  const lineageAction = useOpsAction();
  const verifyAction = useOpsAction();

  const [evidenceText, setEvidenceText] = useState("");
  const [verifyResult, setVerifyResult] = useState<EvidenceVerifyResult | null>(null);
  const [target, setTarget] = useState("global");
  const [killReason, setKillReason] = useState("");
  const [rollbackTenant, setRollbackTenant] = useState("");
  const [rollbackReason, setRollbackReason] = useState("");
  const [filter, setFilter] = useState("");
  const [openAudit, setOpenAudit] = useState<string | null>(null);

  const entries = audit.data?.entries ?? [];
  const filtered = useMemo(() => {
    const query = filter.trim().toLowerCase();
    if (!query) return entries;
    return entries.filter((entry) =>
      [entry.actor, entry.action, entry.tenant_id ?? "", entry.resource ?? "", JSON.stringify(entry.detail ?? "")]
        .join(" ")
        .toLowerCase()
        .includes(query),
    );
  }, [entries, filter]);

  const table = useReactTable({ data: filtered, columns: auditColumns, getCoreRowModel: getCoreRowModel() });

  if ((health.loading && !health.data) || (tenants.loading && !tenants.data) || (audit.loading && !audit.data)) {
    return (
      <div>
        <PageHeader
          title="Kill switch & audit"
          description="Incident controls for global or tenant-scoped fallback, forced rollback, and the cross-tenant audit trail."
        />
        <LoadingBlock label="Loading incident controls and audit log…" />
      </div>
    );
  }
  if (health.error && !health.data) {
    return (
      <div>
        <PageHeader
          title="Kill switch & audit"
          description="Incident controls for global or tenant-scoped fallback, forced rollback, and the cross-tenant audit trail."
        />
        <ErrorBlock message={health.error} status={health.status} onRetry={health.refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  const h = health.data;
  if (!h) return null;
  const tenantList = tenants.data?.tenants ?? [];
  const selectedTenant = target === "global" ? null : tenantList.find((t) => t.tenant_id === target) ?? null;

  function refreshAll() {
    health.refresh();
    tenants.refresh();
    audit.refresh();
  }

  async function setKillSwitch(engaged: boolean) {
    if (!killReason.trim()) {
      await killAction.run(async () => {
        throw new Error("A reason is required for every kill-switch change.");
      });
      return;
    }
    const result = await killAction.run(
      () =>
        opsFetch(conn, "/v1/ops/kill-switch", {
          method: "POST",
          body: {
            tenant_id: target === "global" ? null : target,
            engaged,
            reason: killReason.trim(),
          },
        }),
      engaged
        ? `Kill switch engaged for ${target}. Requests now receive the cached top-popular fallback.`
        : `Kill switch released for ${target}. Normal ranking resumed.`,
    );
    if (result) {
      setKillReason("");
      refreshAll();
    }
  }

  async function forceRollback(event: FormEvent) {
    event.preventDefault();
    if (!rollbackTenant) {
      await rollbackAction.run(async () => {
        throw new Error("Select a tenant to roll back.");
      });
      return;
    }
    if (!rollbackReason.trim()) {
      await rollbackAction.run(async () => {
        throw new Error("A rollback reason is required.");
      });
      return;
    }
    const result = await rollbackAction.run(
      () =>
        opsFetch(conn, `/v1/ops/tenants/${encodeURIComponent(rollbackTenant)}/rollback`, {
          method: "POST",
          body: { reason: rollbackReason.trim() },
        }),
      `Tenant ${rollbackTenant} rolled back to its baseline policy.`,
    );
    if (result) {
      setRollbackReason("");
      refreshAll();
    }
  }

  async function exportAudit(format: "csv" | "json") {
    const result = await exportAction.run(async () => {
      const { blob, filename } = await opsDownload(conn, `/v1/ops/audit?format=${format}&limit=2000`);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 2000);
      return filename;
    }, `Audit export downloaded (${format.toUpperCase()}). The export itself is recorded in the audit log.`);
    if (result) audit.refresh();
  }

  async function exportLineage() {
    const result = await lineageAction.run(async () => {
      const data = await opsFetch<LineageExport>(conn, "/v1/ops/audit/lineage?limit=500");
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "causalstream-openlineage.json";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 2000);
      return `${data.count} events · ${data.schema} · lineage ${data.lineage_schema_version}`;
    }, "OpenLineage audit export downloaded. The export itself is recorded in the audit log.");
    if (result) audit.refresh();
  }

  async function verifyEvidence() {
    if (!evidenceText.trim()) {
      await verifyAction.run(async () => {
        throw new Error("Paste an evidence bundle JSON document first.");
      });
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(evidenceText);
    } catch {
      await verifyAction.run(async () => {
        throw new Error("Evidence bundle must be valid JSON.");
      });
      return;
    }
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      await verifyAction.run(async () => {
        throw new Error("Evidence bundle must be a JSON object.");
      });
      return;
    }
    const result = await verifyAction.run(
      () =>
        opsFetch<EvidenceVerifyResult>(conn, "/v1/ops/evidence/verify", {
          method: "POST",
          // Send the raw JSON text so numeric tokens stay exactly as downloaded.
          body: { bundle_json: evidenceText.trim(), require_signature: true, require_binding: true },
        }),
      "Evidence verification completed. The verification attempt is recorded in the audit log.",
    );
    if (result) {
      setVerifyResult(result);
      audit.refresh();
    }
  }

  return (
    <div>
      <PageHeader
        title="Kill switch & audit"
        description="Incident controls for global or tenant-scoped fallback, forced rollback, and the cross-tenant audit trail."
        actions={
          <>
            <StatusText tone={h.global_kill_switch.engaged ? "red" : "green"}>
              {h.global_kill_switch.engaged ? "Global kill switch ON" : "Global kill switch off"}
            </StatusText>
            <button type="button" className="btn-ghost" onClick={refreshAll}>
              Refresh
            </button>
          </>
        }
      />

      {health.error ? <div className="mb-5"><ErrorBlock message={health.error} status={health.status} onRetry={health.refresh} onDisconnect={onDisconnect} /></div> : null}

      <div className="grid gap-5 xl:grid-cols-2">
        <Card
          title="Model / feature incident controls"
          subtitle="Global or tenant-scoped · falls back to the last-known-good baseline slate"
          action={<span className="text-[11.5px] text-faint">Emergency path</span>}
        >
          {h.global_kill_switch.engaged ? (
            <div className="mb-4">
              <Notice tone="red" title="Global kill switch is engaged">
                {h.global_kill_switch.reason || "No reason recorded"}. Release it with a reason when serving is healthy again.
              </Notice>
            </div>
          ) : null}
          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="label" htmlFor="kill-target">Target</label>
                <select
                  id="kill-target"
                  className="input"
                  value={target}
                  onChange={(event) => {
                    setTarget(event.target.value);
                    killAction.run(async () => undefined);
                  }}
                >
                  <option value="global">Global — all tenants</option>
                  {tenantList.map((tenant) => (
                    <option key={tenant.tenant_id} value={tenant.tenant_id}>
                      {tenant.tenant_id}{tenant.kill_switch ? " (kill switch ON)" : ""}
                    </option>
                  ))}
                </select>
                {selectedTenant ? (
                  <p className="mt-1.5 text-[11px] text-faint">
                    Tenant switch: {selectedTenant.kill_switch ? `ON — ${selectedTenant.kill_switch_reason}` : "off"} · rollout{" "}
                    {titleCase(selectedTenant.rollout.stage)}
                  </p>
                ) : (
                  <p className="mt-1.5 text-[11px] text-faint">Applies to every tenant in every region.</p>
                )}
              </div>
              <div>
                <label className="label" htmlFor="kill-reason">Reason (written to audit log)</label>
                <input
                  id="kill-reason"
                  className="input"
                  value={killReason}
                  onChange={(event) => setKillReason(event.target.value)}
                  placeholder="e.g. candidate CTR regression"
                />
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn-danger" disabled={killAction.busy} onClick={() => setKillSwitch(true)}>
                {killAction.busy ? "Working…" : "Engage kill switch"}
              </button>
              <button type="button" className="btn-primary" disabled={killAction.busy} onClick={() => setKillSwitch(false)}>
                Release kill switch
              </button>
            </div>
            {killAction.error ? <Notice tone="red">{killAction.error}</Notice> : null}
            {killAction.message ? <Notice tone="green">{killAction.message}</Notice> : null}
            <p className="text-[11px] leading-relaxed text-faint">
              When engaged, ranking returns a deterministic popularity fallback slate. Keys and data are unchanged.
              Dead-letter replay is not included in this control plane.
            </p>
          </div>

          <div className="mt-5 border-t border-line pt-5">
            <div className="label">Tenant rollout states</div>
            {tenantList.length === 0 ? (
              <div className="text-xs text-faint">No tenants exist.</div>
            ) : (
              <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Tenant rollout states table">
                <table className="w-full min-w-[480px] border-collapse">
                  <thead>
                    <tr>
                      <th className="th">Tenant</th>
                      <th className="th">Stage</th>
                      <th className="th">Kill switch</th>
                      <th className="th">Last gate</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tenantList.map((tenant) => (
                      <tr key={tenant.tenant_id}>
                        <td className="td mono text-strong">{tenant.tenant_id}</td>
                        <td className="td"><StatusText tone={stageTone(tenant.rollout.stage)}>{titleCase(tenant.rollout.stage)}</StatusText></td>
                        <td className="td"><StatusText tone={tenant.kill_switch ? "red" : "zinc"}>{tenant.kill_switch ? "ON" : "Off"}</StatusText></td>
                        <td className="td">{tenant.last_gate ? (tenant.last_gate.passed ? "Passed" : "Blocked") : "None"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </Card>

        <Card title="Force tenant rollback" subtitle="Return one tenant to its baseline policy immediately">
          <form className="space-y-4" onSubmit={forceRollback}>
            <div>
              <label className="label" htmlFor="rollback-tenant">Tenant</label>
              <select id="rollback-tenant" className="input" value={rollbackTenant} onChange={(event) => setRollbackTenant(event.target.value)}>
                <option value="">Select a tenant…</option>
                {tenantList.map((tenant) => (
                  <option key={tenant.tenant_id} value={tenant.tenant_id}>
                    {tenant.tenant_id} — {titleCase(tenant.rollout.stage)} ({tenant.rollout.traffic_percent}% candidate)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="label" htmlFor="rollback-reason">Reason</label>
              <input id="rollback-reason" className="input" value={rollbackReason} onChange={(event) => setRollbackReason(event.target.value)} placeholder="e.g. ECE regression on canary" />
            </div>
            {rollbackAction.error ? <Notice tone="red">{rollbackAction.error}</Notice> : null}
            {rollbackAction.message ? <Notice tone="green">{rollbackAction.message}</Notice> : null}
            <button type="submit" className="btn-danger" disabled={rollbackAction.busy || !rollbackTenant}>
              {rollbackAction.busy ? "Rolling back…" : "Force rollback to baseline"}
            </button>
            <p className="text-[11px] leading-relaxed text-faint">
              Rollback keeps the candidate policy and its OPE report. To retry promotion, reset the tenant to shadow in
              Studio and pass a fresh gate. The action is recorded with actor <span className="mono">staff_ops</span>.
            </p>
          </form>

          <div className="mt-5 border-t border-line pt-5">
            <div className="label">Compliance exports</div>
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="btn-ghost" onClick={() => exportAudit("csv")} disabled={exportAction.busy}>
                Export CSV (last 2,000)
              </button>
              <button type="button" className="btn-ghost" onClick={() => exportAudit("json")} disabled={exportAction.busy}>
                Export JSON (last 2,000)
              </button>
            </div>
            {exportAction.error ? <div className="mt-3"><Notice tone="red">{exportAction.error}</Notice></div> : null}
            {exportAction.message ? <div className="mt-3"><Notice tone="green">{exportAction.message}</Notice></div> : null}
            <p className="mt-2.5 text-[11px] leading-relaxed text-faint">
              Exports include actor, action, tenant, resource, detail and IP fields. JSON exports add per-entry{" "}
              <span className="mono">prev_hash</span> / <span className="mono">entry_hash</span> chain fields. Chain status:{" "}
              <span className={h.audit_integrity.valid ? "text-accent" : "text-danger"}>
                {h.audit_integrity.valid ? "valid" : "INVALID"}
              </span>{" "}
              ({h.audit_integrity.source === "jsonl_file" ? "persisted JSONL" : "in-memory"}, {h.audit_integrity.checked} checked, {h.audit_integrity.write_errors} write errors).
            </p>
          </div>
        </Card>
      </div>

      <div className="mt-5 grid items-start gap-5 xl:grid-cols-2">
        <Card
          title="OpenLineage audit export"
          subtitle="Resolvable relationship fields for audit, policy versions, reports and rollouts"
          action={<span className="mono text-[10.5px] text-faint">JSON</span>}
        >
          <p className="text-xs leading-relaxed text-faint">
            Download recent audit entries as OpenLineage RunEvent objects with audit hash-chain fields and extracted
            report, policy-version, model and rollout relationships. The export is recorded as{" "}
            <span className="mono">ops.audit.lineage_export</span>.
          </p>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button type="button" className="btn-primary" onClick={exportLineage} disabled={lineageAction.busy}>
              {lineageAction.busy ? "Exporting…" : "Download lineage JSON"}
            </button>
          </div>
          {lineageAction.error ? <div className="mt-3"><Notice tone="red">{lineageAction.error}</Notice></div> : null}
          {lineageAction.message ? <div className="mt-3"><Notice tone="green">{lineageAction.message}</Notice></div> : null}
        </Card>
        <Card
          title="Verify evidence bundle"
          subtitle="Check signature, key id and exact policy/model/evaluation binding"
          action={<span className="mono text-[10.5px] text-faint">HMAC-SHA256</span>}
        >
          <label className="label" htmlFor="ops-evidence-json">Evidence bundle JSON</label>
          <textarea
            id="ops-evidence-json"
            className="input mono min-h-32 text-xs"
            value={evidenceText}
            onChange={(event) => setEvidenceText(event.target.value)}
            spellCheck={false}
            placeholder='Paste the JSON downloaded from Studio "Download evidence"'
          />
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button type="button" className="btn-primary" onClick={verifyEvidence} disabled={verifyAction.busy}>
              {verifyAction.busy ? "Verifying…" : "Verify evidence"}
            </button>
            {verifyResult ? (
              <StatusText tone={verifyResult.valid ? "green" : "red"}>
                {verifyResult.valid ? "Signature and binding valid" : "Verification failed"}
              </StatusText>
            ) : null}
          </div>
          {verifyAction.error ? <div className="mt-3"><Notice tone="red">{verifyAction.error}</Notice></div> : null}
          {verifyResult ? (
            <div className="mt-3 space-y-1 border-l-2 border-line pl-3 font-mono text-[11px] text-muted">
              <div>signed: {String(Boolean(verifyResult.signed))} · signature valid: {String(Boolean(verifyResult.signature_valid))}</div>
              <div>binding valid: {String(Boolean(verifyResult.binding?.valid))} · key: {verifyResult.key_id ?? "none"}</div>
              {verifyResult.errors && verifyResult.errors.length > 0 ? (
                <div className="text-danger">errors: {verifyResult.errors.join(" · ")}</div>
              ) : null}
            </div>
          ) : null}
          <p className="mt-3 text-[11px] leading-relaxed text-faint">
            Unsigned bundles fail when signatures are required. Signing uses the application-managed key on the Ops
            process, not KMS or external timestamping.
          </p>
        </Card>
      </div>

      <div className="mt-5">
        <Card
          title="Audit & compliance log"
          subtitle="Cross-tenant reads and writes · latest 200 entries · newest last"
          action={<span className="num text-[11.5px] text-faint">{audit.data ? `${audit.data.count} entries` : "—"}</span>}
        >
          {audit.error ? (
            <ErrorBlock message={audit.error} status={audit.status} onRetry={audit.refresh} onDisconnect={onDisconnect} />
          ) : (
            <>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <input
                  className="input max-w-sm"
                  value={filter}
                  onChange={(event) => setFilter(event.target.value)}
                  placeholder="Filter by actor, action, tenant or detail…"
                  aria-label="Filter audit log"
                />
                <span className="text-[11px] text-faint">{formatNumber(filtered.length, 0)} of {formatNumber(entries.length, 0)} shown</span>
              </div>
              {filtered.length === 0 ? (
                <EmptyState title={entries.length === 0 ? "No audit entries yet" : "No entries match this filter"}>
                  {entries.length === 0 ? "Staff and tenant actions will be recorded here as they occur." : "Clear the filter to see all entries."}
                </EmptyState>
              ) : (
                <div className="overflow-x-auto rounded-md border border-line" tabIndex={0} role="region" aria-label="Audit entries table">
                  <table className="w-full min-w-[860px] border-collapse">
                    <thead>
                      {table.getHeaderGroups().map((headerGroup) => (
                        <tr key={headerGroup.id}>
                          {headerGroup.headers.map((header) => (
                            <th key={header.id} className="th">
                              {flexRender(header.column.columnDef.header, header.getContext())}
                            </th>
                          ))}
                          <th className="th">Inspect</th>
                        </tr>
                      ))}
                    </thead>
                    <tbody>
                      {table.getRowModel().rows.map((row) => {
                        const entry = row.original;
                        const open = openAudit === row.id;
                        const detailText =
                          typeof entry.detail === "string" ? entry.detail : JSON.stringify(entry.detail, null, 2);
                        return (
                          <Fragment key={row.id}>
                            <tr className="hover:bg-elevated/50">
                              {row.getVisibleCells().map((cell) => (
                                <td key={cell.id} className="td !py-2.5">
                                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                                </td>
                              ))}
                              <td className="td !py-2">
                                <button
                                  type="button"
                                  className="btn-quiet !min-h-6 !px-2 !py-1 !text-[11px]"
                                  aria-expanded={open}
                                  aria-controls={`audit-detail-${row.id}`}
                                  onClick={() => setOpenAudit(open ? null : row.id)}
                                >
                                  {open ? "Hide" : "Details"}
                                </button>
                              </td>
                            </tr>
                            {open ? (
                              <tr id={`audit-detail-${row.id}`} className="bg-sunken/70">
                                <td colSpan={7} className="td !py-3">
                                  <dl className="grid gap-x-3 gap-y-1.5 text-[11px]">
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Timestamp</dt>
                                      <dd className="mono break-all text-muted">
                                        {entry.time} · {entry.timestamp}
                                      </dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Actor</dt>
                                      <dd className="mono break-all text-body">{entry.actor}</dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Action</dt>
                                      <dd className="mono break-all text-warning/90">{entry.action}</dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Tenant</dt>
                                      <dd className="mono break-all text-muted">{entry.tenant_id ?? "—"}</dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Client IP</dt>
                                      <dd className="mono break-all text-muted">{entry.ip ?? "—"}</dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Entry hash</dt>
                                      <dd className="mono break-all text-muted">{entry.entry_hash ?? "—"}</dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Resource</dt>
                                      <dd className="mono break-all text-body">{entry.resource ?? "—"}</dd>
                                    </div>
                                    <div className="grid grid-cols-[92px_minmax(0,1fr)] gap-2">
                                      <dt className="text-faint">Detail</dt>
                                      <dd className="min-w-0">
                                        <pre className="whitespace-pre-wrap break-all border border-line bg-sunken p-2.5 font-mono text-[11px] leading-relaxed text-body">
                                          {detailText}
                                        </pre>
                                      </dd>
                                    </div>
                                  </dl>
                                </td>
                              </tr>
                            ) : null}
                          </Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </Card>
      </div>
    </div>
  );
}
