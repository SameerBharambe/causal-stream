import { useState, type FormEvent } from "react";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from "@tanstack/react-table";
import { opsFetch } from "../api";
import { useOpsAction, useOpsApi } from "../hooks";
import type { OpsTenant, OpsTenantsResponse } from "../types";
import type { OpsTabProps } from "../App";
import { stageTone } from "./OpsOverviewTab";
import {
  Card,
  CopyButton,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  StatusText,
  formatNumber,
  titleCase,
} from "../components/ui";

const columns: ColumnDef<OpsTenant>[] = [
  {
    id: "tenant",
    header: "Tenant",
    cell: ({ row }) => {
      const t = row.original;
      return (
        <div>
          <div className="font-medium text-strong">{t.name}</div>
          <div className="mono mt-0.5 text-[11px] text-faint">{t.tenant_id} · {t.region}</div>
        </div>
      );
    },
  },
  {
    id: "status",
    header: "Status",
    cell: ({ row }) => (
      <div className="flex flex-col items-start gap-1.5">
        <StatusText tone={row.original.status === "active" ? "green" : "red"}>{titleCase(row.original.status)}</StatusText>
        {row.original.kill_switch ? <StatusText tone="red">Kill switch</StatusText> : null}
      </div>
    ),
  },
  {
    id: "rollout",
    header: "Rollout",
    cell: ({ row }) => {
      const r = row.original.rollout;
      return (
        <div>
          <StatusText tone={stageTone(r.stage)}>{titleCase(r.stage)}</StatusText>
          <div className="mt-1.5 text-[11px] text-faint">
            {r.traffic_percent}% candidate · {r.candidate_policy ?? "no candidate"}
          </div>
          <div className="mt-0.5 text-[11px] text-faint">
            Gate: {row.original.last_gate ? (row.original.last_gate.passed ? "passed" : "blocked") : "none"}
          </div>
        </div>
      );
    },
  },
  {
    id: "usage",
    header: "Events (quota)",
    cell: ({ row }) => {
      const u = row.original.usage;
      const pct = u.monthly_event_quota > 0 ? Math.min(100, (u.events_ingested / u.monthly_event_quota) * 100) : 0;
      return (
        <div className="min-w-[150px]">
          <div className="mono text-xs text-body">
            {formatNumber(u.events_ingested, 0)} / {formatNumber(u.monthly_event_quota, 0)}
          </div>
          <div className="mt-1 h-1.5 overflow-hidden bg-elevated">
            <div className={`h-full ${pct > 90 ? "bg-danger" : "bg-warning/80"}`} style={{ width: `${pct}%` }} />
          </div>
          <div className="mt-1.5 text-[11px] text-faint">{formatNumber(u.monthly_event_remaining, 0)} remaining</div>
        </div>
      );
    },
  },
  {
    id: "billing",
    header: "Metering",
    cell: ({ row }) => {
      const u = row.original.usage;
      return (
        <div className="text-[11px] leading-relaxed text-faint">
          <div className="mono text-xs text-body">{formatNumber(u.billable_units, 0)} units</div>
          <div>{formatNumber(u.rank_requests, 0)} ranks · {formatNumber(u.ope_evaluations, 0)} OPE</div>
          <div>{formatNumber(u.fallback_serves, 0)} fallback · {formatNumber(u.feature_writes, 0)} feature writes</div>
        </div>
      );
    },
  },
  {
    id: "limits",
    header: "Limits",
    cell: ({ row }) => {
      const t = row.original;
      return (
        <div className="text-[11px] leading-relaxed text-faint">
          <div><span className="mono text-body">{formatNumber(t.qps_limit, 1)}</span> QPS</div>
          <div><span className="mono text-body">{formatNumber(t.storage_mb, 0)}</span> MB storage</div>
          <div><span className="mono text-body">{formatNumber(t.catalog_size, 0)}</span> catalog items</div>
        </div>
      );
    },
  },
  {
    id: "keys",
    header: "Keys",
    cell: ({ row }) => (
      <div className="text-xs text-muted">
        <div className="mono text-body">{row.original.keys} {row.original.keys === 1 ? "key" : "keys"}</div>
        <div className="mt-0.5 text-[11px] text-faint">
          {row.original.feature_contract ? `contract ${row.original.feature_contract}` : "no feature contract"}
        </div>
      </div>
    ),
  },
];

type CreateResponse = { tenant: OpsTenant; api_key: string; warning: string };

export function TenantsTab({ conn, onDisconnect }: OpsTabProps) {
  const { data, loading, error, status, refresh } = useOpsApi<OpsTenantsResponse>(conn, "/v1/ops/tenants");
  const createAction = useOpsAction();
  const [showForm, setShowForm] = useState(false);
  const [tenantId, setTenantId] = useState("");
  const [name, setName] = useState("");
  const [region, setRegion] = useState("us-east-1");
  const [qps, setQps] = useState("50");
  const [quota, setQuota] = useState("1000000");
  const [storage, setStorage] = useState("1024");
  const [created, setCreated] = useState<CreateResponse | null>(null);

  const tenants = data?.tenants ?? [];
  const table = useReactTable({
    data: tenants,
    columns,
    getCoreRowModel: getCoreRowModel(),
  });

  if (loading && !data) {
    return (
      <div>
        <PageHeader
          title="Tenants & quotas"
          description="Tenant lifecycle, region placement, quotas and usage-based metering."
        />
        <LoadingBlock label="Loading tenants…" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div>
        <PageHeader
          title="Tenants & quotas"
          description="Tenant lifecycle, region placement, quotas and usage-based metering."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }

  async function createTenant(event: FormEvent) {
    event.preventDefault();
    const qpsValue = Number(qps);
    const quotaValue = Number(quota);
    const storageValue = Number(storage);
    if (
      !tenantId.trim() ||
      !Number.isFinite(qpsValue) ||
      !Number.isFinite(quotaValue) ||
      !Number.isFinite(storageValue)
    ) {
      await createAction.run(async () => {
        throw new Error("Tenant ID and numeric limits are required.");
      });
      return;
    }
    const result = await createAction.run(
      () =>
        opsFetch<CreateResponse>(conn, "/v1/ops/tenants", {
          method: "POST",
          body: {
            tenant_id: tenantId.trim().toLowerCase(),
            name: name.trim() || undefined,
            region: region.trim() || "us-east-1",
            qps_limit: qpsValue,
            monthly_event_quota: Math.round(quotaValue),
            storage_mb: Math.round(storageValue),
          },
        }),
      "Tenant created.",
    );
    if (result) {
      setCreated(result);
      setTenantId("");
      setName("");
      refresh();
    }
  }

  return (
    <div>
      <PageHeader
        title="Tenants & quotas"
        description="Tenant lifecycle, region placement, quotas and usage-based metering."
        actions={
          <>
            <span className="num text-[11.5px] text-faint">
              {formatNumber(data?.total ?? 0, 0)} {data?.total === 1 ? "tenant" : "tenants"}
            </span>
            <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
              {loading ? "Refreshing…" : "Refresh"}
            </button>
            <button type="button" className="btn-primary" onClick={() => setShowForm((value) => !value)}>
              {showForm ? "Close form" : "New tenant"}
            </button>
          </>
        }
      />

      {error ? <div className="mb-5"><ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} /></div> : null}

      {created ? (
        <div className="mb-5 border-l-2 border-warning bg-warning/[0.06] px-4 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-sm font-medium text-warning">
              Tenant “{created.tenant.tenant_id}” created · one-time default admin key
            </div>
            <CopyButton text={created.api_key} label="Copy API key" />
          </div>
          <div className="mono mt-2.5 break-all border border-line bg-sunken px-3 py-2 text-[11px] text-warning">
            {created.api_key}
          </div>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-warning/70">
            <span>{created.warning}</span>
            <button type="button" className="underline-offset-2 hover:underline" onClick={() => setCreated(null)}>
              Hide key
            </button>
          </div>
        </div>
      ) : null}

      {showForm ? (
        <div className="mb-5">
          <Card title="Create tenant" subtitle="Creates an isolated tenant with one default admin key. The secret is shown once.">
            <form className="grid gap-4 md:grid-cols-3" onSubmit={createTenant}>
              <div>
                <label className="label" htmlFor="tenant-id">Tenant ID</label>
                <input id="tenant-id" className="input mono" value={tenantId} onChange={(e) => setTenantId(e.target.value)} placeholder="acme-retail" />
                <p className="field-hint">2–40 lowercase letters, digits, _ or -</p>
              </div>
              <div>
                <label className="label" htmlFor="tenant-name">Display name</label>
                <input id="tenant-name" className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="Acme Retail" />
              </div>
              <div>
                <label className="label" htmlFor="tenant-region">Region</label>
                <input id="tenant-region" className="input mono" value={region} onChange={(e) => setRegion(e.target.value)} placeholder="us-east-1" />
              </div>
              <div>
                <label className="label" htmlFor="tenant-qps">QPS limit</label>
                <input id="tenant-qps" className="input mono" value={qps} onChange={(e) => setQps(e.target.value)} />
              </div>
              <div>
                <label className="label" htmlFor="tenant-quota">Monthly event quota</label>
                <input id="tenant-quota" className="input mono" value={quota} onChange={(e) => setQuota(e.target.value)} />
              </div>
              <div>
                <label className="label" htmlFor="tenant-storage">Storage cap (MB)</label>
                <input id="tenant-storage" className="input mono" value={storage} onChange={(e) => setStorage(e.target.value)} />
              </div>
              {createAction.error ? <div className="md:col-span-3"><Notice tone="red">{createAction.error}</Notice></div> : null}
              <div className="md:col-span-3">
                <button type="submit" className="btn-primary" disabled={createAction.busy}>
                  {createAction.busy ? "Creating…" : "Create tenant + key"}
                </button>
              </div>
            </form>
          </Card>
        </div>
      ) : null}

      <Card
        title="All tenants"
        subtitle="Cross-tenant view · recorded in the audit log"
        action={<span className="num text-[11.5px] text-faint">{tenants.length} {tenants.length === 1 ? "row" : "rows"}</span>}
      >
        {tenants.length === 0 ? (
          <EmptyState title="No tenants registered">
            Use “New tenant” to create the first organization and its default API key.
          </EmptyState>
        ) : (
          <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Tenants table">
            <table className="w-full min-w-[1000px] border-collapse">
              <thead>
                {table.getHeaderGroups().map((headerGroup) => (
                  <tr key={headerGroup.id}>
                    {headerGroup.headers.map((header) => (
                      <th key={header.id} className="th">
                        {flexRender(header.column.columnDef.header, header.getContext())}
                      </th>
                    ))}
                  </tr>
                ))}
              </thead>
              <tbody>
                {table.getRowModel().rows.map((row) => (
                  <tr key={row.id} className="hover:bg-elevated/50">
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id} className="td">
                        {flexRender(cell.column.columnDef.cell, cell.getContext())}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <div className="mt-3 text-[11px] text-faint">
          Metering counts {" "}
          <span className="mono">ranked_items_served + events_ingested + ope_evaluations</span>. Quotas reset at the start of
          each UTC month.
        </div>
      </Card>
    </div>
  );
}
