import { useMemo, useState } from "react";
import { useOpsApi } from "../hooks";
import type { OpsMethodsResponse, OpsRetrievalResponse } from "../types";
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
  titleCase,
  type Tone,
} from "../components/ui";

const STATUS_TONE: Record<string, Tone> = {
  production_approved: "green",
  native: "blue",
  integrated_adapter: "amber",
  experimental: "amber",
  external_reference: "zinc",
};

function statusLabel(status: string): string {
  const spaced = status.replace(/_/g, " ");
  return spaced ? spaced.charAt(0).toUpperCase() + spaced.slice(1) : spaced;
}

export function ModelsTab({ conn, onDisconnect }: OpsTabProps) {
  const registry = useOpsApi<OpsMethodsResponse>(conn, "/v1/ops/methods", 30000);
  const retrieval = useOpsApi<OpsRetrievalResponse>(conn, "/v1/ops/retrieval", 10000);
  const [status, setStatus] = useState("all");
  const [query, setQuery] = useState("");

  const methods = useMemo(() => {
    const rows = registry.data?.methods ?? [];
    const needle = query.trim().toLowerCase();
    return rows.filter((row) => {
      if (status !== "all" && row.status !== status) return false;
      if (needle && !`${row.id} ${row.name} ${row.family} ${row.license}`.toLowerCase().includes(needle)) return false;
      return true;
    });
  }, [registry.data, status, query]);

  if (registry.loading && !registry.data) {
    return (
      <div>
        <PageHeader
          title="Models & indices"
          description="Staff view of the method registry, optional backend availability and per-tenant retrieval-index health. Values are live; unconfigured indexes are reported as not configured."
        />
        <LoadingBlock label="Loading method registry…" />
      </div>
    );
  }
  if (registry.error && !registry.data) {
    return (
      <div>
        <PageHeader
          title="Models & indices"
          description="Staff view of the method registry, optional backend availability and per-tenant retrieval-index health. Values are live; unconfigured indexes are reported as not configured."
        />
        <ErrorBlock message={registry.error} status={registry.status} onRetry={registry.refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!registry.data) return null;
  const snap = registry.data;
  const idx = retrieval.data;

  return (
    <div>
      <PageHeader
        title="Models & indices"
        description="Staff view of the method registry, optional backend availability and per-tenant retrieval-index health. Values are live; unconfigured indexes are reported as not configured."
        actions={
          <>
            <span className="num text-[11.5px] text-faint">{formatNumber(snap.summary.total, 0)} methods</span>
            <StatusText tone={snap.backend_availability.faiss ? "green" : "zinc"}>FAISS {snap.backend_availability.faiss ? "available" : "not installed"}</StatusText>
            <button type="button" className="btn-ghost !min-h-7 !py-1 !text-xs" onClick={() => { registry.refresh(); retrieval.refresh(); }} disabled={registry.loading || retrieval.loading}>
              {registry.loading || retrieval.loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      <div className="metric-strip grid-cols-2 lg:grid-cols-4">
        <Stat bare label="Production approved" value={formatNumber(snap.summary.by_status.production_approved ?? 0, 0)} hint="Runtime methods covered by tests" tone="green" />
        <Stat bare label="Integrated adapters" value={formatNumber(snap.summary.by_status.integrated_adapter ?? 0, 0)} hint="Optional external libraries" tone="amber" />
        <Stat bare label="External references" value={formatNumber(snap.summary.by_status.external_reference ?? 0, 0)} hint="Assessed; not integrated" />
        <Stat
          bare
          label="Indexes configured"
          value={idx ? `${formatNumber(idx.indexes_configured, 0)} / ${formatNumber(idx.total, 0)}` : "—"}
          hint={
            idx
              ? `${idx.total} ${idx.total === 1 ? "tenant" : "tenants"} · exact NumPy fallback otherwise`
              : "Retrieval status unavailable"
          }
          tone={idx && idx.indexes_configured > 0 ? "green" : "zinc"}
        />
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1fr_1.1fr]">
        <Card title="Retrieval index health by tenant" subtitle="Sanitized index identity and freshness; no cross-tenant catalog data">
          {retrieval.error && !idx ? (
            <ErrorBlock message={retrieval.error} status={retrieval.status} onRetry={retrieval.refresh} onDisconnect={onDisconnect} />
          ) : !idx ? (
            <LoadingBlock label="Loading retrieval health…" />
          ) : idx.tenants.length === 0 ? (
            <EmptyState title="No tenants exist yet">Create a tenant first; retrieval health appears here after the tenant loads an index artifact.</EmptyState>
          ) : (
            <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Retrieval index health table">
              <table className="w-full text-left text-[12px]">
                <thead className="text-faint">
                  <tr>
                    <th className="py-1.5 pr-3 font-medium">Tenant</th>
                    <th className="py-1.5 pr-3 font-medium">Backend</th>
                    <th className="py-1.5 pr-3 font-medium">Catalog</th>
                    <th className="py-1.5 pr-3 font-medium">Index</th>
                    <th className="py-1.5 pr-3 font-medium">Version / age</th>
                    <th className="py-1.5 font-medium">Edges</th>
                  </tr>
                </thead>
                <tbody>
                  {idx.tenants.map((row) => (
                    <tr key={row.tenant_id} className="border-t border-line">
                      <td className="py-2 pr-3 font-medium text-strong">{row.tenant_id}</td>
                      <td className="py-2 pr-3 text-muted">{titleCase(row.configured_backend.replace(/_/g, " "))}</td>
                      <td className="py-2 pr-3 text-muted">{formatNumber(row.catalog_items, 0)}</td>
                      <td className="py-2 pr-3">
                        <StatusText tone={row.retrieval_index_configured ? "green" : "zinc"}>
                          {row.retrieval_index_configured ? (row.index_backend ?? "loaded") : "not configured"}
                        </StatusText>
                      </td>
                      <td className="py-2 pr-3 text-muted">
                        {row.retrieval_index_configured
                          ? `${row.index_version ?? "unversioned"} · ${row.age_seconds === null ? "age unknown" : `${formatFixed(row.age_seconds / 3600, 1)} h`}`
                          : "—"}
                      </td>
                      <td className="py-2 text-muted">{row.item_item_edges === null ? "—" : formatNumber(row.item_item_edges, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-3 text-[11.5px] leading-relaxed text-faint">{idx.note}</p>
            </div>
          )}
          {idx && idx.indexes_configured === 0 ? (
            <div className="mt-4"><Notice tone="zinc" title="No tenant has loaded a retrieval-index artifact">Tenants use exact catalog-embedding search (two-tower source) or popularity-only retrieval. Item-item and session sources fall back to request-local co-occurrence.</Notice></div>
          ) : null}
        </Card>

        <Card title="Method registry" subtitle="Read-only staff snapshot; external references are not integrated">
          <div className="flex flex-wrap items-end gap-2">
            <label className="text-[11px] text-faint">
              Search
              <input className="input mt-1 w-52" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="id, name, license…" />
            </label>
            <label className="text-[11px] text-faint">
              Status
              <select className="input mt-1" value={status} onChange={(event) => setStatus(event.target.value)}>
                <option value="all">All statuses</option>
                {Object.keys(snap.summary.status_definitions).map((key) => <option key={key} value={key}>{statusLabel(key)}</option>)}
              </select>
            </label>
            <span className="num pb-1.5 text-[11.5px] text-faint">{methods.length} shown</span>
          </div>
          <div
            className="mt-3 max-h-[640px] divide-y divide-line overflow-y-auto pr-1"
            tabIndex={0}
            role="region"
            aria-label="Method registry entries"
          >
            {methods.map((method) => (
              <div key={method.id} className="py-3 first:pt-1">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-[12.5px] font-medium text-strong">{method.name}</div>
                    <div className="mono text-[10.5px] text-faint">{method.id} · {method.family}</div>
                  </div>
                  <StatusText tone={STATUS_TONE[method.status] ?? "zinc"}>{statusLabel(method.status)}</StatusText>
                </div>
                <div className="mt-1.5 text-[11.5px] leading-relaxed text-muted">
                  {method.license} · {method.dependencies.join(", ")} · reproduction: {method.reproduction_status}
                </div>
                {method.limitations ? <div className="mt-1 text-[11px] leading-relaxed text-faint">{method.limitations}</div> : null}
              </div>
            ))}
          </div>
          <p className="mt-3 border-t border-line pt-2.5 text-[11.5px] leading-relaxed text-faint">{snap.note}</p>
        </Card>
      </div>
    </div>
  );
}
