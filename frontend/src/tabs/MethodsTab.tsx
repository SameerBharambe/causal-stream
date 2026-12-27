import { useMemo, useState } from "react";
import { useApi } from "../hooks";
import type { MethodSpec, MethodsSnapshot, RetrievalDiagnostics } from "../types";
import type { TabProps } from "../App";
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
  return status === "production_approved" ? "Production approved" : status === "integrated_adapter" ? "Integrated adapter" : status === "external_reference" ? "External reference" : titleCase(status);
}

function MethodRow({ method }: { method: MethodSpec }) {
  return (
    <div className="py-3.5 first:pt-0 last:pb-0">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[13px] font-semibold text-strong">{method.name}</div>
          <div className="mono mt-0.5 text-[10.5px] text-faint">{method.id} · {method.family}</div>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <StatusText tone={STATUS_TONE[method.status] ?? "zinc"}>{statusLabel(method.status)}</StatusText>
          <span className="mono text-[10.5px] text-faint">{method.reproduction_status}</span>
        </div>
      </div>
      <dl className="mt-3 grid gap-x-5 gap-y-2 text-[12px] sm:grid-cols-2 xl:grid-cols-3">
        <div><dt className="text-faint">License</dt><dd className="mt-0.5 text-muted">{method.license}</dd></div>
        <div><dt className="text-faint">Dependencies</dt><dd className="mt-0.5 break-words text-muted">{method.dependencies.join(", ")}</dd></div>
        <div><dt className="text-faint">Hardware</dt><dd className="mt-0.5 text-muted">{method.hardware}</dd></div>
        <div><dt className="text-faint">Training</dt><dd className="mt-0.5 break-words text-muted">{method.training_interface}</dd></div>
        <div><dt className="text-faint">Inference</dt><dd className="mt-0.5 break-words text-muted">{method.inference_interface}</dd></div>
        <div><dt className="text-faint">Evaluation protocol</dt><dd className="mt-0.5 break-words text-muted">{method.evaluation_protocol}</dd></div>
        <div><dt className="text-faint">Latency / memory profile</dt><dd className="mt-0.5 break-words text-muted">{method.latency_profile}; {method.memory_profile}</dd></div>
        <div><dt className="text-faint">Artifact version</dt><dd className="mt-0.5 break-words text-muted">{method.artifact_version}</dd></div>
        <div><dt className="text-faint">Feature requirements</dt><dd className="mt-0.5 break-words text-muted">{method.feature_requirements}</dd></div>
      </dl>
      {method.limitations ? (
        <p className="mt-3 border-t border-line pt-2.5 text-[12px] leading-relaxed text-muted">
          <span className="font-medium text-strong">Limits: </span>{method.limitations}
        </p>
      ) : null}
      {method.evidence.length > 0 ? (
        <div className="mono mt-2 text-[10.5px] leading-relaxed text-faint">{method.evidence.join(" · ")}</div>
      ) : null}
    </div>
  );
}

export function MethodsTab({ conn, onDisconnect }: TabProps) {
  const registry = useApi<MethodsSnapshot>(conn, "/v1/methods");
  const diagnostics = useApi<RetrievalDiagnostics>(conn, "/v1/recommendations/retrieval/status");
  const [family, setFamily] = useState("all");
  const [status, setStatus] = useState("all");
  const [query, setQuery] = useState("");

  const families = useMemo(
    () => Object.keys(registry.data?.summary.by_family ?? {}).sort(),
    [registry.data],
  );
  const filtered = useMemo(() => {
    const rows = registry.data?.methods ?? [];
    const needle = query.trim().toLowerCase();
    return rows.filter((row) => {
      if (family !== "all" && row.family !== family) return false;
      if (status !== "all" && row.status !== status) return false;
      if (needle && !`${row.id} ${row.name} ${row.family} ${row.limitations}`.toLowerCase().includes(needle)) return false;
      return true;
    });
  }, [registry.data, family, status, query]);

  if (registry.loading && !registry.data) {
    return (
      <div>
        <PageHeader
          title="Methods & Retrieval"
          description="Inspect retrieval, ranking, re-ranking, bandit, causal and feature methods with provenance, licenses, dependencies and the tenant's live retrieval configuration."
        />
        <LoadingBlock label="Loading method registry…" />
      </div>
    );
  }
  if (registry.error && !registry.data) {
    return (
      <div>
        <PageHeader
          title="Methods & Retrieval"
          description="Inspect retrieval, ranking, re-ranking, bandit, causal and feature methods with provenance, licenses, dependencies and the tenant's live retrieval configuration."
        />
        <ErrorBlock message={registry.error} status={registry.status} onRetry={registry.refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!registry.data) return null;
  const snap = registry.data;
  const statusCounts = snap.summary.by_status;
  const diag = diagnostics.data;

  return (
    <div>
      <PageHeader
        title="Methods & Retrieval"
        description="Inspect retrieval, ranking, re-ranking, bandit, causal and feature methods with provenance, licenses, dependencies and the tenant's live retrieval configuration."
        actions={
          <>
            <span className="num text-[11.5px] text-faint">{formatNumber(snap.summary.total, 0)} methods</span>
            <StatusText tone={snap.backend_availability.faiss ? "green" : "zinc"}>
              FAISS {snap.backend_availability.faiss ? "available" : "not installed"}
            </StatusText>
            <button type="button" className="btn-ghost !min-h-7 !py-1 !text-xs" onClick={() => { registry.refresh(); diagnostics.refresh(); }} disabled={registry.loading || diagnostics.loading}>
              {registry.loading || diagnostics.loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      <div className="metric-strip grid-cols-2 lg:grid-cols-4">
        <Stat bare label="Production approved" value={formatNumber(statusCounts.production_approved ?? 0, 0)} hint="Runtime code covered by tests" tone="green" />
        <Stat bare label="Integrated adapters" value={formatNumber(statusCounts.integrated_adapter ?? 0, 0)} hint="Optional external libraries via adapters" tone="amber" />
        <Stat bare label="Experimental" value={formatNumber(statusCounts.experimental ?? 0, 0)} hint="Research-only reference implementations" tone="blue" />
        <Stat bare label="External references" value={formatNumber(statusCounts.external_reference ?? 0, 0)} hint="Assessed; no code integrated" />
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1fr_1.05fr]">
        <Card title="Registry" subtitle="Status separates production code, optional adapters, research implementations and external references">
          <div className="flex flex-wrap items-end gap-2">
            <label className="text-[11px] text-faint">
              Search
              <input className="input mt-1 w-56" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="id, name, family…" />
            </label>
            <label className="text-[11px] text-faint">
              Family
              <select className="input mt-1" value={family} onChange={(event) => setFamily(event.target.value)}>
                <option value="all">All families</option>
                {families.map((item) => <option key={item} value={item}>{titleCase(item.replace(/_/g, " "))}</option>)}
              </select>
            </label>
            <label className="text-[11px] text-faint">
              Status
              <select className="input mt-1" value={status} onChange={(event) => setStatus(event.target.value)}>
                <option value="all">All statuses</option>
                {Object.keys(snap.summary.status_definitions).map((item) => <option key={item} value={item}>{statusLabel(item)}</option>)}
              </select>
            </label>
            <span className="num pb-1.5 text-[11.5px] text-faint">{filtered.length} shown</span>
          </div>
          {filtered.length === 0 ? (
            <div className="mt-4"><EmptyState title="No methods match these filters">Clear the search or choose another family or status.</EmptyState></div>
          ) : (
            <div
              className="mt-4 max-h-[760px] divide-y divide-line overflow-y-auto pr-1"
              tabIndex={0}
              role="region"
              aria-label="Method registry entries"
            >
              {filtered.map((method) => <MethodRow key={method.id} method={method} />)}
            </div>
          )}
        </Card>

        <div className="min-w-0 space-y-5">
          <Card title="Your retrieval configuration" subtitle="Live tenant diagnostics from the recommendation engine">
            {diagnostics.error && !diag ? (
              <ErrorBlock message={diagnostics.error} status={diagnostics.status} onRetry={diagnostics.refresh} onDisconnect={onDisconnect} />
            ) : !diag ? (
              <LoadingBlock label="Loading retrieval diagnostics…" />
            ) : (
              <>
                <div className="metric-strip grid-cols-2">
                  <Stat bare label="Configured backend" value={<span className="text-[16px]">{titleCase(diag.configured_backend.replace(/_/g, " "))}</span>} hint={`${formatNumber(diag.catalog_items, 0)} catalog items`} />
                  <Stat bare label="Embedding dim" value={diag.embedding_dim === null ? "—" : formatNumber(diag.embedding_dim, 0)} hint="Uniform catalog embedding width" />
                  <Stat bare label="Retrieval index" value={<span className="text-[16px]">{diag.retrieval_index_configured ? "Loaded" : "Not configured"}</span>} hint={diag.retrieval_index ? `Version ${diag.retrieval_index.version}` : "No offline index artifact attached"} tone={diag.retrieval_index_configured ? "green" : "amber"} />
                  <Stat bare label="FAISS" value={<span className="text-[16px]">{diag.faiss_available ? "Available" : "Not installed"}</span>} hint="Optional ANN backend" tone={diag.faiss_available ? "green" : "zinc"} />
                </div>
                {diag.retrieval_index ? (
                  <dl className="mt-4 grid gap-x-5 gap-y-1.5 text-[12px] sm:grid-cols-2">
                    <div><dt className="text-faint">Index backend</dt><dd className="text-muted">{diag.retrieval_index.backend}</dd></div>
                    <div><dt className="text-faint">Index items</dt><dd className="text-muted">{formatNumber(diag.retrieval_index.n_items, 0)}</dd></div>
                    <div><dt className="text-faint">Item-item edges</dt><dd className="text-muted">{formatNumber(diag.retrieval_index.item_item_edges, 0)}</dd></div>
                    <div><dt className="text-faint">Transition edges</dt><dd className="text-muted">{formatNumber(diag.retrieval_index.transition_edges, 0)}</dd></div>
                    <div><dt className="text-faint">Freshness (age)</dt><dd className="text-muted">{diag.retrieval_index.age_seconds === null ? "Unknown" : `${formatFixed(diag.retrieval_index.age_seconds / 3600, 1)} h`}</dd></div>
                    <div><dt className="text-faint">Source hash</dt><dd className="break-all font-mono text-[11px] text-muted">{diag.retrieval_index.source_sha256 ?? "not recorded"}</dd></div>
                  </dl>
                ) : (
                  <div className="mt-4"><Notice tone="amber" title="No retrieval index artifact is loaded">The engine uses catalog embeddings with exact NumPy search or popularity-only retrieval. Item-item and session sources fall back to request-local co-occurrence. No index freshness or ANN latency is shown because no index is attached.</Notice></div>
                )}
                <div className="mt-4 flex flex-wrap items-baseline gap-x-2 text-[11px] text-faint">
                  <span>Supported repetition policies</span>
                  <span className="mono text-[10.5px] text-muted">{diag.repetition_policies.join(" · ")}</span>
                </div>
                <p className="mt-3 text-[11.5px] leading-relaxed text-faint">{diag.note}</p>
              </>
            )}
          </Card>

          <Card title="Status definitions" subtitle="How to read registry provenance">
            <dl className="space-y-2 text-[12px]">
              {Object.entries(snap.summary.status_definitions).map(([key, value]) => (
                <div key={key} className="flex gap-2.5">
                  <dt className="w-36 shrink-0"><StatusText tone={STATUS_TONE[key] ?? "zinc"}>{statusLabel(key)}</StatusText></dt>
                  <dd className="text-muted">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-3 border-t border-line pt-2.5 text-[11.5px] leading-relaxed text-faint">{snap.note}</p>
          </Card>
        </div>
      </div>
    </div>
  );
}
