import { useState, type FormEvent } from "react";
import { apiFetch } from "../api";
import { useAction, useApi } from "../hooks";
import type {
  DeadLetterEntry,
  DeadLetterList,
  DeadLetterReplayResult,
  DurableFeatureHistoryResponse,
  FeatureRead,
  FeatureSnapshot,
  IngestionStatus,
} from "../types";
import type { TabProps } from "../App";

type CatalogRecord = {
  item_id: number;
  embedding: number[];
  features?: number[] | null;
  uplift?: number;
  popularity?: number;
  metadata?: Record<string, unknown>;
};

type CatalogResponse = { total: number; items: CatalogRecord[] };
import {
  Card,
  EmptyState,
  ErrorBlock,
  JsonBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  Stat,
  StatusText,
  formatFixed,
  formatNumber,
  formatTime,
} from "../components/ui";

export function FeaturesTab({ conn, onDisconnect, canAdmin, canFeatures, canEvents }: TabProps) {
  const { data, loading, error, status, refresh } = useApi<FeatureSnapshot>(conn, "/v1/features");
  const catalogApi = useApi<CatalogResponse>(conn, "/v1/catalog/items");
  const ingestionApi = useApi<IngestionStatus>(conn, "/v1/ingestion/status");
  const contractAction = useAction();
  const writeAction = useAction();
  const queryAction = useAction();
  const catalogAction = useAction();
  const deadLetterAction = useAction();
  const replayAction = useAction();
  const historyAction = useAction();

  const [version, setVersion] = useState("v1");
  const [schemaText, setSchemaText] = useState('{\n  "demand": "float",\n  "promo": "bool"\n}');
  const [transformText, setTransformText] = useState('{\n  "demand": "log1p"\n}');
  const [maxAge, setMaxAge] = useState("60");
  const [entityName, setEntityName] = useState("entity");
  const [owner, setOwner] = useState("");
  const [missingPolicy, setMissingPolicy] = useState<"reject" | "fill_zero">("reject");
  const [entityId, setEntityId] = useState("");
  const [eventTs, setEventTs] = useState("");
  const [featuresText, setFeaturesText] = useState('{\n  "demand": 12.5,\n  "promo": false\n}');
  const [queryEntity, setQueryEntity] = useState("");
  const [queryAsOf, setQueryAsOf] = useState("");
  const [queryMode, setQueryMode] = useState<"serving" | "as_of">("serving");
  const [queryResult, setQueryResult] = useState<FeatureRead | null>(null);
  const [catalogItemId, setCatalogItemId] = useState("");
  const [catalogEmbedding, setCatalogEmbedding] = useState("[1, 0, 0, 0]");
  const [catalogMetadata, setCatalogMetadata] = useState(
    '{\n  "categories": ["general"],\n  "available": true\n}',
  );
  const [catalogPopularity, setCatalogPopularity] = useState("0");
  const [catalogUplift, setCatalogUplift] = useState("0");
  const [deadScope, setDeadScope] = useState<"events" | "features" | "outcomes">("events");
  const [deadLetters, setDeadLetters] = useState<DeadLetterList | null>(null);
  const [replayResult, setReplayResult] = useState<DeadLetterReplayResult | null>(null);
  const [historyEntity, setHistoryEntity] = useState("");
  const [historyAsOf, setHistoryAsOf] = useState("");
  const [historyKnowledge, setHistoryKnowledge] = useState("");
  const [historyFeatures, setHistoryFeatures] = useState("");
  const [historyResult, setHistoryResult] = useState<DurableFeatureHistoryResponse | null>(null);

  if (loading && !data) {
    return (
      <div>
        <PageHeader
          title="Features & Streams"
          description="Define one versioned feature contract, ingest timestamped events and verify point-in-time reads."
        />
        <LoadingBlock label="Loading feature contract and stream state…" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div>
        <PageHeader
          title="Features & Streams"
          description="Define one versioned feature contract, ingest timestamped events and verify point-in-time reads."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!data) return null;
  const snap = data;
  const contract = snap.contract;
  const catalogItems = catalogApi.data?.items ?? [];
  const catalogTotal = catalogApi.data?.total ?? 0;
  const ingestion = ingestionApi.data;
  const eventLog = ingestion?.event_log;
  const featureHistory = ingestion?.feature_history;
  const outcomeLog = ingestion?.outcome_log;
  const eventLogReady = Boolean(eventLog?.enabled);
  const featureHistoryReady = Boolean(featureHistory?.enabled);
  const outcomeLogReady = Boolean(outcomeLog?.enabled);
  const openDeadLetters =
    (eventLog?.dead_letters_open ?? 0) +
    (featureHistory?.dead_letters_open ?? 0) +
    (outcomeLog?.dead_letters_open ?? 0);

  async function submitCatalog(event: FormEvent) {
    event.preventDefault();
    if (!canAdmin) {
      await catalogAction.run(async () => {
        throw new Error("Admin scope is required to change the catalog.");
      });
      return;
    }
    const idValue = Number(catalogItemId);
    if (!Number.isInteger(idValue) || idValue < 0) {
      await catalogAction.run(async () => {
        throw new Error("Item ID must be a non-negative whole number.");
      });
      return;
    }
    let embedding: unknown;
    let metadata: unknown;
    try {
      embedding = JSON.parse(catalogEmbedding);
      metadata = JSON.parse(catalogMetadata);
    } catch {
      await catalogAction.run(async () => {
        throw new Error("Embedding and metadata must be valid JSON.");
      });
      return;
    }
    if (
      !Array.isArray(embedding) ||
      embedding.length === 0 ||
      embedding.length > 512 ||
      embedding.some((value) => typeof value !== "number" || !Number.isFinite(value))
    ) {
      await catalogAction.run(async () => {
        throw new Error("Embedding must be a JSON array of 1–512 finite numbers.");
      });
      return;
    }
    if (typeof metadata !== "object" || metadata === null || Array.isArray(metadata)) {
      await catalogAction.run(async () => {
        throw new Error("Metadata must be a JSON object.");
      });
      return;
    }
    const popularity = Number(catalogPopularity);
    const uplift = Number(catalogUplift);
    if (!Number.isFinite(popularity) || popularity < 0 || !Number.isFinite(uplift)) {
      await catalogAction.run(async () => {
        throw new Error("Popularity must be finite and non-negative; uplift must be finite.");
      });
      return;
    }
    const result = await catalogAction.run(
      () =>
        apiFetch(conn, "/v1/catalog/items", {
          method: "POST",
          body: {
            items: [
              {
                item_id: idValue,
                embedding,
                uplift,
                popularity,
                metadata,
              },
            ],
          },
        }),
      "Catalog item saved. It is available to retrieval and recommendation experiences.",
    );
    if (result) catalogApi.refresh();
  }

  async function bindContract(event: FormEvent) {
    event.preventDefault();
    let schema: unknown;
    let transform: unknown;
    try {
      schema = JSON.parse(schemaText);
      transform = JSON.parse(transformText);
    } catch {
      contractAction.clear();
      contractAction.run(async () => {
        throw new Error("Schema and transform spec must be valid JSON.");
      });
      return;
    }
    const maxAgeValue = maxAge.trim() === "" ? null : Number(maxAge);
    if (maxAgeValue !== null && (!Number.isFinite(maxAgeValue) || maxAgeValue < 0)) {
      await contractAction.run(async () => {
        throw new Error("max_age_s must be a non-negative number or blank.");
      });
      return;
    }
    const result = await contractAction.run(
      () =>
        apiFetch(conn, "/v1/features/contract", {
          method: "POST",
          body: {
            version: version.trim(),
            name: "features",
            schema,
            transform_spec: transform,
            max_age_s: maxAgeValue,
            entity: entityName.trim(),
            owner: owner.trim(),
            missing_value_policy: missingPolicy,
          },
        }),
      "Feature contract bound. Training and serving reads now check this exact hash.",
    );
    if (result) refresh();
  }

  async function writeFeature(event: FormEvent) {
    event.preventDefault();
    let parsed: unknown;
    try {
      parsed = JSON.parse(featuresText);
    } catch {
      await writeAction.run(async () => {
        throw new Error("Features must be valid JSON.");
      });
      return;
    }
    const ts = Number(eventTs);
    if (!entityId.trim() || !Number.isFinite(ts)) {
      await writeAction.run(async () => {
        throw new Error("Entity ID and a finite numeric event timestamp are required.");
      });
      return;
    }
    const result = await writeAction.run(
      () =>
        apiFetch(conn, "/v1/features/events", {
          method: "POST",
          body: { events: [{ entity_id: entityId.trim(), event_ts: ts, features: parsed }] },
        }),
      "Feature event written to the point-in-time store.",
    );
    if (result) refresh();
  }

  async function loadDeadLetters() {
    if (!canEvents) {
      await deadLetterAction.run(async () => {
        throw new Error("Listing dead letters requires the events scope.");
      });
      return;
    }
    const result = await deadLetterAction.run(() =>
      apiFetch<DeadLetterList>(conn, `/v1/ingestion/dead-letters?scope=${deadScope}&limit=50`),
    );
    if (result) {
      setDeadLetters(result);
      setReplayResult(null);
      replayAction.clear();
    }
  }

  async function replayDeadLetters() {
    if (!canEvents) {
      await replayAction.run(async () => {
        throw new Error("Replaying dead letters requires the events scope.");
      });
      return;
    }
    const result = await replayAction.run(() =>
      apiFetch<DeadLetterReplayResult>(
        conn,
        `/v1/ingestion/dead-letters/replay?scope=${deadScope}&limit=50`,
        { method: "POST" },
      ),
    );
    if (result) {
      setReplayResult(result);
      ingestionApi.refresh();
      if (deadLetters) {
        const refreshed = await deadLetterAction.run(() =>
          apiFetch<DeadLetterList>(conn, `/v1/ingestion/dead-letters?scope=${deadScope}&limit=50`),
        );
        if (refreshed) setDeadLetters(refreshed);
      }
    }
  }

  async function runDurableHistoryQuery(event: FormEvent) {
    event.preventDefault();
    const asOf = Number(historyAsOf);
    const knowledge = historyKnowledge.trim() === "" ? undefined : Number(historyKnowledge);
    if (!historyEntity.trim() || !Number.isFinite(asOf)) {
      await historyAction.run(async () => {
        throw new Error("Entity ID and a finite as_of_ts are required.");
      });
      return;
    }
    if (knowledge !== undefined && !Number.isFinite(knowledge)) {
      await historyAction.run(async () => {
        throw new Error("knowledge_ts must be a finite number or blank.");
      });
      return;
    }
    const featureNames = historyFeatures
      .split(",")
      .map((name) => name.trim())
      .filter(Boolean);
    const body: Record<string, unknown> = {
      entity_id: historyEntity.trim(),
      as_of_ts: asOf,
    };
    if (knowledge !== undefined) body.knowledge_ts = knowledge;
    if (featureNames.length > 0) body.feature_names = featureNames;
    const result = await historyAction.run(() =>
      apiFetch<DurableFeatureHistoryResponse>(conn, "/v1/features/history/query", {
        method: "POST",
        body,
      }),
    );
    if (result) setHistoryResult(result);
  }

  async function runQuery(event: FormEvent) {
    event.preventDefault();
    const asOf = Number(queryAsOf);
    if (!queryEntity.trim() || !Number.isFinite(asOf)) {
      await queryAction.run(async () => {
        throw new Error("Entity ID and a finite as_of_ts are required.");
      });
      return;
    }
    const result = await queryAction.run(() =>
      apiFetch<FeatureRead>(conn, "/v1/features/query", {
        method: "POST",
        body: { entity_id: queryEntity.trim(), as_of_ts: asOf, mode: queryMode },
      }),
    );
    if (result) setQueryResult(result);
  }

  return (
    <div>
      <PageHeader
        title="Features & Streams"
        description="Define one versioned feature contract, ingest timestamped events and verify point-in-time reads."
        actions={
          <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        }
      />

      <Card
        title="Catalog"
        subtitle="Items available to retrieval and recommendations. Embeddings must share one dimension."
        action={
          <span className={`num text-[11.5px] ${catalogTotal > 0 ? "text-faint" : "text-warning"}`}>
            {formatNumber(catalogTotal, 0)} {catalogTotal === 1 ? "item" : "items"}
          </span>
        }
        className="mb-5"
      >
        {catalogApi.error ? (
          <ErrorBlock
            message={catalogApi.error}
            status={catalogApi.status}
            onRetry={catalogApi.refresh}
            onDisconnect={onDisconnect}
          />
        ) : catalogApi.loading && !catalogApi.data ? (
          <LoadingBlock label="Loading catalog…" />
        ) : (
          <>
            {catalogItems.length === 0 ? (
              <EmptyState title="No catalog items yet">
                Add at least one item with an embedding so recommendations can retrieve candidates. Bulk loading is
                also available through <span className="mono">POST /v1/catalog/items</span>.
              </EmptyState>
            ) : (
              <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Catalog items table">
                <table className="w-full min-w-[620px] border-collapse">
                  <thead>
                    <tr>
                      <th className="th">Item</th>
                      <th className="th">Categories</th>
                      <th className="th">Price</th>
                      <th className="th">Popularity</th>
                      <th className="th">Uplift</th>
                      <th className="th">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {catalogItems.map((item) => {
                      const meta = item.metadata ?? {};
                      const rawCategories = Array.isArray(meta.categories)
                        ? meta.categories.map(String)
                        : meta.category !== undefined
                          ? [String(meta.category)]
                          : [];
                      const price = typeof meta.price === "number" ? formatFixed(meta.price, 2) : "—";
                      const available = meta.available !== false;
                      return (
                        <tr key={item.item_id}>
                          <td className="td mono text-strong">{item.item_id}</td>
                          <td className="td">{rawCategories.length > 0 ? rawCategories.join(", ") : "—"}</td>
                          <td className="td mono">{price}</td>
                          <td className="td mono">{formatFixed(item.popularity ?? 0, 2)}</td>
                          <td className="td mono">{formatFixed(item.uplift ?? 0, 3)}</td>
                          <td className="td">
                            <StatusText tone={available ? "green" : "zinc"}>
                              {available ? "Available" : "Unavailable"}
                            </StatusText>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <details className="mt-4 border-y border-line py-3">
              <summary className="cursor-pointer text-xs font-medium text-body">
                Add or update a catalog item
              </summary>
              {!canAdmin ? (
                <div className="mt-3">
                  <Notice tone="amber">
                    Admin scope is required to change the catalog. This key can inspect existing items.
                  </Notice>
                </div>
              ) : (
                <form className="mt-3 space-y-3" onSubmit={submitCatalog}>
                  {catalogAction.error ? <Notice tone="red">{catalogAction.error}</Notice> : null}
                  {catalogAction.message ? <Notice tone="green">{catalogAction.message}</Notice> : null}
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div>
                      <label className="label" htmlFor="catalog-item-id">Item ID</label>
                      <input
                        id="catalog-item-id"
                        className="input mono"
                        value={catalogItemId}
                        onChange={(e) => setCatalogItemId(e.target.value)}
                        placeholder="101"
                        disabled={catalogAction.busy}
                      />
                    </div>
                    <div>
                      <label className="label" htmlFor="catalog-popularity">Popularity</label>
                      <input
                        id="catalog-popularity"
                        className="input mono"
                        value={catalogPopularity}
                        onChange={(e) => setCatalogPopularity(e.target.value)}
                        placeholder="0"
                        disabled={catalogAction.busy}
                      />
                    </div>
                    <div>
                      <label className="label" htmlFor="catalog-uplift">Uplift</label>
                      <input
                        id="catalog-uplift"
                        className="input mono"
                        value={catalogUplift}
                        onChange={(e) => setCatalogUplift(e.target.value)}
                        placeholder="0"
                        disabled={catalogAction.busy}
                      />
                    </div>
                  </div>
                  <div className="grid gap-3 lg:grid-cols-2">
                    <div>
                      <label className="label" htmlFor="catalog-embedding">
                        Embedding JSON (1–512 finite numbers)
                      </label>
                      <textarea
                        id="catalog-embedding"
                        className="input mono min-h-[84px]"
                        value={catalogEmbedding}
                        onChange={(e) => setCatalogEmbedding(e.target.value)}
                        spellCheck={false}
                        disabled={catalogAction.busy}
                      />
                    </div>
                    <div>
                      <label className="label" htmlFor="catalog-metadata">
                        Metadata JSON (categories, price, seller, available)
                      </label>
                      <textarea
                        id="catalog-metadata"
                        className="input mono min-h-[84px]"
                        value={catalogMetadata}
                        onChange={(e) => setCatalogMetadata(e.target.value)}
                        spellCheck={false}
                        disabled={catalogAction.busy}
                      />
                    </div>
                  </div>
                  <button type="submit" className="btn-primary" disabled={catalogAction.busy}>
                    {catalogAction.busy ? "Saving…" : "Save catalog item"}
                  </button>
                </form>
              )}
            </details>
          </>
        )}
      </Card>

      <Card
        title="Ingestion & recovery"
        subtitle="Durable event log, bitemporal feature history and dead-letter recovery."
        action={
          <button
            type="button"
            className="btn-ghost"
            onClick={ingestionApi.refresh}
            disabled={ingestionApi.loading}
          >
            {ingestionApi.loading ? "Refreshing…" : "Refresh ingestion"}
          </button>
        }
        className="mb-5"
      >
        {ingestionApi.error ? (
          <ErrorBlock
            message={ingestionApi.error}
            status={ingestionApi.status}
            onRetry={ingestionApi.refresh}
            onDisconnect={onDisconnect}
          />
        ) : ingestionApi.loading && !ingestion ? (
          <LoadingBlock label="Loading durable ingestion status…" />
        ) : ingestion ? (
          <>
            {!eventLogReady || !featureHistoryReady || (ingestion.outcome_log && !outcomeLogReady) ? (
              <div className="mb-4">
                <Notice tone="amber" title="Durable storage partially configured">
                  {!eventLogReady
                    ? `Event log: ${eventLog?.reason ?? "not configured"}. `
                    : ""}
                  {!featureHistoryReady
                    ? `Feature history: ${featureHistory?.reason ?? "not configured"}. `
                    : ""}
                  {ingestion.outcome_log && !outcomeLogReady
                    ? `Decision/outcome log: ${outcomeLog?.reason ?? "not configured"}.`
                    : ""}
                </Notice>
              </div>
            ) : null}
            <div className="metric-strip grid-cols-2 lg:grid-cols-4">
              <Stat
                bare
                label="Event log"
                value={eventLogReady ? "Ready" : "Off"}
                hint={`${formatNumber(eventLog?.event_count ?? 0, 0)} stored · ${formatNumber(eventLog?.dead_letters_open ?? 0, 0)} open dead letters`}
              />
              <Stat
                bare
                label="Feature history"
                value={featureHistoryReady ? "Ready" : "Off"}
                hint={`${formatNumber(featureHistory?.record_count ?? 0, 0)} records · ${formatNumber(featureHistory?.dead_letters_open ?? 0, 0)} open dead letters`}
              />
              <Stat
                bare
                label="Event log watermark lag"
                value={
                  eventLog?.watermark_lag_s === null || eventLog?.watermark_lag_s === undefined
                    ? "No events"
                    : `${formatFixed(eventLog.watermark_lag_s, 1)} s`
                }
                hint={`Accepted ${formatNumber(eventLog?.accepted_total ?? 0, 0)} · duplicates ${formatNumber(eventLog?.duplicates_total ?? 0, 0)} · late ${formatNumber(eventLog?.late_total ?? 0, 0)}`}
              />
              <Stat
                bare
                label="Open dead letters"
                value={formatNumber(openDeadLetters, 0)}
                hint={`${eventLog?.cursors?.length ?? 0} replay cursor${(eventLog?.cursors?.length ?? 0) === 1 ? "" : "s"} · ${formatNumber(eventLog?.dead_lettered_total ?? 0, 0)} events dead-lettered total`}
              />
            </div>
            <div className="mt-4 grid gap-3 sm:grid-cols-3">
              <Stat
                bare
                label="Decision ledger"
                value={outcomeLogReady ? "Ready" : "Off"}
                hint={`${formatNumber(outcomeLog?.decision_count ?? 0, 0)} decisions · ${formatNumber(outcomeLog?.decisions_accepted_total ?? 0, 0)} accepted`}
              />
              <Stat
                bare
                label="Outcome attribution ledger"
                value={outcomeLogReady ? "Ready" : "Off"}
                hint={`${formatNumber(outcomeLog?.outcome_count ?? 0, 0)} outcomes · ${formatNumber(outcomeLog?.outcomes_accepted_total ?? 0, 0)} accepted`}
              />
              <Stat
                bare
                label="Decision/outcome dead letters"
                value={formatNumber(outcomeLog?.dead_letters_open ?? 0, 0)}
                hint={`${formatNumber(outcomeLog?.decisions_dead_lettered_total ?? 0, 0)} decisions · ${formatNumber(outcomeLog?.outcomes_dead_lettered_total ?? 0, 0)} outcomes dead-lettered total`}
              />
            </div>

            <div className="mt-5 grid gap-6 lg:grid-cols-2">
              <section aria-labelledby="dead-letter-heading">
                <h3 id="dead-letter-heading" className="text-[13px] font-semibold text-strong">
                  Dead-letter recovery
                </h3>
                <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
                  Inspect and retry rejected events or feature records. Replay is audited and keeps still-invalid entries
                  open with the validation reason.
                </p>
                {!canEvents ? (
                  <div className="mt-3">
                    <Notice tone="amber">
                      Listing and replaying dead letters requires the <span className="mono">events</span> scope.
                    </Notice>
                  </div>
                ) : null}
                <div className="mt-3 grid gap-3 sm:grid-cols-[170px_1fr]">
                  <div>
                    <label className="label" htmlFor="dlq-scope">Dead-letter scope</label>
                    <select
                      id="dlq-scope"
                      className="input"
                      value={deadScope}
                      onChange={(e) => {
                        setDeadScope(e.target.value as "events" | "features" | "outcomes");
                        setDeadLetters(null);
                        setReplayResult(null);
                        deadLetterAction.clear();
                        replayAction.clear();
                      }}
                      disabled={deadLetterAction.busy || replayAction.busy}
                    >
                      <option value="events">Events</option>
                      <option value="features">Feature history</option>
                      <option value="outcomes">Decision / outcome log</option>
                    </select>
                  </div>
                  <div className="flex flex-wrap items-end gap-2">
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={loadDeadLetters}
                      disabled={!canEvents || deadLetterAction.busy || replayAction.busy}
                    >
                      {deadLetterAction.busy ? "Loading…" : "Load dead letters"}
                    </button>
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={replayDeadLetters}
                      disabled={!canEvents || replayAction.busy || deadLetterAction.busy}
                    >
                      {replayAction.busy ? "Replaying…" : "Replay dead letters"}
                    </button>
                  </div>
                </div>
                {deadLetterAction.error ? (
                  <div className="mt-3">
                    <Notice tone="red">{deadLetterAction.error}</Notice>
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
                      Dead-letter replay finished: {replayResult.replayed} replayed, {replayResult.failed.length}{" "}
                      still invalid.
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
                        The{" "}
                        {deadLetters.scope === "events"
                          ? "event log"
                          : deadLetters.scope === "features"
                            ? "feature history"
                            : "decision/outcome log"}{" "}
                        has no rejected entries waiting.
                      </EmptyState>
                    </div>
                  ) : (
                    <div
                      className="mt-3 overflow-x-auto"
                      tabIndex={0}
                      role="region"
                      aria-label="Dead-letter entries table"
                    >
                      <table className="w-full min-w-[460px] border-collapse">
                        <thead>
                          <tr>
                            <th className="th">ID</th>
                            <th className="th">Target</th>
                            <th className="th">Reason</th>
                            <th className="th">Failed</th>
                          </tr>
                        </thead>
                        <tbody>
                          {deadLetters.entries.map((entry: DeadLetterEntry) => (
                            <tr key={entry.id}>
                              <td className="td mono">{entry.id}</td>
                              <td className="td mono">
                                {entry.event_id ??
                                  ([
                                    entry.outcome_id,
                                    entry.entity_id,
                                    entry.feature_name,
                                  ]
                                    .filter(Boolean)
                                    .join(" / ") ||
                                    "—")}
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
                    Load the queue to inspect open entries for{" "}
                    {deadScope === "events"
                      ? "events"
                      : deadScope === "features"
                        ? "feature history"
                        : "decision/outcome records"}.
                  </p>
                )}
              </section>

              <section aria-labelledby="durable-history-heading">
                <h3 id="durable-history-heading" className="text-[13px] font-semibold text-strong">
                  Durable feature history
                </h3>
                <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
                  Query the bitemporal store as of an event time and knowledge time. Records with a later knowledge time
                  never appear.
                </p>
                <form className="mt-3 space-y-3" onSubmit={runDurableHistoryQuery}>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label className="label" htmlFor="history-entity">Entity ID</label>
                      <input
                        id="history-entity"
                        className="input mono"
                        value={historyEntity}
                        onChange={(e) => setHistoryEntity(e.target.value)}
                        placeholder="u1"
                        disabled={historyAction.busy}
                      />
                    </div>
                    <div>
                      <label className="label" htmlFor="history-asof">As-of time (epoch seconds)</label>
                      <input
                        id="history-asof"
                        className="input mono"
                        value={historyAsOf}
                        onChange={(e) => setHistoryAsOf(e.target.value)}
                        placeholder="e.g. 1735689600"
                        disabled={historyAction.busy}
                      />
                    </div>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label className="label" htmlFor="history-knowledge">
                        Knowledge time (optional)
                      </label>
                      <input
                        id="history-knowledge"
                        className="input mono"
                        value={historyKnowledge}
                        onChange={(e) => setHistoryKnowledge(e.target.value)}
                        placeholder="Blank = now"
                        disabled={historyAction.busy}
                      />
                    </div>
                    <div>
                      <label className="label" htmlFor="history-features">
                        Feature names (optional, comma separated)
                      </label>
                      <input
                        id="history-features"
                        className="input mono"
                        value={historyFeatures}
                        onChange={(e) => setHistoryFeatures(e.target.value)}
                        placeholder="demand, promo"
                        disabled={historyAction.busy}
                      />
                    </div>
                  </div>
                  {historyAction.error ? <Notice tone="red">{historyAction.error}</Notice> : null}
                  <button type="submit" className="btn-ghost" disabled={historyAction.busy}>
                    {historyAction.busy ? "Querying…" : "Query durable history"}
                  </button>
                </form>
                {historyResult ? (
                  <div className="mt-4 space-y-3">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-faint">
                      <StatusText tone={historyResult.count > 0 ? "green" : "zinc"}>
                        {historyResult.count} {historyResult.count === 1 ? "feature" : "features"}
                      </StatusText>
                      <span>knowledge_ts {formatTime(historyResult.knowledge_ts)}</span>
                    </div>
                    {historyResult.missing_feature_names.length > 0 ? (
                      <Notice tone="amber">
                        Missing at this cutoff: {historyResult.missing_feature_names.join(", ")}
                      </Notice>
                    ) : null}
                    <JsonBlock value={historyResult.features} />
                  </div>
                ) : null}
              </section>
            </div>
          </>
        ) : null}
      </Card>

      {!contract ? (
        <div className="grid gap-5 lg:grid-cols-[1.05fr_1fr]">
          <Card title="No feature contract bound" subtitle="Reads and writes stay closed until a contract is bound">
            <EmptyState title="This tenant has no feature contract">
              A contract fixes the schema, transform spec and optional freshness limit under one version. Serving and
              training verify that version before returning any value.
            </EmptyState>
            <form className="mt-5 space-y-4" onSubmit={bindContract}>
              {!canFeatures ? (
                <Notice tone="amber" title="View-only contract access">
                  Binding a feature contract requires the <span className="mono">features</span> scope.
                </Notice>
              ) : null}
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="label" htmlFor="contract-version">Contract version</label>
                  <input id="contract-version" className="input mono" value={version} onChange={(e) => setVersion(e.target.value)} disabled={!canFeatures} />
                </div>
                <div>
                  <label className="label" htmlFor="contract-max-age">Freshness limit (seconds, optional)</label>
                  <input id="contract-max-age" className="input mono" value={maxAge} onChange={(e) => setMaxAge(e.target.value)} placeholder="Blank = no TTL" disabled={!canFeatures} />
                </div>
                <div>
                  <label className="label" htmlFor="contract-entity">Entity name</label>
                  <input id="contract-entity" className="input mono" value={entityName} onChange={(e) => setEntityName(e.target.value)} disabled={!canFeatures} />
                </div>
                <div>
                  <label className="label" htmlFor="contract-owner">Feature owner (optional)</label>
                  <input id="contract-owner" className="input mono" value={owner} onChange={(e) => setOwner(e.target.value)} placeholder="team or owner" disabled={!canFeatures} />
                </div>
                <div>
                  <label className="label" htmlFor="contract-missing-policy">Missing-value policy</label>
                  <select id="contract-missing-policy" className="input" value={missingPolicy} onChange={(e) => setMissingPolicy(e.target.value as "reject" | "fill_zero")} disabled={!canFeatures}>
                    <option value="reject">Reject missing values</option>
                    <option value="fill_zero">Fill numeric missing with zero</option>
                  </select>
                </div>
              </div>
              <div>
                <label className="label" htmlFor="contract-schema">Schema JSON (feature → float | int | bool | str)</label>
                <textarea id="contract-schema" className="input mono min-h-[108px]" value={schemaText} onChange={(e) => setSchemaText(e.target.value)} spellCheck={false} disabled={!canFeatures} />
              </div>
              <div>
                <label className="label" htmlFor="contract-transform">Transform spec JSON</label>
                <textarea id="contract-transform" className="input mono min-h-[72px]" value={transformText} onChange={(e) => setTransformText(e.target.value)} spellCheck={false} disabled={!canFeatures} />
              </div>
              {contractAction.error ? <Notice tone="red">{contractAction.error}</Notice> : null}
              <button type="submit" className="btn-primary" disabled={contractAction.busy || !canFeatures}>
                {contractAction.busy ? "Binding…" : "Bind feature contract"}
              </button>
            </form>
          </Card>
          <Card title="Point-in-time guarantees" subtitle="How reads stay time-safe">
            <ul className="space-y-3 text-[12.5px] leading-relaxed text-muted">
              <li><span className="text-body">No future reads.</span> A lookup uses only the newest record at or before the requested time.</li>
              <li><span className="text-body">No silent skew.</span> Every record carries the contract version. A schema or transform mismatch fails closed.</li>
              <li><span className="text-body">Stale data is rejected.</span> When a record is older than the freshness limit, the read returns no features and is marked degraded.</li>
              <li><span className="text-body">Webhook ingestion.</span> Send events through <span className="mono">POST /v1/features/events</span>. No Kafka consumer is configured in this deployment.</li>
            </ul>
          </Card>
        </div>
      ) : (
        <>
          <div className="mb-5 flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <StatusText tone={snap.leakage_audit.zero_leakage ? "green" : "red"}>
              {snap.leakage_audit.zero_leakage ? "Leakage audit passed" : "Leakage audit failed"}
            </StatusText>
            <span className="text-[11.5px] text-muted">Contract {contract.version}</span>
            <span className="mono break-all text-[10.5px] text-faint">{contract.contract_hash}</span>
          </div>
          {snap.online_store_degraded ? (
            <div className="mb-5">
              <Notice tone="amber" title="Online store degraded">
                The durable online store was unreachable. Reads fell back to process memory and the API flags this
                state.
              </Notice>
            </div>
          ) : null}
          {snap.watermark_lag_exceeded ? (
            <div className="mb-5">
              <Notice tone="amber" title="Feature watermark lag exceeds TTL">
                The newest feature event is {formatFixed(snap.watermark_lag_s ?? 0, 1)} s behind wall clock, above the
                configured {contract.max_age_s === null ? "TTL" : `${formatFixed(contract.max_age_s, 0)} s`} staleness TTL.
                Check the upstream feature stream.
              </Notice>
            </div>
          ) : null}
          <div className="metric-strip grid-cols-2 lg:grid-cols-4">
            <Stat bare label="Entities" value={formatNumber(snap.stats.entities, 0)} />
            <Stat bare label="Feature records" value={formatNumber(snap.stats.records, 0)} hint={`${snap.leakage_audit.records_checked} audit checks · ${snap.leakage_audit.violations} violations`} />
            <Stat bare label="Freshness limit" value={contract.max_age_s === null ? <span className="text-[16px]">None</span> : `${formatFixed(contract.max_age_s, 0)} s`} hint="Maximum allowed event age" />
            <Stat bare label="Online store" value={<span className="text-[16px]">{snap.stats.online_store ?? "memory"}</span>} hint="In-memory history · no durable store configured" />
          </div>
          <p className="mt-2 text-[11px] text-faint">
            Data watermark:{" "}
            {snap.watermark
              ? `${snap.watermark} · lag ${formatFixed(snap.watermark_lag_s ?? 0, 2)} s`
              : "no feature events yet"}
            {snap.watermark_lag_exceeded ? " · lag exceeds TTL" : ""}
          </p>

          {snap.registry && snap.freshness ? (
            <div className="mt-5 grid gap-5 xl:grid-cols-2">
              <Card title="Feature lifecycle registry" subtitle="Entity, owner, missing-value policy and lineage">
                <div className="metric-strip grid-cols-2 sm:grid-cols-3">
                  <Stat bare label="Entity" value={<span className="text-[15px]">{snap.registry.entity}</span>} />
                  <Stat bare label="Owner" value={<span className="text-[15px]">{snap.registry.owner ?? "Unassigned"}</span>} />
                  <Stat bare label="Missing values" value={<span className="text-[15px]">{snap.registry.missing_value_policy}</span>} />
                </div>
                <p className="mt-2 text-[11px] text-faint">
                  Contract {snap.registry.short_hash} · {snap.registry.features.length} feature definitions · dependencies{" "}
                  {Object.keys(snap.registry.dependencies).length > 0 ? Object.keys(snap.registry.dependencies).join(", ") : "none"}
                </p>
              </Card>
              <Card title="Freshness and coverage" subtitle="Computed from the latest event per entity">
                <div className="metric-strip grid-cols-2 sm:grid-cols-3">
                  <Stat bare label="Fresh entities" value={formatNumber(snap.freshness.fresh_entities, 0)} />
                  <Stat bare label="Stale entities" value={formatNumber(snap.freshness.stale_entities, 0)} />
                  <Stat bare label="Freshness lag" value={snap.freshness.freshness_lag_s === null ? "None" : `${formatFixed(snap.freshness.freshness_lag_s, 2)} s`} />
                </div>
                <p className="mt-2 text-[11px] text-faint">
                  {Object.entries(snap.freshness.feature_coverage).length > 0
                    ? Object.entries(snap.freshness.feature_coverage).map(([name, value]) => `${name}: ${formatFixed(value * 100, 1)}%`).join(" · ")
                    : "No entities yet; coverage appears after the first feature write."}
                </p>
              </Card>
            </div>
          ) : null}

          <div className="mt-5 grid gap-5 xl:grid-cols-2">
            <Card title="Point-in-time schema" subtitle="Schema and transforms bound to this contract version">
              <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Point-in-time schema table">
                <table className="w-full border-collapse">
                  <thead>
                    <tr>
                      <th className="th">Feature</th>
                      <th className="th">Schema type</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(contract.schema).map(([feature, kind]) => (
                      <tr key={feature}>
                        <td className="td mono text-strong">{feature}</td>
                        <td className="td mono text-muted">{kind}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-4">
                <div className="label">Transform spec</div>
                <JsonBlock value={contract.transform_spec} />
              </div>
              <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-faint">
                <StatusText tone={contract.max_age_s !== null ? "green" : "zinc"}>
                  {contract.max_age_s !== null ? `Freshness limit ${contract.max_age_s}s enforced` : "No freshness limit"}
                </StatusText>
                <span>Audit rule: <span className="mono">{snap.leakage_audit.invariant}</span></span>
              </div>
            </Card>

            <div className="space-y-5">
              <Card title="Ingest feature event" subtitle="Write to the webhook stream">
                <form className="space-y-3" onSubmit={writeFeature}>
                  {!canFeatures ? (
                    <Notice tone="amber">
                      Writing feature events requires the <span className="mono">features</span> scope.
                    </Notice>
                  ) : null}
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label className="label" htmlFor="feature-entity">Entity ID</label>
                      <input id="feature-entity" className="input mono" value={entityId} onChange={(e) => setEntityId(e.target.value)} placeholder="store-101" disabled={!canFeatures} />
                    </div>
                    <div>
                      <label className="label" htmlFor="feature-ts">Event time (epoch seconds)</label>
                      <input id="feature-ts" className="input mono" value={eventTs} onChange={(e) => setEventTs(e.target.value)} placeholder="e.g. 1735689600" disabled={!canFeatures} />
                    </div>
                  </div>
                  <div>
                    <label className="label" htmlFor="feature-json">Features JSON</label>
                    <textarea id="feature-json" className="input mono min-h-[84px]" value={featuresText} onChange={(e) => setFeaturesText(e.target.value)} spellCheck={false} disabled={!canFeatures} />
                  </div>
                  {writeAction.error ? <Notice tone="red">{writeAction.error}</Notice> : null}
                  {writeAction.message ? <Notice tone="green">{writeAction.message}</Notice> : null}
                  <button type="submit" className="btn-primary" disabled={writeAction.busy || !canFeatures}>
                    {writeAction.busy ? "Writing…" : "Write feature event"}
                  </button>
                </form>
              </Card>

              <Card title="Inspect an as-of read" subtitle="Verify what training or serving would see">
                <form className="space-y-3" onSubmit={runQuery}>
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div>
                      <label className="label" htmlFor="query-entity">Entity ID</label>
                      <input id="query-entity" className="input mono" value={queryEntity} onChange={(e) => setQueryEntity(e.target.value)} placeholder="store-101" />
                    </div>
                    <div>
                      <label className="label" htmlFor="query-asof">As-of time (epoch seconds)</label>
                      <input id="query-asof" className="input mono" value={queryAsOf} onChange={(e) => setQueryAsOf(e.target.value)} placeholder="epoch seconds" />
                    </div>
                    <div>
                      <label className="label" htmlFor="query-mode">Read path</label>
                      <select id="query-mode" className="input" value={queryMode} onChange={(e) => setQueryMode(e.target.value as "serving" | "as_of")}>
                        <option value="serving">Serving (online + TTL)</option>
                        <option value="as_of">Training (as-of join)</option>
                      </select>
                    </div>
                  </div>
                  {queryAction.error ? <Notice tone="red">{queryAction.error}</Notice> : null}
                  <button type="submit" className="btn-ghost" disabled={queryAction.busy}>
                    {queryAction.busy ? "Reading…" : "Run as-of read"}
                  </button>
                </form>
                {queryResult ? (
                  <div className="mt-4 space-y-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <StatusText tone={queryResult.status === "ok" ? "green" : queryResult.status === "stale" ? "amber" : "red"}>
                        {queryResult.status}
                      </StatusText>
                      {queryResult.degraded ? <StatusText tone="amber">degraded</StatusText> : null}
                      <span className="text-xs text-faint">event_ts {queryResult.event_ts === null ? "—" : formatTime(queryResult.event_ts)}</span>
                      <span className="text-xs text-faint">age {queryResult.age_s === null ? "—" : `${formatFixed(queryResult.age_s, 2)} s`}</span>
                    </div>
                    {queryResult.reason ? <Notice tone="amber">{queryResult.reason}</Notice> : null}
                    <JsonBlock
                      value={
                        queryResult.features ?? {
                          status: queryResult.status,
                          degraded: queryResult.degraded,
                          reason: queryResult.reason,
                        }
                      }
                    />
                  </div>
                ) : null}
              </Card>
            </div>
          </div>
          <p className="mt-4 text-xs text-faint">
            Contract versions are immutable. Use a new version to change the schema or transforms.
          </p>
        </>
      )}
    </div>
  );
}
