import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  createRecommendationExperience,
  errorMessage,
  evaluateRecommendations,
  previewRecommendation,
} from "../api";
import { useAction, useApi } from "../hooks";
import type {
  RecommendationBaselines,
  RecommendationBusinessMetrics,
  RecommendationConstraints,
  RecommendationEvaluationResult,
  RecommendationExperience,
  RecommendationFunnelStep,
  RecommendationObjective,
  RecommendationPreviewResult,
  RecommendationQuality,
  RecommendationQualityMetrics,
  RecommendationRerankConfig,
  RecommendationRerankPolicy,
  RecommendationRetrievalMetrics,
  RecommendationSourceContribution,
  RecommendationTemplate,
  RecommendationWorkflowStep,
  RecommendationsOverview,
} from "../types";
import type { TabProps } from "../App";
import {
  Card,
  CopyButton,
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

const DEFAULT_OBJECTIVE_WEIGHTS: Record<string, number> = {
  relevance: 0.4,
  conversion: 0.35,
  revenue: 0.25,
};

type MetricDefinition = {
  key: keyof RecommendationQualityMetrics;
  label: string;
  info: string;
};

const RANKING_METRICS: MetricDefinition[] = [
  { key: "recall_at_k", label: "Recall@K", info: "Share of relevant items found in the retrieved candidate set or slate." },
  { key: "precision_at_k", label: "Precision@K", info: "Share of retrieved candidates or slate items that are relevant." },
  { key: "hit_rate_at_k", label: "Hit rate@K", info: "Share of users with at least one relevant item in the slate." },
  { key: "ndcg_at_k", label: "NDCG@K", info: "Graded relevance quality of the ranked slate with position discounting." },
  { key: "mrr", label: "MRR", info: "Mean reciprocal rank of the first relevant item." },
  { key: "map", label: "MAP", info: "Mean average precision across users." },
];

const RECOMMENDATION_METRICS: MetricDefinition[] = [
  { key: "diversity", label: "Diversity", info: "Average pairwise dissimilarity inside recommended slates." },
  { key: "novelty", label: "Novelty", info: "How uncommon the recommended items are for the user or catalog." },
  { key: "serendipity", label: "Serendipity", info: "Relevant items that are unexpectedly far from the user's usual profile." },
  { key: "catalog_coverage", label: "Catalog coverage", info: "Share of catalog items that appear in at least one recommended slate." },
  { key: "user_coverage", label: "User coverage", info: "Share of users who receive at least one recommendation." },
  { key: "popularity_bias", label: "Popularity bias", info: "How strongly recommendations concentrate on popular items." },
  { key: "repetition", label: "Repetition", info: "Share of repeated items within a user's slate or across sessions." },
  { key: "long_tail_exposure", label: "Long-tail exposure", info: "Share of slate positions given to less popular catalog items." },
  { key: "freshness", label: "Freshness", info: "How recent the recommended items are, based on item metadata." },
];

const CALIBRATION_METRICS: MetricDefinition[] = [
  { key: "auc", label: "AUC", info: "Ranking quality of predicted click or conversion probabilities." },
  { key: "log_loss", label: "Log loss", info: "Probability calibration loss; lower is better." },
  { key: "brier", label: "Brier score", info: "Mean squared error of predicted probabilities; lower is better." },
  { key: "calibration_ece", label: "ECE", info: "Expected calibration error; lower is better." },
];

const BUSINESS_NOTE =
  "Observed outcomes are not incremental lift. Use causal OPE or a controlled experiment to measure incremental impact.";

function asFinite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function metricValue(
  key: keyof RecommendationQualityMetrics,
  metrics: RecommendationQualityMetrics,
  retrieval: RecommendationRetrievalMetrics,
): number | null {
  const fromMetrics = asFinite(metrics[key]);
  if (fromMetrics !== null) return fromMetrics;
  if (key === "recall_at_k" || key === "precision_at_k" || key === "hit_rate_at_k") {
    return asFinite(retrieval[key]);
  }
  return null;
}

function formatMetric(
  definition: MetricDefinition,
  metrics: RecommendationQualityMetrics,
  retrieval: RecommendationRetrievalMetrics,
): string {
  const value = metricValue(definition.key, metrics, retrieval);
  if (value === null) return "—";
  return formatFixed(value, 4);
}

function workflowTone(status: RecommendationWorkflowStep["status"]): "green" | "amber" | "zinc" {
  if (status === "complete") return "green";
  if (status === "action_required") return "amber";
  return "zinc";
}

function workflowLabel(status: RecommendationWorkflowStep["status"]): string {
  if (status === "complete") return "Done";
  if (status === "action_required") return "Action needed";
  return "Pending";
}

function buildFallbackWorkflow(
  overview: RecommendationsOverview,
  preview: RecommendationPreviewResult | null,
  evaluated: boolean,
): RecommendationWorkflowStep[] {
  const catalogReady = overview.catalog.items > 0;
  const experienceReady = overview.experiences.length > 0;
  return [
    {
      step: "catalog",
      title: "Prepare catalog and interaction data",
      status: catalogReady ? "complete" : "action_required",
      detail: catalogReady
        ? `${formatNumber(overview.catalog.items, 0)} catalog items across ${formatNumber(overview.catalog.categories, 0)} categories are ready.`
        : "Add catalog items with embeddings, categories, price and availability before previewing recommendations.",
    },
    {
      step: "experience",
      title: "Create a recommendation experience",
      status: experienceReady ? "complete" : "action_required",
      detail: experienceReady
        ? `${overview.experiences.length} experience${overview.experiences.length === 1 ? "" : "s"} configured.`
        : "Choose a template below and save an experience with its objective and constraints.",
    },
    {
      step: "preview",
      title: "Preview a ranked slate",
      status: preview ? "complete" : "pending",
      detail: preview
        ? `Preview returned ${preview.items.length} items in ${formatFixed(preview.latency_ms, 2)} ms.`
        : "Enter a user id to inspect candidate sources, hard constraints and explanations.",
    },
    {
      step: "evaluate",
      title: "Evaluate quality and outcomes",
      status: evaluated ? "complete" : "pending",
      detail: evaluated
        ? "Offline quality metrics and observed business outcomes are available below."
        : "Run the evaluation to compare against baselines and see assumptions and limitations.",
    },
  ];
}

function parseExcludeIds(raw: string): { ids: number[]; error: string | null } {
  const parts = raw
    .split(/[,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean);
  const ids: number[] = [];
  for (const part of parts) {
    if (!/^\d+$/.test(part)) return { ids: [], error: "Exclude item ids must be non-negative integers." };
    const value = Number(part);
    if (!Number.isSafeInteger(value)) return { ids: [], error: "Exclude item ids are out of range." };
    ids.push(value);
  }
  return { ids: Array.from(new Set(ids)), error: null };
}

function parseContextFeatures(raw: string): { value: Record<string, number> | undefined; error: string | null } {
  if (!raw.trim()) return { value: undefined, error: null };
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { value: undefined, error: "Context features must be valid JSON, for example {\"device\": 1, \"hour\": 20}." };
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return { value: undefined, error: "Context features must be a JSON object of numeric values." };
  }
  const out: Record<string, number> = {};
  for (const [key, val] of Object.entries(parsed as Record<string, unknown>)) {
    if (typeof val !== "number" || !Number.isFinite(val)) {
      return { value: undefined, error: `Context feature ${key} must be a finite number.` };
    }
    out[key] = val;
  }
  return { value: out, error: null };
}

function ActionError({
  title,
  message,
  onRetry,
}: {
  title: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <Notice tone="red" title={title}>
      <div className="flex flex-wrap items-center gap-3">
        <span>{message}</span>
        {onRetry ? (
          <button type="button" className="btn-ghost !px-2.5 !py-1 !text-xs" onClick={onRetry}>
            Retry
          </button>
        ) : null}
      </div>
    </Notice>
  );
}

function FunnelChart({ data }: { data: RecommendationFunnelStep[] }) {
  if (data.length === 0) {
    return (
      <EmptyState title="No candidate funnel yet">
        Run a preview to see eligible catalog items, retrieved candidates and the final slate.
      </EmptyState>
    );
  }
  return (
    <div
      className="h-52 w-full min-w-0"
      role="img"
      aria-label={`Candidate funnel: ${data.map((step) => `${step.stage} ${step.count}`).join(", ")}.`}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid stroke="var(--cs-chart-grid)" horizontal={false} />
          <XAxis type="number" allowDecimals={false} tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} />
          <YAxis
            type="category"
            dataKey="stage"
            width={146}
            tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: "rgb(var(--cs-text-muted))" }} />
          <Bar dataKey="count" name="Items" fill="var(--cs-chart-accent)" radius={[0, 2, 2, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function SourceChart({ data }: { data: RecommendationSourceContribution[] }) {
  if (data.length === 0) {
    return (
      <EmptyState title="No candidate-source data yet">
        Source contribution appears after a preview or ranking traffic with multi-source retrieval.
      </EmptyState>
    );
  }
  const rows = data.map((row) => ({ ...row, source: titleCase(row.source) }));
  return (
    <div className="min-w-0">
      <div
        className="h-52 w-full min-w-0"
        role="img"
        aria-label={`Candidate sources: ${rows.map((row) => `${row.source} ${row.candidates} candidates, ${row.selected} selected`).join("; ")}.`}
      >
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--cs-chart-grid)" horizontal={false} />
            <XAxis type="number" allowDecimals={false} tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} />
            <YAxis
              type="category"
              dataKey="source"
              width={122}
              tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }}
              tickLine={false}
              axisLine={false}
            />
            <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: "rgb(var(--cs-text-muted))" }} />
            <Bar dataKey="candidates" name="Candidates" fill="var(--cs-chart-muted)" radius={[0, 2, 2, 0]} isAnimationActive={false} />
            <Bar dataKey="selected" name="Selected" fill="var(--cs-chart-info)" radius={[0, 2, 2, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-4 text-[11px] text-faint">
        <span className="flex items-center gap-1.5">
          <span className="h-1.5 w-1.5 bg-line-strong" aria-hidden="true" />
          Candidates
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-1.5 w-1.5 bg-info" aria-hidden="true" />
          Selected
        </span>
      </div>
    </div>
  );
}

function WorkflowChecklist({ steps }: { steps: RecommendationWorkflowStep[] }) {
  if (steps.length === 0) {
    return <EmptyState title="No setup checklist available">Setup steps are not available for this workspace.</EmptyState>;
  }
  return (
    <ol className="divide-y divide-line">
      {steps.map((step, index) => (
        <li
          key={step.step}
          className="flex min-w-0 flex-col gap-2 py-3 first:pt-0 last:pb-0 sm:flex-row sm:items-start sm:justify-between sm:gap-6"
        >
          <div className="flex min-w-0 items-start gap-3">
            <span className="mono mt-0.5 w-5 shrink-0 text-[11px] text-faint">{String(index + 1).padStart(2, "0")}</span>
            <div className="min-w-0">
              <h3 className="text-[13px] font-medium text-strong">{step.title}</h3>
              <p className="mt-0.5 max-w-3xl text-[12px] leading-relaxed text-muted">{step.detail}</p>
            </div>
          </div>
          <div className="shrink-0 pl-8 sm:pl-0">
            <StatusText tone={workflowTone(step.status)}>{workflowLabel(step.status)}</StatusText>
          </div>
        </li>
      ))}
    </ol>
  );
}

function MetricGrid({
  definitions,
  metrics,
  retrieval,
}: {
  definitions: MetricDefinition[];
  metrics: RecommendationQualityMetrics;
  retrieval: RecommendationRetrievalMetrics;
}) {
  return (
    <dl className="metric-strip grid-cols-2 sm:grid-cols-3">
      {definitions.map((definition) => (
        <div key={definition.key} className="metric-cell !p-3">
          <dt className="truncate text-[11.5px] font-medium text-faint" title={definition.info}>
            <span className="cursor-help border-b border-dotted border-line-strong">{definition.label}</span>
          </dt>
          <dd className="num mono mt-1 text-[14px] text-body">
            {formatMetric(definition, metrics, retrieval)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function QualityComparison({ baselines, ndcg }: { baselines: RecommendationBaselines; ndcg: number | null }) {
  const rows = [
    { name: "Popularity", value: asFinite(baselines.popularity_ndcg_at_k) },
    { name: "Cosine", value: asFinite(baselines.cosine_ndcg_at_k) },
    { name: "This experience", value: ndcg },
  ].filter((row): row is { name: string; value: number } => row.value !== null);
  if (rows.length === 0) {
    return (
      <div className="border-l-2 border-line pl-3.5 text-xs leading-relaxed text-faint">
        No baseline comparison was returned. Re-run the evaluation after adding interactions or catalog embeddings.
      </div>
    );
  }
  return (
    <div className="min-w-0">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-medium text-body">NDCG@K against baselines</h4>
        <span className="text-[11px] text-faint">Higher is better · same evaluation users</span>
      </div>
      <div
        className="h-40 w-full min-w-0"
        role="img"
        aria-label={`NDCG@K comparison: ${rows.map((row) => `${row.name} ${formatFixed(row.value, 4)}`).join(", ")}.`}
      >
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
            <CartesianGrid stroke="var(--cs-chart-grid)" vertical={false} />
            <XAxis dataKey="name" tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} />
            <YAxis tick={{ fill: "var(--cs-chart-tick)", fontSize: 11 }} tickLine={false} axisLine={false} />
            <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: "rgb(var(--cs-text-muted))" }} formatter={(value) => formatFixed(Number(value), 4)} />
            <Bar dataKey="value" name="NDCG@K" radius={[2, 2, 0, 0]} isAnimationActive={false}>
              {rows.map((row) => (
                <Cell
                  key={row.name}
                  fill={row.name === "This experience" ? "var(--cs-chart-accent)" : "var(--cs-chart-muted)"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="metric-strip mt-3 grid-cols-3">
        {rows.map((row) => (
          <div key={row.name} className="metric-cell !p-2.5">
            <div className="truncate text-[11px] text-faint">{row.name}</div>
            <div className="num mono mt-0.5 text-[13px] text-body">{formatFixed(row.value, 4)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function BusinessOutcomes({ business }: { business: RecommendationBusinessMetrics | null }) {
  return (
    <div className="min-w-0 border-l-2 border-warning/60 pl-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-[13px] font-semibold text-strong">Observed business outcomes</h3>
          <p className="mt-0.5 text-[11.5px] text-faint">Logged from real usage events</p>
        </div>
        <StatusText tone="amber">Observed · not incremental</StatusText>
      </div>
      {!business ? (
        <div className="mt-4">
          <EmptyState title="No observed outcomes yet">
            Send impression, click, conversion or purchase events through <span className="mono">POST /v1/events</span>{" "}
            to see observed business results next to offline quality metrics.
          </EmptyState>
        </div>
      ) : (
        <>
          <dl className="metric-strip mt-4 grid-cols-2 sm:grid-cols-3">
            <div className="metric-cell !p-3">
              <dt className="text-[11.5px] font-medium text-faint">Impressions</dt>
              <dd className="num mono mt-1 text-[14px] text-strong">{formatNumber(business.impressions, 0)}</dd>
            </div>
            <div className="metric-cell !p-3">
              <dt className="text-[11.5px] font-medium text-faint">Clicks</dt>
              <dd className="num mono mt-1 text-[14px] text-strong">{formatNumber(business.clicks, 0)}</dd>
            </div>
            <div className="metric-cell !p-3">
              <dt className="text-[11.5px] font-medium text-faint">Conversions</dt>
              <dd className="num mono mt-1 text-[14px] text-strong">{formatNumber(business.conversions, 0)}</dd>
            </div>
            <div className="metric-cell !p-3">
              <dt className="text-[11.5px] font-medium text-faint">Recorded revenue</dt>
              <dd className="num mono mt-1 text-[14px] text-strong">{formatFixed(business.revenue, 2)}</dd>
            </div>
            <div className="metric-cell !p-3">
              <dt className="text-[11.5px] font-medium text-faint">CTR</dt>
              <dd className="num mono mt-1 text-[14px] text-strong">{formatPct(business.ctr, 2)}</dd>
            </div>
            <div className="metric-cell !p-3">
              <dt className="text-[11.5px] font-medium text-faint">Conversion rate</dt>
              <dd className="num mono mt-1 text-[14px] text-strong">{formatPct(business.conversion_rate, 2)}</dd>
            </div>
          </dl>
          <div className="mt-4">
            <Notice tone="amber" title="Predicted quality is not incremental business impact">
              {business.note || BUSINESS_NOTE}
            </Notice>
          </div>
        </>
      )}
    </div>
  );
}

type TemplateDefaults = {
  constraints: RecommendationConstraints;
  rerank: RecommendationRerankConfig;
  weights: Record<string, number>;
  primary: string;
};

function templateObjective(template: RecommendationTemplate | null): RecommendationObjective {
  const raw = (template?.objective ?? {}) as Record<string, unknown>;
  const nested = raw.weights;
  const source = nested && typeof nested === "object" ? (nested as Record<string, unknown>) : raw;
  const weights: Record<string, number> = {};
  for (const [key, value] of Object.entries(source)) {
    if (key !== "primary" && typeof value === "number" && Number.isFinite(value)) weights[key] = value;
  }
  const primary = typeof raw.primary === "string" && raw.primary ? raw.primary : "conversion";
  return { primary, weights };
}

function templateDefaults(template: RecommendationTemplate | null): TemplateDefaults {
  const raw = (template?.default_constraints ?? template?.hard_constraints ?? {}) as Record<string, unknown>;
  const constraints: RecommendationConstraints = {};
  const categories = raw.exclude_categories ?? raw.blocked_categories;
  if (Array.isArray(categories)) {
    const values = categories.filter((item): item is string => typeof item === "string");
    if (values.length > 0) constraints.exclude_categories = values;
  }
  if (typeof raw.min_price === "number" && Number.isFinite(raw.min_price)) constraints.min_price = raw.min_price;
  if (typeof raw.max_price === "number" && Number.isFinite(raw.max_price)) constraints.max_price = raw.max_price;
  if (typeof raw.sponsored_cap === "number" && Number.isFinite(raw.sponsored_cap)) {
    constraints.sponsored_cap = raw.sponsored_cap;
  } else if (typeof raw.max_sponsored === "number" && raw.max_sponsored > 0 && (template?.k ?? 0) > 0) {
    constraints.sponsored_cap = Math.min(1, raw.max_sponsored / (template?.k ?? 1));
  }
  if (typeof raw.max_per_category === "number" && Number.isFinite(raw.max_per_category)) constraints.max_per_category = raw.max_per_category;
  const rerank: RecommendationRerankConfig = {};
  const rawRerank = (template?.rerank ?? {}) as Record<string, unknown>;
  const diversity = rawRerank.diversity_weight ?? rawRerank.diversity_lambda;
  if (typeof diversity === "number" && Number.isFinite(diversity)) rerank.diversity_weight = diversity;
  if (typeof rawRerank.novelty_weight === "number" && Number.isFinite(rawRerank.novelty_weight)) rerank.novelty_weight = rawRerank.novelty_weight;
  if (typeof rawRerank.freshness_weight === "number" && Number.isFinite(rawRerank.freshness_weight)) {
    rerank.freshness_weight = rawRerank.freshness_weight;
  }
  if (
    rawRerank.repetition_policy === "suppress_recent" ||
    rawRerank.repetition_policy === "suppress_consumed" ||
    rawRerank.repetition_policy === "decay" ||
    rawRerank.repetition_policy === "allow"
  ) {
    rerank.repetition_policy = rawRerank.repetition_policy;
  }
  if (typeof rawRerank.repetition_penalty === "number" && Number.isFinite(rawRerank.repetition_penalty)) {
    rerank.repetition_penalty = rawRerank.repetition_penalty;
  }
  if (typeof rawRerank.repetition_decay_half_life_s === "number" && Number.isFinite(rawRerank.repetition_decay_half_life_s)) {
    rerank.repetition_decay_half_life_s = rawRerank.repetition_decay_half_life_s;
  }
  const objective = templateObjective(template);
  return {
    constraints,
    rerank,
    weights: Object.keys(objective.weights).length > 0 ? objective.weights : { ...DEFAULT_OBJECTIVE_WEIGHTS },
    primary: objective.primary,
  };
}

export function RecommendationsTab({ conn, onDisconnect, canAdmin, canOpe }: TabProps) {
  const overviewApi = useApi<RecommendationsOverview>(conn, "/v1/recommendations/overview");
  const { data: overview, loading, error, status, refresh } = overviewApi;
  const createAction = useAction();
  const previewAction = useAction();
  const evaluateAction = useAction();

  const [selectedExperienceId, setSelectedExperienceId] = useState("");
  const [createError, setCreateError] = useState<string | null>(null);
  const [templateId, setTemplateId] = useState("");
  const [experienceName, setExperienceName] = useState("");
  const [nameTouched, setNameTouched] = useState(false);
  const [kValue, setKValue] = useState("10");
  const [primaryObjective, setPrimaryObjective] = useState("conversion");
  const [objectiveWeights, setObjectiveWeights] = useState<Record<string, number>>({ ...DEFAULT_OBJECTIVE_WEIGHTS });
  const [excludeCategories, setExcludeCategories] = useState("");
  const [minPrice, setMinPrice] = useState("");
  const [maxPrice, setMaxPrice] = useState("");
  const [sponsoredCap, setSponsoredCap] = useState("");
  const [maxPerCategory, setMaxPerCategory] = useState("");
  const [diversityWeight, setDiversityWeight] = useState("");
  const [noveltyWeight, setNoveltyWeight] = useState("");
  const [freshnessWeight, setFreshnessWeight] = useState("");
  const [repetitionPolicy, setRepetitionPolicy] = useState<RecommendationRerankPolicy>("suppress_recent");
  const [repetitionPenalty, setRepetitionPenalty] = useState("");
  const [repetitionHalfLifeDays, setRepetitionHalfLifeDays] = useState("");

  const [previewUserId, setPreviewUserId] = useState("");
  const [previewSessionId, setPreviewSessionId] = useState("");
  const [previewContext, setPreviewContext] = useState("");
  const [previewK, setPreviewK] = useState("");
  const [previewExclude, setPreviewExclude] = useState("");
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewResult, setPreviewResult] = useState<RecommendationPreviewResult | null>(null);

  const [evaluation, setEvaluation] = useState<RecommendationEvaluationResult | null>(null);
  const [evaluationError, setEvaluationError] = useState<string | null>(null);

  useEffect(() => {
    if (!overview) return;
    const ids = overview.experiences.map((item) => item.experience_id);
    if (selectedExperienceId && ids.includes(selectedExperienceId)) return;
    setSelectedExperienceId(overview.active_experience?.experience_id ?? ids[0] ?? "");
  }, [overview, selectedExperienceId]);

  useEffect(() => {
    if (!overview || overview.templates.length === 0) return;
    if (templateId && overview.templates.some((item) => item.template_id === templateId)) return;
    setTemplateId(overview.templates[0].template_id);
  }, [overview, templateId]);

  const templates = overview?.templates ?? [];
  const experiences = overview?.experiences ?? [];
  const selectedTemplate = useMemo(
    () => templates.find((item) => item.template_id === templateId) ?? null,
    [templates, templateId],
  );

  useEffect(() => {
    const defaults = templateDefaults(selectedTemplate);
    setPrimaryObjective(defaults.primary);
    setObjectiveWeights(defaults.weights);
    setExcludeCategories(defaults.constraints.exclude_categories?.join(", ") ?? "");
    setMinPrice(defaults.constraints.min_price !== undefined ? String(defaults.constraints.min_price) : "");
    setMaxPrice(defaults.constraints.max_price !== undefined ? String(defaults.constraints.max_price) : "");
    setSponsoredCap(defaults.constraints.sponsored_cap !== undefined ? String(defaults.constraints.sponsored_cap) : "");
    setMaxPerCategory(defaults.constraints.max_per_category !== undefined ? String(defaults.constraints.max_per_category) : "");
    setDiversityWeight(defaults.rerank.diversity_weight !== undefined ? String(defaults.rerank.diversity_weight) : "");
    setNoveltyWeight(defaults.rerank.novelty_weight !== undefined ? String(defaults.rerank.novelty_weight) : "");
    setFreshnessWeight(defaults.rerank.freshness_weight !== undefined ? String(defaults.rerank.freshness_weight) : "");
    setRepetitionPolicy(defaults.rerank.repetition_policy ?? "suppress_recent");
    setRepetitionPenalty(defaults.rerank.repetition_penalty !== undefined ? String(defaults.rerank.repetition_penalty) : "");
    setRepetitionHalfLifeDays(
      defaults.rerank.repetition_decay_half_life_s !== undefined
        ? String(Number((defaults.rerank.repetition_decay_half_life_s / 86400).toFixed(2)))
        : "",
    );
  }, [selectedTemplate]);

  if (loading && !overview) {
    return (
      <div>
        <PageHeader
          title="Recommendations"
          description="Create an experience from a template, preview ranked slates with explanations and evaluate quality separately from observed outcomes."
        />
        <LoadingBlock label="Loading recommendation experiences…" />
      </div>
    );
  }
  if (error && !overview) {
    return (
      <div>
        <PageHeader
          title="Recommendations"
          description="Create an experience from a template, preview ranked slates with explanations and evaluate quality separately from observed outcomes."
        />
        <ErrorBlock message={error} status={status} onRetry={refresh} onDisconnect={onDisconnect} />
      </div>
    );
  }
  if (!overview) return null;

  const catalogReady = overview.catalog.items > 0;
  const selectedExperience = experiences.find((item) => item.experience_id === selectedExperienceId) ?? null;
  const quality: RecommendationQuality = evaluation?.quality ?? overview.quality;
  const business: RecommendationBusinessMetrics | null = evaluation?.business ?? overview.quality.business ?? null;
  const evaluated = Boolean(evaluation || overview.quality.evaluated);
  const metrics = quality.metrics ?? {};
  const retrievalMetrics = quality.retrieval ?? {};
  const baselines = quality.baselines ?? {};
  const workflowSteps =
    overview.workflow.length > 0
      ? overview.workflow
      : buildFallbackWorkflow(overview, previewResult, evaluated);
  const funnelData = previewResult?.funnel ?? overview.funnel;
  const sourceData = previewResult?.source_contributions ?? overview.candidate_sources;
  const ndcg = metricValue("ndcg_at_k", metrics, retrievalMetrics);
  const doneWorkflow = workflowSteps.filter((step) => step.status === "complete").length;

  function chooseTemplate(nextId: string) {
    setTemplateId(nextId);
    if (!nameTouched) {
      const next = templates.find((item) => item.template_id === nextId);
      setExperienceName(next ? `${next.name} experience` : "");
    }
  }

  function chooseExperience(nextId: string) {
    setSelectedExperienceId(nextId);
    setPreviewResult(null);
    setEvaluation(null);
    setPreviewError(null);
    setEvaluationError(null);
  }

  async function submitExperience(event: FormEvent) {
    event.preventDefault();
    setCreateError(null);
    createAction.clear();
    if (!selectedTemplate) {
      setCreateError("Select a template first.");
      return;
    }
    if (!experienceName.trim()) {
      setCreateError("Enter an experience name.");
      return;
    }
    const k = Number(kValue);
    if (!Number.isInteger(k) || k < 1 || k > 100) {
      setCreateError("Slate size K must be a whole number between 1 and 100.");
      return;
    }
    if (!primaryObjective.trim()) {
      setCreateError("Choose a primary objective.");
      return;
    }
    const cleanedWeights: Record<string, number> = {};
    for (const [key, value] of Object.entries(objectiveWeights)) {
      if (!Number.isFinite(value) || value < 0) {
        setCreateError(`Objective weight for ${key} must be a non-negative number.`);
        return;
      }
      cleanedWeights[key] = value;
    }
    if (!Object.values(cleanedWeights).some((value) => value > 0)) {
      setCreateError("At least one objective weight must be greater than zero.");
      return;
    }
    const constraints: RecommendationConstraints = {};
    const categories = excludeCategories
      .split(",")
      .map((value) => value.trim())
      .filter(Boolean);
    if (categories.length > 0) constraints.exclude_categories = categories;
    const optionalNumber = (raw: string, label: string, min = 0): number | null => {
      if (!raw.trim()) return null;
      const value = Number(raw);
      if (!Number.isFinite(value) || value < min) {
        throw new Error(`${label} must be a finite number greater than or equal to ${min}.`);
      }
      return value;
    };
    try {
      if (minPrice.trim()) constraints.min_price = optionalNumber(minPrice, "Minimum price", 0) ?? undefined;
      if (maxPrice.trim()) constraints.max_price = optionalNumber(maxPrice, "Maximum price", 0) ?? undefined;
      if (constraints.min_price !== undefined && constraints.max_price !== undefined && constraints.min_price > constraints.max_price) {
        throw new Error("Minimum price cannot be greater than maximum price.");
      }
      if (sponsoredCap.trim()) {
        const cap = optionalNumber(sponsoredCap, "Sponsored cap", 0);
        if (cap === null || cap > 1) throw new Error("Sponsored cap must be between 0 and 1 (share of the slate).");
        constraints.sponsored_cap = cap;
      }
      if (maxPerCategory.trim()) {
        const maxCategory = optionalNumber(maxPerCategory, "Maximum per category", 1);
        if (maxCategory === null || !Number.isInteger(maxCategory)) {
          throw new Error("Maximum per category must be a whole number of at least 1.");
        }
        constraints.max_per_category = maxCategory;
      }
    } catch (err) {
      setCreateError(errorMessage(err));
      return;
    }
    const rerank: RecommendationRerankConfig = { repetition_policy: repetitionPolicy };
    try {
      if (diversityWeight.trim()) {
        const value = optionalNumber(diversityWeight, "Diversity weight", 0);
        if (value === null || value > 1) throw new Error("Diversity weight must be between 0 and 1.");
        rerank.diversity_weight = value;
      }
      if (noveltyWeight.trim()) {
        const value = optionalNumber(noveltyWeight, "Novelty weight", 0);
        if (value === null || value > 1) throw new Error("Novelty weight must be between 0 and 1.");
        rerank.novelty_weight = value;
      }
      if (freshnessWeight.trim()) {
        const value = optionalNumber(freshnessWeight, "Freshness weight", 0);
        if (value === null || value > 1) throw new Error("Freshness weight must be between 0 and 1.");
        rerank.freshness_weight = value;
      }
      if (repetitionPolicy === "decay" && repetitionPenalty.trim()) {
        const value = optionalNumber(repetitionPenalty, "Repetition penalty", 0);
        if (value === null || value > 1) throw new Error("Repetition penalty must be between 0 and 1.");
        rerank.repetition_penalty = value;
      }
      if (repetitionPolicy === "decay" && repetitionHalfLifeDays.trim()) {
        const days = optionalNumber(repetitionHalfLifeDays, "Decay half-life", 0);
        if (days === null || days <= 0) throw new Error("Decay half-life must be greater than 0 days.");
        rerank.repetition_decay_half_life_s = days * 86400;
      }
    } catch (err) {
      setCreateError(errorMessage(err));
      return;
    }
    const result = await createAction.run(
      () =>
        createRecommendationExperience(conn, {
          name: experienceName.trim(),
          template_id: selectedTemplate.template_id,
          k,
          objective: { primary: primaryObjective.trim(), weights: cleanedWeights },
          constraints: Object.keys(constraints).length > 0 ? constraints : undefined,
          rerank: Object.keys(rerank).length > 0 ? rerank : undefined,
        }),
      "Recommendation experience created.",
    );
    if (result) {
      const experience: RecommendationExperience | undefined = result.experience;
      if (experience?.experience_id) {
        setSelectedExperienceId(experience.experience_id);
        setPreviewResult(null);
        setEvaluation(null);
      }
      refresh();
    }
  }

  async function submitPreview(event: FormEvent) {
    event.preventDefault();
    setPreviewError(null);
    previewAction.clear();
    if (!catalogReady) {
      setPreviewError("Add catalog items before previewing recommendations.");
      return;
    }
    if (!previewUserId.trim()) {
      setPreviewError("Enter a user id to preview a personalized slate.");
      return;
    }
    const context = parseContextFeatures(previewContext);
    if (context.error) {
      setPreviewError(context.error);
      return;
    }
    const excluded = parseExcludeIds(previewExclude);
    if (excluded.error) {
      setPreviewError(excluded.error);
      return;
    }
    let k: number | undefined;
    if (previewK.trim()) {
      const parsedK = Number(previewK);
      if (!Number.isInteger(parsedK) || parsedK < 1 || parsedK > 100) {
        setPreviewError("Preview K must be a whole number between 1 and 100.");
        return;
      }
      k = parsedK;
    }
    const result = await previewAction.run(() =>
      previewRecommendation(conn, {
        experience_id: selectedExperienceId || undefined,
        user_id: previewUserId.trim(),
        session_id: previewSessionId.trim() || undefined,
        context_features: context.value,
        k,
        exclude_item_ids: excluded.ids.length > 0 ? excluded.ids : undefined,
      }),
    );
    if (result) setPreviewResult(result);
  }

  async function runEvaluation() {
    setEvaluationError(null);
    evaluateAction.clear();
    if (!canOpe) {
      setEvaluationError("Running an evaluation requires the ope scope; this key cannot run it.");
      return;
    }
    if (!catalogReady) {
      setEvaluationError("Add catalog items before running an evaluation.");
      return;
    }
    const result = await evaluateAction.run(() =>
      evaluateRecommendations(conn, {
        experience_id: selectedExperienceId || undefined,
        k: 10,
        max_users: 200,
      }),
    );
    if (result) {
      setEvaluation(result);
      refresh();
    }
  }

  return (
    <div>
      <PageHeader
        title="Recommendations"
        description="Create an experience from a template, preview ranked slates with explanations and evaluate quality separately from observed outcomes."
        actions={
          <>
            <span className={`num text-[11.5px] ${catalogReady ? "text-faint" : "text-warning"}`}>
              {formatNumber(overview.catalog.items, 0)} catalog items
            </span>
            <span className="num text-[11.5px] text-faint">Model {overview.model.version || "—"}</span>
            <button type="button" className="btn-ghost" onClick={refresh} disabled={loading}>
              {loading ? "Refreshing…" : "Refresh"}
            </button>
          </>
        }
      />

      {error && overview ? (
        <div className="mb-5">
          <ActionError
            title="Could not refresh recommendations"
            message={error}
            onRetry={refresh}
          />
        </div>
      ) : null}

      {!catalogReady ? (
        <div className="mb-5">
          <Notice tone="amber" title="Catalog is empty">
            Add catalog items with embeddings and metadata in <span className="font-medium text-warning">Features &amp; Streams</span>{" "}
            (or <span className="mono">POST /v1/catalog/items</span>) before previewing or evaluating. You can prepare templates and
            experiences now.
          </Notice>
        </div>
      ) : null}

      <Card
        title="Launch checklist"
        subtitle="Steps from catalog coverage to guarded rollout"
        action={
          <span
            className={`num text-[11.5px] font-medium ${
              doneWorkflow === workflowSteps.length && workflowSteps.length > 0 ? "text-success" : "text-faint"
            }`}
          >
            {doneWorkflow}/{workflowSteps.length} complete
          </span>
        }
      >
        <WorkflowChecklist steps={workflowSteps} />
      </Card>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1.05fr_1fr]">
        <div className="min-w-0 space-y-5">
          <Card
            title="Recommendation experiences"
            subtitle="Reusable configurations for ranking, constraints and objectives"
            action={<span className="num text-[11.5px] text-faint">{experiences.length} configured</span>}
          >
            {experiences.length === 0 ? (
              <EmptyState title="No recommendation experience yet">
                Choose a template in the form beside this card and create your first experience. Creating an experience
                needs admin scope; read-only keys can still preview and evaluate.
              </EmptyState>
            ) : (
              <div className="divide-y divide-line border-y border-line">
                {experiences.map((experience) => {
                  const active = experience.experience_id === selectedExperienceId;
                  const template = templates.find((item) => item.template_id === experience.template_id);
                  const configK = typeof experience.config?.k === "number" ? experience.config.k : null;
                  const configuredRerank = (experience.config?.rerank ?? {}) as Record<string, unknown>;
                  const configuredPolicy =
                    typeof configuredRerank.repetition_policy === "string"
                      ? configuredRerank.repetition_policy
                      : "suppress_recent";
                  const configuredDiversity =
                    typeof configuredRerank.diversity_lambda === "number"
                      ? configuredRerank.diversity_lambda
                      : null;
                  const configuredFreshness =
                    typeof configuredRerank.freshness_weight === "number"
                      ? configuredRerank.freshness_weight
                      : null;
                  const configuredRepetitionDetail =
                    configuredPolicy === "decay"
                      ? [
                          typeof configuredRerank.repetition_penalty === "number"
                            ? `penalty ${configuredRerank.repetition_penalty}`
                            : null,
                          typeof configuredRerank.repetition_decay_half_life_s === "number"
                            ? `half-life ${configuredRerank.repetition_decay_half_life_s / 86400}d`
                            : null,
                        ].filter((part): part is string => part !== null)
                      : [];
                  return (
                    <button
                      key={experience.experience_id}
                      type="button"
                      onClick={() => chooseExperience(experience.experience_id)}
                      className={`w-full min-w-0 border-l-2 px-3 py-3 text-left ${
                        active ? "border-accent bg-elevated/60" : "border-transparent hover:bg-elevated/40"
                      }`}
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="truncate text-sm font-medium text-strong">{experience.name}</span>
                            <StatusText tone={active ? "green" : experience.status === "active" ? "blue" : "zinc"}>
                              {active ? "Selected" : titleCase(experience.status)}
                            </StatusText>
                          </div>
                          <div className="mt-1 text-xs text-faint">
                            {template?.name ?? titleCase(experience.template_id)} · v{experience.version}
                            {configK !== null ? ` · K=${configK}` : ""}
                            {configuredDiversity !== null ? ` · diversity ${configuredDiversity}` : ""}
                            {configuredFreshness !== null ? ` · freshness ${configuredFreshness}` : ""}
                            {` · repetition ${configuredPolicy}${
                              configuredRepetitionDetail.length > 0
                                ? ` (${configuredRepetitionDetail.join(", ")})`
                                : ""
                            }`}
                          </div>
                        </div>
                        <span className="mono shrink-0 text-[11px] text-faint">{experience.experience_id}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
            <div className="mt-4 border-t border-line pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-faint">
                <span>
                  {formatNumber(overview.catalog.categories, 0)} categories ·{" "}
                  {formatNumber(overview.catalog.cold_start_candidates, 0)} cold-start candidates
                </span>
                {overview.personalization_modes.length > 0 ? (
                  <span>{overview.personalization_modes.slice(0, 5).map((mode) => titleCase(mode)).join(" · ")}</span>
                ) : null}
              </div>
            </div>
          </Card>

          <Card title="Serving provenance" subtitle="Model and policy used for recommendation previews">
            <dl className="metric-strip grid-cols-2">
              <div className="metric-cell !p-3">
                <dt className="text-[11.5px] font-medium text-faint">Model version</dt>
                <dd className="mono mt-1 truncate text-[12px] text-body">{overview.model.version || "—"}</dd>
              </div>
              <div className="metric-cell !p-3">
                <dt className="text-[11.5px] font-medium text-faint">Policy</dt>
                <dd className="mono mt-1 truncate text-[12px] text-body">
                  {overview.model.policy_name ?? "—"}
                  {overview.model.policy_version_id ? ` · ${overview.model.policy_version_id}` : ""}
                </dd>
              </div>
              <div className="metric-cell col-span-2 !p-3">
                <dt className="text-[11.5px] font-medium text-faint">Serving artifact digest</dt>
                <dd className="mt-1 flex flex-wrap items-center gap-2">
                  <span className="mono min-w-0 break-all text-[12px] text-body">
                    {overview.model.serving_artifact_digest ?? "Built-in artifact (no custom digest)"}
                  </span>
                  {overview.model.serving_artifact_digest ? (
                    <CopyButton text={overview.model.serving_artifact_digest} label="Copy digest" />
                  ) : null}
                </dd>
              </div>
            </dl>
          </Card>
        </div>

        <Card
          title="Create an experience"
          subtitle={
            canAdmin
              ? "Start from a template. Advanced controls are optional."
              : "Read-only key: experience creation requires admin scope"
          }
        >
          {templates.length === 0 ? (
            <EmptyState title="No templates available">Recommendation templates could not be loaded.</EmptyState>
          ) : (
            <form className="space-y-4" onSubmit={submitExperience}>
              {createAction.error || createError ? (
                <ActionError
                  title="Could not create experience"
                  message={createAction.error ?? createError ?? ""}
                />
              ) : null}
              {createAction.message ? <Notice tone="green">{createAction.message}</Notice> : null}
              <div>
                <label className="label" htmlFor="rec-template">
                  Template
                </label>
                <select
                  id="rec-template"
                  className="input"
                  value={templateId}
                  onChange={(event) => chooseTemplate(event.target.value)}
                  disabled={!canAdmin || createAction.busy}
                >
                  {templates.map((template) => (
                    <option key={template.template_id} value={template.template_id}>
                      {template.name}
                    </option>
                  ))}
                </select>
                <details className="mt-2.5 border-y border-line py-2.5">
                  <summary className="cursor-pointer text-xs font-medium text-muted">
                    Browse all {templates.length} templates
                  </summary>
                  <div className="mt-2 max-h-64 divide-y divide-line overflow-y-auto border-t border-line">
                    {templates.map((template) => {
                      const selected = template.template_id === templateId;
                      return (
                        <button
                          key={template.template_id}
                          type="button"
                          onClick={() => chooseTemplate(template.template_id)}
                          disabled={!canAdmin || createAction.busy}
                          className={`min-w-0 border-l-2 px-2.5 py-2.5 text-left ${
                            selected ? "border-accent bg-elevated/60" : "border-transparent hover:bg-elevated/40"
                          } disabled:cursor-not-allowed disabled:opacity-50`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate text-xs font-medium text-body">{template.name}</span>
                            {selected ? <span className="text-[10.5px] font-medium text-success">Selected</span> : null}
                          </div>
                          <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-faint">{template.description}</p>
                          <span className="mt-1.5 inline-block text-[11px] text-faint">
                            {titleCase(templateObjective(template).primary)} objective
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </details>
                {selectedTemplate ? (
                  <div className="mt-2.5 border-l-2 border-line pl-3">
                    <p className="text-[11.5px] leading-relaxed text-muted">{selectedTemplate.description}</p>
                    <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-faint">
                      <span>Primary: {titleCase(templateObjective(selectedTemplate).primary)}</span>
                      {Object.entries(templateObjective(selectedTemplate).weights).map(([key, value]) => (
                        <span key={key}>
                          {titleCase(key)} {formatFixed(Number(value), 2)}
                        </span>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>

              <div className="grid gap-3 sm:grid-cols-[1.5fr_0.7fr]">
                <div className="min-w-0">
                  <label className="label" htmlFor="rec-name">
                    Experience name
                  </label>
                  <input
                    id="rec-name"
                    className="input"
                    placeholder="Homepage personalization"
                    value={experienceName}
                    onChange={(event) => {
                      setNameTouched(true);
                      setExperienceName(event.target.value);
                    }}
                    disabled={!canAdmin || createAction.busy}
                  />
                </div>
                <div className="min-w-0">
                  <label className="label" htmlFor="rec-k">
                    Slate size K
                  </label>
                  <input
                    id="rec-k"
                    type="number"
                    min={1}
                    max={100}
                    className="input"
                    value={kValue}
                    onChange={(event) => setKValue(event.target.value)}
                    disabled={!canAdmin || createAction.busy}
                  />
                </div>
              </div>

              <div>
                <label className="label" htmlFor="rec-primary">
                  Primary objective
                </label>
                <select
                  id="rec-primary"
                  className="input"
                  value={primaryObjective}
                  onChange={(event) => setPrimaryObjective(event.target.value)}
                  disabled={!canAdmin || createAction.busy}
                >
                  {Array.from(
                    new Set([
                      primaryObjective,
                      "conversion",
                      "revenue",
                      "engagement",
                      "retention",
                      "relevance",
                      "satisfaction",
                    ]),
                  ).map((objective) => (
                    <option key={objective} value={objective}>
                      {titleCase(objective)}
                    </option>
                  ))}
                </select>
                <p className="mt-1.5 text-[11px] leading-relaxed text-faint">
                  Weights balance predicted objectives. Causal evaluation and controlled experiments establish incremental
                  impact; predicted scores are not business lift.
                </p>
              </div>

              <div>
                <div className="label">Objective weights</div>
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                  {Object.entries(objectiveWeights).map(([key, value]) => (
                    <div key={key} className="min-w-0">
                      <label className="mb-1 block truncate text-[11px] text-faint" htmlFor={`rec-weight-${key}`}>
                        {titleCase(key)}
                      </label>
                      <input
                        id={`rec-weight-${key}`}
                        type="number"
                        step="any"
                        min={0}
                        className="input !py-1.5"
                        value={Number.isFinite(value) ? value : ""}
                        onChange={(event) =>
                          setObjectiveWeights((current) => ({
                            ...current,
                            [key]: event.target.value === "" ? 0 : Number(event.target.value),
                          }))
                        }
                        disabled={!canAdmin || createAction.busy}
                      />
                    </div>
                  ))}
                </div>
              </div>

              <details className="border-y border-line py-3">
                <summary className="cursor-pointer text-xs font-medium text-body">
                  Advanced constraints and re-ranking
                </summary>
                <p className="mt-2 text-[11px] leading-relaxed text-faint">
                  Hard constraints always filter candidates before scoring. Soft re-ranking controls diversity,
                  novelty, freshness and repetition. Repetition policies: suppress_recent (default legacy window),
                  suppress_consumed (hide all positively consumed items), decay (soft recency penalty) and allow.
                </p>
                <div className="mt-3 grid gap-3 sm:grid-cols-2">
                  <div className="min-w-0 sm:col-span-2">
                    <label className="label" htmlFor="rec-exclude-categories">
                      Exclude categories (comma-separated)
                    </label>
                    <input
                      id="rec-exclude-categories"
                      className="input"
                      placeholder="tobacco, restricted"
                      value={excludeCategories}
                      onChange={(event) => setExcludeCategories(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-min-price">
                      Minimum price
                    </label>
                    <input
                      id="rec-min-price"
                      type="number"
                      min={0}
                      step="0.01"
                      className="input"
                      placeholder="0"
                      value={minPrice}
                      onChange={(event) => setMinPrice(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-max-price">
                      Maximum price
                    </label>
                    <input
                      id="rec-max-price"
                      type="number"
                      min={0}
                      step="0.01"
                      className="input"
                      placeholder="No limit"
                      value={maxPrice}
                      onChange={(event) => setMaxPrice(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-sponsored-cap">
                      Sponsored cap (0–1 share)
                    </label>
                    <input
                      id="rec-sponsored-cap"
                      type="number"
                      min={0}
                      max={1}
                      step="0.05"
                      className="input"
                      placeholder="0.25"
                      value={sponsoredCap}
                      onChange={(event) => setSponsoredCap(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-max-category">
                      Max items per category
                    </label>
                    <input
                      id="rec-max-category"
                      type="number"
                      min={1}
                      step="1"
                      className="input"
                      placeholder="No limit"
                      value={maxPerCategory}
                      onChange={(event) => setMaxPerCategory(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-diversity">
                      Diversity weight (0–1)
                    </label>
                    <input
                      id="rec-diversity"
                      type="number"
                      min={0}
                      max={1}
                      step="0.05"
                      className="input"
                      placeholder="0.15"
                      value={diversityWeight}
                      onChange={(event) => setDiversityWeight(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-novelty">
                      Novelty weight (0–1)
                    </label>
                    <input
                      id="rec-novelty"
                      type="number"
                      min={0}
                      max={1}
                      step="0.05"
                      className="input"
                      placeholder="0.05"
                      value={noveltyWeight}
                      onChange={(event) => setNoveltyWeight(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-freshness">
                      Freshness weight (0–1)
                    </label>
                    <input
                      id="rec-freshness"
                      type="number"
                      min={0}
                      max={1}
                      step="0.05"
                      className="input"
                      placeholder="0.05"
                      value={freshnessWeight}
                      onChange={(event) => setFreshnessWeight(event.target.value)}
                      disabled={!canAdmin || createAction.busy}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-repetition-policy">
                      Repetition policy
                    </label>
                    <select
                      id="rec-repetition-policy"
                      className="input"
                      value={repetitionPolicy}
                      onChange={(event) => setRepetitionPolicy(event.target.value as RecommendationRerankPolicy)}
                      disabled={!canAdmin || createAction.busy}
                    >
                      <option value="suppress_recent">suppress_recent</option>
                      <option value="suppress_consumed">suppress_consumed</option>
                      <option value="decay">decay</option>
                      <option value="allow">allow</option>
                    </select>
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-repetition-penalty">
                      Repetition penalty (decay only, 0–1)
                    </label>
                    <input
                      id="rec-repetition-penalty"
                      type="number"
                      min={0}
                      max={1}
                      step="0.05"
                      className="input"
                      placeholder="0.25"
                      value={repetitionPenalty}
                      onChange={(event) => setRepetitionPenalty(event.target.value)}
                      disabled={!canAdmin || createAction.busy || repetitionPolicy !== "decay"}
                    />
                  </div>
                  <div className="min-w-0">
                    <label className="label" htmlFor="rec-repetition-halflife">
                      Decay half-life (days)
                    </label>
                    <input
                      id="rec-repetition-halflife"
                      type="number"
                      min={0}
                      step="1"
                      className="input"
                      placeholder="30"
                      value={repetitionHalfLifeDays}
                      onChange={(event) => setRepetitionHalfLifeDays(event.target.value)}
                      disabled={!canAdmin || createAction.busy || repetitionPolicy !== "decay"}
                    />
                  </div>
                </div>
              </details>

              <div className="flex flex-wrap items-center gap-3">
                <button type="submit" className="btn-primary" disabled={!canAdmin || createAction.busy}>
                  {createAction.busy ? "Creating…" : "Create experience"}
                </button>
                {!canAdmin ? (
                  <span className="text-xs text-faint">Admin scope is required to save a new experience.</span>
                ) : null}
              </div>
            </form>
          )}
        </Card>
      </div>

      <div className="mt-5">
        <Card
          title="Preview a recommendation slate"
          subtitle="Inspect ranking, constraints, candidate sources and explanations before rollout"
          action={
            previewResult ? (
              <StatusText tone={previewResult.fallback ? "amber" : "green"}>
                {previewResult.fallback ? "Fallback slate" : "Model-ranked slate"}
              </StatusText>
            ) : (
              <span className="text-[11.5px] text-faint">Live preview</span>
            )
          }
        >
          <div className="grid gap-5 xl:grid-cols-[320px_1fr]">
            <form className="min-w-0 space-y-3" onSubmit={submitPreview}>
              {previewError || previewAction.error ? (
                <ActionError title="Could not generate preview" message={previewError ?? previewAction.error ?? ""} />
              ) : null}
              <div>
                <label className="label" htmlFor="rec-preview-experience">
                  Experience
                </label>
                <select
                  id="rec-preview-experience"
                  className="input"
                  value={selectedExperienceId}
                  onChange={(event) => chooseExperience(event.target.value)}
                  disabled={experiences.length === 0 || previewAction.busy}
                >
                  {experiences.length === 0 ? <option value="">No experience yet (default strategy)</option> : null}
                  {experiences.map((experience) => (
                    <option key={experience.experience_id} value={experience.experience_id}>
                      {experience.name}
                    </option>
                  ))}
                </select>
                {experiences.length === 0 ? (
                  <p className="mt-1.5 text-[11px] leading-relaxed text-faint">
                    No saved experience yet. Create one above, or preview with the tenant&apos;s default strategy.
                  </p>
                ) : null}
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="min-w-0">
                  <label className="label" htmlFor="rec-preview-user">
                    User id
                  </label>
                  <input
                    id="rec-preview-user"
                    className="input"
                    placeholder="user_123"
                    value={previewUserId}
                    onChange={(event) => setPreviewUserId(event.target.value)}
                    disabled={previewAction.busy}
                  />
                </div>
                <div className="min-w-0">
                  <label className="label" htmlFor="rec-preview-session">
                    Session id (optional)
                  </label>
                  <input
                    id="rec-preview-session"
                    className="input"
                    placeholder="session_abc"
                    value={previewSessionId}
                    onChange={(event) => setPreviewSessionId(event.target.value)}
                    disabled={previewAction.busy}
                  />
                </div>
              </div>
              <div>
                <label className="label" htmlFor="rec-preview-context">
                  Context features JSON (optional)
                </label>
                <textarea
                  id="rec-preview-context"
                  className="input mono min-h-[68px]"
                  placeholder={'{"device": 1, "hour": 20}'}
                  value={previewContext}
                  onChange={(event) => setPreviewContext(event.target.value)}
                  disabled={previewAction.busy}
                />
                <p className="mt-1.5 text-[11px] text-faint">Use finite numeric values. Example keys are illustrative only.</p>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="min-w-0">
                  <label className="label" htmlFor="rec-preview-k">
                    K override (optional)
                  </label>
                  <input
                    id="rec-preview-k"
                    type="number"
                    min={1}
                    max={100}
                    className="input"
                    placeholder="Use experience K"
                    value={previewK}
                    onChange={(event) => setPreviewK(event.target.value)}
                    disabled={previewAction.busy}
                  />
                </div>
                <div className="min-w-0">
                  <label className="label" htmlFor="rec-preview-exclude">
                    Exclude item ids
                  </label>
                  <input
                    id="rec-preview-exclude"
                    className="input"
                    placeholder="3, 7"
                    value={previewExclude}
                    onChange={(event) => setPreviewExclude(event.target.value)}
                    disabled={previewAction.busy}
                  />
                </div>
              </div>
              <button type="submit" className="btn-primary w-full" disabled={previewAction.busy || !catalogReady}>
                {previewAction.busy ? "Ranking candidates…" : "Preview recommendations"}
              </button>
              {!catalogReady ? (
                <p className="text-[11px] text-warning/80">Catalog items are required before previewing.</p>
              ) : null}
            </form>

            <div className="min-w-0">
              {previewAction.busy && !previewResult ? (
                <LoadingBlock label="Retrieving candidates and reranking the slate…" />
              ) : !previewResult ? (
                <EmptyState title="No preview yet">
                  Enter a user id and run a preview to see each recommended item, its rank, score components, source and
                  explanation.
                </EmptyState>
              ) : (
                <div className="min-w-0 space-y-4">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-faint">
                    <span>
                      Latency <span className="font-mono text-body">{formatFixed(previewResult.latency_ms, 2)} ms</span>
                    </span>
                    <span>·</span>
                    <span>
                      Request <span className="mono text-body">{previewResult.request_id}</span>
                    </span>
                    {previewResult.experience_id ? (
                      <>
                        <span>·</span>
                        <span>
                          Experience <span className="mono text-body">{previewResult.experience_id}</span>
                        </span>
                      </>
                    ) : null}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] text-faint">
                    <span>
                      Model <span className="mono text-body">{previewResult.model.version || "—"}</span>
                    </span>
                    {previewResult.model.policy_name ? (
                      <span>
                        Policy <span className="mono text-body">{previewResult.model.policy_name}</span>
                      </span>
                    ) : null}
                    <span>
                      {previewResult.constraints_applied.length > 0
                        ? `${previewResult.constraints_applied.length} constraint${previewResult.constraints_applied.length === 1 ? "" : "s"} applied`
                        : "No extra constraints applied"}
                    </span>
                  </div>
                  {previewResult.constraints_applied.length > 0 ? (
                    <div className="mono text-[10.5px] leading-relaxed text-info">
                      {previewResult.constraints_applied.join(" · ")}
                    </div>
                  ) : null}
                  {previewResult.items.length === 0 ? (
                    <EmptyState title="No eligible items for this request">
                      All catalog items were filtered by hard constraints, exclusions or availability. Adjust the request or
                      catalog eligibility.
                    </EmptyState>
                  ) : (
                    <div className="divide-y divide-line border-y border-line">
                      {previewResult.items.map((item) => {
                        const components = Object.entries(item.score_components ?? {}).filter(
                          ([, value]) => typeof value === "number" && Number.isFinite(value),
                        );
                        return (
                          <article key={`${item.rank}-${item.item_id}`} className="min-w-0 py-3 first:pt-2.5 last:pb-2.5">
                            <div className="flex flex-wrap items-start justify-between gap-2">
                              <div className="flex min-w-0 flex-wrap items-center gap-2.5">
                                <span className="mono w-5 shrink-0 text-[11px] text-faint">{item.rank}</span>
                                <span className="mono text-[13px] font-medium text-strong">Item {item.item_id}</span>
                                <span className="text-[11px] text-muted">{titleCase(item.source)}</span>
                                {item.sponsored ? <StatusText tone="amber">Sponsored</StatusText> : null}
                              </div>
                              <span className="mono shrink-0 text-[12px] text-body" title="Final combined score">
                                {formatFixed(item.score, 4)}
                              </span>
                            </div>
                            <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11px] text-faint">
                              {item.categories.length > 0 ? <span>{item.categories.join(" · ")}</span> : null}
                              {item.price !== null ? <span>Price {formatFixed(item.price, 2)}</span> : null}
                            </div>
                            <p className="mt-1.5 text-[12px] leading-relaxed text-muted">{item.explanation}</p>
                            {components.length > 0 ? (
                              <div className="mono mt-2 text-[10.5px] leading-relaxed text-faint">
                                {components.map(([key, value]) => `${titleCase(key)} ${formatFixed(value, 3)}`).join(" · ")}
                              </div>
                            ) : null}
                          </article>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </Card>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <Card
          title="Candidate funnel"
          subtitle={previewResult ? "From the latest preview request" : "Eligible catalog to final slate"}
        >
          <FunnelChart data={funnelData} />
        </Card>
        <Card
          title="Candidate-source contribution"
          subtitle="Candidates and selected items by retrieval source"
        >
          <SourceChart data={sourceData} />
        </Card>
      </div>

      <div className="mt-5">
        <Card
          title="Quality and business outcome evaluation"
          subtitle="Offline metrics are predictive checks. Observed outcomes appear separately from incremental impact."
          action={
            <div className="flex flex-wrap items-center gap-2">
              {evaluated ? (
                <StatusText tone="green">Evaluated</StatusText>
              ) : (
                <span className="text-[11.5px] text-faint">Not evaluated</span>
              )}
              <button
                type="button"
                className="btn-ghost !px-2.5 !py-1.5 !text-xs"
                onClick={runEvaluation}
                disabled={evaluateAction.busy || !catalogReady || !canOpe}
              >
                {evaluateAction.busy ? "Evaluating…" : "Run evaluation"}
              </button>
            </div>
          }
        >
          {!canOpe ? (
            <div className="mb-4 border-l-2 border-warning bg-warning/10 px-3 py-2 text-xs text-warning">
              Running an evaluation requires the <span className="mono">ope</span> scope. This key can view existing results but cannot run a new evaluation.
            </div>
          ) : null}
          {evaluationError || evaluateAction.error ? (
            <div className="mb-4">
              <ActionError
                title="Could not evaluate recommendations"
                message={evaluationError ?? evaluateAction.error ?? "Evaluation failed."}
                onRetry={runEvaluation}
              />
            </div>
          ) : null}
          {evaluateAction.busy ? (
            <div className="mb-4">
              <LoadingBlock label="Evaluating ranking quality, baselines and observed outcomes…" />
            </div>
          ) : null}
          {!evaluated ? (
            <EmptyState
              title="No recommendation evaluation yet"
              action={
                <button
                  type="button"
                  className="btn-primary !px-3 !py-1.5 !text-xs"
                  onClick={runEvaluation}
                  disabled={evaluateAction.busy || !catalogReady || !canOpe}
                >
                  Run evaluation
                </button>
              }
            >
                              Run the evaluation to compute retrieval and ranking metrics, quality diagnostics, baseline comparisons,
              calibration and observed business outcomes.
            </EmptyState>
          ) : (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center gap-2 text-xs text-faint">
                {evaluation ? (
                  <>
                    <StatusText tone={evaluation.status === "SYNTHETIC" ? "amber" : "blue"}>{titleCase(evaluation.status)}</StatusText>
                    <span>
                      Report <span className="mono text-body">{evaluation.report_id}</span>
                    </span>
                    <span>·</span>
                    <span>{formatTime(evaluation.generated_at)}</span>
                  </>
                ) : (
                  <span>Latest stored evaluation. Run evaluation to refresh assumptions and limitations.</span>
                )}
              </div>

              <div className="grid gap-5 xl:grid-cols-[1.35fr_1fr]">
                <div className="min-w-0 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-strong">Offline quality · predicted and ranking checks</h3>
                      <p className="mt-0.5 text-xs text-faint">
                        Computed from catalog, interactions and held-out labels; not proof of incremental business lift.
                      </p>
                    </div>
                    <StatusText tone="blue">Offline / predicted</StatusText>
                  </div>

                  <div className="metric-strip grid-cols-2 sm:grid-cols-4">
                    <Stat
                      bare
                      label="NDCG@K"
                      value={formatMetric(RANKING_METRICS[3], metrics, retrievalMetrics)}
                      hint="Ranked slate quality"
                    />
                    <Stat
                      bare
                      label="Recall@K"
                      value={formatMetric(RANKING_METRICS[0], metrics, retrievalMetrics)}
                      hint="Relevant items retrieved"
                    />
                    <Stat
                      bare
                      label="Diversity"
                      value={formatMetric(RECOMMENDATION_METRICS[0], metrics, retrievalMetrics)}
                      hint="Intra-slate variety"
                    />
                    <Stat
                      bare
                      label="Catalog coverage"
                      value={formatMetric(RECOMMENDATION_METRICS[3], metrics, retrievalMetrics)}
                      hint="Catalog items exposed"
                    />
                  </div>

                  <div className="border-t border-line pt-4">
                    <QualityComparison baselines={baselines} ndcg={ndcg} />
                  </div>

                  <div className="space-y-4">
                    <div>
                      <h4 className="mb-2 text-xs font-medium text-muted">
                        Retrieval and ranking
                      </h4>
                      <MetricGrid definitions={RANKING_METRICS} metrics={metrics} retrieval={retrievalMetrics} />
                    </div>
                    <div>
                      <h4 className="mb-2 text-xs font-medium text-muted">
                        Recommendation quality
                      </h4>
                      <MetricGrid definitions={RECOMMENDATION_METRICS} metrics={metrics} retrieval={retrievalMetrics} />
                    </div>
                    <div>
                      <h4 className="mb-2 text-xs font-medium text-muted">
                        Prediction and calibration
                      </h4>
                      <MetricGrid definitions={CALIBRATION_METRICS} metrics={metrics} retrieval={retrievalMetrics} />
                    </div>
                  </div>
                  <p className="text-[11px] leading-relaxed text-faint">
                    Hover or focus a metric label for its definition. Rates and ranking scores use a 0–1 scale; lower log loss,
                    Brier score and ECE are better.
                  </p>
                </div>

                <div className="min-w-0 space-y-4">
                  <BusinessOutcomes business={business} />
                  {evaluation && (evaluation.assumptions.length > 0 || evaluation.limitations.length > 0) ? (
                    <div className="grid gap-4">
                      {evaluation.assumptions.length > 0 ? (
                        <div className="border-l-2 border-line pl-3.5">
                          <h4 className="text-xs font-semibold text-muted">Assumptions</h4>
                          <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-muted">
                            {evaluation.assumptions.map((item, index) => (
                              <li key={`${item}-${index}`} className="flex gap-2">
                                <span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" />
                                <span>{item}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                      {evaluation.limitations.length > 0 ? (
                        <div className="border-l-2 border-warning/60 pl-3.5">
                          <h4 className="text-xs font-semibold text-warning/90">Limitations</h4>
                          <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-muted">
                            {evaluation.limitations.map((item, index) => (
                              <li key={`${item}-${index}`} className="flex gap-2">
                                <span className="mt-[7px] h-1 w-1 shrink-0 bg-warning/70" />
                                <span>{item}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                  {!evaluation ? (
                    <Notice tone="zinc" title="Full audit details">
                      Use <span className="font-medium text-body">Run evaluation</span> to produce a fresh report with
                      assumptions, limitations, baseline comparison and a report ID.
                    </Notice>
                  ) : null}
                </div>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
