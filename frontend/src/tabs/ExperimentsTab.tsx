import { useState, type FormEvent } from "react";
import { apiFetch, apiFetchText, errorMessage } from "../api";
import { useAction, useApi } from "../hooks";
import type { Estimator, OpeReport, SlateOpeResult } from "../types";
import type { TabProps } from "../App";
import {
  StatusText,
  Card,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  Notice,
  PageHeader,
  formatFixed,
  formatNumber,
  formatTime,
  titleCase,
} from "../components/ui";

type OpeLogs = {
  tenant_id: string;
  rows: {
    decision_id: string;
    item_id: number;
    reward: number;
    propensity: number;
    position_propensity?: number | null;
    joint_propensity?: number | null;
    predicted_reward: number;
    logged_predicted_reward?: number | null;
    target_predicted_reward?: number | null;
    action_match: number;
    baseline_predicted_reward?: number | null;
    baseline_logged_predicted_reward?: number | null;
    baseline_target_predicted_reward?: number | null;
    baseline_action_match?: number | null;
    baseline_position_action_match?: number | null;
    slate_reward_complete?: boolean;
    ope_eligible?: boolean;
    fallback?: boolean;
    target_policy_name?: string | null;
    baseline_policy_name?: string | null;
    score: number;
    timestamp: number;
    position?: number | null;
    logging_policy?: string | null;
    logging_policy_version?: number | null;
    feature_contract_hash?: string | null;
    model_version?: string | null;
    reward_timestamp?: number | null;
  }[];
  count: number;
  logged_decisions: number;
  dropped: number;
};

type History = { tenant_id: string; reports: OpeReport[]; last_gate: unknown };

const ESTIMATOR_LABELS: Record<string, string> = {
  ips: "IPS (clipped)",
  snips: "SNIPS",
  dr: "DR-OPE",
  dros: "DRos (two-model shrinkage)",
  switch: "Switch-DR",
};

function parseCsvNumbers(raw: string): number[] | null {
  const parts = raw.split(",").map((value) => value.trim()).filter(Boolean);
  if (parts.length === 0) return null;
  const values = parts.map(Number);
  if (values.some((value) => !Number.isFinite(value))) return null;
  return values;
}

export function ExperimentsTab({ conn, onDisconnect, canOpe }: TabProps) {
  const history = useApi<History>(conn, "/v1/ope/history?limit=20");
  const runAction = useAction();
  const [logs, setLogs] = useState<OpeLogs | null>(null);
  const [logsError, setLogsError] = useState<string | null>(null);
  const [logsBusy, setLogsBusy] = useState(false);
  const [report, setReport] = useState<OpeReport | null>(null);
  const [baseline, setBaseline] = useState("");
  const [baselinePredText, setBaselinePredText] = useState("");
  const [baselineMatchText, setBaselineMatchText] = useState("");
  const [ece, setEce] = useState("");
  const [eceThreshold, setEceThreshold] = useState("0.15");
  const [minEss, setMinEss] = useState("100");
  const [minEssFraction, setMinEssFraction] = useState("");
  const [switchThreshold, setSwitchThreshold] = useState("10");
  const [segmentLabelsText, setSegmentLabelsText] = useState("");
  const [minSegmentSize, setMinSegmentSize] = useState("30");
  const [maxSegmentRegression, setMaxSegmentRegression] = useState("");
  const [practicalGain, setPracticalGain] = useState("");
  const [nBootstrap, setNBootstrap] = useState("200");
  const [supportFloor, setSupportFloor] = useState("0.01");
  const [maxViolation, setMaxViolation] = useState("0.01");
  const [maxWeight, setMaxWeight] = useState("100");
  const [minOverlap, setMinOverlap] = useState("0.5");
  const [minCoverage, setMinCoverage] = useState("0.05");
  const [nComparisons, setNComparisons] = useState("1");
  const [clustersText, setClustersText] = useState("");
  const [spilloverText, setSpilloverText] = useState("");
  const [causalText, setCausalText] = useState("");
  const [pbmClicksText, setPbmClicksText] = useState("");
  const [pbmImpressionsText, setPbmImpressionsText] = useState("");
  const [placebo, setPlacebo] = useState(false);
  const [rcc, setRcc] = useState(false);
  const [subset, setSubset] = useState(false);
  const [slateInput, setSlateInput] = useState("");
  const [slateResult, setSlateResult] = useState<SlateOpeResult | null>(null);
  const slateAction = useAction();

  async function loadLogs() {
    setLogsBusy(true);
    setLogsError(null);
    try {
      const result = await apiFetch<OpeLogs>(conn, "/v1/ope/logs?limit=500");
      // Exact-slate item-level OPE requires every slate item's reward (zero rewards are
      // logged explicitly) and excludes fallback decisions. Older rows without the flag
      // remain visible for backward compatibility.
      const rows = result.rows.filter((row) => row.ope_eligible !== false);
      setLogs({ ...result, rows, count: rows.length });
    } catch (err) {
      setLogsError(errorMessage(err));
    } finally {
      setLogsBusy(false);
    }
  }

  async function reject(message: string) {
    await runAction.run(async () => {
      throw new Error(message);
    });
  }

  async function evaluate(event: FormEvent) {
    if (!canOpe) {
      await runAction.run(async () => {
        throw new Error("Running OPE requires the ope scope; this key cannot run it.");
      });
      return;
    }
    event.preventDefault();
    if (!logs) {
      await runAction.run(async () => {
        throw new Error("Load completed exploration logs first.");
      });
      return;
    }
    if (logs.rows.length === 0) {
      await runAction.run(async () => {
        throw new Error("No completed exploration logs exist yet. Rank with linucb or thompson, then send click/skip events.");
      });
      return;
    }
    const bootstrap = Number(nBootstrap);
    const essMin = Number(minEss);
    const essFractionMin = minEssFraction.trim() === "" ? 0 : Number(minEssFraction);
    const switchNumber = Number(switchThreshold);
    const segmentSize = Number(minSegmentSize);
    const segmentRegression = maxSegmentRegression.trim() === "" ? undefined : Number(maxSegmentRegression);
    const threshold = Number(eceThreshold);
    const baselineNumber = baseline.trim() === "" ? undefined : Number(baseline);
    const eceNumber = ece.trim() === "" ? undefined : Number(ece);
    const gainNumber = practicalGain.trim() === "" ? undefined : Number(practicalGain);
    const floorNumber = Number(supportFloor);
    const violationNumber = Number(maxViolation);
    const weightNumber = Number(maxWeight);
    const overlapNumber = Number(minOverlap);
    const coverageNumber = Number(minCoverage);
    const comparisons = Number(nComparisons);
    if (
      !Number.isFinite(bootstrap) ||
      !Number.isFinite(essMin) ||
      !Number.isFinite(essFractionMin) ||
      !Number.isFinite(switchNumber) ||
      !Number.isInteger(segmentSize) ||
      (segmentRegression !== undefined && !Number.isFinite(segmentRegression)) ||
      !Number.isFinite(threshold) ||
      !Number.isFinite(floorNumber) ||
      !Number.isFinite(violationNumber) ||
      !Number.isFinite(weightNumber) ||
      !Number.isFinite(overlapNumber) ||
      !Number.isFinite(coverageNumber) ||
      !Number.isFinite(comparisons) ||
      (baselineNumber !== undefined && !Number.isFinite(baselineNumber)) ||
      (eceNumber !== undefined && !Number.isFinite(eceNumber)) ||
      (gainNumber !== undefined && (!Number.isFinite(gainNumber) || gainNumber < 0)) ||
      floorNumber <= 0 ||
      floorNumber > 1 ||
      violationNumber < 0 ||
      violationNumber > 1 ||
      weightNumber <= 0 ||
      overlapNumber < 0 ||
      overlapNumber > 1 ||
      coverageNumber < 0 ||
      coverageNumber > 1 ||
      comparisons < 1 ||
      essFractionMin < 0 ||
      essFractionMin > 1 ||
      switchNumber < 0 ||
      segmentSize < 1 ||
      (segmentRegression !== undefined && segmentRegression < 0)
    ) {
      await runAction.run(async () => {
        throw new Error("Numeric fields must be valid numbers within their allowed ranges. Leave ECE blank to fail the gate closed.");
      });
      return;
    }
    const baselinePreds = parseCsvNumbers(baselinePredText);
    const baselineMatches = parseCsvNumbers(baselineMatchText);
    if ((baselinePredText.trim() || baselineMatchText.trim()) && (!baselinePreds || !baselineMatches)) {
      await reject("Enter both baseline predicted rewards and baseline action match as finite comma-separated lists.");
      return;
    }
    if (baselinePreds && baselineMatches) {
      if (baselinePreds.length !== logs.rows.length || baselineMatches.length !== logs.rows.length) {
        await reject(`Paired baseline arrays must each have ${logs.rows.length} values, one per completed log row.`);
        return;
      }
      if (baselineMatches.some((value) => value < 0 || value > 1)) {
        await reject("Baseline action match values must lie between 0 and 1.");
        return;
      }
    }
    let clusters: string[] | undefined;
    if (clustersText.trim()) {
      clusters = clustersText.split(",").map((value) => value.trim()).filter(Boolean);
      if (clusters.length !== logs.rows.length) {
        await runAction.run(async () => {
          throw new Error(`Cluster IDs (${clusters?.length}) must match completed log rows (${logs.rows.length}).`);
        });
        return;
      }
    }
    let segments: string[] | undefined;
    if (segmentLabelsText.trim()) {
      segments = segmentLabelsText.split(",").map((value) => value.trim());
      if (segments.length !== logs.rows.length || segments.some((label) => label.length === 0 || label.length > 128)) {
        await reject(`Segment labels must have ${logs.rows.length} non-empty comma-separated values (max 50 unique segments, 128 chars each).`);
        return;
      }
    }
    let positionBias:
      | { clicks_by_position: number[]; impressions_by_position: number[] }
      | undefined;
    const clicksRaw = pbmClicksText.trim();
    const impressionsRaw = pbmImpressionsText.trim();
    if (clicksRaw || impressionsRaw) {
      if (!clicksRaw || !impressionsRaw) {
        await reject("Enter both PBM clicks and impressions, or leave both blank.");
        return;
      }
      const clicks = clicksRaw.split(",").map((value) => Number(value.trim()));
      const impressions = impressionsRaw.split(",").map((value) => Number(value.trim()));
      if (
        clicks.length !== impressions.length ||
        clicks.some((value) => !Number.isFinite(value) || value < 0) ||
        impressions.some((value) => !Number.isFinite(value) || value <= 0) ||
        clicks.some((value, index) => value > impressions[index])
      ) {
        await reject("PBM lists must be equal length, with non-negative clicks and positive impressions (clicks <= impressions).");
        return;
      }
      positionBias = { clicks_by_position: clicks, impressions_by_position: impressions };
    }
    let spillover: number[][] | undefined;
    if (spilloverText.trim()) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(spilloverText);
      } catch {
        await reject("Spillover matrix W must be valid JSON.");
        return;
      }
      const validMatrix =
        Array.isArray(parsed) &&
        parsed.length === logs.rows.length &&
        parsed.every(
          (row) =>
            Array.isArray(row) &&
            row.length === logs.rows.length &&
            row.every((value) => typeof value === "number" && Number.isFinite(value) && value >= 0),
        );
      if (!validMatrix) {
        await reject(`Spillover matrix W must be a ${logs.rows.length} x ${logs.rows.length} matrix of non-negative numbers.`);
        return;
      }
      spillover = parsed as number[][];
    }
    let causalData: Record<string, unknown> | undefined;
    if (causalText.trim()) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(causalText);
      } catch {
        await reject("Causal data must be valid JSON.");
        return;
      }
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        await reject("Causal data must be a JSON object with features, treatment and outcome.");
        return;
      }
      causalData = parsed as Record<string, unknown>;
    }
    const loggedPreds = logs.rows.map((row) => row.logged_predicted_reward ?? row.predicted_reward);
    const targetDirects = logs.rows.map((row) => row.target_predicted_reward);
    const hasTargetDirect = targetDirects.every((value) => typeof value === "number" && Number.isFinite(value));
    const baselineLoggedFromLogs = logs.rows.map(
      (row) => row.baseline_logged_predicted_reward ?? row.baseline_predicted_reward,
    );
    const baselineDirects = logs.rows.map((row) => row.baseline_target_predicted_reward);
    const hasBaselineTwoModel =
      baselineLoggedFromLogs.every((value) => typeof value === "number" && Number.isFinite(value)) &&
      baselineDirects.every((value) => typeof value === "number" && Number.isFinite(value));
    const payload: Record<string, unknown> = {
      rewards: logs.rows.map((row) => row.reward),
      propensities: logs.rows.map((row) => row.propensity),
      predicted_rewards: loggedPreds,
      action_match: logs.rows.map((row) => row.action_match),
      ece_threshold: threshold,
      min_ess: essMin,
      min_ess_fraction: essFractionMin,
      switch_threshold: switchNumber,
      min_segment_size: Math.round(segmentSize),
      n_bootstrap: Math.round(bootstrap),
      support_floor: floorNumber,
      max_support_violation_fraction: violationNumber,
      max_weight_threshold: weightNumber,
      min_overlap_fraction: overlapNumber,
      min_action_coverage: coverageNumber,
      n_comparisons: Math.round(comparisons),
      refutations: { placebo_passed: placebo, rcc_passed: rcc, subset_passed: subset },
    };
    if (baselineNumber !== undefined) payload.baseline_value = baselineNumber;
    if (gainNumber !== undefined) payload.min_practical_gain = gainNumber;
    if (hasTargetDirect) {
      payload.logged_predicted_rewards = loggedPreds;
      payload.target_predicted_rewards = targetDirects;
    }
    if (hasBaselineTwoModel) {
      payload.baseline_logged_predicted_rewards = baselineLoggedFromLogs;
      payload.baseline_target_predicted_rewards = baselineDirects;
    }
    if (baselinePreds && baselineMatches) {
      payload.baseline_predicted_rewards = baselinePreds;
      payload.baseline_action_match = baselineMatches;
    }
    if (eceNumber !== undefined) payload.ece = eceNumber;
    if (clusters) payload.clusters = clusters;
    if (segments) payload.segments = segments;
    if (segmentRegression !== undefined) payload.max_segment_regression = segmentRegression;
    if (spillover) payload.spillover_matrix = spillover;
    if (causalData) payload.causal_data = causalData;
    if (positionBias) payload.position_bias = positionBias;
    const result = await runAction.run(
      () => apiFetch<OpeReport>(conn, "/v1/ope/evaluate", { method: "POST", body: payload }),
      "OPE evaluation complete. The server stored this gate result for rollout.",
    );
    if (result) {
      setReport(result);
      history.refresh();
    }
  }

  async function evaluateSlate() {
    if (!canOpe) {
      await slateAction.run(async () => {
        throw new Error("Running slate OPE requires the ope scope; this key cannot run it.");
      });
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(slateInput);
    } catch {
      await slateAction.run(async () => {
        throw new Error("Slate OPE input must be valid JSON.");
      });
      return;
    }
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      await slateAction.run(async () => {
        throw new Error("Slate OPE input must be a JSON object with slates and rewards.");
      });
      return;
    }
    const result = await slateAction.run(
      () => apiFetch<SlateOpeResult>(conn, "/v1/ope/slate/evaluate", { method: "POST", body: parsed }),
      "Slate OPE complete. The result is advisory and does not change the stored promotion gate.",
    );
    if (result) setSlateResult(result);
  }

  function fillBaselineFromLogs() {
    if (!logs || logs.rows.length === 0) {
      void reject("Load completed exploration logs first.");
      return;
    }
    const preds = logs.rows.map((row) => row.baseline_predicted_reward);
    const matches = logs.rows.map((row) => row.baseline_action_match);
    if (
      preds.some((value) => typeof value !== "number" || !Number.isFinite(value)) ||
      matches.some((value) => typeof value !== "number" || !Number.isFinite(value))
    ) {
      void reject("These log rows do not contain baseline predictions/matches. Rank again so new provenance fields are logged.");
      return;
    }
    setBaselinePredText((preds as number[]).join(", "));
    setBaselineMatchText((matches as number[]).join(", "));
  }

  const reports = history.data?.reports ?? [];
  const shown = report ?? (reports.length > 0 ? reports[reports.length - 1] : null);

  return (
    <div>
      <PageHeader
        title="Experiments & OPE"
        description="Evaluate policy value offline with IPS, SNIPS, DR-OPE, DRos and Switch-DR. Promotion is gated on ESS, confidence bounds, segment safety and causal refutations."
        actions={
          <button type="button" className="btn-ghost" onClick={() => history.refresh()} disabled={history.loading}>
            {history.loading ? "Refreshing…" : "Refresh history"}
          </button>
        }
      />

      {history.error ? (
        <div className="mb-5">
          <ErrorBlock message={history.error} status={history.status} onRetry={history.refresh} onDisconnect={onDisconnect} />
        </div>
      ) : null}

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
        <div className="space-y-5">
          <Card
            title="1 · Logged exploration data"
            subtitle="Completed outcomes joined with exact logging propensities"
            action={
              <button type="button" className="btn-ghost !px-2.5 !py-1.5 !text-xs" onClick={loadLogs} disabled={logsBusy}>
                {logsBusy ? "Loading…" : "Load logs"}
              </button>
            }
          >
            {!logs ? (
              <EmptyState title="No logs loaded yet">
                Rank with <span className="mono">exploration_policy=linucb</span> or <span className="mono">thompson</span>{" "}
                through <span className="mono">POST /v1/rank</span>, record click, conversion, purchase or skip events, then
                load completed rows.
              </EmptyState>
            ) : (
              <div className="metric-strip grid-cols-3">
                <SmallStat label="Completed rows" value={formatNumber(logs.count, 0)} />
                <SmallStat label="Logged decisions" value={formatNumber(logs.logged_decisions, 0)} />
                <SmallStat label="Dropped (buffer full)" value={formatNumber(logs.dropped, 0)} />
              </div>
            )}
            {logsError ? <div className="mt-3"><Notice tone="red">{logsError}</Notice></div> : null}
            {logs && logs.count > 0 ? (
              <p className="mt-3 text-xs text-faint">
                Uses up to 500 recent completed rows. The default gate needs at least 100 effective samples.
              </p>
            ) : null}
          </Card>

          <Card title="2 · OPE and promotion gate inputs" subtitle="Paired baselines and measured ECE are required to pass the gate">
            <form className="space-y-4" onSubmit={evaluate}>
              <div className="border-y border-line py-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-xs font-medium text-body">Paired baseline data (required to pass the gate)</p>
                  <button type="button" className="btn-ghost !px-2.5 !py-1.5 !text-xs" onClick={fillBaselineFromLogs}>Use baseline fields from logs</button>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-faint">
                  The gate compares candidate and baseline on the same logged rows. Fill both arrays from the logs, or
                  paste one baseline predicted reward and one action-match value per completed row. A single reporting
                  baseline value is not enough to pass the gate.
                </p>
                <div className="mt-3 space-y-3">
                  <div>
                    <label className="label" htmlFor="ope-baseline-preds">Baseline predicted rewards (CSV)</label>
                    <textarea id="ope-baseline-preds" className="input mono min-h-16 text-xs" value={baselinePredText} onChange={(e) => setBaselinePredText(e.target.value)} spellCheck={false} placeholder={`${logs?.rows.length ?? 0} comma-separated values`} />
                  </div>
                  <div>
                    <label className="label" htmlFor="ope-baseline-matches">Baseline action match, 0–1 (CSV)</label>
                    <textarea id="ope-baseline-matches" className="input mono min-h-16 text-xs" value={baselineMatchText} onChange={(e) => setBaselineMatchText(e.target.value)} spellCheck={false} placeholder={`${logs?.rows.length ?? 0} comma-separated values`} />
                  </div>
                </div>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="label" htmlFor="ope-baseline">Reporting baseline value (optional)</label>
                  <input id="ope-baseline" className="input mono" value={baseline} onChange={(e) => setBaseline(e.target.value)} placeholder="Defaults to paired baseline" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-ece">Candidate ECE</label>
                  <input id="ope-ece" className="input mono" value={ece} onChange={(e) => setEce(e.target.value)} placeholder="Measured ECE; required" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-ece-threshold">ECE threshold</label>
                  <input id="ope-ece-threshold" className="input mono" value={eceThreshold} onChange={(e) => setEceThreshold(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-min-ess">Minimum ESS</label>
                  <input id="ope-min-ess" className="input mono" value={minEss} onChange={(e) => setMinEss(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-min-ess-fraction">Minimum ESS / n (optional, 0–1)</label>
                  <input id="ope-min-ess-fraction" className="input mono" value={minEssFraction} onChange={(e) => setMinEssFraction(e.target.value)} placeholder="Blank = disabled" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-switch-threshold">Switch-DR threshold (weight cutoff)</label>
                  <input id="ope-switch-threshold" className="input mono" value={switchThreshold} onChange={(e) => setSwitchThreshold(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-bootstrap">Bootstrap resamples</label>
                  <input id="ope-bootstrap" className="input mono" value={nBootstrap} onChange={(e) => setNBootstrap(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-gain">Minimum practical gain (optional)</label>
                  <input id="ope-gain" className="input mono" value={practicalGain} onChange={(e) => setPracticalGain(e.target.value)} placeholder="Default: CI lower > 0" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-floor">Support floor p min</label>
                  <input id="ope-floor" className="input mono" value={supportFloor} onChange={(e) => setSupportFloor(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-max-violation">Max support violation fraction</label>
                  <input id="ope-max-violation" className="input mono" value={maxViolation} onChange={(e) => setMaxViolation(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-max-weight">Max clipped importance weight</label>
                  <input id="ope-max-weight" className="input mono" value={maxWeight} onChange={(e) => setMaxWeight(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-min-overlap">Min overlap fraction</label>
                  <input id="ope-min-overlap" className="input mono" value={minOverlap} onChange={(e) => setMinOverlap(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-min-coverage">Min action coverage</label>
                  <input id="ope-min-coverage" className="input mono" value={minCoverage} onChange={(e) => setMinCoverage(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-comparisons">Comparisons for Bonferroni CI</label>
                  <input id="ope-comparisons" className="input mono" value={nComparisons} onChange={(e) => setNComparisons(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-clusters">Cluster IDs (optional)</label>
                  <input id="ope-clusters" className="input mono" value={clustersText} onChange={(e) => setClustersText(e.target.value)} placeholder="One per log row" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-segments">Segment labels (optional)</label>
                  <input id="ope-segments" className="input mono" value={segmentLabelsText} onChange={(e) => setSegmentLabelsText(e.target.value)} placeholder="One per log row" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-min-segment-size">Min rows per gated segment</label>
                  <input id="ope-min-segment-size" className="input mono" value={minSegmentSize} onChange={(e) => setMinSegmentSize(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="ope-max-segment-regression">Max segment regression (optional)</label>
                  <input id="ope-max-segment-regression" className="input mono" value={maxSegmentRegression} onChange={(e) => setMaxSegmentRegression(e.target.value)} placeholder="Blank = report only" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-pbm-clicks">PBM clicks by position (optional)</label>
                  <input id="ope-pbm-clicks" className="input mono" value={pbmClicksText} onChange={(e) => setPbmClicksText(e.target.value)} placeholder="e.g. 50, 20, 10" />
                </div>
                <div>
                  <label className="label" htmlFor="ope-pbm-impressions">PBM impressions by position (optional)</label>
                  <input id="ope-pbm-impressions" className="input mono" value={pbmImpressionsText} onChange={(e) => setPbmImpressionsText(e.target.value)} placeholder="e.g. 100, 100, 100" />
                </div>
              </div>

              <details className="border-y border-line py-3.5">
                <summary className="cursor-pointer text-xs font-medium text-body">
                  Advanced: spillover matrix W and causal DML data (optional)
                </summary>
                <div className="mt-3 space-y-3">
                  <div>
                    <label className="label" htmlFor="ope-spillover">Spillover matrix W (JSON)</label>
                    <textarea id="ope-spillover" className="input mono min-h-20 text-xs" value={spilloverText} onChange={(e) => setSpilloverText(e.target.value)} spellCheck={false} placeholder={`${logs?.rows.length ?? 0} x ${logs?.rows.length ?? 0} non-negative matrix, e.g. [[0, 1], [1, 0]]`} />
                  </div>
                  <div>
                    <label className="label" htmlFor="ope-causal">Causal data JSON</label>
                    <textarea id="ope-causal" className="input mono min-h-24 text-xs" value={causalText} onChange={(e) => setCausalText(e.target.value)} spellCheck={false} placeholder='{"features": [[...]], "treatment": [...], "outcome": [...], "spillover_treatment": [...]}' />
                  </div>
                  <p className="text-[11px] leading-relaxed text-faint">
                    Spillover matrix W runs the cluster-aware spillover check. Causal data runs server-side DML and
                    Qini/AUUC; computed refutations override the checkboxes above.
                  </p>
                </div>
              </details>

              <fieldset className="border-y border-line py-3.5">
                <legend className="text-[11px] font-medium text-muted">
                  Causal refutation gates (from your DML run)
                </legend>
                <div className="grid gap-2 sm:grid-cols-3">
                  <Check label="Placebo passed" checked={placebo} onChange={setPlacebo} />
                  <Check label="RCC passed" checked={rcc} onChange={setRcc} />
                  <Check label="Subset passed" checked={subset} onChange={setSubset} />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-faint">
                  All three must pass. Send <span className="mono">causal_data</span> above for server-side DML and
                  refutations; computed results override these boxes.
                </p>
              </fieldset>

              {!canOpe ? (
                <Notice tone="amber" title="Read-only evaluation access">
                  Running OPE requires the <span className="mono">ope</span> scope. This key can inspect stored reports
                  and logs.
                </Notice>
              ) : null}
              {runAction.error ? <Notice tone="red">{runAction.error}</Notice> : null}
              {runAction.message ? <Notice tone="green">{runAction.message}</Notice> : null}
              <button type="submit" className="btn-primary" disabled={runAction.busy || !canOpe}>
                {runAction.busy ? "Evaluating…" : "Run OPE and gate check"}
              </button>
              {logs && logs.count < 100 ? (
                <p className="text-[11px] text-warning/80">
                  Only {logs.count} completed rows are available. The ESS gate will block promotion unless ESS ≥ {minEss}.
                </p>
              ) : null}
              <p className="text-[11px] leading-relaxed text-faint">
                OPE reports include support diagnostics (minimum propensity, support violations, overlap, weight quantiles)
                and clipping/shrinkage sensitivity. ESS alone is not a safety guarantee.
              </p>
            </form>
          </Card>
        </div>

        <div className="space-y-5">
          {shown ? (
            <ReportPanel report={shown} conn={conn} />
          ) : (
            <Card title="3 · Evaluation result" subtitle="No OPE report stored yet">
              <EmptyState title="Nothing evaluated yet">
                Run an OPE evaluation to see estimator confidence intervals, ESS, refutation gates and the promotion
                decision.
              </EmptyState>
            </Card>
          )}

          <Card title="Evaluation history" subtitle="Most recent OPE reports for this workspace">
            {reports.length === 0 ? (
              <div className="text-sm text-faint">No stored reports.</div>
            ) : (
              <ul className="divide-y divide-line">
                {[...reports].reverse().map((item) => (
                  <li key={item.report_id}>
                    <button
                      type="button"
                      onClick={() => setReport(item)}
                      className={`flex w-full flex-wrap items-center justify-between gap-2 border-l-2 px-2.5 py-2.5 text-left ${shown?.report_id === item.report_id ? "border-accent bg-elevated/60" : "border-transparent hover:bg-elevated/40"}`}
                    >
                      <span>
                        <span className="mono block text-xs text-body">{item.report_id}</span>
                        <span className="mt-0.5 block text-[11px] text-faint">
                          {formatTime(item.timestamp)} · ESS {formatNumber(item.ope.ess, 1)} · DRos {formatFixed(item.ope.estimators.dros.value, 4)}
                        </span>
                      </span>
                      <StatusText tone={item.gate.passed ? "green" : "red"}>{item.gate.passed ? "Passed" : "Blocked"}</StatusText>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          {!shown ? (
            <Card title="Promotion gate criteria" subtitle="Every listed check must pass before traffic advances">
              <ul className="space-y-2 text-[11.5px] leading-relaxed text-muted">
                <li className="flex gap-2"><span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" aria-hidden="true" />Paired baseline predictions and action matches for every logged row</li>
                <li className="flex gap-2"><span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" aria-hidden="true" />ESS at least {minEss || "the configured minimum"}{minEssFraction && Number(minEssFraction) > 0 ? ` and at least ${minEssFraction} of n` : ""}</li>
                <li className="flex gap-2"><span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" aria-hidden="true" />Measured candidate ECE at or below {eceThreshold || "the configured threshold"}</li>
                <li className="flex gap-2"><span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" aria-hidden="true" />Support floor {supportFloor || "—"} with at most {maxViolation || "—"} support violation fraction</li>
                <li className="flex gap-2"><span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" aria-hidden="true" />Placebo, random-common-cause and subset refutations pass</li>
                {segmentLabelsText.trim() ? (
                  <li className="flex gap-2"><span className="mt-[7px] h-1 w-1 shrink-0 bg-faint" aria-hidden="true" />Each supplied segment has at least {minSegmentSize || "the minimum"} rows and stays within the regression limit</li>
                ) : null}
              </ul>
              <p className="mt-3 border-t border-line pt-3 text-[11px] leading-relaxed text-faint">
                Criteria reflect the values in the OPE form. The API evaluates every check and returns the final gate decision.
              </p>
            </Card>
          ) : null}
      <div>
        <Card
          title="Advisory slate-level OPE"
          subtitle="IIPS, RIPS and Cascade-DR from explicit propensities. Advisory only; does not authorize rollout."
          action={<span className="text-[11.5px] text-faint">Advisory</span>}
        >
          <div className="space-y-4">
            <div className="space-y-3">
              <p className="text-xs leading-relaxed text-faint">
                Paste <span className="mono">slates</span> (item-id rows) and <span className="mono">rewards</span>, plus both item-position propensity matrices for IIPS, both cascade-prefix matrices for RIPS and both Q matrices for Cascade-DR. Missing pairs are rejected.
              </p>
              <label className="label" htmlFor="slate-ope-input">Slate OPE request JSON</label>
              <textarea
                id="slate-ope-input"
                className="input mono min-h-60 text-xs"
                value={slateInput}
                onChange={(e) => setSlateInput(e.target.value)}
                spellCheck={false}
                placeholder='{"slates": [[10, 11]], "rewards": [[1.0, 0.0]], "pscore_item_position": [[0.5, 0.5]], "target_pscore_item_position": [[0.6, 0.4]]}'
              />
              {slateAction.error ? <Notice tone="red">{slateAction.error}</Notice> : null}
              {slateAction.message ? <Notice tone="green">{slateAction.message}</Notice> : null}
              <button
                type="button"
                className="btn-primary"
                disabled={slateAction.busy || !canOpe}
                onClick={evaluateSlate}
              >
                {slateAction.busy ? "Evaluating…" : "Run slate OPE"}
              </button>
              {!canOpe ? (
                <p className="text-[11px] text-faint">
                  Slate evaluation is disabled because this key does not have the <span className="mono">ope</span> scope.
                </p>
              ) : null}
              <p className="text-[11px] leading-relaxed text-faint">
                Estimates depend on the supplied propensities and click/reward assumptions. They do not prove unbiased real-world value and do not change the promotion gate.
              </p>
            </div>
            <div>
              {slateResult ? (
                <SlateResultPanel result={slateResult} />
              ) : (
                <EmptyState title="No slate evaluation yet">
                  Submit a slate payload to see estimator values, confidence intervals, ESS, clipping warnings and the audit reference.
                </EmptyState>
              )}
            </div>
          </div>
        </Card>
      </div>
        </div>
      </div>
    </div>
  );
}

function Check({ label, checked, onChange }: { label: string; checked: boolean; onChange: (value: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-2 text-xs text-body">
      <input
        type="checkbox"
        className="h-4 w-4 rounded border-line-strong bg-sunken accent-accent"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      {label}
    </label>
  );
}

function SmallStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric-cell !p-3">
      <div className="text-[11.5px] font-medium text-faint">{label}</div>
      <div className="num mono mt-1 break-words text-[13px] text-strong">{value}</div>
    </div>
  );
}

function ReportPanel({ report, conn }: { report: OpeReport; conn: TabProps["conn"] }) {
  const [evidenceBusy, setEvidenceBusy] = useState(false);
  const [evidenceError, setEvidenceError] = useState<string | null>(null);
  const estimators = Object.entries(report.ope.estimators);
  const allBounds = estimators.flatMap(([, est]) => [est.ci_lower, est.ci_upper]);
  if (report.baseline_value !== null) allBounds.push(report.baseline_value);
  const domainMin = Math.min(...allBounds);
  const domainMax = Math.max(...allBounds);
  const pad = Math.max(1e-6, (domainMax - domainMin) * 0.12);
  const lo = domainMin - pad;
  const hi = domainMax + pad;
  const scale = (value: number) => `${Math.min(100, Math.max(0, ((value - lo) / (hi - lo)) * 100))}%`;

  async function downloadEvidence() {
    setEvidenceBusy(true);
    setEvidenceError(null);
    try {
      // Download the server's exact JSON bytes. Re-serializing parsed JSON would
      // normalize numeric tokens (for example 1.0 -> 1) and invalidate the HMAC.
      const evidenceJson = await apiFetchText(
        conn,
        `/v1/ope/reports/${encodeURIComponent(report.report_id)}/evidence`,
      );
      const blob = new Blob([evidenceJson], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `causalstream-evidence-${report.report_id}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setEvidenceError(errorMessage(err));
    } finally {
      setEvidenceBusy(false);
    }
  }

  return (
    <Card
      title="3 · Evaluation result"
      subtitle={`${report.report_id} · ${formatTime(report.timestamp)}`}
      action={
        <div className="flex shrink-0 items-center gap-2">
          <button type="button" className="btn-ghost !px-2.5 !py-1.5 !text-xs" onClick={downloadEvidence} disabled={evidenceBusy}>
            {evidenceBusy ? "Preparing…" : "Download evidence"}
          </button>
          <StatusText tone={report.gate.passed ? "green" : "red"}>{report.gate.passed ? "Gate passed" : "Gate blocked"}</StatusText>
        </div>
      }
    >
      {evidenceError ? <div className="mb-4"><Notice tone="red">Evidence download failed: {evidenceError}</Notice></div> : null}
      <div className="metric-strip mb-4 grid-cols-2 sm:grid-cols-3">
        <SmallStat label="Samples" value={formatNumber(report.ope.n, 0)} />
        <SmallStat label="ESS" value={formatNumber(report.ope.ess, 1)} />
        <SmallStat label="Bootstrap" value={`${report.ope.n_bootstrap} · ${formatFixed(report.ope.confidence * 100, 0)}%`} />
        <SmallStat label="Baseline" value={report.baseline_value === null ? "Not provided" : formatFixed(report.baseline_value, 4)} />
        <SmallStat label="Paired baseline" value={report.ope.baseline_source ?? report.baseline_source ?? "unknown"} />
        <SmallStat label="Comparisons" value={formatNumber(report.ope.n_comparisons ?? 1, 0)} />
        <SmallStat label="ESS / n" value={report.ope.ess_fraction === undefined ? "—" : formatFixed(report.ope.ess_fraction, 4)} />
        <SmallStat label="Switch threshold" value={formatFixed(report.ope.switch_threshold ?? report.switch_threshold ?? 10, 2)} />
        <SmallStat label="Input contract" value={report.ope.input_contract ?? "legacy_single_model"} />
      </div>

      {report.ope.warnings && report.ope.warnings.length > 0 ? (
        <div className="mb-4">
          <Notice tone="amber" title="OPE input-contract warnings">
            <ul className="list-disc space-y-1 pl-4">
              {report.ope.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </Notice>
        </div>
      ) : null}

      {!report.gate.passed ? (
        <div className="mb-4">
          <Notice tone="red" title="Promotion is blocked">
            Failed checks: {report.gate.failed_checks.map(titleCase).join(", ")}.
          </Notice>
        </div>
      ) : null}

      {report.ope.network_interference_warning ? (
        <div className="mb-4">
          <Notice tone="amber" title="Spillover warning · SUTVA may be violated">
            Spillover matrix W has off-diagonal weight {formatFixed(report.ope.off_diagonal_weight, 3)}. Cluster-level
            aggregation: {report.ope.cluster_aggregation_applied ? `applied (${report.ope.n_clusters} clusters)` : "not applied — promotion stays blocked"}.
          </Notice>
        </div>
      ) : null}

      {report.explanation ? (
        <div className="mb-4 border-y border-line py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-body">Evidence interpretation</span>
            <StatusText tone={report.explanation.evidence_source === "synthetic" ? "amber" : "zinc"}>
              {report.explanation.evidence_source}
            </StatusText>
          </div>
          <p className="mt-2 text-[12px] leading-relaxed text-muted">{report.explanation.evidence_source_label}</p>
          <div className="mt-3 grid gap-4 md:grid-cols-2">
            <div>
              <div className="label">What this evidence supports</div>
              <ul className="mt-1 list-disc space-y-1.5 pl-4 text-[12px] leading-relaxed text-body">
                {report.explanation.supports.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
            <div>
              <div className="label">What it does not support</div>
              <ul className="mt-1 list-disc space-y-1.5 pl-4 text-[12px] leading-relaxed text-muted">
                {report.explanation.does_not_support.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
          <details className="mt-3">
            <summary className="cursor-pointer text-[12px] font-medium text-body">
              Assumptions ({report.explanation.assumptions.length})
            </summary>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-[12px] leading-relaxed text-muted">
              {report.explanation.assumptions.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </details>
        </div>
      ) : null}

      {report.position_bias ? (
        <div className="mb-4 border-y border-line py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-body">Position-bias (PBM) diagnostic</span>
            <span className="num text-[11.5px] text-faint">{report.position_bias.examination.length} positions</span>
          </div>
          <div className="mt-2 divide-y divide-line">
            {report.position_bias.examination.slice(0, 12).map((value, index) => (
              <div key={index} className="py-1.5 font-mono text-[11px] text-muted">
                <span className="text-body">pos {index + 1}</span> · exam {formatFixed(value, 3)} · raw {formatFixed(report.position_bias?.raw_ctr[index] ?? 0, 4)} · debiased {formatFixed(report.position_bias?.debiased_ctr[index] ?? 0, 4)}
              </div>
            ))}
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-faint">
            Relative examination per position from the supplied click/impression counts. This is a diagnostic report;
            the OPE estimators above still use the logged bandit propensities.
          </p>
        </div>
      ) : null}

      <div className="space-y-3">
        {estimators.map(([name, est]) => (
          <CiRow key={name} label={ESTIMATOR_LABELS[name] ?? name} est={est} lo={lo} hi={hi} scale={scale} />
        ))}
      </div>

      {report.baseline_value !== null ? (
        <div className="relative mt-2 h-5 text-[10px] text-info">
          <div className="absolute top-0 -translate-x-1/2 whitespace-nowrap" style={{ left: scale(report.baseline_value) }}>
            ▲ baseline {formatFixed(report.baseline_value, 3)}
          </div>
        </div>
      ) : null}

      {report.ope.paired && report.ope.paired.dros ? (
        <div className="mt-4 border-y border-line py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-body">Paired candidate − baseline difference</span>
            <StatusText tone={report.ope.paired.dros.paired ? "green" : "red"}>
              {report.ope.paired.dros.paired ? "Paired data" : "Scalar / no paired data"}
            </StatusText>
          </div>
          <div className="mt-2 divide-y divide-line">
            {Object.entries(report.ope.paired).map(([name, pair]) => (
              <div key={name} className="py-1.5 font-mono text-[11px] text-muted">
                <span className="text-body">{name.toUpperCase()}</span> diff {formatFixed(pair.difference, 4)} [{formatFixed(pair.ci_lower, 4)}, {formatFixed(pair.ci_upper, 4)}] · baseline {formatFixed(pair.baseline_value, 4)}
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {report.ope.support ? (
        <div className="mt-4 border-y border-line py-3.5">
          <div className="text-xs font-medium text-body">Support and importance-weight diagnostics</div>
          <div className="metric-strip mt-2.5 grid-cols-2 sm:grid-cols-3">
            <SmallStat label="Min propensity" value={formatFixed(report.ope.support.propensity_min, 4)} />
            <SmallStat label="Support violations" value={`${report.ope.support.support_violations} (${formatFixed(report.ope.support.support_violation_fraction * 100, 2)}%)`} />
            <SmallStat label="Overlap fraction" value={formatFixed(report.ope.support.overlap_fraction, 4)} />
            <SmallStat label="Max weight raw / clipped" value={`${formatFixed(report.ope.support.max_weight_raw, 2)} / ${formatFixed(report.ope.support.max_weight_clipped, 2)}`} />
            <SmallStat label="Weight p50" value={formatFixed(report.ope.support.weight_q50, 3)} />
            <SmallStat label="Weight p95" value={formatFixed(report.ope.support.weight_q95, 3)} />
            <SmallStat label="Weight p99" value={formatFixed(report.ope.support.weight_q99, 3)} />
            <SmallStat label="Action coverage" value={formatFixed(report.ope.support.action_coverage, 3)} />
            <SmallStat label="Mean action match" value={formatFixed(report.ope.support.mean_action_match, 3)} />
          </div>
        </div>
      ) : null}

      {report.ope.segments && report.ope.segments.length > 0 ? (
        <div className="mt-4 border-y border-line py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-body">Segment diagnostics</span>
            <span className="text-[11.5px] text-faint">
              {report.ope.segments.length} segments · gate {report.gate.checks.some((c) => c.name === "segment_safety") ? (report.gate.checks.find((c) => c.name === "segment_safety")?.passed ? "passed" : "blocked") : "not enabled"}
            </span>
          </div>
          <div className="mt-2 divide-y divide-line">
            {report.ope.segments.map((segment) => (
              <div key={segment.segment} className="py-1.5 font-mono text-[11px] text-muted">
                <span className="text-body">{segment.segment}</span> · n {segment.n}
                {segment.eligible_for_gate ? "" : " (below gate size)"} · DRos {formatFixed(segment.dros, 4)}
                {segment.paired_dros_difference === null ? "" : ` · paired diff ${formatFixed(segment.paired_dros_difference, 4)}`}
                {" "}· ESS/n {formatFixed(segment.ess_fraction, 3)} · overlap {formatFixed(segment.overlap_fraction, 3)}
              </div>
            ))}
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-faint">
            Segment rows are point estimates with diagnostics, not per-segment confidence intervals. When a max segment
            regression is set, every supplied segment must meet the minimum row count and keep paired DRos difference at or
            above the negative threshold; missing or undersized segments fail closed. Segment estimates are point diagnostics;
            with clusters, rows are reweighted within each segment.
          </p>
        </div>
      ) : null}

      {report.ope.sensitivity ? (
        <details className="mt-4 border-y border-line py-3.5">
          <summary className="cursor-pointer text-xs font-medium text-body">
            Clipping and shrinkage sensitivity (direct method {formatFixed(report.ope.sensitivity.direct_method, 4)})
          </summary>
          <div className="mt-3 grid gap-3 lg:grid-cols-2">
            <div>
              <div className="label">Clipping floor → DR / DRos</div>
              <div className="space-y-1 font-mono text-[11px] text-muted">
                {report.ope.sensitivity.clipping.map((row) => (
                  <div key={row.clip_min}>
                    p ≥ {formatFixed(row.clip_min, 3)} · DR {formatFixed(row.dr, 4)} · DRos {formatFixed(row.dros, 4)}
                    {row.switch === undefined ? "" : ` · Switch ${formatFixed(row.switch, 4)}`}
                  </div>
                ))}
              </div>
            </div>
            <div>
              <div className="label">DRos shrinkage → value</div>
              <div className="space-y-1 font-mono text-[11px] text-muted">
                {report.ope.sensitivity.shrinkage.map((row) => (
                  <div key={row.shrinkage}>
                    λ {formatFixed(row.shrinkage, 1)} · DRos {formatFixed(row.dros, 4)}
                  </div>
                ))}
              </div>
            </div>
          </div>
          {report.ope.influence ? (
            <div className="mt-3">
              <div className="label">Most influential rows (share of absolute contribution)</div>
              <div className="grid gap-1 font-mono text-[11px] text-muted sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(report.ope.influence).map(([name, rows]) => (
                  <div key={name}>
                    {name.toUpperCase()} · {rows.length === 0 ? "—" : `#${rows[0].index} (${formatFixed(rows[0].abs_share * 100, 1)}%)`}
                  </div>
                ))}
              </div>
            </div>
          ) : null}
          <p className="mt-2 text-[11px] leading-relaxed text-faint">
            Sensitivity grids show bias/variance trade-offs. Large changes across clipping or shrinkage settings mean the
            estimate relies heavily on a few high-weight rows.
          </p>
        </details>
      ) : null}

      <div className="mt-5 grid gap-4 lg:grid-cols-2">
        <div>
          <div className="label">Promotion gate checks</div>
          <ul className="space-y-1.5">
            {report.gate.checks.map((check) => (
              <li key={check.name} className="flex items-start gap-2 rounded-md border border-line bg-sunken px-3 py-2 text-xs">
                <span className={check.passed ? "text-success" : "text-danger"}>{check.passed ? "✓" : "✕"}</span>
                <span className="min-w-0">
                  <span className="block font-medium text-body">{titleCase(check.name)}</span>
                  <span className="mt-0.5 block break-words text-[11px] text-faint">{check.detail}</span>
                </span>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <div className="label">Causal uplift</div>
          {report.causal ? (
            <div className="grid grid-cols-2 gap-2">
              <SmallStat label="ATE" value={formatFixed(report.causal.ate, 4)} />
              <SmallStat label="AUUC" value={formatFixed(report.causal.auuc, 4)} />
              <SmallStat label="Qini" value={report.causal.qini === undefined ? "Not reported" : formatFixed(report.causal.qini, 4)} />
              <SmallStat label="Placebo ATE" value={formatFixed(report.causal.placebo_ate, 4)} />
              <SmallStat label="RCC ATE" value={formatFixed(report.causal.random_common_cause_ate, 4)} />
              <SmallStat label="Subset ATE" value={formatFixed(report.causal.subset_ate, 4)} />
              <SmallStat label="Refuted OK" value={report.causal.refutation_passed ? "Yes" : "No"} />
            </div>
          ) : report.refutations ? (
            <div className="space-y-2 text-xs">
              <RefutationRow label="Placebo" passed={report.refutations.placebo_passed} />
              <RefutationRow label="Random common cause" passed={report.refutations.rcc_passed} />
              <RefutationRow label="80% subset stability" passed={report.refutations.subset_passed} />
              <p className="text-[11px] leading-relaxed text-faint">
                Refutations were supplied with this request. Send <span className="mono">causal_data</span> to run DML
                and refutations server-side; computed results override supplied values.
              </p>
            </div>
          ) : (
            <EmptyState title="No causal refutation data">
              This evaluation did not include causal data or refutation booleans. The gate fails closed.
            </EmptyState>
          )}
        </div>
      </div>
      <div className="mt-4 flex flex-wrap gap-2 text-[11px] text-faint">
        <span>ECE used by gate: {report.ece === null ? "not provided" : formatFixed(report.ece, 4)}</span>
        <span>·</span>
        <span>threshold {formatFixed(report.ece_threshold, 4)}</span>
        <span>·</span>
        <span>seed {report.ope.seed}</span>
        {report.input_digest ? (
          <>
            <span>·</span>
            <span className="mono">input {report.input_digest.slice(0, 12)}</span>
          </>
        ) : null}
        {report.serving_artifact_digest ? (
          <>
            <span>·</span>
            <span className="mono">artifact {report.serving_artifact_digest.slice(0, 12)}</span>
          </>
        ) : null}
      </div>
    </Card>
  );
}

function SlateResultPanel({ result }: { result: SlateOpeResult }) {
  const estimators = Object.entries(result.estimators);
  return (
    <div className="space-y-3 border-y border-line py-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-medium text-body">Slate OPE result</span>
        <span className="num text-[11.5px] text-faint">{result.slate_count} slates × {result.slate_length} slots</span>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-faint">
        <span>{result.report_id}</span>
        <span>audit {result.audit_id}</span>
        <span>bootstrap {result.n_bootstrap} · {formatFixed(result.confidence * 100, 0)}%</span>
        <span>seed {result.seed}</span>
      </div>
      {result.warnings.length > 0 ? (
        <Notice tone="amber" title="Slate OPE warnings">
          {result.warnings.join(" · ")}
        </Notice>
      ) : null}
      <div className="divide-y divide-line">
        {estimators.map(([name, est]) => (
          <div key={name} className="py-2.5 first:pt-0 last:pb-0">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="text-xs font-medium text-body">{name.toUpperCase()}</span>
              <span className="mono text-xs text-body">
                {formatFixed(est.value, 4)}{" "}
                <span className="text-faint">[{formatFixed(est.ci_lower, 4)}, {formatFixed(est.ci_upper, 4)}]</span>
              </span>
            </div>
            <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-faint">
              <span>σ {formatFixed(est.std, 4)}</span>
              <span>ESS {formatNumber(est.ess, 1)}</span>
              <span>ESS fraction {formatFixed(est.ess_fraction, 4)}</span>
              <span>max weight {formatFixed(est.max_weight, 2)}</span>
              {est.weights_clipped ? <span className="text-warning">weights clipped</span> : null}
            </div>
          </div>
        ))}
      </div>
      <div className="text-[11px] leading-relaxed text-faint">
        Advisory only: slate estimates do not authorize rollout. Input digest <span className="mono">{result.input_digest.slice(0, 12)}</span> · evaluator {result.evaluator_version}.
      </div>
      <details className="text-[11px] text-faint">
        <summary className="cursor-pointer text-muted">Assumptions</summary>
        <ul className="mt-2 list-disc space-y-1 pl-4">
          {result.assumptions.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

function CiRow({
  label,
  est,
  scale,
}: {
  label: string;
  est: Estimator;
  lo: number;
  hi: number;
  scale: (value: number) => string;
}) {
  return (
    <div className="py-2.5 first:pt-0 last:pb-0">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-body">{label}</span>
        <span className="mono text-xs text-body">
          {formatFixed(est.value, 4)}{" "}
          <span className="text-faint">[{formatFixed(est.ci_lower, 4)}, {formatFixed(est.ci_upper, 4)}]</span>{" "}
          <span className="text-faint">σ {formatFixed(est.std, 4)}</span>
        </span>
      </div>
      <div className="relative mt-2.5 h-2 bg-elevated">
        <div
          className="absolute top-0 h-2 bg-success/35"
          style={{ left: scale(est.ci_lower), width: `calc(${scale(est.ci_upper)} - ${scale(est.ci_lower)})` }}
        />
        <div
          className="absolute top-1/2 h-3.5 w-0.5 -translate-x-1/2 -translate-y-1/2 bg-accent"
          style={{ left: scale(est.value) }}
        />
      </div>
    </div>
  );
}

function RefutationRow({ label, passed }: { label: string; passed: boolean }) {
  return (
    <div className="flex items-center justify-between gap-3 py-2 first:pt-0 last:pb-0">
      <span className="text-body">{label}</span>
      <StatusText tone={passed ? "green" : "red"}>{passed ? "Passed" : "Failed"}</StatusText>
    </div>
  );
}
