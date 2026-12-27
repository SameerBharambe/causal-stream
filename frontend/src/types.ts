export type GateCheck = { name: string; passed: boolean; detail: string };
export type Gate = { passed: boolean; checks: GateCheck[]; failed_checks: string[] };

export type RolloutTransition = {
  from_stage: string;
  to_stage: string;
  timestamp: number;
  reason: string;
  actor: string;
  gate_passed: boolean | null;
};

export type TrafficHealth = {
  observed: { baseline: number; candidate: number; total: number };
  expected_candidate_fraction: number;
  expected: { baseline: number; candidate: number };
  p_value: number | null;
  threshold: number;
  underpowered: boolean;
  srm_detected: boolean;
  assignment: string;
};

export type Rollout = {
  stage: string;
  traffic_fraction: number;
  traffic_percent: number;
  baseline_policy: string;
  candidate_policy: string | null;
  next_stage: string | null;
  can_advance: boolean;
  history: RolloutTransition[];
  last_gate?: { passed: boolean; report_id?: string; timestamp?: number; failed_checks?: string[] } | null;
  rollout_gate_ready?: boolean;
  traffic_health?: TrafficHealth;
};

export type Policy = {
  name: string;
  uplift_lambda: number;
  mmr_diversity: number;
  top_k_retrieve: number;
};

export type PolicyVersion = {
  version_id: string;
  policy_name: string;
  role: "baseline" | "candidate";
  version_number: number;
  config: Policy;
  config_digest: string;
  artifact_digest: string | null;
  model_version: string;
  notes: string;
  created_at: number;
  created_by: string;
  status: "pending" | "approved" | "rejected";
  approved_at: number | null;
  approved_by: string | null;
  approval_note: string | null;
  version_digest: string;
};

export type PolicyApprovalResult = {
  version: PolicyVersion;
  current: PolicyVersion | null;
  approval_required: boolean;
  rollout: Rollout;
};

export type Estimator = {
  value: number;
  std: number;
  ci_lower: number;
  ci_upper: number;
  ess: number;
};

export type PairedComparison = {
  estimator: string;
  difference: number;
  std: number;
  ci_lower: number;
  ci_upper: number;
  baseline_value: number;
  paired: boolean;
  source: string;
};

export type SupportDiagnostics = {
  support_floor: number;
  action_coverage: number;
  mean_action_match: number;
  overlap_fraction: number;
  support_violations: number;
  support_violation_fraction: number;
  propensity_min: number;
  propensity_q05: number;
  propensity_q50: number;
  propensity_q95: number;
  propensity_max: number;
  max_weight_raw: number;
  max_weight_clipped: number;
  weight_q50: number;
  weight_q95: number;
  weight_q99: number;
};

export type SensitivityReport = {
  direct_method: number;
  clipping: { clip_min: number; dr: number; dros: number; switch?: number }[];
  shrinkage: { shrinkage: number; dros: number }[];
};

export type InfluenceRow = { index: number; contribution: number; abs_share: number };

export type SegmentDiagnostic = {
  segment: string;
  n: number;
  eligible_for_gate: boolean;
  ips: number;
  snips: number;
  dr: number;
  dros: number;
  switch: number;
  baseline_dros: number | null;
  paired_dros_difference: number | null;
  ess: number;
  ess_fraction: number;
  overlap_fraction: number;
  action_coverage: number;
  support_violations: number;
};

export type EvidenceExplanation = {
  evidence_source: string;
  evidence_source_label: string;
  tested: {
    estimand: string;
    estimators: string[];
    primary_estimator: string | null;
    primary_value: number | null;
    baseline_value: number | null;
    baseline_source: string | null;
  };
  data: {
    rows: number;
    clusters: number;
    n_bootstrap: number | null;
    evidence_source: string;
    origin_verified_by_server: boolean;
  };
  change: {
    delta: number | null;
    ci_lower: number | null;
    ci_upper: number | null;
    status: string;
    source: string | null;
    interpretation: string;
  };
  confidence: {
    level: number | null;
    ess: number | null;
    ess_fraction: number | null;
    overlap_fraction: number | null;
    warnings: string[];
    gate_passed: boolean;
    failed_checks: string[];
  };
  supports: string[];
  does_not_support: string[];
  assumptions: string[];
};

export type OpeReport = {
  report_id: string;
  tenant_id: string;
  timestamp: number;
  time: string;
  evidence_source?: "synthetic" | "retrospective" | "prospective" | "unspecified";
  explanation?: EvidenceExplanation;
  baseline_value: number | null;
  baseline_source?: string;
  audit_id?: number;
  input_digest?: string;
  evaluator_version?: string;
  serving_model?: string;
  model_version?: string;
  serving_artifact_digest?: string | null;
  rollout_stage?: string;
  policy_snapshot?: {
    baseline: Policy | null;
    candidate: Policy | null;
  };
  policy_versions?: {
    baseline: PolicyVersion | null;
    candidate: PolicyVersion | null;
  };
  approval_required?: boolean;
  min_ess?: number;
  min_ess_fraction?: number;
  max_segment_regression?: number | null;
  min_segment_size?: number;
  switch_threshold?: number;
  segments_supplied?: boolean;
  min_practical_gain?: number | null;
  min_overlap_fraction?: number;
  min_action_coverage?: number;
  ece: number | null;
  ece_threshold: number;
  ope: {
    n: number;
    n_clusters: number | null;
    estimators: Record<string, Estimator>;
    paired?: Record<string, PairedComparison>;
    support?: SupportDiagnostics;
    sensitivity?: SensitivityReport;
    influence?: Record<string, InfluenceRow[]>;
    segments?: SegmentDiagnostic[];
    n_comparisons?: number;
    baseline_source?: string;
    input_contract?: "two_model" | "legacy_single_model" | "mixed" | string;
    warnings?: string[];
    ess_fraction?: number;
    switch_threshold?: number;
    ess: number;
    network_interference_warning: boolean;
    off_diagonal_weight: number;
    cluster_aggregation_applied: boolean;
    n_bootstrap: number;
    confidence: number;
    seed: number;
  };
  gate: Gate;
  refutations_source?: "computed" | "caller" | null;
  refutations: { placebo_passed: boolean; rcc_passed: boolean; subset_passed: boolean } | null;
  position_bias?: {
    p_min: number;
    examination: number[];
    raw_ctr: number[];
    debiased_ctr: number[];
    ipw_weights: number[];
  } | null;
  causal: {
    ate: number;
    placebo_ate: number;
    random_common_cause_ate: number;
    subset_ate: number;
    refutation_passed: boolean;
    auuc: number;
    qini?: number;
  } | null;
};

export type Alert = {
  id?: string;
  timestamp?: number;
  time?: string;
  tenant_id?: string | null;
  code: string;
  severity: string;
  message: string;
  value?: unknown;
  threshold?: unknown;
};

export type LatencySnapshot = {
  count: number;
  p50_ms: number | null;
  p95_ms: number | null;
  p99_ms: number | null;
  max_ms: number | null;
};

export type DriftSnapshot = {
  samples: number;
  psi: number | null;
  ece: number | null;
  ctr: number | null;
  reference_ctr: number | null;
  latency_p50_ms: number | null;
  latency_p99_ms: number | null;
  alerts: Alert[];
  rollback_recommended: boolean;
};

export type FeatureContract = {
  name: string;
  version: string;
  schema: Record<string, string>;
  transform_spec: Record<string, unknown>;
  dependencies?: Record<string, unknown>;
  max_age_s: number | null;
  entity?: string;
  owner?: string | null;
  description?: string | null;
  missing_value_policy?: string;
  contract_hash: string;
  short_hash: string;
};

export type FeatureRegistry = {
  name: string;
  version: string;
  entity: string;
  owner: string | null;
  description: string | null;
  schema: Record<string, string>;
  max_age_s: number | null;
  missing_value_policy: string;
  contract_hash: string;
  short_hash: string;
  dependencies: Record<string, unknown>;
  features: { name: string; dtype: string; owner: string | null; missing_value_policy: string }[];
};

export type FeatureFreshness = {
  entities: number;
  records: number;
  fresh_entities: number;
  stale_entities: number;
  max_age_s: number | null;
  latest_event_ts: number | null;
  freshness_lag_s: number | null;
  oldest_entity_age_s: number | null;
  mean_entity_age_s: number | null;
  feature_missing_counts: Record<string, number>;
  feature_coverage: Record<string, number>;
  lineage: Record<string, unknown>;
};

export type IngestionEventLogStatus = {
  enabled: boolean;
  reason?: string;
  tenant_id?: string;
  event_count?: number;
  queue_depth?: number;
  backlog?: number;
  max_rows?: number;
  dead_letters_open?: number;
  accepted_total?: number;
  duplicates_total?: number;
  dead_lettered_total?: number;
  late_total?: number;
  watermark_ts?: number | null;
  max_ingested_at?: number | null;
  watermark_lag_s?: number | null;
  cursors?: Array<{
    consumer_name: string;
    last_event_ts: number | null;
    last_seq: number | null;
    updated_at: number;
  }>;
};

export type IngestionFeatureHistoryStatus = {
  enabled: boolean;
  reason?: string;
  tenant_id?: string;
  record_count?: number;
  entity_count?: number;
  feature_count?: number;
  max_records?: number;
  dead_letters_open?: number;
  accepted_total?: number;
  duplicates_total?: number;
  dead_lettered_total?: number;
  late_total?: number;
  watermark_ts?: number | null;
  max_ingested_at?: number | null;
  watermark_lag_s?: number | null;
};

export type IngestionOutcomeLogStatus = {
  enabled: boolean;
  reason?: string;
  tenant_id?: string;
  decision_count?: number;
  outcome_count?: number;
  dead_letters_open?: number;
  decisions_accepted_total?: number;
  decisions_duplicates_total?: number;
  decisions_dead_lettered_total?: number;
  outcomes_accepted_total?: number;
  outcomes_duplicates_total?: number;
  outcomes_dead_lettered_total?: number;
};

export type IngestionStatus = {
  tenant_id: string;
  event_log: IngestionEventLogStatus;
  feature_history: IngestionFeatureHistoryStatus;
  outcome_log?: IngestionOutcomeLogStatus;
};

export type DeadLetterEntry = {
  id: number;
  tenant_id: string;
  event_id?: string | null;
  entity_id?: string | null;
  feature_name?: string | null;
  outcome_id?: string | null;
  reason: string;
  raw_json: string;
  failed_at: number;
  replayed_at: number | null;
};

export type DeadLetterList = {
  tenant_id: string;
  scope: "events" | "features" | "outcomes";
  entries: DeadLetterEntry[];
  count: number;
};

export type DeadLetterReplayResult = {
  tenant_id: string;
  scope: "events" | "features" | "outcomes";
  replayed: number;
  failed: Array<{ id: string; reason: string }>;
  audit_id?: number;
};

export type DurableFeatureHistoryPoint = {
  value: unknown;
  event_ts: number;
  available_at: number;
  ingested_at: number;
  schema_version: number;
  seq: number;
};

export type DurableFeatureHistoryResponse = {
  tenant_id: string;
  entity_id: string;
  as_of_ts: number;
  knowledge_ts: number;
  features: Record<string, DurableFeatureHistoryPoint>;
  count: number;
  missing_feature_names: string[];
};

export type FeatureSnapshot = {
  tenant_id: string;
  contract: FeatureContract | null;
  stats: {
    entities: number;
    records: number;
    online_entities?: number;
    contract_hash?: string | null;
    contract_version?: string | null;
    max_age_s?: number | null;
    online_store?: string;
  };
  leakage_audit: {
    records_checked: number;
    violations: number;
    zero_leakage: boolean;
    invariant: string;
  };
  online_store_degraded: boolean;
  registry?: FeatureRegistry | null;
  freshness?: FeatureFreshness;
  watermark: string | null;
  watermark_event_ts?: number | null;
  watermark_lag_s?: number | null;
  watermark_lag_exceeded?: boolean;
  watermark_max_age_s?: number | null;
};

export type FeatureRead = {
  entity_id: string;
  as_of_ts: number;
  features: Record<string, number> | null;
  event_ts: number | null;
  age_s: number | null;
  status: string;
  degraded: boolean;
  contract_hash: string | null;
  reason: string | null;
  ingested_at?: number | null;
  available_at?: number | null;
  knowledge_ts?: number | null;
};

export type Overview = {
  tenant_id: string;
  name: string;
  region: string;
  status: string;
  catalog_size: number;
  active_rankers: Policy[];
  rollout: Rollout;
  usage: {
    period: string;
    rank_requests: number;
    ranked_items_served: number;
    events_ingested: number;
    ope_evaluations: number;
    feature_writes: number;
    fallback_serves: number;
    billable_units: number;
    monthly_event_quota: number;
    monthly_event_remaining: number;
  };
  requests_total: number;
  events_total: number;
  latency: LatencySnapshot;
  series: { time: string; bucket_start: number; requests: number; events: number }[];
  alerts: Alert[];
  kill_switch: { tenant_engaged: boolean; global_engaged: boolean; reason: string };
  incremental_lift: number | null;
  incremental_lift_estimator: string | null;
  incremental_lift_unit: string;
  last_ope: OpeReport | null;
  drift: DriftSnapshot;
  features: FeatureSnapshot;
  caller?: { key_id: string; scopes: string[]; can_admin: boolean; can_ope: boolean };
};

export type RankersSnapshot = {
  tenant_id: string;
  policies: Policy[];
  baseline_policy: string;
  candidate_policy: string | null;
  rollout: Rollout;
  catalog_size: number;
  embedding_dim: number | null;
  last_ope: OpeReport | null;
  approval_required?: boolean;
  policy_versions?: PolicyVersion[];
  current_policy_versions?: {
    baseline: PolicyVersion | null;
    candidate: PolicyVersion | null;
  };
};

export type SlateOpeEstimator = {
  value: number;
  std: number;
  ci_lower: number;
  ci_upper: number;
  ess: number;
  ess_fraction: number;
  max_weight: number;
  max_weight_raw: number;
  weights_clipped: boolean;
  top_slate_contributions: { slate_index: number; contribution: number; abs_share: number }[];
};

export type SlateOpeResult = {
  report_id: string;
  tenant_id: string;
  timestamp: number;
  time: string;
  estimator_type: "slate";
  slate_count: number;
  slate_length: number;
  available_estimators: string[];
  estimators: Record<string, SlateOpeEstimator>;
  n_bootstrap: number;
  confidence: number;
  seed: number;
  clip_min: number;
  clip_max: number | null;
  assumptions: string[];
  warnings: string[];
  input_digest: string;
  evaluator_version: string;
  approval_required: boolean;
  advisory_only: boolean;
  audit_id: number;
  policy_versions: { baseline: PolicyVersion | null; candidate: PolicyVersion | null };
};

export type ApiKeyRecord = {
  key_id: string;
  tenant_id: string;
  name: string;
  prefix: string;
  last4: string;
  scopes: string[];
  created_at: number;
  revoked_at: number | null;
  last_used_at: number | null;
  revoked: boolean;
};

export type RecommendationObjective = {
  primary: string;
  weights: Record<string, number>;
};

export type RecommendationConstraints = {
  exclude_categories?: string[];
  min_price?: number;
  max_price?: number;
  sponsored_cap?: number;
  max_per_category?: number;
};

export type RecommendationRerankPolicy = "suppress_recent" | "suppress_consumed" | "decay" | "allow";

export type RecommendationRerankConfig = {
  diversity_weight?: number;
  novelty_weight?: number;
  freshness_weight?: number;
  repetition_policy?: RecommendationRerankPolicy;
  repetition_penalty?: number;
  repetition_decay_half_life_s?: number;
};

export type RecommendationTemplate = {
  template_id: string;
  name: string;
  description: string;
  use_case?: string;
  // The API may return a nested {primary, weights} objective or the template's
  // flat weight map. The Studio normalizes both shapes before rendering.
  objective: RecommendationObjective | Record<string, number | string>;
  k?: number;
  top_k_retrieve?: number;
  personalization_mode?: string;
  rerank?: Record<string, unknown>;
  hard_constraints?: Record<string, unknown>;
  default_constraints?: RecommendationConstraints | Record<string, unknown>;
};

export type RecommendationExperience = {
  experience_id: string;
  name: string;
  template_id: string;
  status: string;
  version: number;
  config: Record<string, unknown>;
  created_at: number;
  updated_at: number;
};

export type RecommendationWorkflowStep = {
  step: string;
  title: string;
  status: "complete" | "action_required" | "pending";
  detail: string;
};

export type RecommendationQualityMetrics = {
  recall_at_k?: number | null;
  precision_at_k?: number | null;
  hit_rate_at_k?: number | null;
  ndcg_at_k?: number | null;
  mrr?: number | null;
  map?: number | null;
  catalog_coverage?: number | null;
  user_coverage?: number | null;
  diversity?: number | null;
  novelty?: number | null;
  serendipity?: number | null;
  popularity_bias?: number | null;
  repetition?: number | null;
  long_tail_exposure?: number | null;
  freshness?: number | null;
  calibration_ece?: number | null;
  log_loss?: number | null;
  brier?: number | null;
  auc?: number | null;
};

export type RecommendationBaselines = {
  popularity_ndcg_at_k?: number | null;
  cosine_ndcg_at_k?: number | null;
  [key: string]: number | null | undefined;
};

export type RecommendationRetrievalMetrics = {
  recall_at_k?: number | null;
  precision_at_k?: number | null;
  hit_rate_at_k?: number | null;
  candidate_coverage?: number | null;
};

export type RecommendationBusinessMetrics = {
  impressions: number;
  clicks: number;
  conversions: number;
  revenue: number;
  ctr: number | null;
  conversion_rate: number | null;
  note: string;
};

export type RecommendationQuality = {
  evaluated: boolean;
  metrics: RecommendationQualityMetrics;
  baselines?: RecommendationBaselines;
  retrieval?: RecommendationRetrievalMetrics;
  business?: RecommendationBusinessMetrics;
};

export type RecommendationFunnelStep = { stage: string; count: number };
export type RecommendationSourceContribution = {
  source: string;
  candidates: number;
  selected: number;
  share: number;
};

export type RecommendationModelInfo = {
  version: string;
  serving_artifact_digest: string | null;
  policy_version_id: string | null;
  policy_name: string | null;
};

export type RecommendationsOverview = {
  templates: RecommendationTemplate[];
  experiences: RecommendationExperience[];
  active_experience: RecommendationExperience | null;
  catalog: { items: number; categories: number; cold_start_candidates: number };
  workflow: RecommendationWorkflowStep[];
  quality: RecommendationQuality;
  funnel: RecommendationFunnelStep[];
  candidate_sources: RecommendationSourceContribution[];
  personalization_modes: string[];
  model: RecommendationModelInfo;
  generated_at: number;
};

export type RecommendationCreatePayload = {
  name: string;
  template_id: string;
  k: number;
  objective?: RecommendationObjective;
  constraints?: RecommendationConstraints;
  rerank?: RecommendationRerankConfig;
};

export type RecommendationPreviewPayload = {
  experience_id?: string;
  user_id: string;
  session_id?: string;
  context_features?: Record<string, number>;
  k?: number;
  exclude_item_ids?: number[];
};

export type RecommendationPreviewItem = {
  item_id: number;
  rank: number;
  score: number;
  score_components: Record<string, number>;
  source: string;
  explanation: string;
  categories: string[];
  price: number | null;
  sponsored: boolean;
};

export type RecommendationPreviewResult = {
  request_id: string;
  experience_id: string | null;
  items: RecommendationPreviewItem[];
  source_contributions: RecommendationSourceContribution[];
  funnel: RecommendationFunnelStep[];
  latency_ms: number;
  model: RecommendationModelInfo;
  fallback: boolean;
  constraints_applied: string[];
};

export type RecommendationEvaluatePayload = {
  experience_id?: string;
  k?: number;
  max_users?: number;
};

export type RecommendationEvaluationResult = {
  report_id: string;
  status: string;
  quality: RecommendationQuality;
  business: RecommendationBusinessMetrics;
  assumptions: string[];
  limitations: string[];
  generated_at: number;
};

export type MethodSpec = {
  id: string;
  name: string;
  family: string;
  status: string;
  task_compatibility: string[];
  dataset_compatibility: string[];
  input_schema: string;
  feature_requirements: string;
  training_interface: string;
  inference_interface: string;
  evaluation_protocol: string;
  hardware: string;
  latency_profile: string;
  memory_profile: string;
  artifact_version: string;
  dependencies: string[];
  license: string;
  reproduction_status: string;
  evidence: string[];
  limitations: string;
};

export type MethodsSnapshot = {
  summary: {
    total: number;
    by_family: Record<string, number>;
    by_status: Record<string, number>;
    status_definitions: Record<string, string>;
  };
  filters: { family: string | null; status: string | null };
  methods: MethodSpec[];
  backend_availability: { exact_numpy: boolean; faiss: boolean };
  ops_visibility?: string;
  note: string;
};

export type RetrievalDiagnostics = {
  tenant_id: string;
  catalog_items: number;
  embedding_dim: number | null;
  configured_backend: string;
  faiss_available: boolean;
  retrieval_index_configured: boolean;
  retrieval_index: {
    format: string;
    version: string;
    backend: string;
    n_items: number;
    item_item_edges: number;
    transition_edges: number;
    built_at: number | null;
    age_seconds: number | null;
    source_sha256: string | null;
    metadata: Record<string, unknown>;
  } | null;
  repetition_policies: string[];
  note: string;
};
