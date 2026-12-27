export type OpsAlert = {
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

export type Latency = {
  count: number;
  p50_ms: number | null;
  p95_ms: number | null;
  p99_ms: number | null;
  max_ms: number | null;
};

export type EngineStream = {
  native_cpp_loaded: boolean;
  engine: string;
  ring_capacity: number;
  queue_depth: number;
  handoff_mode: string;
  processed_events: number;
  dropped_events: number;
  drop_rate: number;
  last_event_ts: number | null;
  lag_s: number | null;
};

export type TrafficHealth = {
  observed: { baseline: number; candidate: number; total: number };
  expected_candidate_fraction: number;
  expected: { baseline: number; candidate: number };
  p_value: number | null;
  threshold: number;
  underpowered: boolean;
  srm_detected: boolean;
};

export type AuditIntegrity = {
  valid: boolean;
  source: string;
  persisted: boolean;
  path: string | null;
  checked: number;
  errors: string[];
  write_errors: number;
  entries_in_memory: number;
  tenant_audit_rls_enabled?: boolean;
  tenant_audit_rls_backend?: string | null;
  tenant_audit_write_errors?: number;
  tenant_audit_outbox_enabled?: boolean;
  tenant_audit_outbox_durable?: boolean;
  tenant_audit_outbox_pending?: number;
  tenant_audit_outbox_dead?: number;
  tenant_audit_outbox_delivered?: number;
  tenant_audit_outbox_retries?: number;
  tenant_audit_unpersisted?: number;
  tenant_audit_ok?: boolean;
};

export type OpsTelemetry = {
  otel_api_available: boolean;
  otel_import_error: string | null;
  tracer_available: boolean;
  recording: boolean;
  tracer_override: boolean;
  meter_override: boolean;
  registered_counters: number;
  spans_started: number;
  spans_errored: number;
  counters_recorded: number;
};

export type RolloutRow = {
  tenant_id: string;
  stage: string;
  candidate_policy: string | null;
  last_gate: Record<string, unknown> | null;
  kill_switch: boolean;
  traffic_health: TrafficHealth;
};

export type OpsHealth = {
  service: string;
  status: string;
  time: string;
  uptime_s: number;
  global_kill_switch: { engaged: boolean; reason: string };
  tenants: { total: number; active: number; suspended: number };
  rollouts: { by_stage: Record<string, number>; rows: RolloutRow[] };
  traffic: { requests_total: number; errors_total: number };
  latency: Latency;
  stream: EngineStream;
  alerts: OpsAlert[];
  audit_entries: number;
  audit_integrity: AuditIntegrity;
  telemetry?: OpsTelemetry;
  uptime_note: string;
};

export type Usage = {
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

export type OpsTenant = {
  tenant_id: string;
  name: string;
  region: string;
  status: string;
  qps_limit: number;
  monthly_event_quota: number;
  storage_mb: number;
  catalog_size: number;
  usage: Usage;
  rollout: {
    stage: string;
    traffic_percent: number;
    candidate_policy: string | null;
    baseline_policy: string;
    [key: string]: unknown;
  };
  last_gate: Record<string, unknown> | null;
  kill_switch: boolean;
  kill_switch_reason: string;
  keys: number;
  feature_contract: string | null;
  drift: Record<string, unknown>;
};

export type OpsTenantsResponse = { tenants: OpsTenant[]; total: number };

export type AuditEntry = {
  id: number;
  timestamp: number;
  time: string;
  actor: string;
  action: string;
  tenant_id: string | null;
  resource: string | null;
  detail: unknown;
  ip: string | null;
  prev_hash?: string;
  entry_hash?: string;
};

export type AuditResponse = { entries: AuditEntry[]; count: number; format: string };

export type OpsMethodSummary = {
  total: number;
  by_family: Record<string, number>;
  by_status: Record<string, number>;
  status_definitions: Record<string, string>;
};

export type OpsMethodSpec = {
  id: string;
  name: string;
  family: string;
  status: string;
  dependencies: string[];
  license: string;
  reproduction_status: string;
  limitations: string;
};

export type OpsMethodsResponse = {
  summary: OpsMethodSummary;
  methods: OpsMethodSpec[];
  backend_availability: { exact_numpy: boolean; faiss: boolean };
  ops_visibility?: string;
  note: string;
};

export type OpsIngestionTenant = {
  tenant_id: string;
  event_log_enabled: boolean;
  event_log_reason: string | null;
  event_count: number | null;
  queue_depth: number | null;
  accepted_total: number | null;
  duplicates_total: number | null;
  dead_lettered_total: number | null;
  late_total: number | null;
  dead_letters_open: number | null;
  watermark_ts: number | null;
  watermark_lag_s: number | null;
  consumers: number;
  feature_history_enabled: boolean;
  feature_history_reason: string | null;
  feature_records: number | null;
  feature_entities: number | null;
  feature_names: number | null;
  feature_dead_letters_open: number | null;
  feature_watermark_lag_s: number | null;
};

export type OpsIngestionResponse = {
  tenants: OpsIngestionTenant[];
  total: number;
  durable_event_log_configured: boolean;
  durable_feature_history_configured: boolean;
  totals: { events_stored: number; dead_letters_open: number; feature_records: number };
  note: string;
};

export type OpsDeadLetterEntry = {
  id: number;
  tenant_id: string;
  event_id?: string | null;
  entity_id?: string | null;
  feature_name?: string | null;
  reason: string;
  raw_json: string;
  failed_at: number;
  replayed_at: number | null;
};

export type OpsDeadLetterList = {
  tenant_id: string;
  scope: "events" | "features";
  entries: OpsDeadLetterEntry[];
  count: number;
};

export type OpsDeadLetterReplayResult = {
  tenant_id: string;
  scope: "events" | "features";
  replayed: number;
  failed: Array<{ id: string; reason: string }>;
  audit_id?: number;
};

export type OpsRetrievalResponse = {
  tenants: Array<{
    tenant_id: string;
    catalog_items: number;
    configured_backend: string;
    retrieval_index_configured: boolean;
    index_version: string | null;
    index_backend: string | null;
    age_seconds: number | null;
    item_item_edges: number | null;
  }>;
  total: number;
  faiss_available: boolean;
  indexes_configured: number;
  note: string;
};
