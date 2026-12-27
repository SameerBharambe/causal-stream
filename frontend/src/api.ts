import type {
  RecommendationCreatePayload,
  RecommendationEvaluatePayload,
  RecommendationEvaluationResult,
  RecommendationExperience,
  RecommendationPreviewPayload,
  RecommendationPreviewResult,
  RecommendationsOverview,
} from "./types";

export type Connection = {
  baseUrl: string;
  apiKey: string;
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function joinUrl(baseUrl: string, path: string): string {
  const base = baseUrl.replace(/\/+$/, "");
  if (/^https?:\/\//.test(path)) return path;
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}

export async function apiFetch<T>(
  conn: Connection,
  path: string,
  options: { method?: string; body?: unknown; signal?: AbortSignal } = {},
): Promise<T> {
  const headers: Record<string, string> = { "X-API-Key": conn.apiKey };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  let response: Response;
  try {
    response = await fetch(joinUrl(conn.baseUrl, path), {
      method: options.method ?? "GET",
      headers,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      signal: options.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "Cannot reach the CausalStream API. Check the API URL and that the server is running.");
  }
  const text = await response.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!response.ok) {
    let detail = `Request failed with HTTP ${response.status}`;
    if (data && typeof data === "object" && "detail" in data) {
      const raw = (data as { detail: unknown }).detail;
      detail = typeof raw === "string" ? raw : JSON.stringify(raw);
    } else if (typeof data === "string" && data.trim()) {
      detail = data;
    }
    throw new ApiError(response.status, detail);
  }
  return data as T;
}

export async function apiFetchText(conn: Connection, path: string): Promise<string> {
  let response: Response;
  try {
    response = await fetch(joinUrl(conn.baseUrl, path), { headers: { "X-API-Key": conn.apiKey } });
  } catch {
    throw new ApiError(0, "Cannot reach the CausalStream API. Check that the server is running.");
  }
  const text = await response.text();
  if (!response.ok) {
    let detail = `Request failed with HTTP ${response.status}`;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown };
      if (typeof parsed.detail === "string") detail = parsed.detail;
    } catch {
      if (text.trim()) detail = text;
    }
    throw new ApiError(response.status, detail);
  }
  return text;
}

export async function checkHealth(baseUrl: string, signal?: AbortSignal): Promise<{ status: string; version: string }> {
  const response = await fetch(joinUrl(baseUrl, "/healthz"), { signal });
  if (!response.ok) throw new ApiError(response.status, `Health check returned HTTP ${response.status}`);
  return (await response.json()) as { status: string; version: string };
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return "Unexpected error";
}

export function fetchRecommendationsOverview(
  conn: Connection,
  signal?: AbortSignal,
): Promise<RecommendationsOverview> {
  return apiFetch<RecommendationsOverview>(conn, "/v1/recommendations/overview", { signal });
}

export function createRecommendationExperience(
  conn: Connection,
  payload: RecommendationCreatePayload,
): Promise<{ experience: RecommendationExperience }> {
  return apiFetch(conn, "/v1/recommendations/experiences", { method: "POST", body: payload });
}

export function previewRecommendation(
  conn: Connection,
  payload: RecommendationPreviewPayload,
): Promise<RecommendationPreviewResult> {
  return apiFetch(conn, "/v1/recommendations/preview", { method: "POST", body: payload });
}

export function evaluateRecommendations(
  conn: Connection,
  payload: RecommendationEvaluatePayload,
): Promise<RecommendationEvaluationResult> {
  return apiFetch(conn, "/v1/recommendations/evaluate", { method: "POST", body: payload });
}
