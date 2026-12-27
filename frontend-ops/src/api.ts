export type OpsConnection = {
  baseUrl: string;
  opsKey: string;
  totp: string;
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

export function opsHeaders(conn: OpsConnection, extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = { "X-Ops-Key": conn.opsKey, ...extra };
  if (conn.totp.trim()) headers["X-Ops-TOTP"] = conn.totp.trim();
  return headers;
}

export async function opsFetch<T>(
  conn: OpsConnection,
  path: string,
  options: { method?: string; body?: unknown; signal?: AbortSignal } = {},
): Promise<T> {
  const headers = opsHeaders(conn, options.body !== undefined ? { "Content-Type": "application/json" } : {});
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
    throw new ApiError(0, "Cannot reach the CausalStream Ops API. Check the URL and that the server is running.");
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
    }
    throw new ApiError(response.status, detail);
  }
  return data as T;
}

export async function opsDownload(
  conn: OpsConnection,
  path: string,
): Promise<{ blob: Blob; filename: string }> {
  let response: Response;
  try {
    response = await fetch(joinUrl(conn.baseUrl, path), { headers: opsHeaders(conn) });
  } catch {
    throw new ApiError(0, "Cannot reach the CausalStream Ops API for export.");
  }
  if (!response.ok) {
    let detail = `Export failed with HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep status text
    }
    throw new ApiError(response.status, detail);
  }
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const match = disposition.match(/filename="([^"]+)"/);
  return { blob: await response.blob(), filename: match?.[1] ?? "causalstream-audit-export" };
}

export async function checkOpsHealth(baseUrl: string, signal?: AbortSignal): Promise<void> {
  const response = await fetch(joinUrl(baseUrl, "/healthz"), { signal });
  if (!response.ok) throw new ApiError(response.status, `Ops health check returned HTTP ${response.status}`);
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return "Unexpected error";
}
