import { useState, type FormEvent } from "react";
import { checkHealth, errorMessage } from "../api";
import { BrandLockup, ThemeToggle } from "./Brand";
import type { Theme } from "../theme";

type ConnectState = "not_connected" | "checking" | "connected";

const CAPABILITIES: Array<[string, string]> = [
  [
    "Point-in-time features",
    "Check contracts, freshness, schema consistency and leakage audits against the live serving data.",
  ],
  [
    "Recommendation quality",
    "Inspect candidate sources, preview ranked slates and compare relevance, calibration and coverage.",
  ],
  [
    "Paired off-policy evaluation",
    "Review DR-OPE, DRos, support, refutations and calibration before a policy can advance.",
  ],
  [
    "Guarded rollout",
    "Follow shadow, canary and production stages with a fresh gate for every traffic step.",
  ],
];

export function ConnectScreen({
  onConnect,
  theme,
  onToggleTheme,
}: {
  onConnect: (baseUrl: string, apiKey: string) => void;
  theme: Theme;
  onToggleTheme: () => void;
}) {
  const [baseUrl, setBaseUrl] = useState("/api");
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [state, setState] = useState<ConnectState>("not_connected");

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!apiKey.trim()) {
      setError("Enter a tenant API key to connect.");
      return;
    }
    setState("checking");
    setError(null);
    try {
      const normalized = baseUrl.trim().replace(/\/+$/, "") || "/api";
      const key = apiKey.trim();
      await checkHealth(normalized);
      // Validate the key against the customer API before storing anything.
      const response = await fetch(`${normalized}/v1/overview`, { headers: { "X-API-Key": key } });
      if (!response.ok) {
        let detail = `Request failed with HTTP ${response.status}`;
        try {
          const body = (await response.json()) as { detail?: unknown };
          if (typeof body.detail === "string" && body.detail) detail = body.detail;
        } catch {
          // keep the HTTP status text
        }
        throw new Error(detail);
      }
      setState("connected");
      // Keep the success state visible briefly before the workspace opens.
      await new Promise((resolve) => window.setTimeout(resolve, 500));
      onConnect(normalized, key);
    } catch (err) {
      setState("not_connected");
      setError(errorMessage(err));
    }
  }

  const busy = state === "checking";

  return (
    <div className="flex min-h-screen flex-col bg-canvas">
      <a href="#studio-connect-main" className="skip-link">
        Skip to main content
      </a>
      <header className="border-b border-line">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between gap-4 px-5 py-4 sm:px-8">
          <BrandLockup product="Studio" />
          <div className="flex items-center gap-3">
            <span className="hidden text-[11.5px] text-faint sm:inline">Customer workspace</span>
            <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          </div>
        </div>
      </header>

      <main
        id="studio-connect-main"
        tabIndex={-1}
        className="mx-auto grid w-full max-w-6xl flex-1 items-start gap-8 px-5 pb-10 pt-6 sm:px-8 lg:grid-cols-[minmax(0,1fr)_430px] lg:gap-14 lg:pt-10"
      >
        <section className="order-2 min-w-0 lg:order-1" aria-labelledby="studio-connect-title">
          <h1
            id="studio-connect-title"
            className="max-w-xl text-[28px] font-semibold leading-[1.14] tracking-[-0.03em] text-strong sm:text-[34px]"
          >
            Inspect ranking decisions before they reach traffic.
          </h1>
          <p className="mt-3 max-w-lg text-[13.5px] leading-relaxed text-muted">
            Connect your workspace to inspect features, recommendation quality, policy evidence and rollout state in
            one place.
          </p>

          <dl className="mt-8 border-t border-line">
            {CAPABILITIES.map(([term, detail]) => (
              <div
                key={term}
                className="grid gap-1 border-b border-line py-3.5 sm:grid-cols-[160px_minmax(0,1fr)] sm:gap-5"
              >
                <dt className="text-[12.5px] font-semibold text-strong">{term}</dt>
                <dd className="text-[12px] leading-relaxed text-muted">{detail}</dd>
              </div>
            ))}
          </dl>

          <p className="mt-6 max-w-lg text-[11.5px] leading-relaxed text-faint">
            This workspace reads live API data only. Nothing is shown until a workspace is connected.
          </p>
        </section>

        <section
          className="order-1 min-w-0 border-t-2 border-accent bg-surface p-5 sm:p-6 lg:order-2 lg:border lg:border-line lg:border-t-2 lg:border-t-accent"
          aria-labelledby="connect-heading"
        >
          <div className="flex items-center justify-between gap-3">
            <span
              className={`inline-flex items-center gap-2 text-[11.5px] font-medium ${
                state === "connected" ? "text-success" : "text-muted"
              }`}
            >
              <span
                className={`status-dot ${state === "connected" ? "bg-success" : busy ? "bg-warning" : "bg-faint"}`}
                aria-hidden="true"
              />
              {state === "connected" ? "Workspace connected" : busy ? "Checking connection" : "Not connected"}
            </span>
            <span className="text-[11px] text-faint">Studio</span>
          </div>

          <h2 id="connect-heading" className="mt-4 text-[21px] font-semibold leading-tight tracking-[-0.02em] text-strong">
            Connect your CausalStream workspace
          </h2>
          <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
            Connect your API to start exploring your features, recommendations and experiments.
          </p>

          <form className="mt-5 space-y-4" onSubmit={handleSubmit} noValidate>
            <div>
              <label className="label" htmlFor="studio-base-url">
                API base URL
              </label>
              <input
                id="studio-base-url"
                className="input mono"
                value={baseUrl}
                onChange={(event) => setBaseUrl(event.target.value)}
                placeholder="/api or https://api.example.com"
                autoComplete="url"
                disabled={busy || state === "connected"}
                aria-describedby="studio-base-url-hint"
              />
              <p id="studio-base-url-hint" className="field-hint">
                Use <span className="mono">/api</span> with the local proxy, or your workspace API URL.
              </p>
            </div>

            <div>
              <label className="label" htmlFor="studio-api-key">
                Tenant API key
              </label>
              <div className="relative">
                <input
                  id="studio-api-key"
                  className="input mono pr-16"
                  type={showKey ? "text" : "password"}
                  value={apiKey}
                  onChange={(event) => setApiKey(event.target.value)}
                  placeholder="cs_live_…"
                  autoComplete="off"
                  spellCheck={false}
                  disabled={busy || state === "connected"}
                  aria-describedby="studio-api-key-hint"
                />
                <button
                  type="button"
                  className="btn-quiet absolute inset-y-0 right-1 my-auto !min-h-6 !px-2 !text-[11px]"
                  onClick={() => setShowKey((visible) => !visible)}
                  aria-label={showKey ? "Hide API key" : "Show API key"}
                  disabled={busy || state === "connected"}
                >
                  {showKey ? "Hide" : "Show"}
                </button>
              </div>
              <p id="studio-api-key-hint" className="field-hint">
                Kept in this tab&apos;s session storage and sent only to your API.
              </p>
            </div>

            {error ? (
              <div className="border-l-2 border-danger bg-danger/10 px-3 py-2.5" role="alert">
                <div className="text-[12.5px] font-medium text-danger">Connection failed</div>
                <div className="mt-0.5 text-[12px] leading-relaxed text-danger/90">{error}</div>
              </div>
            ) : null}

            {state === "connected" ? (
              <div
                className="flex items-center gap-2 border-l-2 border-success bg-success/10 px-3 py-2.5 text-[12.5px] text-success"
                role="status"
              >
                <span className="status-dot bg-success" aria-hidden="true" />
                Workspace connected
              </div>
            ) : null}

            <div className="space-y-2 pt-1">
              <button type="submit" className="btn-primary w-full" disabled={busy || state === "connected"}>
                {busy ? "Checking connection…" : state === "connected" ? "Workspace connected" : "Connect workspace"}
              </button>
              <button
                type="button"
                className="btn-quiet w-full"
                onClick={() => setShowGuide((open) => !open)}
                aria-expanded={showGuide}
                aria-controls="studio-setup-guide"
              >
                {showGuide ? "Hide API setup guide" : "View API setup guide"}
              </button>
            </div>
          </form>

          {showGuide ? (
            <div id="studio-setup-guide" className="mt-4 border-t border-line pt-4" role="region" aria-label="API setup guide">
              <ol className="space-y-2.5 text-[12px] leading-relaxed text-muted">
                <li className="flex gap-2.5">
                  <span className="mono mt-0.5 text-[10.5px] text-faint">1.</span>
                  <span>
                    Point Studio at your customer API. With the local dev proxy, keep <span className="mono">/api</span>.
                  </span>
                </li>
                <li className="flex gap-2.5">
                  <span className="mono mt-0.5 text-[10.5px] text-faint">2.</span>
                  <span>
                    Use a tenant API key with the scopes you need. An admin can create one in{" "}
                    <span className="text-body">Rollout &amp; API Keys</span>.
                  </span>
                </li>
                <li className="flex gap-2.5">
                  <span className="mono mt-0.5 text-[10.5px] text-faint">3.</span>
                  <span>Paste the key above and connect. Read-only keys can inspect every view but cannot change data.</span>
                </li>
              </ol>
              <pre className="code-surface mt-3">curl -H &quot;X-API-Key: $CS_API_KEY&quot; \
  &quot;$CS_API_URL/v1/overview&quot;</pre>
            </div>
          ) : null}
        </section>
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto flex w-full max-w-6xl flex-wrap items-center justify-between gap-2 px-5 py-3.5 text-[11px] text-faint sm:px-8">
          <span>Customer workspace · CausalStream Studio</span>
          <span>Staff operations use the separate CausalStream Ops console.</span>
        </div>
      </footer>
    </div>
  );
}
