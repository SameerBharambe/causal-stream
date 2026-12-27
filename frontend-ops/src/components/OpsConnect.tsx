import { useState, type FormEvent } from "react";
import { checkOpsHealth, errorMessage, opsFetch, type OpsConnection } from "../api";
import type { OpsHealth } from "../types";
import type { Theme } from "../theme";
import { BrandLockup, ThemeToggle } from "./Brand";

const STAFF_NOTES: Array<[string, string]> = [
  ["Cross-tenant reads are audited", "Every staff read and mutation is recorded in the audit chain with actor and resource."],
  ["Credentials stay in this tab", "The ops key and TOTP code live in session storage and go only to the Ops API."],
  ["SSO or passkeys sit in front", "Deploy Ops behind an identity-aware proxy when enterprise single sign-on is required."],
];

export function OpsConnect({
  onConnect,
  theme,
  onToggleTheme,
}: {
  onConnect: (conn: OpsConnection) => void;
  theme: Theme;
  onToggleTheme: () => void;
}) {
  const [baseUrl, setBaseUrl] = useState("/ops-api");
  const [opsKey, setOpsKey] = useState("");
  const [totp, setTotp] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!opsKey.trim()) {
      setError("Enter the ops API key configured on the server.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const normalized = baseUrl.trim().replace(/\/+$/, "") || "/ops-api";
      await checkOpsHealth(normalized);
      const next: OpsConnection = { baseUrl: normalized, opsKey: opsKey.trim(), totp: totp.trim() };
      // Verify both the key and the optional TOTP code before storing anything.
      await opsFetch<OpsHealth>(next, "/v1/ops/health");
      onConnect(next);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-canvas">
      <a href="#ops-connect-main" className="skip-link">
        Skip to main content
      </a>
      <header className="border-b border-line">
        <div className="mx-auto flex w-full max-w-5xl items-center justify-between gap-4 px-5 py-4 sm:px-8">
          <BrandLockup product="Ops" internal />
          <div className="flex items-center gap-3">
            <span className="hidden text-[11.5px] text-faint sm:inline">Staff access</span>
            <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          </div>
        </div>
      </header>

      <main
        id="ops-connect-main"
        tabIndex={-1}
        className="mx-auto grid w-full max-w-5xl flex-1 items-start gap-8 px-5 pb-10 pt-6 sm:px-8 lg:grid-cols-[minmax(0,1fr)_420px] lg:gap-14 lg:pt-10"
      >
        <section className="order-2 min-w-0 lg:order-1" aria-labelledby="ops-connect-title">
          <h1
            id="ops-connect-title"
            className="text-[28px] font-semibold leading-[1.14] tracking-[-0.03em] text-strong sm:text-[32px]"
          >
            Staff sign-in
          </h1>
          <p className="mt-3 max-w-lg text-[13.5px] leading-relaxed text-muted">
            Sign in to operate tenant rollout, stream health and incident controls. This console is separate from
            customer Studio.
          </p>

          <dl className="mt-8 border-t border-line">
            {STAFF_NOTES.map(([term, detail]) => (
              <div
                key={term}
                className="grid gap-1 border-b border-line py-3.5 sm:grid-cols-[180px_minmax(0,1fr)] sm:gap-5"
              >
                <dt className="text-[12.5px] font-semibold text-strong">{term}</dt>
                <dd className="text-[12px] leading-relaxed text-muted">{detail}</dd>
              </div>
            ))}
          </dl>

          <p className="mt-6 max-w-lg text-[11.5px] leading-relaxed text-faint">
            Authorized staff only. Cross-tenant reads are audited and no customer secrets are displayed.
          </p>
        </section>

        <section
          className="order-1 min-w-0 border-t-2 border-accent bg-surface p-5 sm:p-6 lg:order-2 lg:border lg:border-line lg:border-t-2 lg:border-t-accent"
          aria-label="Staff credentials"
        >
          <div className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-2 text-[11.5px] font-medium text-muted">
              <span className="status-dot bg-faint" aria-hidden="true" />
              Not signed in
            </span>
            <span className="text-[11px] text-faint">Ops</span>
          </div>

          <h2 className="mt-4 text-[21px] font-semibold leading-tight tracking-[-0.02em] text-strong">Staff credentials</h2>
          <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
            Enter the Ops API key and, when server MFA is enabled, the current six-digit code.
          </p>

          <form className="mt-5 space-y-3.5" onSubmit={handleSubmit} noValidate>
            <div>
              <label className="label" htmlFor="ops-base-url">
                Ops API base URL
              </label>
              <input
                id="ops-base-url"
                className="input mono"
                value={baseUrl}
                onChange={(event) => setBaseUrl(event.target.value)}
                placeholder="/ops-api or https://ops-api.example.com"
                autoComplete="url"
                disabled={busy}
                aria-describedby="ops-base-url-hint"
              />
              <p id="ops-base-url-hint" className="field-hint">
                Use <span className="mono">/ops-api</span> with the local proxy, or the internal Ops API URL.
              </p>
            </div>

            <div>
              <label className="label" htmlFor="ops-key">
                Ops API key
              </label>
              <div className="relative">
                <input
                  id="ops-key"
                  className="input mono pr-14"
                  type={showKey ? "text" : "password"}
                  value={opsKey}
                  onChange={(event) => setOpsKey(event.target.value)}
                  placeholder="Staff API key"
                  autoComplete="off"
                  spellCheck={false}
                  disabled={busy}
                />
                <button
                  type="button"
                  className="btn-quiet absolute inset-y-0 right-1 my-auto !min-h-6 !px-2 !text-[11px]"
                  onClick={() => setShowKey((visible) => !visible)}
                  aria-label={showKey ? "Hide ops API key" : "Show ops API key"}
                  disabled={busy}
                >
                  {showKey ? "Hide" : "Show"}
                </button>
              </div>
            </div>

            <div>
              <label className="label" htmlFor="ops-totp">
                TOTP code <span className="font-normal text-faint">(if MFA is enabled)</span>
              </label>
              <input
                id="ops-totp"
                className="input mono tracking-[0.25em]"
                inputMode="numeric"
                maxLength={6}
                value={totp}
                onChange={(event) => setTotp(event.target.value.replace(/\D/g, "").slice(0, 6))}
                placeholder="6-digit code"
                autoComplete="one-time-code"
                disabled={busy}
                aria-describedby="ops-totp-hint"
              />
              <p id="ops-totp-hint" className="field-hint">
                Leave blank unless server MFA is enabled.
              </p>
            </div>

            {error ? (
              <div className="border-l-2 border-danger bg-danger/10 px-3 py-2.5" role="alert">
                <div className="text-[12px] font-semibold text-danger">Sign-in failed</div>
                <div className="mt-0.5 text-[11.5px] leading-relaxed text-danger/90">{error}</div>
              </div>
            ) : null}

            <button type="submit" className="btn-primary w-full" disabled={busy}>
              {busy ? "Verifying staff credentials…" : "Enter Ops console"}
            </button>
          </form>
        </section>
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto flex w-full max-w-5xl items-center justify-between gap-2 px-5 py-3.5 text-[11px] text-faint sm:px-8">
          <span>Authorized staff only</span>
          <span>CausalStream Ops</span>
        </div>
      </footer>
    </div>
  );
}
