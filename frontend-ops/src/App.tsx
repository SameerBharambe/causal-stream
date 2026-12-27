import { useEffect, useState } from "react";
import { ApiError, opsFetch, type OpsConnection } from "./api";
import type { OpsHealth } from "./types";
import { BrandLockup, ThemeToggle } from "./components/Brand";
import { OpsConnect } from "./components/OpsConnect";
import { CommandPalette } from "./components/CommandPalette";
import { OpsOverviewTab } from "./tabs/OpsOverviewTab";
import { TenantsTab } from "./tabs/TenantsTab";
import { StreamHealthTab } from "./tabs/StreamHealthTab";
import { IncidentTab } from "./tabs/IncidentTab";
import { ModelsTab } from "./tabs/ModelsTab";
import { useTheme } from "./theme";

const STORAGE_KEY = "causalstream.ops.connection.v1";

const TABS = [
  { key: "overview", label: "Overview", code: "01" },
  { key: "tenants", label: "Tenants", code: "02" },
  { key: "stream", label: "Stream Health", code: "03" },
  { key: "incident", label: "Kill Switch & Audit", code: "04" },
  { key: "models", label: "Models & Indices", code: "05" },
] as const;

type TabKey = (typeof TABS)[number]["key"];

function loadConnection(): OpsConnection | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<OpsConnection>;
    if (
      typeof parsed.baseUrl === "string" &&
      typeof parsed.opsKey === "string" &&
      parsed.opsKey &&
      typeof parsed.totp === "string"
    ) {
      return { baseUrl: parsed.baseUrl, opsKey: parsed.opsKey, totp: parsed.totp };
    }
  } catch {
    return null;
  }
  return null;
}

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const [conn, setConn] = useState<OpsConnection | null>(loadConnection);
  const [tab, setTab] = useState<TabKey>("overview");
  const [sessionState, setSessionState] = useState<"checking" | "verified" | "rejected">("checking");
  const [sessionIssue, setSessionIssue] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [viewNonce, setViewNonce] = useState(0);
  const [sessionNonce, setSessionNonce] = useState(0);
  const [online, setOnline] = useState<boolean>(typeof navigator === "undefined" ? true : navigator.onLine);

  useEffect(() => {
    if (!conn) {
      setSessionState("checking");
      setSessionIssue(null);
      return;
    }
    let cancelled = false;
    setSessionState("checking");
    setSessionIssue(null);
    opsFetch<OpsHealth>(conn, "/v1/ops/health")
      .then(() => {
        if (cancelled) return;
        setSessionState("verified");
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setSessionState("rejected");
        setSessionIssue(err instanceof ApiError && err.status === 401 ? "Staff session rejected" : "Session check failed");
      });
    return () => {
      cancelled = true;
    };
  }, [conn, sessionNonce]);

  useEffect(() => {
    const update = () => setOnline(typeof navigator === "undefined" ? true : navigator.onLine);
    update();
    window.addEventListener("online", update);
    window.addEventListener("offline", update);
    return () => {
      window.removeEventListener("online", update);
      window.removeEventListener("offline", update);
    };
  }, []);

  useEffect(() => {
    if (!conn) return;
    function onKeyDown(event: KeyboardEvent) {
      const mod = event.metaKey || event.ctrlKey;
      if (!mod || event.shiftKey || event.altKey) return;
      if (event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPaletteOpen((open) => !open);
        return;
      }
      if (paletteOpen) return;
      if (/^[1-9]$/.test(event.key)) {
        const target = event.target;
        if (target instanceof HTMLElement) {
          const tag = target.tagName;
          if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable) return;
        }
        const index = Number(event.key) - 1;
        if (index < TABS.length) {
          event.preventDefault();
          setTab(TABS[index].key);
        }
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [conn, paletteOpen]);

  function retrySession() {
    setSessionState("checking");
    setSessionIssue(null);
    setSessionNonce((n) => n + 1);
  }

  function reloadView() {
    setViewNonce((n) => n + 1);
    if (sessionState === "rejected") retrySession();
  }

  function connect(next: OpsConnection) {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    setConn(next);
    setTab("overview");
    setSessionState("checking");
    setSessionIssue(null);
  }

  function disconnect() {
    sessionStorage.removeItem(STORAGE_KEY);
    setConn(null);
    setSessionState("checking");
    setSessionIssue(null);
  }

  if (!conn) return <OpsConnect onConnect={connect} theme={theme} onToggleTheme={toggleTheme} />;

  const modLabel = /Mac|iPhone|iPad|iPod/.test(navigator.userAgent) ? "⌘" : "Ctrl";
  const activeTab = TABS.find((item) => item.key === tab) ?? TABS[0];
  const sessionLabel =
    sessionState === "verified"
      ? "Session verified"
      : sessionState === "checking"
        ? "Verifying session"
        : (sessionIssue ?? "Session check failed");
  const sessionDot = sessionState === "verified" ? "bg-success" : sessionState === "checking" ? "bg-warning" : "bg-danger";
  const staffLabel =
    sessionState === "verified"
      ? "Authenticated staff session"
      : sessionState === "checking"
        ? "Checking staff session"
        : "Staff session not verified";
  const shared = { conn, onDisconnect: disconnect };

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[220px_minmax(0,1fr)]">
      <a href="#main" className="skip-link">
        Skip to main content
      </a>

      <aside className="ops-rail sticky top-0 hidden h-screen flex-col lg:flex" aria-label="Ops navigation">
        <div className="flex h-14 shrink-0 items-center border-b border-line px-3.5">
          <BrandLockup product="Ops" internal compact minimal />
        </div>
        <div className="border-b border-line px-4 pb-3.5 pt-4">
          <div className="text-[11.5px] font-medium text-faint">Staff control plane</div>
          <div className="mt-2 flex items-center gap-2 text-[11.5px] text-muted" role="status">
            <span className={`status-dot ${sessionDot}`} aria-hidden="true" />
            {sessionLabel}
          </div>
        </div>
        <nav className="min-h-0 flex-1 overflow-y-auto px-2 py-4" aria-label="Ops sections">
          <div className="nav-group-label mb-1.5 px-2.5">Console</div>
          <div className="space-y-0.5">
            {TABS.map((item) => (
              <button
                key={item.key}
                type="button"
                className={`nav-item ${tab === item.key ? "nav-item-active" : ""}`}
                aria-current={tab === item.key ? "page" : undefined}
                onClick={() => setTab(item.key)}
              >
                <span className="nav-code" aria-hidden="true">
                  {item.code}
                </span>
                <span className="truncate">{item.label}</span>
              </button>
            ))}
          </div>
        </nav>
        <div className="shrink-0 border-t border-line p-3">
          <button
            type="button"
            className="cmd-trigger"
            onClick={() => setPaletteOpen(true)}
            aria-label={`Command menu ${modLabel} K — open command palette`}
            aria-keyshortcuts="Meta+K Control+K"
          >
            <span className="flex-1 truncate text-left">Command menu</span>{" "}
            <kbd className="kbd" aria-hidden="true">
              {modLabel} K
            </kbd>
          </button>
          <div className="mb-2.5 px-1.5">
            <div className="text-[11px] font-medium text-faint">API endpoint</div>
            <div className="mono mt-0.5 truncate text-[10.5px] text-muted" title={conn.baseUrl}>
              {conn.baseUrl}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" className="btn-ghost min-w-0 flex-1 !justify-start" onClick={disconnect}>
              Sign out
            </button>
            <ThemeToggle theme={theme} onToggle={toggleTheme} />
          </div>
        </div>
      </aside>

      <div className="min-w-0">
        <header className="ops-topline sticky top-0 z-30 lg:hidden">
          <div className="flex items-center justify-between gap-3 px-4 py-2.5">
            <BrandLockup product="Ops" internal compact minimal />
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                className="btn-ghost !px-2 !py-1 !text-[11.5px]"
                onClick={() => setPaletteOpen(true)}
                aria-label="Commands — open command palette"
                aria-keyshortcuts="Meta+K Control+K"
              >
                Commands
              </button>
              <ThemeToggle theme={theme} onToggle={toggleTheme} />
              <button type="button" className="btn-ghost !px-2 !py-1 !text-[11.5px]" onClick={disconnect}>
                Sign out
              </button>
            </div>
          </div>
          <nav className="overflow-x-auto border-t border-line px-1" aria-label="Ops sections">
            <div className="flex min-w-max">
              {TABS.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  className={`tab !px-1.5 !text-[11px] ${tab === item.key ? "tab-active" : ""}`}
                  aria-current={tab === item.key ? "page" : undefined}
                  onClick={() => setTab(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </nav>
        </header>

        <header className="sticky top-0 z-20 hidden h-11 items-center justify-between gap-4 border-b border-line bg-canvas px-6 lg:flex">
          <div className="flex items-center gap-2 text-[11.5px] text-faint">
            <span>Ops</span>
            <span className="text-line-strong">/</span>
            <span className="font-medium text-body">{activeTab.label}</span>
          </div>
          <div className="flex items-center gap-4 text-[11px] text-faint">
            <span className="flex items-center gap-1.5">
              <span className={`status-dot ${sessionDot}`} aria-hidden="true" />
              {staffLabel}
            </span>
            <span className="mono max-w-[240px] truncate text-[10.5px]" title={conn.baseUrl}>
              {conn.baseUrl}
            </span>
            <button
              type="button"
              className="btn-ghost !min-h-7 !py-1 !px-2.5 !text-[11px]"
              onClick={() => setPaletteOpen(true)}
              aria-label={`Commands ${modLabel} K — open command palette`}
              aria-keyshortcuts="Meta+K Control+K"
            >
              Commands <kbd className="kbd" aria-hidden="true">{modLabel} K</kbd>
            </button>
          </div>
        </header>

        {!online || sessionState === "rejected" ? (
          <div className={`conn-banner ${!online ? "conn-banner-warning" : "conn-banner-danger"}`} role="alert">
            <div className="flex min-w-0 items-start gap-2.5">
              <span className={`status-dot mt-1.5 ${!online ? "bg-warning" : "bg-danger"}`} aria-hidden="true" />
              <div className="min-w-0">
                <div className="font-medium text-strong">
                  {!online ? "You are offline" : sessionIssue === "Staff session rejected" ? "Staff session rejected" : "Session check failed"}
                </div>
                <div className="mt-0.5 text-[11.5px] leading-relaxed text-muted">
                  {!online
                    ? "New Ops requests cannot reach the API. Reload the view after the network returns; existing values may be stale."
                    : (sessionIssue ?? "The Ops API did not answer. Retry the session check or sign out.")}
                </div>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                className="btn-ghost !min-h-7 !py-1 !text-xs"
                onClick={retrySession}
                disabled={sessionState === "checking"}
              >
                {sessionState === "checking" ? "Retrying…" : "Retry session check"}
              </button>
              <button type="button" className="btn-quiet !min-h-7 !py-1 !text-xs" onClick={disconnect}>
                Sign out
              </button>
            </div>
          </div>
        ) : null}

        <main id="main" tabIndex={-1} className="mx-auto w-full max-w-[1500px] px-4 py-5 sm:px-6 sm:py-6 lg:px-7">
          <div key={viewNonce}>
            {tab === "overview" ? <OpsOverviewTab {...shared} /> : null}
            {tab === "tenants" ? <TenantsTab {...shared} /> : null}
            {tab === "stream" ? <StreamHealthTab {...shared} /> : null}
            {tab === "incident" ? <IncidentTab {...shared} /> : null}
            {tab === "models" ? <ModelsTab {...shared} /> : null}
          </div>

          <footer className="mt-8 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3.5 text-[11px] text-faint">
            <span>CausalStream Ops · Cross-tenant reads are audited. No customer secrets are displayed.</span>
            <span>Staff access · separate from Studio</span>
          </footer>
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        product="Ops"
        tabs={TABS}
        activeTab={tab}
        onNavigate={(key) => setTab(key as TabKey)}
        theme={theme}
        onToggleTheme={toggleTheme}
        onReload={reloadView}
        onDisconnect={disconnect}
        disconnectLabel="Sign out of Ops"
        modLabel={modLabel}
      />
    </div>
  );
}

export type OpsTabProps = { conn: OpsConnection; onDisconnect: () => void };
