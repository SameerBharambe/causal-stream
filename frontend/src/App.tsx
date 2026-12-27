import { useEffect, useState } from "react";
import { apiFetch, ApiError, type Connection } from "./api";
import { BrandLockup, ThemeToggle } from "./components/Brand";
import { ConnectScreen } from "./components/ConnectScreen";
import { CommandPalette } from "./components/CommandPalette";
import { OverviewTab } from "./tabs/OverviewTab";
import { FeaturesTab } from "./tabs/FeaturesTab";
import { RankersTab } from "./tabs/RankersTab";
import { RecommendationsTab } from "./tabs/RecommendationsTab";
import { MethodsTab } from "./tabs/MethodsTab";
import { ExperimentsTab } from "./tabs/ExperimentsTab";
import { RolloutTab } from "./tabs/RolloutTab";
import { useTheme } from "./theme";

const STORAGE_KEY = "causalstream.studio.connection.v1";

const TABS = [
  { key: "overview", label: "Overview", group: "Workspace" },
  { key: "features", label: "Features & Streams", group: "Workspace" },
  { key: "rankers", label: "Rankers & Retrieval", group: "Optimization" },
  { key: "recommendations", label: "Recommendations", group: "Optimization" },
  { key: "methods", label: "Methods & Retrieval", group: "Optimization" },
  { key: "experiments", label: "Experiments & OPE", group: "Validation" },
  { key: "rollout", label: "Rollout & API Keys", group: "Validation" },
] as const;

const GROUPS = ["Workspace", "Optimization", "Validation"] as const;

export type TabKey = (typeof TABS)[number]["key"];

type WorkspaceInfo = {
  name: string;
  tenantId: string;
  region: string;
  status: string;
  catalogSize: number;
  stage: string;
};

type OverviewHint = {
  tenant_id?: string;
  name?: string;
  region?: string;
  status?: string;
  catalog_size?: number;
  rollout?: { stage?: string };
  caller?: { can_admin?: boolean; can_ope?: boolean; scopes?: string[] };
};

function loadConnection(): Connection | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<Connection>;
    if (typeof parsed.baseUrl === "string" && typeof parsed.apiKey === "string" && parsed.apiKey) {
      return { baseUrl: parsed.baseUrl, apiKey: parsed.apiKey };
    }
  } catch {
    return null;
  }
  return null;
}

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const [conn, setConn] = useState<Connection | null>(loadConnection);
  const [tab, setTab] = useState<TabKey>("overview");
  const [workspace, setWorkspace] = useState<WorkspaceInfo | null>(null);
  const [canAdmin, setCanAdmin] = useState(false);
  const [canOpe, setCanOpe] = useState(false);
  const [canFeatures, setCanFeatures] = useState(false);
  const [canEvents, setCanEvents] = useState(false);
  const [connectionState, setConnectionState] = useState<"checking" | "connected" | "rejected">("checking");
  const [connectionIssue, setConnectionIssue] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [viewNonce, setViewNonce] = useState(0);
  const [connectionNonce, setConnectionNonce] = useState(0);
  const [online, setOnline] = useState<boolean>(typeof navigator === "undefined" ? true : navigator.onLine);

  useEffect(() => {
    if (!conn) {
      setWorkspace(null);
      setCanAdmin(false);
      setCanOpe(false);
      setCanFeatures(false);
      setCanEvents(false);
      setConnectionState("checking");
      setConnectionIssue(null);
      return;
    }
    let cancelled = false;
    setConnectionState("checking");
    setConnectionIssue(null);
    setWorkspace(null);
    // UI hints only; the API enforces scopes on every route.
    apiFetch<OverviewHint>(conn, "/v1/overview")
      .then((body) => {
        if (cancelled) return;
        const scopes = new Set(Array.isArray(body.caller?.scopes) ? body.caller.scopes : []);
        const admin = Boolean(body.caller?.can_admin) || scopes.has("admin");
        setCanAdmin(admin);
        setCanOpe(Boolean(body.caller?.can_ope) || scopes.has("ope") || admin);
        setCanFeatures(scopes.has("features") || admin);
        setCanEvents(scopes.has("events") || admin);
        setWorkspace({
          name: body.name || body.tenant_id || "Workspace",
          tenantId: body.tenant_id || "",
          region: body.region || "",
          status: body.status || "active",
          catalogSize: typeof body.catalog_size === "number" ? body.catalog_size : 0,
          stage: body.rollout?.stage || "shadow",
        });
        setConnectionState("connected");
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setWorkspace(null);
        setConnectionState("rejected");
        setConnectionIssue(err instanceof ApiError && err.status === 401 ? "API key rejected" : "API unavailable");
      });
    return () => {
      cancelled = true;
    };
  }, [conn, connectionNonce]);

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
          window.scrollTo({ top: 0, behavior: "auto" });
        }
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [conn, paletteOpen]);

  function retryConnection() {
    setConnectionState("checking");
    setConnectionIssue(null);
    setConnectionNonce((n) => n + 1);
  }

  function reloadView() {
    setViewNonce((n) => n + 1);
    if (connectionState === "rejected") retryConnection();
  }

  function saveConnection(baseUrl: string, apiKey: string) {
    const next = { baseUrl, apiKey };
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    setConn(next);
    setTab("overview");
    setConnectionState("checking");
    setConnectionIssue(null);
  }

  function disconnect() {
    sessionStorage.removeItem(STORAGE_KEY);
    setConn(null);
    setWorkspace(null);
    setConnectionState("checking");
    setConnectionIssue(null);
  }

  function navigate(next: TabKey) {
    setTab(next);
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  if (!conn) {
    return <ConnectScreen onConnect={saveConnection} theme={theme} onToggleTheme={toggleTheme} />;
  }

  const modLabel = /Mac|iPhone|iPad|iPod/.test(navigator.userAgent) ? "⌘" : "Ctrl";
  const activeTab = TABS.find((item) => item.key === tab) ?? TABS[0];
  const connectionLabel =
    connectionState === "connected"
      ? "Workspace connected"
      : connectionState === "checking"
        ? "Verifying connection"
        : (connectionIssue ?? "Connection failed");
  const connectionDot =
    connectionState === "connected" ? "bg-success" : connectionState === "checking" ? "bg-warning" : "bg-danger";
  const liveLabel =
    connectionState === "connected" ? "Live API data" : connectionState === "checking" ? "Checking API" : "API unavailable";
  const shared = {
    conn,
    onDisconnect: disconnect,
    canAdmin,
    canOpe,
    canFeatures,
    canEvents,
    onNavigate: navigate,
  };

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[252px_minmax(0,1fr)]">
      <a href="#main" className="skip-link">
        Skip to main content
      </a>

      <aside className="studio-sidebar sticky top-0 hidden h-screen flex-col lg:flex" aria-label="Studio navigation">
        <div className="flex h-16 shrink-0 items-center border-b border-line px-5">
          <BrandLockup product="Studio" compact />
        </div>
        <div className="border-b border-line px-5 py-4">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-medium text-muted" role="status">
              <span className={`status-dot ${connectionDot}`} aria-hidden="true" />
              {connectionLabel}
            </span>
            <span className="mono text-[10px] text-faint">{workspace?.region || "—"}</span>
          </div>
          <div
            className="mt-2 truncate text-[13px] font-semibold text-strong"
            title={workspace?.name || (connectionState === "checking" ? "Loading workspace" : "Workspace unavailable")}
          >
            {workspace?.name || (connectionState === "checking" ? "Loading workspace…" : "Workspace unavailable")}
          </div>
          <div className="mono mt-0.5 truncate text-[10.5px] text-faint" title={conn.baseUrl}>
            {conn.baseUrl}
          </div>
        </div>

        <nav className="mt-4 min-h-0 flex-1 overflow-y-auto px-3 pb-4" aria-label="Studio sections">
          {GROUPS.map((group) => (
            <div key={group} className="mb-5">
              <div className="nav-group-label">{group}</div>
              <div className="space-y-0.5">
                {TABS.filter((item) => item.group === group).map((item) => (
                  <button
                    key={item.key}
                    type="button"
                    className={`nav-item ${tab === item.key ? "nav-item-active" : ""}`}
                    aria-current={tab === item.key ? "page" : undefined}
                    onClick={() => navigate(item.key)}
                  >
                    <span className="truncate">{item.label}</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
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
          <div className="mb-2 flex items-center gap-2 px-2 text-[11px] text-faint">
            <span
              className={`status-dot ${connectionState === "connected" ? "bg-accent" : "bg-faint"}`}
              aria-hidden="true"
            />
            {connectionState === "connected"
              ? `${canAdmin ? "Admin access" : "Scoped access"} · ${workspace?.catalogSize ?? 0} catalog items`
              : connectionState === "checking"
                ? "Checking access…"
                : "Access unavailable"}
          </div>
          <div className="flex items-center gap-2">
            <button type="button" className="btn-ghost min-w-0 flex-1 !justify-start" onClick={disconnect}>
              Disconnect
            </button>
            <ThemeToggle theme={theme} onToggle={toggleTheme} />
          </div>
        </div>
      </aside>

      <div className="min-w-0">
        <header className="studio-sidebar sticky top-0 z-30 border-b lg:hidden">
          <div className="flex items-center justify-between gap-2 px-3 py-3 sm:px-6">
            <BrandLockup product="Studio" compact />
            <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
              <button
                type="button"
                className="btn-ghost !min-h-7 !px-1.5 !py-1 !text-[11px] sm:!px-2 sm:!text-xs"
                onClick={() => setPaletteOpen(true)}
                aria-label="Commands — open command palette"
                aria-keyshortcuts="Meta+K Control+K"
              >
                Commands
              </button>
              <ThemeToggle theme={theme} onToggle={toggleTheme} />
              <button
                type="button"
                className="btn-ghost !min-h-7 !px-1.5 !py-1 !text-[11px] sm:!px-2.5 sm:!text-xs"
                onClick={disconnect}
              >
                Disconnect
              </button>
            </div>
          </div>
          <div className="flex items-center justify-between gap-3 border-t border-line px-4 py-1.5 text-[11px] text-faint sm:px-6">
            <span className="flex items-center gap-1.5">
              <span className={`status-dot ${connectionDot}`} aria-hidden="true" />
              {connectionLabel}
            </span>
            <span className="truncate">{workspace?.name || ""}</span>
          </div>
          <nav className="overflow-x-auto border-t border-line px-2" aria-label="Studio sections">
            <div className="flex min-w-max">
              {TABS.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  className={`tab ${tab === item.key ? "tab-active" : ""}`}
                  aria-current={tab === item.key ? "page" : undefined}
                  onClick={() => navigate(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </nav>
        </header>

        {!online || connectionState === "rejected" ? (
          <div className={`conn-banner ${!online ? "conn-banner-warning" : "conn-banner-danger"}`} role="alert">
            <div className="flex min-w-0 items-start gap-2.5">
              <span className={`status-dot mt-1.5 ${!online ? "bg-warning" : "bg-danger"}`} aria-hidden="true" />
              <div className="min-w-0">
                <div className="font-medium text-strong">
                  {!online ? "You are offline" : connectionIssue === "API key rejected" ? "API key rejected" : "API connection failed"}
                </div>
                <div className="mt-0.5 text-[11.5px] leading-relaxed text-muted">
                  {!online
                    ? "New requests cannot reach the API. Reload the view after the network returns; existing values may be stale."
                    : (connectionIssue ?? "The API did not answer. Check the URL and network, then retry.")}
                </div>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                className="btn-ghost !min-h-7 !py-1 !text-xs"
                onClick={retryConnection}
                disabled={connectionState === "checking"}
              >
                {connectionState === "checking" ? "Retrying…" : "Retry connection"}
              </button>
              <button type="button" className="btn-quiet !min-h-7 !py-1 !text-xs" onClick={disconnect}>
                Disconnect
              </button>
            </div>
          </div>
        ) : null}

        <main id="main" tabIndex={-1} className="mx-auto w-full max-w-[1440px] px-4 py-6 sm:px-6 sm:py-7 lg:px-8 lg:py-8">
          <div className="mb-5 hidden items-center justify-between gap-4 lg:flex">
            <div className="min-w-0 text-[11.5px] text-faint">
              Studio <span className="mx-1.5 text-line-strong">/</span>
              <span className="text-muted">{activeTab.group}</span>
              <span className="mx-1.5 text-line-strong">/</span>
              <span className="font-medium text-body">{activeTab.label}</span>
            </div>
            <div className="flex shrink-0 items-center gap-2 text-[11px] text-faint">
              <span className={`status-dot ${connectionDot}`} aria-hidden="true" />
              {liveLabel}
              <span className="mono max-w-[220px] truncate text-[10.5px]" title={conn.baseUrl}>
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
          </div>

          <div key={viewNonce}>
            {tab === "overview" ? <OverviewTab {...shared} /> : null}
            {tab === "features" ? <FeaturesTab {...shared} /> : null}
            {tab === "rankers" ? <RankersTab {...shared} /> : null}
            {tab === "recommendations" ? <RecommendationsTab {...shared} /> : null}
            {tab === "methods" ? <MethodsTab {...shared} /> : null}
            {tab === "experiments" ? <ExperimentsTab {...shared} /> : null}
            {tab === "rollout" ? <RolloutTab {...shared} /> : null}
          </div>

          <footer className="mt-10 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-4 text-[11px] text-faint">
            <span>CausalStream Studio</span>
            <span>Every metric comes from your connected workspace API.</span>
          </footer>
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        product="Studio"
        tabs={TABS}
        activeTab={tab}
        onNavigate={(key) => navigate(key as TabKey)}
        theme={theme}
        onToggleTheme={toggleTheme}
        onReload={reloadView}
        onDisconnect={disconnect}
        disconnectLabel="Disconnect workspace"
        modLabel={modLabel}
      />
    </div>
  );
}

export type TabProps = {
  conn: Connection;
  onDisconnect: () => void;
  canAdmin: boolean;
  canOpe: boolean;
  canFeatures: boolean;
  canEvents: boolean;
  onNavigate: (tab: TabKey) => void;
};
