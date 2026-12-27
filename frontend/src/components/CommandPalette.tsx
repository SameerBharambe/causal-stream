import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";

export type PaletteTab = {
  key: string;
  label: string;
  group?: string;
  code?: string;
  icon?: string;
};

type Action = {
  id: string;
  group: string;
  title: string;
  hint?: string;
  keywords: string;
  shortcut?: string;
  run: () => void;
};

export type CommandPaletteProps = {
  open: boolean;
  onClose: () => void;
  product: "Studio" | "Ops";
  tabs: readonly PaletteTab[];
  activeTab: string;
  onNavigate: (key: string) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onReload: () => void;
  onDisconnect: () => void;
  disconnectLabel: string;
  modLabel: string;
};

export function CommandPalette({
  open,
  onClose,
  product,
  tabs,
  activeTab,
  onNavigate,
  theme,
  onToggleTheme,
  onReload,
  onDisconnect,
  disconnectLabel,
  modLabel,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const baseId = `palette-${product.toLowerCase()}`;

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const previousOverflow = document.body.style.overflow;
    setQuery("");
    setActiveIndex(0);
    document.body.style.overflow = "hidden";
    const frame = window.requestAnimationFrame(() => inputRef.current?.focus());
    return () => {
      window.cancelAnimationFrame(frame);
      document.body.style.overflow = previousOverflow;
      previous?.focus();
    };
  }, [open]);

  const actions: Action[] = [
    ...tabs.map((tab, index) => ({
      id: `nav-${tab.key}`,
      group: "Go to",
      title: tab.label,
      hint: tab.key === activeTab ? "Current view" : tab.group ? `${tab.group}${tab.code ? ` · ${tab.code}` : ""}` : "View",
      keywords: `navigate jump open view tab ${tab.key} ${tab.label} ${tab.group ?? ""}`,
      shortcut: index < 9 ? `${modLabel} ${index + 1}` : undefined,
      run: () => onNavigate(tab.key),
    })),
    {
      id: "toggle-theme",
      group: "Appearance",
      title: theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
      hint: "Appearance",
      keywords: "theme light dark appearance color mode toggle",
      run: onToggleTheme,
    },
    {
      id: "reload-view",
      group: "Workspace",
      title: "Reload current view",
      hint: "Refetch API data",
      keywords: "refresh reload retry refetch data api view",
      run: onReload,
    },
    {
      id: "disconnect",
      group: "Workspace",
      title: disconnectLabel,
      hint: "Clear local session",
      keywords: "disconnect sign out logout leave session clear",
      run: onDisconnect,
    },
  ];

  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const filtered = actions.filter((action) => {
    if (tokens.length === 0) return true;
    const text = `${action.title} ${action.hint ?? ""} ${action.keywords} ${action.group}`.toLowerCase();
    return tokens.every((token) => text.includes(token));
  });
  const clampedIndex = filtered.length === 0 ? 0 : Math.min(activeIndex, filtered.length - 1);
  const active = filtered[clampedIndex] ?? null;

  useEffect(() => {
    if (!open || !active) return;
    document.getElementById(`${baseId}-opt-${active.id}`)?.scrollIntoView({ block: "nearest" });
  }, [active, baseId, open]);

  if (!open) return null;

  const grouped = new Map<string, Action[]>();
  for (const action of filtered) {
    const bucket = grouped.get(action.group) ?? [];
    bucket.push(action);
    grouped.set(action.group, bucket);
  }

  function runAction(action: Action) {
    onClose();
    action.run();
  }

  function handleKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onClose();
      return;
    }
    if (event.key === "Tab") {
      event.preventDefault();
      return;
    }
    if (filtered.length === 0) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActiveIndex((clampedIndex + 1) % filtered.length);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((clampedIndex - 1 + filtered.length) % filtered.length);
    } else if (event.key === "Home") {
      event.preventDefault();
      setActiveIndex(0);
    } else if (event.key === "End") {
      event.preventDefault();
      setActiveIndex(filtered.length - 1);
    } else if (event.key === "Enter") {
      event.preventDefault();
      if (active) runAction(active);
    }
  }

  let groupCounter = 0;

  return (
    <div
      className="palette-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        className="palette"
        role="dialog"
        aria-modal="true"
        aria-label={`${product} command palette`}
        onKeyDown={handleKeyDown}
      >
        <div className="palette-search">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" className="h-4 w-4 shrink-0 text-faint" aria-hidden="true">
            <circle cx="7" cy="7" r="4.2" />
            <path d="M10.2 10.2 13.5 13.5" strokeLinecap="round" />
          </svg>
          <input
            ref={inputRef}
            className="palette-input"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setActiveIndex(0);
            }}
            placeholder={`Search ${product} views and commands…`}
            role="combobox"
            aria-expanded="true"
            aria-controls={`${baseId}-listbox`}
            aria-autocomplete="list"
            aria-activedescendant={active ? `${baseId}-opt-${active.id}` : undefined}
            aria-label={`Search ${product} commands`}
            autoComplete="off"
            spellCheck={false}
          />
          <kbd className="kbd">Esc</kbd>
        </div>

        <div id={`${baseId}-listbox`} role="listbox" aria-label="Commands" className="palette-list">
          {filtered.length === 0 ? (
            <div className="palette-empty" role="status">
              No commands match “{query.trim()}”. Try “reload”, “theme”, or a view name.
            </div>
          ) : null}
          {[...grouped.entries()].map(([group, groupActions]) => {
            groupCounter += 1;
            const groupId = `${baseId}-group-${groupCounter}`;
            return (
              <div key={group} role="group" aria-labelledby={groupId}>
                <div id={groupId} className="palette-group-label" role="presentation">
                  {group}
                </div>
                {groupActions.map((action) => {
                  const isActive = active?.id === action.id;
                  return (
                    <div
                      key={action.id}
                      id={`${baseId}-opt-${action.id}`}
                      role="option"
                      aria-selected={isActive}
                      className={`palette-item ${isActive ? "palette-item-active" : ""}`}
                      onMouseMove={() => {
                        const position = filtered.findIndex((item) => item.id === action.id);
                        if (position >= 0 && position !== clampedIndex) setActiveIndex(position);
                      }}
                      onMouseDown={(event) => event.preventDefault()}
                      onClick={() => runAction(action)}
                    >
                      <span className="palette-item-title truncate">{action.title}</span>
                      {action.hint ? <span className="palette-item-hint truncate">{action.hint}</span> : null}
                      {action.shortcut ? <kbd className="kbd shrink-0">{action.shortcut}</kbd> : null}
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>

        <div className="palette-foot">
          <span>↑↓ navigate</span>
          <span>↵ run</span>
          <span>esc close</span>
          <span className="ml-auto hidden sm:inline">
            {filtered.length} of {actions.length} commands
          </span>
        </div>
      </div>
    </div>
  );
}
