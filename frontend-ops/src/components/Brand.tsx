type IconName = "sun" | "moon";

const PATHS: Record<IconName, string[]> = {
  sun: [
    "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z",
    "M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4",
  ],
  moon: ["M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z"],
};

export function Icon({ name, className = "h-4 w-4" }: { name: IconName; className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      {PATHS[name].map((path) => (
        <path key={path} d={path} />
      ))}
    </svg>
  );
}

export function BrandSymbol({ className = "h-8 w-8" }: { className?: string }) {
  return (
    <svg viewBox="0 0 40 40" className={`brand-symbol shrink-0 ${className}`} aria-hidden="true">
      <path className="brand-top" d="M7 10.5 H13.2 C18.6 10.5 18.4 20 24.2 20" fill="none" strokeWidth="2.8" strokeLinecap="round" />
      <path className="brand-mid" d="M7 20 H21.5" fill="none" strokeWidth="2.8" strokeLinecap="round" />
      <path className="brand-accent" d="M7 29.5 H13.2 C18.6 29.5 18.4 20 24.2 20" fill="none" strokeWidth="2.8" strokeLinecap="round" />
      <rect className="brand-node" x="28.2" y="16.4" width="7.2" height="7.2" rx="2.2" />
    </svg>
  );
}

export function BrandLockup({
  product,
  internal = false,
  compact = false,
  minimal = false,
}: {
  product: "Studio" | "Ops";
  internal?: boolean;
  compact?: boolean;
  minimal?: boolean;
}) {
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <BrandSymbol className={compact ? "h-7 w-7" : "h-8 w-8"} />
      <div className="flex min-w-0 items-center gap-2">
        <span className={`brand-wordmark truncate ${compact ? "text-[16px]" : "text-[18px]"}`}>
          CausalStream
        </span>
        <span className="hidden h-4 w-px bg-line sm:block" aria-hidden="true" />
        <span className="hidden text-[12px] font-medium text-muted sm:inline">{product}</span>
        {internal && !minimal ? (
          <span className="rounded border border-line bg-elevated px-1.5 py-0.5 text-[10px] font-medium text-muted">
            Internal
          </span>
        ) : null}
      </div>
    </div>
  );
}

export function ThemeToggle({ theme, onToggle }: { theme: "dark" | "light"; onToggle: () => void }) {
  const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
  return (
    <button type="button" className="theme-toggle" onClick={onToggle} aria-label={label} title={label}>
      <Icon name={theme === "dark" ? "sun" : "moon"} className="h-3.5 w-3.5" />
    </button>
  );
}
