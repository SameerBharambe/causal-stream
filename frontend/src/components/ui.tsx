import { useState, type ReactNode } from "react";

export type Tone = "green" | "amber" | "red" | "zinc" | "blue";

const toneClasses: Record<Tone, string> = {
  green: "border-success/30 bg-success/10 text-success",
  amber: "border-warning/30 bg-warning/10 text-warning",
  red: "border-danger/30 bg-danger/10 text-danger",
  zinc: "border-line bg-elevated text-muted",
  blue: "border-info/30 bg-info/10 text-info",
};

const dotClasses: Record<Tone, string> = {
  green: "bg-success",
  amber: "bg-warning",
  red: "bg-danger",
  zinc: "bg-faint",
  blue: "bg-info",
};

const textToneClasses: Record<Tone, string> = {
  green: "text-success",
  amber: "text-warning",
  red: "text-danger",
  zinc: "text-muted",
  blue: "text-info",
};

export function StatusText({ tone = "zinc", children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1.5 text-[11.5px] font-medium ${textToneClasses[tone]}`}>
      <span className={`status-dot ${dotClasses[tone]}`} aria-hidden="true" />
      {children}
    </span>
  );
}

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-line pb-5">
      <div className="min-w-0">
        <h1 className="text-[28px] font-semibold leading-[1.1] tracking-[-0.035em] text-strong sm:text-[30px]">{title}</h1>
        <p className="mt-1.5 max-w-3xl text-[12.5px] leading-relaxed text-muted">{description}</p>
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function Card({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card min-w-0 ${className}`}>
      {title || action ? (
        <div className="card-header">
          <div className="min-w-0">
            {title ? <h2 className="text-[13.5px] font-semibold tracking-[-0.01em] text-strong">{title}</h2> : null}
            {subtitle ? <p className="mt-0.5 text-[11.5px] leading-relaxed text-faint">{subtitle}</p> : null}
          </div>
          {action ? <div className="shrink-0">{action}</div> : null}
        </div>
      ) : null}
      <div className="p-4 sm:p-5">{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone = "zinc",
  bare = false,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: Tone;
  bare?: boolean;
}) {
  return (
    <div className={bare ? "metric-cell" : "card min-w-0 p-4"}>
      <div className="flex items-center gap-2 text-[11.5px] font-medium text-faint">
        {tone !== "zinc" ? <span className={`status-dot ${dotClasses[tone]}`} aria-hidden="true" /> : null}
        {label}
      </div>
      <div className="num mt-1.5 text-[24px] font-semibold leading-none tracking-[-0.02em] text-strong">{value}</div>
      {hint ? <div className="mt-2 text-[11.5px] leading-snug text-faint">{hint}</div> : null}
    </div>
  );
}

export function EmptyState({
  title,
  children,
  action,
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="min-w-0 border-l-2 border-line pl-3.5">
      <h3 className="text-[12.5px] font-medium text-strong">{title}</h3>
      {children ? <div className="mt-1 max-w-2xl text-[12px] leading-relaxed text-muted">{children}</div> : null}
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  );
}

export function Notice({
  tone = "zinc",
  title,
  children,
}: {
  tone?: Tone;
  title?: string;
  children: ReactNode;
}) {
  return (
    <div
      className={`border-l-2 px-3.5 py-2.5 ${toneClasses[tone]}`}
      role={tone === "red" ? "alert" : "status"}
    >
      {title ? <div className="text-[12.5px] font-semibold">{title}</div> : null}
      <div className="text-[12px] leading-relaxed opacity-90">{children}</div>
    </div>
  );
}

export function ErrorBlock({
  message,
  status,
  onRetry,
  onDisconnect,
}: {
  message: string;
  status?: number | null;
  onRetry?: () => void;
  onDisconnect?: () => void;
}) {
  const unauthorized = status === 401;
  return (
    <Notice tone="red" title={unauthorized ? "API key rejected" : "Could not load this view"}>
      <div className="flex flex-wrap items-center gap-3">
        <span>{message}</span>
        <span className="flex gap-2">
          {onRetry ? (
            <button type="button" className="btn-ghost !min-h-6 !px-2.5 !py-1 !text-[11.5px]" onClick={onRetry}>
              Retry
            </button>
          ) : null}
          {unauthorized && onDisconnect ? (
            <button type="button" className="btn-ghost !min-h-6 !px-2.5 !py-1 !text-[11.5px]" onClick={onDisconnect}>
              Reconnect
            </button>
          ) : null}
        </span>
      </div>
    </Notice>
  );
}

export function LoadingBlock({ label = "Loading live data…" }: { label?: string }) {
  return (
    <div
      className="card flex items-center gap-3 px-4 py-5 text-[13px] text-muted"
      role="status"
      aria-live="polite"
    >
      <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-line border-t-accent" aria-hidden="true" />
      {label}
    </div>
  );
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }
  return (
    <button type="button" className="btn-ghost !min-h-6 !px-2.5 !py-1 !text-[11.5px]" onClick={copy}>
      {copied ? "Copied" : label}
    </button>
  );
}

export function JsonBlock({ value }: { value: unknown }) {
  return <CodeBlock code={JSON.stringify(value, null, 2)} />;
}

export function CodeBlock({ code }: { code: string }) {
  return (
    <pre className="code-surface" tabIndex={0}>
      {code}
    </pre>
  );
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function formatFixed(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatTime(ts: number | null | undefined): string {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleString();
}

export function titleCase(value: string | null | undefined): string {
  if (typeof value !== "string" || !value) return "";
  return value.replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
}
