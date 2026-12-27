#!/usr/bin/env node
// Design-tell checker for the Studio and Ops frontends.
// Implements the "check" step from the AI-slop design fix guide:
// https://buildtolaunch.substack.com/p/fix-ai-slop-website-design
//
// The dashboard/tool family intentionally keeps a flat, data-first frame.
// Each rule below lists tells that are absent by design, with a small set of
// documented exceptions (for example the functional loading spinner).
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const products = ["frontend", "frontend-ops"];
const sourceExtensions = new Set([".tsx", ".ts"]);
const files = [];

function walk(dir) {
  for (const name of readdirSync(dir)) {
    if (name === "node_modules" || name === "dist" || name === "e2e" || name === "scripts" || name === "public") continue;
    const full = join(dir, name);
    const stat = statSync(full);
    if (stat.isDirectory()) walk(full);
    else if (sourceExtensions.has(full.slice(full.lastIndexOf(".")))) files.push(full);
  }
}

for (const product of products) {
  walk(join(root, product, "src"));
}
for (const product of products) {
  files.push(join(root, product, "tailwind.config.js"));
}

// Patterns are matched on TS/TSX source and Tailwind config only. The shared
// index.css is checked separately below because tokens deliberately define a
// few foundational values (overlay shadow, accent focus ring, reduced motion).
const rules = [
  {
    id: "no-marketing-gradient",
    pattern: /\b(?:bg|from|via|to)-(?:gradient|linear|radial|conic)\b|bg-clip-text/,
    description: "Gradient surfaces and gradient text are not used.",
  },
  {
    id: "no-glass-blur",
    pattern: /\bbackdrop-blur\b|\bblur-(?:sm|md|lg|xl|2xl|3xl)\b/,
    description: "No glassmorphism, blur panels or glow layers.",
  },
  {
    id: "no-lift-or-glow-shadows",
    pattern: /\b(?:shadow-(?:lift|card|sm|md|lg|xl|2xl)|hover:shadow-|hover:-translate|hover:scale-)/,
    description: "Cards are flat; hover lift, glow and scale motion are not used.",
  },
  {
    id: "no-generic-icon-cards",
    pattern: /lucide-react|@heroicons|react-icons|font-awesome/,
    description: "No generic icon library imports; icons are hand-built SVG.",
  },
  {
    id: "no-default-font-stack",
    pattern: /font-inter|Inter_|next\/font|fonts\.googleapis/,
    description: "Geist Sans / Geist Mono are self-hosted; no Inter or web font CDN.",
  },
  {
    id: "no-decorative-uppercase",
    pattern: /\buppercase\b|\btracking-(?:wider|widest)\b/,
    description: "No small uppercase wide-tracked eyebrow labels.",
  },
  {
    id: "no-scroll-or-loop-motion",
    pattern: /\b(?:animate-bounce|animate-pulse|animate-ping|scroll-smooth|transition-all|duration-700|duration-1000)\b/,
    description: "No scroll smoothness, looping decorative motion or slow transitions.",
  },
  {
    id: "no-chart-entry-animation",
    description: "Every Recharts series disables entry animation.",
  },
  {
    id: "no-pill-badges",
    pattern: /\brounded-full\b/,
    description: "Badges, status markers and progress tracks are squared, not pills.",
  },
];

const findings = [];
const checked = [];
let scannedLines = 0;

for (const file of files) {
  const rel = relative(root, file).replaceAll("\\", "/");
  const text = readFileSync(file, "utf8");
  const lines = text.split("\n");
  scannedLines += lines.length;
  for (const rule of rules) {
    if (rule.id === "no-chart-entry-animation") {
      // JSX tags can span lines; inspect the full tag window.
      const tagRegex = /<(?:Area|Bar|Line|Pie|Scatter)\b[^>]*>/gs;
      let match;
      while ((match = tagRegex.exec(text)) !== null) {
        if (!match[0].includes("isAnimationActive={false}")) {
          const line = text.slice(0, match.index).split("\n").length;
          findings.push({ file: rel, line, rule: rule.id, detail: rule.description });
        }
      }
      continue;
    }
    lines.forEach((line, index) => {
      if (!rule.pattern.test(line)) return;
      if (rule.exceptions?.(line)) return;
      if (
        rule.id === "no-pill-badges" &&
        (rel === "frontend/src/components/ui.tsx" || rel === "frontend-ops/src/components/ui.tsx") &&
        /animate-spin/.test(line)
      ) {
        checked.push({ rule: rule.id, exception: `${rel}:${index + 1} functional loading spinner` });
        return;
      }
      findings.push({ file: rel, line: index + 1, rule: rule.id, detail: rule.description });
    });
  }
}

// Shared stylesheet checks.
const css = readFileSync(join(root, "frontend", "src", "index.css"), "utf8");
const cssRules = [
  { id: "css-no-gradients", pattern: /radial-gradient|linear-gradient|conic-gradient/ },
  { id: "css-no-blur", pattern: /backdrop-filter|filter:\s*blur/ },
  { id: "css-no-smooth-scroll", pattern: /scroll-behavior:\s*smooth/ },
  { id: "css-no-keyframes", pattern: /@keyframes|animation:/ },
  { id: "css-no-lift-shadow", pattern: /--cs-shadow-(?:card|lift)/ },
];
for (const rule of cssRules) {
  if (rule.pattern.test(css)) {
    findings.push({ file: "frontend/src/index.css", line: 1, rule: rule.id, detail: "Shared stylesheet contains a removed design tell." });
  }
}

// Verify the Ops stylesheet stays in sync with Studio.
const opsCss = readFileSync(join(root, "frontend-ops", "src", "index.css"), "utf8");
if (opsCss !== css) {
  findings.push({
    file: "frontend-ops/src/index.css",
    line: 1,
    rule: "css-parity",
    detail: "Studio and Ops must share identical design tokens and component classes.",
  });
}

const report = {
  generated_at: new Date().toISOString(),
  guide: "https://buildtolaunch.substack.com/p/fix-ai-slop-website-design",
  family: "dashboard/tool — flat, data-first, quiet frame, dense tables, purposeful motion only",
  files_scanned: files.length,
  lines_scanned: scannedLines,
  rules: rules.map((rule) => rule.id).concat(cssRules.map((rule) => rule.id), ["css-parity"]),
  allowed_exceptions: checked,
  findings,
  ok: findings.length === 0,
};

console.log(JSON.stringify(report, null, 2));
process.exitCode = report.ok ? 0 : 1;
