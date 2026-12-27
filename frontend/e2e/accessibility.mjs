import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { chromium, firefox, webkit } from "playwright";

// Accessibility and responsive acceptance for the live Studio and Ops apps.
// Runs axe-core 4.x (WCAG 2.0/2.1/2.2 A+AA and best-practice rules) against
// every tab and both connect gates, both themes, 1440/768/390 plus a 640x512
// reflow viewport (equivalent to 200% zoom on a 1280x1024 window). It also
// checks page overflow, keyboard focus, palette dialog focus handling, form
// error announcements and reduced-motion CSS. It does not certify WCAG.

const require = createRequire(import.meta.url);
const axe = require("axe-core");
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");

const STUDIO_URL = process.env.STUDIO_URL || "http://127.0.0.1:3001";
const OPS_URL = process.env.OPS_URL || "http://127.0.0.1:5274";
const STUDIO_KEY = process.env.API_KEY || "cs_demo_acme_key_12345678";
const OPS_KEY = process.env.OPS_KEY || "ops_demo_key_12345678";
const REPORT_DIR = path.resolve(
  process.env.A11Y_REPORT_DIR || path.join(ROOT, "docs/acceptance/final-completion-20261225"),
);
const SCREEN_DIR = path.join(REPORT_DIR, "screens");
fs.mkdirSync(SCREEN_DIR, { recursive: true });

const AXE_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"];
const THEMES = ["light", "dark"];
const VIEWPORTS = [
  { label: "1440", width: 1440, height: 1000 },
  { label: "768", width: 768, height: 1024 },
  { label: "390", width: 390, height: 844 },
  { label: "zoom200", width: 640, height: 512 },
];
const APPS = [
  {
    name: "studio",
    url: STUDIO_URL,
    key: STUDIO_KEY,
    keySelector: "#studio-api-key",
    connectName: "Connect workspace",
    loadedMarker: "Next best actions",
    navLabel: "Studio sections",
    tabs: [
      "Overview",
      "Features & Streams",
      "Rankers & Retrieval",
      "Recommendations",
      "Methods & Retrieval",
      "Experiments & OPE",
      "Rollout & API Keys",
    ],
    screenshots390: ["Overview", "Features & Streams", "Recommendations"],
  },
  {
    name: "ops",
    url: OPS_URL,
    key: OPS_KEY,
    keySelector: "#ops-key",
    connectName: /Enter Ops console/i,
    loadedMarker: "Rollouts by stage",
    navLabel: "Ops sections",
    tabs: ["Overview", "Tenants", "Stream Health", "Kill Switch & Audit", "Models & Indices"],
    screenshots390: ["Overview", "Stream Health"],
  },
];

const results = [];
const checks = [];
const pageErrors = [];
let axeVersion = axe.version;
const startedAt = new Date().toISOString();

function slug(value) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
}

function storageStateFor(url, theme) {
  return {
    cookies: [],
    origins: [
      {
        origin: new URL(url).origin,
        localStorage: [{ name: "causalstream.theme", value: theme }],
      },
    ],
  };
}

async function injectAxe(page) {
  await page.addScriptTag({ content: axe.source });
}

async function waitForViewReady(page, timeout = 20000) {
  await page.locator("main h1").first().waitFor({ timeout });
  await page.waitForFunction(
    () => {
      const main = document.querySelector("main");
      if (!main) return false;
      if (main.querySelector(".animate-spin")) return false;
      const statuses = Array.from(main.querySelectorAll('[role="status"]'))
        .map((node) => node.textContent || "")
        .join(" ");
      return !/Loading /.test(statuses);
    },
    null,
    { timeout },
  );
  await page.waitForTimeout(180);
}

async function openTab(page, app, label) {
  const nav = page.locator(`nav[aria-label="${app.navLabel}"]:visible`).first();
  await nav.getByRole("button", { name: label, exact: true }).click();
  await waitForViewReady(page);
}

async function auditScreen(page, meta) {
  const overflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  const overflowOk = overflow.scrollWidth <= overflow.innerWidth + 2;
  const axeResult = await page.evaluate(async (tags) => {
    const run = await window.axe.run(document, { runOnly: { type: "tag", values: tags } });
    return {
      violations: run.violations.map((violation) => ({
        id: violation.id,
        impact: violation.impact,
        help: violation.help,
        helpUrl: violation.helpUrl,
        nodes: violation.nodes.map((node) => ({
          target: node.target,
          html: (node.html || "").slice(0, 180),
          failureSummary: node.failureSummary || "",
        })),
      })),
      incomplete: run.incomplete.map((item) => ({
        id: item.id,
        impact: item.impact,
        nodes: item.nodes.length,
      })),
    };
  }, AXE_TAGS);
  const severe = axeResult.violations.filter(
    (violation) => violation.impact === "critical" || violation.impact === "serious",
  );
  const entry = {
    ...meta,
    overflow,
    overflowOk,
    violationCount: axeResult.violations.length,
    severeCount: severe.length,
    violations: axeResult.violations,
    incomplete: axeResult.incomplete,
  };
  results.push(entry);
  if (!overflowOk || severe.length > 0 || axeResult.violations.length > 0) {
    console.log(
      `[${meta.app}/${meta.screen}/${meta.theme}/${meta.viewport}] overflow=${overflowOk ? "ok" : "FAIL"} violations=${axeResult.violations.map((v) => `${v.id}:${v.impact}`).join(",") || "none"}`,
    );
  }
  return entry;
}

async function screenshot(page, app, screen, theme, viewportLabel) {
  const filename = `${app}-${slug(screen)}-${theme}-${viewportLabel}.png`;
  await page.screenshot({ path: path.join(SCREEN_DIR, filename), fullPage: true });
}

function recordCheck(name, ok, detail) {
  checks.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `: ${detail}` : ""}`);
}

async function runMatrix(browser) {
  for (const app of APPS) {
    for (const theme of THEMES) {
      const context = await browser.newContext({
        viewport: { width: 1440, height: 1000 },
        colorScheme: theme,
        storageState: storageStateFor(app.url, theme),
      });
      const page = await context.newPage();
      page.setDefaultTimeout(15000);
      page.on("pageerror", (error) => pageErrors.push(`${app.name}/${theme}: ${error.message}`));
      page.on("console", (message) => {
        if (message.type() === "error" && !message.text().includes("Failed to load resource")) {
          pageErrors.push(`${app.name}/${theme} console: ${message.text()}`);
        }
      });
      await page.goto(app.url, { waitUntil: "domcontentloaded" });
      await page.locator(app.keySelector).waitFor();
      await injectAxe(page);
      const appliedTheme = await page.evaluate(() => document.documentElement.dataset.theme);
      recordCheck(`${app.name}/${theme} connect gate theme applied`, appliedTheme === theme, appliedTheme);

      for (const viewport of VIEWPORTS) {
        await page.setViewportSize({ width: viewport.width, height: viewport.height });
        await page.waitForTimeout(150);
        await auditScreen(page, {
          app: app.name,
          screen: "Connect gate",
          theme,
          viewport: viewport.label,
        });
        if (viewport.label === "1440" || viewport.label === "390") {
          await screenshot(page, app.name, "Connect gate", theme, viewport.label);
        }
      }

      await page.setViewportSize({ width: 1440, height: 1000 });
      await page.locator(app.keySelector).fill(app.key);
      await page.getByRole("button", { name: app.connectName }).click();
      await page.getByText(app.loadedMarker, { exact: false }).first().waitFor({ timeout: 25000 });
      await waitForViewReady(page);

      for (const viewport of VIEWPORTS) {
        await page.setViewportSize({ width: viewport.width, height: viewport.height });
        await page.waitForTimeout(200);
        for (const tab of app.tabs) {
          await openTab(page, app, tab);
          await auditScreen(page, {
            app: app.name,
            screen: tab,
            theme,
            viewport: viewport.label,
          });
          if (viewport.label === "1440") {
            await screenshot(page, app.name, tab, theme, "1440");
          } else if (viewport.label === "390" && app.screenshots390.includes(tab)) {
            await screenshot(page, app.name, tab, theme, "390");
          }
        }
      }
      await context.close();
    }
  }
}

async function connectStudio(page, theme = "light") {
  await page.goto(STUDIO_URL, { waitUntil: "domcontentloaded" });
  await page.locator("#studio-api-key").waitFor();
  await page.locator("#studio-api-key").fill(STUDIO_KEY);
  await page.getByRole("button", { name: "Connect workspace", exact: true }).click();
  await page.getByText("Next best actions").first().waitFor({ timeout: 25000 });
  await waitForViewReady(page);
  const applied = await page.evaluate(() => document.documentElement.dataset.theme);
  if (applied !== theme) {
    await page.locator("button.theme-toggle:visible").first().click();
    await page.waitForFunction((expected) => document.documentElement.dataset.theme === expected, theme);
  }
}

async function runKeyboardAndDialogChecks(browser) {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    storageState: storageStateFor(STUDIO_URL, "light"),
  });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  page.on("pageerror", (error) => pageErrors.push(`keyboard: ${error.message}`));
  await connectStudio(page, "light");
  await injectAxe(page);

  // Fresh reload keeps sessionStorage, so the connected app is shown with a new
  // sequential focus starting point.
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.locator("a.skip-link").waitFor({ state: "attached" });
  await injectAxe(page);
  await page.keyboard.press("Tab");
  const firstFocus = await page.evaluate(() => ({
    skip: Boolean(document.activeElement?.classList.contains("skip-link")),
    text: document.activeElement?.textContent?.trim() || "",
  }));
  recordCheck("keyboard: first Tab on a fresh connected page focuses skip link", firstFocus.skip, firstFocus.text);

  const focusRing = await page.evaluate(() => {
    const el = document.activeElement;
    const style = el ? getComputedStyle(el) : null;
    return {
      outlineStyle: style?.outlineStyle || "none",
      outlineWidth: style?.outlineWidth || "0px",
      boxShadow: style?.boxShadow || "none",
    };
  });
  recordCheck(
    "keyboard: focused skip link has a visible focus indicator",
    focusRing.outlineStyle !== "none" && parseFloat(focusRing.outlineWidth) > 0,
    JSON.stringify(focusRing),
  );
  await page.keyboard.press("Enter");
  await page.waitForTimeout(200);
  const mainFocused = await page.evaluate(() => document.activeElement?.id || "");
  recordCheck("keyboard: Enter on skip link moves focus to main", mainFocused === "main", mainFocused);

  // Reverse-tab order from the first sidebar control.
  const overviewNav = page
    .locator('nav[aria-label="Studio sections"]:visible')
    .first()
    .getByRole("button", { name: "Overview", exact: true });
  await overviewNav.focus();
  await page.keyboard.press("Shift+Tab");
  const reverseFocus = await page.evaluate(() => ({
    tag: document.activeElement?.tagName || "",
    text: (document.activeElement?.textContent || "").trim().slice(0, 40),
  }));
  recordCheck(
    "keyboard: reverse Tab from the first nav item reaches the skip link",
    reverseFocus.tag === "A" && reverseFocus.text.includes("Skip to main content"),
    JSON.stringify(reverseFocus),
  );
  await page.keyboard.press("Tab");
  const forwardBack = await page.evaluate(() => (document.activeElement?.textContent || "").trim());
  recordCheck("keyboard: forward Tab returns to Overview nav", forwardBack === "Overview", forwardBack);

  // Sidebar palette trigger: open, dialog focus, Tab containment, Escape, focus restore.
  const effectiveTrigger = page.locator('button[aria-label$="open command palette"]:visible').first();
  await effectiveTrigger.evaluate((el) => el.setAttribute("data-a11y-trigger", "1"));
  await effectiveTrigger.click();
  const dialog = page.getByRole("dialog", { name: "Studio command palette" });
  await dialog.waitFor();
  const dialogState = await page.evaluate(() => {
    const openDialog = document.querySelector('[role="dialog"]');
    const active = document.activeElement;
    return {
      modal: openDialog?.getAttribute("aria-modal") === "true",
      focusInside: Boolean(openDialog && active && openDialog.contains(active)),
      role: active?.getAttribute("role") || active?.tagName || "",
    };
  });
  recordCheck(
    "dialog: palette opens as modal dialog with focus in search",
    dialogState.modal && dialogState.focusInside,
    JSON.stringify(dialogState),
  );
  await auditScreen(page, {
    app: "studio",
    screen: "Command palette (open)",
    theme: "light",
    viewport: "1440",
    phase: "keyboard",
  });
  await page.keyboard.press("Tab");
  const stillInside = await page.evaluate(() => {
    const openDialog = document.querySelector('[role="dialog"]');
    return Boolean(openDialog && document.activeElement && openDialog.contains(document.activeElement));
  });
  recordCheck("dialog: Tab stays inside the open palette", stillInside, "");
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  const restored = await page.evaluate(
    () => document.activeElement?.getAttribute("data-a11y-trigger") === "1",
  );
  recordCheck("dialog: Escape closes the palette and restores focus to its trigger", restored, "");
  await effectiveTrigger.evaluate((el) => el.removeAttribute("data-a11y-trigger"));

  // Keyboard shortcut toggles the palette and Escape closes it.
  await page.keyboard.press("Control+k");
  await dialog.waitFor();
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  recordCheck("dialog: Control+K opens and Escape closes the palette", true, "");

  await openTab(page, APPS[0], "Features & Streams");
  await injectAxe(page);
  await page.getByRole("button", { name: "Query durable history", exact: true }).click();
  const formError = page.locator('[role="alert"]').filter({ hasText: "Entity ID and a finite as_of_ts are required." });
  await formError.waitFor();
  recordCheck("forms: invalid durable-history query announces an alert", true, "");
  await auditScreen(page, {
    app: "studio",
    screen: "Features & Streams (form error)",
    theme: "light",
    viewport: "1440",
    phase: "keyboard",
  });
  await context.close();
}

async function runReducedMotionCheck(browser) {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    reducedMotion: "reduce",
    storageState: storageStateFor(STUDIO_URL, "light"),
  });
  const page = await context.newPage();
  await connectStudio(page, "light");
  await openTab(page, APPS[0], "Recommendations");
  const motion = await page.evaluate(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const candidates = Array.from(
      document.querySelectorAll(".btn-primary, .btn-ghost, .card, .palette, .rollout-fill"),
    ).slice(0, 10);
    const durations = candidates.map((el) => {
      const style = getComputedStyle(el);
      return {
        transition: style.transitionDuration,
        animation: style.animationDuration,
      };
    });
    return { media, durations };
  });
  const worst = motion.durations
    .flatMap((entry) => [entry.transition, entry.animation])
    .flatMap((value) => value.split(",").map((part) => parseFloat(part.trim()) || 0));
  const maxSeconds = worst.length > 0 ? Math.max(...worst) : 0;
  recordCheck(
    "reduced motion: prefers-reduced-motion applies and transitions/animations are suppressed",
    motion.media && maxSeconds <= 0.001,
    JSON.stringify({ media: motion.media, maxSeconds }),
  );
  await context.close();
}

const engineName = (process.env.PW_BROWSER || "chromium").toLowerCase();
const engines = { chromium, firefox, webkit };
if (!engines[engineName]) {
  throw new Error(`Unsupported PW_BROWSER=${engineName}; use chromium, firefox or webkit`);
}
const browser = await engines[engineName].launch({ headless: true });
let fatal = null;
try {
  await runMatrix(browser);
  await runKeyboardAndDialogChecks(browser);
  await runReducedMotionCheck(browser);
} catch (error) {
  fatal = String(error);
  console.error(`FATAL ${fatal}`);
} finally {
  await browser.close();
}

const grouped = {};
for (const entry of results) {
  const severe = entry.violations.filter((v) => v.impact === "critical" || v.impact === "serious");
  for (const violation of entry.violations) {
    const key = `${violation.id}:${violation.impact}`;
    grouped[key] ??= { count: 0, screens: new Set(), nodes: 0 };
    grouped[key].count += 1;
    grouped[key].screens.add(`${entry.app}/${entry.screen}/${entry.theme}/${entry.viewport}`);
    grouped[key].nodes += violation.nodes.length;
  }
  if (entry.incomplete && entry.incomplete.length > 0) {
    for (const item of entry.incomplete) {
      const key = `incomplete:${item.id}:${item.impact}`;
      grouped[key] ??= { count: 0, screens: new Set(), nodes: 0 };
      grouped[key].count += 1;
      grouped[key].screens.add(`${entry.app}/${entry.screen}/${entry.theme}/${entry.viewport}`);
      grouped[key].nodes += item.nodes;
    }
  }
  entry.severeCount = severe.length;
}
const summary = Object.fromEntries(
  Object.entries(grouped).map(([key, value]) => [
    key,
    { runs: value.count, nodes: value.nodes, screens: Array.from(value.screens) },
  ]),
);
const overflowFailures = results.filter((entry) => !entry.overflowOk);
const severeViolations = results.filter((entry) => entry.severeCount > 0);
const anyViolations = results.filter((entry) => entry.violationCount > 0);
const failedChecks = checks.filter((check) => !check.ok);
const ok =
  fatal === null &&
  anyViolations.length === 0 &&
  severeViolations.length === 0 &&
  overflowFailures.length === 0 &&
  failedChecks.length === 0 &&
  pageErrors.length === 0;

const report = {
  ok,
  startedAt,
  finishedAt: new Date().toISOString(),
  axeVersion,
  tags: AXE_TAGS,
  urls: { studio: STUDIO_URL, ops: OPS_URL },
  matrix: { apps: APPS.map((app) => app.name), tabs: Object.fromEntries(APPS.map((app) => [app.name, app.tabs])), themes: THEMES, viewports: VIEWPORTS },
  runs: results.length,
  failedChecks,
  pageErrors,
  overflowFailures: overflowFailures.map((entry) => ({
    app: entry.app,
    screen: entry.screen,
    theme: entry.theme,
    viewport: entry.viewport,
    overflow: entry.overflow,
  })),
  severeViolations: severeViolations.map((entry) => ({
    app: entry.app,
    screen: entry.screen,
    theme: entry.theme,
    viewport: entry.viewport,
    violations: entry.violations.filter((v) => v.impact === "critical" || v.impact === "serious"),
  })),
  anyViolationRuns: anyViolations.length,
  summary,
  checks,
  results,
  notes: [
    "Automated axe-core findings support but do not certify WCAG 2.2 AA conformance.",
    "zoom200 uses a 640x512 CSS viewport as the layout equivalent of 200% zoom on a 1280x1024 window; it is a reflow test, not a browser zoom UI test.",
    "Screen-reader output was not tested with NVDA/JAWS/VoiceOver; DOM semantics, accessible names, roles, live regions and focus behavior were checked.",
  ],
};
fs.writeFileSync(path.join(REPORT_DIR, "axe_report.json"), JSON.stringify(report, null, 2) + "\n");
fs.writeFileSync(
  path.join(REPORT_DIR, "axe_summary.txt"),
  [
    `ok=${ok} runs=${results.length} failed_checks=${failedChecks.length} overflow_failures=${overflowFailures.length} severe_runs=${severeViolations.length} page_errors=${pageErrors.length}`,
    ...Object.entries(summary).map(([key, value]) => `${key}: runs=${value.runs} nodes=${value.nodes}`),
  ].join("\n") + "\n",
);
console.log(
  JSON.stringify(
    {
      ok,
      runs: results.length,
      summary,
      failedChecks,
      pageErrors,
      overflowFailures: report.overflowFailures,
      severeViolationsCount: report.severeViolations.length,
      report: path.relative(ROOT, path.join(REPORT_DIR, "axe_report.json")),
    },
    null,
    2,
  ),
);
if (!ok) process.exitCode = 1;
