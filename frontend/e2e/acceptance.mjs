import assert from "node:assert/strict";
import { chromium, firefox, webkit } from "playwright";

// Requires a fresh empty demo tenant/catalog (the first UI step asserts empty states).
const STUDIO_URL = process.env.STUDIO_URL || "http://127.0.0.1:3001";
const API_URL = process.env.API_URL || "http://127.0.0.1:8100";
const API_KEY = process.env.API_KEY || "cs_demo_acme_key_12345678";
const OPS_URL = process.env.OPS_URL || "http://127.0.0.1:5274";
const OPS_KEY = process.env.OPS_KEY || "ops_demo_key_12345678";

const API_HEADERS = { "X-API-Key": API_KEY, "Content-Type": "application/json" };

async function api(method, path, body) {
  const response = await fetch(`${API_URL}${path}`, {
    method,
    headers: API_HEADERS,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }
  return { status: response.status, data };
}

function catalogItems() {
  return Array.from({ length: 16 }, (_, i) => {
    // Four coherent semantic groups (four items each) so a user's preference is learnable.
    const group = Math.floor(i / 4);
    const offset = i % 4;
    const embedding = [0.05 * (offset + 1), 0.05 * (offset + 1), 0.05 * (offset + 1), 0.05 * (offset + 1)];
    embedding[group] = 1.0;
    return {
      item_id: 100 + i,
      embedding,
      uplift: 0.1 + 0.02 * i,
      popularity: 16 - i,
      metadata: {
        categories: [`cat${group}`],
        price: 10 + i,
        seller: `s${i % 3}`,
        available: true,
        eligible: true,
      },
    };
  });
}

function interactionEvents() {
  const now = Date.now() / 1000;
  const events = [];
  // Each user clicks all four items in one category. The last click is the
  // temporal holdout and deliberately has no earlier impression so repetition
  // suppression does not remove the evaluation target.
  for (let user = 0; user < 8; user += 1) {
    const group = user % 4;
    for (let j = 0; j < 4; j += 1) {
      const itemId = 100 + group * 4 + j;
      if (j < 3) {
        events.push({
          event_id: `e2e-imp-${user}-${j}`,
          request_id: "e2e-req",
          item_id: itemId,
          event_type: "impression",
          user_id: `u${user}`,
          timestamp: now - 3600 + user * 60 + j,
        });
      }
      events.push({
        event_id: `e2e-clk-${user}-${j}`,
        request_id: "e2e-req",
        item_id: itemId,
        event_type: "click",
        user_id: `u${user}`,
        value: 1.0,
        timestamp: now - 3500 + user * 60 + j,
      });
    }
  }
  return events;
}

async function seed() {
  const before = await api("GET", "/v1/recommendations/overview");
  assert.equal(before.status, 200, "cannot read recommendations overview");
  assert.equal(before.data.catalog.items, 0, "e2e acceptance requires a fresh empty catalog/tenant");
  const catalog = await api("POST", "/v1/catalog/items", { items: catalogItems() });
  assert.equal(catalog.status, 200, `catalog seed failed: ${JSON.stringify(catalog.data)}`);
  const events = await api("POST", "/v1/events", { events: interactionEvents() });
  assert.equal(events.status, 200, `events seed failed: ${JSON.stringify(events.data)}`);
  assert.equal(events.data.accepted, 56, `expected 56 accepted seed events: ${JSON.stringify(events.data)}`);
}

async function connectStudio(page, apiKey = API_KEY) {
  await page.goto(STUDIO_URL, { waitUntil: "domcontentloaded" });
  await page.locator("#studio-api-key").fill(apiKey);
  await page.getByRole("button", { name: "Connect workspace", exact: true }).click();
  await page.getByText("Next best actions").waitFor({ timeout: 15000 });
}

async function openRecommendations(page) {
  await page.getByRole("button", { name: "Recommendations", exact: true }).click();
  await page.getByRole("heading", { name: "Recommendations", exact: true }).waitFor({ timeout: 10000 });
}

async function assertBasicAccessibility(page, label) {
  const audit = await page.evaluate(() => {
    const accessibleName = (element) => {
      const labelledby = element.getAttribute("aria-labelledby");
      if (labelledby) {
        const text = labelledby
          .split(/\s+/)
          .map((id) => document.getElementById(id)?.textContent || "")
          .join(" ")
          .trim();
        if (text) return text;
      }
      return (
        element.getAttribute("aria-label") ||
        element.getAttribute("title") ||
        element.innerText ||
        element.textContent ||
        ""
      ).trim();
    };
    const unlabeledControls = [];
    for (const element of document.querySelectorAll("button, a[href]")) {
      if (element.getAttribute("aria-hidden") === "true") continue;
      if (!accessibleName(element)) {
        unlabeledControls.push(`${element.tagName.toLowerCase()}:${element.outerHTML.slice(0, 100)}`);
      }
    }
    const unlabeledFields = [];
    for (const element of document.querySelectorAll("input:not([type=hidden]), select, textarea")) {
      const id = element.id;
      const hasLabel =
        (id && document.querySelector(`label[for="${CSS.escape(id)}"]`)) ||
        element.closest("label") ||
        element.getAttribute("aria-label") ||
        element.getAttribute("aria-labelledby");
      if (!hasLabel) unlabeledFields.push(`${element.tagName.toLowerCase()}#${id}`);
    }
    const imagesMissingAlt = Array.from(document.querySelectorAll("img")).filter(
      (image) => !image.hasAttribute("alt"),
    ).length;
    return {
      lang: document.documentElement.lang,
      h1: document.querySelectorAll("h1").length,
      skipLink: Boolean(document.querySelector("a.skip-link[href='#main']")),
      main: Boolean(document.querySelector("main#main, #main")),
      navLabels: Array.from(document.querySelectorAll("nav")).map(
        (nav) => nav.getAttribute("aria-label") || nav.getAttribute("aria-labelledby"),
      ),
      unlabeledControls,
      unlabeledFields,
      imagesMissingAlt,
    };
  });
  assert.ok(audit.lang, `${label}: html lang attribute missing`);
  assert.ok(audit.h1 >= 1, `${label}: expected an h1 heading`);
  assert.ok(audit.skipLink, `${label}: skip link to #main missing`);
  assert.ok(audit.main, `${label}: main landmark missing`);
  assert.ok(
    audit.navLabels.every(Boolean),
    `${label}: navigation landmark missing accessible label: ${JSON.stringify(audit.navLabels)}`,
  );
  assert.deepEqual(audit.unlabeledControls, [], `${label}: controls without accessible names`);
  assert.deepEqual(audit.unlabeledFields, [], `${label}: form fields without labels`);
  assert.equal(audit.imagesMissingAlt, 0, `${label}: image missing alt attribute`);
  // Sequential focus navigation starts from the last interacted element, so the
  // "first Tab on page load" check reloads the current tab. sessionStorage keeps the
  // connection, so this verifies the loaded workspace rather than a new tab's gate.
  const connectedBeforeReload = (await page.locator("#studio-api-key, #ops-key").count()) === 0;
  const activeTabLabel = await page.evaluate(() => {
    const active = Array.from(document.querySelectorAll('[aria-current="page"]')).find(
      (element) => element.offsetParent !== null,
    );
    if (!active) return "";
    const clone = active.cloneNode(true);
    clone.querySelectorAll('[aria-hidden="true"]').forEach((node) => node.remove());
    return (clone.textContent || "").trim();
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.locator("a.skip-link").waitFor({ state: "attached" });
  if (connectedBeforeReload) {
    await page.locator("#studio-api-key, #ops-key").waitFor({ state: "detached", timeout: 15000 });
    await page
      .locator("main#main h1, nav[aria-label]:visible")
      .first()
      .waitFor({ timeout: 15000 });
  }
  await page.keyboard.press("Tab");
  const focused = await page.evaluate(() => ({
    skipLink: Boolean(document.activeElement?.classList.contains("skip-link")),
    tag: document.activeElement?.tagName || "",
    connected:
      !document.querySelector("#studio-api-key, #ops-key") &&
      Boolean(document.querySelector("main#main")),
  }));
  assert.ok(
    focused.skipLink,
    `${label}: first Tab must focus the skip link, got ${focused.tag || "nothing"}`,
  );
  if (connectedBeforeReload) {
    assert.ok(focused.connected, `${label}: reload must stay in the connected workspace`);
  }
  if (connectedBeforeReload && activeTabLabel) {
    await page.getByRole("button", { name: activeTabLabel, exact: true }).first().click();
    await page.waitForFunction(
      (wanted) =>
        Array.from(document.querySelectorAll('[aria-current="page"]')).some((element) => {
          if (element.offsetParent === null) return false;
          const clone = element.cloneNode(true);
          clone.querySelectorAll('[aria-hidden="true"]').forEach((node) => node.remove());
          return (clone.textContent || "").trim() === wanted;
        }),
      activeTabLabel,
    );
  }
}

const engineName = (process.env.PW_BROWSER || "chromium").toLowerCase();
const engines = { chromium, firefox, webkit };
if (!engines[engineName]) {
  throw new Error(`Unsupported PW_BROWSER=${engineName}; use chromium, firefox or webkit`);
}
const browser = await engines[engineName].launch({ headless: true });
const results = [];
async function step(name, fn) {
  const started = Date.now();
  try {
    await fn();
    results.push({ name, ok: true, ms: Date.now() - started });
    console.log(`PASS ${name}`);
  } catch (error) {
    results.push({ name, ok: false, error: String(error) });
    console.log(`FAIL ${name}: ${error}`);
    throw error;
  }
}

try {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const consoleErrors = [];
  page.on("pageerror", (error) => consoleErrors.push(`pageerror: ${error.message}`));
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(`console: ${message.text()}`);
  });

  await step("Studio connect gate has accessible landmarks, skip link and setup guide", async () => {
    await page.goto(STUDIO_URL, { waitUntil: "domcontentloaded" });
    const gate = await page.evaluate(() => ({
      h1: document.querySelectorAll("h1").length,
      skip: Boolean(document.querySelector("a.skip-link[href='#studio-connect-main']")),
      main: Boolean(document.querySelector("main#studio-connect-main")),
      overflow: document.documentElement.scrollWidth > window.innerWidth + 2,
    }));
    assert.equal(gate.h1, 1, "Studio connect gate must have one h1");
    assert.ok(gate.skip, "Studio connect gate skip link missing");
    assert.ok(gate.main, "Studio connect main landmark missing");
    assert.equal(gate.overflow, false, "Studio connect gate overflows horizontally");
    await page.getByRole("button", { name: "View API setup guide", exact: true }).click();
    await page.getByRole("region", { name: "API setup guide" }).waitFor();
    await page.getByRole("button", { name: "Hide API setup guide", exact: true }).click();
    await page.getByRole("region", { name: "API setup guide" }).waitFor({ state: "hidden" });
  });

  await step("connect with invalid key shows error", async () => {
    await page.locator("#studio-api-key").fill("invalid-key");
    await page.getByRole("button", { name: "Connect workspace", exact: true }).click();
    await page.getByText(/Invalid.*API key|Unauthorized|401/i).first().waitFor({ timeout: 10000 });
  });

  await step("fresh workspace onboarding and empty catalog states", async () => {
    await page.reload({ waitUntil: "domcontentloaded" });
    await connectStudio(page);
    await page.getByRole("heading", { name: /Acme/i }).waitFor();
    const body = await page.locator("body").innerText();
    assert.match(body, /Next best actions/);
    assert.match(body, /Recommendations/);
    await openRecommendations(page);
    await page.getByText("Catalog is empty").waitFor();
    await page.locator("#rec-template option").first().waitFor({ state: "attached" });
    const previewButton = page.getByRole("button", { name: "Preview recommendations", exact: true });
    assert.equal(await previewButton.isDisabled(), true, "preview must be disabled with an empty catalog");
    await page.getByText("Catalog items are required before previewing.").waitFor();
  });

  await step("create a recommendation experience from a template", async () => {
    await page.locator("#rec-name").fill("UI Acceptance Experience");
    await page.getByRole("button", { name: "Create experience", exact: true }).click();
    await page.getByText("Recommendation experience created.").waitFor();
    await page.getByText("UI Acceptance Experience").first().waitFor();
    const overview = await api("GET", "/v1/recommendations/overview");
    assert.equal(overview.status, 200);
    assert.ok(overview.data.experiences.some((row) => row.name === "UI Acceptance Experience"));
  });

  await step("seed catalog and events through the customer API", async () => {
    await seed();
    const overview = await api("GET", "/v1/recommendations/overview");
    assert.equal(overview.data.catalog.items, 16);
    await page.getByRole("button", { name: "Refresh", exact: true }).click();
    await page.getByText("16 catalog items").first().waitFor();
    await page.getByText("Catalog is empty").waitFor({ state: "hidden" });
  });

  await step("preview validation rejects malformed context before calling the API", async () => {
    await page.locator("#rec-preview-user").fill("u0");
    await page.locator("#rec-preview-context").fill("{bad json");
    await page.getByRole("button", { name: "Preview recommendations", exact: true }).click();
    await page.getByText("Context features must be valid JSON").waitFor();
  });

  let previewBody = null;
  await step("preview calls the real API and renders slate, funnel and explanation", async () => {
    await page.locator("#rec-preview-user").fill("u0");
    await page.locator("#rec-preview-context").fill('{"device": 1, "hour": 20}');
    const responsePromise = page.waitForResponse(
      (response) => response.url().includes("/v1/recommendations/preview") && response.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Preview recommendations", exact: true }).click();
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    previewBody = await response.json();
    assert.ok(Array.isArray(previewBody.items) && previewBody.items.length > 0, "preview must return items");
    assert.ok(Array.isArray(previewBody.funnel) && previewBody.funnel.length > 0, "preview must return a funnel");
    assert.ok(previewBody.model && typeof previewBody.model.version === "string", "preview must return provenance");
    assert.ok(Array.isArray(previewBody.source_contributions), "preview must return source contributions");
    await page.getByText(/not a measured incremental outcome/i).first().waitFor();
    await page.getByText("Candidate funnel").waitFor();
    await page.getByText(/Model-ranked slate|Fallback slate/).waitFor();
    await page.locator("article").first().waitFor();
  });

  await step("evaluation calls the real API and renders metrics and observed outcomes", async () => {
    const responsePromise = page.waitForResponse(
      (response) => response.url().includes("/v1/recommendations/evaluate") && response.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Run evaluation", exact: true }).first().click();
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    const body = await response.json();
    assert.ok(body.report_id, "evaluation must return a report id");
    assert.ok(body.quality && body.quality.metrics, "evaluation must return quality metrics");
    assert.ok(
      Number(body.quality.metrics.ndcg_at_k) > 0,
      `evaluation must produce non-zero NDCG from seeded clicks: ${JSON.stringify(body.quality.metrics)}`,
    );
    await page.getByText("NDCG@K against baselines", { exact: true }).waitFor();
    await page.getByText("Observed business outcomes").waitFor();
    await page.getByText("Evaluated", { exact: true }).first().waitFor();
  });

  await step("network failure shows an error and Retry recovers", async () => {
    let failedOnce = false;
    await page.route("**/api/v1/recommendations/overview", async (route) => {
      if (!failedOnce) {
        failedOnce = true;
        await route.abort("failed");
      } else {
        await route.continue();
      }
    });
    await page.getByRole("button", { name: "Refresh", exact: true }).click();
    await page.getByText("Could not refresh recommendations").waitFor();
    await page.getByRole("button", { name: "Retry", exact: true }).click();
    await page.getByText("Could not refresh recommendations").waitFor({ state: "hidden" });
    await page.unroute("**/api/v1/recommendations/overview");
  });

  await step("keyboard, landmarks and basic accessibility checks pass", async () => {
    await assertBasicAccessibility(page, "Studio Recommendations");
  });

  await step("tablet and mobile layouts have no horizontal page overflow", async () => {
    for (const viewport of [
      { width: 768, height: 1024 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(viewport);
      await page.waitForTimeout(400);
      const overflow = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      }));
      assert.ok(
        overflow.scrollWidth <= overflow.innerWidth + 2,
        `${viewport.width}px overflow: scrollWidth=${overflow.scrollWidth} innerWidth=${overflow.innerWidth}`,
      );
      await page.getByRole("heading", { name: "Recommendations", exact: true }).waitFor();
    }
    await page.setViewportSize({ width: 1440, height: 1000 });
  });

  await step("Features & Streams exposes durable ingestion, dead letters and history queries", async () => {
    await page.getByRole("button", { name: "Features & Streams", exact: true }).click();
    await page.getByRole("heading", { name: "Features & Streams", exact: true }).waitFor();
    await page.getByRole("heading", { name: "Ingestion & recovery", exact: true }).waitFor();
    await page.getByRole("heading", { name: "Durable feature history", exact: true }).waitFor();
    await page.getByText("Ready").first().waitFor();

    const deadResponse = page.waitForResponse(
      (response) => response.url().includes("/v1/ingestion/dead-letters?") && response.request().method() === "GET",
    );
    await page.getByRole("button", { name: "Load dead letters", exact: true }).click();
    const dead = await deadResponse;
    assert.equal(dead.status(), 200);
    const deadBody = await dead.json();
    assert.ok(deadBody.count >= 1, "acceptance fixture must seed one durable dead letter");
    await page.getByRole("columnheader", { name: "Reason" }).waitFor();
    await page.getByRole("columnheader", { name: "Target" }).waitFor();

    const outcomeDeadResponse = page.waitForResponse(
      (response) =>
        response.url().includes("/v1/ingestion/dead-letters?scope=outcomes") &&
        response.request().method() === "GET",
    );
    await page.locator("#dlq-scope").selectOption("outcomes");
    await page.getByRole("button", { name: "Load dead letters", exact: true }).click();
    const outcomeDead = await outcomeDeadResponse;
    assert.equal(outcomeDead.status(), 200);
    const outcomeDeadBody = await outcomeDead.json();
    assert.equal(outcomeDeadBody.scope, "outcomes");
    assert.equal(outcomeDeadBody.count, 0);
    await page.getByText("decision/outcome log has no rejected entries waiting.").waitFor();
    await page.locator("#dlq-scope").selectOption("events");

    await page.getByRole("button", { name: "Query durable history", exact: true }).click();
    await page.getByText("Entity ID and a finite as_of_ts are required.").waitFor();
    await page.locator("#history-entity").fill("u1");
    await page.locator("#history-asof").fill("100");
    const historyResponse = page.waitForResponse(
      (response) => response.url().includes("/v1/features/history/query") && response.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Query durable history", exact: true }).click();
    const history = await historyResponse;
    assert.equal(history.status(), 200);
    await page.getByText("0 features", { exact: true }).waitFor();

    const replayPromise = page.waitForResponse(
      (response) => response.url().includes("/v1/ingestion/dead-letters/replay") && response.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Replay dead letters", exact: true }).click();
    const replay = await replayPromise;
    assert.equal(replay.status(), 200);
    const replayBody = await replay.json();
    assert.equal(replayBody.replayed + replayBody.failed.length, deadBody.count);
    assert.ok(replayBody.audit_id, "dead-letter replay must return an audit id");
    await page.getByText(/Dead-letter replay finished:/).waitFor();
  });

  await step("command palette navigates Studio views by keyboard", async () => {
    await page.getByRole("button", { name: /open command palette/i }).first().click();
    const search = page.getByPlaceholder("Search Studio views and commands…");
    await search.waitFor();
    await search.fill("Methods");
    await page.keyboard.press("Enter");
    await page.getByRole("heading", { name: "Methods & Retrieval", exact: true }).waitFor({ timeout: 10000 });
    await page.getByRole("button", { name: /open command palette/i }).first().waitFor();
  });

  await step("read-only key can preview but cannot create an experience", async () => {
    const keyResult = await api("POST", "/v1/keys", { name: "e2e-reader", scopes: ["read"] });
    assert.equal(keyResult.status, 200, JSON.stringify(keyResult.data));
    const reader = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const readerPage = await reader.newPage();
    await connectStudio(readerPage, keyResult.data.secret);
    await openRecommendations(readerPage);
    await readerPage.getByText("Catalog is empty").waitFor({ state: "hidden" });
    await readerPage.getByText("Read-only key: experience creation requires admin scope").waitFor();
    assert.equal(await readerPage.getByRole("button", { name: "Create experience", exact: true }).isDisabled(), true);
    await readerPage.getByText(/Running an evaluation requires the/i).waitFor();
    assert.equal(await readerPage.getByRole("button", { name: "Run evaluation", exact: true }).first().isDisabled(), true);
    await readerPage.locator("#rec-preview-user").fill("u0");
    const responsePromise = readerPage.waitForResponse(
      (response) => response.url().includes("/v1/recommendations/preview") && response.request().method() === "POST",
    );
    await readerPage.getByRole("button", { name: "Preview recommendations", exact: true }).click();
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    await readerPage.getByRole("button", { name: "Features & Streams", exact: true }).click();
    await readerPage.getByRole("heading", { name: "Features & Streams", exact: true }).waitFor();
    await readerPage.getByText(/Listing and replaying dead letters requires the/).waitFor();
    assert.equal(await readerPage.getByRole("button", { name: "Load dead letters", exact: true }).isDisabled(), true);
    assert.equal(await readerPage.getByRole("button", { name: "Replay dead letters", exact: true }).isDisabled(), true);
    await reader.close();
  });

  await step("Ops connect gate has accessible landmarks and skip link", async () => {
    const ops = await browser.newContext({ viewport: { width: 1366, height: 900 } });
    const opsPage = await ops.newPage();
    await opsPage.goto(OPS_URL, { waitUntil: "domcontentloaded" });
    const gate = await opsPage.evaluate(() => ({
      h1: document.querySelectorAll("h1").length,
      skip: Boolean(document.querySelector("a.skip-link[href='#ops-connect-main']")),
      main: Boolean(document.querySelector("main#ops-connect-main")),
      overflow: document.documentElement.scrollWidth > window.innerWidth + 2,
    }));
    assert.equal(gate.h1, 1, "Ops connect gate must have one h1");
    assert.ok(gate.skip, "Ops connect gate skip link missing");
    assert.ok(gate.main, "Ops connect main landmark missing");
    assert.equal(gate.overflow, false, "Ops connect gate overflows horizontally");
    await ops.close();
  });

  await step("Ops console sign-in and all tabs load real data", async () => {
    const ops = await browser.newContext({ viewport: { width: 1366, height: 900 } });
    const opsPage = await ops.newPage();
    await opsPage.goto(OPS_URL, { waitUntil: "domcontentloaded" });
    await opsPage.locator("#ops-key").fill(OPS_KEY);
    await opsPage.getByRole("button", { name: /Enter Ops console/i }).click();
    await opsPage.getByRole("button", { name: "Overview", exact: true }).waitFor({ timeout: 15000 });
    await assertBasicAccessibility(opsPage, "Ops Overview");
    await opsPage.getByText("Rollouts by stage").waitFor();
    await opsPage.getByText("Stream and serving snapshot").waitFor();
    await opsPage.getByText("Audit mirror & telemetry").waitFor();
    await opsPage.locator("dt", { hasText: /^OpenTelemetry bridge$/ }).waitFor();
    await opsPage.getByText(/No-op bridge|Recording via configured provider/).waitFor();
    await opsPage.setViewportSize({ width: 768, height: 1024 });
    await opsPage.waitForTimeout(400);
    const tabletOverflow = await opsPage.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    assert.ok(
      tabletOverflow.scrollWidth <= tabletOverflow.innerWidth + 2,
      `Ops tablet overflow: scrollWidth=${tabletOverflow.scrollWidth} innerWidth=${tabletOverflow.innerWidth}`,
    );
    await opsPage.setViewportSize({ width: 390, height: 844 });
    await opsPage.waitForTimeout(400);
    const mobileOverflow = await opsPage.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    assert.ok(
      mobileOverflow.scrollWidth <= mobileOverflow.innerWidth + 2,
      `Ops mobile overflow: scrollWidth=${mobileOverflow.scrollWidth} innerWidth=${mobileOverflow.innerWidth}`,
    );
    await opsPage.setViewportSize({ width: 1366, height: 900 });
    await opsPage.getByRole("button", { name: "Tenants", exact: true }).click();
    await opsPage.getByRole("heading", { name: "Tenants & quotas", exact: true }).waitFor();
    await opsPage.getByText("All tenants").waitFor();
    await opsPage.getByRole("button", { name: "Stream Health", exact: true }).click();
    await opsPage.getByRole("heading", { name: "Stream & engine health", exact: true }).waitFor();
    await opsPage.getByText("Alert conditions").waitFor();
    await opsPage.getByRole("heading", { name: "Durable ingestion & recovery", exact: true }).waitFor();
    await opsPage.getByRole("heading", { name: "Dead-letter triage", exact: true }).waitFor();
    await opsPage.getByRole("button", { name: "Load dead letters", exact: true }).waitFor();
    const opsDeadResponse = opsPage.waitForResponse(
      (response) => response.url().includes("/v1/ops/ingestion/dead-letters?") && response.request().method() === "GET",
    );
    await opsPage.getByRole("button", { name: "Load dead letters", exact: true }).click();
    const opsDead = await opsDeadResponse;
    assert.equal(opsDead.status(), 200);
    const opsDeadBody = await opsDead.json();
    assert.equal(opsDeadBody.tenant_id, "acme");
    assert.ok(opsDeadBody.count >= 1, "Ops triage must show the seeded dead letter");
    await opsPage.getByRole("columnheader", { name: "Reason" }).waitFor();
    const opsReplayPromise = opsPage.waitForResponse(
      (response) => response.url().includes("/v1/ops/ingestion/dead-letters/replay") && response.request().method() === "POST",
    );
    await opsPage.getByRole("button", { name: "Replay dead letters", exact: true }).click();
    const opsReplay = await opsReplayPromise;
    assert.equal(opsReplay.status(), 200);
    const opsReplayBody = await opsReplay.json();
    assert.ok(opsReplayBody.audit_id, "Ops dead-letter replay must return an audit id");
    await opsPage.getByText(/Dead-letter replay finished for acme/).waitFor();
    await opsPage.getByRole("button", { name: "Models & Indices", exact: true }).click();
    await opsPage.getByRole("heading", { name: "Models & indices", exact: true }).waitFor();
    await opsPage.getByText("Retrieval index health by tenant").waitFor();
    await opsPage.getByRole("button", { name: "Kill Switch & Audit", exact: true }).click();
    await opsPage.getByText("Tenant rollout states").waitFor({ timeout: 15000 });
    await opsPage.getByText("Audit & compliance log").waitFor();
    const opsBody = await opsPage.locator("body").innerText();
    assert.match(opsBody, /Acme|acme/);
    await opsPage.getByRole("button", { name: /open command palette/i }).first().click();
    const opsSearch = opsPage.getByPlaceholder("Search Ops views and commands…");
    await opsSearch.waitFor();
    await opsSearch.fill("Stream Health");
    await opsPage.keyboard.press("Enter");
    await opsPage.getByRole("heading", { name: "Stream & engine health", exact: true }).waitFor();
    await assertBasicAccessibility(opsPage, "Ops Stream Health");
    await ops.close();
  });

  await step("no uncaught browser errors during the Studio session", async () => {
    const relevant = consoleErrors.filter((line) => !line.includes("Failed to load resource"));
    assert.deepEqual(relevant, []);
  });

  await context.close();
  console.log(JSON.stringify({ ok: true, results, previewItems: previewBody?.items?.length ?? 0 }, null, 2));
} catch (error) {
  console.error(JSON.stringify({ ok: false, results }, null, 2));
  process.exitCode = 1;
} finally {
  await browser.close();
}
