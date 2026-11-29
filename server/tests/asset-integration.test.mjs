import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  classifyEvidence,
  dedupeAssets,
  normalizeAsset,
  parseAssetLabel,
  isFullPageLike,
  planImage,
} from "../assets/asset-model.js";
import { createAssetCatalog } from "../assets/asset-catalog.js";
import { formatAssetListing, buildAssetReply, composeAssetReply, assetEvidenceStatus, mdEscape } from "../assets/extraction-formatter.js";
import { detectExtractionIntent, planExtractionSubtasks } from "../assets/extraction-intent.js";
import { registerAssetRoutes } from "../assets/asset-routes.js";
import { createNativeResearchTools } from "../nasa-native/index.js";
import { createOrchestrator } from "../orchestrator.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE = JSON.parse(fs.readFileSync(path.join(here, "fixtures", "asset-store.json"), "utf8"));
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");
const DOC74 = FIXTURE.papers[0].documentId;
const DOC94 = FIXTURE.papers[1].documentId;

/** Stand-in for scientific-pdf-service: serves the stored assets and records every request. */
async function startFakePdfService({ failCrop = false, missing = [] } = {}) {
  const requests = [];
  const server = http.createServer((req, res) => {
    requests.push({ method: req.method, url: req.url });
    const url = new URL(req.url, "http://x");
    const json = (status, body) => { res.writeHead(status, { "content-type": "application/json" }); res.end(JSON.stringify(body)); };
    let m;
    if (req.method !== "GET") return json(405, { detail: "unexpected non-GET request" });
    if ((m = url.pathname.match(/^\/documents\/by-filename\/(.+)$/))) {
      const name = decodeURIComponent(m[1]);
      const paper = FIXTURE.papers.find((p) => p.sourceFile === name);
      if (!paper || missing.includes(name)) return json(404, { detail: "not registered" });
      return json(200, { document_id: paper.documentId });
    }
    if ((m = url.pathname.match(/^\/documents\/([a-f0-9]{64})\/assets$/))) {
      const store = FIXTURE.assets[m[1]];
      const kind = url.searchParams.get("kind");
      if (!store || !store[kind]) return json(404, { detail: "not extracted" });
      return json(200, { items: store[kind], updated_at: "fixture" });
    }
    if ((m = url.pathname.match(/^\/documents\/([a-f0-9]{64})\/pages\/(\d+)\/(crop|image)$/))) {
      if (m[3] === "crop" && failCrop) return json(400, { detail: "bbox outside page" });
      res.writeHead(200, { "content-type": "image/png" });
      return res.end(PNG);
    }
    return json(500, { detail: `unexpected path ${url.pathname}` });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { url: `http://127.0.0.1:${server.address().port}`, requests, close: () => new Promise((resolve) => server.close(resolve)) };
}

// Item lines only: the "Verification notice" blockquote explains the label, it does not apply it.
const itemLines = (markdown) => markdown.split("\n").filter((line) => !line.startsWith(">")).join("\n");

const inventory = FIXTURE.papers.map(({ sourceFile, title, year }) => ({ sourceFile, title, year }));
const makeCatalog = (pdfServiceUrl, extra = {}) => createAssetCatalog({ pdfServiceUrl, listPapers: async () => inventory, ttlMs: 0, ...extra });

// ---------------------------------------------------------------------------
// Model: evidence, labels, de-duplication
// ---------------------------------------------------------------------------

test("evidence: only a source-page review makes an asset verified; confidence never does", () => {
  const base = { table_id: "t", page_index: 3, bbox: [10, 10, 200, 200] };
  assert.equal(classifyEvidence("tables", { ...base, status: "visually_verified", visual_verification: { status: "verified_by_user", page_image_reviewed: true } }).state, "human_verified");
  // verified state without a page-image review is NOT verified
  assert.equal(classifyEvidence("tables", { ...base, visual_verification: { status: "verified_by_user", page_image_reviewed: false } }).state, "machine_candidate");
  // high heuristic confidence is not verification
  assert.equal(classifyEvidence("equations", { ...base, confidence: 0.99, visual_verification: { status: "pending", page_image_reviewed: false } }).humanVerified, false);
  // a table with pending formula cells is only partially verified
  const partial = classifyEvidence("tables", { ...base, status: "partially_verified", formula_cells_pending: 3, visual_verification: { status: "verified_by_user", page_image_reviewed: true } });
  assert.equal(partial.state, "partially_verified");
  assert.equal(partial.evidenceEligible, false);
  // rejected is never eligible
  assert.equal(classifyEvidence("figures", { ...base, visual_verification: { status: "rejected_by_user", page_image_reviewed: true } }).state, "rejected");
});

test("labels: figure and table numbers parse across formats", () => {
  assert.equal(parseAssetLabel("figures", "FIGURE\n7.4.3b.--Impingement"), "7.4.3b");
  assert.equal(parseAssetLabel("figures", "Fig. B-5."), "b-5");
  assert.equal(parseAssetLabel("figures", "Figure 3.Effect of damping"), "3");
  assert.equal(parseAssetLabel("tables", "TABLE 7.2.5a. Properties"), "7.2.5a");
  assert.equal(parseAssetLabel("figures", ""), null);
  // OCR variants stay distinct instead of collapsing to "1"
  assert.equal(parseAssetLabel("figures", "Fig. 1.l.la. The typical components"), "1.l.la");
  assert.equal(parseAssetLabel("figures", "Fig. 1.l.lb. This represents"), "1.l.lb");
});

test("dedupe: different figure numbers on one page are never merged, even with identical whole-page regions", () => {
  const fig = (id, caption, bbox, status = "caption_and_visual_candidate") =>
    normalizeAsset("figures", { figure_id: id + "-aaaaaaaa", page_index: 24, caption, bbox, status, latest_scan_match: false }, { documentId: DOC74, sourceFile: "x.pdf" });
  const { assets } = dedupeAssets("figures", [
    fig("a", "Fig. 2.4.1b.", [0, 0, 533, 739]),
    fig("b", "FIGURE 2.4.1a.--Correlation", [0, 0, 533, 739]),
    fig("c", "Fig. 1.l.la. The typical components", [10, 10, 300, 300]),
    fig("d", "Fig. 1.l.lb. This represents", [10, 10, 300, 300]),
    fig("e", "FIGURE 2.4.1a.--Correlation of heat transfer", [83, 391, 465, 614]),
  ]);
  assert.equal(assets.length, 4);
  const merged = assets.find((x) => x.label === "2.4.1a");
  assert.equal(merged.provenance.duplicatesMerged, 1);
});

test("full-page regions are not treated as an isolated figure", () => {
  assert.equal(isFullPageLike([0, 0, 591.12, 783.36]), true);
  assert.equal(isFullPageLike([74, 92, 460, 606]), false);
});

test("dedupe: real stored figures collapse to one record per figure and keep provenance", () => {
  const raw = FIXTURE.assets[DOC74].figures;
  const records = raw.map((item) => normalizeAsset("figures", item, { documentId: DOC74, sourceFile: "19740023268.pdf" }));
  const { assets, stats } = dedupeAssets("figures", records);
  assert.equal(stats.storedRecords, raw.length);
  assert.ok(stats.distinctAssets < raw.length, "fixture contains duplicates that must merge");
  assert.equal(stats.distinctAssets + stats.duplicatesMerged, stats.storedRecords);
  // every stored id is accounted for exactly once
  const accounted = assets.flatMap((a) => a.provenance.storedIds);
  assert.equal(new Set(accounted).size, raw.length);
  // no two distinct records share a page + label
  const keys = assets.filter((a) => a.label).map((a) => `${a.pageIndex}|${a.label}`);
  assert.equal(new Set(keys).size, keys.length);
  // when a located region exists in a cluster, the representative is located and not full-page
  for (const asset of assets) {
    const members = records.filter((r) => asset.provenance.storedIds.includes(r.id));
    if (members.some((m) => m.regionLocated && m.provenance.latestScanMatch)) {
      assert.equal(asset.regionLocated, true, `cluster ${asset.id} should keep the located region`);
    }
    assert.equal(asset.humanVerified, false);
  }
});

test("dedupe never lets a verified record's status transfer to a different record", () => {
  const verified = normalizeAsset("tables", { table_id: "A", page_index: 1, caption: "TABLE 2. Verified one", bbox: [0, 0, 100, 100], rows: [["a"]], status: "visually_verified", visual_verification: { status: "verified_by_user", page_image_reviewed: true } }, { documentId: DOC94, sourceFile: "x.pdf" });
  const machine = normalizeAsset("tables", { table_id: "B", page_index: 1, caption: "TABLE 2. Verified one", bbox: [0, 0, 100, 100], rows: [["b"]], status: "candidate_requires_visual_verification" }, { documentId: DOC94, sourceFile: "x.pdf" });
  const { assets } = dedupeAssets("tables", [machine, verified]);
  assert.equal(assets.length, 1);
  assert.equal(assets[0].id, "A");
  assert.deepEqual(assets[0].rows, [["a"]]);
  // the other direction: if the verified record is stale and distinct on another page it stays separate
  const other = normalizeAsset("tables", { table_id: "C", page_index: 9, caption: "TABLE 2. Verified one", rows: [["c"]], status: "candidate_requires_visual_verification" }, { documentId: DOC94, sourceFile: "x.pdf" });
  assert.equal(dedupeAssets("tables", [verified, other]).assets.length, 2);
});

test("equations: identical text at different places is kept; same place is merged", () => {
  const eq = (id, text, bbox) => normalizeAsset("equations", { equation_id: id, page_index: 2, raw_text: text, bbox }, { documentId: DOC94, sourceFile: "x.pdf" });
  const { assets } = dedupeAssets("equations", [
    eq("1", "x = y + z", [10, 10, 100, 30]),
    eq("2", "x = y + z", [10, 11, 101, 31]),
    eq("3", "x = y + z", [10, 300, 100, 320]),
  ]);
  assert.equal(assets.length, 2);
});

test("image plan: only a real isolated region is cropped; otherwise the whole original page", () => {
  const located = normalizeAsset("figures", { figure_id: "f1", page_index: 4, caption: "Figure 1. A located figure", status: "caption_and_visual_candidate", bbox: [74, 92, 460, 606] }, { documentId: DOC74, sourceFile: "x.pdf" });
  const notLocated = normalizeAsset("figures", { figure_id: "f2", page_index: 4, caption: "Figure 2. Not located", status: "caption_candidate_visual_region_not_located", bbox: [70, 650, 400, 670] }, { documentId: DOC74, sourceFile: "x.pdf" });
  const fullPage = normalizeAsset("figures", { figure_id: "f3", page_index: 4, caption: "Figure 3. Whole page", status: "caption_and_visual_candidate", bbox: [0, 0, 591.12, 783.36] }, { documentId: DOC74, sourceFile: "x.pdf" });
  assert.equal(planImage(located, "crop").type, "region");
  assert.match(planImage(located, "crop").path, /\/pages\/4\/crop\?bbox=74\.00,92\.00,460\.00,606\.00&scale=/);
  assert.equal(planImage(notLocated, "crop").type, "page");
  assert.equal(planImage(fullPage, "crop").type, "page");
  assert.equal(planImage(located, "page").type, "page");
});

// ---------------------------------------------------------------------------
// Catalog against a stand-in PDF service
// ---------------------------------------------------------------------------

test("catalog: complete, reconciled, source-referenced and never triggers extraction", async () => {
  const service = await startFakePdfService();
  try {
    const catalog = makeCatalog(service.url);
    for (const kind of ["equations", "tables", "figures"]) {
      const result = await catalog.query({ kind });
      const stored = FIXTURE.papers.reduce((n, p) => n + FIXTURE.assets[p.documentId][kind].length, 0);
      assert.equal(result.scope, "all-indexed-papers");
      assert.equal(result.complete, true);
      assert.equal(result.truncated, false);
      assert.equal(result.counts.storedRecords, stored);
      assert.equal(result.counts.distinctAssets + result.counts.duplicatesMerged, stored);
      assert.equal(result.counts.returned, result.counts.matching);
      assert.equal(result.items.length, result.counts.distinctAssets, "no silent cap");
      assert.ok(result.items.every((item) => item.sourceFile && item.sourceFile.endsWith(".pdf") && Number.isInteger(item.physicalPdfPage) && item.documentId), "every item has a source-page reference");
      assert.equal(new Set(result.items.map((i) => `${i.documentId}:${i.id}`)).size, result.items.length, "no duplicate ids");
      // sorted by paper, then page
      for (let i = 1; i < result.items.length; i += 1) {
        const a = result.items[i - 1]; const b = result.items[i];
        if (a.sourceFile === b.sourceFile) assert.ok(a.physicalPdfPage <= b.physicalPdfPage);
      }
    }
    assert.ok(service.requests.every((r) => r.method === "GET"), "read-only");
    assert.ok(service.requests.every((r) => !/extract|jobs|verify|reextract/i.test(r.url)), "no extraction routes were called");
  } finally { await service.close(); }
});

test("catalog: single paper, page range, label and evidence filters", async () => {
  const service = await startFakePdfService();
  try {
    const catalog = makeCatalog(service.url);
    const single = await catalog.query({ kind: "tables", sourceFile: "19940018573.pdf" });
    assert.equal(single.scope, "single-paper");
    assert.equal(single.items.length, FIXTURE.assets[DOC94].tables.length);
    const verified = await catalog.query({ kind: "tables", evidence: "verified" });
    assert.equal(verified.items.length, 1);
    assert.equal(verified.items[0].humanVerified, true);
    assert.equal(verified.items[0].evidenceEligible, true);
    const unverified = await catalog.query({ kind: "tables", evidence: "unverified" });
    assert.ok(unverified.items.every((i) => !i.humanVerified));
    const all = await catalog.query({ kind: "figures", sourceFile: "19740023268.pdf" });
    const pageOfFirst = all.items[0].physicalPdfPage;
    const onePage = await catalog.query({ kind: "figures", sourceFile: "19740023268.pdf", pageStart: pageOfFirst });
    assert.ok(onePage.items.length >= 1 && onePage.items.every((i) => i.physicalPdfPage === pageOfFirst));
    const labelled = all.items.find((i) => i.label);
    const byLabel = await catalog.query({ kind: "figures", sourceFile: "19740023268.pdf", label: labelled.label });
    assert.ok(byLabel.items.length >= 1 && byLabel.items.every((i) => i.label === labelled.label));
    const paged = await catalog.query({ kind: "figures", sourceFile: "19740023268.pdf", limit: 5, offset: 5 });
    assert.equal(paged.items.length, 5);
    assert.equal(paged.complete, false);
    assert.equal(paged.truncated, true);
    assert.equal(paged.nextOffset, 10);
    assert.equal(paged.items[0].id, all.items[5].id);
  } finally { await service.close(); }
});

test("catalog: an unreadable paper is reported, never silently counted as empty", async () => {
  const service = await startFakePdfService({ missing: ["19940018573.pdf"] });
  try {
    const result = await makeCatalog(service.url).query({ kind: "equations" });
    assert.equal(result.complete, false);
    assert.equal(result.unavailable.length, 1);
    assert.equal(result.unavailable[0].sourceFile, "19940018573.pdf");
    assert.ok(result.items.length > 0);
    const markdown = formatAssetListing(result).markdown;
    assert.match(markdown, /Incomplete result/);
    assert.match(markdown, /19940018573\.pdf/);
  } finally { await service.close(); }
  const down = await makeCatalog("http://127.0.0.1:9").query({ kind: "figures" });
  assert.equal(down.complete, false);
  assert.equal(down.items.length, 0);
  assert.match(formatAssetListing(down).markdown, /Incomplete result/);
});

// ---------------------------------------------------------------------------
// Formatter
// ---------------------------------------------------------------------------

test("formatter: lists every item with page reference, honest labels and original-image links", async () => {
  const service = await startFakePdfService();
  try {
    const result = await makeCatalog(service.url).query({ kind: "figures", sourceFile: "19740023268.pdf" });
    const { markdown, structured } = formatAssetListing(result, { assetBaseUrl: "http://localhost:5000", richLimit: 10 });
    assert.equal(structured.items.length, result.items.length);
    assert.equal(structured.complete, true);
    // every item is in the text exactly once via its image or source-page URL
    for (const item of result.items) {
      const needle = `/api/assets/figures/${item.documentId}/${item.id}/image`;
      assert.ok(markdown.includes(needle), `missing ${item.id}`);
      assert.ok(markdown.includes(`p.${item.physicalPdfPage}`) || markdown.includes(`PDF page ${item.physicalPdfPage}`));
    }
    assert.match(markdown, /Verification notice/);
    assert.doesNotMatch(itemLines(markdown), /(^|[^n])\bVerified against source page/m, "no machine candidate may be labelled verified");
    assert.match(markdown, /Unverified machine candidate/);
    assert.match(markdown, new RegExp(`\\*\\*${result.items.length} distinct figures\\*\\*`));
    assert.match(markdown, /every remaining item is listed/);
    // not-located figures are never shown as a crop of the caption
    for (const item of structured.items.filter((i) => i.regionLocated === false)) assert.equal(item.image.type, "page");
    assert.ok(structured.items.every((i) => i.image.crop.startsWith("http://localhost:5000/api/assets/")));
  } finally { await service.close(); }
});

test("formatter: the chat payload is capped for the gallery but the text listing stays complete and resumable", async () => {
  const service = await startFakePdfService();
  try {
    const result = await makeCatalog(service.url).query({ kind: "equations" });
    const { markdown, structured } = formatAssetListing(result, { assetBaseUrl: "http://h", galleryMaxItems: 25 });
    assert.equal(structured.items.length, 25);
    assert.equal(structured.truncated, true);
    assert.equal(structured.nextOffset, 25);
    assert.equal(structured.counts.matching, result.items.length);
    assert.deepEqual(structured.query, { kind: "equations", sourceFile: [], pageStart: null, pageEnd: null, label: null, evidence: "all" });
    // the Markdown still lists every equation
    for (const item of result.items) assert.ok(markdown.includes(item.id), `equation ${item.id} missing from the text listing`);
  } finally { await service.close(); }
});

test("formatter: a verified table is labelled verified; unverified tables are not", async () => {
  const service = await startFakePdfService();
  try {
    const result = await makeCatalog(service.url).query({ kind: "tables", sourceFile: "19940018573.pdf" });
    const markdown = formatAssetListing(result, {}).markdown;
    assert.match(markdown, /Verified against source page/);
    assert.match(markdown, /1 human-verified/);
    const unverifiedOnly = await makeCatalog(service.url).query({ kind: "tables", sourceFile: "19740023268.pdf" });
    const md2 = formatAssetListing(unverifiedOnly, {}).markdown;
    assert.match(md2, /0 human-verified/);
    assert.doesNotMatch(itemLines(md2), /(^|[^n])\bVerified against source page/m);
    assert.match(assetEvidenceStatus(unverifiedOnly), /^UNVERIFIED MACHINE CANDIDATES/);
    assert.match(assetEvidenceStatus(await makeCatalog(service.url).query({ kind: "tables" })), /^MIXED/);
  } finally { await service.close(); }
});

test("formatter: PDF-sourced text cannot inject markup", () => {
  assert.equal(mdEscape("<script>alert(1)</script> [x](y) *b* a&b"), "&lt;script&gt;alert(1)&lt;/script&gt; \\[x\\](y) \\*b\\* a&amp;b");
  const data = { kind: "figures", scope: "single-paper", complete: true, papers: [{ sourceFile: "x.pdf", title: "T" }], unavailable: [], counts: { storedRecords: 1, distinctAssets: 1, duplicatesMerged: 0, matching: 1, offset: 0, returned: 1, humanVerified: 0, partiallyVerified: 0, machineCandidates: 1, rejected: 0, withRegionImage: 0, pageImageOnly: 1 }, items: [{ id: "abcdefgh1", kind: "figures", documentId: DOC74, sourceFile: "x.pdf", physicalPdfPage: 3, printedPage: null, pageIndex: 2, caption: "<img src=x onerror=alert(1)>", label: null, regionLocated: false, evidence: { state: "machine_candidate" }, provenance: {}, warnings: [], image: { type: "page", crop: "/c", thumb: "/t", full: "/f", page: "/p" } }] };
  const out = formatAssetListing(data).markdown;
  assert.ok(!out.includes("<img"), "no raw HTML tag from PDF text may survive");
  assert.ok(out.includes("&lt;img"));
});

// ---------------------------------------------------------------------------
// Intent
// ---------------------------------------------------------------------------

test("intent: listing requests are detected; topical and analytical ones are not", () => {
  const cases = [
    ["Show me all equations from the 1972 paper", { enumerate: true, kinds: ["equations"], years: [1972] }],
    ["List every figure in 19740023268.pdf", { enumerate: true, kinds: ["figures"], sourceFiles: ["19740023268.pdf"] }],
    ["extract all tables across the indexed papers", { enumerate: true, kinds: ["tables"] }],
    ["Give me all equations, tables and figures", { enumerate: true, kinds: ["equations", "tables", "figures"] }],
    ["show Figure 3 from 19740023268.pdf", { enumerate: true, kinds: ["figures"], label: "3" }],
    ["list the equations on pages 12-14 of 19720026079.pdf", { enumerate: true, kinds: ["equations"], pageStart: 12, pageEnd: 14 }],
    ["show equations about acoustic damping", { enumerate: false }],
    ["how many figures are in the collection", { enumerate: false }],
    ["what does the combustion instability paper conclude", { enumerate: false, kinds: [] }],
    ["explain all equations in the 1972 paper", { enumerate: false }],
    ["show me a figure of the injector", { enumerate: false }],
    ["all tables from 19720026079.pdf", { enumerate: true, kinds: ["tables"] }],
    ["What are all the figures in the 1974 paper", { enumerate: true, kinds: ["figures"], years: [1974] }],
    ["list the figures", { enumerate: true, kinds: ["figures"] }],
    ["show figures from 19740023268.pdf", { enumerate: true, kinds: ["figures"] }],
  ];
  for (const [question, expected] of cases) {
    const intent = detectExtractionIntent(question);
    for (const [key, value] of Object.entries(expected)) assert.deepEqual(intent[key], value, `${question} -> ${key}`);
  }
  const tasks = planExtractionSubtasks(detectExtractionIntent("show all equations and tables from the 1972 paper"), {}, "m1");
  assert.deepEqual(tasks.map((t) => t.assetArgs.kind), ["equations", "tables"]);
  assert.deepEqual(tasks[0].assetArgs.years, [1972]);
  assert.ok(tasks.every((t) => t.tool === "listResearchAssets"));
});

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

function fakeApp() {
  const routes = new Map();
  return { routes, get: (route, handler) => routes.set(route, handler) };
}
function fakeRes() {
  const res = { statusCode: 200, headers: {}, body: null,
    status(code) { res.statusCode = code; return res; },
    set(h) { Object.assign(res.headers, h); return res; },
    json(body) { res.body = body; return res; },
    end(body) { res.body = body; return res; } };
  return res;
}

test("routes: image proxy serves original-PDF images, falls back to the page, and validates input", async () => {
  const service = await startFakePdfService();
  try {
    const catalog = makeCatalog(service.url);
    const app = fakeApp();
    registerAssetRoutes(app, { catalog });
    const list = await catalog.query({ kind: "figures", sourceFile: "19740023268.pdf" });
    const located = list.items.find((i) => i.image.type === "region");
    const image = app.routes.get("/api/assets/:kind/:documentId/:assetId/image");

    let res = fakeRes();
    await image({ params: { kind: "figures", documentId: located.documentId, assetId: located.id }, query: {} }, res);
    assert.equal(res.statusCode, 200);
    assert.equal(res.headers["Content-Type"], "image/png");
    assert.equal(res.headers["X-Image-Source"], "original-pdf-region-crop");
    assert.ok(Buffer.isBuffer(res.body));
    assert.ok(service.requests.some((r) => /\/pages\/\d+\/crop\?bbox=/.test(r.url)));

    // a merged-away id still resolves to the representative
    const withDupes = list.items.find((i) => i.provenance.storedIds.length > 1);
    const mergedId = withDupes.provenance.storedIds.find((id) => id !== withDupes.id);
    res = fakeRes();
    await image({ params: { kind: "figures", documentId: withDupes.documentId, assetId: mergedId }, query: { variant: "page" } }, res);
    assert.equal(res.statusCode, 200);
    assert.equal(res.headers["X-Image-Source"], "original-pdf-page");

    // not-located figure => whole original page, never a caption crop
    const notLocated = list.items.find((i) => i.image.type === "page");
    const before = service.requests.length;
    res = fakeRes();
    await image({ params: { kind: "figures", documentId: notLocated.documentId, assetId: notLocated.id }, query: {} }, res);
    assert.equal(res.headers["X-Image-Source"], "original-pdf-page");
    assert.ok(service.requests.slice(before).every((r) => !/crop/.test(r.url)));

    // validation
    res = fakeRes();
    await image({ params: { kind: "secrets", documentId: DOC74, assetId: "x" }, query: {} }, res);
    assert.equal(res.statusCode, 400);
    res = fakeRes();
    await image({ params: { kind: "figures", documentId: "../../etc/passwd", assetId: located.id }, query: {} }, res);
    assert.equal(res.statusCode, 400);
    res = fakeRes();
    await image({ params: { kind: "figures", documentId: DOC74, assetId: "does-not-exist-123" }, query: {} }, res);
    assert.equal(res.statusCode, 404);

    // paged JSON
    const query = app.routes.get("/api/assets/:kind");
    res = fakeRes();
    await query({ params: { kind: "figures" }, query: { sourceFile: "19740023268.pdf", limit: "4" }, protocol: "http", get: () => "localhost:5000" }, res);
    assert.equal(res.body.items.length, 4);
    assert.equal(res.body.nextOffset, 4);
    assert.ok(res.body.items[0].image.crop.startsWith("http://localhost:5000/api/assets/figures/"));
  } finally { await service.close(); }
});

test("routes: a crop the PDF service rejects falls back to the original page image", async () => {
  const service = await startFakePdfService({ failCrop: true });
  try {
    const catalog = makeCatalog(service.url);
    const located = (await catalog.query({ kind: "figures", sourceFile: "19740023268.pdf" })).items.find((i) => i.image.type === "region");
    const image = await catalog.fetchImage("figures", located.documentId, located.id, "crop");
    assert.equal(image.ok, true);
    assert.equal(image.fellBackToPage, true);
  } finally { await service.close(); }
});

// ---------------------------------------------------------------------------
// End to end through the patched native tools and orchestrator
// ---------------------------------------------------------------------------

function makeAgent(pdfServiceUrl, calls) {
  const collection = {
    count: async () => inventory.length,
    get: async () => ({
      ids: inventory.map((p) => p.sourceFile),
      metadatas: inventory.map((p) => ({ sourceFile: p.sourceFile, title: p.title, year: p.year, pageStart: 1, pageEnd: 1 })),
    }),
  };
  const tools = createNativeResearchTools({ nasaCollection: collection, embed: async () => [], retrieveDocs: async () => [], pdfServiceUrl });
  const callModel = async (_key, system, user) => {
    calls.push({ system, user });
    if (/execution planner/i.test(system)) {
      return JSON.stringify({
        task_summary: "x", primary_model: "m1",
        subtasks: [{ id: "t1", title: "Search", search_query: "q", instruction: "i", depends_on: [], model: "m1", tool: "searchNasaByFilters", requestedYears: [], sourceFiles: [], paperTitles: [], pageStart: null, pageEnd: null, reason: "r" }],
      });
    }
    return "SYNTHESIZED ANSWER";
  };
  const orchestrator = createOrchestrator({ models: { m1: { description: "fake" } }, callModel, retrieve: async () => ({ context: "", sources: [] }), tools, cooldownMs: 0 });
  return { orchestrator, tools };
}

test("native tool: listResearchAssets returns the whole collection; the old 30/100 cap is gone", async () => {
  const service = await startFakePdfService();
  try {
    const { tools } = makeAgent(service.url, []);
    const data = JSON.parse(await tools.call("listResearchAssets", { kind: "figures" }));
    const direct = await makeCatalog(service.url).query({ kind: "figures" });
    assert.equal(data.items.length, direct.items.length);
    assert.ok(data.items.length > 30, "fixture must exceed the former 30-item default");
    const legacy = JSON.parse(await tools.call("extractResearchFigures", { sourceFile: "19740023268.pdf" }));
    assert.ok(legacy.items.length > 30);
    assert.equal(legacy.complete, true);
    // explicit limits are honoured but reported as truncation, never presented as complete
    const limited = JSON.parse(await tools.call("listResearchAssets", { kind: "figures", limit: 5 }));
    assert.equal(limited.items.length, 5);
    assert.equal(limited.complete, false);
    assert.equal(limited.truncated, true);
    assert.ok(service.requests.every((r) => r.method === "GET"));
    await assert.rejects(() => tools.call("listResearchAssets", { kind: "pictures" }), /kind must be/);
  } finally { await service.close(); }
});

test("agent: 'show all figures' returns the complete deterministic listing without LLM synthesis", async () => {
  const service = await startFakePdfService();
  try {
    const calls = [];
    const { orchestrator } = makeAgent(service.url, calls);
    const out = await orchestrator.answer("Show all figures from 19740023268.pdf", undefined, { domain: "NASA", assetBaseUrl: "http://localhost:5000" });
    const direct = await makeCatalog(service.url).query({ kind: "figures", sourceFile: "19740023268.pdf" });
    assert.equal(out.assets.length, 1);
    assert.equal(out.assets[0].items.length, direct.items.length);
    assert.match(out.reply, new RegExp(`${direct.items.length} distinct figures`));
    assert.match(out.reply, /Unverified machine candidate/);
    assert.doesNotMatch(out.reply, /SYNTHESIZED ANSWER/);
    assert.ok(!calls.some((c) => /research assistant/i.test(c.system)), "synthesis model was not called for a pure listing");
    assert.ok(out.reply.includes("http://localhost:5000/api/assets/figures/"));
    assert.ok(service.requests.every((r) => r.method === "GET" && !/extract/i.test(r.url)));
    // the first assets chunk is JSON-serialisable for /api/chat
    assert.doesNotThrow(() => JSON.stringify(out.assets));
  } finally { await service.close(); }
});

test("agent: collection-wide request covers every kind and every paper", async () => {
  const service = await startFakePdfService();
  try {
    const { orchestrator } = makeAgent(service.url, []);
    const out = await orchestrator.answer("List all equations, tables and figures across the indexed papers", undefined, { domain: "NASA", assetBaseUrl: "http://x" });
    assert.deepEqual(out.assets.map((a) => a.kind).sort(), ["equations", "figures", "tables"]);
    for (const section of out.assets) {
      assert.equal(section.scope, "all-indexed-papers");
      assert.equal(section.complete, true);
      assert.deepEqual([...new Set(section.items.map((i) => i.sourceFile))].sort().every((f) => inventory.some((p) => p.sourceFile === f)), true);
    }
    const tables = out.assets.find((a) => a.kind === "tables");
    assert.equal(tables.counts.humanVerified, 1);
    assert.match(out.reply, /1 human-verified/);
    assert.match(out.reply, /Verification notice/);
  } finally { await service.close(); }
});

test("agent: topical questions still go through synthesis and receive honest evidence", async () => {
  const service = await startFakePdfService();
  try {
    const calls = [];
    const { orchestrator } = makeAgent(service.url, calls);
    const out = await orchestrator.answer("Show equations about acoustic damping in 19740023268.pdf", undefined, { domain: "NASA" });
    // not a "list all" request: the planner's own plan runs and synthesis answers
    assert.match(out.reply, /SYNTHESIZED ANSWER/);
    assert.ok(calls.some((c) => /research assistant/i.test(c.system)));
  } finally { await service.close(); }
});

test("composeAssetReply: prose plus listing when the plan mixes analysis with extraction", () => {
  const bundle = { skipSynthesis: false, includeListing: true, markdown: "LISTING", assets: [] };
  assert.equal(composeAssetReply("Analysis.", bundle), "Analysis.\n\n---\n\nLISTING");
  assert.equal(composeAssetReply("Analysis.", { ...bundle, includeListing: false }), "Analysis.");
  assert.equal(composeAssetReply("", { ...bundle, skipSynthesis: true }), "LISTING");
  assert.equal(buildAssetReply([{ tool: "searchNasaByFilters", output: "x" }]), null);
});
