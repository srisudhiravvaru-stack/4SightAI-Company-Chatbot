/**
 * 4SightAI asset catalog.
 *
 * Reads the extraction results that the PDF service ALREADY stored
 * (GET /documents/{id}/assets?kind=...), normalises and de-duplicates them,
 * and answers three questions deterministically:
 *   - query():      the complete, de-duplicated list (one paper or all papers)
 *   - getAsset():   one asset by id (including ids that were merged away)
 *   - fetchImage(): the original-PDF crop or page image for an asset
 *
 * It never calls POST /extract, never calls the page-scoped extraction routes
 * (those re-run extraction and write to the store), and never writes anything.
 */
import {
  ASSET_KINDS,
  EVIDENCE_POLICY,
  clean,
  dedupeAssets,
  normalizeAsset,
  planImage,
  sortAssets,
} from "./asset-model.js";

const DOCUMENT_ID_RE = /^[a-f0-9]{64}$/;
const ASSET_ID_RE = /^[A-Za-z0-9_-]{8,80}$/;

const normTitle = (value) => String(value ?? "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

export function assetImagePath(asset, variant = "crop") {
  const suffix = variant === "crop" ? "" : `?variant=${variant}`;
  return `/api/assets/${asset.kind}/${asset.documentId}/${asset.id}/image${suffix}`;
}

/** Add compatibility fields and image links to a canonical record. */
export function decorateAsset(asset) {
  const crop = planImage(asset, "crop");
  return {
    ...asset,
    candidateKind: asset.kind,
    pdf_page_number: asset.physicalPdfPage,
    page: asset.physicalPdfPage,
    sourcePage: {
      sourceFile: asset.sourceFile,
      documentId: asset.documentId,
      physicalPdfPage: asset.physicalPdfPage,
      printedPage: asset.printedPage,
      pageIndex: asset.pageIndex,
    },
    evidenceNote: asset.humanVerified
      ? "A reviewer confirmed this extraction against the original source page."
      : "Machine-extracted candidate. The original PDF page/crop has not been confirmed; do not present as established scientific evidence.",
    image: {
      type: crop.type, // "region" = isolated crop of the original PDF, "page" = whole original page
      crop: assetImagePath(asset, "crop"),
      thumb: assetImagePath(asset, "thumb"),
      full: assetImagePath(asset, "full"),
      page: assetImagePath(asset, "page"),
    },
  };
}

export function createAssetCatalog({
  pdfServiceUrl = process.env.PDF_SERVICE_URL || "http://127.0.0.1:8100",
  listPapers,
  ttlMs = Number(process.env.ASSET_CACHE_TTL_MS) || 30_000,
  fetchImpl = globalThis.fetch,
  now = () => Date.now(),
  log = () => {},
} = {}) {
  if (typeof listPapers !== "function") throw new Error("createAssetCatalog requires listPapers().");
  if (typeof fetchImpl !== "function") throw new Error("createAssetCatalog requires a fetch implementation.");

  const base = () => String(pdfServiceUrl || "").replace(/\/+$/, "");
  const documentCache = new Map();
  const kindCache = new Map();

  const fresh = (entry, ttl = ttlMs) => entry && now() - entry.at < ttl;

  async function requestJson(path, timeoutMs = 20_000) {
    const response = await fetchImpl(`${base()}${path}`, { signal: AbortSignal.timeout(timeoutMs) });
    let body = null;
    if ((response.headers.get("content-type") || "").includes("application/json")) {
      try { body = await response.json(); } catch { body = null; }
    }
    return { response, body };
  }

  async function resolveDocument(sourceFile) {
    const key = String(sourceFile).toLowerCase();
    const cached = documentCache.get(key);
    if (fresh(cached, 300_000)) return cached.value;
    let value;
    try {
      const { response, body } = await requestJson(`/documents/by-filename/${encodeURIComponent(sourceFile)}`, 10_000);
      if (response.status === 404) value = { ok: false, reason: "This PDF is not registered in the local PDF extraction service." };
      else if (response.status === 409) value = { ok: false, reason: "More than one registered PDF has this filename; resolve it by document ID." };
      else if (!response.ok) value = { ok: false, reason: `PDF service lookup returned HTTP ${response.status}.` };
      else if (!DOCUMENT_ID_RE.test(String(body?.document_id || ""))) value = { ok: false, reason: "PDF service returned an invalid document identity." };
      else value = { ok: true, documentId: body.document_id };
    } catch (error) {
      value = { ok: false, reason: `PDF extraction service unavailable: ${error.message}`, transient: true };
    }
    if (!value.transient) documentCache.set(key, { at: now(), value });
    return value;
  }

  /** Raw stored records for one document+kind (cached, de-duplicated in flight). */
  async function loadStored(documentId, kind) {
    const key = `${documentId}|${kind}`;
    const cached = kindCache.get(key);
    if (fresh(cached)) return cached.promise;
    const promise = (async () => {
      try {
        const { response, body } = await requestJson(`/documents/${documentId}/assets?kind=${kind}`, 30_000);
        if (response.status === 404) {
          return { available: false, reason: "Stored assets of this kind do not exist for this PDF yet (extraction has not been run for it)." };
        }
        if (!response.ok) return { available: false, reason: `PDF asset store returned HTTP ${response.status}.` };
        const items = Array.isArray(body) ? body : Array.isArray(body?.items) ? body.items : null;
        if (!items) return { available: false, reason: "PDF asset store returned an unrecognised shape." };
        return { available: true, items, updatedAt: body?.updated_at || null };
      } catch (error) {
        return { available: false, reason: `PDF extraction service unavailable: ${error.message}`, transient: true };
      }
    })();
    kindCache.set(key, { at: now(), promise });
    const result = await promise;
    if (result.transient) kindCache.delete(key);
    return result;
  }

  function buildPaper({ sourceFile, title, documentId }, kind, stored) {
    if (!stored.available) {
      return { sourceFile, title, documentId, available: false, reason: stored.reason, assets: [], stats: { storedRecords: 0, distinctAssets: 0, duplicatesMerged: 0 } };
    }
    const records = stored.items.map((raw) => normalizeAsset(kind, raw, { documentId, sourceFile }));
    const skipped = stored.items.length - records.filter(Boolean).length;
    const { assets, stats } = dedupeAssets(kind, records);
    return { sourceFile, title, documentId, available: true, assets, stats: { ...stats, unreadableRecords: skipped }, updatedAt: stored.updatedAt };
  }

  async function loadPaper(paper, kind) {
    const doc = await resolveDocument(paper.sourceFile);
    if (!doc.ok) {
      return { ...paper, available: false, reason: doc.reason, assets: [], stats: { storedRecords: 0, distinctAssets: 0, duplicatesMerged: 0 } };
    }
    const stored = await loadStored(doc.documentId, kind);
    return buildPaper({ ...paper, documentId: doc.documentId }, kind, stored);
  }

  async function selectPapers(opts) {
    const inventory = await listPapers();
    const byFile = new Map(inventory.map((paper) => [String(paper.sourceFile).toLowerCase(), paper]));
    const wantedFiles = [...new Set([...(opts.sourceFiles || []), ...(opts.sourceFile ? [opts.sourceFile] : [])]
      .map((value) => clean(value).toLowerCase()).filter(Boolean))];
    const wantedTitles = (opts.paperTitles || []).map(normTitle).filter(Boolean);
    const problems = [];
    let selected;
    let scope;

    if (wantedFiles.length || wantedTitles.length) {
      const found = new Map();
      for (const file of wantedFiles) {
        if (byFile.has(file)) found.set(file, byFile.get(file));
        else problems.push({ sourceFile: file, available: false, reason: "This source file is not in the indexed inventory; no substitute was selected." });
      }
      for (const wanted of wantedTitles) {
        const matches = inventory.filter((paper) => {
          const title = normTitle(paper.title);
          return title && (title === wanted || title.includes(wanted) || wanted.includes(title));
        });
        if (!matches.length) problems.push({ sourceFile: null, title: wanted, available: false, reason: "No indexed paper matches this title; no substitute was selected." });
        for (const match of matches) found.set(String(match.sourceFile).toLowerCase(), match);
      }
      selected = [...found.values()];
      scope = selected.length === 1 && !problems.length ? "single-paper" : "selected-papers";
    } else {
      const yearFrom = Number.isInteger(opts.yearFrom) ? opts.yearFrom : null;
      const yearTo = Number.isInteger(opts.yearTo) ? opts.yearTo : null;
      const years = Array.isArray(opts.years) ? opts.years.filter(Number.isInteger) : [];
      selected = inventory.filter((paper) =>
        (yearFrom === null || paper.year >= yearFrom) &&
        (yearTo === null || paper.year <= yearTo) &&
        (!years.length || years.includes(paper.year)));
      scope = yearFrom === null && yearTo === null && !years.length ? "all-indexed-papers" : "selected-papers";
      if (!selected.length) problems.push({ sourceFile: null, available: false, reason: "No indexed paper falls in the requested publication-year range." });
    }
    return { selected, problems, scope, order: inventory.map((paper) => paper.sourceFile) };
  }

  async function mapLimit(items, limit, worker) {
    const out = new Array(items.length);
    let next = 0;
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
      while (next < items.length) {
        const index = next++;
        out[index] = await worker(items[index]);
      }
    }));
    return out;
  }

  const tally = (assets) => ({
    humanVerified: assets.filter((a) => a.evidence.state === "human_verified").length,
    partiallyVerified: assets.filter((a) => a.evidence.state === "partially_verified").length,
    rejected: assets.filter((a) => a.evidence.state === "rejected").length,
    machineCandidates: assets.filter((a) => a.evidence.state === "machine_candidate").length,
    withRegionImage: assets.filter((a) => planImage(a, "crop").type === "region").length,
    pageImageOnly: assets.filter((a) => planImage(a, "crop").type !== "region").length,
    staleOnly: assets.filter((a) => a.provenance.latestScanMatch === false).length,
  });

  /**
   * The complete de-duplicated collection for a kind.
   * opts: { kind, sourceFile, sourceFiles, paperTitles, years, yearFrom, yearTo,
   *         pageStart, pageEnd, label, evidence: all|verified|unverified, offset, limit }
   * `limit` omitted => everything. A limit is honoured but reported as truncation.
   */
  async function query(opts = {}) {
    const kind = opts.kind;
    if (!ASSET_KINDS.includes(kind)) throw new Error(`kind must be one of ${ASSET_KINDS.join(", ")}.`);
    const { selected, problems, scope, order } = await selectPapers(opts);
    const papers = await mapLimit(selected, 3, (paper) => loadPaper(paper, kind));

    const pageStart = Number.isInteger(opts.pageStart) ? opts.pageStart : null;
    const pageEnd = Number.isInteger(opts.pageEnd) ? opts.pageEnd : pageStart;
    if (pageStart !== null && pageEnd < pageStart) throw new Error("pageEnd must be greater than or equal to pageStart.");

    const everything = papers.flatMap((paper) => paper.assets);
    let matching = everything;
    if (pageStart !== null) matching = matching.filter((a) => a.physicalPdfPage >= pageStart && a.physicalPdfPage <= pageEnd);
    const wantedLabel = clean(opts.label).replace(/^[(\s]+|[)\s.]+$/g, "").toLowerCase();
    if (wantedLabel) matching = matching.filter((a) => String(a.label ?? "").replace(/^[(\s]+|[)\s.]+$/g, "").toLowerCase() === wantedLabel);
    if (opts.evidence === "verified") matching = matching.filter((a) => a.evidence.state === "human_verified");
    else if (opts.evidence === "unverified") matching = matching.filter((a) => a.evidence.state !== "human_verified");

    const sorted = sortAssets(matching, order);
    const offset = Number.isInteger(opts.offset) && opts.offset > 0 ? opts.offset : 0;
    const limit = Number.isInteger(opts.limit) && opts.limit > 0 ? opts.limit : null;
    const page = limit === null ? sorted.slice(offset) : sorted.slice(offset, offset + limit);
    const items = page.map(decorateAsset);

    const unavailable = [
      ...problems,
      ...papers.filter((paper) => !paper.available).map((paper) => ({ sourceFile: paper.sourceFile, title: paper.title, available: false, reason: paper.reason })),
    ];
    const complete = unavailable.length === 0 && (limit === null);
    const storedRecords = papers.reduce((sum, paper) => sum + paper.stats.storedRecords, 0);
    const result = {
      kind,
      scope,
      complete,
      truncated: limit !== null && offset + page.length < sorted.length,
      nextOffset: limit !== null && offset + page.length < sorted.length ? offset + page.length : null,
      filters: {
        pageStart, pageEnd: pageStart === null ? null : pageEnd,
        evidence: opts.evidence || "all",
        label: wantedLabel || null,
      },
      papers: papers.map((paper) => ({
        sourceFile: paper.sourceFile,
        title: paper.title,
        documentId: paper.documentId || null,
        available: paper.available,
        reason: paper.reason || null,
        ...paper.stats,
      })),
      unavailable,
      counts: {
        storedRecords,
        distinctAssets: everything.length,
        duplicatesMerged: storedRecords - everything.length,
        matching: sorted.length,
        offset,
        returned: items.length,
        ...tally(sorted),
      },
      items,
      evidence_policy: EVIDENCE_POLICY,
      extraction_source: "scientific-pdf-service stored assets (no re-extraction)",
    };
    log(`asset catalog ${kind}: scope=${scope} papers=${papers.length} stored=${storedRecords} distinct=${everything.length} matching=${sorted.length} returned=${items.length}`);
    return result;
  }

  async function findAsset(kind, documentId, assetId) {
    if (!ASSET_KINDS.includes(kind)) return { error: 400, message: "Unknown asset kind." };
    if (!DOCUMENT_ID_RE.test(String(documentId))) return { error: 400, message: "Invalid document id." };
    if (!ASSET_ID_RE.test(String(assetId))) return { error: 400, message: "Invalid asset id." };
    const stored = await loadStored(documentId, kind);
    if (!stored.available) return { error: 404, message: stored.reason };
    const paper = buildPaper({ sourceFile: null, title: null, documentId }, kind, stored);
    const asset = paper.assets.find((a) => a.id === assetId || a.provenance.storedIds.includes(assetId));
    if (!asset) return { error: 404, message: "Asset not found." };
    return { asset };
  }

  async function getAsset(kind, documentId, assetId) {
    const found = await findAsset(kind, documentId, assetId);
    return found.error ? found : { asset: decorateAsset(found.asset) };
  }

  /** Original-PDF image for an asset, rendered by the PDF service from the source file. */
  async function fetchImage(kind, documentId, assetId, variant = "crop") {
    const found = await findAsset(kind, documentId, assetId);
    if (found.error) return found;
    const plan = planImage(found.asset, ["thumb", "crop", "full", "page"].includes(variant) ? variant : "crop");
    const attempts = [plan, ...(plan.fallback ? [plan.fallback] : [])];
    let lastStatus = 502;
    for (const [index, attempt] of attempts.entries()) {
      try {
        const response = await fetchImpl(`${base()}${attempt.path}`, { signal: AbortSignal.timeout(90_000) });
        lastStatus = response.status;
        if (response.ok) {
          return {
            ok: true,
            contentType: response.headers.get("content-type") || "image/png",
            buffer: Buffer.from(await response.arrayBuffer()),
            imageType: attempt.type,
            fellBackToPage: index > 0,
          };
        }
      } catch (error) {
        lastStatus = 502;
        log(`asset image fetch failed (${attempt.type}): ${error.message}`);
      }
    }
    return { error: lastStatus === 404 ? 404 : 502, message: "The PDF service could not render this image." };
  }

  /** Counts for every kind and paper; used by the audit script and /api/assets/summary. */
  async function summary(opts = {}) {
    const out = {};
    for (const kind of ASSET_KINDS) {
      const result = await query({ ...opts, kind, limit: 1 });
      out[kind] = { ...result.counts, papers: result.papers, unavailable: result.unavailable };
    }
    return out;
  }

  const invalidate = () => { kindCache.clear(); documentCache.clear(); };

  return { query, getAsset, fetchImage, summary, invalidate };
}
