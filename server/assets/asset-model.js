/**
 * 4SightAI stored-asset model.
 *
 * Pure functions (no I/O) that turn the PDF service's persisted extraction
 * records (asset-extractions/<documentId>/{equations,tables,figures}.json) into
 * one canonical, de-duplicated, source-referenced record per asset.
 *
 * Design rules
 *  - The PDF service's JSON store stays the single source of truth. Nothing
 *    here writes to it and nothing re-runs extraction.
 *  - Duplicates are merged read-side. The merged record is ALWAYS one real
 *    stored record (the best one), never a blend, so a reviewer's verification
 *    can only ever attach to the exact content that was reviewed.
 *  - Evidence state is strict: "human_verified" needs a recognised verified
 *    review state AND page_image_reviewed === true. Everything else is a
 *    machine candidate. Heuristic confidence is never treated as verification.
 */

export const ASSET_KINDS = Object.freeze(["equations", "tables", "figures"]);

const ID_FIELD = Object.freeze({ equations: "equation_id", tables: "table_id", figures: "figure_id" });

export const HUMAN_VERIFIED_REVIEW_STATES = new Set([
  "verified_by_user",
  "verified_from_source_audit",
  "verified_from_user_supplied_cell_crop",
  "verified_from_user_supplied_page_and_cell_images",
  "visually_verified_by_user_supplied_crops",
  "visually_verified",
]);

const REJECTED_RE = /reject|invalid|incorrect|discard/i;

export const EVIDENCE_LABELS = Object.freeze({
  human_verified: "Extraction verified against the original source page",
  partially_verified: "Partially verified (formula cells still pending)",
  rejected: "Rejected by reviewer",
  machine_candidate: "Unverified machine candidate",
});

export const EVIDENCE_POLICY =
  "Only items a reviewer has checked against the original source page are marked verified. " +
  "Every other item is a machine-extracted candidate: do not treat its text, symbols, cell values or figure association as established. " +
  "Verification confirms the extraction matches the page; it does not independently validate the underlying science.";

export const clean = (value) => String(value ?? "").replace(/\s+/g, " ").trim();

const isFiniteNumber = (value) => typeof value === "number" && Number.isFinite(value);

export function validBbox(value) {
  if (!Array.isArray(value) || value.length !== 4) return null;
  const box = value.map(Number);
  if (!box.every(Number.isFinite)) return null;
  const [x0, y0, x1, y1] = box;
  if (x1 - x0 < 1 || y1 - y0 < 1) return null;
  return box;
}

/** A region that spans the whole page is a scanned-page background, not an isolated figure. */
export function isFullPageLike(box) {
  if (!box) return false;
  const [x0, y0, x1, y1] = box;
  const w = x1 - x0;
  const h = y1 - y0;
  return x0 <= 2 && y0 <= 2 && ((w >= 500 && h >= 650) || (w >= 650 && h >= 500));
}

export function bboxIou(a, b) {
  if (!a || !b) return 0;
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

// ---------------------------------------------------------------------------
// Evidence classification
// ---------------------------------------------------------------------------

export function classifyEvidence(kind, raw) {
  const review = raw?.visual_verification && typeof raw.visual_verification === "object" ? raw.visual_verification : {};
  const states = [review.status, raw?.verification_status, raw?.table_structure_verification_status, raw?.status]
    .filter((value) => typeof value === "string");
  const reviewedPage = review.page_image_reviewed === true;
  const rejected = states.some((state) => REJECTED_RE.test(state));
  const verifiedState = states.some((state) => HUMAN_VERIFIED_REVIEW_STATES.has(state));

  let state = "machine_candidate";
  if (rejected) state = "rejected";
  else if (reviewedPage && verifiedState) {
    state = "human_verified";
    if (kind === "tables") {
      const pending = Number(raw?.formula_cells_pending);
      if (raw?.status === "partially_verified" || (Number.isFinite(pending) && pending > 0)) {
        state = "partially_verified";
      }
    }
  }

  const reference = clean(raw?.verification_reference || review.notes || "");
  const humanVerified = state === "human_verified";
  return {
    state,
    humanVerified,
    evidenceEligible: humanVerified,
    label: EVIDENCE_LABELS[state],
    verificationStatus: {
      human_verified: "human_verified_from_source_page",
      partially_verified: "partially_verified_formula_cells_pending",
      rejected: "rejected_by_reviewer",
      machine_candidate: "machine_candidate_unverified",
    }[state],
    reference: humanVerified || state === "partially_verified" ? reference || null : null,
    reviewedAt: review.verified_at || null,
  };
}

// ---------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------

// First part is a number (optionally prefixed "B-"); later parts are numbers or 1-2 letter suffixes, which
// keeps OCR variants such as "1.l.la" / "1.l.lb" distinct and stops before a run-on word ("3.Effect" -> "3").
const LABEL_BODY = String.raw`((?:[A-Z]{1,2}-?)?\d+[a-z]?(?![A-Za-z0-9])(?:[.\-](?:\d+[a-z]?|[a-z]{1,2}\d*[a-z]?)(?![A-Za-z0-9]))*)`;
const FIGURE_LABEL_RE = new RegExp(String.raw`\bfig(?:ure)?s?\.?\s*` + LABEL_BODY, "i");
const TABLE_LABEL_RE = new RegExp(String.raw`\btable\s*` + LABEL_BODY, "i");

export function parseAssetLabel(kind, caption) {
  const text = clean(caption);
  if (!text) return null;
  const match = text.match(kind === "tables" ? TABLE_LABEL_RE : FIGURE_LABEL_RE);
  return match ? match[1].toLowerCase() : null;
}

const normCaption = (value) => clean(value).toLowerCase().replace(/[^a-z0-9 ]+/g, "");
const identifyingCaption = (value) => normCaption(value).length >= 12;

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

function pageFields(raw) {
  let pageIndex = Number.isInteger(raw.page_index) ? raw.page_index : null;
  let physical = Number.isInteger(raw.pdf_page_number) ? raw.pdf_page_number : null;
  if (pageIndex === null && physical !== null) pageIndex = physical - 1;
  if (physical === null && pageIndex !== null) physical = pageIndex + 1;
  if (physical === null && Number.isInteger(raw.page)) {
    physical = raw.page;
    pageIndex = raw.page - 1;
  }
  const printed = clean(raw.printed_page_number);
  return { pageIndex, physicalPdfPage: physical, printedPage: printed || null };
}

function warningList(raw) {
  const value = raw.warnings;
  const list = Array.isArray(value) ? value : value ? [value] : [];
  return list.map((item) => clean(item)).filter(Boolean).slice(0, 4);
}

const FIGURE_REGION_STATUS = "caption_and_visual_candidate";

function equationTier(raw, text) {
  const classification = raw.candidate_classification;
  if (classification === "numbered_equation_candidate") return "numbered";
  if (classification === "symbolic_expression_candidate") return "symbolic";
  if (classification === "low_transcription_quality" || clean(text).length < 6) return "fragment";
  return "unclassified";
}

/**
 * Turn one stored record into the canonical shape. `context` supplies the
 * request-side identity: { documentId, sourceFile }.
 */
export function normalizeAsset(kind, raw, context) {
  if (!ASSET_KINDS.includes(kind)) throw new Error(`Unknown asset kind: ${kind}`);
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const storedId = raw[ID_FIELD[kind]] || raw.asset_id || raw.id;
  if (!storedId) return null;
  const { pageIndex, physicalPdfPage, printedPage } = pageFields(raw);
  if (pageIndex === null || physicalPdfPage === null) return null;

  const evidence = classifyEvidence(kind, raw);
  const bbox = validBbox(raw.bbox);
  const latestScanMatch = raw.latest_scan_match === false ? false : true;

  const base = {
    id: String(storedId),
    kind,
    documentId: context.documentId,
    sourceFile: context.sourceFile,
    pageIndex,
    physicalPdfPage,
    printedPage,
    bbox,
    evidence,
    humanVerified: evidence.humanVerified,
    evidenceEligible: evidence.evidenceEligible,
    verificationStatus: evidence.verificationStatus,
    extractionStatus: clean(raw.status) || null,
    extractionMethod: clean(raw.extraction_method) || null,
    warnings: warningList(raw),
    triageScore: isFiniteNumber(raw.confidence) ? raw.confidence : null,
    provenance: {
      storedIds: [String(storedId)],
      duplicatesMerged: 0,
      latestScanMatch,
      retentionReason: raw.retention_reason || null,
      legacyAssetId: raw.legacy_asset_id || null,
      alternateCaptions: [],
      alternateTexts: [],
    },
  };

  if (kind === "figures") {
    const caption = clean(raw.caption);
    const located = raw.status === FIGURE_REGION_STATUS && !!bbox && !isFullPageLike(bbox);
    return {
      ...base,
      caption,
      label: parseAssetLabel("figures", caption),
      visualRegionKind: raw.visual_region_kind || null,
      regionLocated: located,
      captionBbox: validBbox(raw.caption_bbox),
    };
  }

  if (kind === "tables") {
    const rows = Array.isArray(raw.rows) ? raw.rows.map((row) => (Array.isArray(row) ? row.map((cell) => String(cell ?? "")) : [String(row ?? "")])) : [];
    const headers = Array.isArray(raw.headers) ? raw.headers.map((cell) => String(cell ?? "")) : [];
    const caption = clean(raw.caption);
    const formulaTotal = Number(raw.formula_cells_total);
    const formulaPending = Number(raw.formula_cells_pending);
    return {
      ...base,
      caption,
      label: parseAssetLabel("tables", caption),
      headers,
      rows,
      footnotes: Array.isArray(raw.footnotes) ? raw.footnotes.map((note) => clean(note)).filter(Boolean) : [],
      structureRecovered: rows.length > 0 && raw.status !== "table_detected_structure_not_recovered",
      formulaCells: {
        total: Number.isFinite(formulaTotal) ? formulaTotal : null,
        pending: Number.isFinite(formulaPending) ? formulaPending : null,
      },
      regionLocated: !!bbox && !isFullPageLike(bbox),
    };
  }

  const equationText = clean(raw.raw_text ?? raw.equationText ?? raw.text);
  return {
    ...base,
    equationText,
    ocrText: clean(raw.ocr_text) || null,
    equationLabel: raw.equation_number ?? raw.equationLabel ?? null,
    label: raw.equation_number ? String(raw.equation_number) : null,
    tier: equationTier(raw, equationText),
    transcriptionConfidence: raw.transcription_confidence || null,
    regionLocated: !!bbox,
  };
}

// ---------------------------------------------------------------------------
// De-duplication
// ---------------------------------------------------------------------------

const EVIDENCE_RANK = { human_verified: 3, partially_verified: 2, machine_candidate: 1, rejected: 0 };
const TIER_RANK = { numbered: 3, symbolic: 2, unclassified: 1, fragment: 0 };

function qualityRank(record) {
  if (record.kind === "figures") return record.regionLocated ? 2 : 0;
  if (record.kind === "tables") return record.structureRecovered ? 2 : record.regionLocated ? 1 : 0;
  return TIER_RANK[record.tier] ?? 0;
}

function rankTuple(record) {
  return [
    EVIDENCE_RANK[record.evidence.state] ?? 0,
    record.provenance.latestScanMatch ? 1 : 0,
    qualityRank(record),
    record.bbox ? 1 : 0,
    record.triageScore ?? 0,
  ];
}

function compareRank(a, b) {
  const ra = rankTuple(a);
  const rb = rankTuple(b);
  for (let i = 0; i < ra.length; i += 1) {
    if (ra[i] !== rb[i]) return rb[i] - ra[i];
  }
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}

function shouldMerge(kind, a, b) {
  if (kind === "equations") {
    const sameText = a.equationText.toLowerCase() === b.equationText.toLowerCase();
    const iou = bboxIou(a.bbox, b.bbox);
    if (iou >= 0.75) return true; // same place on the page = same equation
    if (sameText && (!a.bbox || !b.bbox || iou >= 0.3)) return true;
    return false;
  }
  // Figures and tables: one caption identifies one asset on a page.
  if (a.label && b.label) return a.label === b.label; // two different numbers are two different assets, always
  if (identifyingCaption(a.caption) && normCaption(a.caption) === normCaption(b.caption)) return true;
  // Location is only evidence of identity for real regions: a whole-page region overlaps everything.
  if (!a.bbox || !b.bbox || isFullPageLike(a.bbox) || isFullPageLike(b.bbox)) return false;
  return bboxIou(a.bbox, b.bbox) >= 0.6;
}

export function dedupeAssets(kind, records) {
  const list = records.filter(Boolean);
  const parent = list.map((_, index) => index);
  const find = (i) => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };

  // Only compare records of the same document and physical page.
  const byPage = new Map();
  list.forEach((record, index) => {
    const key = `${record.documentId}|${record.pageIndex}`;
    if (!byPage.has(key)) byPage.set(key, []);
    byPage.get(key).push(index);
  });
  for (const indexes of byPage.values()) {
    for (let x = 0; x < indexes.length; x += 1) {
      for (let y = x + 1; y < indexes.length; y += 1) {
        if (find(indexes[x]) === find(indexes[y])) continue;
        if (shouldMerge(kind, list[indexes[x]], list[indexes[y]])) {
          parent[find(indexes[y])] = find(indexes[x]);
        }
      }
    }
  }

  const clusters = new Map();
  list.forEach((record, index) => {
    const root = find(index);
    if (!clusters.has(root)) clusters.set(root, []);
    clusters.get(root).push(record);
  });

  const assets = [];
  for (const members of clusters.values()) {
    members.sort(compareRank);
    const [best, ...rest] = members;
    const merged = {
      ...best,
      provenance: {
        ...best.provenance,
        storedIds: members.map((member) => member.id),
        duplicatesMerged: rest.length,
        alternateCaptions: [...new Set(rest.map((member) => member.caption).filter((text) => text && text !== best.caption))].slice(0, 3),
        alternateTexts: [...new Set(rest.map((member) => member.equationText).filter((text) => text && text !== best.equationText))].slice(0, 3),
      },
    };
    assets.push(merged);
  }

  return {
    assets,
    stats: {
      storedRecords: list.length,
      distinctAssets: assets.length,
      duplicatesMerged: list.length - assets.length,
    },
  };
}

export function sortAssets(assets, paperOrder = []) {
  const order = new Map(paperOrder.map((file, index) => [String(file).toLowerCase(), index]));
  const rank = (file) => (order.has(String(file).toLowerCase()) ? order.get(String(file).toLowerCase()) : 1e6);
  return [...assets].sort((a, b) =>
    rank(a.sourceFile) - rank(b.sourceFile) ||
    String(a.sourceFile).localeCompare(String(b.sourceFile)) ||
    a.physicalPdfPage - b.physicalPdfPage ||
    (a.bbox?.[1] ?? 0) - (b.bbox?.[1] ?? 0) ||
    (a.bbox?.[0] ?? 0) - (b.bbox?.[0] ?? 0) ||
    a.id.localeCompare(b.id));
}

// ---------------------------------------------------------------------------
// Image planning
// ---------------------------------------------------------------------------

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

/**
 * Decide what original-PDF image can honestly be shown for an asset.
 *  - "region": a located region crop rendered from the original PDF
 *  - "page":   the whole original page (no isolated region available)
 */
export function planImage(asset, variant = "crop") {
  const page = { type: "page", path: `/documents/${asset.documentId}/pages/${asset.pageIndex}/image` };
  if (variant === "page") return page;
  const usable = asset.bbox && !isFullPageLike(asset.bbox) && (asset.kind !== "figures" || asset.regionLocated) && (asset.kind !== "tables" || asset.regionLocated);
  if (!usable) return page;
  const [x0, y0, x1, y1] = asset.bbox;
  const width = Math.max(1, x1 - x0);
  const target = { thumb: 480, crop: 1100, full: 2400 }[variant] ?? 1100;
  const scale = clamp(Math.round((target / width) * 10) / 10, variant === "thumb" ? 1 : 2, variant === "full" ? 8 : 6);
  const bbox = [x0, y0, x1, y1].map((value) => value.toFixed(2)).join(",");
  const padding = asset.kind === "equations" ? 8 : 6;
  return {
    type: "region",
    path: `/documents/${asset.documentId}/pages/${asset.pageIndex}/crop?bbox=${bbox}&scale=${scale}&padding=${padding}`,
    fallback: page,
  };
}

export function imageKind(asset) {
  return planImage(asset, "crop").type;
}
