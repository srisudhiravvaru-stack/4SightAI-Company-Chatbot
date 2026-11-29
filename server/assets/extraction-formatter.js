/**
 * Deterministic extraction-response formatter.
 *
 * Turns a catalog result into (a) Markdown for the chat reply and (b) a
 * structured payload for a gallery UI. An LLM never rewrites, shortens or
 * "summarises" the listing, so nothing can be silently dropped or promoted to
 * verified. Every item carries its original source-page reference and an
 * explicit evidence label.
 */
import { EVIDENCE_POLICY } from "./asset-model.js";

export const ASSET_TOOL_NAMES = new Set([
  "listResearchAssets",
  "extractResearchEquations",
  "extractResearchTables",
  "extractResearchFigures",
]);

const NOUN = {
  equations: ["equation", "equations", "Equations"],
  tables: ["table", "tables", "Tables"],
  figures: ["figure", "figures", "Figures"],
};

const nf = (value) => Number(value || 0).toLocaleString("en-US");
const plural = (kind, n) => NOUN[kind][n === 1 ? 0 : 1];

/** Neutralise PDF-sourced text for Markdown AND raw-HTML contexts: entities for & < >, backslashes for Markdown syntax. */
export const mdEscape = (value) => String(value ?? "")
  .replace(/\s+/g, " ")
  .replace(/&/g, "&amp;")
  .replace(/</g, "&lt;")
  .replace(/>/g, "&gt;")
  .replace(/[\\`*_\[\]|~]/g, "\\$&")
  .trim();

export function codeSpan(value) {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  const longest = Math.max(0, ...(text.match(/`+/g) || []).map((run) => run.length));
  const fence = "`".repeat(longest + 1);
  return `${fence}${text.startsWith("`") || text.endsWith("`") ? ` ${text} ` : text}${fence}`;
}

const truncate = (value, max) => {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

const absolute = (base, path) => `${String(base || "").replace(/\/+$/, "")}${path}`;

const pageRef = (item) =>
  `PDF page ${item.physicalPdfPage}${item.printedPage ? ` (printed page ${item.printedPage})` : ""}`;

const TAG = {
  human_verified: "Verified against source page",
  partially_verified: "Partially verified",
  rejected: "Rejected by reviewer",
  machine_candidate: "Unverified machine candidate",
};
const tag = (item) => TAG[item.evidence?.state] ?? TAG.machine_candidate;

function itemTitle(item) {
  if (item.kind === "equations") {
    return item.equationLabel ? `Equation (${String(item.equationLabel).replace(/^\(|\)$/g, "")})` : "Equation candidate";
  }
  const noun = item.kind === "tables" ? "Table" : "Figure";
  const caption = truncate(item.caption, 220);
  if (caption) return mdEscape(caption);
  return item.label ? `${noun} ${mdEscape(item.label)}` : `${noun} (no caption captured)`;
}

function tableMarkdown(item, maxRows) {
  const rows = item.rows || [];
  const width = Math.max(item.headers?.length || 0, ...rows.map((row) => row.length), 1);
  const cell = (value) => truncate(value, 80).replace(/\|/g, "\\|") || " ";
  const pad = (row) => Array.from({ length: width }, (_, i) => cell(row[i] ?? ""));
  const header = item.headers?.length ? pad(item.headers) : Array.from({ length: width }, () => " ");
  const body = rows.slice(0, maxRows).map((row) => `| ${pad(row).join(" | ")} |`);
  const lines = [`| ${header.join(" | ")} |`, `| ${Array.from({ length: width }, () => "---").join(" | ")} |`, ...body];
  if (rows.length > maxRows) lines.push("", `*${nf(rows.length - maxRows)} further row(s) not shown here; open the original page to see the complete table.*`);
  return lines.join("\n");
}

function richItem(item, opts) {
  const url = (path) => absolute(opts.assetBaseUrl, path);
  const regionImage = item.image?.type === "region";
  const lines = [];
  const flags = [pageRef(item), tag(item)];
  if (item.kind === "figures" && !item.regionLocated) flags.push("figure region not located automatically");
  if (item.kind === "tables" && !item.structureRecovered) flags.push("table structure not recovered");
  if (item.kind === "equations" && item.tier === "fragment") flags.push("likely partial or noisy fragment");
  if (item.provenance?.latestScanMatch === false) flags.push("from an earlier scan, not re-detected");

  if (item.kind === "equations") {
    lines.push(`**${itemTitle(item)}** · ${flags.join(" · ")}`);
    lines.push(item.equationText ? `Extracted text: ${codeSpan(item.equationText)}` : "No text captured; see the source image.");
    lines.push(`![Source crop: equation, ${item.sourceFile}, PDF page ${item.physicalPdfPage}](${url(regionImage ? item.image.crop : item.image.page)})`);
    return lines.join("\n");
  }

  lines.push(`**${itemTitle(item)}** · ${flags.join(" · ")}`);
  if (item.kind === "tables" && item.structureRecovered) {
    lines.push("", tableMarkdown(item, opts.maxTableRows));
    if (item.footnotes?.length) lines.push("", ...item.footnotes.slice(0, 5).map((note) => `*${mdEscape(truncate(note, 200))}*`));
    lines.push("", `[Compare with the original table image](${url(regionImage ? item.image.crop : item.image.page)})`);
  } else {
    const alt = `${item.kind === "tables" ? "Table" : "Figure"}, ${item.sourceFile}, PDF page ${item.physicalPdfPage}${regionImage ? "" : " (whole original page)"}`;
    lines.push(`![${alt}](${url(regionImage ? item.image.crop : item.image.page)})`);
    const links = [];
    if (regionImage) links.push(`[Full-resolution crop](${url(item.image.full)})`);
    links.push(`[Open the original source page](${url(item.image.page)})`);
    lines.push(links.join(" · "));
  }
  if (item.evidence?.reference) lines.push(`*Reviewer note: ${mdEscape(truncate(item.evidence.reference, 240))}*`);
  return lines.join("\n");
}

function compactItem(item, opts) {
  const url = (path) => absolute(opts.assetBaseUrl, path);
  const regionImage = item.image?.type === "region";
  const link = `[${regionImage ? "image" : "source page"}](${url(regionImage ? item.image.crop : item.image.page)})`;
  const status = item.evidence?.state === "human_verified" ? "verified" : item.evidence?.state === "partially_verified" ? "partially verified" : item.evidence?.state === "rejected" ? "rejected" : "unverified";
  if (item.kind === "equations") {
    const text = item.equationText ? codeSpan(truncate(item.equationText, 90)) : "(no text captured)";
    return `- p.${item.physicalPdfPage}${item.printedPage ? ` (printed ${item.printedPage})` : ""} · ${text} · ${status} · ${link}`;
  }
  const extra = item.kind === "tables" && !item.structureRecovered ? " · structure not recovered" : item.kind === "figures" && !item.regionLocated ? " · region not located" : "";
  return `- p.${item.physicalPdfPage}${item.printedPage ? ` (printed ${item.printedPage})` : ""} · ${itemTitle(item)} · ${status}${extra} · ${link}`;
}

function scopeText(data) {
  const papers = data.papers || [];
  if (data.scope === "single-paper" && papers[0]) return `in ${papers[0].sourceFile}`;
  if (data.scope === "all-indexed-papers") return `across all ${papers.length} indexed papers`;
  return `in ${papers.length} selected paper${papers.length === 1 ? "" : "s"}`;
}

function evidenceHeadline(counts) {
  const parts = [`${nf(counts.humanVerified)} human-verified`];
  if (counts.partiallyVerified) parts.push(`${nf(counts.partiallyVerified)} partially verified`);
  parts.push(`${nf(counts.machineCandidates)} unverified machine candidates`);
  if (counts.rejected) parts.push(`${nf(counts.rejected)} rejected by a reviewer`);
  return parts.join(" · ");
}

export function structuredPayload(data, assetBaseUrl = "", { maxItems = Infinity } = {}) {
  const url = (path) => absolute(assetBaseUrl, path);
  const all = data.items || [];
  const shown = all.slice(0, maxItems);
  const galleryTruncated = shown.length < all.length;
  const counts = data.counts || {};
  const selectedFiles = data.scope === "all-indexed-papers" ? [] : (data.papers || []).map((paper) => paper.sourceFile).filter(Boolean);
  return {
    kind: data.kind,
    scope: data.scope,
    complete: data.complete === true,
    truncated: data.truncated === true || galleryTruncated,
    nextOffset: galleryTruncated ? (counts.offset || 0) + shown.length : (data.nextOffset ?? null),
    // Everything needed to fetch the remainder from GET /api/assets/:kind
    query: {
      kind: data.kind,
      sourceFile: selectedFiles,
      pageStart: data.filters?.pageStart ?? null,
      pageEnd: data.filters?.pageEnd ?? null,
      label: data.filters?.label ?? null,
      evidence: data.filters?.evidence || "all",
    },
    filters: data.filters || {},
    counts,
    papers: data.papers || [],
    unavailable: data.unavailable || [],
    evidencePolicy: data.evidence_policy || EVIDENCE_POLICY,
    // Append ?variant=thumb or ?variant=full to image.crop for other resolutions.
    items: shown.map((item) => ({
      id: item.id,
      canonicalId: `${item.documentId}:${item.id}`,
      kind: item.kind,
      sourceFile: item.sourceFile,
      documentId: item.documentId,
      label: item.label ?? null,
      caption: item.caption ?? null,
      equationText: item.equationText ?? null,
      equationTier: item.tier ?? null,
      headers: item.headers ?? null,
      rows: item.rows ? item.rows.slice(0, 200) : null,
      footnotes: item.footnotes ?? null,
      structureRecovered: item.structureRecovered ?? null,
      regionLocated: item.regionLocated ?? null,
      physicalPdfPage: item.physicalPdfPage,
      printedPage: item.printedPage,
      pageIndex: item.pageIndex,
      evidence: { state: item.evidence.state, label: item.evidence.label, reference: item.evidence.reference },
      humanVerified: item.humanVerified === true,
      evidenceEligible: item.evidenceEligible === true,
      extractionStatus: item.extractionStatus,
      warnings: item.warnings,
      duplicatesMerged: item.provenance?.duplicatesMerged ?? 0,
      fromEarlierScanOnly: item.provenance?.latestScanMatch === false,
      triageScoreNotProbability: item.triageScore ?? null,
      image: { type: item.image.type, crop: url(item.image.crop), page: url(item.image.page) },
    })),
  };
}

/** Candidate-only fallback produced when the PDF service has no stored assets for a paper. */
function formatFallback(data, kind) {
  const rows = Array.isArray(data.candidates) ? data.candidates : [];
  const lines = [
    `## ${NOUN[kind]?.[2] ?? "Extraction"} — ${data.sourceFile || "requested paper"}`,
    "",
    `> Structured extraction results are not available for this paper (${mdEscape(data.warning || data.status || "unknown reason")}). The lines below are indexed-text pattern matches only, **not verified** and not structured extractions.`,
    "",
  ];
  rows.forEach((row) => {
    const text = row.equationText || row.caption || row.text || "";
    lines.push(`- p.${row.pdf_page_number ?? row.page ?? "?"} · ${codeSpan(truncate(text, 140))} · unverified text candidate`);
  });
  if (!rows.length) lines.push("No indexed-text candidates were found either. That does not prove the paper has none.");
  return { markdown: lines.join("\n"), structured: { kind, scope: "single-paper", complete: false, counts: { matching: rows.length }, items: [], unavailable: [{ sourceFile: data.sourceFile, reason: data.warning || data.status }] } };
}

export function formatAssetListing(data, opts = {}) {
  const options = {
    assetBaseUrl: "",
    richLimit: Number(process.env.EXTRACTION_RICH_LIMIT) || 60,
    galleryMaxItems: Number(process.env.EXTRACTION_GALLERY_CHAT_LIMIT) || 300,
    maxTableRows: 60,
    ...opts,
  };
  if (!data || typeof data !== "object") return { markdown: "", structured: null };
  const kind = data.kind || ["equations", "tables", "figures"].find((k) => Array.isArray(data[k]));
  if (!Array.isArray(data.items) || !data.counts) return formatFallback(data, kind);

  const { counts } = data;
  const items = data.items;
  const lines = [];
  lines.push(`## ${NOUN[kind][2]} — ${scopeText(data)}`);
  lines.push("");

  const filterBits = [];
  if (data.filters?.pageStart) filterBits.push(`PDF page ${data.filters.pageStart}${data.filters.pageEnd && data.filters.pageEnd !== data.filters.pageStart ? `–${data.filters.pageEnd}` : ""}`);
  if (data.filters?.label) filterBits.push(`label ${mdEscape(data.filters.label)}`);
  if (data.filters?.evidence && data.filters.evidence !== "all") filterBits.push(`${data.filters.evidence} only`);

  if (!counts.matching) {
    lines.push(`No ${NOUN[kind][1]} matched${filterBits.length ? ` (${filterBits.join(", ")})` : ""} among the ${nf(counts.distinctAssets)} distinct stored ${plural(kind, counts.distinctAssets)} ${scopeText(data)}.`);
  } else {
    lines.push(
      `**${nf(counts.matching)} distinct ${plural(kind, counts.matching)}**${filterBits.length ? ` (${filterBits.join(", ")})` : ""}` +
      ` from ${nf(counts.storedRecords)} stored records; ${nf(counts.duplicatesMerged)} duplicate or superseded record(s) were merged.`
    );
    lines.push(`Evidence status: **${evidenceHeadline(counts)}**.`);
    if (counts.humanVerified < counts.matching) {
      lines.push("", `> **Verification notice:** items not marked *Verified against source page* are machine-extracted candidates that have **not been verified** against the original PDF page. Treat their text, symbols, cell values and figure associations as unconfirmed. Verification confirms the extraction matches the page; it does not validate the underlying science.`);
    }
    if (kind !== "equations" || counts.withRegionImage) {
      lines.push("", `Images are rendered from the original PDFs: ${nf(counts.withRegionImage)} have an isolated region crop; ${nf(counts.pageImageOnly)} have no isolated region, so the whole original page is shown or linked instead.`);
    }
  }

  if (data.unavailable?.length) {
    lines.push("", `> **Incomplete result.** These papers could not be read from the stored assets, so nothing is claimed about them:`);
    for (const miss of data.unavailable.slice(0, 12)) lines.push(`> - ${mdEscape(miss.sourceFile || miss.title || "unknown paper")}: ${mdEscape(miss.reason || "unavailable")}`);
  }

  if (items.length > options.richLimit) {
    lines.push("", `Inline detail and images are shown for the first ${options.richLimit}; every remaining item is listed with a link to its original-PDF image.`);
  }

  let currentPaper = null;
  items.forEach((item, index) => {
    if (item.sourceFile !== currentPaper) {
      currentPaper = item.sourceFile;
      const paper = (data.papers || []).find((p) => p.sourceFile === currentPaper);
      const inPaper = items.filter((x) => x.sourceFile === currentPaper).length;
      lines.push("", `### ${mdEscape(paper?.title || currentPaper)} — ${currentPaper}${data.truncated || counts.returned < counts.matching ? "" : ` (${nf(inPaper)})`}`, "");
    }
    lines.push(index < options.richLimit ? richItem(item, options) : compactItem(item, options));
    if (index < options.richLimit) lines.push("");
  });

  if (data.truncated) {
    lines.push("", `Showing ${nf(counts.offset + counts.returned)} of ${nf(counts.matching)}. Ask for the next page (offset ${data.nextOffset}) or narrow by paper or page range.`);
  }

  return { markdown: lines.join("\n").replace(/\n{3,}/g, "\n\n").trim(), structured: structuredPayload(data, options.assetBaseUrl, { maxItems: options.galleryMaxItems }) };
}

// ---------------------------------------------------------------------------
// Orchestrator integration
// ---------------------------------------------------------------------------

function parseRaw(raw) {
  if (raw && typeof raw === "object") return raw;
  try { return JSON.parse(String(raw)); } catch { return null; }
}

/** Compact, honest evidence for the LLM. The full listing is attached separately. */
export function assetEvidenceForLlm(toolName, rawResult, { sample = 40 } = {}) {
  const data = parseRaw(rawResult);
  if (!data) return String(rawResult ?? "").slice(0, 4000);
  if (!Array.isArray(data.items) || !data.counts) {
    const rows = Array.isArray(data.candidates) ? data.candidates : [];
    if (!rows.length) return `PDF extraction status: ${data.status || "no candidates"}. ${data.warning || data.message || "No structured candidates were returned."}`;
    return rows.slice(0, sample).map((row, i) => `CANDIDATE ${i + 1} | ${data.sourceFile} | PDF page ${row.pdf_page_number ?? row.page ?? "?"} | UNVERIFIED TEXT CANDIDATE\n${row.equationText || row.caption || row.text || ""}`).join("\n\n") + (data.warning ? `\n\nNOTE: ${data.warning}` : "");
  }
  const { counts } = data;
  const head = [
    `STORED ASSET RESULT (de-duplicated; extraction was NOT re-run)`,
    `KIND: ${data.kind} | SCOPE: ${scopeText(data)} | COMPLETE: ${data.complete ? "yes" : "no"}`,
    `COUNTS: ${nf(counts.matching)} matching of ${nf(counts.distinctAssets)} distinct (${nf(counts.storedRecords)} stored records; ${nf(counts.duplicatesMerged)} merged)`,
    `EVIDENCE: ${evidenceHeadline(counts)}`,
    "RULE: only items labelled HUMAN-VERIFIED may be called verified. Everything else is an UNVERIFIED MACHINE CANDIDATE.",
    "The complete itemised listing with original-PDF image links is attached to the reply automatically. Do NOT reproduce or re-list items; answer the user's actual question from the sample below and these counts.",
  ];
  if (data.unavailable?.length) head.push(`UNAVAILABLE PAPERS (state this; make no claim about them): ${data.unavailable.map((u) => u.sourceFile || u.title).join(", ")}`);
  const rows = data.items.slice(0, sample).map((item, i) => {
    const text = item.kind === "equations" ? item.equationText : item.caption;
    const label = item.evidence.state === "human_verified" ? "HUMAN-VERIFIED SOURCE-PAGE REVIEW" : "UNVERIFIED MACHINE CANDIDATE — NOT ELIGIBLE AS ESTABLISHED EVIDENCE";
    return `${item.kind.slice(0, -1).toUpperCase()} ${i + 1} | ${item.sourceFile} | ${pageRef(item)} | ${label}\n${truncate(text, 300) || "No text captured."}`;
  });
  return `${head.join("\n")}\n\nSAMPLE (${rows.length} of ${nf(data.items.length)} returned items):\n${rows.join("\n\n")}`;
}

/** Status string consumed by the orchestrator (matches /UNVERIFIED|MIXED/ checks). */
export function assetEvidenceStatus(rawResult) {
  const data = parseRaw(rawResult);
  if (!data) return "UNVERIFIED_EXTRACTION_OUTPUT";
  if (data.counts && Array.isArray(data.items)) {
    const total = data.counts.matching;
    if (!total) return data.unavailable?.length ? "NO_EXTRACTION_CANDIDATES; INCOMPLETE" : "NO_EXTRACTION_CANDIDATES";
    const verified = data.counts.humanVerified;
    const incomplete = data.unavailable?.length ? "; INCOMPLETE (some papers unavailable)" : "";
    if (verified === total) return `HUMAN_VERIFIED (${verified}/${total})${incomplete}`;
    if (verified > 0 || data.counts.partiallyVerified > 0) return `MIXED — ${verified}/${total} HUMAN-VERIFIED; REMAINDER UNVERIFIED${incomplete}`;
    return `UNVERIFIED MACHINE CANDIDATES (${total}); NOT ELIGIBLE AS ESTABLISHED EVIDENCE${incomplete}`;
  }
  const rows = Array.isArray(data.candidates) ? data.candidates : [];
  return rows.length ? `UNVERIFIED MACHINE CANDIDATES (${rows.length}); NOT ELIGIBLE AS ESTABLISHED EVIDENCE` : "NO_EXTRACTION_CANDIDATES";
}

/**
 * Collect every asset-tool result of an agent run into one reply section.
 * `skipSynthesis` is true when the run contained only asset tools AND the user
 * asked for a listing, so the deterministic listing IS the answer.
 */
export function buildAssetReply(results = [], { assetBaseUrl = "", enumerate = true, richLimit } = {}) {
  const assetResults = results.filter((r) => ASSET_TOOL_NAMES.has(r?.tool) && !r.error && r._rawToolData !== undefined);
  if (!assetResults.length) return null;
  const sections = assetResults
    .map((r) => {
      const data = parseRaw(r._rawToolData);
      if (!data) return null;
      const kind = data.kind || (r.tool === "extractResearchEquations" ? "equations" : r.tool === "extractResearchTables" ? "tables" : r.tool === "extractResearchFigures" ? "figures" : undefined);
      return formatAssetListing({ ...data, kind }, { assetBaseUrl, ...(richLimit ? { richLimit } : {}) });
    })
    .filter((section) => section && section.markdown);
  if (!sections.length) return null;
  return {
    skipSynthesis: enumerate && assetResults.length === results.length,
    includeListing: enumerate,
    markdown: sections.map((s) => s.markdown).join("\n\n---\n\n"),
    assets: sections.map((s) => s.structured).filter(Boolean),
  };
}

export function composeAssetReply(prose, bundle) {
  const text = String(prose ?? "").trim();
  if (!bundle || !bundle.includeListing) return text;
  if (bundle.skipSynthesis || !text) return bundle.markdown;
  return `${text}\n\n---\n\n${bundle.markdown}`;
}
