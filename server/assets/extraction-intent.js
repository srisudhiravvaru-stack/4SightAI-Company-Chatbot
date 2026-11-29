/**
 * Detects "list / show / extract all equations, tables or figures" requests so
 * they can be answered by the deterministic asset catalog instead of a
 * top-k semantic search or an LLM that paraphrases (and truncates) a listing.
 *
 * Pure functions only.
 */

const KIND_PATTERNS = [
  ["equations", /\b(?:equations?|formulas?|formulae)\b/i],
  ["tables", /\b(?:tables?|tabular)\b/i],
  ["figures", /\b(?:figures?|figs?\b\.?|diagrams?|illustrations?|plots|charts)\b/i],
];

// "all / every / each" or "the complete list" asks for the whole collection.
const QUANTIFIER = /\b(?:all|every|each)\b|\b(?:complete|entire|whole)\s+(?:list|collection|set|inventory)\b/i;
// Verbs that ask for a listing on their own.
const LIST_VERB = /\b(?:list|enumerate|inventory|extract|retrieve)\b/i;
// Show-style verbs only count when the request also names a paper, page or label.
const SHOW_VERB = /\b(?:show|display|give\s+me|view|render)\b/i;
// Analysis requests need the LLM, not a dump of the collection.
const ANALYSIS = /\b(?:explain|describe|summari[sz]e|compare|derive|calculate|compute|interpret|analy[sz]e|discuss|why|how)\b/i;
// Topical requests ("equations about damping") need semantic search, not the whole collection.
const TOPICAL = /\b(?:equations?|formulas?|formulae|tables?|figures?|figs?\.?|diagrams?|illustrations?|plots|charts)\s+(?:about|related\s+to|relating\s+to|regarding|concerning|involving|containing|describing|that|which|where|mentioning)\b/i;
const COUNT_ONLY = /\bhow\s+many\b|\bnumber\s+of\b|\bcount\b/i;

const LABEL = String.raw`((?:[A-Z]{1,2}-?)?\d+[a-z]?(?:[.\-]\d+[a-z]?)*)`;

export function detectExtractionIntent(question = "") {
  const text = String(question ?? "");
  const kinds = KIND_PATTERNS.filter(([, pattern]) => pattern.test(text)).map(([kind]) => kind);

  const sourceFiles = [...new Set([...text.matchAll(/\b\d{11}\.pdf\b/gi)].map((m) => m[0].toLowerCase()))];
  const years = [...new Set([...text.matchAll(/\b(?:19|20)\d{2}\b/g)].map((m) => Number(m[0])).filter((y) => y >= 1900 && y <= 2099))];

  let pageStart = null;
  let pageEnd = null;
  const range = text.match(/\bpages?\s+(\d{1,4})(?:\s*(?:-|–|to|through)\s*(\d{1,4}))?\b/i) || text.match(/\bp\.\s*(\d{1,4})\b/i);
  if (range) {
    pageStart = Number(range[1]);
    pageEnd = range[2] ? Number(range[2]) : pageStart;
    if (pageEnd < pageStart) [pageStart, pageEnd] = [pageEnd, pageStart];
  }

  // A specific label ("Figure 3", "Table 7.2.5a", "Equation (4)") applies when exactly one kind is named.
  let label = null;
  if (kinds.length === 1) {
    const pattern = {
      figures: new RegExp(String.raw`\bfig(?:ure)?s?\.?\s*` + LABEL, "i"),
      tables: new RegExp(String.raw`\btable\s*` + LABEL, "i"),
      equations: new RegExp(String.raw`\b(?:eq(?:uation)?s?\.?|formula)\s*\(?` + LABEL + String.raw`\)?`, "i"),
    }[kinds[0]];
    const match = text.match(pattern);
    if (match) label = match[1].toLowerCase();
  }

  let evidence = "all";
  if (/\b(?:only|just)\s+(?:the\s+)?(?:human[- ]?)?verified\b/i.test(text)) evidence = "verified";
  else if (/\bunverified\b/i.test(text) && /\b(?:only|just)\b/i.test(text)) evidence = "unverified";

  const scoped = sourceFiles.length > 0 || years.length > 0 || label !== null || pageStart !== null;
  const enumerate =
    kinds.length > 0 &&
    !TOPICAL.test(text) &&
    !COUNT_ONLY.test(text) &&
    !ANALYSIS.test(text) &&
    (QUANTIFIER.test(text) || LIST_VERB.test(text) || (SHOW_VERB.test(text) && scoped));

  return { kinds, enumerate, sourceFiles, years, pageStart, pageEnd, label, evidence };
}

/** Planner hints already extracted by the LLM planner (titles, years, filenames). */
export function collectPlannerPaperHints(subtasks = []) {
  const files = new Set();
  const titles = new Set();
  const years = new Set();
  for (const task of subtasks) {
    for (const value of Array.isArray(task?.sourceFiles) ? task.sourceFiles : []) {
      if (typeof value === "string" && /^\d{11}\.pdf$/i.test(value.trim())) files.add(value.trim().toLowerCase());
    }
    for (const value of Array.isArray(task?.paperTitles) ? task.paperTitles : []) {
      if (typeof value === "string" && value.trim()) titles.add(value.trim());
    }
    for (const value of Array.isArray(task?.requestedYears) ? task.requestedYears : []) {
      if (Number.isInteger(value) && value >= 1900 && value <= 2099) years.add(value);
    }
  }
  return { sourceFiles: [...files], paperTitles: [...titles], years: [...years] };
}

/**
 * One deterministic subtask per requested kind. Scope priority:
 * explicit filenames in the question > planner-resolved titles/files > explicit
 * years > planner years > the whole indexed collection.
 */
export function planExtractionSubtasks(intent, hints = {}, model) {
  const sourceFiles = [...new Set([...intent.sourceFiles, ...(hints.sourceFiles || [])])];
  const scope = {};
  if (intent.sourceFiles.length) {
    scope.sourceFiles = intent.sourceFiles;
  } else if (sourceFiles.length || (hints.paperTitles || []).length) {
    if (sourceFiles.length) scope.sourceFiles = sourceFiles;
    if ((hints.paperTitles || []).length) scope.paperTitles = hints.paperTitles;
  } else if (intent.years.length) {
    scope.years = intent.years;
  } else if ((hints.years || []).length) {
    scope.years = hints.years;
  }

  return intent.kinds.map((kind) => ({
    id: `asset-listing-${kind}`,
    title: `List ${intent.label ? `${kind.slice(0, -1)} ${intent.label}` : `all ${kind}`} from the stored extraction assets`,
    instruction:
      "Return the complete de-duplicated collection from the stored extraction assets with source-page references. " +
      "Do not re-run extraction, truncate, or promote any machine candidate to verified evidence.",
    search_query: "",
    depends_on: [],
    model,
    tool: "listResearchAssets",
    assetArgs: {
      kind,
      ...scope,
      ...(intent.pageStart !== null ? { pageStart: intent.pageStart, pageEnd: intent.pageEnd } : {}),
      ...(intent.label ? { label: intent.label } : {}),
      ...(intent.evidence !== "all" ? { evidence: intent.evidence } : {}),
    },
  }));
}
