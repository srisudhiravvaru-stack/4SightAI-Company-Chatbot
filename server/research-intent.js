const YEAR_RE = /(?:19|20)\d{2}/g;
const SOURCE_FILE_RE = /\d{11}(?:\s*\(\d+\))?\.pdf/gi;

function hasTokenBoundary(text, start, end) {
  const before = start > 0 ? text[start - 1] : "";
  const after = end < text.length ? text[end] : "";
  return !/[A-Za-z0-9_]/.test(before) && !/[A-Za-z0-9_]/.test(after);
}

export function normalizePaperIdentity(value) {
  return String(value ?? "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/\b(?:the|a|an|of|for|in|on|and|with)\b/g, " ")
    .replace(/[^a-z0-9]+/g, " ")
    .trim()
    .replace(/\s+/g, " ");
}

export function extractRequestedYears(value) {
  const text = String(value ?? "");
  const years = [];
  for (const match of text.matchAll(YEAR_RE)) {
    const start = match.index ?? 0;
    const end = start + match[0].length;
    const year = Number(match[0]);
    if (hasTokenBoundary(text, start, end) && year >= 1900 && year <= 2099) years.push(year);
  }
  return [...new Set(years)];
}

export function extractRequestedSourceFiles(value) {
  const text = String(value ?? "");
  const files = [];
  for (const match of text.matchAll(SOURCE_FILE_RE)) {
    const start = match.index ?? 0;
    const end = start + match[0].length;
    const before = start > 0 ? text[start - 1] : "";
    const after = end < text.length ? text[end] : "";
    if (/[A-Za-z0-9_]/.test(before) || /[A-Za-z0-9_]/.test(after)) continue;
    const canonicalDigits = match[0].match(/^\d{11}/)?.[0];
    if (canonicalDigits) files.push(`${canonicalDigits}.pdf`.toLowerCase());
  }
  return [...new Set(files)];
}

export function isInventoryRequest(message) {
  const text = String(message ?? "").trim();
  if (!text) return false;

  // A subject-specific request is a search, not a request for the entire
  // collection. Avoid treating "list papers about X" as an inventory dump.
  const paperOnSubject = /\b(?:papers?|documents?|reports?|studies?)\b[\s\S]{0,55}\bon\s+(?:the\s+)?([a-z][a-z0-9-]*)/i.exec(text);
  const excludedOnTopics = new Set(["collection", "library", "system"]);
  const subjectScoped =
    /\b(?:papers?|documents?|reports?|studies?)\b[\s\S]{0,80}\b(?:about|related to|regarding|covering|concerning)\s+(?:the\s+)?[a-z]/i.test(text) ||
    Boolean(paperOnSubject && !excludedOnTopics.has(paperOnSubject[1].toLowerCase())) ||
    /\b(?:knowledge base|research library|paper collection|document collection)\b[\s\S]{0,70}\b(?:about|related to|regarding|covering|concerning)\s+[a-z]/i.test(text);
  if (subjectScoped) return false;

  return [
    /\b(?:list|show|display|enumerate|give me|tell me)\b[\s\S]{0,90}\b(?:all\s+)?(?:available\s+)?(?:indexed\s+)?(?:NASA\s+)?(?:papers?|documents?|reports?|studies?)\b/i,
    /\bwhat\s+(?:papers?|documents?|reports?|studies?)\s+(?:do you have|are indexed|are available|are in (?:your|the) (?:library|collection|knowledge base))\b/i,
    /\bwhich\s+(?:NASA\s+)?(?:papers?|documents?|reports?|studies?)\s+(?:are|have been)\s+(?:indexed|available|stored)\b/i,
    /\bhow many\s+(?:NASA\s+)?(?:papers?|documents?|reports?|studies?)\s+(?:do you have|are indexed|are available|are in (?:your|the) collection)\b/i,
    /\b(?:inventory|catalog|catalogue)\s+(?:of\s+)?(?:the\s+)?(?:NASA\s+)?(?:research\s+)?(?:library|collection|papers?|documents?)\b/i,
    /\b(?:inventory|catalog|catalogue)\b[\s\S]{0,70}\b(?:library|collection|papers?|documents?)\b/i,
    /\b(?:library|collection|knowledge base)\b[\s\S]{0,70}\b(?:inventory|catalog|catalogue)\b/i,
    /\bwhat(?:'s| is)\s+(?:in|inside)\s+(?:your|the)\s+(?:NASA\s+)?(?:knowledge base|research library|paper collection|document collection)\b/i,
    /\b(?:browse|view)\s+(?:the\s+)?(?:NASA\s+)?(?:research\s+)?collection\b/i,
  ].some((pattern) => pattern.test(text));
}

export function isPaperDiscoveryRequest(message) {
  const text = String(message ?? "").trim();
  if (!text || isInventoryRequest(text)) return false;
  if (/\b(?:equations?|formulas?|tables?|figures?|metadata|explain|summari[sz]e|compare|contrast|analy[sz]e)\b/i.test(text)) return false;
  return (
    /\b(?:find|search for|identify|discover|look for|locate|show me|give me)\b[\s\S]{0,140}\b(?:papers?|documents?|reports?|studies?|research|literature)\b/i.test(text) ||
    /\b(?:papers?|documents?|reports?|studies?)\b[\s\S]{0,100}\b(?:about|on|related to|regarding|covering)\b/i.test(text) ||
    /\b(?:research|literature)\s+(?:on|about|for)\b/i.test(text)
  );
}

export function classifyResearchIntent(message) {
  const text = String(message ?? "").trim();
  const requestedYears = extractRequestedYears(text);
  const requestedSourceFiles = extractRequestedSourceFiles(text);
  if (isInventoryRequest(text)) return { type: "INVENTORY", requestedYears, requestedSourceFiles };
  if (/\b(?:compare|comparison|contrast|versus|vs\.?|side[- ]by[- ]side|similarities|differences)\b/i.test(text)) {
    return { type: "COMPARE", requestedYears, requestedSourceFiles };
  }
  if (/\b(?:extract|show|find|list|retrieve)\b[\s\S]{0,80}\b(?:equations?|formulas?)\b/i.test(text) || /\b(?:equations?|formulas?)\b/i.test(text)) {
    return { type: "EXTRACT_EQUATIONS", requestedYears, requestedSourceFiles };
  }
  if (/\b(?:extract|show|find|list|retrieve)\b[\s\S]{0,80}\btable(?:s| data| contents)?\b/i.test(text) || /\b(?:table|tabular data)\b/i.test(text)) {
    return { type: "EXTRACT_TABLES", requestedYears, requestedSourceFiles };
  }
  if (/\b(?:extract|show|find|list|retrieve)\b[\s\S]{0,80}\bfigures?\b/i.test(text) || /\bfigures?\b/i.test(text)) {
    return { type: "EXTRACT_FIGURES", requestedYears, requestedSourceFiles };
  }
  if (isPaperDiscoveryRequest(text)) return { type: "PAPER_SEARCH", requestedYears, requestedSourceFiles };
  return { type: "QUESTION", requestedYears, requestedSourceFiles };
}

function publicationYear(paper) {
  if (Number.isInteger(Number(paper?.year)) && Number(paper.year) >= 1900 && Number(paper.year) <= 2099) {
    return Number(paper.year);
  }
  const prefix = String(paper?.sourceFile ?? "").match(/^((?:19|20)\d{2})\d{7}\.pdf$/i);
  return prefix ? Number(prefix[1]) : null;
}


function paperTitleMatchesQuestion(paper, normalizedQuestion, quotedTitles = []) {
  const title = normalizePaperIdentity(paper?.title);
  if (!title) return false;
  // A short unquoted phrase such as "combustion instability" is a topic,
  // not proof that the user supplied a complete paper title.
  if (title.length >= 24 && normalizedQuestion.includes(title)) return true;
  return quotedTitles.some((quoted) => {
    if (quoted.length < 10) return false;
    const overlapRatio = Math.min(title.length, quoted.length) / Math.max(title.length, quoted.length);
    return overlapRatio >= 0.8 && (title === quoted || title.includes(quoted) || quoted.includes(title));
  });
}

function quotedTitlePhrases(question) {
  return [...String(question ?? "").matchAll(/["“]([^"”]{8,})["”]/g)]
    .map((match) => normalizePaperIdentity(match[1]))
    .filter(Boolean);
}

function assertUniqueFiles(papers) {
  const seen = new Set();
  for (const paper of papers) {
    const file = String(paper?.sourceFile ?? "").trim().toLowerCase();
    if (!/^\d{11}\.pdf$/.test(file)) throw new Error("The requested comparison contains a malformed NASA source filename.");
    if (seen.has(file)) throw new Error(`Duplicate paper identity in comparison request: ${file}`);
    seen.add(file);
  }
  return papers;
}

/**
 * Resolve comparison identities from the authoritative inventory. Never fill a
 * missing year or identity with an unrelated semantic-search result.
 */
export function resolveComparisonPapers(question, inventory, dependentPapers = []) {
  if (!Array.isArray(inventory)) throw new Error("The indexed NASA paper inventory is unavailable.");
  const records = inventory.filter((paper) => /^\d{11}\.pdf$/i.test(String(paper?.sourceFile ?? "")));
  const years = extractRequestedYears(question);
  const fileIds = extractRequestedSourceFiles(question);
  const normalizedQuestion = normalizePaperIdentity(question);

  let selected = [];
  let matchedBy = "";

  if (fileIds.length) {
    const byFile = new Map(records.map((paper) => [paper.sourceFile.toLowerCase(), paper]));
    const missing = fileIds.filter((file) => !byFile.has(file));
    if (missing.length) throw new Error(`These exact NASA source files are not indexed: ${missing.join(", ")}. No substitute papers were selected.`);
    selected = fileIds.map((file) => byFile.get(file));
    matchedBy = "exact_source_filename";
    if (years.length) {
      const wrongYear = selected.filter((paper) => !years.includes(publicationYear(paper)));
      if (wrongYear.length) {
        throw new Error(`The supplied filenames do not match the requested publication year(s): ${wrongYear.map((paper) => `${paper.sourceFile} (${publicationYear(paper) ?? "year unknown"})`).join(", ")}.`);
      }
    }
  } else if (years.length) {
    for (const year of years) {
      const candidates = records.filter((paper) => publicationYear(paper) === year);
      if (!candidates.length) throw new Error(`No indexed NASA paper matches publication year ${year}. Available indexed years: ${[...new Set(records.map(publicationYear).filter(Boolean))].sort((a,b)=>a-b).join(", ") || "not available"}. No unrelated paper was substituted.`);
      if (candidates.length > 1) {
        const quotedTitles = quotedTitlePhrases(question);
        const titleMatches = candidates.filter((paper) =>
          paperTitleMatchesQuestion(paper, normalizedQuestion, quotedTitles)
        );
        if (titleMatches.length === 1) selected.push(titleMatches[0]);
        else throw new Error(`More than one indexed paper matches ${year}; specify the exact title or NASA PDF filename: ${candidates.map((paper) => `${paper.title || "Untitled"} (${paper.sourceFile})`).join("; ")}.`);
      } else {
        selected.push(candidates[0]);
      }
    }
    matchedBy = "exact_publication_year";
  } else {
    const quotedTitles = quotedTitlePhrases(question);
    const titleMatches = records.filter((paper) =>
      paperTitleMatchesQuestion(paper, normalizedQuestion, quotedTitles)
    );
    // When a shorter title is a substring of a longer exact title in the same
    // request, keep the more specific title to avoid selecting it twice.
    const mostSpecificTitles = titleMatches.filter((paper) => {
      const title = normalizePaperIdentity(paper.title);
      return !titleMatches.some((other) => {
        if (other.sourceFile === paper.sourceFile) return false;
        const otherTitle = normalizePaperIdentity(other.title);
        return otherTitle.length > title.length && otherTitle.includes(title);
      });
    });

    if (mostSpecificTitles.length) {
      selected = mostSpecificTitles;
      matchedBy = "exact_title";
    } else if (/\b(?:all|every|entire|whole|complete)\b/i.test(String(question ?? ""))) {
      selected = records;
      matchedBy = "all_indexed_papers";
    } else {
      const byFile = new Map(records.map((paper) => [paper.sourceFile.toLowerCase(), paper]));
      const seen = new Set();
      selected = (Array.isArray(dependentPapers) ? dependentPapers : []).flatMap((paper) => {
        const file = String(paper?.sourceFile ?? "").toLowerCase();
        if (!file || seen.has(file) || !byFile.has(file)) return [];
        seen.add(file);
        return [byFile.get(file)];
      });
      matchedBy = "verified_semantic_candidates";
    }
  }

  assertUniqueFiles(selected);
  if (selected.length < 2) {
    throw new Error("Comparison needs at least two distinct, verified indexed papers. Specify two exact titles, publication years, or NASA PDF filenames.");
  }
  if (selected.length > 10) {
    throw new Error(`The request resolves to ${selected.length} papers; comparison is limited to 10 sources per request. Narrow the requested set.`);
  }
  return { selected, requestedYears: years, matchedBy };
}
