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

export function publicationYear(paper) {
  const year = Number(paper?.year);
  if (
    paper?.year !== null &&
    paper?.year !== undefined &&
    String(paper.year).trim() !== "" &&
    Number.isInteger(year) &&
    year >= 1900 &&
    year <= 2099
  ) {
    return year;
  }

  const prefix = String(paper?.sourceFile ?? "")
    .trim()
    .match(/^((?:19|20)\d{2})\d{7}\.pdf$/i);

  return prefix ? Number(prefix[1]) : null;
}

function assertUniqueFiles(papers) {
  const seen = new Set();

  for (const paper of papers) {
    const file = String(paper?.sourceFile ?? "").trim().toLowerCase();

    if (!/^\d{11}\.pdf$/i.test(file)) {
      throw new Error(
        "The requested comparison contains a malformed NASA source filename."
      );
    }

    if (seen.has(file)) {
      throw new Error(`Duplicate paper identity in comparison request: ${file}`);
    }

    seen.add(file);
  }

  return papers;
}

function normalizeRequestedStrings(values) {
  return (Array.isArray(values) ? values : [])
    .filter((value) => typeof value === "string" && value.trim())
    .map((value) => value.trim());
}

function matchTitleUniquely(records, requestedTitle) {
  const requested = normalizePaperIdentity(requestedTitle);
  if (!requested) {
    throw new Error("A paper title in the comparison request is empty.");
  }

  const exact = records.filter(
    (paper) => normalizePaperIdentity(paper.title) === requested
  );
  if (exact.length === 1) return exact[0];
  if (exact.length > 1) {
    throw new Error(
      `The title "${requestedTitle}" matches multiple indexed records. Use an exact PDF filename.`
    );
  }

  const partial = records.filter((paper) => {
    const title = normalizePaperIdentity(paper.title);
    return title && (title.includes(requested) || requested.includes(title));
  });

  if (partial.length === 1) return partial[0];
  if (partial.length > 1) {
    throw new Error(
      `The title "${requestedTitle}" is ambiguous across indexed papers. Use a more specific title or exact PDF filename.`
    );
  }

  throw new Error(
    `No indexed NASA paper matches the requested title "${requestedTitle}".`
  );
}

/**
 * Resolve comparison papers using explicit identities or verified
 * semantic search candidates. The authoritative inventory is always
 * the source of truth; semantic candidates are never accepted unless
 * their exact source filename exists in that inventory.
 */
export function resolveComparisonPapers(
  inventory,
  dependentPapers = [],
  identities = {}
) {
  if (!Array.isArray(inventory)) {
    throw new Error("The indexed NASA paper inventory is unavailable.");
  }

  const records = inventory.filter((paper) =>
    /^\d{11}\.pdf$/i.test(String(paper?.sourceFile ?? "").trim())
  );

  if (!records.length) {
    throw new Error("The indexed NASA paper inventory contains no valid PDF records.");
  }

  const byFile = new Map();
  for (const paper of records) {
    const file = paper.sourceFile.trim().toLowerCase();
    if (byFile.has(file)) {
      throw new Error(`The indexed inventory contains duplicate source filename: ${file}`);
    }
    byFile.set(file, paper);
  }

  const rawFiles = normalizeRequestedStrings(identities.sourceFiles);
  const malformedFiles = rawFiles.filter((value) => !/^\d{11}\.pdf$/i.test(value));
  if (malformedFiles.length) {
    throw new Error(
      `Malformed NASA source filename(s): ${malformedFiles.join(", ")}. No substitute papers were selected.`
    );
  }

  const sourceFiles = [...new Set(rawFiles.map((value) => value.toLowerCase()))];

  const years = [
    ...new Set(
      (Array.isArray(identities.years) ? identities.years : [])
        .map(Number)
        .filter((year) => Number.isInteger(year) && year >= 1900 && year <= 2099)
    ),
  ];

  const titles = normalizeRequestedStrings(identities.paperTitles);
  let selected = [];
  let matchedBy = "";

  if (sourceFiles.length) {
    const missing = sourceFiles.filter((file) => !byFile.has(file));
    if (missing.length) {
      throw new Error(
        `These exact NASA source files are not indexed: ${missing.join(", ")}. No substitute papers were selected.`
      );
    }
    selected = sourceFiles.map((file) => byFile.get(file));
    matchedBy = "exact_source_files";
  } else if (years.length) {
    for (const year of years) {
      const candidates = records.filter(
        (paper) => publicationYear(paper) === year
      );

      if (!candidates.length) {
        throw new Error(
          `No indexed NASA paper matches publication year ${year}. No unrelated paper was substituted.`
        );
      }

      if (candidates.length === 1) {
        selected.push(candidates[0]);
        continue;
      }

      const yearTitles = titles
        .map((title) => {
          const matches = candidates.filter(
            (paper) => normalizePaperIdentity(paper.title) === normalizePaperIdentity(title)
          );
          return matches.length === 1 ? matches[0] : null;
        })
        .filter(Boolean);

      const unique = [...new Map(
        yearTitles.map((paper) => [paper.sourceFile.toLowerCase(), paper])
      ).values()];

      if (unique.length !== 1) {
        throw new Error(
          `Publication year ${year} maps to multiple indexed papers. An exact title or PDF filename is required: ${candidates
            .map((paper) => `${paper.title || "Untitled paper"} (${paper.sourceFile})`)
            .join("; ")}.`
        );
      }

      selected.push(unique[0]);
    }
    matchedBy = "explicit_publication_years";
  } else if (titles.length) {
    selected = titles.map((title) => matchTitleUniquely(records, title));
    matchedBy = "paper_titles";
  } else {
    const seen = new Set();
    selected = (Array.isArray(dependentPapers) ? dependentPapers : [])
      .flatMap((paper) => {
        const file = String(paper?.sourceFile ?? "").trim().toLowerCase();
        if (!file || seen.has(file) || !byFile.has(file)) return [];
        seen.add(file);
        return [byFile.get(file)];
      });
    matchedBy = "verified_semantic_candidates";
  }

  assertUniqueFiles(selected);

  if (selected.length < 2) {
    throw new Error(
      `Comparison needs at least two distinct verified indexed papers. Only ${selected.length} paper(s) were resolved.`
    );
  }

  if (selected.length > 10) {
    throw new Error("Comparison is limited to 10 papers per request.");
  }

  return { selected, requestedYears: years, matchedBy };
}
