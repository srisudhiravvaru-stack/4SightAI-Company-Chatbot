import { buildMetadataWhere, getCollectionRows, getSourcePassages } from "../chroma-store.js";
const clean = (value) => String(value ?? "").replace(/\s+/g, " ").trim();
const clampInt = (value, fallback, min = 1, max = 20) => {
  const number = Number(value);
  return Number.isInteger(number) ? Math.max(min, Math.min(max, number)) : fallback;
};
const yearFromSource = (sourceFile) => {
  const match = String(sourceFile ?? "").match(/^((?:19|20)\d{2})\d{7}\.pdf$/i);
  return match ? Number(match[1]) : null;
};

const HUMAN_VERIFIED_REVIEW_STATES = new Set([
  "verified_by_user",
  "verified_from_source_audit",
  "verified_from_user_supplied_cell_crop",
  "verified_from_user_supplied_page_and_cell_images",
  "visually_verified_by_user_supplied_crops",
  "visually_verified",
]);

function annotateExtractionCandidate(candidate, kind, sourceFile) {
  const item = candidate && typeof candidate === "object" && !Array.isArray(candidate)
    ? { ...candidate }
    : { text: String(candidate ?? "") };
  const review = item.visual_verification && typeof item.visual_verification === "object"
    ? item.visual_verification
    : {};
  const reviewStates = [
    review.status,
    item.verification_status,
    item.table_structure_verification_status,
    item.status,
  ].filter((value) => typeof value === "string");
  const reviewedOriginalPage = review.page_image_reviewed === true;
  const verifiedState = reviewStates.some((state) => HUMAN_VERIFIED_REVIEW_STATES.has(state));
  const rejected = reviewStates.some((state) => /reject|invalid|incorrect|discard/i.test(state));
  const humanVerified = reviewedOriginalPage && verifiedState && !rejected;
  const page = item.pdf_page_number ?? item.page ??
    (Number.isInteger(item.page_index) ? item.page_index + 1 : null);

  return {
    ...item,
    sourceFile,
    ...(page !== null && page !== undefined ? { pdf_page_number: page, physicalPdfPage: page } : {}),
    candidateKind: kind,
    humanVerified,
    evidenceEligible: humanVerified,
    verificationStatus: humanVerified ? "human_verified_from_source_page" : "machine_candidate_unverified",
    evidenceNote: humanVerified
      ? "The original source page was explicitly reviewed and this asset has a recognized verified review state."
      : "Machine-extracted candidate only. The original PDF page/crop has not been explicitly confirmed; do not present as established scientific evidence.",
  };
}

function annotateExtractionResponse(data, kind, sourceFile, requestedLimit = 30) {
  const source = data && typeof data === "object" && !Array.isArray(data) ? data : {};
  const listKey = Array.isArray(data)
    ? null
    : [kind, "items", "candidates"].find((key) => Array.isArray(source[key]));
  const rawRows = Array.isArray(data) ? data : listKey ? source[listKey] : [];
  const annotatedRows = rawRows.map((item) => {
    const annotated = annotateExtractionCandidate(item, kind, sourceFile);
    const page = annotated.pdf_page_number ?? annotated.page ?? null;
    if (kind === "equations") {
      return {
        ...annotated,
        equationText: annotated.raw_text ?? annotated.equationText ?? annotated.text ?? "",
        equationLabel: annotated.equation_number ?? annotated.equationLabel ?? null,
        ...(page !== null ? { page } : {}),
      };
    }
    return {
      ...annotated,
      ...(page !== null ? { page } : {}),
    };
  });

  const limit = clampInt(requestedLimit, 30, 1, 100);
  const returnedRows = annotatedRows.slice(0, limit);
  const humanVerifiedCount = annotatedRows.filter((item) => item.humanVerified).length;

  // The PDF service's persisted cache uses {items:[...]}, while its synchronous
  // extraction routes use {equations:[...]}, {tables:[...]} or {figures:[...]}.
  // Publish a consistent kind-specific array for the LLM and retain `items`
  // for callers that used the persisted-asset representation.
  return {
    ...source,
    sourceFile,
    [kind]: returnedRows,
    items: returnedRows,
    candidate_count: annotatedRows.length,
    returned_count: returnedRows.length,
    human_verified_count: humanVerifiedCount,
    unverified_candidate_count: annotatedRows.length - humanVerifiedCount,
    extraction_source: "scientific-pdf-service",
    evidence_policy: "Only candidates explicitly confirmed against the original source page are evidence-eligible.",
  };
}

export function createNativeResearchTools({
  nasaCollection,
  embed,
  retrieveDocs,
  pdfServiceUrl = process.env.PDF_SERVICE_URL || "http://127.0.0.1:8100",
  log = () => {},
}) {
  if (!nasaCollection || typeof nasaCollection.get !== "function" || typeof retrieveDocs !== "function") {
    throw new Error("Native NASA tools require a Chroma collection and retrieval function.");
  }
  const nasa = nasaCollection;
  const specs = [
    ["searchNasaByFilters", "Search the locally indexed NASA research papers using ChromaDB semantic retrieval. Use sourceFile as a STRICT exact metadata filter whenever the user names a PDF; do not put the filename only in query. Use query for the topic or question to rank passages within that paper. Publication-year and category filters are also applied before semantic ranking.", { query: "string", sourceFile: "string", yearFrom: "integer", yearTo: "integer", category: "string", limit: "integer" }, ["query"]],
    ["getNasaPaperMetadata", "Get metadata and indexed page coverage for an exact NASA source filename.", { sourceFile: "string" }, ["sourceFile"]],
    ["findRelatedNasaPapers", "Find related NASA papers using semantic similarity to a query or exact paper filename.", { query: "string", sourceFile: "string", limit: "integer" }, []],
    ["downloadNasaPaper", "Return the NASA NTRS record and PDF URL candidate for a known NASA source filename.", { sourceFile: "string" }, ["sourceFile"]],
    ["extractResearchEquations", "Retrieve equation candidates from the PDF extraction service when available; otherwise return clearly labelled indexed-text candidates.", { sourceFile: "string", pageStart: "integer", pageEnd: "integer", limit: "integer" }, ["sourceFile"]],
    ["extractResearchTables", "Retrieve structured PDF table candidates with row/cell provenance when available; otherwise return only unstructured caption candidates.", { sourceFile: "string", pageStart: "integer", pageEnd: "integer", limit: "integer" }, ["sourceFile"]],
    ["extractResearchFigures", "Retrieve PDF figure-caption and visual-region candidates with page provenance when available.", { sourceFile: "string", pageStart: "integer", pageEnd: "integer", limit: "integer" }, ["sourceFile"]],
    ["compareNasaPapers", "Compare two or more exact indexed NASA papers using source passages from every selected paper.", { sourceFiles: "array", allIndexed: "boolean", perPaperLimit: "integer" }, []],
    ["analyzePressureOscillations", "Analyze uniformly sampled pressure data using RMS, peak-to-peak and a single-sided FFT.", { samples: "array", sampleRateHz: "number" }, ["samples", "sampleRateHz"]],
    ["calculateAcousticModes", "Calculate idealized longitudinal and first radial-family acoustic frequencies for a cylindrical chamber.", { chamberLengthM: "number", chamberRadiusM: "number", soundSpeedMps: "number", maxMode: "integer" }, ["chamberLengthM", "chamberRadiusM", "soundSpeedMps"]],
    ["analyzeStabilityParameters", "Calculate damping ratio, natural frequency and logarithmic decrement from supplied parameters.", { zeta: "number", naturalFrequencyHz: "number", initialAmplitude: "number", nextAmplitude: "number" }, []],
    ["buildResearchTimeline", "Build a year-ordered inventory of indexed NASA research papers.", { yearFrom: "integer", yearTo: "integer" }, []],
  ];

  const list = () => specs.map(([name, description, properties, required]) => ({
    name,
    description,
    inputSchema: {
      type: "object",
      properties: Object.fromEntries(Object.entries(properties).map(([key, type]) => [
        key,
        { type, ...(key === "sourceFiles" ? { items: { type: "string" } } : {}) },
      ])),
      required,
    },
  }));

  async function passages(sourceFile, pageStart, pageEnd, limit = 12) {
    const lower = Number.isInteger(pageStart) ? pageStart : 1;
    const upper = Number.isInteger(pageEnd) ? pageEnd : undefined;
    if (upper !== undefined && upper < lower) throw new Error("pageEnd must be greater than or equal to pageStart.");
    const docs = await getSourcePassages(nasa, sourceFile, {
      pageStart: lower,
      ...(upper !== undefined ? { pageEnd: upper } : {}),
      limit: clampInt(limit, 12, 1, 40),
    });
    return docs.map((doc) => ({
      title: doc.title,
      sourceFile: doc.sourceFile,
      year: Number.isInteger(doc.year) ? doc.year : yearFromSource(doc.sourceFile),
      pageStart: doc.pageStart,
      pageEnd: doc.pageEnd,
      content: doc.content,
    }));
  }

  async function papers() {
    const rows = await getCollectionRows(nasa, { includeDocuments: false });
    const grouped = new Map();
    for (const row of rows) {
      const sourceFile = String(row.sourceFile || "").toLowerCase();
      if (!sourceFile) continue;
      if (!grouped.has(sourceFile)) {
        grouped.set(sourceFile, {
          sourceFile: row.sourceFile,
          title: row.title || row.sourceFile,
          year: Number.isInteger(row.year) ? row.year : yearFromSource(row.sourceFile),
          category: row.category || null,
          chunks: 0,
          pages: new Set(),
        });
      }
      const paper = grouped.get(sourceFile);
      paper.chunks += 1;
      if (Number.isInteger(row.pageStart)) paper.pages.add(row.pageStart);
    }
    return [...grouped.values()]
      .map(({ pages, ...paper }) => ({ ...paper, pageCount: pages.size }))
      .sort((a, b) => (a.year || 0) - (b.year || 0) || a.title.localeCompare(b.title));
  }

  const result = (data) => JSON.stringify(data, null, 2);

  async function pdfAssets(sourceFile, kind, pageStart, pageEnd) {
    const base = String(pdfServiceUrl || "").replace(/\/+$/, "");
    if (!base) return { available: false, reason: "PDF_SERVICE_URL is not configured." };

    const requestJson = async (url, options = {}, timeoutMs = 10000) => {
      const response = await fetch(url, {
        ...options,
        signal: AbortSignal.timeout(timeoutMs),
      });
      let body = null;
      const contentType = response.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        try { body = await response.json(); } catch { body = null; }
      } else {
        const textBody = await response.text().catch(() => "");
        body = textBody ? { detail: textBody.slice(0, 1000) } : null;
      }
      return { response, body };
    };

    try {
      const lookup = await requestJson(
        `${base}/documents/by-filename/${encodeURIComponent(sourceFile)}`,
        {},
        10000,
      );
      if (lookup.response.status === 404) {
        return { available: false, reason: "PDF is not registered in the local PDF extraction service." };
      }
      if (!lookup.response.ok) {
        return { available: false, reason: `PDF service lookup returned HTTP ${lookup.response.status}.` };
      }

      const metadata = lookup.body || {};
      const documentId = metadata.document_id;
      if (!/^[a-f0-9]{64}$/.test(String(documentId || ""))) {
        return { available: false, reason: "PDF service returned an invalid document identity." };
      }

      const query = new URLSearchParams();
      if (Number.isInteger(pageStart) && Number.isInteger(pageEnd) && pageEnd > pageStart) {
        query.set("page_start", String(pageStart));
        query.set("page_end", String(pageEnd));
      } else if (Number.isInteger(pageStart)) {
        query.set("page_index", String(Math.max(0, pageStart - 1)));
      }

      // A requested page/range uses the synchronous page-scoped endpoint.
      if (Number.isInteger(pageStart)) {
        const response = await requestJson(
          `${base}/documents/${documentId}/${kind}?${query}`,
          {},
          60000,
        );
        if (!response.response.ok) {
          return { available: false, reason: `PDF asset extraction returned HTTP ${response.response.status}.` };
        }
        return { available: true, data: response.body, documentId, source: "page-scoped-extraction" };
      }

      const assetsUrl = `${base}/documents/${documentId}/assets?kind=${encodeURIComponent(kind)}`;
      const cached = await requestJson(assetsUrl, {}, 15000);
      if (cached.response.ok) {
        return { available: true, data: cached.body, documentId, source: "persisted-assets" };
      }
      if (cached.response.status !== 404) {
        return { available: false, reason: `PDF asset lookup returned HTTP ${cached.response.status}.` };
      }

      // No persisted assets: start or reuse the service's asynchronous full
      // extraction job, then poll its documented job endpoint before reporting
      // an empty result. POST /extract returns the active job when one exists.
      const started = await requestJson(
        `${base}/documents/${documentId}/extract`,
        { method: "POST" },
        15000,
      );
      if (!(started.response.ok || started.response.status === 202)) {
        return { available: false, reason: `PDF extraction could not be started (HTTP ${started.response.status}).` };
      }

      let job = started.body || {};
      const jobId = job.job_id;
      if (!jobId) {
        return {
          available: false,
          pending: true,
          job,
          documentId,
          reason: "The PDF service accepted the extraction request but did not return a job ID.",
        };
      }

      const deadline = Date.now() + 60000;
      while (Date.now() < deadline) {
        const statusResult = await requestJson(
          `${base}/extraction-jobs/${encodeURIComponent(jobId)}`,
          {},
          10000,
        );

        if (statusResult.response.status === 404) {
          return {
            available: false,
            pending: true,
            job,
            documentId,
            reason: "The extraction job is no longer visible to this PDF service process.",
          };
        }
        if (!statusResult.response.ok || !statusResult.body) {
          return {
            available: false,
            pending: true,
            job,
            documentId,
            reason: `Could not read PDF extraction job status (HTTP ${statusResult.response.status}).`,
          };
        }

        job = statusResult.body;
        if (job.status === "completed") {
          const completedAssets = await requestJson(assetsUrl, {}, 15000);
          if (!completedAssets.response.ok) {
            return {
              available: false,
              reason: `Extraction completed, but the persisted ${kind} assets could not be retrieved (HTTP ${completedAssets.response.status}).`,
              documentId,
              job,
            };
          }
          return {
            available: true,
            data: completedAssets.body,
            documentId,
            source: "completed-extraction-job",
            job,
          };
        }
        if (job.status === "failed") {
          return {
            available: false,
            reason: `PDF extraction job failed: ${job.error || job.message || "No error detail supplied."}`,
            documentId,
            job,
          };
        }
        await new Promise((resolve) => setTimeout(resolve, 1200));
      }

      return {
        available: false,
        pending: true,
        job,
        documentId,
        reason: "PDF extraction is still running after 60 seconds. Retry the same request to retrieve the completed assets.",
      };
    } catch (error) {
      return { available: false, reason: `PDF extraction service unavailable: ${error.message}` };
    }
  }

  async function textCandidates(sourceFile, kind, pageStart, pageEnd, limit) {
    const rows = await passages(sourceFile, pageStart, pageEnd, clampInt(limit, 30, 1, 40));
    const patterns = {
      equations: /(?:\b[A-Za-z][A-Za-z0-9_]*(?:\s*\([^)]*\))?\s*=\s*[^.;\n]{2,100}|\([0-9]+\s*\)|\b(?:Eq\.?|Equation)\s*\(?\d+\)?)/g,
      tables: /(?:\bTable\s+\d+(?:\.\d+)*[a-z]?[^\n]*|\b(?:TABLE|Tabular results)\b[^\n]*)/gi,
      figures: /(?:\bFig(?:ure)?\.?\s*\d+(?:\.\d+)*[a-z]?[^\n]*)/gi,
    };
    const field = kind === "equations" ? "equationText" : kind === "figures" ? "caption" : "text";
    const out = [];
    for (const passage of rows) {
      for (const match of passage.content.matchAll(patterns[kind])) {
        out.push({
          [field]: clean(match[0]),
          sourceFile: passage.sourceFile,
          page: passage.pageStart,
          status: kind === "tables" ? "caption_candidate_unstructured" : "text_candidate_requires_visual_verification",
          extraction_method: "indexed-text-pattern-candidate",
          warning: kind === "tables"
            ? "This is not a structured table. No rows, columns or cell values have been inferred. Use the PDF extraction service for layout-aware extraction."
            : "Text candidate only; verify the complete equation or figure against the rendered source page.",
          candidateKind: kind,
          pdf_page_number: passage.pageStart,
          physicalPdfPage: passage.pageStart,
          humanVerified: false,
          evidenceEligible: false,
          verificationStatus: "machine_candidate_unverified",
          evidenceNote: "Indexed-text candidate only; not verified against the original PDF page image.",
        });
      }
    }
    return out;
  }

  async function call(name, args = {}) {
    switch (name) {
      case "searchNasaByFilters": {
        const rawQuery = clean(args.query);
        if (!rawQuery) throw new Error("A focused search query is required.");

        // Exact NASA filenames are entity constraints, not semantic query terms.
        // Prefer the planner's structured sourceFile field; also recover one exact
        // filename if the LLM placed it in query text instead of the field.
        const filenamesInQuery = rawQuery.match(/\b\d{11}\.pdf\b/gi) || [];
        const requestedFiles = [...new Set([
          ...(clean(args.sourceFile) ? [clean(args.sourceFile)] : []),
          ...filenamesInQuery,
        ].map((value) => value.toLowerCase()))];

        if (requestedFiles.length > 1) {
          throw new Error(
            `searchNasaByFilters accepts one exact sourceFile at a time; received ${requestedFiles.join(", ")}. Run one constrained search per paper.`
          );
        }

        const sourceFile = requestedFiles[0] || "";
        if (sourceFile && !/^\d{11}\.pdf$/i.test(sourceFile)) {
          throw new Error("sourceFile must be an exact 11-digit NASA PDF filename.");
        }

        if (
          sourceFile &&
          clean(args.sourceFile) &&
          filenamesInQuery.length &&
          filenamesInQuery.some((value) => value.toLowerCase() !== sourceFile)
        ) {
          throw new Error("The structured sourceFile does not match the PDF filename in query text.");
        }

        const semanticQuery = rawQuery
          .replace(/\b\d{11}\.pdf\b/gi, " ")
          .replace(/\s+/g, " ")
          .trim();
        const query = semanticQuery || (sourceFile ? "NASA research paper passages" : rawQuery);

        const filters = {};
        if (Number.isInteger(args.yearFrom)) filters.yearFrom = args.yearFrom;
        if (Number.isInteger(args.yearTo)) filters.yearTo = args.yearTo;
        if (args.category) filters.category = clean(args.category);
        if (sourceFile) filters.sourceFile = sourceFile;

        const docs = await retrieveDocs(query, "NASA", clampInt(args.limit, 6, 1, 20), filters);

        if (sourceFile) {
          const mismatched = docs.filter(
            (doc) => String(doc.sourceFile || "").toLowerCase() !== sourceFile
          );
          if (mismatched.length) {
            throw new Error(
              `ChromaDB returned passages outside the exact sourceFile filter ${sourceFile}; results were rejected.`
            );
          }
          log(`Chroma exact-source retrieval: ${sourceFile}; query="${query}"; passages=${docs.length}`);
        } else {
          log(`Chroma semantic retrieval: query="${query}"; passages=${docs.length}`);
        }

        return result(docs);
      }
      case "getNasaPaperMetadata": {
        const sourceFile = clean(args.sourceFile);
        if (!/^\d{11}\.pdf$/i.test(sourceFile)) throw new Error("Provide an exact 11-digit NASA PDF filename.");
        const rows = await getCollectionRows(nasa, {
          where: buildMetadataWhere({ sourceFile }),
          includeDocuments: false,
        });
        if (!rows.length) throw new Error(`Paper ${sourceFile} is not indexed; no substitute was selected.`);
        const first = rows[0];
        const pageStarts = rows.map((row) => row.pageStart).filter(Number.isInteger);
        const pageEnds = rows.map((row) => row.pageEnd).filter(Number.isInteger);
        const pages = new Set(pageStarts);
        return result({
          sourceFile: first.sourceFile,
          title: first.title,
          year: Number.isInteger(first.year) ? first.year : yearFromSource(sourceFile),
          category: first.category || null,
          chunks: rows.length,
          firstPage: pageStarts.length ? Math.min(...pageStarts) : null,
          lastPage: pageEnds.length ? Math.max(...pageEnds) : null,
          pageCount: pages.size,
        });
      }
      case "findRelatedNasaPapers": {
        let query = clean(args.query);
        if (!query && args.sourceFile) {
          const paperRows = await getSourcePassages(nasa, clean(args.sourceFile), { limit: 1 });
          const paper = paperRows[0];
          if (!paper) throw new Error("Source paper is not indexed.");
          query = `${paper.title || ""} ${String(paper.content || "").slice(0, 1000)}`.trim();
        }
        if (!query) throw new Error("Provide a query or an exact sourceFile.");
        return result(await retrieveDocs(query, "NASA", clampInt(args.limit, 8, 1, 20), {}));
      }
      case "downloadNasaPaper": {
        const sourceFile = clean(args.sourceFile);
        const id = sourceFile.replace(/\.pdf$/i, "");
        if (!/^\d{11}$/.test(id)) throw new Error("Expected an 11-digit NASA NTRS source filename.");
        const exists = await nasa.get({ where: buildMetadataWhere({ sourceFile }), limit: 1, include: ["metadatas"] });
        if (!exists?.ids?.length) throw new Error(`Paper ${sourceFile} is not indexed. Resolve its identity before requesting a source URL.`);
        return result({ sourceFile, ntrsRecordUrl: `https://ntrs.nasa.gov/citations/${id}`, pdfUrl: `https://ntrs.nasa.gov/api/citations/${id}/downloads/${sourceFile}`, note: "URL candidate only; the live NTRS record must be checked before assuming the file is downloadable." });
      }
      case "extractResearchEquations":
      case "extractResearchTables":
      case "extractResearchFigures": {
        const sourceFile = clean(args.sourceFile);
        if (!/^\d{11}\.pdf$/i.test(sourceFile)) throw new Error("Extraction requires an exact 11-digit NASA PDF filename.");
        const kind = name === "extractResearchEquations" ? "equations" : name === "extractResearchTables" ? "tables" : "figures";
        const from = Number.isInteger(args.pageStart) ? args.pageStart : undefined;
        const to = Number.isInteger(args.pageEnd) ? args.pageEnd : from;
        const pdfResult = await pdfAssets(sourceFile, kind, from, to);
        if (pdfResult.available) {
          const annotated = annotateExtractionResponse(pdfResult.data, kind, sourceFile, args.limit);
          if (Array.isArray(annotated)) {
            return result({
              sourceFile,
              [kind]: annotated,
              candidate_count: annotated.length,
              human_verified_count: annotated.filter((item) => item.humanVerified).length,
              unverified_candidate_count: annotated.filter((item) => !item.humanVerified).length,
              extraction_source: "scientific-pdf-service",
              evidence_policy: "Only candidates explicitly confirmed against the original source page are evidence-eligible.",
            });
          }
          return result({
            sourceFile,
            ...annotated,
            document_id: pdfResult.documentId,
            extraction_source: "scientific-pdf-service",
            evidence_policy: "Only candidates explicitly confirmed against the original source page are evidence-eligible.",
          });
        }
        if (pdfResult.pending) {
          return result({
            sourceFile,
            status: "extraction_in_progress",
            job: pdfResult.job,
            message: pdfResult.reason || "Structured PDF extraction is still running. Retry this request after the job completes; no empty-result conclusion has been made.",
          });
        }
        const candidates = await textCandidates(sourceFile, kind, from, to, args.limit);
        return result({
          sourceFile,
          status: "pdf_service_unavailable_or_source_not_registered",
          candidates,
          warning: `Only indexed text candidates are available. ${pdfResult.reason || "Register the original PDF in the PDF extraction workspace."}`,
          extraction_source: "chroma-indexed-text-only",
        });
      }
      case "compareNasaPapers": {
        let sourceFiles = Array.isArray(args.sourceFiles)
          ? [...new Set(args.sourceFiles.map((value) => clean(value)).filter(Boolean))]
          : [];
        if (args.allIndexed === true) sourceFiles = (await papers()).map((paper) => paper.sourceFile);
        if (sourceFiles.length < 2 || sourceFiles.length > 10) throw new Error("Provide between 2 and 10 distinct indexed NASA source filenames.");
        if (sourceFiles.some((file) => !/^\d{11}\.pdf$/i.test(file))) throw new Error("Comparison contains an invalid NASA source filename.");
        const inventory = await papers();
        const known = new Map(inventory.map((paper) => [paper.sourceFile.toLowerCase(), paper]));
        const unknown = sourceFiles.filter((sourceFile) => !known.has(sourceFile.toLowerCase()));
        if (unknown.length) throw new Error(`These exact source files are not indexed: ${unknown.join(", ")}. No replacements were selected.`);
        const ordered = sourceFiles.map((sourceFile) => known.get(sourceFile.toLowerCase()));
        const rows = await Promise.all(ordered.map(async (paper) => ({
          ...paper,
          passages: await passages(paper.sourceFile, undefined, undefined, clampInt(args.perPaperLimit, 6, 1, 12)),
        })));
        const missingEvidence = rows.filter((paper) => !paper.passages.length).map((paper) => paper.sourceFile);
        if (missingEvidence.length) throw new Error(`Comparison was stopped because no indexed passages were available for: ${missingEvidence.join(", ")}.`);
        return result({
          comparisonScope: args.allIndexed === true ? "all-indexed-papers" : "explicit-paper-identities",
          paperCount: rows.length,
          papers: rows,
          missingEvidence: [],
          analysisInstruction: "Compare only claims supported by each paper's supplied passages. Cite the exact sourceFile and pageStart for every substantive claim. Explicitly state when a paper has sparse indexed coverage. Missing coverage is not evidence of absence. Do not infer a paper's findings from its title or publication year.",
        });
      }
      case "analyzePressureOscillations": {
        const samples = args.samples;
        const sampleRateHz = Number(args.sampleRateHz);
        if (!Array.isArray(samples) || samples.length < 8 || samples.length > 200000 || !Number.isFinite(sampleRateHz) || sampleRateHz <= 0 || samples.some((value) => !Number.isFinite(Number(value)))) {
          throw new Error("Provide 8-200000 finite samples and a positive sampleRateHz.");
        }
        const values = samples.map(Number);
        const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
        const centered = values.map((value) => value - mean);
        const rms = Math.sqrt(centered.reduce((sum, value) => sum + value * value, 0) / values.length);
        const peakToPeak = Math.max(...centered) - Math.min(...centered);
        const n = Math.min(values.length, 4096);
        let best = { frequencyHz: 0, amplitude: 0 };
        for (let k = 1; k <= Math.floor(n / 2); k += 1) {
          let real = 0;
          let imaginary = 0;
          for (let j = 0; j < n; j += 1) {
            const angle = 2 * Math.PI * k * j / n;
            real += centered[j] * Math.cos(angle);
            imaginary -= centered[j] * Math.sin(angle);
          }
          const amplitude = 2 * Math.hypot(real, imaginary) / n;
          if (amplitude > best.amplitude) best = { frequencyHz: k * sampleRateHz / n, amplitude };
        }
        return result({ samples: values.length, analyzedSamples: n, sampleRateHz, meanPressure: mean, rmsOscillation: rms, peakToPeak, dominantFrequencyHz: best.frequencyHz, dominantAmplitude: best.amplitude, fftNote: `Direct DFT uses ${n} samples; resolution ${sampleRateHz / n} Hz.${values.length > n ? " Only the first 4096 samples were analyzed." : ""}` });
      }
      case "calculateAcousticModes": {
        const length = Number(args.chamberLengthM);
        const radius = Number(args.chamberRadiusM);
        const soundSpeed = Number(args.soundSpeedMps);
        const maxMode = clampInt(args.maxMode, 3, 1, 6);
        if (!(length > 0 && radius > 0 && soundSpeed > 0)) throw new Error("Chamber length, radius and sound speed must be positive.");
        const modes = [];
        for (let n = 1; n <= maxMode; n += 1) modes.push({ mode: `longitudinal n=${n}`, frequencyHz: soundSpeed * n / (2 * length), assumption: "ideal one-dimensional closed-closed tube" });
        const roots = [1.84118, 3.05424, 4.20119, 5.31755, 6.41562, 7.50127];
        roots.slice(0, maxMode).forEach((root) => modes.push({ mode: `first radial family; root=${root}`, frequencyHz: soundSpeed * root / (2 * Math.PI * radius), assumption: "rigid circular cylinder; first azimuthal family" }));
        return result({ modes, limitations: "Idealized acoustic estimates only; injector, boundary, mean-flow, temperature-gradient and combustion-coupling effects are not modeled." });
      }
      case "analyzeStabilityParameters": {
        const zeta = Number(args.zeta);
        const frequency = Number(args.naturalFrequencyHz);
        if (args.zeta !== undefined && (!Number.isFinite(zeta) || zeta < 0)) throw new Error("zeta must be a finite non-negative damping ratio.");
        if (args.naturalFrequencyHz !== undefined && (!Number.isFinite(frequency) || frequency <= 0)) throw new Error("naturalFrequencyHz must be positive.");
        const output = {};
        if (args.zeta !== undefined && args.naturalFrequencyHz !== undefined) {
          output.dampedFrequencyHz = frequency * Math.sqrt(Math.max(0, 1 - zeta * zeta));
          output.regime = zeta < 1 ? "underdamped" : zeta === 1 ? "critically damped" : "overdamped";
        }
        if (Number(args.initialAmplitude) > 0 && Number(args.nextAmplitude) > 0) {
          output.logarithmicDecrement = Math.log(Number(args.initialAmplitude) / Number(args.nextAmplitude));
          output.estimatedDampingRatio = output.logarithmicDecrement / Math.sqrt(4 * Math.PI ** 2 + output.logarithmicDecrement ** 2);
        }
        if (!Object.keys(output).length) throw new Error("Supply zeta and naturalFrequencyHz, or initialAmplitude and nextAmplitude.");
        return result(output);
      }
      case "buildResearchTimeline": {
        const all = await papers();
        const yearFrom = Number.isInteger(args.yearFrom) ? args.yearFrom : undefined;
        const yearTo = Number.isInteger(args.yearTo) ? args.yearTo : undefined;
        return result(all.filter((paper) => (yearFrom === undefined || paper.year >= yearFrom) && (yearTo === undefined || paper.year <= yearTo)));
      }
      default:
        throw new Error(`Unknown native research tool: ${name}`);
    }
  }

  return { list, call: async (name, args) => call(name, args) };
}
