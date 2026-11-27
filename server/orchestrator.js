import { classifyResearchIntent, extractRequestedSourceFiles, resolveComparisonPapers } from "./research-intent.js";


/**
 * 4SightAI Agentic RAG Orchestrator
 *
 * Supports:
 * - Retrieval-Augmented Generation
 * - Agentic planning and task dependencies
 * - Multiple LLM providers and fallback
 * - Native NASA research tools
 * - NASA semantic search
 * - NASA paper passage retrieval
 * - Evidence-based answer synthesis
 */

const PLANNER_SYSTEM =
  "You are the planning engine of 4SightAI. Break complex questions " +
  "into focused research tasks. Use available tools when appropriate. " +
  "For NASA research, search the NASA database and retrieve original " +
  "paper passages. Never invent filenames, page numbers or evidence. " +
  "Return only valid JSON.";

const ROUTER_SYSTEM = [
  "You are an adaptive execution router for a NASA technical research assistant.",
  "Decide the execution strategy from the actual work required, not from keywords, message length, punctuation, or fixed phrase patterns.",
  "Use simple mode when the request can be answered reliably with one direct operation, such as one focused retrieval followed by a concise answer, or a straightforward explanation of one retrieved passage.",
  "Use complex mode when fulfilling the request requires multiple dependent research operations, synthesis across multiple papers or evidence sets, a multi-step investigation, or one or more specialized research tools/calculations.",
  "Consider the user's latest message together with the supplied conversation history. Resolve references to earlier papers, results, parameters, and requests before deciding.",
  "Do not classify a request as complex merely because it is long, or as simple merely because it is short.",
  "Do not decide whether the topic is allowed or whether evidence exists; source-scope and evidence validation are separate safeguards.",
  "Return only valid JSON with keys: mode (simple or complex), rationale (one short sentence), and required_operations (array of concise operation descriptions)."
].join(" ");

const TOOL_ARGS_SYSTEM =
  "Generate valid JSON arguments for the specified native research tool. Follow its " +
  "input schema exactly. Use actual values from the question and prior results. " +
  'Never invent required values. If unavailable return {"error":"what is missing"}.';

const WORKER_SYSTEM =
  "You are a specialist research worker. Complete your assigned task using " +
  "the supplied knowledge-base excerpts and prior results. Do not invent facts. " +
  "Native table, equation and figure extraction results are machine candidates unless both humanVerified and evidenceEligible are true. " +
  "When either field is false or absent, label the result as an unverified extraction candidate, preserve its exact PDF filename and physical page, " +
  "and do not present its symbols, cell values, caption-to-figure association or boundaries as established scientific facts. " +
  "Never fill missing cells, repair unreadable symbols or infer unobserved content.";

const SYNTH_SYSTEM =
  "You are the 4SightAI NASA research assistant. Answer only the exact question asked, " +
  "using the supplied NASA evidence. Preserve exact NASA PDF filenames and relevant page numbers. " +
  "Never invent citations or claim failed tools succeeded. Do not add summaries, coverage tables, " +
  "recommendations, background explanations, or instructions for accessing papers unless explicitly requested. " +
  "For paper-finding requests, return only paper title, year when present in evidence, exact PDF filename, " +
  "and relevant page numbers. Do not describe what each page contains. Use a compact numbered list, not a table. " +
  "Treat native extraction results as unverified machine candidates unless both humanVerified and evidenceEligible are true. " +
  "When extraction candidates are requested, show them only as candidates and explicitly state that source-page verification is pending. " +
  "Never silently promote unverified equation text, table cells, values or figure matches into scientific facts.";

const shorten = (value, max) => {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  return text.length > max ? text.slice(0, max - 3) + "..." : text;
};

const limitText = (value, max) => {
  const text = String(value ?? "");
  return text.length > max
    ? `${text.slice(0, Math.max(0, max - 48))}\n[Context truncated at configured character limit.]`
    : text;
};

const MAX_SYNTHESIS_CHARS = Math.max(
  4000,
  Number(process.env.ORCH_MAX_SYNTHESIS_CHARS) || 16000
);
const MAX_WORKER_CONTEXT_CHARS = Math.max(
  2500,
  Number(process.env.ORCH_MAX_WORKER_CONTEXT_CHARS) || 10000
);

export function compactConversationHistory(history = [], maxMessages = 8, maxChars = 450) {
  if (!Array.isArray(history)) return [];
  return history.slice(-maxMessages).map((item) => ({
    role: item?.role === "assistant" || item?.role === "bot" ? "assistant" : "user",
    content: shorten(item?.content ?? item?.text ?? "", maxChars),
  })).filter((item) => item.content);
}

export function boundEvidenceResults(results = [], maxChars = MAX_SYNTHESIS_CHARS) {
  let remaining = Math.max(1000, Number(maxChars) || MAX_SYNTHESIS_CHARS);
  const bounded = [];
  for (const result of results) {
    const heading =
      `## ${result.id}: ${result.title}\n` +
      `STATUS: ${result.error ? "FAILED" : "COMPLETED"}\n` +
      `${result.evidence_status ? `EVIDENCE STATUS: ${result.evidence_status}\n` : ""}` +
      `RESULT:\n`;
    const reserve = Math.min(heading.length, remaining);
    if (remaining <= reserve) break;
    const available = remaining - reserve;
    const original = String(result.output ?? "");
    const truncationNote = "\n[Evidence truncated to respect synthesis context limit.]";
    const clipped = original.length > available
      ? (available > truncationNote.length
          ? `${original.slice(0, available - truncationNote.length)}${truncationNote}`
          : original.slice(0, available))
      : original;
    bounded.push(heading + clipped);
    remaining -= reserve + clipped.length + 2;
    if (remaining <= 0) break;
  }
  return bounded.join("\n\n");
}

export function extractJson(text) {
  const fenced = String(text).match(
    /```(?:json)?\s*([\s\S]*?)```/i
  );

  const body = fenced ? fenced[1] : String(text);
  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");

  if (start < 0 || end < start) {
    throw new Error("No JSON object found in model response.");
  }

  return JSON.parse(body.slice(start, end + 1));
}

/**
 * Parse the structured MCP output from a previous task.
 */
function parsePriorToolPayload(output) {
  if (output && typeof output === "object") return output;
  if (typeof output !== "string") return null;

  const marker = "and returned:\n";
  const index = output.indexOf(marker);
  const raw = (index >= 0 ? output.slice(index + marker.length) : output).trim();

  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

/**
 * Find the actual source PDF filename returned by NASA search.
 * Supports complete JSON and truncated JSON.
 */
function findNasaPaperInPrior(prior) {
  if (typeof prior !== "string") return null;

  const marker = "and returned:\n";
  const index = prior.indexOf(marker);

  if (index < 0) return null;

  const raw = prior.slice(index + marker.length).trim();

  try {
    const data = JSON.parse(raw);

    const candidates = Array.isArray(data.results)
      ? data.results
      : Array.isArray(data)
        ? data
        : [data];

    const found = candidates.find(
      item =>
        item &&
        typeof item.sourceFile === "string" &&
        item.sourceFile.trim()
    );

    if (found) return found;
  } catch {
    // Try extracting the filename from a partial JSON response.
  }

  const regex =
    /"sourceFile"\s*:\s*"((?:\\.|[^"\\])*)"/g;

  let match;

  while ((match = regex.exec(raw)) !== null) {
    try {
      const sourceFile = JSON.parse(`"${match[1]}"`);

      if (
        typeof sourceFile === "string" &&
        /^\d{11}\.pdf$/i.test(sourceFile)
      ) {
        return { sourceFile };
      }
    } catch {
      // Ignore malformed fragments.
    }
  }

  return null;
}

/**
 * Collect unique NASA paper records from successful dependent search results.
 * The result output wraps native JSON after the "and returned:" marker.
 */
function collectNasaPaperRecords(value, records = []) {
  if (Array.isArray(value)) {
    for (const item of value) collectNasaPaperRecords(item, records);
    return records;
  }

  if (!value || typeof value !== "object") return records;

  if (
    typeof value.sourceFile === "string" &&
    /^\d{11}\.pdf$/i.test(value.sourceFile.trim())
  ) {
    records.push({
      sourceFile: value.sourceFile.trim(),
      title: typeof value.title === "string" ? value.title : "",
      year: Number.isInteger(value.year) ? value.year : null,
      pageStart: Number.isInteger(value.pageStart) ? value.pageStart : undefined,
      pageEnd: Number.isInteger(value.pageEnd) ? value.pageEnd : undefined,
    });
  }

  for (const [key, child] of Object.entries(value)) {
    if (key !== "sourceFile") collectNasaPaperRecords(child, records);
  }

  return records;
}

function papersFromDependentResults(dependentResults = []) {
  const records = [];

  for (const result of dependentResults) {
    if (result?.error || result?.tool !== "searchNasaByFilters") continue;
    const payload = parsePriorToolPayload(result._rawToolData ?? result.output);
    if (payload) collectNasaPaperRecords(payload, records);
  }

  const seen = new Set();
  return records.filter(record => {
    const key = record.sourceFile.toLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function sourceReferencesFromToolPayload(payload, domain = "NASA") {
  let data = payload;

  if (typeof payload === "string") {
    try {
      data = JSON.parse(payload);
    } catch {
      return [];
    }
  }

  const records = collectNasaPaperRecords(data);
  const seen = new Set();

  return records.map(record => ({
    domain,
    sourceFile: record.sourceFile,
    ...(record.title ? { title: record.title } : {}),
    ...(record.year !== null ? { year: record.year } : {}),
    ...(record.pageStart !== undefined ? { pageStart: record.pageStart } : {}),
    ...(record.pageEnd !== undefined ? { pageEnd: record.pageEnd } : {}),
  })).filter(source => {
    const key = [
      source.domain,
      source.sourceFile,
      source.pageStart ?? "",
      source.pageEnd ?? "",
    ].join("|");
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function mergeSourceReferences(...groups) {
  const byKey = new Map();

  for (const source of groups.flat()) {
    if (!source || typeof source !== "object") continue;
    const key = [
      source.domain || "NASA",
      source.sourceFile || source.title || "",
      source.pageStart ?? "",
      source.pageEnd ?? "",
    ].join("|");
    if (!byKey.has(key)) byKey.set(key, source);
    else byKey.set(key, { ...byKey.get(key), ...source });
  }

  return [...byKey.values()];
}



export function isAllPapersComparisonRequest(question) {
  const text = String(question ?? "");
  return /\b(?:compare|comparison|contrast|versus|vs\.?)\b/i.test(text) &&
    /\b(?:all|every|entire|whole|complete|all the available)\b/i.test(text);
}

export function validateToolArguments(spec, args) {
  if (!spec || !spec.inputSchema || !args || typeof args !== "object" || Array.isArray(args)) {
    throw new Error("Tool specification and object arguments are required.");
  }
  const schema = spec.inputSchema;
  const properties = schema.properties || {};
  const allowed = new Set(Object.keys(properties));
  const unknown = Object.keys(args).filter((key) => !allowed.has(key));
  if (unknown.length) throw new Error(`Unexpected tool arguments: ${unknown.join(", ")}`);

  for (const key of schema.required || []) {
    if (!(key in args) || args[key] === undefined || args[key] === null || args[key] === "") {
      throw new Error(`Missing required tool argument: ${key}`);
    }
  }

  for (const [key, value] of Object.entries(args)) {
    if (value === undefined || value === null) continue;
    const type = properties[key]?.type;
    if (type === "string" && typeof value !== "string") {
      throw new Error(`Tool argument "${key}" must be a string.`);
    }
    if (type === "boolean" && typeof value !== "boolean") {
      throw new Error(`Tool argument "${key}" must be a boolean.`);
    }
    if (type === "number" && (typeof value !== "number" || !Number.isFinite(value))) {
      throw new Error(`Tool argument "${key}" must be a finite number.`);
    }
    if (type === "integer" && (!Number.isInteger(value) || !Number.isFinite(value))) {
      throw new Error(`Tool argument "${key}" must be a finite integer.`);
    }
    if (type === "array" && !Array.isArray(value)) {
      throw new Error(`Tool argument "${key}" must be an array.`);
    }
    if (type === "array" && properties[key]?.items?.type === "number" &&
        value.some((item) => typeof item !== "number" || !Number.isFinite(item))) {
      throw new Error(`Every item in "${key}" must be a finite number.`);
    }
    if (type === "array" && properties[key]?.items?.type === "string" &&
        value.some((item) => typeof item !== "string" || !item.trim())) {
      throw new Error(`Every item in "${key}" must be a non-empty string.`);
    }
  }
  return true;
}

export function validateRoutingDecision(decision) {
  const mode = String(decision?.mode || "").toLowerCase();
  if (!["simple", "complex"].includes(mode)) {
    throw new Error("Router decision must specify mode simple or complex.");
  }
  const operations = Array.isArray(decision.required_operations)
    ? decision.required_operations.filter((item) => typeof item === "string").slice(0, 8)
    : [];
  return {
    mode,
    rationale: typeof decision.rationale === "string" ? decision.rationale.slice(0, 300) : "",
    required_operations: operations,
  };
}

export function validatePlan(
  plan,
  modelKeys,
  fallbackModel,
  maxSubtasks = 4,
  toolNames = []
) {
  const supplied = Array.isArray(plan?.subtasks) ? plan.subtasks : [];
  if (supplied.length > maxSubtasks) {
    throw new Error(`Planner returned ${supplied.length} tasks; the configured maximum is ${maxSubtasks}.`);
  }
  const raw = supplied;

  if (!raw.length) {
    throw new Error("Planner returned no subtasks.");
  }

  const subtasks = raw.map((task, index) => ({
    ...task,
    id: String(task?.id || `t${index + 1}`),
  }));

  const ids = new Set(subtasks.map(task => task.id));

  for (const task of subtasks) {
    task.title = task.title || task.id;
    task.instruction = task.instruction || task.title;

    task.search_query =
      typeof task.search_query === "string"
        ? task.search_query.trim()
        : "";

    task.model = modelKeys.includes(task.model)
      ? task.model
      : fallbackModel;

    const dependencies = Array.isArray(task.depends_on) ? task.depends_on.map(String) : [];
    const unknownDependencies = dependencies.filter((id) => !ids.has(id));
    if (unknownDependencies.length) {
      throw new Error(`Task ${task.id} depends on unknown task(s): ${unknownDependencies.join(", ")}.`);
    }
    if (dependencies.includes(task.id)) {
      throw new Error(`Task ${task.id} cannot depend on itself.`);
    }
    task.depends_on = [...new Set(dependencies)];

    const name = typeof task.tool === "string" ? task.tool : task.tool?.name;
    if (name && !toolNames.includes(name)) {
      throw new Error(`Planner selected an unavailable tool: ${name}.`);
    }
    if (name) task.tool = name;
    else delete task.tool;
  }

  // Passage retrieval must wait for NASA semantic search.
  const nasaSearch = subtasks.find(
    task =>
      typeof task.tool === "string" &&
      task.tool === "searchNasaByFilters"
  );

  if (nasaSearch) {
    for (const task of subtasks) {
      if (
        task.tool === "getNasaPaperMetadata" &&
        !task.depends_on.includes(nasaSearch.id)
      ) {
        task.depends_on.push(nasaSearch.id);
      }
    }
  }

  // Reject dependency cycles and self/unknown dependencies instead of silently running an invalid plan.
  const visiting = new Set();
  const visited = new Set();
  function visit(id) {
    if (visiting.has(id)) throw new Error("Planner returned a cyclic task dependency.");
    if (visited.has(id)) return;
    visiting.add(id);
    for (const dep of subtasks.find((task) => task.id === id).depends_on) visit(dep);
    visiting.delete(id);
    visited.add(id);
  }
  for (const task of subtasks) visit(task.id);

  return {
    task_summary: plan.task_summary || "",
    primary_model: modelKeys.includes(plan.primary_model)
      ? plan.primary_model
      : fallbackModel,
    subtasks,
  };
}

function readableToolEvidence(toolName, rawResult) {
  let data = rawResult;
  if (typeof rawResult === "string") {
    try { data = JSON.parse(rawResult); } catch { return String(rawResult).slice(0, 12000); }
  }
  if (toolName === "compareNasaPapers") {
    const papers = Array.isArray(data?.papers) ? data.papers : [];
    return papers.map((paper, index) => {
      const pages = Array.isArray(paper.passages) ? paper.passages : [];
      const heading = `PAPER ${index + 1}: ${paper.title || "Untitled paper"} (${paper.year || "year not recorded"})\nSOURCE: ${paper.sourceFile}\nINDEXED PASSAGES: ${pages.length}`;
      const excerpts = pages.map((passage) => `PDF page ${passage.pageStart ?? "unknown"}${passage.pageEnd && passage.pageEnd !== passage.pageStart ? `-${passage.pageEnd}` : ""}: ${shorten(passage.content || "", 1800)}`).join("\n");
      return `${heading}\n${excerpts || "No indexed passages were returned."}`;
    }).join("\n\n---\n\n");
  }
  if (toolName === "searchNasaByFilters") {
    const rows = Array.isArray(data) ? data : Array.isArray(data?.results) ? data.results : [];
    return rows.map((paper, index) => `MATCH ${index + 1}: ${paper.title || "Untitled"} (${paper.year || "year unknown"})\nSOURCE: ${paper.sourceFile || "unknown"} | PDF pages ${paper.pageStart ?? "?"}-${paper.pageEnd ?? paper.pageStart ?? "?"}\nEVIDENCE: ${shorten(paper.content || "", 1800)}`).join("\n\n") || "No matching indexed NASA passages were found.";
  }
  if (["extractResearchTables", "extractResearchEquations", "extractResearchFigures"].includes(toolName)) {
    const kind = toolName === "extractResearchTables" ? "tables" : toolName === "extractResearchEquations" ? "equations" : "figures";
    const rows = Array.isArray(data?.[kind]) ? data[kind] : Array.isArray(data?.candidates) ? data.candidates : [];
    if (!rows.length) return `PDF extraction status: ${data?.status || "no candidates"}. ${data?.warning || data?.message || "No structured candidates were returned."}`;
    return rows.slice(0, 30).map((item, index) => {
      const page = item.pdf_page_number ?? item.page ?? (Number.isInteger(item.page_index) ? item.page_index + 1 : "unknown");
      const verified = item.humanVerified === true && item.evidenceEligible === true;
      const evidenceLabel = verified
        ? "HUMAN-VERIFIED SOURCE-PAGE REVIEW"
        : "UNVERIFIED MACHINE CANDIDATE — NOT ELIGIBLE AS ESTABLISHED EVIDENCE";
      const source = item.sourceFile || data?.sourceFile || "source filename unavailable";
      if (kind === "tables") {
        const grid = Array.isArray(item.rows) ? item.rows.map((row) => Array.isArray(row) ? row.join(" | ") : String(row ?? "")).join("\n") : "No structured rows returned.";
        return `TABLE ${index + 1} | ${source} | PDF page ${page} | ${evidenceLabel} | ${item.status || "candidate"}\n${item.caption || "Caption not detected"}\n${grid}`;
      }
      return `${kind.slice(0, -1).toUpperCase()} ${index + 1} | ${source} | PDF page ${page} | ${evidenceLabel} | ${item.status || "candidate"}\n${item.raw_text || item.equationText || item.caption || item.text || "No text captured."}`;
    }).join("\n\n") + (data?.warning ? `\n\nNOTE: ${data.warning}` : "");
  }
  if (toolName === "buildResearchTimeline") {
    const rows = Array.isArray(data) ? data : [];
    return rows.map((paper, index) => `${index + 1}. ${paper.title || "Untitled"} (${paper.year || "year unknown"}) - ${paper.sourceFile}; ${paper.pageCount ?? "?"} indexed pages`).join("\n");
  }
  if (Array.isArray(data)) return data.map((item) => typeof item === "string" ? item : Object.entries(item || {}).map(([key, value]) => `${key}: ${String(value ?? "")}`).join("; ")).join("\n");
  if (data && typeof data === "object") {
    return Object.entries(data).map(([key, value]) => `${key}: ${typeof value === "string" ? value : Array.isArray(value) ? value.join(", ") : String(value)}`).join("\n");
  }
  return String(data ?? "");
}

function extractionEvidenceStatus(toolName, rawResult) {
  if (!["extractResearchTables", "extractResearchEquations", "extractResearchFigures"].includes(toolName)) return null;
  let data = rawResult;
  if (typeof rawResult === "string") {
    try { data = JSON.parse(rawResult); } catch { return "UNVERIFIED_EXTRACTION_OUTPUT"; }
  }
  const kind = toolName === "extractResearchTables" ? "tables" : toolName === "extractResearchEquations" ? "equations" : "figures";
  const rows = Array.isArray(data?.[kind]) ? data[kind]
    : Array.isArray(data?.items) ? data.items
      : Array.isArray(data?.candidates) ? data.candidates
        : Array.isArray(data) ? data : [];
  if (!rows.length) return "NO_EXTRACTION_CANDIDATES";
  const verified = rows.filter((item) => item?.humanVerified === true && item?.evidenceEligible === true).length;
  if (verified === rows.length) return `HUMAN_VERIFIED (${verified}/${rows.length})`;
  if (verified > 0) return `MIXED — ${verified}/${rows.length} HUMAN-VERIFIED; REMAINDER UNVERIFIED`;
  return `UNVERIFIED MACHINE CANDIDATES (${rows.length}); NOT ELIGIBLE AS ESTABLISHED EVIDENCE`;
}

function naturalLanguageAnswer(text, fallbackEvidence = "") {
  const raw = String(text ?? "").trim();
  if (!raw) return fallbackEvidence || "I retrieved source evidence but could not produce a reliable synthesis.";
  const candidate = raw.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
  if (candidate.startsWith("{") || candidate.startsWith("[")) {
    try {
      const parsed = JSON.parse(candidate);
      for (const key of ["reply", "answer", "response", "text", "content"]) {
        if (typeof parsed?.[key] === "string" && parsed[key].trim()) return parsed[key].trim();
      }
      return fallbackEvidence || "The research tools returned structured evidence, but the language model did not provide a readable answer. Please retry the question; the source files and page references were retained.";
    } catch {
      return fallbackEvidence || "The language model returned malformed structured output. I have withheld it rather than presenting it as a verified research answer.";
    }
  }
  return raw;
}

export function createOrchestrator({
  models,
  callModel,
  retrieve,
  listTopics = async () => [],
  tools = null,
  plannerModel,
  routerModel,
  synthModel,
  supportEmail = "support@4sightai.com",
  maxParallel = 3,
  maxAttempts = 3,
  cooldownMs = 60_000,
  log = () => {},
}) {
  const keys = Object.keys(models || {});

  if (!keys.length) {
    throw new Error("At least one model must be configured.");
  }

  if (typeof callModel !== "function") {
    throw new Error("callModel must be a function.");
  }

  if (typeof retrieve !== "function") {
    throw new Error("retrieve must be a function.");
  }

  const planner = keys.includes(plannerModel)
    ? plannerModel
    : keys[0];

  const router = keys.includes(routerModel)
    ? routerModel
    : keys[0];

  const forcedSynth = keys.includes(synthModel)
    ? synthModel
    : null;

  const downUntil = new Map();

  function toolSpecs(domain = "NASA") {
    try {
      const all = tools?.list?.() || [];
      // All currently registered native research tools operate on NASA material.
      if (domain === "NASA") return all;
      return [];
    } catch {
      return [];
    }
  }

  function attemptOrder(preferred) {
    const order = [
      preferred,
      ...keys.filter(key => key !== preferred),
    ];

    const now = Date.now();

    return [
      ...order.filter(key => (downUntil.get(key) || 0) <= now),
      ...order.filter(key => (downUntil.get(key) || 0) > now),
    ].slice(0, Math.max(1, maxAttempts));
  }

  async function callWithFallback(
    preferred,
    system,
    user,
    signal,
    label = "model call"
  ) {
    const errors = [];

    for (const key of attemptOrder(preferred)) {
      if (signal?.aborted) {
        throw new Error("Operation aborted.");
      }

      const started = Date.now();

      try {
        const text = await callModel(
          key,
          system,
          user,
          signal
        );

        log(
          `${label}: ${key} answered in ${Date.now() - started} ms`
        );

        return { text, model: key };
      } catch (error) {
        errors.push(`${key}: ${error.message}`);

        if (!signal?.aborted && cooldownMs > 0) {
          downUntil.set(key, Date.now() + cooldownMs);
        }

        log(
          `${label}: ${key} failed after ${Date.now() - started} ms ` +
          `(${error.message})`
        );
      }
    }

    throw new Error(
      `All models failed: ${errors.join(" | ")}`
    );
  }

  async function shouldOrchestrate(question, signal, history = []) {
    const specs = toolSpecs("NASA");
    const recentHistory = Array.isArray(history)
      ? history.slice(-10).map((item) => ({
          role: item?.role === "assistant" || item?.role === "bot" ? "assistant" : "user",
          content: String(item?.content ?? item?.text ?? "").replace(/\s+/g, " ").trim().slice(0, 700),
        })).filter((item) => item.content)
      : [];

    const toolCatalog = specs.map((tool) => ({
      name: tool.name,
      description: shorten(tool.description, 180),
    }));

    const prompt = [
      "RECENT CONVERSATION:",
      recentHistory.length
        ? recentHistory.map((item) => `${item.role}: ${item.content}`).join("\n")
        : "(no previous conversation)",
      "",
      "LATEST STANDALONE QUESTION:",
      String(question ?? "").trim(),
      "",
      "AVAILABLE NASA RESEARCH TOOLS:",
      JSON.stringify(toolCatalog),
      "",
      "Choose the execution strategy based on the operations actually needed. If a specialized tool is required, choose complex mode. Do not invent tool names."
    ].join("\n");

    let routerRaw = "";

    try {
      const response = await callWithFallback(
        router,
        ROUTER_SYSTEM,
        prompt,
        signal,
        "adaptive routing"
      );

      routerRaw = String(response.text ?? "");
      const decision = validateRoutingDecision(extractJson(routerRaw));

      log(
        `Router ${response.model} selected ${decision.mode}: ` +
        `${shorten(decision.rationale || "no rationale supplied", 180)}; ` +
        `operations=${decision.required_operations.join("; ")}`
      );

      return decision.mode === "complex";
    } catch (error) {
      // Diagnostic only: capture the model output that failed JSON validation.
      // Keep the log bounded so malformed/verbose model responses cannot flood logs.
      if (routerRaw) {
        log(`Router raw response (truncated): ${shorten(routerRaw, 1500)}`);
      }

      // Safe failure: avoid launching an agent plan based on guessed keywords.
      // The scoped direct-RAG path still enforces NASA evidence rules.
      log(`Router unavailable; using direct NASA RAG path: ${error.message}`);
      return false;
    }
  }

  async function makePlan(question, signal, domain = "NASA", history = []) {
    const intent = classifyResearchIntent(question);
    const availableTools = new Set(toolSpecs(domain).map((tool) => tool.name));
    const primaryModel = planner;

    if (intent.type === "COMPARE" && availableTools.has("compareNasaPapers")) {
      return {
        task_summary: "Resolve the exact requested NASA papers from the indexed inventory and compare their original indexed passages.",
        primary_model: primaryModel,
        subtasks: [{
          id: "compare-papers",
          title: "Resolve and compare requested NASA papers",
          instruction: "Resolve every explicit publication year, exact title or source filename against the complete indexed inventory. Stop on missing or ambiguous identities. Compare only passages belonging to the resolved papers.",
          search_query: "",
          depends_on: [],
          model: primaryModel,
          tool: "compareNasaPapers",
        }],
      };
    }

    const extractionTool = ({
      EXTRACT_TABLES: "extractResearchTables",
      EXTRACT_EQUATIONS: "extractResearchEquations",
      EXTRACT_FIGURES: "extractResearchFigures",
    })[intent.type];
    if (extractionTool && availableTools.has(extractionTool)) {
      const exactFiles = intent.requestedSourceFiles || [];
      const pageMatch = String(question).match(/\bpages?\s+(\d+)(?:\s*[-–]\s*(\d+))?/i);
      const extractionTask = {
        id: "extract-assets",
        title: `Extract NASA ${intent.type.replace("EXTRACT_", "").toLowerCase()}`,
        instruction: "Use the exact resolved paper identity. Preserve PDF page numbers, source filename, extraction method and verification state. Do not fabricate rows, cells, equations or captions.",
        search_query: "",
        depends_on: [],
        model: primaryModel,
        tool: extractionTool,
      };
      if (pageMatch) {
        extractionTask.pageStart = Number(pageMatch[1]);
        extractionTask.pageEnd = Number(pageMatch[2] || pageMatch[1]);
      }
      if (exactFiles.length > 1) {
        if (exactFiles.length > 10) throw new Error("Please limit one extraction request to at most 10 exact source PDFs.");
        return {
          task_summary: "Extract candidates separately from every explicitly named and verified NASA PDF.",
          primary_model: primaryModel,
          subtasks: exactFiles.map((sourceFile, index) => ({ ...extractionTask, id: `extract-${index + 1}`, title: `${extractionTask.title} from ${sourceFile}`, sourceFile, depends_on: [] })),
        };
      }
      if (exactFiles.length === 1) extractionTask.sourceFile = exactFiles[0];
      if (intent.requestedYears?.length > 1 && !exactFiles.length) {
        if (intent.requestedYears.length > 10) throw new Error("Please limit one extraction request to at most 10 publication years.");
        return {
          task_summary: "Resolve every requested publication year independently against the complete inventory, then extract only its exact paper.",
          primary_model: primaryModel,
          subtasks: intent.requestedYears.map((year, index) => ({ ...extractionTask, id: `extract-year-${year}-${index + 1}`, title: `${extractionTask.title} (${year})`, requestedYear: year, depends_on: [] })),
        };
      }
      const year = intent.requestedYears?.length === 1 ? intent.requestedYears[0] : null;
      if (year) extractionTask.requestedYear = year;
      else if (!extractionTask.sourceFile) {
        return {
          task_summary: "Resolve a candidate paper through NASA retrieval, then run one extraction operation.",
          primary_model: primaryModel,
          subtasks: [
            { id: "resolve-paper", title: "Resolve NASA source", instruction: "Find the single most relevant indexed paper; do not select a paper if the request does not clearly identify one.", search_query: question, depends_on: [], model: primaryModel, tool: "searchNasaByFilters" },
            { ...extractionTask, depends_on: ["resolve-paper"] },
          ],
        };
      }
      return { task_summary: "Extract candidates from the exact resolved NASA source file.", primary_model: primaryModel, subtasks: [extractionTask] };
    }

    const catalog = keys
      .map(key => `- "${key}": ${shorten(models[key].description || "", 90)}`)
      .join("\n");

    const topics =
      (await listTopics().catch(() => [])).slice(0, 18).map(item => shorten(item, 90)).join("; ") ||
      "(unknown)";

    const specs = toolSpecs(domain);

    const toolBlock = specs.length
      ? "\nAVAILABLE TOOLS:\n" +
        specs.map(
          tool =>
            `- ${tool.name}: ${shorten(tool.description, 110)}; ` +
            `schema: ${shorten(JSON.stringify(tool.inputSchema || {}), 180)}`
        ).join("\n")
      : "";

    const prompt =
      `APPROVED SOURCE DOMAIN:\n${domain}\n\n` +
      `RECENT CONVERSATION CONTEXT:\n${compactConversationHistory(history).map((item) => `${item.role}: ${item.content}`).join("\n") || "(none)"}\n\n` +
      `CUSTOMER QUESTION:\n${question}\n\n` +
      `KNOWLEDGE BASE TOPICS:\n${topics}\n\n` +
      `AVAILABLE MODELS:\n${catalog}\n` +
      toolBlock +
      "\n\nPLANNING RULES:\n" +
      "- Create only the tasks required by the user's exact request. Do not create metadata or passage-retrieval tasks for a paper-discovery-only request.\n" +
      "- For a request only to find/list/show papers, use one searchNasaByFilters task and stop.\n" +
      "- Do not add summary, coverage, or access instructions unless explicitly requested.\n" +
      "- Give research tasks a focused search_query.\n" +
      `- The permitted source domain is ${domain}; do not use tools or retrieval from another domain.\n` +
        "- Use NASA search and NASA research tools only.\n" +
      "- Create a later passage retrieval task when original passages are requested.\n" +
      "- The passage task must depend on the NASA search task.\n" +
      "- Never guess a NASA source filename or page number.\n" +
      "- Use the actual sourceFile returned by the search tool.\n" +
      "- Do not create a final synthesis subtask.\n\n" +
      "Return only this JSON structure:\n" +
      JSON.stringify({
        task_summary: "one sentence",
        primary_model: keys[0],
        subtasks: [
          {
            id: "t1",
            title: "Research search",
            search_query: "focused search query",
            instruction: "what to find",
            depends_on: [],
            model: keys[0],
            tool: specs[0]?.name || "",
            reason: "why this task is needed",
          },
        ],
      }, null, 2);

    const { text, model } = await callWithFallback(
      planner,
      PLANNER_SYSTEM,
      prompt,
      signal,
      "planning"
    );

    const validated = validatePlan(
      extractJson(text),
      keys,
      model,
      4,
      specs.map(tool => tool.name)
    );

    // A planner response that contains only a search task is insufficient for
    // explicit equation/formula extraction. Add a deterministic dependent task.
    const wantsEquations = /\b(equation|equations|formula|formulas|calculate|calculation|parameters required)\b/i.test(question);
    const wantsTables = /\b(table|tabular|table format)\b/i.test(question);
    const searchTask = validated.subtasks.find(task => task.tool === "searchNasaByFilters");
    if (searchTask) {
      const addExtraction = (toolName, title, instruction) => {
        if (validated.subtasks.some(task => task.tool === toolName)) return;
        if (validated.subtasks.length >= 4) return;
        validated.subtasks.push({
          id: `t${validated.subtasks.length + 1}`,
          title,
          instruction,
          search_query: "",
          depends_on: [searchTask.id],
          model: validated.primary_model,
          tool: toolName,
        });
      };
      if (wantsEquations) addExtraction("extractResearchEquations", "Extract NASA equations", "Extract equation text from the most relevant paper returned by the dependent NASA search. Preserve source page numbers.");
      if (wantsTables) addExtraction("extractResearchTables", "Extract NASA tables", "Extract relevant tables from the most relevant paper returned by the dependent NASA search.");
    }

    log(`validated plan tasks=${validated.subtasks.length}; tools=${validated.subtasks.map(task => task.tool || "worker").join(",")}`);
    return validated;
  }

  async function runToolSubtask(
    sub,
    kb,
    prior,
    dependentResults,
    question,
    signal,
    started,
    domain
  ) {
    const base = {
      id: sub.id,
      title: sub.title,
      assigned_model: sub.model,
      tool: sub.tool,
    };

    try {
      const spec = toolSpecs(domain).find(
        tool => tool.name === sub.tool
      );

      if (!spec || typeof tools?.call !== "function") {
        throw new Error(`Tool "${sub.tool}" is unavailable.`);
      }

      let args = {};
      let modelUsed = null;

      // Deterministic native NASA semantic search.
      if (spec.name === "searchNasaByFilters") {
        const query =
          sub.search_query?.trim() ||
          sub.instruction?.trim() ||
          question.trim();

        if (!query) throw new Error("NASA search query is required.");

        args = { query, limit: 5 };
        if (Number.isInteger(sub.yearFrom)) args.yearFrom = sub.yearFrom;
        if (Number.isInteger(sub.yearTo)) args.yearTo = sub.yearTo;
        if (typeof sub.category === "string" && sub.category.trim()) {
          args.category = sub.category.trim();
        }

        log(`${sub.id}: prepared deterministic NASA search query`);
      }

      // Metadata lookup must use a filename returned by a dependent search.
      else if (spec.name === "getNasaPaperMetadata") {
        const paper = findNasaPaperInPrior(prior);
        if (!paper?.sourceFile) {
          throw new Error("No verified sourceFile found in dependent NASA search results.");
        }
        args = { sourceFile: paper.sourceFile };
        log(`${sub.id}: prepared metadata lookup for ${args.sourceFile}`);
      }

      // Equation/table extraction must use a filename returned by a dependent NASA search.
      else if (["extractResearchEquations", "extractResearchTables", "extractResearchFigures"].includes(spec.name)) {
        const exact = extractRequestedSourceFiles(question);
        const inventoryRaw = await tools.call("buildResearchTimeline", {}, signal);
        let inventory;
        try { inventory = typeof inventoryRaw === "string" ? JSON.parse(inventoryRaw) : inventoryRaw; }
        catch { throw new Error("NASA inventory returned invalid data; extraction was stopped."); }
        if (!Array.isArray(inventory)) throw new Error("The authoritative NASA paper inventory is unavailable.");
        let sourceFile = exact.length === 1 ? exact[0] : sub.sourceFile;
        if (!sourceFile && Number.isInteger(sub.requestedYear)) {
          const matches = inventory.filter((paper) => Number(paper.year) === sub.requestedYear);
          if (matches.length !== 1) {
            throw new Error(matches.length === 0
              ? `No indexed NASA paper matches publication year ${sub.requestedYear}. No other year was substituted.`
              : `Publication year ${sub.requestedYear} maps to multiple indexed papers. Specify an exact title or PDF filename: ${matches.map((paper) => `${paper.title} (${paper.sourceFile})`).join("; ")}.`);
          }
          sourceFile = matches[0].sourceFile;
        }
        if (!sourceFile) {
          const candidates = papersFromDependentResults(dependentResults);
          const unique = [...new Map(candidates.filter((paper) => paper?.sourceFile).map((paper) => [paper.sourceFile.toLowerCase(), paper])).values()];
          if (unique.length !== 1) throw new Error(`Extraction needs one unambiguous NASA paper identity. Specify a publication year, title or exact source filename; retrieved ${unique.length} candidate papers.`);
          sourceFile = unique[0].sourceFile;
        }
        if (!/^\d{11}\.pdf$/i.test(sourceFile)) throw new Error(`Invalid NASA source identity: ${sourceFile}`);
        if (!inventory.some((paper) => paper.sourceFile?.toLowerCase() === sourceFile.toLowerCase())) {
          throw new Error(`The exact source file ${sourceFile} is not in the indexed inventory. No substitute was selected.`);
        }
        args = { sourceFile, limit: 30 };
        const pageRange = String(sub.instruction || question).match(/\bpages?\s+(\d+)(?:\s*[-–]\s*(\d+))?/i);
        if (pageRange) {
          args.pageStart = Number(pageRange[1]);
          args.pageEnd = Number(pageRange[2] || pageRange[1]);
        } else if (Number.isInteger(sub.pageStart)) {
          args.pageStart = sub.pageStart;
          args.pageEnd = Number.isInteger(sub.pageEnd) ? sub.pageEnd : sub.pageStart;
        }
        log(`${sub.id}: prepared ${spec.name} for verified source ${args.sourceFile}`);
      }

      // Resolve comparison papers against the authoritative indexed inventory,
      // not the top-N semantic search results (which can omit older/sparse papers).
      else if (spec.name === "compareNasaPapers") {
        const inventoryRaw = await tools.call("buildResearchTimeline", {}, signal);
        let inventory;
        try { inventory = typeof inventoryRaw === "string" ? JSON.parse(inventoryRaw) : inventoryRaw; }
        catch { throw new Error("NASA paper inventory returned invalid data; comparison was stopped."); }
        const candidates = papersFromDependentResults(dependentResults);
        const resolution = resolveComparisonPapers(question, inventory, candidates);
        args = { sourceFiles: resolution.selected.map((paper) => paper.sourceFile), perPaperLimit: 6 };
        log(`${sub.id}: resolved ${args.sourceFiles.length} exact papers by ${resolution.matchedBy}: ${args.sourceFiles.join(", ")}`);
      }

      // Other native tools continue using model-generated arguments.
      else {
        const prompt =
          `APPROVED SOURCE DOMAIN:\n${domain}\n\n` +
      `CUSTOMER QUESTION:\n${question}\n\n` +
          `SUBTASK:\n${sub.instruction}\n\n` +
          `TOOL: ${spec.name}\n` +
          `DESCRIPTION: ${spec.description}\n` +
          `INPUT SCHEMA: ${JSON.stringify(spec.inputSchema || {})}\n\n` +
          `KNOWLEDGE BASE:\n${limitText(kb || "(none)", MAX_WORKER_CONTEXT_CHARS / 2)}\n\n` +
          `PRIOR RESULTS:\n${limitText(prior, MAX_WORKER_CONTEXT_CHARS / 2)}`;

        const response = await callWithFallback(
          sub.model,
          TOOL_ARGS_SYSTEM,
          prompt,
          signal,
          `step ${sub.id} input`
        );

        const parsed = extractJson(response.text);

        if (
          !parsed ||
          typeof parsed !== "object" ||
          Array.isArray(parsed)
        ) {
          throw new Error("Invalid tool argument JSON.");
        }

        if (parsed.error) {
          throw new Error(parsed.error);
        }

        args =
          parsed.arguments &&
          typeof parsed.arguments === "object" &&
          !Array.isArray(parsed.arguments)
            ? { ...parsed.arguments }
            : { ...parsed };

        modelUsed = response.model;
      }

      validateToolArguments(spec, args);

      log(
        `${sub.id}: calling ${spec.name} with arguments ${JSON.stringify(args)}`
      );

      const toolStarted = Date.now();

      const result = await tools.call(
        spec.name,
        args,
        signal
      );

      if (spec.name === "compareNasaPapers") {
        let comparison;
        try {
          comparison = typeof result === "string" ? JSON.parse(result) : result;
        } catch {
          throw new Error("Comparison tool returned invalid JSON evidence.");
        }

        const papers = Array.isArray(comparison?.papers) ? comparison.papers : [];
        const missing = (args.sourceFiles || []).filter(sourceFile =>
          !papers.some(paper =>
            paper?.sourceFile === sourceFile &&
            Array.isArray(paper.passages) &&
            paper.passages.some(passage => passage?.sourceFile === sourceFile)
          )
        );

        if (!Array.isArray(args.sourceFiles) || args.sourceFiles.length < 2 || missing.length) {
          throw new Error(
            `Comparison did not return indexed passages for every requested NASA paper. Missing evidence: ${missing.join(", ") || "invalid request"}.`
          );
        }
      }

      log(
        `${sub.id}: tool ${spec.name} answered in ${
          Date.now() - toolStarted
        } ms`
      );

      const completed = {
        ...base,
        model_used: modelUsed || "deterministic-tool",
        output: readableToolEvidence(spec.name, result),
        sources: sourceReferencesFromToolPayload(result, domain),
        ...(extractionEvidenceStatus(spec.name, result)
          ? { evidence_status: extractionEvidenceStatus(spec.name, result) }
          : {}),
        ms: Date.now() - started,
      };
      // Keep raw structured evidence for downstream dependent tools, but make
      // it non-enumerable so it can never leak into synthesis/API JSON.
      Object.defineProperty(completed, "_rawToolData", { value: result, enumerable: false });
      return completed;
    } catch (error) {
      log(
        `${sub.id}: tool step failed after ${
          Date.now() - started
        } ms (${error.message})`
      );

      return {
        ...base,
        model_used: null,
        output: "[This step could not be completed.]",
        error: error.message,
        ms: Date.now() - started,
      };
    }
  }

  async function runSubtask(
    sub,
    results,
    question,
    signal,
    domain
  ) {
    const started = Date.now();
    let kb = "";
    let retrievalError = null;

    if (sub.search_query && !sub.tool) { // Tool tasks own retrieval; never perform a redundant pre-search.
      try {
        const retrieved = await retrieve(sub.search_query, { domain });
        if (typeof retrieved === "string") {
          kb = retrieved;
        } else {
          kb = retrieved?.context || "";
        }
        sub._retrievedSources = Array.isArray(retrieved?.sources) ? retrieved.sources : [];

        log(
          `${sub.id}: search finished in ${Date.now() - started} ms`
        );
      } catch (error) {
        retrievalError = error;
        log(
          `${sub.id}: RAG search failed (${error.message})`
        );
      }
    }

    const dependentResults = sub.depends_on
      .map(id => results[id])
      .filter(Boolean);

    const prior = sub.depends_on
      .map(id => results[id])
      .filter(Boolean)
      .map(
        result =>
          `### ${result.id} - ${result.title}\n${result.output}`
      )
      .join("\n\n") || "(none)";

    if (sub.tool) {
      const toolResult = await runToolSubtask(
        sub,
        kb,
        prior,
        dependentResults,
        question,
        signal,
        started,
        domain
      );
      toolResult.sources = mergeSourceReferences(
        toolResult.sources || [],
        sub._retrievedSources || []
      );
      return toolResult;
    }

    if (sub.search_query && (retrievalError || !String(kb || "").trim())) {
      return {
        id: sub.id,
        title: sub.title,
        assigned_model: sub.model,
        model_used: null,
        output: "[This step could not be completed because no research evidence was retrieved.]",
        error: retrievalError
          ? `Required NASA retrieval failed: ${retrievalError.message}`
          : "Required NASA retrieval returned no evidence.",
        sources: [],
        ms: Date.now() - started,
      };
    }

    const prompt =
      `APPROVED SOURCE DOMAIN:\n${domain}\n\n` +
      `CUSTOMER QUESTION:\n${question}\n\n` +
      `YOUR SUBTASK (${sub.id}: ${sub.title}):\n${sub.instruction}\n\n` +
      `KNOWLEDGE BASE EXCERPTS:\n${limitText(kb || "(none retrieved)", MAX_WORKER_CONTEXT_CHARS / 2)}\n\n` +
      `OUTPUTS FROM PRIOR STEPS:\n${limitText(prior, MAX_WORKER_CONTEXT_CHARS / 2)}`;

    try {
      const { text, model } = await callWithFallback(
        sub.model,
        WORKER_SYSTEM,
        prompt,
        signal,
        `step ${sub.id}`
      );

      return {
        id: sub.id,
        title: sub.title,
        assigned_model: sub.model,
        model_used: model,
        output: text,
        sources: sub._retrievedSources || [],
        ms: Date.now() - started,
      };
    } catch (error) {
      return {
        id: sub.id,
        title: sub.title,
        assigned_model: sub.model,
        model_used: null,
        output: "[This step could not be completed.]",
        error: error.message,
        ms: Date.now() - started,
      };
    }
  }

  async function executePlan(plan, question, signal, domain = "NASA") {
    const byId = new Map(
      plan.subtasks.map(task => [task.id, task])
    );

    const results = Object.create(null);

    let pending = plan.subtasks.map(task => task.id);

    while (pending.length) {
      if (signal?.aborted) {
        throw new Error("Operation aborted.");
      }

      const ready = pending.filter(id =>
        byId.get(id).depends_on.every(
          dependency => dependency in results
        )
      );

      // A dependent task must never execute on top of a failed prerequisite.
      const blocked = ready.filter((id) =>
        byId.get(id).depends_on.some((dependency) => results[dependency]?.error)
      );
      for (const id of blocked) {
        const task = byId.get(id);
        results[id] = {
          id,
          title: task.title,
          assigned_model: task.model,
          tool: task.tool,
          output: "[Skipped because a required prerequisite failed.]",
          error: "A required dependency failed; this task was not executed.",
          ms: 0,
        };
      }
      const executable = ready.filter((id) => !blocked.includes(id));

      if (!ready.length) {
        throw new Error("Task dependency cycle or unresolved dependency detected.");
      }

      log(`running: ${executable.join(", ")}${blocked.length ? `; blocked: ${blocked.join(", ")}` : ""}`);

      for (
        let i = 0;
        i < executable.length;
        i += Math.max(1, maxParallel)
      ) {
        const group = executable.slice(
          i,
          i + Math.max(1, maxParallel)
        );

        const completed = await Promise.all(
          group.map(id =>
            runSubtask(
              byId.get(id),
              results,
              question,
              signal,
              domain
            )
          )
        );

        for (const result of completed) {
          results[result.id] = result;
        }
      }

      pending = pending.filter(
        id => !(id in results)
      );
    }

    return plan.subtasks.map(
      task => results[task.id]
    );
  }

    async function synthesize(
    question,
    plan,
    results,
    signal,
    domain = "NASA",
    history = []
  ) {
    const evidence = boundEvidenceResults(results, MAX_SYNTHESIS_CHARS);
    const conversation = compactConversationHistory(history)
      .map((item) => `${item.role}: ${item.content}`).join("\n") || "(none)";

    const prompt =
      `APPROVED SOURCE DOMAIN:\n${domain}\n\n` +
      `RECENT CONVERSATION CONTEXT:\n${conversation}\n\n` +
      `CUSTOMER QUESTION:\n${question}\n\n` +
      `RESEARCH EVIDENCE:\n${evidence}\n\n` +
      "Prepare a response that answers only the exact customer request. " +
      "Preserve exact source PDF filenames and relevant page numbers. " +
      "For paper discovery, list only title, year if present, filename, and relevant page numbers. " +
      "Do not describe page contents or add a summary, coverage table, recommendations, or access instructions unless asked. " +
      "Do not claim a failed tool call succeeded. Never return JSON, a JSON object, raw tool output, or a code block; write a direct readable answer in natural language." +
      (/\b(table|tabular|formula column|parameters required)\b/i.test(question)
        ? " If presenting parameters in a table, include columns: Parameter, Formula, Variable definitions, Required inputs, Units, NASA source (PDF and page). If a formula is not explicitly present in retrieved evidence, write 'Not explicitly found in indexed source'; never invent it."
        : "");

    const writer = forcedSynth || plan.primary_model;

    const { text, model } = await callWithFallback(
      writer,
      SYNTH_SYSTEM,
      prompt,
      signal,
      "synthesis"
    );

    const safeEvidence = results.map((item) => `${item.title}:\n${item.output}`).join("\n\n");
    return { text: naturalLanguageAnswer(text, safeEvidence), model };
  }

async function answer(question, signal, { domain = "NASA", history = [] } = {}) {
    const started = Date.now();

    const plan = await makePlan(question, signal, domain, history);
    const planningMs = Date.now() - started;

    log(
      `plan: primary=${plan.primary_model}; ` +
      plan.subtasks.map(task =>
        `${task.id}[${task.model}]` +
        (task.tool ? ` tool=${task.tool}` : "") +
        (task.depends_on.length
          ? ` depends_on=${task.depends_on.join(",")}`
          : "")
      ).join(", ")
    );

    const stepsStarted = Date.now();

    const results = await executePlan(
      plan,
      question,
      signal,
      domain
    );

    const stepsMs = Date.now() - stepsStarted;

    const failed = results.filter((result) => result.error);
    if (failed.length) {
      throw new Error(
        `Agent plan incomplete; refusing to synthesize from partial results. Failed tasks: ${failed.map((item) => `${item.id}: ${item.error}`).join(" | ")}`
      );
    }

    const synthesisStarted = Date.now();

    const synthesis = await synthesize(
      question,
      plan,
      results,
      signal,
      domain,
      history
    );

    const unverifiedExtractionResults = results.filter((item) =>
      typeof item.evidence_status === "string" && /UNVERIFIED|MIXED/i.test(item.evidence_status)
    );
    let safeReply = synthesis.text;
    if (unverifiedExtractionResults.length && !/unverified|not verified|verification is pending|pending source-page review/i.test(safeReply)) {
      safeReply = "Source-verification notice: one or more extracted items below are machine-generated candidates and have not been confirmed against the original PDF page. They are not established scientific evidence.\n\n" + safeReply;
    }

    const synthesisMs =
      Date.now() - synthesisStarted;

    log(
      `synthesis: ${synthesis.model} answered in ${synthesisMs} ms`
    );

    log(
      `timing: planning ${planningMs} ms, ` +
      `steps ${stepsMs} ms, synthesis ${synthesisMs} ms`
    );

    const sources = results.flatMap((result) => Array.isArray(result.sources) ? result.sources : []);
    const uniqueSources = mergeSourceReferences(sources);
    return {
      reply: safeReply,
      sources: uniqueSources,
      plan,
      results,
      ms: Date.now() - started,
    };
  }

  return {
    shouldOrchestrate,
    makePlan,
    executePlan,
    synthesize,
    answer,
  };
}
