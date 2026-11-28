import "dotenv/config";
import express from "express";
import cors from "cors";
import { GoogleGenAI } from "@google/genai";
import { createOrchestrator } from "./orchestrator.js";
import { MODELS, callModel, MODEL_TIMEOUT_MS, unknownDisabled } from "./models.js";
import { createNativeResearchTools } from "./nasa-native/index.js";
import { extractRequestedYears, isInventoryRequest, isPaperDiscoveryRequest as detectPaperDiscovery } from "./research-intent.js";
import { connectChroma, getCosineCollection, buildMetadataWhere, getCollectionRows, getSourcePassages, rowsFromQuery } from "./chroma-store.js";

const app = express();
app.use(cors());
app.use(express.json({ limit: "32kb" }));

const PORT = Number(process.env.PORT) || 5000;
const SUPPORT_EMAIL = process.env.SUPPORT_EMAIL || "support@4sightai.com";
const MODE = (process.env.ORCHESTRATOR_MODE || "auto").toLowerCase();
const ORCH_TIMEOUT_MS = Number(process.env.ORCH_TIMEOUT_MS) || 60_000;
const DEBUG = process.env.ORCH_DEBUG === "true";
const EMBED_MODEL = process.env.EMBED_MODEL || "gemini-embedding-001";
const NASA_COLLECTION_NAME = process.env.CHROMA_NASA_COLLECTION || process.env.NASA_COLLECTION_NAME || "nasa_research_chunks";
const MIN_SIMILARITY = Number.isFinite(Number(process.env.MIN_SIMILARITY)) ? Number(process.env.MIN_SIMILARITY) : 0.25;
const TOP_K = Math.max(1, Number(process.env.RAG_TOP_K) || 4);
const RAG_CANDIDATE_K = Math.max(TOP_K, Number(process.env.RAG_CANDIDATE_K) || 20);

if (!process.env.GEMINI_API_KEY) {
  throw new Error("GEMINI_API_KEY is required for query embeddings.");
}
if (unknownDisabled.length) {
  console.warn(`DISABLED_MODELS has unknown names: ${unknownDisabled.join(", ")}`);
}
if (!Object.keys(MODELS).length) throw new Error("No enabled LLM models are configured.");

const keyOr = (key) => (key in MODELS ? key : Object.keys(MODELS)[0]);

async function callModelWithFallback(preferred, system, prompt, signal) {
  const order = [preferred, ...Object.keys(MODELS).filter((key) => key !== preferred)].slice(0, 3);
  const failures = [];
  for (const key of order) {
    if (signal?.aborted) throw new Error("Operation aborted.");
    try {
      return await callModel(key, system, prompt, signal);
    } catch (error) {
      failures.push(`${key}: ${error.message}`);
      console.warn(`[model-fallback] ${key} failed: ${error.message}`);
    }
  }
  throw new Error(`All conversational router models failed: ${failures.join(" | ")}`);
}

function withTimeout(promise, ms, label) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms} ms`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const chromaClient = await connectChroma(process.env.CHROMA_URL || "http://127.0.0.1:8000");
const nasaCollection = await getCosineCollection(chromaClient, NASA_COLLECTION_NAME);
const nasaCount = await nasaCollection.count();
console.log(`ChromaDB connected: ${process.env.CHROMA_URL || "http://127.0.0.1:8000"}`);
console.log(`NASA cosine collection: ${NASA_COLLECTION_NAME} (${nasaCount} passages)`);

async function embed(text) {
  const result = await withTimeout(
    ai.models.embedContent({ model: EMBED_MODEL, contents: text }),
    MODEL_TIMEOUT_MS,
    "embedding"
  );
  const vector = result?.embeddings?.[0]?.values;
  if (!Array.isArray(vector) || !vector.length) throw new Error("Embedding service returned no vector.");
  return vector;
}

const STOP_WORDS = new Set([
  "the", "and", "for", "with", "from", "that", "this", "what", "when", "where", "which",
  "does", "how", "why", "are", "was", "were", "into", "about", "using", "used", "show",
  "find", "explain", "describe", "give", "tell", "paper", "papers", "research", "study",
]);

function lexicalTerms(value) {
  return new Set(
    String(value || "").toLowerCase().match(/[a-z0-9]{3,}/g)?.filter((term) => !STOP_WORDS.has(term)) || []
  );
}

function lexicalCoverage(query, document) {
  const terms = lexicalTerms(query);
  if (!terms.size) return 0;
  const documentTerms = lexicalTerms(document);
  let matches = 0;
  for (const term of terms) if (documentTerms.has(term)) matches += 1;
  return matches / terms.size;
}

function toSource(doc, domain, score) {
  return {
    domain,
    title: doc.title || doc.name || doc.sourceFile || "Untitled source",
    sourceFile: doc.sourceFile || null,
    pageStart: Number.isInteger(doc.pageStart) ? doc.pageStart : null,
    pageEnd: Number.isInteger(doc.pageEnd) ? doc.pageEnd : null,
    category: doc.category || null,
    score: Number(score.toFixed(4)),
  };
}

/** Semantic nearest-neighbor search is executed by Chroma; Node only reranks its small candidate set. */
async function retrieveDocs(query, limit = TOP_K, filters = {}) {
  const vector = await embed(query);
  const yearFrom = Number.isInteger(filters.yearFrom) ? filters.yearFrom : undefined;
  const yearTo = Number.isInteger(filters.yearTo) ? filters.yearTo : undefined;
  if (yearFrom !== undefined && yearTo !== undefined && yearTo < yearFrom) {
    throw new Error("Publication year range is invalid.");
  }

  const total = await nasaCollection.count();
  if (!total) return [];
  const candidateCount = Math.min(total, Math.max(RAG_CANDIDATE_K, limit * 4));
  const queryResult = await nasaCollection.query({
    queryEmbeddings: [vector],
    nResults: candidateCount,
    ...(buildMetadataWhere(filters) ? { where: buildMetadataWhere(filters) } : {}),
    include: ["metadatas", "documents", "distances"],
  });

  return rowsFromQuery(queryResult)
    .filter((row) => Number.isFinite(row.score) && row.score >= MIN_SIMILARITY)
    .map((row) => {
      const lexical = lexicalCoverage(query, `${row.title || ""} ${row.content || ""}`);
      const phrase = query.trim().length >= 12 && `${row.title || ""} ${row.content || ""}`.toLowerCase().includes(query.trim().toLowerCase()) ? 0.03 : 0;
      return { row, rankScore: row.score * 0.88 + lexical * 0.12 + phrase };
    })
    .sort((a, b) => b.rankScore - a.rankScore || b.row.score - a.row.score)
    .slice(0, limit)
    .map(({ row }) => ({
      ...toSource(row, "NASA", row.score),
      content: row.content || "",
    }));
}

const nativeTools = createNativeResearchTools({
  nasaCollection,
  embed,
  retrieveDocs: (query, _domain, limit, filters = {}) => retrieveDocs(query, limit, filters),
  log: (message) => console.log(`[native-tools] ${message}`),
});

function formatContext(docs) {
  if (!docs.length) return "(No sufficiently relevant passages were found in the selected knowledge source.)";
  return docs.map((doc, index) => {
    const pages = doc.pageStart
      ? ` | pages ${doc.pageStart}${doc.pageEnd && doc.pageEnd !== doc.pageStart ? `-${doc.pageEnd}` : ""}`
      : "";
    const source = doc.sourceFile || doc.title;
    return `[E${index + 1}] [${doc.domain}] ${doc.title} | ${source}${pages}\n${doc.content}`;
  }).join("\n\n");
}

function extractExactNasaSourceFiles(...values) {
  const found = new Set();
  for (const value of values) {
    if (typeof value !== "string") continue;
    for (const match of value.matchAll(/\b\d{11}\.pdf\b/gi)) {
      found.add(match[0].toLowerCase());
    }
  }
  return [...found];
}

function removeNasaSourceFilesFromQuery(query) {
  return String(query || "")
    .replace(/\b\d{11}\.pdf\b/gi, " ")
    .replace(/\s+/g, " ")
    .replace(/\s+([,.!?;:])/g, "$1")
    .trim();
}

function uniqueSources(sources = []) {
  const seen = new Set();
  return sources.filter((source) => {
    const key = `${source.domain}|${source.sourceFile || source.title}|${source.pageStart || ""}|${source.pageEnd || ""}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

async function listTopics() {
  const docs = await getCollectionRows(nasaCollection, { includeDocuments: false, maxRows: 500 });
  return docs.map((doc) => [doc.title || doc.sourceFile, doc.category].filter(Boolean).join(" — ")).filter(Boolean);
}

function sanitizeHistory(history = []) {
  if (!Array.isArray(history)) return [];
  return history.slice(-10).map((item) => ({
    role: item?.role === "assistant" || item?.role === "bot" ? "assistant" : "user",
    content: String(item?.content ?? item?.text ?? "").replace(/\s+/g, " ").trim().slice(0, 700),
  })).filter((item) => item.content);
}

function isGreeting(message) {
  return /^(hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|thx|ok|okay)[!.\s]*$/i.test(message.trim());
}


// Assistant identity/capability questions are product-level conversation,
// not NASA research queries. Route them before the NASA-only scope gate.
function classifyAssistantAboutRequest(message) {
  const text = String(message || "").trim().toLowerCase();
  if (!text) return null;

  const purposePatterns = [
    /\bwhat is (?:your|4sightai'?s) purpose\b/,
    /\bwhat are you (?:for|designed to do)\b/,
    /\bwhy (?:do you exist|were you built|were you created)\b/,
    /\bwhat is your role\b/,
  ];
  const capabilityPatterns = [
    /\bwhat exactly will you do\b/,
    /\bwhat can you do\b/,
    /\bwhat do you (?:help with|actually do|support)\b/,
    /\bhow can you help(?: me)?\b/,
    /\bwhat are your capabilities\b/,
    /\bwhat features do you have\b/,
    /\bwhat tools do you have\b/,
    /\bwho are you\b/,
    /\bwhat is 4sightai\b/,
  ];

  if (purposePatterns.some((pattern) => pattern.test(text))) return "PURPOSE";
  if (capabilityPatterns.some((pattern) => pattern.test(text))) return "CAPABILITIES";
  return null;
}

function answerAssistantAbout(kind) {
  if (kind === "PURPOSE") {
    return {
      reply: "My purpose is to help engineers explore the indexed NASA research collection. I retrieve and explain relevant research, compare NASA papers, extract equations, tables and figures, and support engineering analysis or calculations when the required method and inputs are supported by the indexed documents. I aim to make technical findings easier to investigate while keeping research answers grounded in their source papers.",
      sources: [],
      followUps: [
        "List all available NASA research papers",
        "Compare two NASA combustion-instability papers",
        "What engineering calculations can you support?",
      ],
    };
  }

  return {
    reply: "I'm 4SightAI, a NASA research assistant. I can search the indexed NASA papers, retrieve paper metadata and passages, find related studies, compare papers, download available PDFs, and extract equations, tables and figures. I also provide paper-grounded analysis of pressure oscillations, acoustic modes and stability parameters, and can build research timelines. For technical answers and calculations, I use the indexed NASA evidence, state relevant assumptions, and cite the supporting PDF and page when that information is available. I don't treat unsupported results as established facts.",
    sources: [],
    followUps: [
      "Show all 12 NASA research tools",
      "List all available NASA research papers",
      "Explain a NASA paper about combustion instability",
    ],
  };
}


function isLibraryInventoryRequest(message) {
  return isInventoryRequest(message);
}

function isPaperDiscoveryRequest(message) {
  return detectPaperDiscovery(message);
}

function hasContextualReference(message, history = []) {
  const text = String(message || "").trim();
  const hasPriorAssistant = Array.isArray(history) && history.some(item => item?.role === "assistant" || item?.role === "bot");
  if (!hasPriorAssistant) return false;
  return /\b(?:first|second|third|fourth|fifth|sixth|seventh|last|previous)\s+(?:one|paper|study|document|equation|table|figure|result|reference)\b|\b(?:that|this|it|them|those|their)\b/i.test(text) ||
    /^(?:and\s+)?(?:explain|compare|tell me about|show me|expand on|what about)\b/i.test(text);
}

function ordinalIndex(message) {
  const m = String(message || "").toLowerCase().match(/\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|last)\s+(?:one|paper|study|document|report)\b/);
  if (!m) return null;
  const map = { first: 0, '1st': 0, second: 1, '2nd': 1, third: 2, '3rd': 2, fourth: 3, '4th': 3, fifth: 4, '5th': 4, sixth: 5, '6th': 5, seventh: 6, '7th': 6 };
  return m[1] === 'last' ? -1 : map[m[1]];
}


function fallbackInterpret(message, history) {
  const recent = Array.isArray(history) ? history.slice(-6) : [];
  const lastUser = [...recent].reverse().find((item) => item.role === "user")?.content || "";
  const priorContext = recent.map((item) => `${item.role}: ${item.content}`).join("\n");
  const followUp = /^(and|also|what about|how about|explain|tell me|show me|calculate|compare|why|how|the first|the second|that|it|those|them|please include|include|add|where is|make it|put it|convert it)\b/i.test(message) ||
    /\b(formula column|include the formula|add a column|same table|table you (?:gave|provided))\b/i.test(message);
  const standaloneQuestion = followUp && lastUser
    ? `Recent NASA research conversation:\n${priorContext}\nLatest follow-up: ${message}`
    : message;
  const inventory = isLibraryInventoryRequest(message);
  const discovery = inventory || isPaperDiscoveryRequest(message);
  const greeting = isGreeting(message);
  const nasaPattern = /\b(nasa|rocket|propellant|combustion|instability|acoustic|injector|chug|nozzle|chamber|stability|oscillation|droplet|vaporization|eigenvalue|modal|pressure wave|liquid engine|liquid rocket|paper|research|report|study|document|equation|formula|parameter)\b/i;
  const contextualNASA = followUp && nasaPattern.test(priorContext);
  const likelyNASA = nasaPattern.test(standaloneQuestion) || contextualNASA;
  return {
    domain: likelyNASA || greeting ? "NASA" : "OUT_OF_SCOPE",
    intent: greeting ? "GREETING" : inventory ? "PAPER_LIST" : discovery ? "PAPER_SEARCH" : "QUESTION",
    standaloneQuestion,
    needsClarification: false,
    clarificationQuestion: "",
    followUps: [],
  };
}
async function interpretMessage(message, history = []) {
  const cleanHistory = sanitizeHistory(history);
  const system = [
    "You are the sole intent router for 4SightAI, a NASA technical research assistant.",
    "Decide the user's intent from meaning and conversation context, not keyword matching.",
    "Use history to resolve references such as 'the first paper', 'the second one', 'it', 'that study', 'compare them', and follow-up requests.",
    "Rewrite the latest user message as a standalone task while preserving its exact intent and all referenced entities.",
    "Supported intents: GREETING, ASSISTANT_ABOUT, PAPER_LIST, PAPER_SEARCH, QUESTION, OUT_OF_SCOPE.",
    "ASSISTANT_ABOUT covers questions about 4SightAI's identity, purpose, features, and capabilities. Set assistantAbout to PURPOSE or CAPABILITIES.",
    "PAPER_LIST means list the indexed NASA paper inventory. PAPER_SEARCH means discover papers matching a research topic or filters.",
    "QUESTION includes explaining, comparing, extracting, calculating, and follow-up work on NASA research.",
    "OUT_OF_SCOPE is for requests unrelated to the indexed NASA research assistant.",
    "Treat greetings and thanks as GREETING. Do not classify a follow-up as a new paper search just because earlier history contains a search request.",
    "If context does not identify which paper or item the user means, ask one concise clarification question.",
    "Return ONLY JSON with keys: domain (NASA, CONVERSATIONAL, or OUT_OF_SCOPE), intent, assistantAbout (PURPOSE or CAPABILITIES or null), standaloneQuestion, entities (years array, sourceFiles array, paperTitles array, paperReferences array, pageStart integer or null, pageEnd integer or null), needsClarification, clarificationQuestion, followUps (up to 3 strings).",
    "Do not invent filenames, titles, years, page numbers, or references. Empty entity arrays are allowed."
  ].join(" ");
  const prompt = `RECENT CONVERSATION:\n${cleanHistory.map((m) => `${m.role}: ${m.content}`).join("\n") || "(no previous messages)"}\n\nLATEST USER MESSAGE:\n${message}`;
  const fallback = {
    domain: "NASA",
    intent: "QUESTION",
    assistantAbout: null,
    standaloneQuestion: message,
    entities: { years: [], sourceFiles: [], paperTitles: [], paperReferences: [], pageStart: null, pageEnd: null },
    needsClarification: false,
    clarificationQuestion: "",
    followUps: [],
  };
  try {
    const model = keyOr(process.env.ORCH_ROUTER_MODEL || process.env.SIMPLE_MODEL || "groq_fast");
    const raw = await callModelWithFallback(model, system, prompt);
    const match = raw.match(/\{[\s\S]*\}/);
    if (!match) throw new Error("Router returned invalid JSON");
    const parsed = JSON.parse(match[0]);
    const allowed = new Set(["GREETING", "ASSISTANT_ABOUT", "PAPER_LIST", "PAPER_SEARCH", "QUESTION", "OUT_OF_SCOPE"]);
    if (!allowed.has(parsed.intent)) throw new Error("Router returned an unsupported intent");
    const entities = parsed.entities && typeof parsed.entities === "object" ? parsed.entities : {};
    const years = Array.isArray(entities.years)
      ? entities.years.map(Number).filter((year) => Number.isInteger(year) && year >= 1900 && year <= 2100).slice(0, 10)
      : [];
    const sourceFiles = Array.isArray(entities.sourceFiles)
      ? entities.sourceFiles.filter((value) => typeof value === "string" && /^\d{11}(?:\s*\(\d+\))?\.pdf$/i.test(value.trim())).map((value) => value.trim()).slice(0, 10)
      : [];
    const boundedPage = (value) => Number.isInteger(value) && value >= 1 && value <= 10000 ? value : null;
    const domain = parsed.intent === "GREETING" || parsed.intent === "ASSISTANT_ABOUT"
      ? "CONVERSATIONAL"
      : parsed.intent === "OUT_OF_SCOPE" ? "OUT_OF_SCOPE" : "NASA";
    return {
      domain,
      intent: parsed.intent,
      assistantAbout: ["PURPOSE", "CAPABILITIES"].includes(parsed.assistantAbout) ? parsed.assistantAbout : "CAPABILITIES",
      standaloneQuestion: typeof parsed.standaloneQuestion === "string" && parsed.standaloneQuestion.trim()
        ? parsed.standaloneQuestion.trim().slice(0, 2000) : message,
      entities: {
        years,
        sourceFiles,
        paperTitles: Array.isArray(entities.paperTitles) ? entities.paperTitles.filter((x) => typeof x === "string").slice(0, 10) : [],
        paperReferences: Array.isArray(entities.paperReferences) ? entities.paperReferences.filter((x) => typeof x === "string").slice(0, 10) : [],
        pageStart: boundedPage(entities.pageStart),
        pageEnd: boundedPage(entities.pageEnd),
      },
      needsClarification: parsed.needsClarification === true,
      clarificationQuestion: typeof parsed.clarificationQuestion === "string" ? parsed.clarificationQuestion.trim().slice(0, 500) : "",
      followUps: Array.isArray(parsed.followUps) ? parsed.followUps.filter((x) => typeof x === "string").slice(0, 3) : [],
    };
  } catch (error) {
    console.warn(`[router] LLM intent decision failed; conservative NASA-question fallback: ${error.message}`);
    return fallback;
  }
}
const SIMPLE_MODEL = keyOr(process.env.SIMPLE_MODEL || "groq_fast");

function compactPageList(rows) {
  const pages = new Set();
  for (const row of rows) {
    const start = Number(row.pageStart);
    const end = Number(row.pageEnd);
    if (Number.isInteger(start) && start > 0) pages.add(start);
    if (Number.isInteger(end) && end > 0) pages.add(end);
  }
  return [...pages].sort((a, b) => a - b).join(", ");
}

async function listAllNasaPapers(message = "") {
  const raw = await nativeTools.call("buildResearchTimeline", {});
  const inventory = JSON.parse(raw);
  if (!Array.isArray(inventory) || !inventory.length) {
    return { reply: "I don't currently see any papers indexed in the NASA research collection.", sources: [] };
  }
  const requestedYears = extractRequestedYears(message);
  const papers = requestedYears.length ? inventory.filter((paper) => requestedYears.includes(Number(paper.year) || Number(String(paper.sourceFile || "").slice(0, 4)))) : inventory;
  const missingYears = requestedYears.filter((year) => !papers.some((paper) => (Number(paper.year) || Number(String(paper.sourceFile || "").slice(0, 4))) === year));
  if (missingYears.length) {
    return { reply: `No indexed NASA paper was found for the requested publication year(s): ${missingYears.join(", ")}. I did not substitute a paper from another year.`, sources: [] };
  }
  if (!papers.length) return { reply: "I don't currently see any papers indexed in the NASA research collection.", sources: [] };
  const scope = requestedYears.length ? ` for ${requestedYears.join(", ")}` : "";
  const lines = [`I currently have **${papers.length} NASA research papers** indexed${scope}:`, ""];
  const sources = [];
  papers.forEach((paper, index) => {
    const year = paper.year ? ` (${paper.year})` : "";
    lines.push(`${index + 1}. **${paper.title || paper.sourceFile}**${year}`);
    lines.push(`   - PDF: \`${paper.sourceFile}\``);
    if (paper.category) lines.push(`   - Topic: ${paper.category}`);
    if (paper.pageCount) lines.push(`   - Indexed pages: ${paper.pageCount}`);
    lines.push("");
    sources.push({ domain: "NASA", title: paper.title || paper.sourceFile, sourceFile: paper.sourceFile, category: paper.category || null });
  });
  lines.push("You can ask me to explain a paper, find its equations, compare two papers, or explore a research topic.");
  return { reply: lines.join("\n").trim(), sources, followUps: ["Explain the first paper", "Find papers about combustion instability", "What equations can be extracted?"] };
}

async function answerOrdinalPaper(message, history) {
  const index = ordinalIndex(message);
  if (index === null) return null;
  const historyText = (Array.isArray(history) ? history : []).map(item => String(item?.content || "")).join("\n");
  // Only resolve list positions when the conversation actually contains the indexed inventory.
  if (!/\b\d+\s+NASA research papers\b|NASA research papers indexed/i.test(historyText)) return null;
  const raw = await nativeTools.call("buildResearchTimeline", {});
  const papers = JSON.parse(raw);
  const resolved = index === -1 ? papers[papers.length - 1] : papers[index];
  if (!resolved?.sourceFile || !/^\d{11}\.pdf$/i.test(resolved.sourceFile)) {
    return { reply: `I couldn't resolve that position in the current NASA paper inventory. Please ask me to list the papers again.`, sources: [] };
  }
  const docs = await getSourcePassages(nasaCollection, resolved.sourceFile, { limit: Math.max(TOP_K, 6) });
  if (!docs.length) return { reply: `I found ${resolved.title || resolved.sourceFile} in the inventory, but no indexed passages are available for it.`, sources: [{ domain: "NASA", title: resolved.title || resolved.sourceFile, sourceFile: resolved.sourceFile }] };
  const evidence = docs.map((doc) => ({ ...toSource(doc, "NASA", 1), content: doc.content || "" }));
  const answer = await simpleAnswer(`Explain the NASA paper ${resolved.title || resolved.sourceFile}. Use only passages from ${resolved.sourceFile}.`, evidence);
  return { ...answer, sources: uniqueSources([...(answer.sources || []), { domain: "NASA", title: resolved.title || resolved.sourceFile, sourceFile: resolved.sourceFile }]) };
}

async function findNasaPapers(message) {
  const years = extractRequestedYears(message);
  const searchArgs = { query: message, limit: 12 };
  // Publication years are exact numeric metadata filters inside Chroma.
  // Multiple years are handled separately so one year cannot crowd out another.
  const rawResults = years.length > 1
    ? await Promise.all(years.map(async (year) => ({ year, raw: await nativeTools.call("searchNasaByFilters", { ...searchArgs, yearFrom: year, yearTo: year }) })))
    : [{ year: years[0] || null, raw: await nativeTools.call("searchNasaByFilters", { ...searchArgs, ...(years.length === 1 ? { yearFrom: years[0], yearTo: years[0] } : {}) }) }];
  const parsedByYear = rawResults.map((entry) => {
    try { return { year: entry.year, rows: JSON.parse(entry.raw) }; }
    catch { throw new Error(`NASA paper search returned invalid structured data for ${entry.year || "the requested query"}.`); }
  });
  const missingYears = years.filter((year) => !parsedByYear.some((entry) => entry.year === year && Array.isArray(entry.rows) && entry.rows.length));
  const raw = JSON.stringify(parsedByYear.flatMap((entry) => Array.isArray(entry.rows) ? entry.rows : []));
  let matches;
  try {
    matches = JSON.parse(raw);
  } catch {
    throw new Error("NASA paper search returned invalid structured data.");
  }

  const rows = Array.isArray(matches) ? matches : (Array.isArray(matches?.results) ? matches.results : []);
  const grouped = new Map();
  for (const row of rows) {
    const file = row.sourceFile || row.filename;
    if (!file) continue;
    if (!grouped.has(file)) grouped.set(file, []);
    grouped.get(file).push(row);
  }

  if (!grouped.size) {
    return {
      reply: years.length
        ? `I couldn't find indexed NASA papers for the exact requested year${years.length > 1 ? "s" : ""}: ${years.join(", ")}. I did not substitute papers from other years.`
        : "I couldn't find matching papers in the indexed NASA research collection.",
      sources: [],
    };
  }
  if (missingYears.length) {
    const foundFiles = [...grouped.keys()].join(", ");
    return { reply: `I found no indexed source for ${missingYears.join(", ")}. To avoid an incomplete year-filtered result, I have not presented a partial list. Found source files for other requested years: ${foundFiles}.`, sources: [] };
  }

  const entries = [...grouped.entries()].slice(0, 8);
  const lines = [`Found ${entries.length} matching NASA paper${entries.length === 1 ? "" : "s"}:`, ""];
  const sources = [];

  entries.forEach(([sourceFile, chunks], index) => {
    const title = chunks.find((row) => row.title)?.title || sourceFile;
    const pages = compactPageList(chunks);
    const yearMatch = sourceFile.match(/^(\d{4})/);
    const year = yearMatch ? ` (${yearMatch[1]})` : "";
    lines.push(`${index + 1}. **${title}**${year}`);
    lines.push(`   - File: \`${sourceFile}\``);
    if (pages) lines.push(`   - Relevant pages: ${pages}`);
    lines.push("");

    sources.push({
      domain: "NASA",
      title,
      sourceFile,
      pageStart: pages ? Number(pages.split(",")[0]) : null,
      pageEnd: pages ? Number(pages.split(",").at(-1)) : null,
    });
  });

  return { reply: lines.join("\n").trim(), sources };
}

async function simpleAnswer(message, suppliedDocs = null, retrievalOptions = {}) {
  const retrievalQuery = retrievalOptions.query || message;
  const retrievalFilters = retrievalOptions.filters || {};
  const docs = Array.isArray(suppliedDocs)
    ? suppliedDocs
    : await retrieveDocs(retrievalQuery, TOP_K, retrievalFilters);

  if (retrievalFilters.sourceFile) {
    const expectedSource = String(retrievalFilters.sourceFile).toLowerCase();
    const mismatches = docs.filter(
      (doc) => String(doc.sourceFile || "").toLowerCase() !== expectedSource
    );
    if (mismatches.length) {
      throw new Error(
        `ChromaDB returned cross-paper evidence for exact source ${retrievalFilters.sourceFile}; refusing to synthesize.`
      );
    }
    console.log(
      `[rag] Chroma exact-source retrieval: ${retrievalFilters.sourceFile}; passages=${docs.length}`
    );
  } else {
    console.log(`[rag] Chroma semantic retrieval: passages=${docs.length}`);
  }

  if (!docs.length) {
    return {
      reply: "I couldn't find sufficiently relevant information in the NASA research corpus to answer that reliably. Please try a more specific NASA research question.",
      sources: [],
    };
  }

  const system = [
  "You are 4SightAI, a source-restricted knowledge assistant.",
  "The only permitted source domain for this answer is NASA.",
  "Answer strictly and exclusively using the supplied evidence.",
  "Never use outside knowledge, assumptions, or unsupported information.",
  "If the evidence is insufficient, clearly state that the information is unavailable.",
  "Cite factual claims using the exact evidence IDs such as [E1] and [E2].",
  "For NASA evidence, preserve the exact PDF filename and page number in citations.",

  "RESPONSE LENGTH AND DETAIL RULES:",
  "For simple definition questions such as 'What is X?', 'Define X', or 'What does X mean?':",
  "Give only the definition in one short paragraph.",
  "Use a maximum of 50 words.",
  "Do not include headings, bullet points, tables, examples, causes, effects, advantages, disadvantages, or additional explanations.",
  "Include a concise evidence citation.",
  "Do not explain information that the user did not ask for.",

  "For questions explicitly requesting detailed explanations, comparisons, analysis, examples, or research findings, provide the necessary level of detail.",
  "When the user requests a parameter table or formula column, use columns: Parameter, Formula, Variable definitions, Required inputs, Units, NASA source (exact PDF and page). Every formula must be supported by supplied evidence. If the formula is not present in the evidence, write 'Not explicitly found in indexed source'. Never invent a formula.",
  "Keep every answer relevant to the exact question.",
  "Never expand a simple question into a detailed technical report."
].join(" ");
  const prompt = `USER QUESTION:\n${message}\n\nAPPROVED NASA EVIDENCE:\n${formatContext(docs)}`;
  const order = [SIMPLE_MODEL, ...Object.keys(MODELS).filter((key) => key !== SIMPLE_MODEL)].slice(0, 3);
  let lastError;
  for (const key of order) {
    try {
      const reply = await callModel(key, system, prompt);
      return { reply, sources: docs.map(({ content, ...source }) => source) };
    } catch (error) {
      lastError = error;
      console.warn(`[simple] ${key} failed: ${error.message}`);
    }
  }
  throw lastError;
}

const orchestrator = createOrchestrator({
  models: Object.fromEntries(Object.entries(MODELS).map(([key, model]) => [key, { description: model.description }])),
  callModel,
  retrieve: async (query, options = {}) => {
    if (options.domain !== "NASA") return { context: "", sources: [] };

    const years = extractRequestedYears(query);
    const referencedFiles = extractExactNasaSourceFiles(query);
    if (referencedFiles.length > 1) {
      throw new Error(
        `A single Chroma retrieval cannot mix multiple explicit NASA PDFs: ${referencedFiles.join(", ")}.`
      );
    }

    const filters = years.length === 1 ? { yearFrom: years[0], yearTo: years[0] } : {};
    if (referencedFiles.length === 1) filters.sourceFile = referencedFiles[0];

    const semanticQuery = referencedFiles.length === 1
      ? (removeNasaSourceFilesFromQuery(query) || "NASA research passages")
      : query;
    const docs = await retrieveDocs(semanticQuery, TOP_K, filters);

    if (filters.sourceFile) {
      const mismatches = docs.filter(
        (doc) => String(doc.sourceFile || "").toLowerCase() !== filters.sourceFile
      );
      if (mismatches.length) {
        throw new Error(`ChromaDB returned evidence outside exact source ${filters.sourceFile}.`);
      }
      console.log(`[rag] Chroma exact-source orchestrator retrieval: ${filters.sourceFile}; passages=${docs.length}`);
    }

    return {
      context: formatContext(docs),
      sources: docs.map(({ content, ...source }) => source),
    };
  },
  listTopics,
  tools: nativeTools,
  plannerModel: keyOr(process.env.ORCH_PLANNER_MODEL || "groq_strong"),
  routerModel: keyOr(process.env.ORCH_ROUTER_MODEL || "groq_fast"),
  synthModel: process.env.ORCH_SYNTH_MODEL,
  supportEmail: SUPPORT_EMAIL,
  log: (message) => console.log(`[agent] ${message}`),
});

app.get("/api/health", (_req, res) => {
  res.json({ ok: true, service: "4SightAI", vectorStore: "ChromaDB", collection: NASA_COLLECTION_NAME, passages: nasaCount, models: Object.keys(MODELS) });
});

app.post("/api/chat", async (req, res) => {
  const message = typeof req.body?.message === "string" ? req.body.message.trim() : "";
  const history = sanitizeHistory(req.body?.history);
  if (!message) return res.status(400).json({ reply: "Please type a message." });
  if (message.length > 2000) return res.status(400).json({ reply: "That message is too long. Please shorten it." });

  const started = Date.now();
  try {
    const routed = await interpretMessage(message, history);

    if (routed.intent === "ASSISTANT_ABOUT") {
      const result = answerAssistantAbout(routed.assistantAbout);
      const meta = { domain: "CONVERSATIONAL", mode: "direct-assistant-about", ms: Date.now() - started };
      console.log(`Chat answered: CONVERSATIONAL/assistant-about in ${meta.ms} ms`);
      return res.json({ ...result, ...(DEBUG ? { meta } : {}) });
    }

    if (routed.intent === "GREETING") {
      return res.json({
        reply: /thank|thx/i.test(message)
          ? "You're welcome! What NASA research topic would you like to explore next?"
          : "Hello! I can help you discover the NASA papers, explain their findings, compare research methods, extract equations, and perform calculations supported by the indexed studies. What would you like to investigate?",
        sources: [],
        followUps: ["List all available NASA papers", "Find papers about combustion instability", "Show paper-supported engineering calculations"],
      });
    }

    if (routed.domain === "OUT_OF_SCOPE") {
      return res.json({
        reply: "I can help with questions grounded in the indexed NASA research collection. If you meant a NASA paper or a related propulsion topic, try rephrasing it and I'll look for the relevant research.",
        sources: [],
        followUps: ["List the available NASA papers", "Find research about combustion instability"],
        ...(DEBUG ? { meta: { domain: routed.domain, mode: "scope-gate", ms: Date.now() - started } } : {}),
      });
    }

    if (routed.needsClarification && routed.clarificationQuestion) {
      return res.json({ reply: routed.clarificationQuestion, sources: [], followUps: routed.followUps });
    }

    if (routed.intent === "PAPER_LIST") {
      const result = await listAllNasaPapers(message);
      const meta = { domain: "NASA", mode: "direct-paper-inventory", ms: Date.now() - started };
      console.log(`Chat answered: NASA/paper-inventory in ${meta.ms} ms`);
      return res.json({ ...result, followUps: routed.followUps.length ? routed.followUps : result.followUps, ...(DEBUG ? { meta } : {}) });
    }

    const question = routed.standaloneQuestion || message;
    const ordinalAnswer = await answerOrdinalPaper(message, history);
    if (ordinalAnswer) {
      const meta = { domain: "NASA", mode: "direct-paper-reference", ms: Date.now() - started };
      console.log(`Chat answered: NASA/direct-paper-reference in ${meta.ms} ms`);
      return res.json({ ...ordinalAnswer, followUps: ["Find its equations", "Summarize its methodology", "Compare it with another indexed paper"], ...(DEBUG ? { meta } : {}) });
    }
    if (routed.intent === "PAPER_SEARCH") {
      const result = await findNasaPapers(message);
      const meta = { domain: "NASA", mode: "direct-paper-discovery", ms: Date.now() - started };
      console.log(`Chat answered: NASA/direct-paper-discovery in ${meta.ms} ms`);
      return res.json({ ...result, followUps: routed.followUps, ...(DEBUG ? { meta } : {}) });
    }

    let result;
    let mode = "simple";
    const useAgent = MODE === "always" ||
      (MODE === "auto" && await orchestrator.shouldOrchestrate(question, undefined, history));
    if (useAgent) {
      try {
        const agent = await orchestrator.answer(question, AbortSignal.timeout(ORCH_TIMEOUT_MS), {
          domain: "NASA",
          history,
        });
        result = { reply: agent.reply, sources: agent.sources || [] };
        mode = "agent";
      } catch (error) {
        console.warn(`[agent] failed; using scoped RAG fallback: ${error.message}`);
      }
    }
    if (!result) {
      const intentFiles = Array.isArray(routed.entities?.sourceFiles)
        ? routed.entities.sourceFiles.filter(
            (value) => typeof value === "string" && /^\d{11}\.pdf$/i.test(value.trim())
          )
        : [];
      const explicitFiles = extractExactNasaSourceFiles(message, question);
      const requestedFiles = [...new Set([...explicitFiles, ...intentFiles].map((file) => file.toLowerCase()))];

      if (requestedFiles.length > 1) {
        return res.status(400).json({
          reply: `This request names multiple PDFs (${requestedFiles.join(", ")}). Please ask for one paper at a time, or request an explicit comparison.`,
          sources: [],
          followUps: [],
        });
      }

      const retrievalFilters = requestedFiles.length === 1
        ? { sourceFile: requestedFiles[0] }
        : {};
      const retrievalQuery = requestedFiles.length === 1
        ? (removeNasaSourceFilesFromQuery(question) || "NASA research passages")
        : question;

      result = await simpleAnswer(question, null, {
        query: retrievalQuery,
        filters: retrievalFilters,
      });
    }

    const meta = { domain: "NASA", mode, ms: Date.now() - started };
    console.log(`Chat answered: NASA/${mode} in ${meta.ms} ms`);
    return res.json({
      ...result,
      followUps: routed.followUps.length ? routed.followUps : ["Which NASA paper supports this?", "Show the relevant equations", "Can you explain the calculation assumptions?"],
      ...(DEBUG ? { meta } : {}),
    });
  } catch (error) {
    console.error("Chat error:", error);
    return res.status(500).json({ reply: "Sorry, 4SightAI encountered an error while processing your request. Please try again.", sources: [] });
  }
});

app.listen(PORT, () => {
  console.log(`4SightAI backend running at http://localhost:${PORT}`);
  console.log(`Orchestrator mode: ${MODE}; models: ${Object.keys(MODELS).join(", ")}`);
  console.log(`Native research tools: ${nativeTools.list().map((tool) => tool.name).join(", ")}`);
});
