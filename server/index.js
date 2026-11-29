import "dotenv/config";
import express from "express";
import cors from "cors";
import { GoogleGenAI } from "@google/genai";
import { createOrchestrator } from "./orchestrator.js";
import { MODELS, callModel, MODEL_TIMEOUT_MS, unknownDisabled } from "./models.js";
import { createNativeResearchTools } from "./nasa-native/index.js";
import { registerAssetRoutes, publicBaseUrl } from "./assets/asset-routes.js"; // 4SIGHT-ASSET-INTEGRATION
import { connectChroma, getCosineCollection, buildMetadataWhere, getCollectionRows, getSourcePassages, rowsFromQuery } from "./chroma-store.js";

const app = express();
app.use(cors());
app.use(express.json({ limit: "32kb" }));

const PORT = Number(process.env.PORT) || 5000;
const SUPPORT_EMAIL = process.env.SUPPORT_EMAIL || "support@4sightai.com";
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

const orchestrator = createOrchestrator({
  models: Object.fromEntries(Object.entries(MODELS).map(([key, model]) => [key, { description: model.description }])),
  callModel,
  retrieve: async (query, options = {}) => {
    if (options.domain !== "NASA") return { context: "", sources: [] };

    const referencedFiles = extractExactNasaSourceFiles(query);
    if (referencedFiles.length > 1) {
      throw new Error(`A single Chroma retrieval cannot mix multiple explicit NASA PDFs: ${referencedFiles.join(", ")}.`);
    }

    const filters = {};
    const suppliedFilters = options.filters && typeof options.filters === "object" ? options.filters : {};
    if (Number.isInteger(suppliedFilters.yearFrom)) filters.yearFrom = suppliedFilters.yearFrom;
    if (Number.isInteger(suppliedFilters.yearTo)) filters.yearTo = suppliedFilters.yearTo;
    if (typeof suppliedFilters.category === "string" && suppliedFilters.category.trim()) filters.category = suppliedFilters.category.trim();
    if (typeof suppliedFilters.sourceFile === "string" && /^\d{11}\.pdf$/i.test(suppliedFilters.sourceFile.trim())) {
      filters.sourceFile = suppliedFilters.sourceFile.trim().toLowerCase();
    }
    if (referencedFiles.length === 1) filters.sourceFile = referencedFiles[0];

    const semanticQuery = filters.sourceFile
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
  synthModel: process.env.ORCH_SYNTH_MODEL,
  supportEmail: SUPPORT_EMAIL,
  log: (message) => console.log(`[agent] ${message}`),
});

// 4SIGHT-ASSET-INTEGRATION: de-duplicated asset JSON and original-PDF image proxy.
registerAssetRoutes(app, { catalog: nativeTools.assetCatalog, log: (message) => console.log(`[assets] ${message}`) });

app.get("/api/health", (_req, res) => {
  res.json({ ok: true, service: "4SightAI", vectorStore: "ChromaDB", collection: NASA_COLLECTION_NAME, passages: nasaCount, models: Object.keys(MODELS) });
});

app.post("/api/chat", async (req, res) => {
  const message = typeof req.body?.message === "string" ? req.body.message.trim() : "";
  const history = sanitizeHistory(req.body?.history);
  if (!message) return res.status(400).json({ reply: "Please type a message.", sources: [] });
  if (message.length > 2000) return res.status(400).json({ reply: "That message is too long. Please shorten it.", sources: [] });

  const started = Date.now();
  try {
    const agent = await orchestrator.answer(
      message,
      AbortSignal.timeout(ORCH_TIMEOUT_MS),
      { domain: "NASA", history, assetBaseUrl: publicBaseUrl(req) }
    );
    const meta = { domain: "NASA", execution: "unified-llm-plan", ms: Date.now() - started };
    console.log(`Chat answered: NASA/unified in ${meta.ms} ms`);
    return res.json({
      reply: agent.reply,
      sources: agent.sources || [],
      assets: agent.assets || [],
      followUps: agent.followUps || [],
      ...(DEBUG ? { meta } : {}),
    });
  } catch (error) {
    console.error("Chat error:", error);
    return res.status(500).json({
      reply: "Sorry, 4SightAI could not complete the research workflow. Please try again.",
      sources: [],
    });
  }
});

app.listen(PORT, () => {
  console.log(`4SightAI backend running at http://localhost:${PORT}`);
  console.log(`Unified LLM research workflow; models: ${Object.keys(MODELS).join(", ")}`);
  console.log(`Native research tools: ${nativeTools.list().map((tool) => tool.name).join(", ")}`);
});
