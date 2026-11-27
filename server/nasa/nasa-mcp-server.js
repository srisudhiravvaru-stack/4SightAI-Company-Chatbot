import "dotenv/config";
import { GoogleGenAI } from "@google/genai";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  ListToolsRequestSchema,
  CallToolRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import {
  connectChroma,
  getCosineCollection,
  buildMetadataWhere,
  getCollectionRows,
  getSourcePassages,
  rowsFromQuery,
} from "../chroma-store.js";

const COLLECTION_NAME = process.env.CHROMA_NASA_COLLECTION || process.env.NASA_COLLECTION_NAME || "nasa_research_chunks";
const API_KEY = process.env.GEMINI_API_KEY;
const CHROMA_URL = process.env.CHROMA_URL || "http://127.0.0.1:8000";
const EMBEDDING_MODEL = process.env.NASA_EMBED_MODEL || process.env.EMBED_MODEL || "gemini-embedding-001";
const MIN_SIMILARITY = Number.isFinite(Number(process.env.MIN_SIMILARITY)) ? Number(process.env.MIN_SIMILARITY) : 0.25;
const CANDIDATE_K = Math.max(20, Number(process.env.RAG_CANDIDATE_K) || 20);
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
  const queryTerms = lexicalTerms(query);
  if (!queryTerms.size) return 0;
  const documentTerms = lexicalTerms(document);
  let matches = 0;
  for (const term of queryTerms) if (documentTerms.has(term)) matches += 1;
  return matches / queryTerms.size;
}

if (!API_KEY) throw new Error("Missing GEMINI_API_KEY in server/.env");

const chromaClient = await connectChroma(CHROMA_URL);
const nasaCollection = await getCosineCollection(chromaClient, COLLECTION_NAME);
const ai = new GoogleGenAI({ apiKey: API_KEY });

const server = new Server(
  { name: "nasa-research", version: "2.0.0" },
  { capabilities: { tools: {} } }
);

const tools = [
  {
    name: "search_nasa_papers",
    description:
      "Semantically search NASA rocket combustion instability research in ChromaDB. " +
      "Returns cosine similarity, source filenames, titles, page ranges and relevant passages.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Research question or technical concept." },
        limit: { type: "integer", minimum: 1, maximum: 8 },
      },
      required: ["query"],
    },
  },
  {
    name: "get_nasa_paper_passages",
    description:
      "Retrieve indexed passages from a NASA PDF using its exact filename and optional page range.",
    inputSchema: {
      type: "object",
      properties: {
        sourceFile: { type: "string" },
        pageStart: { type: "integer", minimum: 1 },
        pageEnd: { type: "integer", minimum: 1 },
        limit: { type: "integer", minimum: 1, maximum: 20 },
      },
      required: ["sourceFile"],
    },
  },
  {
    name: "list_nasa_papers",
    description:
      "List NASA papers in ChromaDB with publication years and indexed chunk counts.",
    inputSchema: { type: "object", properties: {} },
  },
];

function getLimit(value, fallback, maximum) {
  if (value === undefined || value === null) return fallback;
  const n = Number(value);
  if (!Number.isInteger(n) || n < 1) throw new Error("limit must be a positive integer.");
  return Math.min(n, maximum);
}

function yearFromSource(sourceFile) {
  const prefix = String(sourceFile || "").slice(0, 4);
  const year = Number(prefix);
  return /^(19|20)\d{2}$/.test(prefix) ? year : null;
}

async function listNasaPapers() {
  const rows = await getCollectionRows(nasaCollection, { includeDocuments: false });
  const grouped = new Map();
  for (const row of rows) {
    const key = String(row.sourceFile || "").toLowerCase();
    if (!key) continue;
    if (!grouped.has(key)) grouped.set(key, {
      sourceFile: row.sourceFile,
      title: row.title || row.sourceFile,
      year: Number.isInteger(row.year) ? row.year : yearFromSource(row.sourceFile),
      category: row.category || null,
      chunks: 0,
      pageSet: new Set(),
    });
    const paper = grouped.get(key);
    paper.chunks += 1;
    if (Number.isInteger(row.pageStart)) paper.pageSet.add(row.pageStart);
  }
  const papers = [...grouped.values()]
    .map(({ pageSet, ...paper }) => ({ ...paper, pageCount: pageSet.size }))
    .sort((a, b) => (a.year || 0) - (b.year || 0) || a.title.localeCompare(b.title));
  return { content: [{ type: "text", text: JSON.stringify(papers, null, 2) }] };
}

async function getNasaPaperPassages(args) {
  if (typeof args.sourceFile !== "string" || !/^\d{11}\.pdf$/i.test(args.sourceFile.trim())) {
    throw new Error("sourceFile must be an exact 11-digit NASA PDF filename.");
  }
  if (args.pageStart !== undefined && (!Number.isInteger(args.pageStart) || args.pageStart < 1)) {
    throw new Error("pageStart must be a positive integer.");
  }
  if (args.pageEnd !== undefined && (!Number.isInteger(args.pageEnd) || args.pageEnd < 1)) {
    throw new Error("pageEnd must be a positive integer.");
  }
  if (args.pageStart !== undefined && args.pageEnd !== undefined && args.pageStart > args.pageEnd) {
    throw new Error("pageStart cannot exceed pageEnd.");
  }

  const limit = getLimit(args.limit, 10, 20);
  const rows = await getSourcePassages(nasaCollection, args.sourceFile.trim(), {
    ...(args.pageStart !== undefined ? { pageStart: args.pageStart } : {}),
    ...(args.pageEnd !== undefined ? { pageEnd: args.pageEnd } : {}),
    limit,
  });

  return {
    content: [{
      type: "text",
      text: rows.length ? JSON.stringify(rows, null, 2) : `No passages found for ${args.sourceFile}.`,
    }],
  };
}

async function searchNasaPapers(args) {
  if (typeof args.query !== "string" || !args.query.trim()) throw new Error("query is required.");
  const query = args.query.trim();
  const limit = getLimit(args.limit, 5, 8);
  const response = await ai.models.embedContent({ model: EMBEDDING_MODEL, contents: query });
  const queryVector = response.embeddings?.[0]?.values;
  if (!Array.isArray(queryVector) || !queryVector.length) throw new Error("Query embedding unavailable.");

  const total = await nasaCollection.count();
  if (!total) throw new Error("No NASA embeddings found in ChromaDB.");
  const queryResult = await nasaCollection.query({
    queryEmbeddings: [queryVector],
    nResults: Math.min(total, Math.max(CANDIDATE_K, limit * 4)),
    include: ["metadatas", "documents", "distances"],
  });
  const results = rowsFromQuery(queryResult)
    .filter((row) => Number.isFinite(row.score) && row.score >= MIN_SIMILARITY)
    .map((row) => {
      const lexical = lexicalCoverage(query, `${row.title || ""} ${row.content || ""}`);
      const phrase = query.length >= 12 && `${row.title || ""} ${row.content || ""}`.toLowerCase().includes(query.toLowerCase()) ? 0.03 : 0;
      return { row, rankScore: row.score * 0.88 + lexical * 0.12 + phrase };
    })
    .sort((a, b) => b.rankScore - a.rankScore || b.row.score - a.row.score)
    .slice(0, limit)
    .map(({ row }) => ({
      sourceFile: row.sourceFile,
      title: row.title,
      pageStart: row.pageStart,
      pageEnd: row.pageEnd,
      year: row.year,
      category: row.category,
      chunkIndex: row.chunkIndex,
      score: Number(row.score.toFixed(4)),
      content: String(row.content || "").slice(0, 1800),
    }));

  if (!results.length) {
    throw new Error(`No passages exceeded the configured cosine-similarity threshold (${MIN_SIMILARITY}).`);
  }

  return {
    content: [{
      type: "text",
      text: JSON.stringify({
        query,
        embeddingModel: EMBEDDING_MODEL,
        dimensions: queryVector.length,
        distanceMetric: "cosine",
        results,
      }, null, 2),
    }],
  };
}

server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools }));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args = {} } = request.params;
  try {
    if (!args || typeof args !== "object" || Array.isArray(args)) {
      throw new Error("Tool arguments must be an object.");
    }
    switch (name) {
      case "list_nasa_papers": return await listNasaPapers();
      case "search_nasa_papers": return await searchNasaPapers(args);
      case "get_nasa_paper_passages": return await getNasaPaperPassages(args);
      default: throw new Error(`Unknown NASA MCP tool: ${name}`);
    }
  } catch (error) {
    console.error(`[NASA MCP] ${name}: ${error.message}`);
    return { isError: true, content: [{ type: "text", text: error.message }] };
  }
});

async function main() {
  console.error(`[NASA MCP] ChromaDB connected: ${CHROMA_URL} / ${COLLECTION_NAME} (${await nasaCollection.count()} passages)`);
  await server.connect(new StdioServerTransport());
  console.error("[NASA MCP] Server started.");
}

main().catch((error) => {
  console.error(`[NASA MCP] Startup failed: ${error.message}`);
  process.exitCode = 1;
});
