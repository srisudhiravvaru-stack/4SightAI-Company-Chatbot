import "dotenv/config";
import { fileURLToPath } from "node:url";
import express from "express";
import cors from "cors";
import { MongoClient } from "mongodb";
import { GoogleGenAI } from "@google/genai";
import { createOrchestrator } from "./orchestrator.js";
import { MODELS, callModel, MODEL_TIMEOUT_MS, unknownDisabled } from "./models.js";
import { createMcpBridge } from "./mcp.js";

const app = express();
app.use(cors());
app.use(express.json());

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------
const SUPPORT_EMAIL = process.env.SUPPORT_EMAIL || "support@4sightai.com";
const MODE = (process.env.ORCHESTRATOR_MODE || "auto").toLowerCase(); // auto | always | off
// Whole agent run (router excluded). If it takes longer, the plain RAG path answers instead.
const ORCH_TIMEOUT_MS = Number(process.env.ORCH_TIMEOUT_MS) || 60_000;
const DEBUG = process.env.ORCH_DEBUG === "true";
const EMBED_MODEL = process.env.EMBED_MODEL || "gemini-embedding-001";

// Models, providers and keys live in models.js (Groq, Gemini, NVIDIA, Hugging Face).
if (!process.env.GEMINI_API_KEY) {
  throw new Error("GEMINI_API_KEY is required (it is used for embeddings).");
}
if (unknownDisabled.length) {
  console.warn(`DISABLED_MODELS has names that do not exist: ${unknownDisabled.join(", ")}`);
}
const keyOr = (k) => (k in MODELS ? k : Object.keys(MODELS)[0]);

// Rejects when a promise takes too long (used for calls that have no timeout option).
function withTimeout(promise, ms, what) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what} timed out after ${ms} ms`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

// ---------------------------------------------------------------------------
// MCP tools (optional). Servers are listed in mcp.config.json; set MCP_ENABLED=false to skip.
// ---------------------------------------------------------------------------
const mcp =
  process.env.MCP_ENABLED === "false"
    ? null
    : await createMcpBridge({
        configPath:
          process.env.MCP_CONFIG || fileURLToPath(new URL("./mcp.config.json", import.meta.url)),
        log: (m) => console.log(`[mcp] ${m}`),
        connectTimeoutMs: Number(process.env.MCP_CONNECT_TIMEOUT_MS) || 30_000,
        callTimeoutMs: Number(process.env.MCP_CALL_TIMEOUT_MS) || 15_000,
      });

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, async () => {
    await mcp?.close().catch(() => {});
    process.exit(0);
  });
}

// ---------------------------------------------------------------------------
// Embeddings + MongoDB retrieval (RAG)
// ---------------------------------------------------------------------------
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const mongoClient = new MongoClient(process.env.MONGO_URI);
await mongoClient.connect();
const collection = mongoClient
  .db(process.env.DB_NAME)
  .collection(process.env.COLLECTION_NAME);
console.log("Connected to Local MongoDB.");

async function embed(text) {
  const r = await withTimeout(
    ai.models.embedContent({ model: EMBED_MODEL, contents: text }),
    MODEL_TIMEOUT_MS,
    "embedding"
  );
  return r.embeddings[0].values; // embeddings is an ARRAY of { values }
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function retrieveDocs(query, k = 3) {
  const queryVector = await embed(query);
  const docs = await collection.find({ embedding: { $type: "array" } }).toArray();
  const scored = docs
    .map((d) => ({
      title: d.title,
      content: d.content,
      score: cosineSimilarity(queryVector, d.embedding),
    }))
    .filter((d) => Number.isFinite(d.score));
  if (docs.length && !scored.length) {
    console.warn(
      "Stored embeddings do not match the current EMBED_MODEL. Re-run ingest.js."
    );
  }
  return scored.sort((a, b) => b.score - a.score).slice(0, k);
}

const formatContext = (docs) => docs.map((d) => `[${d.title}]: ${d.content}`).join("\n\n");

async function listTopics() {
  const docs = await collection.find({}, { projection: { title: 1 } }).toArray();
  return docs.map((d) => d.title).filter(Boolean);
}

// ---------------------------------------------------------------------------
// Fast path: the original single-call RAG answer
// ---------------------------------------------------------------------------
const SIMPLE_MODEL = keyOr(process.env.SIMPLE_MODEL || "groq_strong");

async function simpleAnswer(message) {
  const docs = await retrieveDocs(message, 3);
  const system =
    `You are the official AI assistant for 4SightAI. Answer the user's question using ONLY the ` +
    `company knowledge base context below. If the answer is not in the context, politely say ` +
    `you don't have that information and offer ${SUPPORT_EMAIL}. Reply in plain text, without ` +
    `markdown symbols.\n\nCompany Knowledge Base:\n${formatContext(docs)}`;

  // Preferred model first, then the others (at most three), so one rate-limited or slow
  // model never fails a chat.
  const order = [SIMPLE_MODEL, ...Object.keys(MODELS).filter((k) => k !== SIMPLE_MODEL)].slice(0, 3);
  let lastError;
  for (const key of order) {
    try {
      return await callModel(key, system, message);
    } catch (err) {
      lastError = err;
      console.warn(`[simple] ${key} failed: ${err.message}`);
    }
  }
  throw lastError;
}

// ---------------------------------------------------------------------------
// Agent path: router -> planner -> workers (with retrieval and tools) -> synthesizer
// ---------------------------------------------------------------------------
const orchestrator = createOrchestrator({
  models: Object.fromEntries(
    Object.entries(MODELS).map(([k, m]) => [k, { description: m.description }])
  ),
  callModel,
  retrieve: async (query) => formatContext(await retrieveDocs(query, 3)),
  listTopics,
  tools: mcp,
  plannerModel: keyOr(process.env.ORCH_PLANNER_MODEL || "groq_strong"),
  routerModel: keyOr(process.env.ORCH_ROUTER_MODEL || "groq_fast"),
  // Optional: set ORCH_SYNTH_MODEL=gemini_pro (or groq_strong) to always write the final reply
  // with that model.
  synthModel: process.env.ORCH_SYNTH_MODEL,
  supportEmail: SUPPORT_EMAIL,
  log: (m) => console.log(`[agent] ${m}`),
});

app.post("/api/chat", async (req, res) => {
  const message = typeof req.body?.message === "string" ? req.body.message.trim() : "";
  if (!message) return res.status(400).json({ reply: "Please type a message." });
  if (message.length > 2000) {
    return res.status(400).json({ reply: "That message is too long. Please shorten it." });
  }

  const started = Date.now();
  try {
    let reply;
    let mode = "simple";
    let agent;

    const useAgent =
      MODE === "always" ||
      (MODE === "auto" && (await orchestrator.shouldOrchestrate(message)));

    if (useAgent) {
      try {
        agent = await orchestrator.answer(message, AbortSignal.timeout(ORCH_TIMEOUT_MS));
        reply = agent.reply;
        mode = "agent";
      } catch (err) {
        console.warn(`[agent] failed, falling back to simple RAG: ${err.message}`);
      }
    }
    if (!reply) reply = await simpleAnswer(message);

    const meta = {
      mode,
      ms: Date.now() - started,
      ...(DEBUG && agent
        ? {
            primary_model: agent.plan.primary_model,
            steps: agent.results.map((r) => ({
              id: r.id,
              title: r.title,
              assigned: r.assigned_model,
              used: r.model_used,
              ...(r.tool ? { tool: r.tool } : {}),
              ms: r.ms,
            })),
          }
        : {}),
    };
    console.log(`Chat answered via ${meta.mode} in ${meta.ms} ms`);
    return res.json({ reply, ...(DEBUG ? { meta } : {}) });
  } catch (error) {
    console.error("Chat error:", error.message);
    return res.status(500).json({
      reply: "Sorry, I encountered an error communicating with the 4SightAI assistant.",
    });
  }
});

app.listen(process.env.PORT || 5000, () => {
  console.log(`Backend running on http://localhost:${process.env.PORT || 5000}`);
  console.log(
    `Orchestrator mode: ${MODE}; models: ${Object.entries(MODELS)
      .map(([k, m]) => `${k}=${m.id}`)
      .join(", ")}`
  );
  console.log(
    `Timeouts: ${MODEL_TIMEOUT_MS} ms per model call, ${ORCH_TIMEOUT_MS} ms per agent run` +
      (process.env.ORCH_SYNTH_MODEL ? `; final reply written by ${process.env.ORCH_SYNTH_MODEL}` : "")
  );
  const toolNames = mcp?.list().map((t) => t.name) ?? [];
  console.log(`MCP tools: ${toolNames.length ? toolNames.join(", ") : "none"}`);
});
