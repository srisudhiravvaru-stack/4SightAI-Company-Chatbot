import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { connectChroma, getCosineCollection, getCollectionRows } from "./chroma-store.js";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const EMBED_MODEL = process.env.EMBED_MODEL || "gemini-embedding-001";
const BATCH_SIZE = 10;

// The company data lives in knowledge.json (next to this file). Edit that file to
// change what the chatbot knows, then run `node ingest.js` again.
const KNOWLEDGE_FILE = process.env.KNOWLEDGE_FILE || new URL("./knowledge.json", import.meta.url);

async function loadDocs() {
  const text = await readFile(KNOWLEDGE_FILE, "utf8");
  const raw = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text; // drop a UTF-8 BOM if present
  const docs = JSON.parse(raw);
  if (!Array.isArray(docs) || docs.length === 0) {
    throw new Error("knowledge.json must contain a non-empty array of documents");
  }
  docs.forEach((d, i) => {
    if (!d?.title || !d?.content) {
      throw new Error(`Document #${i + 1} needs both a "title" and a "content" field`);
    }
  });
  return docs;
}

// Retries rate-limit and network errors with a growing delay.
async function withRetry(fn, tries = 4) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await fn();
    } catch (err) {
      if (attempt >= tries) throw err;
      const waitMs = 2000 * attempt;
      console.warn(`Embedding call failed (${err.message}); retrying in ${waitMs / 1000}s...`);
      await new Promise((r) => setTimeout(r, waitMs));
    }
  }
}

async function embedOne(text) {
  const r = await withRetry(() => ai.models.embedContent({ model: EMBED_MODEL, contents: text }));
  return r.embeddings[0].values; // embeddings is an ARRAY of { values }
}

async function embedAll(texts) {
  const vectors = [];
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const batch = texts.slice(i, i + BATCH_SIZE);
    const res = await withRetry(() =>
      ai.models.embedContent({ model: EMBED_MODEL, contents: batch })
    );
    if (res.embeddings?.length === batch.length) {
      vectors.push(...res.embeddings.map((e) => e.values));
    } else {
      // Unexpected batch response: fall back to one request per document.
      for (const text of batch) vectors.push(await embedOne(text));
    }
    console.log(`Embedded ${Math.min(i + BATCH_SIZE, texts.length)} / ${texts.length}`);
  }
  return vectors;
}

async function runIngestion() {
  try {
    const docs = await loadDocs();
    console.log(`Loaded ${docs.length} documents. Embedding with ${EMBED_MODEL}...`);

    // Embed first, so a failed embedding never leaves the collection empty.
    const vectors = await embedAll(docs.map((d) => `${d.title}: ${d.content}`));

    const client = await connectChroma(process.env.CHROMA_URL || "http://127.0.0.1:8000");
    const collectionName = process.env.CHROMA_COMPANY_COLLECTION || "company_knowledge";
    const collection = await getCosineCollection(client, collectionName);
    const ids = docs.map((doc) => createHash("sha256")
      .update(`${doc.title}|${doc.category || "general"}|${doc.content}`)
      .digest("hex"));

    // Upsert first, then prune stale IDs. A partial ingestion does not empty the collection.
    const previous = await getCollectionRows(collection, { includeDocuments: false });
    for (let i = 0; i < docs.length; i += BATCH_SIZE) {
      const batchDocs = docs.slice(i, i + BATCH_SIZE);
      await collection.upsert({
        ids: ids.slice(i, i + BATCH_SIZE),
        embeddings: vectors.slice(i, i + BATCH_SIZE),
        documents: batchDocs.map((doc) => doc.content),
        metadatas: batchDocs.map((doc) => ({
          title: doc.title,
          category: doc.category || "general",
          embeddingModel: EMBED_MODEL,
        })),
      });
      console.log(`Stored ${Math.min(i + BATCH_SIZE, docs.length)} / ${docs.length}`);
    }
    const keep = new Set(ids);
    const stale = previous.map((row) => row.id).filter((id) => !keep.has(id));
    for (let i = 0; i < stale.length; i += 500) {
      await collection.delete({ ids: stale.slice(i, i + 500) });
    }

    const total = await collection.count();
    console.log(`Success! Stored ${total} company-knowledge records (${vectors[0].length} dimensions) in Chroma collection "${collectionName}".`);
    console.log("The original MongoDB database was not modified.");
  } catch (err) {
    console.error("Ingestion error:", err);
    process.exitCode = 1;
  }
}

runIngestion();
