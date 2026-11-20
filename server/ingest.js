import { readFile } from "node:fs/promises";
import { MongoClient } from "mongodb";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const client = new MongoClient(process.env.MONGO_URI);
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

    await client.connect();
    const collection = client
      .db(process.env.DB_NAME)
      .collection(process.env.COLLECTION_NAME);

    // Replace old documents. Re-run this after changing EMBED_MODEL or knowledge.json,
    // because vectors from different embedding models cannot be compared.
    await collection.deleteMany({});
    await collection.insertMany(
      docs.map((d, i) => ({
        title: d.title,
        category: d.category || "general",
        content: d.content,
        embedding: vectors[i],
        embeddingModel: EMBED_MODEL,
      }))
    );

    const total = await collection.countDocuments();
    console.log(
      `Success! Stored ${total} documents (${vectors[0].length} dimensions each) in ` +
        `${process.env.DB_NAME}.${process.env.COLLECTION_NAME}. Refresh MongoDB Compass to view them.`
    );
  } catch (err) {
    console.error("Ingestion error:", err);
    process.exitCode = 1;
  } finally {
    await client.close();
  }
}

runIngestion();
