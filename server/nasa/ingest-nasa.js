import "dotenv/config";
import { readFile, appendFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { connectChroma, getCosineCollection, getCollectionRows } from "../chroma-store.js";
import { GoogleGenAI } from "@google/genai";

const here = path.dirname(fileURLToPath(import.meta.url));
const dataPath = path.join(here, "knowledge_nasa.json");
const checkpointPath = path.join(here, "embedding_checkpoint.jsonl");

const collectionName =
  process.env.CHROMA_NASA_COLLECTION || process.env.NASA_COLLECTION_NAME || "nasa_research_chunks";

const companyCollectionName = process.env.CHROMA_COMPANY_COLLECTION || "company_knowledge";
const model =
  process.env.NASA_EMBED_MODEL ||
  process.env.EMBED_MODEL ||
  "gemini-embedding-001";

const delayMs = Number(process.env.NASA_EMBED_DELAY_MS || 5000);
const maxRetries = 10;

if (!process.env.GEMINI_API_KEY) {
  throw new Error("Missing GEMINI_API_KEY.");
}

if (collectionName === companyCollectionName) {
  throw new Error("NASA collection matches company collection. Stopping.");
}

const docs = JSON.parse(await readFile(dataPath, "utf8"));

if (!Array.isArray(docs) || !docs.length) {
  throw new Error("NASA knowledge corpus is empty.");
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY
});

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

const keyFor = d =>
  createHash("sha256")
    .update(`${d.sourceFile}|${d.pageStart}|${d.pageEnd}|${d.chunkIndex}|${d.content}`)
    .digest("hex");

function retryDelay(error, attempt) {
  const message = String(error?.message || "");
  const match = message.match(/retry in ([0-9.]+)s/i);

  if (match) return Math.ceil(Number(match[1]) * 1000) + 1500;

  const retryInfo = message.match(/"retryDelay"\s*:\s*"([0-9.]+)s"/i);

  if (retryInfo) return Math.ceil(Number(retryInfo[1]) * 1000) + 1500;

  return Math.min(60000, 5000 * (2 ** attempt));
}

async function embedWithRetry(text, index) {
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const result = await ai.models.embedContent({
        model,
        contents: text
      });

      const values = result.embeddings?.[0]?.values;

      if (!Array.isArray(values) || !values.length) {
        throw new Error("Empty embedding response.");
      }

      return values;

    } catch (error) {
      const isQuota =
        error?.status === 429 ||
        /RESOURCE_EXHAUSTED|quota|rate.?limit/i.test(
          String(error?.message)
        );

      if (!isQuota || attempt === maxRetries) throw error;

      const wait = retryDelay(error, attempt);

      console.warn(
        `Quota limit at chunk ${index + 1}. Waiting ${Math.ceil(wait / 1000)} seconds. Retry ${attempt + 1}/${maxRetries}.`
      );

      await sleep(wait);
    }
  }
}

async function main() {
  const completed = new Map();

  try {
    const lines = (await readFile(checkpointPath, "utf8"))
      .split(/\r?\n/)
      .filter(Boolean);

    for (const line of lines) {
      try {
        const row = JSON.parse(line);
        if (row.key && Array.isArray(row.values)) {
          completed.set(row.key, row.values);
        }
      } catch {
        // Ignore incomplete final checkpoint line.
      }
    }
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }

  console.log(`Total NASA chunks: ${docs.length}`);
  console.log(`Previously completed: ${completed.size}`);

  for (let i = 0; i < docs.length; i++) {
    const d = docs[i];
    const key = keyFor(d);

    if (completed.has(key)) continue;

    const values = await embedWithRetry(
      `${d.title}\n${d.content}`,
      i
    );

    completed.set(key, values);

    await appendFile(
      checkpointPath,
      JSON.stringify({ key, values }) + "\n",
      "utf8"
    );

    if (completed.size % 10 === 0 || completed.size === docs.length) {
      console.log(`Completed ${completed.size}/${docs.length}`);
    }

    await sleep(delayMs);
  }

  const vectors = docs.map(d => completed.get(keyFor(d)));
  const dimensions = vectors[0]?.length;

  if (
    !dimensions ||
    vectors.some(v => !Array.isArray(v) || v.length !== dimensions)
  ) {
    throw new Error("Missing or inconsistent embedding dimensions.");
  }

  console.log(`Embeddings complete: ${dimensions} dimensions.`);
  console.log("Connecting to ChromaDB...");

  const chromaClient = await connectChroma(process.env.CHROMA_URL || "http://127.0.0.1:8000");
  const collection = await getCosineCollection(chromaClient, collectionName);
  const ids = docs.map((doc) => keyFor(doc));
  const previous = await getCollectionRows(collection, { includeDocuments: false });

  // Upsert is idempotent. Prune obsolete chunks only after every new batch succeeds.
  for (let i = 0; i < docs.length; i += 100) {
    const batch = docs.slice(i, i + 100);
    await collection.upsert({
      ids: ids.slice(i, i + 100),
      embeddings: vectors.slice(i, i + 100),
      documents: batch.map((doc) => doc.content),
      metadatas: batch.map((doc) => ({
        title: doc.title,
        category: doc.category || "general",
        year: Number.isInteger(Number(doc.year)) ? Number(doc.year) : 0,
        sourceFile: doc.sourceFile,
        pageStart: Number.isInteger(Number(doc.pageStart)) ? Number(doc.pageStart) : 0,
        pageEnd: Number.isInteger(Number(doc.pageEnd)) ? Number(doc.pageEnd) : 0,
        chunkIndex: Number.isInteger(Number(doc.chunkIndex)) ? Number(doc.chunkIndex) : 0,
        embeddingModel: model,
        embeddingDimensions: dimensions,
      })),
    });
    console.log(`Stored ${Math.min(i + 100, docs.length)}/${docs.length}`);
  }

  const keep = new Set(ids);
  const stale = previous.map((row) => row.id).filter((id) => !keep.has(id));
  for (let i = 0; i < stale.length; i += 500) {
    await collection.delete({ ids: stale.slice(i, i + 500) });
  }

  const count = await collection.count();
  console.log(`SUCCESS: ${count} NASA chunks stored in Chroma collection "${collectionName}".`);
  console.log(`Company collection "${companyCollectionName}" was not modified.`);
}

await main();
