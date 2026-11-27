import "dotenv/config";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { deserialize } from "bson";
import { connectChroma, getCosineCollection, getCollectionRows } from "./chroma-store.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const argValue = (name, fallback) => {
  const index = args.indexOf(name);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const hasFlag = (name) => args.includes(name);
const backupDir = path.resolve(argValue("--backup-dir", path.join(here, "migration-data", "foursightai_db")));
const BATCH_SIZE = Math.max(1, Math.min(100, Number(argValue("--batch-size", "50")) || 50));
const CHROMA_URL = process.env.CHROMA_URL || "http://127.0.0.1:8000";
const NASA_COLLECTION = process.env.CHROMA_NASA_COLLECTION || process.env.NASA_COLLECTION_NAME || "nasa_research_chunks";
const COMPANY_COLLECTION = process.env.CHROMA_COMPANY_COLLECTION || "company_knowledge";

const sources = [
  {
    file: "nasa_research_chunks.bson",
    collection: NASA_COLLECTION,
    label: "NASA research passages",
    required: ["title", "content", "embedding", "sourceFile", "year"],
  },
  {
    file: "company_knowledge.bson",
    collection: COMPANY_COLLECTION,
    label: "company knowledge records",
    required: ["title", "content", "embedding"],
  },
];

async function* readBsonDocuments(filePath) {
  const buffer = await readFile(filePath);
  let offset = 0;
  while (offset < buffer.length) {
    if (offset + 4 > buffer.length) throw new Error(`Truncated BSON length prefix in ${filePath}.`);
    const size = buffer.readInt32LE(offset);
    if (size < 5 || offset + size > buffer.length) {
      throw new Error(`Invalid BSON document size at byte ${offset} in ${filePath}.`);
    }
    yield deserialize(buffer.subarray(offset, offset + size));
    offset += size;
  }
}

function mongoIdToString(value, fallback) {
  if (value && typeof value.toHexString === "function") return value.toHexString();
  if (value !== undefined && value !== null) return String(value);
  return fallback;
}

function scalarMetadata(record, collectionName) {
  const metadata = {};
  const fields = collectionName === NASA_COLLECTION
    ? ["title", "category", "year", "sourceFile", "pageStart", "pageEnd", "chunkIndex", "embeddingModel", "embeddingDimensions"]
    : ["title", "category", "embeddingModel"];

  for (const field of fields) {
    const value = record[field];
    if (typeof value === "string" && value.trim()) metadata[field] = value.trim();
    else if (typeof value === "number" && Number.isFinite(value)) metadata[field] = value;
    else if (typeof value === "boolean") metadata[field] = value;
  }

  if (collectionName === NASA_COLLECTION) {
    if (!Number.isInteger(metadata.year)) {
      const prefix = String(metadata.sourceFile || "").slice(0, 4);
      const derivedYear = Number(prefix);
      if (/^(19|20)\d{2}$/.test(prefix)) metadata.year = derivedYear;
    }
    for (const field of ["pageStart", "pageEnd", "chunkIndex"]) {
      if (!Number.isInteger(metadata[field])) delete metadata[field];
    }
  }

  return metadata;
}

function validateDocument(record, required, label, index) {
  for (const field of required) {
    const value = record?.[field];
    if (value === undefined || value === null || (typeof value === "string" && !value.trim())) {
      throw new Error(`${label} BSON record ${index + 1} is missing required field "${field}".`);
    }
  }
  if (!Array.isArray(record.embedding) || !record.embedding.length || record.embedding.some((value) => !Number.isFinite(Number(value)))) {
    throw new Error(`${label} BSON record ${index + 1} has an invalid embedding vector.`);
  }
}

async function importBsonCollection(client, source) {
  const filePath = path.join(backupDir, source.file);
  console.log(`\nReading ${source.label}: ${filePath}`);
  const collection = await getCosineCollection(client, source.collection);
  const previous = await getCollectionRows(collection, { includeDocuments: false });
  const keepIds = new Set();
  let batch = [];
  let dimensions = null;
  let imported = 0;

  const flush = async () => {
    if (!batch.length) return;
    await collection.upsert({
      ids: batch.map((row) => row.id),
      embeddings: batch.map((row) => row.embedding),
      documents: batch.map((row) => row.document),
      metadatas: batch.map((row) => row.metadata),
    });
    imported += batch.length;
    console.log(`  Upserted ${imported} records`);
    batch = [];
  };

  for await (const record of readBsonDocuments(filePath)) {
    validateDocument(record, source.required, source.label, imported + batch.length);
    const vector = record.embedding.map(Number);
    if (dimensions === null) dimensions = vector.length;
    if (vector.length !== dimensions) {
      throw new Error(`${source.label} contains mixed embedding dimensions (${dimensions} and ${vector.length}).`);
    }

    const fallbackId = `${source.collection}-${imported + batch.length}`;
    const id = mongoIdToString(record._id, fallbackId);
    keepIds.add(id);
    batch.push({
      id,
      embedding: vector,
      document: String(record.content),
      metadata: scalarMetadata(record, source.collection),
    });

    if (batch.length >= BATCH_SIZE) await flush();
  }
  await flush();

  const stale = previous.map((row) => row.id).filter((id) => !keepIds.has(id));
  for (let i = 0; i < stale.length; i += 500) {
    await collection.delete({ ids: stale.slice(i, i + 500) });
  }

  const count = await collection.count();
  if (count !== keepIds.size) {
    throw new Error(`Post-migration count mismatch for ${source.collection}: expected ${keepIds.size}, found ${count}.`);
  }
  console.log(`  SUCCESS: ${count} records in "${source.collection}"; ${dimensions} vector dimensions; cosine metric.`);
  return { collection: source.collection, records: count, dimensions };
}

async function main() {
  for (const source of sources) {
    const filePath = path.join(backupDir, source.file);
    try {
      await readFile(filePath, { flag: "r" });
    } catch {
      throw new Error(`Required BSON file not found: ${filePath}`);
    }
  }

  if (NASA_COLLECTION === COMPANY_COLLECTION) {
    throw new Error("NASA and company collections must have different Chroma collection names.");
  }

  const client = await connectChroma(CHROMA_URL);
  console.log(`Connected to ChromaDB at ${CHROMA_URL}`);
  console.log(`Migration source: ${backupDir}`);
  console.log("MongoDB backup files are read-only; this migration does not connect to or modify MongoDB.");

  if (hasFlag("--recreate")) {
    console.warn("--recreate supplied: existing target collections will be deleted before import.");
    for (const name of [NASA_COLLECTION, COMPANY_COLLECTION]) {
      try { await client.deleteCollection({ name }); } catch { /* collection may not exist */ }
    }
  }

  const results = [];
  for (const source of sources) results.push(await importBsonCollection(client, source));
  console.log("\nMigration complete:");
  console.log(JSON.stringify(results, null, 2));
}

main().catch((error) => {
  console.error(`Chroma migration failed: ${error.stack || error.message}`);
  process.exitCode = 1;
});
