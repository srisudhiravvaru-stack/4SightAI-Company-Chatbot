const DEFAULT_URL = "http://127.0.0.1:8000";
const COSINE_SPACE = "cosine";

export function parseChromaConnection(url = process.env.CHROMA_URL || DEFAULT_URL) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error(`Invalid CHROMA_URL: ${url}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("CHROMA_URL must use http:// or https://.");
  }
  if (parsed.username || parsed.password) {
    throw new Error("Put Chroma credentials in CHROMA headers, not in the URL.");
  }
  if (parsed.pathname !== "/" || parsed.search || parsed.hash) {
    throw new Error("CHROMA_URL must be an origin URL without a path, query, or fragment.");
  }
  return {
    host: parsed.hostname,
    port: Number(parsed.port || (parsed.protocol === "https:" ? 443 : 80)),
    ssl: parsed.protocol === "https:",
  };
}

export async function connectChroma(url = process.env.CHROMA_URL || DEFAULT_URL) {
  // The application creates embeddings with Gemini and always sends explicit
  // queryEmbeddings/embeddings. Chroma is the vector store, not the embedder.
  // Lazy-load the SDK so pure query/metadata helpers remain independently testable.
  const { ChromaClient } = await import("chromadb");
  const client = new ChromaClient(parseChromaConnection(url));
  await client.heartbeat();
  return client;
}

const EXTERNAL_VECTOR_EMBEDDING_FUNCTION = Object.freeze({
  name: "4sightai-external-vectors-only",
  async generate() {
    throw new Error(
      "4SightAI supplies embeddings explicitly. Use embeddings/queryEmbeddings; text embedding inside Chroma is disabled."
    );
  },
});

export async function getCosineCollection(client, name) {
  if (!name || typeof name !== "string") {
    throw new Error("A Chroma collection name is required.");
  }

  // Collections are provisioned by the migration. Use getCollection rather than
  // getOrCreateCollection, so a missing collection fails visibly instead of
  // silently creating an empty collection.
  // The explicit non-null embedding function prevents chromadb@3.5.0 from
  // reconstructing the persisted DefaultEmbeddingFunction on the returned object.
  const collection = await client.getCollection({
    name,
    embeddingFunction: EXTERNAL_VECTOR_EMBEDDING_FUNCTION,
  });

  const space =
    collection.configuration?.hnsw?.space ??
    collection.metadata?.["hnsw:space"];

  if (space !== COSINE_SPACE) {
    throw new Error(
      `Chroma collection "${name}" uses ${space || "the default distance metric"}, not cosine. ` +
      "Do not recreate it automatically. Check the collection configuration and reindex only through the migration procedure."
    );
  }

  return collection;
}
export function buildMetadataWhere(filters = {}) {
  const clauses = [];
  if (Number.isInteger(filters.yearFrom)) clauses.push({ year: { $gte: filters.yearFrom } });
  if (Number.isInteger(filters.yearTo)) clauses.push({ year: { $lte: filters.yearTo } });
  if (typeof filters.category === "string" && filters.category.trim()) {
    clauses.push({ category: filters.category.trim() });
  }
  if (typeof filters.sourceFile === "string" && filters.sourceFile.trim()) {
    clauses.push({ sourceFile: filters.sourceFile.trim() });
  }
  if (Number.isInteger(filters.pageStartFrom)) clauses.push({ pageStart: { $gte: filters.pageStartFrom } });
  if (Number.isInteger(filters.pageStartTo)) clauses.push({ pageStart: { $lte: filters.pageStartTo } });
  if (clauses.length === 0) return undefined;
  return clauses.length === 1 ? clauses[0] : { $and: clauses };
}

export function rowsFromGet(result) {
  const ids = result?.ids || [];
  const metadatas = result?.metadatas || [];
  const documents = result?.documents || [];
  return ids.map((id, index) => ({
    id,
    ...(metadatas[index] || {}),
    content: documents[index] ?? "",
  }));
}

export async function getCollectionRows(collection, {
  where,
  includeDocuments = true,
  batchSize = 250,
  maxRows = Infinity,
} = {}) {
  const total = await collection.count();
  const target = Math.min(total, Number.isFinite(maxRows) ? Math.max(0, maxRows) : total);
  const rows = [];
  const include = includeDocuments ? ["metadatas", "documents"] : ["metadatas"];

  for (let offset = 0; offset < target; offset += batchSize) {
    const result = await collection.get({
      ...(where ? { where } : {}),
      limit: Math.min(batchSize, target - offset),
      offset,
      include,
    });
    rows.push(...rowsFromGet(result));
    if (!result?.ids?.length) break;
  }
  return rows;
}

export async function getSourcePassages(collection, sourceFile, {
  pageStart,
  pageEnd,
  limit = 20,
} = {}) {
  const rows = await getCollectionRows(collection, {
    where: buildMetadataWhere({ sourceFile }),
    includeDocuments: true,
    batchSize: 250,
    // Fetch every chunk for this exact source before sorting by page/chunk.
    // Chroma's get order is not a page-order guarantee.
  });

  const inRequestedPageRange = rows.filter((row) => {
    const rowStart = Number.isInteger(row.pageStart) ? row.pageStart : 1;
    const rowEnd = Number.isInteger(row.pageEnd) ? row.pageEnd : rowStart;
    return (pageStart === undefined || rowEnd >= pageStart) &&
      (pageEnd === undefined || rowStart <= pageEnd);
  });

  return inRequestedPageRange.sort((a, b) =>
    (Number(a.pageStart) || 0) - (Number(b.pageStart) || 0) ||
    (Number(a.chunkIndex) || 0) - (Number(b.chunkIndex) || 0)
  ).slice(0, limit);
}

export function rowsFromQuery(result) {
  const ids = result?.ids?.[0] || [];
  const metadatas = result?.metadatas?.[0] || [];
  const documents = result?.documents?.[0] || [];
  const distances = result?.distances?.[0] || [];

  return ids.map((id, index) => {
    const rawDistance = distances[index];
    const parsedDistance = rawDistance === null || rawDistance === undefined ? NaN : Number(rawDistance);
    const distance = Number.isFinite(parsedDistance) ? parsedDistance : null;
    return {
      id,
      ...(metadatas[index] || {}),
      content: documents[index] ?? "",
      distance,
      score: distance === null ? -1 : 1 - distance,
    };
  });
}
