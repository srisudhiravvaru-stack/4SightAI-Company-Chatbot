const DEFAULT_URL = "http://127.0.0.1:8000";
const COSINE_SPACE = "cosine";

export async function connectChroma(url = process.env.CHROMA_URL || DEFAULT_URL) {
  // Lazy-load the SDK so the pure query/metadata helpers can be unit-tested
  // without starting a Chroma service or resolving SDK runtime dependencies.
  const { ChromaClient } = await import("chromadb");
  const client = new ChromaClient({ path: url });
  await client.heartbeat();
  return client;
}

export async function getCosineCollection(client, name) {
  if (!name || typeof name !== "string") {
    throw new Error("A Chroma collection name is required.");
  }

  const collection = await client.getOrCreateCollection({
    name,
    configuration: { hnsw: { space: COSINE_SPACE } },
  });

  // Current Chroma versions expose index settings under `configuration`.
  // The metadata fallback also recognises collections created by older clients.
  const space = collection.configuration?.hnsw?.space ?? collection.metadata?.["hnsw:space"];
  if (space !== COSINE_SPACE) {
    throw new Error(
      `Chroma collection "${name}" uses ${space || "the default distance metric"}, not cosine. ` +
      `Create a new collection with hnsw:space=cosine and migrate/reindex the embeddings before starting 4SightAI.`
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
