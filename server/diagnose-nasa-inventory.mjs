import { connectChroma, getCosineCollection, getCollectionRows } from "./chroma-store.js";

const client = await connectChroma();
const collection = await getCosineCollection(client, process.env.CHROMA_NASA_COLLECTION || "nasa_research_chunks");

const rows = await getCollectionRows(collection, { includeDocuments: false });

const papers = new Map();

for (const row of rows) {
  const file = row.sourceFile || "(missing sourceFile)";
  if (!papers.has(file)) {
    papers.set(file, {
      sourceFile: file,
      title: row.title || "(missing title)",
      year: row.year ?? null,
      chunks: 0
    });
  }
  papers.get(file).chunks++;
}

console.log("TOTAL CHUNKS:", rows.length);
console.log("DISTINCT SOURCE FILES:", papers.size);
console.log("MISSING SOURCE FILE:", papers.has("(missing sourceFile)"));
console.log(JSON.stringify([...papers.values()], null, 2));

