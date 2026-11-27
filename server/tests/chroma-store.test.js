import test from "node:test";
import assert from "node:assert/strict";
import {
  buildMetadataWhere,
  getCollectionRows,
  getSourcePassages,
  rowsFromQuery,
} from "../chroma-store.js";

test("metadata filters use Chroma numeric operators and exact values", () => {
  assert.deepEqual(buildMetadataWhere({
    yearFrom: 1990,
    yearTo: 1999,
    sourceFile: "19940018573.pdf",
    pageStartFrom: 2,
  }), {
    $and: [
      { year: { $gte: 1990 } },
      { year: { $lte: 1999 } },
      { sourceFile: "19940018573.pdf" },
      { pageStart: { $gte: 2 } },
    ],
  });
  assert.equal(buildMetadataWhere({}), undefined);
});

test("Chroma cosine distance is converted into cosine similarity", () => {
  const rows = rowsFromQuery({
    ids: [["a", "b"]],
    metadatas: [[{ title: "A" }, { title: "B" }]],
    documents: [["passage A", "passage B"]],
    distances: [[0.12, null]],
  });
  assert.equal(rows[0].score, 0.88);
  assert.equal(rows[0].distance, 0.12);
  assert.equal(rows[1].score, -1);
  assert.equal(rows[1].distance, null);
});

test("collection get pagination reads the full metadata result", async () => {
  const source = [
    { id: "1", sourceFile: "x.pdf", content: "one" },
    { id: "2", sourceFile: "x.pdf", content: "two" },
    { id: "3", sourceFile: "y.pdf", content: "three" },
  ];
  const collection = {
    async count() { return source.length; },
    async get({ limit, offset, where, include }) {
      let rows = source;
      if (where?.sourceFile) rows = rows.filter((row) => row.sourceFile === where.sourceFile);
      const selected = rows.slice(offset, offset + limit);
      return {
        ids: selected.map((row) => row.id),
        metadatas: selected.map(({ id, content, ...metadata }) => metadata),
        ...(include.includes("documents") ? { documents: selected.map((row) => row.content) } : {}),
      };
    },
  };
  const rows = await getCollectionRows(collection, { batchSize: 2 });
  assert.deepEqual(rows.map((row) => row.id), ["1", "2", "3"]);
});

test("source passage retrieval sorts all matching chunks before applying the limit", async () => {
  const source = [
    { id: "late", sourceFile: "19940018573.pdf", title: "Paper", pageStart: 8, chunkIndex: 3, content: "later" },
    { id: "early2", sourceFile: "19940018573.pdf", title: "Paper", pageStart: 2, chunkIndex: 2, content: "early second" },
    { id: "early1", sourceFile: "19940018573.pdf", title: "Paper", pageStart: 1, chunkIndex: 1, content: "early first" },
    { id: "other", sourceFile: "20040000001.pdf", title: "Other", pageStart: 1, chunkIndex: 1, content: "other paper" },
  ];
  const collection = {
    async count() { return source.length; },
    async get({ limit, offset, where }) {
      const selected = source
        .filter((row) => row.sourceFile === where.sourceFile)
        .slice(offset, offset + limit);
      return {
        ids: selected.map((row) => row.id),
        metadatas: selected.map(({ id, content, ...metadata }) => metadata),
        documents: selected.map((row) => row.content),
      };
    },
  };
  const rows = await getSourcePassages(collection, "19940018573.pdf", { limit: 2 });
  assert.deepEqual(rows.map((row) => row.id), ["early1", "early2"]);
});

test("page range includes passages that overlap the requested PDF page", async () => {
  const row = {
    id: "spanning",
    sourceFile: "19940018573.pdf",
    title: "Paper",
    pageStart: 4,
    pageEnd: 6,
    chunkIndex: 4,
    content: "Passage spanning pages four to six",
  };
  const collection = {
    async count() { return 1; },
    async get({ limit, offset }) {
      const selected = [row].slice(offset, offset + limit);
      return {
        ids: selected.map((item) => item.id),
        metadatas: selected.map(({ id, content, ...metadata }) => metadata),
        documents: selected.map((item) => item.content),
      };
    },
  };
  const rows = await getSourcePassages(collection, "19940018573.pdf", {
    pageStart: 5,
    pageEnd: 5,
  });
  assert.equal(rows.length, 1);
  assert.equal(rows[0].id, "spanning");
});
