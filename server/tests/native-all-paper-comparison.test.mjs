import test from 'node:test';
import assert from 'node:assert/strict';
import { createNativeResearchTools } from '../nasa-native/index.js';

const inventory = Array.from({ length: 7 }, (_, i) => ({
  sourceFile: `${String(19720026079 + i).padStart(11, '0')}.pdf`,
  title: `NASA study ${i + 1}`,
  year: 1972 + i,
  category: 'combustion',
  chunks: 10,
  pageCount: 5,
}));

function mockChromaCollection() {
  const rows = inventory.flatMap((paper, paperIndex) =>
    [1, 2, 3, 4].map((page) => ({
      id: `${paperIndex}-${page}`,
      title: paper.title,
      sourceFile: paper.sourceFile,
      year: paper.year,
      category: paper.category,
      pageStart: page,
      pageEnd: page,
      chunkIndex: page - 1,
      content: `Evidence passage ${page} for ${paper.sourceFile}`,
    }))
  );
  return {
    async count() { return rows.length; },
    async get({ limit, offset, where, include }) {
      const clauses = Array.isArray(where?.$and) ? where.$and : where ? [where] : [];
      const filtered = rows.filter((row) => clauses.every((clause) => {
        return Object.entries(clause).every(([key, filter]) => {
          if (filter && typeof filter === 'object') {
            if ('$gte' in filter) return row[key] >= filter.$gte;
            if ('$lte' in filter) return row[key] <= filter.$lte;
          }
          return row[key] === filter;
        });
      }));
      const selected = filtered.slice(offset, offset + limit);
      return {
        ids: selected.map((row) => row.id),
        metadatas: selected.map(({ id, content, ...metadata }) => metadata),
        ...(include.includes('documents') ? { documents: selected.map((row) => row.content) } : {}),
      };
    },
  };
}

test('all-indexed comparison returns evidence grouped for all seven indexed papers', async () => {
  const tools = createNativeResearchTools({ nasaCollection: mockChromaCollection(), embed: async () => [], retrieveDocs: async () => [] });
  const raw = await tools.call('compareNasaPapers', { allIndexed: true, perPaperLimit: 4 });
  const result = JSON.parse(raw);
  assert.equal(result.comparisonScope, 'all-indexed-papers');
  assert.equal(result.paperCount, 7);
  assert.equal(result.papers.length, 7);
  for (const paper of result.papers) {
    assert.match(paper.sourceFile, /^\d{11}\.pdf$/);
    assert.equal(paper.passages.length, 4);
    assert.ok(paper.passages.every(p => p.sourceFile === paper.sourceFile));
  }
});
