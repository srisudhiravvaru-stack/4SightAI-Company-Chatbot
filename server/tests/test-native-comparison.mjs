import test from 'node:test';
import assert from 'node:assert/strict';
import { createOrchestrator } from '../orchestrator.js';

const inventory = [
  { sourceFile: '19940018573.pdf', title: '1994 Computational Testbed', year: 1994, pageCount: 5 },
  { sourceFile: '20040085915.pdf', title: '2004 Nonlinear Combustion Instability', year: 2004, pageCount: 13 },
];
const specs = [
  { name: 'compareNasaPapers', description: 'Compare verified papers', inputSchema: { type: 'object', properties: { sourceFiles: { type: 'array', items: { type: 'string' } }, perPaperLimit: { type: 'integer' } }, required: ['sourceFiles'] } },
];
const calls = [];
const tools = {
  list: () => specs,
  call: async (name, args) => {
    calls.push({ name, args });
    if (name === 'buildResearchTimeline') return JSON.stringify(inventory);
    if (name === 'compareNasaPapers') return JSON.stringify({
      papers: args.sourceFiles.map((sourceFile) => {
        const paper = inventory.find((item) => item.sourceFile === sourceFile);
        return { ...paper, passages: [{ sourceFile, pageStart: 1, pageEnd: 1, content: `Evidence from ${sourceFile}` }] };
      }),
    });
    throw new Error(`unexpected tool ${name}`);
  },
};

const orch = createOrchestrator({
  models: { test: { description: 'test' } },
  callModel: async () => { throw new Error('model should not be called for deterministic comparison'); },
  retrieve: async () => ({ context: '', sources: [] }),
  tools, plannerModel: 'test', routerModel: 'test', log: () => {},
});

test('comparison resolves exact publication years against inventory before tool call', async () => {
  const plan = await orch.makePlan('Compare the NASA papers from 1994, 2004', undefined, 'NASA');
  const results = await orch.executePlan(plan, 'Compare the NASA papers from 1994, 2004', undefined, 'NASA');
  assert.equal(results.length, 1);
  assert.equal(results[0].error, undefined);
  const comparison = calls.find((item) => item.name === 'compareNasaPapers');
  assert.deepEqual(comparison.args.sourceFiles, ['19940018573.pdf', '20040085915.pdf']);
  assert.match(results[0].output, /1994 Computational Testbed/);
  assert.match(results[0].output, /PDF page 1/);
});

test('comparison does not substitute a missing requested publication year', async () => {
  calls.length = 0;
  const plan = await orch.makePlan('Compare NASA papers from 1994 and 2015', undefined, 'NASA');
  const results = await orch.executePlan(plan, 'Compare NASA papers from 1994 and 2015', undefined, 'NASA');
  assert.match(results[0].error, /No indexed NASA paper matches publication year 2015/);
  assert.equal(calls.some((item) => item.name === 'compareNasaPapers'), false);
});
