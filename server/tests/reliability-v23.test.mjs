import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classifyResearchIntent, extractRequestedYears, extractRequestedSourceFiles,
  isInventoryRequest, isPaperDiscoveryRequest, resolveComparisonPapers,
} from '../research-intent.js';
import { validatePlan } from '../orchestrator.js';

const inventory = [
  { sourceFile: '19940018573.pdf', title: 'Development of a Computational Testbed', year: 1994 },
  { sourceFile: '20040085915.pdf', title: 'On Nonlinear Combustion Instability', year: 2004 },
  { sourceFile: '20150016318.pdf', title: 'Assessing Spontaneous Combustion Instability', year: 2015 },
];

test('natural language collection inventory phrases are recognized', () => {
  for (const phrase of [
    'What is in your NASA knowledge base?',
    'Show me every available research report',
    'How many papers are indexed in the collection?',
    'Give me the NASA research library inventory',
  ]) assert.equal(isInventoryRequest(phrase), true, phrase);
  assert.equal(classifyResearchIntent('show me every paper').type, 'INVENTORY');
});

test('natural-language research discovery phrases are recognized', () => {
  assert.equal(isPaperDiscoveryRequest('Find papers published in 1994 and 2004'), true);
  assert.equal(classifyResearchIntent('Find NASA papers from 1994, 2004 and 2015').type, 'PAPER_SEARCH');
});

test('year and exact filename extraction use actual regex boundaries', () => {
  assert.deepEqual(extractRequestedYears('compare papers from 1994, 2004 and 2015'), [1994, 2004, 2015]);
  assert.deepEqual(extractRequestedYears('source 19940018573.pdf'), []);
  assert.deepEqual(extractRequestedSourceFiles('compare 19940018573.pdf with 20040085915.pdf'), ['19940018573.pdf', '20040085915.pdf']);
});


test('uploaded duplicate suffixes normalize to the canonical indexed NASA filename', () => {
  assert.deepEqual(extractRequestedSourceFiles('Read 19720026079(3).pdf and 20040085915 (2).pdf'), [
    '19720026079.pdf', '20040085915.pdf',
  ]);
});

test('exact years resolve to the intended papers and preserve source file identity', () => {
  const selected = resolveComparisonPapers('Compare the 1994, 2004 and 2015 papers', inventory);
  assert.deepEqual(selected.selected.map((paper) => paper.sourceFile), [
    '19940018573.pdf', '20040085915.pdf', '20150016318.pdf',
  ]);
  assert.equal(selected.matchedBy, 'exact_publication_year');
});

test('missing year and unknown exact source fail without fallback', () => {
  assert.throws(() => resolveComparisonPapers('Compare 1994 and 2016 papers', inventory), /No indexed NASA paper matches publication year 2016/);
  assert.throws(() => resolveComparisonPapers('Compare 19940000000.pdf and 20040085915.pdf', inventory), /not indexed/);
});

test('ambiguous year requires exact title or filename', () => {
  const ambiguous = [...inventory, { sourceFile: '20040099999.pdf', title: 'Another 2004 paper', year: 2004 }];
  assert.throws(() => resolveComparisonPapers('Compare 1994 and 2004 papers', ambiguous), /multiple indexed papers|specify the exact title/i);
});

test('planner rejects unknown dependencies and missing tools before execution', () => {
  assert.throws(() => validatePlan({ subtasks: [{ id: 'a', depends_on: ['missing'], model: 'm' }] }, ['m'], 'm', 4, []), /unknown task/);
  assert.throws(() => validatePlan({ subtasks: [{ id: 'a', depends_on: [], tool: 'notRegistered', model: 'm' }] }, ['m'], 'm', 4, []), /unavailable tool/);
});


test('multi-year extraction produces one exact inventory resolution per requested year', async () => {
  const { createOrchestrator } = await import('../orchestrator.js');
  const calls = [];
  const inventory = [
    { sourceFile: '19940018573.pdf', title: '1994 testbed', year: 1994 },
    { sourceFile: '20040085915.pdf', title: '2004 nonlinear instability', year: 2004 },
    { sourceFile: '20150016318.pdf', title: '2015 time series', year: 2015 },
  ];
  const tools = {
    list: () => [{ name: 'extractResearchEquations', description: 'extract', inputSchema: { type: 'object', properties: { sourceFile: { type: 'string' }, limit: { type: 'integer' } }, required: ['sourceFile'] } }],
    call: async (name, args) => {
      calls.push({ name, args });
      if (name === 'buildResearchTimeline') return inventory;
      if (name === 'extractResearchEquations') return { equations: [] };
      throw new Error(`Unexpected tool ${name}`);
    },
  };
  const orchestrator = createOrchestrator({ models: { fast: { description: 'test' } }, callModel: async () => '', retrieve: async () => ({ context: '', sources: [] }), tools, plannerModel: 'fast', routerModel: 'fast' });
  const plan = await orchestrator.makePlan('Extract equations from the NASA papers published in 1994, 2004 and 2015');
  assert.equal(plan.subtasks.length, 3);
  assert.deepEqual(plan.subtasks.map((task) => task.requestedYear), [1994, 2004, 2015]);
  const results = await orchestrator.executePlan(plan, 'Extract equations from the NASA papers published in 1994, 2004 and 2015');
  assert.equal(results.filter((row) => !row.error).length, 3);
  assert.deepEqual(calls.filter((row) => row.name === 'extractResearchEquations').map((row) => row.args.sourceFile), inventory.map((paper) => paper.sourceFile));
});


test('topic-scoped paper lists route to research discovery, not full inventory', () => {
  assert.equal(isInventoryRequest('List all NASA papers about combustion instability'), false);
  assert.equal(classifyResearchIntent('List all NASA papers about combustion instability').type, 'PAPER_SEARCH');
  assert.equal(isInventoryRequest('What is in your NASA knowledge base about combustion instability?'), false);
  assert.equal(classifyResearchIntent('List all papers in your NASA research collection').type, 'INVENTORY');
});

test('comparison resolves exact paper titles even when years and filenames are omitted', () => {
  const question = `Compare "${inventory[0].title}" with "${inventory[1].title}"`;
  const resolution = resolveComparisonPapers(question, inventory);
  assert.deepEqual(
    resolution.selected.map((paper) => paper.sourceFile),
    ['19940018573.pdf', '20040085915.pdf'],
  );
  assert.equal(resolution.matchedBy, 'exact_title');
});

test('comparison does not mistake a short topic phrase for an exact paper title', () => {
  assert.throws(
    () => resolveComparisonPapers('Compare papers about combustion instability', inventory),
    /at least two distinct, verified indexed papers/i,
  );
});


test('a quoted topic fragment is not treated as an exact paper title', () => {
  assert.throws(
    () => resolveComparisonPapers('Compare "combustion instability" papers', inventory),
    /at least two distinct, verified indexed papers/i,
  );
});
