import test from 'node:test';
import assert from 'node:assert/strict';
import { isAllPapersComparisonRequest, validateToolArguments } from '../orchestrator.js';

test('all-paper comparison phrases are detected without matching ordinary two-paper requests', () => {
  assert.equal(isAllPapersComparisonRequest('Compare the combustion instability mechanisms of all the papers given'), true);
  assert.equal(isAllPapersComparisonRequest('Compare every NASA study'), true);
  assert.equal(isAllPapersComparisonRequest('Compare the 2004 paper with the 1972 paper'), false);
});

test('native comparison tool schema accepts the explicit all-indexed mode', () => {
  const spec = {
    inputSchema: {
      type: 'object',
      properties: { allIndexed: { type: 'boolean' }, perPaperLimit: { type: 'integer' } },
      required: [],
    },
  };
  assert.equal(validateToolArguments(spec, { allIndexed: true, perPaperLimit: 4 }), true);
  assert.throws(() => validateToolArguments(spec, { allIndexed: 'true' }), /must be a boolean/);
});
