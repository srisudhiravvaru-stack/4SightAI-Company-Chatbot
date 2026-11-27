import assert from 'node:assert/strict';
import { createOrchestrator } from '../orchestrator.js';

const calls = [];
const toolSpecs = [
  { name: 'searchNasaByFilters', description: 'Search NASA papers', inputSchema: { type: 'object', properties: { query: {type:'string'}, limit:{type:'integer'} }, required:['query'] } },
  { name: 'extractResearchEquations', description: 'Extract equations', inputSchema: { type: 'object', properties: { sourceFile:{type:'string'}, limit:{type:'integer'}, pageStart:{type:'integer'}, pageEnd:{type:'integer'} }, required:['sourceFile'] } },
  { name: 'extractResearchTables', description: 'Extract tables', inputSchema: { type: 'object', properties: { sourceFile:{type:'string'}, limit:{type:'integer'}, pageStart:{type:'integer'}, pageEnd:{type:'integer'} }, required:['sourceFile'] } },
];
const tools = {
  list: () => toolSpecs,
  call: async (name,args) => {
    calls.push({name,args});
    if (name === 'buildResearchTimeline') return JSON.stringify([{sourceFile:'20040085915.pdf',title:'On Nonlinear Combustion Instability',year:2004,pageCount:13}]);
    if (name === 'searchNasaByFilters') return JSON.stringify([{sourceFile:'20040085915.pdf',title:'On Nonlinear Combustion Instability',year:2004,pageStart:2,pageEnd:2}]);
    if (name === 'extractResearchEquations') return JSON.stringify([{sourceFile:'20040085915.pdf',page:2,equationText:'nu = mu / rho'}]);
    if (name === 'extractResearchTables') return JSON.stringify([]);
    throw new Error('unexpected tool '+name);
  }
};
const models = { groq_fast:{description:'fast'}, groq_strong:{description:'strong'} };
const callModel = async (_model, system, prompt) => {
  if (system.includes('planning engine')) return JSON.stringify({task_summary:'Search the NASA paper',primary_model:'groq_fast',subtasks:[{id:'t1',title:'Search',search_query:'2004 nonlinear combustion instability',instruction:'Find relevant paper',depends_on:[],model:'groq_fast',tool:'searchNasaByFilters'}]});
  if (system.includes('4SightAI NASA research assistant')) return 'Parameter | Formula | Source\nKinematic viscosity | nu = mu/rho | 20040085915.pdf p.2';
  return JSON.stringify({arguments:{}});
};
const orch = createOrchestrator({models,callModel,retrieve:async()=>({context:'',sources:[]}),tools,plannerModel:'groq_fast',routerModel:'groq_fast',log:()=>{}});
const plan = await orch.makePlan('How do I calculate combustion instability?', undefined, 'NASA');
assert.equal(plan.subtasks.length,2);
assert.equal(plan.subtasks[1].tool,'extractResearchEquations');
assert.deepEqual(plan.subtasks[1].depends_on,['t1']);
const results = await orch.executePlan(plan,'How do I calculate combustion instability?',undefined,'NASA');
assert.equal(calls.length,3);
assert.equal(calls[0].name,'searchNasaByFilters');
assert.equal(calls[1].name,'buildResearchTimeline');
assert.equal(calls[2].name,'extractResearchEquations');
assert.equal(calls[2].args.sourceFile,'20040085915.pdf');
assert.equal(results.length,2);
console.log('PASS: calculation request automatically adds dependent equation extraction');
console.log('PASS: extraction uses the exact sourceFile returned by NASA search');

