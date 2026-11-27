import test from "node:test";
import assert from "node:assert/strict";
import { validateRoutingDecision, validateToolArguments, validatePlan } from "../orchestrator.js";

test("routing decision accepts only simple or complex", () => {
  assert.equal(validateRoutingDecision({mode:"simple", rationale:"one retrieval"}).mode, "simple");
  assert.throws(() => validateRoutingDecision({mode:"maybe"}), /mode simple or complex/);
});

test("tool arguments enforce required values, types and allowed properties", () => {
  const spec = {inputSchema:{type:"object",properties:{sourceFile:{type:"string"},pageStart:{type:"integer"}},required:["sourceFile"]}};
  assert.equal(validateToolArguments(spec,{sourceFile:"12345678901.pdf",pageStart:2}),true);
  assert.throws(() => validateToolArguments(spec,{pageStart:2}), /Missing required/);
  assert.throws(() => validateToolArguments(spec,{sourceFile:"x",pageStart:2.5}), /finite integer/);
  assert.throws(() => validateToolArguments(spec,{sourceFile:"x",other:1}), /Unexpected/);
});

test("plan rejects dependency cycles", () => {
  const plan={subtasks:[
    {id:"a",depends_on:["b"],model:"m"},
    {id:"b",depends_on:["a"],model:"m"}
  ]};
  assert.throws(() => validatePlan(plan,["m"],"m",4,[]), /cyclic/);
});

test("plan preserves only registered native tool names", () => {
  const plan={subtasks:[{id:"a",model:"m",tool:"searchNasaByFilters",depends_on:[]}]};
  const out=validatePlan(plan,["m"],"m",4,["searchNasaByFilters"]);
  assert.equal(out.subtasks[0].tool,"searchNasaByFilters");
});
