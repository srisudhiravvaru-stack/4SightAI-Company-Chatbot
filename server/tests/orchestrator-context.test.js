import test from "node:test";
import assert from "node:assert/strict";
import { compactConversationHistory, boundEvidenceResults } from "../orchestrator.js";

test("conversation history is bounded and normalizes assistant roles", () => {
  const history = [
    { role: "user", content: "Find combustion papers" },
    { role: "bot", content: "I found two papers" },
  ];
  assert.deepEqual(compactConversationHistory(history), [
    { role: "user", content: "Find combustion papers" },
    { role: "assistant", content: "I found two papers" },
  ]);
});

test("conversation history keeps only the requested recent messages", () => {
  const history = Array.from({ length: 12 }, (_, i) => ({
    role: "user",
    content: `message-${i}`,
  }));
  const result = compactConversationHistory(history, 4, 20);
  assert.equal(result.length, 4);
  assert.equal(result[0].content, "message-8");
  assert.equal(result[3].content, "message-11");
});

test("synthesis evidence is capped and reports truncation", () => {
  const result = boundEvidenceResults([
    { id: "t1", title: "NASA paper", output: "x".repeat(10000) },
  ], 1500);
  assert.ok(result.length <= 1500);
  assert.match(result, /Evidence truncated/);
  assert.match(result, /NASA paper/);
});

test("synthesis evidence retains status and task headings", () => {
  const result = boundEvidenceResults([
    { id: "t1", title: "Search", output: "sourceFile: 19720026079.pdf" },
    { id: "t2", title: "Tables", error: "failed", output: "unavailable" },
  ], 5000);
  assert.match(result, /## t1: Search/);
  assert.match(result, /STATUS: COMPLETED/);
  assert.match(result, /## t2: Tables/);
  assert.match(result, /STATUS: FAILED/);
});
