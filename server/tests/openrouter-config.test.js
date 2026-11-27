import test from "node:test";
import assert from "node:assert/strict";
import { ALL_MODELS, MODELS, clients } from "../models.js";

test("OpenRouter is registered as a separate fallback provider", () => {
  assert.equal(ALL_MODELS.openrouter_fallback.provider, "openrouter");
  assert.equal(ALL_MODELS.openrouter_fallback.id, process.env.OPENROUTER_MODEL || "openrouter/auto");
});

test("OpenRouter activates only when OPENROUTER_API_KEY is configured", () => {
  if ((process.env.OPENROUTER_API_KEY || "").trim()) {
    assert.ok(MODELS.openrouter_fallback, "OpenRouter model should be enabled");
    assert.ok(clients.openrouter, "OpenRouter client should be initialized");
  } else {
    assert.equal(MODELS.openrouter_fallback, undefined);
    assert.equal(clients.openrouter, undefined);
  }
});

test("Groq remains ahead of OpenRouter in fallback registry order", () => {
  const keys = Object.keys(ALL_MODELS);
  assert.ok(keys.indexOf("groq_strong") < keys.indexOf("openrouter_fallback"));
  assert.ok(keys.indexOf("groq_fast") < keys.indexOf("openrouter_fallback"));
});
