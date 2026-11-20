// Checks which models actually work with your keys, and how fast they answer.
//
//   node check-models.js            send a tiny test message to every model with a key
//   node check-models.js --list     list the model IDs each provider offers
//   node check-models.js --list pro only IDs containing "pro" (case-insensitive)
//
// Run it after changing keys or model IDs in .env. Read the result like this:
//   OK    the model works; the time is how long one short answer took
//   FAIL  HTTP 429 = no quota (rate limit, or a paid-only model); 404 = wrong model ID;
//         401/403 = wrong key or missing permission; "timed out" = too slow
import { GoogleGenAI } from "@google/genai";
import { ALL_MODELS, MODELS, clients, callSpec, isDisabled, unknownDisabled } from "./models.js";

const args = process.argv.slice(2);
const TEST_TIMEOUT_MS = Number(process.env.CHECK_TIMEOUT_MS) || 45_000;

function why(err) {
  const status = err?.status ? `HTTP ${err.status}  ` : "";
  return status + String(err?.message || err).replace(/\s+/g, " ").slice(0, 160);
}

async function listModels(filter) {
  for (const [provider, client] of Object.entries(clients)) {
    try {
      const page = await client.models.list();
      const ids = (page.data ?? [])
        .map((m) => String(m.id).replace(/^models\//, ""))
        .filter((id) => !filter || id.toLowerCase().includes(filter.toLowerCase()))
        .sort();
      console.log(`\n[${provider}] ${ids.length} model(s)${filter ? ` matching "${filter}"` : ""}`);
      for (const id of ids) console.log("  " + id);
    } catch (err) {
      console.log(`\n[${provider}] could not list models: ${why(err)}`);
    }
  }
}

async function ping(key, spec) {
  const started = Date.now();
  try {
    const text = await callSpec(spec, "You are a connectivity test.", "Reply with the single word OK.", {
      timeout: TEST_TIMEOUT_MS,
    });
    return { key, spec, ok: true, ms: Date.now() - started, text };
  } catch (err) {
    return { key, spec, ok: false, ms: Date.now() - started, error: why(err) };
  }
}

async function testModels() {
  const entries = Object.entries(ALL_MODELS).filter(([, m]) => clients[m.provider]);
  console.log(`Testing ${entries.length} model(s) (up to ${TEST_TIMEOUT_MS / 1000} s each)...\n`);
  const rows = await Promise.all(entries.map(([key, spec]) => ping(key, spec)));
  for (const r of rows) {
    const flag = isDisabled(r.key) ? "  [disabled in .env]" : "";
    const head = `${r.key.padEnd(14)} ${r.spec.id}`;
    console.log(
      r.ok
        ? `OK    ${head}  ${r.ms} ms${flag}`
        : `FAIL  ${head}  after ${r.ms} ms: ${r.error}${flag}`
    );
  }

  if (process.env.GEMINI_API_KEY) {
    const model = process.env.EMBED_MODEL || "gemini-embedding-001";
    const started = Date.now();
    try {
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
      const r = await ai.models.embedContent({ model, contents: "test" });
      console.log(`OK    embeddings     ${model}  ${Date.now() - started} ms (${r.embeddings[0].values.length} dimensions)`);
    } catch (err) {
      console.log(`FAIL  embeddings     ${model}  after ${Date.now() - started} ms: ${why(err)}`);
    }
  }

  const missing = Object.entries(ALL_MODELS).filter(([, m]) => !clients[m.provider]);
  if (missing.length) {
    console.log(`\nNo key set, skipped: ${missing.map(([k]) => k).join(", ")}`);
  }
  if (unknownDisabled.length) {
    console.log(`\nDISABLED_MODELS names that do not exist: ${unknownDisabled.join(", ")}`);
  }
  const working = rows.filter((r) => r.ok && r.key in MODELS).map((r) => r.key);
  console.log(`\nThe chatbot will use: ${Object.keys(MODELS).join(", ")}`);
  console.log(`Working right now:    ${working.join(", ") || "(none)"}`);
}

if (args[0] === "--list") await listModels(args[1]);
else await testModels();
