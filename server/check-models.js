// Checks which models actually work with your keys, and how fast they answer.
//
//   node check-models.js                         test every model that has a key
//   node check-models.js --list [text]           list the model IDs each provider offers
//   node check-models.js --discover [provider]   find models that really answer on YOUR keys
//        --apply                                 write the result into .env (a backup is kept)
//        --max 20                                test up to 20 models per provider (default 12)
//   provider = nvidia | gemini | huggingface (default: all of them)
//
// Read the result like this:
//   OK    the model works; the time is how long one short answer took
//   FAIL  the reason is printed next to it (no credits, retired, not enabled for your account,
//         no quota, overloaded, too slow)
import { readFile, writeFile, copyFile, access } from "node:fs/promises";
import path from "node:path";
import { GoogleGenAI } from "@google/genai";
import {
  ALL_MODELS,
  MODELS,
  MODEL_TIMEOUT_MS,
  clients,
  callSpec,
  isDisabled,
  unknownDisabled,
} from "./models.js";
import {
  chatCandidates,
  explain,
  nextDisabled,
  pickBest,
  runPings,
  setEnvValues,
  tally,
} from "./discover.js";

const args = process.argv.slice(2);
const has = (name) => args.includes(name);
const valueOf = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const positional = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--max");
const TEST_TIMEOUT_MS = Number(process.env.CHECK_TIMEOUT_MS) || 45_000;

const why = (err) =>
  (err?.status ? `HTTP ${err.status}  ` : "") + String(err?.message || err).replace(/\s+/g, " ").slice(0, 160);
const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;

async function listIds(provider) {
  const page = await clients[provider].models.list();
  return (page.data ?? []).map((m) => String(m.id).replace(/^models\//, ""));
}

async function ping(spec, timeout) {
  const started = Date.now();
  try {
    await callSpec(spec, "You are a connectivity test.", "Reply with the single word OK.", { timeout });
    return { id: spec.id, ok: true, ms: Date.now() - started };
  } catch (err) {
    return { id: spec.id, ok: false, ms: Date.now() - started, status: err?.status, error: explain(err) };
  }
}

// ---------------------------------------------------------------------------
// --list
// ---------------------------------------------------------------------------
async function listModels(filter) {
  for (const [provider, client] of Object.entries(clients)) {
    try {
      const ids = (await listIds(provider))
        .filter((id) => !filter || id.toLowerCase().includes(filter.toLowerCase()))
        .sort();
      console.log(`\n[${provider}] ${ids.length} model(s)${filter ? ` matching "${filter}"` : ""}`);
      for (const id of ids) console.log("  " + id);
    } catch (err) {
      console.log(`\n[${provider}] could not list models: ${why(err)}`);
    }
  }
}

// ---------------------------------------------------------------------------
// default: test the configured models
// ---------------------------------------------------------------------------
async function testModels() {
  const entries = Object.entries(ALL_MODELS).filter(([, m]) => clients[m.provider]);
  console.log(`Testing ${entries.length} model(s) (up to ${TEST_TIMEOUT_MS / 1000} s each)...\n`);
  const rows = await Promise.all(
    entries.map(async ([key, spec]) => ({ key, spec, ...(await ping(spec, TEST_TIMEOUT_MS)) }))
  );
  for (const r of rows) {
    const flag = isDisabled(r.key) ? "  [disabled in .env]" : "";
    const head = `${r.key.padEnd(14)} ${r.spec.id}`;
    console.log(r.ok ? `OK    ${head}  ${r.ms} ms${flag}` : `FAIL  ${head}  after ${r.ms} ms: ${r.error}${flag}`);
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
  if (missing.length) console.log(`\nNo key set, skipped: ${missing.map(([k]) => k).join(", ")}`);
  if (unknownDisabled.length) console.log(`\nDISABLED_MODELS names that do not exist: ${unknownDisabled.join(", ")}`);
  const working = rows.filter((r) => r.ok && r.key in MODELS).map((r) => r.key);
  console.log(`\nThe chatbot will use: ${Object.keys(MODELS).join(", ")}`);
  console.log(`Working right now:    ${working.join(", ") || "(none)"}`);
  if (rows.some((r) => !r.ok)) {
    console.log("\nTo find models that DO work on your keys, run: node check-models.js --discover");
  }
}

// ---------------------------------------------------------------------------
// --discover
// ---------------------------------------------------------------------------
async function discover() {
  const scope = (positional[0] || "").toLowerCase().replace(/^hf$/, "huggingface");
  const max = Number(valueOf("--max")) || 12;
  const wants = (p) => (!scope || scope === p) && clients[p];
  const timeout = MODEL_TIMEOUT_MS; // the chatbot gives up after this long, so slower = unusable
  const updates = {};
  const tested = {};
  const show = (r) =>
    console.log(r.ok ? `  OK    ${r.id}  ${seconds(r.ms)}` : `  FAIL  ${r.id}  ${r.error}  (${seconds(r.ms)})`);
  const check = (provider, id) => ping({ provider, id }, timeout);

  console.log(
    `Testing real calls (a few tokens each). An answer slower than ${timeout / 1000} s counts as a failure,\n` +
      `because the chatbot gives up after that.`
  );

  if (wants("nvidia")) {
    console.log("\n== NVIDIA ==");
    let ids = [];
    let listed = true;
    try {
      ids = await listIds("nvidia");
      console.log(`The catalog lists ${ids.length} models. Testing up to ${max} chat models:`);
    } catch (err) {
      listed = false;
      console.log(`Could not read the catalog (${why(err)}). Testing known IDs only:`);
    }
    const cands = chatCandidates("nvidia", ids, { current: [ALL_MODELS.nvidia_llama.id], max, assumeLive: !listed });
    const results = await runPings(cands, (id) => check("nvidia", id), { onResult: show });
    const best = pickBest(results, cands);
    tested.nvidia_llama = Boolean(best);
    if (best) {
      updates.NVIDIA_MODEL = best.id;
      console.log(`Best for the chatbot: ${best.id}`);
    } else {
      console.log(`No NVIDIA model answered (${tally(results)}). Try --max 30 for more, or leave NVIDIA disabled.`);
    }
  }

  if (wants("gemini")) {
    console.log("\n== Gemini ==");
    const pro = await check("gemini", ALL_MODELS.gemini_pro.id);
    show(pro);
    tested.gemini_pro = pro.ok;
    if (!pro.ok && pro.status === 429) console.log("  (Pro has no quota on this key. It needs billing on the Google project.)");

    let ids = [];
    let listed = true;
    try {
      ids = (await listIds("gemini")).filter((id) => /^gemini-.*(flash|lite)/i.test(id));
    } catch (err) {
      listed = false;
      console.log(`Could not read the catalog (${why(err)}).`);
    }
    console.log("Fast models:");
    const cands = chatCandidates("gemini", ids, {
      current: [ALL_MODELS.gemini_flash.id],
      max: Math.min(max, 8),
      assumeLive: !listed,
    });
    const results = await runPings(cands, (id) => check("gemini", id), { onResult: show });
    const best = pickBest(results, cands);
    tested.gemini_flash = Boolean(best);
    if (best) {
      updates.GEMINI_FLASH_MODEL = best.id;
      console.log(`Best fast Gemini model: ${best.id}`);
    } else {
      console.log(`No fast Gemini model answered (${tally(results)}). It may be a temporary overload; try again later.`);
    }
  }

  if (wants("huggingface")) {
    console.log("\n== Hugging Face ==");
    const r = await check("huggingface", ALL_MODELS.hf_llama.id);
    show(r);
    tested.hf_llama = r.ok;
    if (r.status === 402) {
      console.log(
        "  Your token is fine. Hugging Face no longer includes any free inference credits for free accounts\n" +
          "  (its pricing page lists \"None\"), so chat models there need pre-paid credits or a PRO\n" +
          "  subscription. The chatbot leaves it off."
      );
    }
  }

  if (!Object.keys(tested).length) {
    console.log("\nNothing to test: no provider with a key matches" + (scope ? ` "${scope}".` : "."));
    return;
  }

  const current = (process.env.DISABLED_MODELS || "").split(",").map((s) => s.trim()).filter(Boolean);
  updates.DISABLED_MODELS = nextDisabled(current, tested).join(",");
  console.log("\n== Lines for your .env ==");
  for (const [k, v] of Object.entries(updates)) console.log(`${k}=${v}`);

  if (has("--apply")) await applyToEnv(updates);
  else console.log("\nAdd --apply to write these lines into .env for you (a backup is kept).");
  console.log("Then run: node check-models.js   and   node index.js");
}

async function applyToEnv(updates) {
  const file = path.resolve(process.cwd(), ".env");
  let text;
  try {
    text = await readFile(file, "utf8");
  } catch {
    console.log(`\nNo .env found in ${process.cwd()}. Run this inside the server folder, or add the lines yourself.`);
    return;
  }
  const backup = file + ".before-discover";
  try {
    await access(backup);
  } catch {
    await copyFile(file, backup);
    console.log("\nBacked up .env to .env.before-discover");
  }
  await writeFile(file, setEnvValues(text, updates), "utf8");
  console.log(`Updated ${file}: ${Object.keys(updates).join(", ")}`);
}

if (has("--list")) await listModels(positional[0]);
else if (has("--discover")) await discover();
else await testModels();
