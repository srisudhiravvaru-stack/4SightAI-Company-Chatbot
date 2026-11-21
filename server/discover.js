// Helpers for "node check-models.js --discover". No dependencies.
// A provider's catalog lists many models that your key cannot actually call (retired, not
// enabled for your account, or overloaded). These helpers pick candidates, test them, and
// choose one that really answers.

// Chat models worth trying first, best first. Only IDs that appear in the provider's live
// catalog are tested, so entries that no longer exist cost nothing.
export const PREFERRED = {
  nvidia: [
    "openai/gpt-oss-120b",
    "qwen/qwen3-next-80b-a3b-instruct",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5",
    "mistralai/mistral-nemotron",
    "deepseek-ai/deepseek-v4-flash",
    "moonshotai/kimi-k2-instruct",
    "openai/gpt-oss-20b",
    "nvidia/nemotron-3-nano-30b-a3b",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.1-8b-instruct",
    "z-ai/glm-5.3-flash",
    "microsoft/phi-4-mini-instruct",
  ],
  gemini: [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
    "gemini-2.0-flash",
  ],
};

// IDs that are not plain text-chat models (embeddings, safety, vision, speech, science...).
const NON_CHAT =
  /embed|rerank|retriev|guard|safety|reward|clip|vila|neva|kosmos|fuyu|paligemma|llava|vision|[-/]vl[-/]|flux|diffusion|stable-|cosmos|parakeet|canary|riva|whisper|tts|gliner|usdcode|deplot|topic-control|jailbreak|translate|image|audio|speech|molmim|diffdock|esm\d|alphafold|genmol|proteina|bge-|arctic-embed|baai|snowflake|embedqa|nv-embed|live|robotics|computer-use|native/i;

export const looksLikeChat = (id) => !NON_CHAT.test(id);

/**
 * Ordered list of model IDs to test: the ones you have configured, then the preferred ones, then
 * other chat-looking IDs from the live catalog. `assumeLive` skips the catalog check (used when
 * the catalog could not be read).
 */
export function chatCandidates(provider, ids, { current = [], max = 12, assumeLive = false } = {}) {
  const live = new Set(ids);
  const ordered = [];
  const add = (id, mustBeLive) => {
    if (!id || ordered.includes(id)) return;
    if (mustBeLive && !assumeLive && !live.has(id)) return;
    ordered.push(id);
  };
  current.forEach((id) => add(id, false)); // always test what is configured now
  (PREFERRED[provider] || []).forEach((id) => add(id, true));
  const rank = (id) =>
    /preview|exp/i.test(id) ? 2 : /instruct|chat|-it$|gpt-oss|nemotron|flash/i.test(id) ? 0 : 1;
  ids
    .filter(looksLikeChat)
    .sort((a, b) => rank(a) - rank(b) || a.localeCompare(b))
    .forEach((id) => add(id, true));
  return ordered.slice(0, Math.max(1, max));
}

/**
 * The first working model in priority order, unless it is slow (over 10 s); then the fastest
 * working one. Returns null when nothing worked.
 */
export function pickBest(results, priority = []) {
  const ok = results.filter((r) => r && r.ok);
  if (!ok.length) return null;
  const rankOf = (id) => {
    const i = priority.indexOf(id);
    return i === -1 ? 999 : i;
  };
  const quick = ok.filter((r) => r.ms <= 10_000).sort((a, b) => rankOf(a.id) - rankOf(b.id) || a.ms - b.ms);
  return quick[0] ?? [...ok].sort((a, b) => a.ms - b.ms)[0];
}

/** Runs ping(id) for every id, a few at a time (providers limit requests per minute). */
export async function runPings(ids, ping, { concurrency = 4, onResult } = {}) {
  const results = new Array(ids.length);
  let next = 0;
  async function worker() {
    while (next < ids.length) {
      const i = next++;
      results[i] = await ping(ids[i]);
      onResult?.(results[i]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, ids.length) }, worker));
  return results;
}

/** Plain-language reason for a failed call. */
export function explain(err) {
  const status = err?.status;
  const msg = String(err?.message || err).replace(/\s+/g, " ");
  const label =
    status === 402 ? "no credits: this provider wants payment for this model"
    : status === 410 ? "retired by the provider"
    : status === 404 ? "not available to your account (or the ID is wrong)"
    : status === 401 || status === 403
      ? "key rejected, or this model is not enabled for your account (NVIDIA: open its page on build.nvidia.com and click Try API)"
    : status === 429 ? "no quota left, or rate limited"
    : status >= 500 ? "provider overloaded or down"
    : /timed out|timeout|abort/i.test(msg) ? "too slow: no answer in time"
    : status === 400 ? "request rejected (not a chat model, or an unsupported setting)"
    : "";
  const code = status ? `HTTP ${status}` : "";
  const detail = label ? "" : msg.slice(0, 120);
  return [code, label, detail].filter(Boolean).join("  ");
}

/** "404 x5, 410 x1" style summary of failed results. */
export function tally(results) {
  const counts = new Map();
  for (const r of results) {
    if (!r || r.ok) continue;
    const k = r.status ? `HTTP ${r.status}` : "timeout/other";
    counts.set(k, (counts.get(k) || 0) + 1);
  }
  return [...counts].map(([k, n]) => `${k} x${n}`).join(", ");
}

/** New DISABLED_MODELS list: models that worked are enabled, models that failed are disabled. */
export function nextDisabled(currentList, tested) {
  const set = new Set(currentList);
  for (const [key, ok] of Object.entries(tested)) {
    if (ok) set.delete(key);
    else set.add(key);
  }
  return [...set];
}

/** Sets KEY=value lines in .env text (replacing an existing line, or appending). */
export function setEnvValues(text, updates) {
  const newline = text.includes("\r\n") ? "\r\n" : "\n";
  let out = text;
  for (const [key, value] of Object.entries(updates)) {
    const re = new RegExp(`^[ \\t]*${key}[ \\t]*=.*$`, "m");
    const line = `${key}=${value}`;
    if (re.test(out)) out = out.replace(re, () => line);
    else out += (out === "" || out.endsWith("\n") ? "" : newline) + line + newline;
  }
  return out;
}
