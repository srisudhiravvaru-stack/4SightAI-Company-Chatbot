/**
 * All LLM providers and models in one place (used by index.js and check-models.js).
 *
 * Every provider below speaks the OpenAI chat API, so one SDK covers them. A provider is used
 * only when its key is set in .env:
 *   GROQ_API_KEY        Groq (free tier)
 *   GEMINI_API_KEY      Google Gemini (also needed for embeddings). The free tier has no Pro
 *                       quota (HTTP 429) and Flash is sometimes overloaded (HTTP 503).
 *   NVIDIA_API_KEY      NVIDIA API catalog (keys start with nvapi-), free tier
 *   HF_TOKEN            Hugging Face Inference Providers. Free accounts get NO inference credits
 *                       (HTTP 402) - it works only after buying credits or subscribing to PRO.
 *   EXTRA_API_KEY +     Any other OpenAI-compatible service, for example OpenRouter's free models
 *   EXTRA_BASE_URL +    (https://openrouter.ai/api/v1, model openrouter/free). Optional.
 *   EXTRA_MODEL
 *
 * Optional settings
 *   DISABLED_MODELS=gemini_flash,hf_llama   model keys that must never be used
 *   <X>_MODEL overrides: GROQ_STRONG_MODEL, GROQ_FAST_MODEL, NVIDIA_MODEL, HF_MODEL,
 *                        GEMINI_PRO_MODEL, GEMINI_FLASH_MODEL. Each accepts one ID or several
 *                        separated by commas (candidates, see below).
 *   GEMINI_REASONING_EFFORT=low   less "thinking" for Gemini models, so they answer faster
 *   MODEL_TIMEOUT_MS=20000        one model call is abandoned after this long
 *
 * Candidate IDs: hosted models get retired. A model entry holds a list of candidate IDs; when the
 * provider answers HTTP 404 or 410 (model does not exist / has reached end of life), or HTTP 403
 * from NVIDIA (model not enabled for your account), the next candidate is used, now and for all
 * later calls.
 *
 * The order of ALL_MODELS is also the order in which models are tried as fallbacks.
 */
import "dotenv/config";
import OpenAI from "openai";

export const MODEL_TIMEOUT_MS = Number(process.env.MODEL_TIMEOUT_MS) || 20_000;
const GEMINI_EFFORT = (process.env.GEMINI_REASONING_EFFORT || "").trim();

const PROVIDERS = {
  groq: {
    keyEnv: ["GROQ_API_KEY"],
    baseURL: process.env.GROQ_BASE_URL || "https://api.groq.com/openai/v1",
  },
  gemini: {
    keyEnv: ["GEMINI_API_KEY"],
    baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
  },
  nvidia: {
    keyEnv: ["NVIDIA_API_KEY"],
    baseURL: process.env.NVIDIA_BASE_URL || "https://integrate.api.nvidia.com/v1",
  },
  // OpenRouter is an additional chat provider. It uses the existing OpenAI SDK.
  openrouter: {
    keyEnv: ["OPENROUTER_API_KEY"],
    baseURL: "https://openrouter.ai/api/v1",
    defaultHeaders: {
      ...(process.env.OPENROUTER_HTTP_REFERER
        ? { "HTTP-Referer": process.env.OPENROUTER_HTTP_REFERER }
        : {}),
      "X-OpenRouter-Title": process.env.OPENROUTER_APP_TITLE || "4SightAI",
    },
  },
  huggingface: {
    keyEnv: ["HF_TOKEN", "HUGGINGFACE_API_KEY"],
    baseURL: process.env.HF_BASE_URL || "https://router.huggingface.co/v1",
  },
  // Optional: any OpenAI-compatible service. Needs both a key and a base URL.
  extra: {
    keyEnv: ["EXTRA_API_KEY"],
    baseURL: (process.env.EXTRA_BASE_URL || "").trim(),
  },
};

export const clients = {};
for (const [name, p] of Object.entries(PROVIDERS)) {
  const apiKey = p.keyEnv.map((k) => (process.env[k] || "").trim()).find(Boolean);
  if (apiKey && p.baseURL) {
    clients[name] = new OpenAI({
      apiKey,
      baseURL: p.baseURL,
      ...(p.defaultHeaders ? { defaultHeaders: p.defaultHeaders } : {}),
    });
  }
}

// IDs from the environment variable (comma separated) or the built-in defaults.
function idsFrom(envName, defaults) {
  const fromEnv = (process.env[envName] || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return fromEnv.length ? fromEnv : defaults;
}

// `id` is the candidate currently in use.
function model(provider, ids, description) {
  return {
    provider,
    ids,
    active: 0,
    description,
    get id() {
      return this.ids[this.active];
    },
  };
}

// The planner reads these descriptions when it chooses a model for each step.
export const ALL_MODELS = {
  groq_strong: model(
    "groq",
    idsFrom("GROQ_STRONG_MODEL", ["openai/gpt-oss-120b"]),
    "Strong reasoning, comparisons, recommendations and multi-step answers. Slower than the fast model."
  ),
  groq_fast: model(
    "groq",
    idsFrom("GROQ_FAST_MODEL", ["openai/gpt-oss-20b"]),
    "Very fast. Best for simple lookups, short answers, summaries and formatting."
  ),
  // Keep OpenRouter immediately after Groq in the registry so it is reached early
  // by the orchestrator's existing provider fallback order.
  openrouter_fallback: model(
    "openrouter",
    idsFrom("OPENROUTER_MODEL", ["openrouter/auto"]),
    "Cross-provider fallback for Groq outages, rate limits and temporary provider failures. Model selection and pricing depend on OPENROUTER_MODEL."
  ),
  // NVIDIA retires hosted models from time to time (meta/llama-3.3-70b-instruct ended on
  // 2026-08-26), so several candidates are listed; the first one that exists is used.
  nvidia_llama: model(
    "nvidia",
    idsFrom("NVIDIA_MODEL", [
      "qwen/qwen3-next-80b-a3b-instruct",
      "meta/llama-3.1-70b-instruct",
      "moonshotai/kimi-k2-instruct",
      "openai/gpt-oss-120b",
      "nvidia/llama-3.3-nemotron-super-49b-v1.5",
      "mistralai/mistral-large-3-675b-instruct-2512",
    ]),
    "Dependable general-purpose model. Good for explanations, summaries and friendly customer wording. Medium speed."
  ),
  // Only exists when EXTRA_MODEL is set (together with EXTRA_API_KEY and EXTRA_BASE_URL).
  ...(idsFrom("EXTRA_MODEL", []).length
    ? {
        extra_model: model(
          "extra",
          idsFrom("EXTRA_MODEL", []),
          "Dependable general-purpose model from an additional provider. Good all-rounder; speed varies."
        ),
      }
    : {}),
  hf_llama: model(
    "huggingface",
    idsFrom("HF_MODEL", ["meta-llama/Llama-3.3-70B-Instruct:fastest"]),
    "Dependable general-purpose model served through Hugging Face. Good all-rounder; speed varies by provider."
  ),
  gemini_pro: model(
    "gemini",
    idsFrom("GEMINI_PRO_MODEL", ["gemini-pro-latest"]),
    "Highest-quality reasoning and writing, with a long context window. The slowest model: best for comparisons and for writing the final reply to complex questions."
  ),
  gemini_flash: model(
    "gemini",
    idsFrom("GEMINI_FLASH_MODEL", ["gemini-flash-latest"]),
    "Fast and clear writer with a long context window. Good for summaries and well-structured replies."
  ),
};

const disabled = new Set(
  (process.env.DISABLED_MODELS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
);
export const unknownDisabled = [...disabled].filter(
  (k) => !(k in ALL_MODELS) && k !== "extra_model"
);
export const isDisabled = (key) => disabled.has(key);

/** Models that have a key and are not disabled. */
export const MODELS = Object.fromEntries(
  Object.entries(ALL_MODELS).filter(([key, m]) => clients[m.provider] && !disabled.has(key))
);
if (!Object.keys(MODELS).length) {
  throw new Error(
    "No usable model. Set at least one of GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, NVIDIA_API_KEY, HF_TOKEN " +
      "in .env, and check DISABLED_MODELS."
  );
}

// Some reasoning models put their thinking inside <think> tags; customers must not see it.
const stripThinking = (t) => t.replace(/<think>[\s\S]*?<\/think>/g, "").trim();

async function callOnce(spec, id, system, user, signal, timeout) {
  const body = {
    model: id,
    messages: [
      { role: "system", content: system },
      { role: "user", content: user },
    ],
  };
  if (spec.provider === "gemini" && GEMINI_EFFORT) body.reasoning_effort = GEMINI_EFFORT;
  // No SDK retries: they can wait out a long Retry-After. A failing model is skipped and the
  // next model takes over instead (see callWithFallback in orchestrator.js).
  const resp = await clients[spec.provider].chat.completions.create(body, {
    signal,
    timeout,
    maxRetries: 0,
  });
  const text = stripThinking(resp.choices?.[0]?.message?.content ?? "");
  if (!text) throw new Error("empty response");
  return text;
}

/**
 * One chat completion against any model entry from ALL_MODELS. Returns the reply text.
 * If the provider says the model ID does not exist (404) or is retired (410), the next candidate
 * ID is tried straight away and stays in use.
 */
export async function callSpec(spec, system, user, { signal, timeout = MODEL_TIMEOUT_MS } = {}) {
  for (;;) {
    const id = spec.id;
    try {
      return await callOnce(spec, id, system, user, signal, timeout);
    } catch (err) {
      const status = err?.status;
      // 404/410: the model does not exist or was retired. NVIDIA answers 403 for a model that
      // exists but is not enabled for your account.
      const gone = status === 404 || status === 410 || (spec.provider === "nvidia" && status === 403);
      if (!gone) throw err;
      if (!Array.isArray(spec.ids)) throw err; // a one-off spec (check-models --discover): no other candidates
      if (spec.id !== id) continue; // another call already moved on; retry with the new ID
      if (spec.active >= spec.ids.length - 1) throw err; // no candidates left
      spec.active += 1;
      console.warn(
        `[models] ${spec.provider} model "${id}" is not available (HTTP ${status}); ` +
          `switching to "${spec.id}"`
      );
    }
  }
}

export async function callModel(modelKey, system, user, signal) {
  return callSpec(MODELS[modelKey], system, user, { signal });
}
