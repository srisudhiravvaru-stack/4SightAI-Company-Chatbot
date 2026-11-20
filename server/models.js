/**
 * All LLM providers and models in one place (used by index.js and check-models.js).
 *
 * Every provider below speaks the OpenAI chat API, so one SDK covers them. A provider is used
 * only when its key is set in .env:
 *   GROQ_API_KEY        Groq
 *   GEMINI_API_KEY      Google Gemini (also needed for embeddings)
 *   NVIDIA_API_KEY      NVIDIA API catalog (keys start with nvapi-)
 *   HF_TOKEN            Hugging Face Inference Providers (keys start with hf_)
 *
 * Optional settings
 *   DISABLED_MODELS=gemini_flash,hf_llama   model keys that must never be used
 *   <X>_MODEL overrides: GROQ_STRONG_MODEL, GROQ_FAST_MODEL, NVIDIA_MODEL, HF_MODEL,
 *                        GEMINI_PRO_MODEL, GEMINI_FLASH_MODEL
 *   GEMINI_REASONING_EFFORT=low   less "thinking" for Gemini models, so they answer faster
 *   MODEL_TIMEOUT_MS=20000        one model call is abandoned after this long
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
  huggingface: {
    keyEnv: ["HF_TOKEN", "HUGGINGFACE_API_KEY"],
    baseURL: process.env.HF_BASE_URL || "https://router.huggingface.co/v1",
  },
};

export const clients = {};
for (const [name, p] of Object.entries(PROVIDERS)) {
  const apiKey = p.keyEnv.map((k) => (process.env[k] || "").trim()).find(Boolean);
  if (apiKey) clients[name] = new OpenAI({ apiKey, baseURL: p.baseURL });
}

// The planner reads these descriptions when it chooses a model for each step.
export const ALL_MODELS = {
  groq_strong: {
    provider: "groq",
    id: process.env.GROQ_STRONG_MODEL || "openai/gpt-oss-120b",
    description:
      "Strong reasoning, comparisons, recommendations and multi-step answers. Slower than the fast model.",
  },
  groq_fast: {
    provider: "groq",
    id: process.env.GROQ_FAST_MODEL || "openai/gpt-oss-20b",
    description: "Very fast. Best for simple lookups, short answers, summaries and formatting.",
  },
  nvidia_llama: {
    provider: "nvidia",
    id: process.env.NVIDIA_MODEL || "meta/llama-3.3-70b-instruct",
    description:
      "Dependable general-purpose model. Good for explanations, summaries and friendly customer wording. Medium speed.",
  },
  hf_llama: {
    provider: "huggingface",
    id: process.env.HF_MODEL || "meta-llama/Llama-3.3-70B-Instruct:fastest",
    description:
      "Dependable general-purpose model served through Hugging Face. Good all-rounder; speed varies by provider.",
  },
  gemini_pro: {
    provider: "gemini",
    id: process.env.GEMINI_PRO_MODEL || "gemini-pro-latest",
    description:
      "Highest-quality reasoning and writing, with a long context window. The slowest model: best for comparisons and for writing the final reply to complex questions.",
  },
  gemini_flash: {
    provider: "gemini",
    id: process.env.GEMINI_FLASH_MODEL || "gemini-flash-latest",
    description:
      "Fast and clear writer with a long context window. Good for summaries and well-structured replies.",
  },
};

const disabled = new Set(
  (process.env.DISABLED_MODELS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
);
export const unknownDisabled = [...disabled].filter((k) => !(k in ALL_MODELS));
export const isDisabled = (key) => disabled.has(key);

/** Models that have a key and are not disabled. */
export const MODELS = Object.fromEntries(
  Object.entries(ALL_MODELS).filter(([key, m]) => clients[m.provider] && !disabled.has(key))
);
if (!Object.keys(MODELS).length) {
  throw new Error(
    "No usable model. Set at least one of GROQ_API_KEY, GEMINI_API_KEY, NVIDIA_API_KEY, HF_TOKEN " +
      "in .env, and check DISABLED_MODELS."
  );
}

// Some reasoning models put their thinking inside <think> tags; customers must not see it.
const stripThinking = (t) => t.replace(/<think>[\s\S]*?<\/think>/g, "").trim();

/** One chat completion against any model spec from ALL_MODELS. Returns the reply text. */
export async function callSpec(spec, system, user, { signal, timeout = MODEL_TIMEOUT_MS } = {}) {
  const body = {
    model: spec.id,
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

export async function callModel(modelKey, system, user, signal) {
  return callSpec(MODELS[modelKey], system, user, { signal });
}
