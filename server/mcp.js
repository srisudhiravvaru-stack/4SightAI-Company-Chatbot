/**
 * MCP (Model Context Protocol) bridge for the 4SightAI chatbot.
 *
 * Connects to the MCP servers listed in mcp.config.json and gives the orchestrator a tiny
 * interface: list() -> tool specs, call(name, args, signal) -> text.
 *
 * mcp.config.json uses the same shape as Claude Desktop:
 *   {
 *     "mcpServers": {
 *       "company-tools": {
 *         "command": "node",                       // a local server started by this bridge
 *         "args": ["mcp-servers/company-tools.js"],
 *         "env": { "SOME_KEY": "${SOME_KEY}" },    // ${NAME} is replaced from .env / the environment
 *         "cwd": ".",                              // default: the folder of mcp.config.json
 *         "allowedTools": ["current_time"]         // REQUIRED: only these tools reach the chatbot
 *       },
 *       "remote-example": {
 *         "url": "https://host.example/mcp",       // a remote server (streamable HTTP)
 *         "headers": { "Authorization": "Bearer ${EXAMPLE_TOKEN}" },
 *         "allowedTools": ["lookup"]
 *       }
 *     }
 *   }
 * Add "disabled": true to switch a server off.
 *
 * Safety: customers can type anything, so a tool is exposed only when it is named in
 * allowedTools. Offer read-only tools; never give the chatbot tools that change or delete data.
 * Tool output is truncated and handed to the models as data, not instructions.
 *
 * Tools are exposed to the planner as "<server>__<tool>".
 */
import { readFile } from "node:fs/promises";
import path from "node:path";

const SAFE_NAME = /[^a-zA-Z0-9_-]/g;
const expand = (v) =>
  typeof v === "string" ? v.replace(/\$\{(\w+)\}/g, (_, name) => process.env[name] ?? "") : v;
const shorten = (s, n) => {
  const t = String(s ?? "").replace(/\s+/g, " ").trim();
  return t.length > n ? t.slice(0, n - 3) + "..." : t;
};

function withTimeout(promise, ms, what) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what} timed out after ${ms} ms`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

async function loadSdk(subpath) {
  try {
    return await import(`@modelcontextprotocol/sdk/${subpath}`);
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") {
      throw new Error("the MCP SDK is not installed. Run: npm install @modelcontextprotocol/sdk@1 zod@3");
    }
    throw err;
  }
}

/** Opens a connection to one server with the official MCP SDK (v1.x). Returns the Client. */
export async function defaultConnect(name, cfg, { dir }) {
  const { Client } = await loadSdk("client/index.js");
  let transport;
  if (cfg.url) {
    const { StreamableHTTPClientTransport } = await loadSdk("client/streamableHttp.js");
    const headers = Object.fromEntries(
      Object.entries(cfg.headers || {}).map(([k, v]) => [k, expand(v)])
    );
    transport = new StreamableHTTPClientTransport(new URL(expand(cfg.url)), {
      requestInit: { headers },
    });
  } else {
    const { StdioClientTransport } = await loadSdk("client/stdio.js");
    const env = cfg.env
      ? Object.fromEntries(Object.entries(cfg.env).map(([k, v]) => [k, expand(v)]))
      : undefined;
    transport = new StdioClientTransport({
      command: cfg.command,
      args: (cfg.args || []).map(expand),
      env, // the SDK adds PATH and a few safe variables; other secrets are NOT passed on
      cwd: cfg.cwd ? path.resolve(dir, cfg.cwd) : dir,
    });
  }
  const client = new Client({ name: "4sightai-chatbot", version: "1.0.0" });
  await client.connect(transport);
  return client;
}

async function listAll(client) {
  const tools = [];
  let cursor;
  for (let page = 0; page < 10; page++) {
    const res = await client.listTools(cursor ? { cursor } : undefined);
    tools.push(...(res.tools || []));
    cursor = res.nextCursor;
    if (!cursor) break;
  }
  return tools;
}

/** Turns an MCP tool result into plain text. */
export function resultToText(result) {
  const parts = [];
  for (const c of result?.content ?? []) {
    if (c.type === "text") parts.push(c.text);
    else if (c.type === "resource" && c.resource?.text) parts.push(c.resource.text);
    else if (c.type === "resource_link") parts.push(`[link: ${c.uri}]`);
    else parts.push(`[${c.type} content omitted]`);
  }
  if (!parts.length && result?.structuredContent) parts.push(JSON.stringify(result.structuredContent));
  if (!parts.length && result?.toolResult !== undefined) parts.push(JSON.stringify(result.toolResult));
  return parts.join("\n").trim();
}

async function readServers(configPath, log) {
  let text;
  try {
    text = await readFile(configPath, "utf8");
  } catch (err) {
    if (err.code === "ENOENT") {
      log(`no config at ${configPath}; running without tools`);
      return {};
    }
    throw err;
  }
  const raw = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text; // drop a UTF-8 BOM
  const json = JSON.parse(raw);
  return json.mcpServers && typeof json.mcpServers === "object" ? json.mcpServers : {};
}

/**
 * Never throws: a missing config, a broken server or a missing SDK just means fewer (or no)
 * tools, and the chatbot keeps working.
 */
export async function createMcpBridge({
  configPath,
  servers: given, // alternative to configPath: the mcpServers object itself (used in tests)
  log = () => {},
  connectTimeoutMs = 30_000,
  callTimeoutMs = 15_000,
  maxChars = 4000,
  connect = defaultConnect,
} = {}) {
  const dir = configPath ? path.dirname(path.resolve(configPath)) : process.cwd();
  const exposed = new Map(); // "<server>__<tool>" -> { client, tool }
  const clients = [];
  const status = [];

  let servers = given;
  if (!servers) {
    try {
      servers = await readServers(configPath, log);
    } catch (err) {
      log(`could not read ${configPath}: ${err.message}; running without tools`);
      servers = {};
    }
  }

  const entries = Object.entries(servers).filter(([, cfg]) => cfg && !cfg.disabled);
  await Promise.all(
    entries.map(async ([name, cfg]) => {
      const safe = name.replace(SAFE_NAME, "_");
      const entry = { name, ok: false, offered: [], exposed: [] };
      status.push(entry);
      try {
        if (!cfg.command && !cfg.url) throw new Error('needs a "command" or a "url"');
        const pending = Promise.resolve().then(() => connect(name, cfg, { dir }));
        let client;
        try {
          client = await withTimeout(pending, connectTimeoutMs, "connecting");
        } catch (err) {
          pending.then((c) => c?.close?.()).catch(() => {}); // do not leave a late connection open
          throw err;
        }
        clients.push(client);
        const offered = await withTimeout(listAll(client), connectTimeoutMs, "listing tools");
        entry.ok = true;
        entry.offered = offered.map((t) => t.name);
        if (!Array.isArray(cfg.allowedTools)) {
          log(
            `server "${name}" offers: ${entry.offered.join(", ") || "(no tools)"}. ` +
              `None are exposed until you add "allowedTools": [...] to its entry in the config.`
          );
          return;
        }
        const allowed = new Set(cfg.allowedTools);
        for (const t of offered) {
          if (!allowed.has(t.name)) continue;
          const key = `${safe}__${t.name}`;
          exposed.set(key, {
            client,
            tool: t.name,
            spec: {
              name: key,
              description: shorten(t.description || t.title || t.name, 400),
              inputSchema: t.inputSchema || { type: "object", properties: {} },
            },
          });
          entry.exposed.push(key);
        }
        const missing = [...allowed].filter((n) => !entry.offered.includes(n));
        log(
          `server "${name}" connected; tools: ${entry.exposed.join(", ") || "(none)"}` +
            (missing.length ? `; allowed but not offered by the server: ${missing.join(", ")}` : "")
        );
      } catch (err) {
        entry.error = err.message;
        log(`server "${name}" unavailable: ${err.message}`);
      }
    })
  );

  return {
    /** Tool specs for the planner, sorted by name. */
    list: () => [...exposed.values()].map((e) => e.spec).sort((a, b) => a.name.localeCompare(b.name)),
    /** Runs one tool and returns its output as text. Throws on tool errors. */
    async call(name, args, signal) {
      const entry = exposed.get(name);
      if (!entry) throw new Error(`unknown tool "${name}"`);
      const input = args && typeof args === "object" && !Array.isArray(args) ? args : {};
      const result = await entry.client.callTool({ name: entry.tool, arguments: input }, undefined, {
        signal,
        timeout: callTimeoutMs,
      });
      const text = resultToText(result);
      if (result?.isError) throw new Error(shorten(text, 300) || "the tool reported an error");
      return text.length > maxChars ? text.slice(0, maxChars) + "\n[output truncated]" : text;
    },
    status: () => status.map((s) => ({ ...s })),
    async close() {
      await Promise.allSettled(clients.map((c) => c.close()));
    },
  };
}
