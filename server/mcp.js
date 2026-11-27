
import { readFile } from "node:fs/promises";
import path from "node:path";

const SAFE_NAME = /[^a-zA-Z0-9_-]/g;

const expand = value =>
  typeof value === "string"
    ? value.replace(/\$\{(\w+)\}/g, (_, name) => process.env[name] ?? "")
    : value;

const shorten = (value, maxLength) => {
  const text = String(value ?? "")
    .replace(/\s+/g, " ")
    .trim();

  return text.length > maxLength
    ? text.slice(0, maxLength - 3) + "..."
    : text;
};

function withTimeout(promise, ms, description) {
  let timer;

  const timeout = new Promise((_, reject) => {
    timer = setTimeout(
      () => reject(
        new Error(`${description} timed out after ${ms} ms`)
      ),
      ms
    );
  });

  return Promise.race([promise, timeout]).finally(
    () => clearTimeout(timer)
  );
}

async function loadSdk(subpath) {
  try {
    return await import(
      `@modelcontextprotocol/sdk/${subpath}`
    );
  } catch (error) {
    if (error?.code === "ERR_MODULE_NOT_FOUND") {
      throw new Error(
        "MCP SDK is missing. Run: npm install @modelcontextprotocol/sdk@1 zod@3"
      );
    }

    throw error;
  }
}

export async function defaultConnect(name, cfg, { dir }) {
  const { Client } = await loadSdk("client/index.js");

  let transport;

  if (cfg.url) {
    const {
      StreamableHTTPClientTransport,
    } = await loadSdk("client/streamableHttp.js");

    const headers = Object.fromEntries(
      Object.entries(cfg.headers || {}).map(
        ([key, value]) => [key, expand(value)]
      )
    );

    transport = new StreamableHTTPClientTransport(
      new URL(expand(cfg.url)),
      {
        requestInit: { headers },
      }
    );
  } else {
    const {
      StdioClientTransport,
    } = await loadSdk("client/stdio.js");

    const env = cfg.env
      ? Object.fromEntries(
          Object.entries(cfg.env).map(
            ([key, value]) => [key, expand(value)]
          )
        )
      : undefined;

    transport = new StdioClientTransport({
      command: cfg.command,
      args: (cfg.args || []).map(expand),
      env,
      cwd: cfg.cwd
        ? path.resolve(dir, cfg.cwd)
        : dir,
    });
  }

  const client = new Client(
    {
      name: "4sightai-chatbot",
      version: "1.0.0",
    }
  );

  await client.connect(transport);

  return client;
}

async function listAll(client) {
  const allTools = [];

  let cursor;

  for (let page = 0; page < 10; page++) {
    const response = await client.listTools(
      cursor ? { cursor } : undefined
    );

    allTools.push(...(response.tools || []));

    cursor = response.nextCursor;

    if (!cursor) break;
  }

  return allTools;
}

export function resultToText(result) {
  const parts = [];

  for (const item of result?.content ?? []) {
    if (item.type === "text") {
      parts.push(item.text);
    } else if (
      item.type === "resource" &&
      item.resource?.text
    ) {
      parts.push(item.resource.text);
    } else if (item.type === "resource_link") {
      parts.push(`[link: ${item.uri}]`);
    } else {
      parts.push(`[${item.type} content omitted]`);
    }
  }

  if (
    !parts.length &&
    result?.structuredContent
  ) {
    parts.push(
      JSON.stringify(result.structuredContent)
    );
  }

  if (
    !parts.length &&
    result?.toolResult !== undefined
  ) {
    parts.push(JSON.stringify(result.toolResult));
  }

  return parts.join("\n").trim();
}

async function readServers(configPath, log) {
  let text;

  try {
    text = await readFile(configPath, "utf8");
  } catch (error) {
    if (error.code === "ENOENT") {
      log(`No MCP config at ${configPath}; running without tools.`);
      return {};
    }

    throw error;
  }

  const raw =
    text.charCodeAt(0) === 0xfeff
      ? text.slice(1)
      : text;

  const json = JSON.parse(raw);

  return (
    json.mcpServers &&
    typeof json.mcpServers === "object"
  )
    ? json.mcpServers
    : {};
}

export async function createMcpBridge({
  configPath,
  servers: given,
  log = () => {},
  connectTimeoutMs = 30_000,
  callTimeoutMs = 15_000,
  maxChars = 12000,
  connect = defaultConnect,
} = {}) {
  const dir = configPath
    ? path.dirname(path.resolve(configPath))
    : process.cwd();

  const exposed = new Map();
  const clients = [];
  const status = [];

  let servers = given;

  if (!servers) {
    try {
      servers = await readServers(configPath, log);
    } catch (error) {
      log(
        `Could not read ${configPath}: ${error.message}; running without tools`
      );

      servers = {};
    }
  }

  const entries = Object.entries(servers).filter(
    ([, config]) => config && !config.disabled
  );

  await Promise.all(
    entries.map(async ([name, config]) => {
      const safeName = name.replace(SAFE_NAME, "_");

      const entry = {
        name,
        ok: false,
        offered: [],
        exposed: [],
      };

      status.push(entry);

      try {
        if (!config.command && !config.url) {
          throw new Error(
            'MCP server needs a "command" or a "url"'
          );
        }

        const pending = Promise.resolve().then(
          () => connect(name, config, { dir })
        );

        let client;

        try {
          client = await withTimeout(
            pending,
            connectTimeoutMs,
            "connecting"
          );
        } catch (error) {
          pending
            .then(c => c?.close?.())
            .catch(() => {});

          throw error;
        }

        clients.push(client);

        const offered = await withTimeout(
          listAll(client),
          connectTimeoutMs,
          "listing tools"
        );

        entry.ok = true;

        entry.offered = offered.map(
          tool => tool.name
        );

        if (!Array.isArray(config.allowedTools)) {
          log(
            `Server "${name}" offers: ` +
            `${entry.offered.join(", ") || "(no tools)"}. ` +
            "None exposed until allowedTools is configured."
          );

          return;
        }

        const allowed = new Set(config.allowedTools);

        for (const tool of offered) {
          if (!allowed.has(tool.name)) continue;

          const key =
            `${safeName}__${tool.name}`;

          exposed.set(key, {
            client,
            tool: tool.name,
            spec: {
              name: key,
              description: shorten(
                tool.description ||
                tool.title ||
                tool.name,
                400
              ),
              inputSchema:
                tool.inputSchema ||
                {
                  type: "object",
                  properties: {},
                },
            },
          });

          entry.exposed.push(key);
        }

        const missing = [...allowed].filter(
          name => !entry.offered.includes(name)
        );

        log(
          `Server "${name}" connected; tools: ` +
          `${entry.exposed.join(", ") || "(none)"}` +
          (missing.length
            ? `; allowed but not offered: ${missing.join(", ")}`
            : "")
        );
      } catch (error) {
        entry.error = error.message;

        log(
          `Server "${name}" unavailable: ${error.message}`
        );
      }
    })
  );

  return {
    list: () =>
      [...exposed.values()]
        .map(entry => entry.spec)
        .sort((a, b) => a.name.localeCompare(b.name)),

    async call(name, args, signal) {
      const entry = exposed.get(name);

      if (!entry) {
        throw new Error(`Unknown MCP tool "${name}"`);
      }

      const input =
        args &&
        typeof args === "object" &&
        !Array.isArray(args)
          ? args
          : {};

      const result = await entry.client.callTool(
        {
          name: entry.tool,
          arguments: input,
        },
        undefined,
        {
          signal,
          timeout: callTimeoutMs,
        }
      );

      const output = resultToText(result);

      if (result?.isError) {
        throw new Error(
          shorten(output, 500) ||
          "MCP tool reported an error"
        );
      }

      return output.length > maxChars
        ? output.slice(0, maxChars) +
          "\n[output truncated]"
        : output;
    },

    status: () =>
      status.map(entry => ({ ...entry })),

    async close() {
      await Promise.allSettled(
        clients.map(client => client.close())
      );
    },
  };
}
