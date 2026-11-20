// Shows which MCP servers connect and which of their tools the chatbot can use.
//   node check-mcp.js
// Uses mcp.config.json (or the file named in MCP_CONFIG).
import "dotenv/config";
import { fileURLToPath } from "node:url";
import { createMcpBridge } from "./mcp.js";

const configPath =
  process.env.MCP_CONFIG || fileURLToPath(new URL("./mcp.config.json", import.meta.url));
console.log(`Config: ${configPath}\n`);

const mcp = await createMcpBridge({ configPath, log: (m) => console.log(`[mcp] ${m}`) });

console.log("");
const status = mcp.status();
if (!status.length) console.log("No MCP servers are configured (or all are disabled).");
for (const s of status) {
  console.log(`${s.ok ? "OK  " : "FAIL"}  ${s.name}${s.error ? `  -  ${s.error}` : ""}`);
  if (s.ok) {
    console.log(`      offered by the server: ${s.offered.join(", ") || "(none)"}`);
    console.log(`      exposed to the chatbot: ${s.exposed.join(", ") || "(none - add allowedTools)"}`);
  }
}
console.log(`\nTools the planner can use: ${mcp.list().map((t) => t.name).join(", ") || "none"}`);
await mcp.close();
process.exit(0);
