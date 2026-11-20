// A small MCP server (stdio) with two read-only tools for the chatbot.
// It is started by the chatbot through mcp.config.json; you do not run it yourself.
//
// stdout belongs to the MCP protocol: print diagnostics with console.error only.
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { currentTime, calculate } from "./tools-lib.js";

const server = new McpServer({ name: "company-tools", version: "1.0.0" });

const ok = (text) => ({ content: [{ type: "text", text }] });
const fail = (text) => ({ content: [{ type: "text", text }], isError: true });

server.registerTool(
  "current_time",
  {
    description:
      "Current date, weekday and time in a timezone. Use it for questions such as whether the " +
      "company is open right now. Defaults to Asia/Kolkata (IST), the company's timezone.",
    inputSchema: {
      timezone: z.string().optional().describe("IANA timezone name, for example Asia/Kolkata"),
    },
  },
  async ({ timezone }) => {
    try {
      return ok(currentTime(timezone));
    } catch (err) {
      return fail(err.message);
    }
  }
);

server.registerTool(
  "calculate",
  {
    description:
      "Evaluate an arithmetic expression exactly. Use it for totals such as price x seats x " +
      "months. Supports + - * / % ^ and parentheses; digits only, no currency symbols or words.",
    inputSchema: {
      expression: z.string().describe("For example 49999*5*12"),
    },
  },
  async ({ expression }) => {
    try {
      return ok(calculate(expression));
    } catch (err) {
      return fail(err.message);
    }
  }
);

await server.connect(new StdioServerTransport());
console.error("company-tools MCP server running on stdio");
