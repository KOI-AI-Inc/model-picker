#!/usr/bin/env node
/** MCP server exposing the picker as tools. Run: model-picker-mcp --config model-picker.yaml */

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { ModelPicker } from "./picker.js";

const flag = process.argv.indexOf("--config");
const picker = ModelPicker.fromFile(flag >= 0 ? process.argv[flag + 1] : null);
const server = new McpServer({ name: "model-picker", version: "0.1.0" });

async function reply(run: () => Promise<unknown>) {
  try {
    return { content: [{ type: "text" as const, text: JSON.stringify(await run(), null, 2) }] };
  } catch (e) {
    return { content: [{ type: "text" as const, text: `error: ${(e as Error).message}` }], isError: true };
  }
}

server.registerTool(
  "pick_model",
  {
    description:
      "Pick the most cost-efficient allowed model that is good enough for the work. " +
      "Returns the model id to use, how to reach it, the reason, and fallbacks.",
    inputSchema: {
      goal: z.string().optional().describe("What the agent is for overall"),
      task: z.string().optional().describe("The specific step, if picking per task"),
      complexity: z.string().optional().describe('"low" / "medium" / "high" or "1"-"5", if already known'),
      needs: z.array(z.enum(["tools", "vision", "json"])).optional().describe("Capabilities the model must have"),
      input_tokens: z.number().int().nonnegative().optional().describe("Expected input tokens of one call"),
      output_tokens: z.number().int().nonnegative().optional().describe("Expected output tokens of one call"),
      min_quality: z.number().int().min(1).max(5).optional().describe("Quality-tier floor, 1-5"),
    },
  },
  (args) => reply(() => picker.pick(args)),
);

server.registerTool(
  "list_models",
  { description: "List the organization's allowed models with quality tiers and current prices.", inputSchema: {} },
  () => reply(async () => ({ models: await picker.listModels() })),
);

await server.connect(new StdioServerTransport());
