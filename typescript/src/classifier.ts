/**
 * LLM fallback classifier, used only when the rules are not confident.
 * Talks plain HTTP so the core package needs no provider SDKs.
 */

import { categoryNames } from "./analyzer.js";
import { requestJson } from "./http.js";
import { OPENROUTER_BASE_URL, type Capability, type ModelSpec } from "./types.js";
import { asInt, own } from "./util.js";

const OPENAI_COMPATIBLE: Record<string, string> = {
  openai: "https://api.openai.com/v1",
  google: "https://generativelanguage.googleapis.com/v1beta/openai",
};

export function apiKeyFor(spec: Pick<ModelSpec, "api_key_env">): string | null {
  let key = process.env[spec.api_key_env];
  if (!key && spec.api_key_env === "GOOGLE_API_KEY") key = process.env.GEMINI_API_KEY;
  return key || null;
}

/** True if we know how to reach this model and its API key is set. */
export function canClassify(spec: ModelSpec): boolean {
  if (!apiKeyFor(spec)) return false;
  return spec.access === "openrouter" || spec.provider === "anthropic" || own(OPENAI_COMPATIBLE, spec.provider) !== undefined || !!spec.base_url;
}

export function buildPrompt(goal: string, task: string): string {
  return (
    "You size up work for an AI agent so the right model can be chosen. " +
    "Reply with one JSON object and nothing else:\n" +
    '{"category": one of ' + JSON.stringify([...categoryNames(), "other"]) + ", " +
    '"complexity": integer 1-5 (1 = trivial lookup or formatting, 3 = typical professional task, ' +
    "5 = hard multi-step reasoning or expert work), " +
    '"needs_tools": boolean, "needs_vision": boolean, "needs_json": boolean}\n\n' +
    `Agent goal: ${goal || "(none)"}\nCurrent task: ${task || "(same as goal)"}`
  );
}

/** Pull the JSON object out of the model's reply and validate it. */
export function parseReply(text: string): { category: string | null; complexity: number; capabilities: Capability[] } {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("classifier reply had no JSON object");
  let data: any;
  try {
    data = JSON.parse(text.slice(start, end + 1));
  } catch (e) {
    throw new Error(`classifier reply was not valid JSON: ${(e as Error).message}`);
  }
  if (typeof data !== "object" || data === null || Array.isArray(data)) throw new Error("classifier reply had no JSON object");
  const complexity = asInt(data.complexity);
  if (complexity === null || complexity < 1 || complexity > 5) throw new Error("classifier reply had no valid complexity");
  const category = typeof data.category === "string" && categoryNames().includes(data.category) ? (data.category as string) : null;
  const capabilities = (["tools", "vision", "json"] as const).filter((c) => data[`needs_${c}`] === true);
  return { category, complexity, capabilities };
}

function post(url: string, headers: Record<string, string>, body: unknown, timeoutSeconds: number): Promise<any> {
  return requestJson(url, { headers, body, timeoutMs: timeoutSeconds * 1000, maxBytes: 1_000_000 });
}

/** Ask `spec` to classify the work. Throws on any failure. */
export async function classifyWithModel(spec: ModelSpec, goal: string, task: string, timeoutSeconds = 15) {
  const key = apiKeyFor(spec);
  if (!key) throw new Error(`$${spec.api_key_env} is not set`);
  const prompt = buildPrompt(goal, task);
  let text: unknown;

  if (spec.access === "direct" && spec.provider === "anthropic" && !spec.base_url) {
    const data = await post(
      "https://api.anthropic.com/v1/messages",
      { "x-api-key": key, "anthropic-version": "2023-06-01" },
      { model: spec.id, max_tokens: 300, messages: [{ role: "user", content: prompt }] },
      timeoutSeconds,
    );
    text = (data.content ?? []).filter((b: any) => b.type === "text").map((b: any) => b.text ?? "").join("");
  } else {
    const base =
      spec.access === "openrouter" ? spec.base_url || OPENROUTER_BASE_URL : spec.base_url || own(OPENAI_COMPATIBLE, spec.provider);
    if (!base) throw new Error(`no known endpoint for provider '${spec.provider}'; set base_url`);
    const data = await post(
      base.replace(/\/+$/, "") + "/chat/completions",
      { Authorization: `Bearer ${key}` },
      { model: spec.id, messages: [{ role: "user", content: prompt }] },
      timeoutSeconds,
    );
    text = data.choices[0].message.content;
  }
  if (typeof text !== "string") throw new Error("classifier reply had no text");
  return parseReply(text);
}
