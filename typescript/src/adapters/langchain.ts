/** LangChain.js / LangGraph.js adapter. Needs `langchain` plus the provider package you use. */

import type { Decision } from "../types.js";
import { openaiClientOptions } from "./index.js";

const PROVIDERS: Record<string, string> = { google: "google-genai" };

/** Build a LangChain chat model for the picked model. Extra fields go to the model. */
export async function toLangChain(decision: Decision, fields: Record<string, unknown> = {}): Promise<any> {
  if (decision.access === "openrouter" || decision.base_url) {
    const { ChatOpenAI } = await import("@langchain/openai" as string);
    const { apiKey, baseURL } = openaiClientOptions(decision);
    return new ChatOpenAI({ model: decision.model, apiKey: apiKey ?? undefined, configuration: { baseURL }, ...fields });
  }
  const { initChatModel } = await import("langchain/chat_models/universal" as string);
  return initChatModel(decision.model, { modelProvider: PROVIDERS[decision.provider] ?? decision.provider, ...fields });
}
