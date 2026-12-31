/** Turn a Decision into what a framework needs. Each framework is an optional dependency. */

import { apiKeyFor } from "../classifier.js";
import { OPENROUTER_BASE_URL, type Decision } from "../types.js";

export function apiKey(decision: Decision): string | null {
  return apiKeyFor(decision);
}

/** The provider-prefixed id LiteLLM-style routers expect. */
export function litellmModelId(decision: Decision): string {
  if (decision.access === "openrouter") return `openrouter/${decision.model}`;
  if (decision.base_url) return `openai/${decision.model}`; // self-hosted or other OpenAI-compatible endpoint
  return `${decision.provider === "google" ? "gemini" : decision.provider}/${decision.model}`;
}

/** Options for any OpenAI-compatible client: new OpenAI(opts), then model: decision.model. */
export function openaiClientOptions(decision: Decision): { apiKey: string | null; baseURL?: string } {
  const base = decision.access === "openrouter" ? decision.base_url || OPENROUTER_BASE_URL : decision.base_url;
  return base ? { apiKey: apiKey(decision), baseURL: base } : { apiKey: apiKey(decision) };
}
