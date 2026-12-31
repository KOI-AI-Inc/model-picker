/** Google ADK (TypeScript) adapter. */

import type { Decision } from "../types.js";

/**
 * Value for an ADK agent's `model` field. ADK for TypeScript takes Gemini model
 * names directly; for other providers, give ADK a model object built from
 * `openaiClientOptions(decision)` or use the LangChain adapter.
 */
export function toAdk(decision: Decision): string {
  if (decision.access === "direct" && decision.provider === "google" && !decision.base_url) return decision.model;
  throw new Error(
    `toAdk only maps Gemini models called directly; '${decision.model}' is reached via ${decision.access} (${decision.provider})`,
  );
}
