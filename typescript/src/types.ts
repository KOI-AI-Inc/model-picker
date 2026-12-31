/**
 * Plain data types. Field names are snake_case on purpose: the config, the
 * Decision and the MCP tool output have the same shape as the Python package.
 */

export const OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1";
export const CAPABILITIES = ["tools", "vision", "json"] as const;
export type Capability = (typeof CAPABILITIES)[number];
export type Access = "direct" | "openrouter";

export class ModelPickerError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
  }
}
/** The config file is missing, unreadable or invalid. */
export class ConfigError extends ModelPickerError {}
/** No allowed model can serve the request. */
export class NoEligibleModelError extends ModelPickerError {}

/** One allowed model, as declared in the org config. */
export interface ModelSpec {
  id: string;
  provider: string;
  access: Access;
  quality: number;
  openrouter_id: string | null;
  strengths: string[];
  capabilities: Capability[] | null;
  context_window: number | null;
  fallback_input_per_mtok: number | null;
  fallback_output_per_mtok: number | null;
  api_key_env: string;
  base_url: string | null;
}

export interface ClassifierSettings {
  enabled: boolean;
  model: string | null;
  confidence_threshold: number;
  timeout_seconds: number;
}

export interface Settings {
  min_quality: number;
  strict_quality: boolean;
  price_cache_ttl_hours: number;
  price_cache_path: string | null;
  classifier: ClassifierSettings;
}

export interface Config {
  models: ModelSpec[];
  settings: Settings;
}

/** What the picker concluded about the goal and task. */
export interface TaskAnalysis {
  category: string | null;
  complexity: number;
  required_quality: number;
  capabilities: Capability[];
  input_tokens: number;
  output_tokens: number;
  confidence: number;
  method: "rules" | "hint" | "classifier";
  signals: string[];
}

/** How one allowed model fared for this request. */
export interface Candidate {
  model: string;
  quality: number;
  effective_quality: number;
  estimated_cost_usd: number | null;
  eligible: boolean;
  rejected_because: string | null;
}

/** The picker's answer. `model` is the id to call the model with. */
export interface Decision {
  model: string;
  provider: string;
  access: Access;
  api_key_env: string;
  base_url: string | null;
  openrouter_id: string | null;
  quality: number;
  estimated_cost_usd: number;
  input_price_per_mtok: number;
  output_price_per_mtok: number;
  context_window: number | null;
  capabilities: Capability[];
  reason: string;
  analysis: TaskAnalysis;
  fallbacks: string[];
  candidates: Candidate[];
  price_source: "live" | "cache" | "stale-cache" | "config";
  warnings: string[];
}

export interface PickOptions {
  /** What the agent is for overall. */
  goal?: string | null;
  /** The specific step, if picking per task. Omit to pick once per agent. */
  task?: string | null;
  /** 1-5 or "low" / "medium" / "high"; skips difficulty analysis when given. */
  complexity?: number | string | null;
  /** Capabilities the model must have. */
  needs?: Capability[] | null;
  /** Expected size of one call, for cost and context checks. */
  input_tokens?: number | null;
  output_tokens?: number | null;
  /** Quality-tier floor (1-5) for this call. */
  min_quality?: number | null;
  /** false forces rules-only; default follows the config. */
  use_classifier?: boolean | null;
}

export interface ClassifierResult {
  category?: string | null;
  complexity: number;
  capabilities?: string[];
}
export type Classifier = (goal: string, task: string) => ClassifierResult | Promise<ClassifierResult>;

export function priceLookupId(spec: ModelSpec): string | null {
  return spec.openrouter_id ?? (spec.access === "openrouter" ? spec.id : null);
}
