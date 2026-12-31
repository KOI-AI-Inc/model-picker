/** The picker: cheapest allowed model that clears the quality bar for the work. */

import { DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, analyzeRules, categoryNames, clamp, parseComplexity } from "./analyzer.js";
import { canClassify, classifyWithModel } from "./classifier.js";
import { isParsedConfig, loadConfig, parseConfig } from "./config.js";
import { OpenRouterPrices, type PriceTable } from "./pricing.js";
import {
  CAPABILITIES,
  NoEligibleModelError,
  OPENROUTER_BASE_URL,
  priceLookupId,
  type Candidate,
  type Capability,
  type Classifier,
  type Config,
  type Decision,
  type ModelSpec,
  type PickOptions,
  type TaskAnalysis,
} from "./types.js";
import { asInt, isBlank } from "./util.js";

interface Resolved {
  spec: ModelSpec;
  input_per_mtok: number | null;
  output_per_mtok: number | null;
  context_window: number | null;
  capabilities: Capability[] | null; // null = unknown
  from_config_price: boolean;
}

function costOf(r: Resolved, inputTokens: number, outputTokens: number): number | null {
  if (r.input_per_mtok === null || r.output_per_mtok === null) return null;
  return (inputTokens * r.input_per_mtok + outputTokens * r.output_per_mtok) / 1_000_000;
}

const isCap = (c: string): c is Capability => (CAPABILITIES as readonly string[]).includes(c);
const byId = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

interface Usable {
  r: Resolved;
  eff: number;
  cost: number;
}
function order(a: Usable, b: Usable): number {
  return a.cost - b.cost || b.eff - a.eff || b.r.spec.quality - a.r.spec.quality || byId(a.r.spec.id, b.r.spec.id);
}

export interface ModelPickerOptions {
  prices?: OpenRouterPrices;
  /** Your own classifier, used instead of the built-in LLM call when the rules are unsure. */
  classifier?: Classifier;
}

/**
 * Pick a model for an agent's goal and task from the org's allowed list.
 *
 *     const picker = ModelPicker.fromFile("model-picker.yaml");
 *     const decision = await picker.pick({ goal: "Triage support tickets", task: "Label this ticket's sentiment" });
 *     decision.model; // id to call the model with
 */
export class ModelPicker {
  readonly config: Config;
  readonly prices: OpenRouterPrices;
  private classifier?: Classifier;

  constructor(config: Config | Record<string, unknown>, opts: ModelPickerOptions = {}) {
    this.config = isParsedConfig(config) ? config : parseConfig(config);
    const s = this.config.settings;
    this.prices = opts.prices ?? new OpenRouterPrices({ ttlHours: s.price_cache_ttl_hours, cachePath: s.price_cache_path });
    this.classifier = opts.classifier;
  }

  /** Load the config from `path`, $MODEL_PICKER_CONFIG, or ./model-picker.{yaml,yml,json}. */
  static fromFile(path?: string | null, opts: ModelPickerOptions = {}): ModelPicker {
    return new ModelPicker(loadConfig(path), opts);
  }

  async pick(opts: PickOptions): Promise<Decision> {
    if (typeof opts !== "object" || opts === null) throw new TypeError("pick() takes an options object");
    const goal = opts.goal ?? "";
    const task = opts.task ?? "";
    if (typeof goal !== "string" || typeof task !== "string") throw new TypeError("goal and task must be strings");
    if (isBlank(goal) && isBlank(task)) throw new TypeError("pick() needs a goal, a task, or both");
    const hint = parseComplexity(opts.complexity);
    const needsIn: unknown = opts.needs ?? [];
    if (!Array.isArray(needsIn)) throw new TypeError("needs must be a list of capabilities");
    for (const n of needsIn) {
      if (typeof n !== "string" || !isCap(n)) {
        throw new TypeError(`unknown capability ${JSON.stringify(n)} (allowed: ${CAPABILITIES.join(", ")})`);
      }
    }
    const needs = needsIn as Capability[];
    const tokens = { input_tokens: null as number | null, output_tokens: null as number | null };
    for (const name of ["input_tokens", "output_tokens"] as const) {
      const v = opts[name];
      if (v == null) continue;
      tokens[name] = asInt(v);
      if (tokens[name] === null || tokens[name]! < 0) throw new TypeError(`${name} must be a non-negative integer`);
    }
    let minQuality: number | null = null;
    if (opts.min_quality != null) {
      minQuality = asInt(opts.min_quality);
      if (minQuality === null || minQuality < 1 || minQuality > 5) throw new TypeError("min_quality must be an integer 1-5");
    }

    const settings = this.config.settings;
    const warnings: string[] = [];
    const table = await this.prices.get();
    if (table.warning) warnings.push(table.warning);
    const resolved = this.resolve(table);

    const rules = analyzeRules(goal, task);
    let category = rules.category;
    let level = rules.complexity;
    let caps: Capability[] = [...rules.capabilities];
    let method: TaskAnalysis["method"] = "rules";
    let confidence = rules.confidence;
    const signals = [...rules.signals];

    if (hint !== null) {
      level = hint;
      method = "hint";
      confidence = 1.0;
      signals.push(`complexity given by caller: ${hint}`);
    } else if (
      rules.confidence < settings.classifier.confidence_threshold &&
      settings.classifier.enabled &&
      opts.use_classifier !== false
    ) {
      const { result, note } = await this.classify(goal, task, resolved);
      if (result) {
        category = result.category ?? category;
        level = result.complexity;
        method = "classifier";
        for (const c of result.capabilities) if (!caps.includes(c)) caps.push(c);
        signals.push(note);
      } else {
        warnings.push(note);
      }
    }

    for (const n of needs) if (!caps.includes(n)) caps.push(n);
    caps = CAPABILITIES.filter((c) => caps.includes(c));
    const analysis: TaskAnalysis = {
      category,
      complexity: level,
      required_quality: Math.max(level, settings.min_quality, minQuality ?? 1),
      capabilities: caps,
      input_tokens: tokens.input_tokens ?? DEFAULT_INPUT_TOKENS,
      output_tokens: tokens.output_tokens ?? DEFAULT_OUTPUT_TOKENS,
      confidence,
      method,
      signals,
    };
    return this.select(analysis, resolved, table, warnings);
  }

  /** The allowed models with their current prices. */
  async listModels() {
    const table = await this.prices.get();
    return this.resolve(table).map((r) => ({
      model: r.spec.id,
      provider: r.spec.provider,
      access: r.spec.access,
      quality: r.spec.quality,
      strengths: r.spec.strengths,
      input_price_per_mtok: r.input_per_mtok,
      output_price_per_mtok: r.output_per_mtok,
      context_window: r.context_window,
      capabilities: r.capabilities,
    }));
  }

  private resolve(table: PriceTable): Resolved[] {
    return this.config.models.map((spec) => {
      const lookup = priceLookupId(spec);
      const info = lookup ? table.models.get(lookup) : undefined;
      return {
        spec,
        input_per_mtok: info ? info.input_per_mtok : spec.fallback_input_per_mtok,
        output_per_mtok: info ? info.output_per_mtok : spec.fallback_output_per_mtok,
        context_window: spec.context_window ?? info?.context_window ?? null,
        capabilities: spec.capabilities ?? info?.capabilities ?? null,
        from_config_price: !info,
      };
    });
  }

  /** Never throws: a failed classifier falls back to the rules. */
  private async classify(
    goal: string,
    task: string,
    resolved: Resolved[],
  ): Promise<{ result: { category: string | null; complexity: number; capabilities: Capability[] } | null; note: string }> {
    let name: string;
    let call: () => unknown;
    if (this.classifier) {
      const custom = this.classifier;
      name = "custom classifier";
      call = () => custom(goal, task);
    } else {
      const wanted = this.config.settings.classifier.model;
      let usable = resolved.filter((r) => canClassify(r.spec) && (wanted === null || r.spec.id === wanted));
      if (wanted === null) {
        usable = usable
          .filter((r) => costOf(r, 1, 1) !== null)
          .sort(
            (a, b) =>
              costOf(a, DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS)! - costOf(b, DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS)! ||
              byId(a.spec.id, b.spec.id),
          );
      }
      if (usable.length === 0) {
        return { result: null, note: "Rules were not confident and no classifier model has an API key set; used the rules' estimate" };
      }
      const spec = usable[0].spec;
      name = spec.id;
      call = () => classifyWithModel(spec, goal, task, this.config.settings.classifier.timeout_seconds);
    }
    try {
      const raw = (await call()) as { category?: unknown; complexity?: unknown; capabilities?: unknown };
      if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new Error("classifier must return an object");
      const level = asInt(raw.complexity);
      if (level === null) throw new Error("complexity must be an integer");
      const given: unknown[] = Array.isArray(raw.capabilities) ? raw.capabilities : [];
      const result = {
        category: typeof raw.category === "string" && categoryNames().includes(raw.category) ? raw.category : null,
        complexity: clamp(level),
        capabilities: CAPABILITIES.filter((c) => given.includes(c)),
      };
      return { result, note: `classified by ${name}: complexity ${result.complexity}` };
    } catch (e) {
      return { result: null, note: `Classifier (${name}) failed: ${(e as Error).message}; used the rules' estimate` };
    }
  }

  private select(analysis: TaskAnalysis, resolved: Resolved[], table: PriceTable, warnings: string[]): Decision {
    const needCtx = analysis.input_tokens + analysis.output_tokens;
    const usable: Usable[] = []; // passes the hard limits
    const candidates = new Map<string, Candidate>();

    for (const r of resolved) {
      const spec = r.spec;
      const strong = analysis.category !== null && spec.strengths.includes(analysis.category);
      const eff = Math.min(5, spec.quality + (strong ? 1 : 0));
      const cost = costOf(r, analysis.input_tokens, analysis.output_tokens);
      let why: string | null = null;
      if (cost === null) {
        why = "no price available (not on OpenRouter and no fallback_pricing)";
        warnings.push(`Skipped '${spec.id}': ${why}`);
      } else if (r.context_window !== null && needCtx > r.context_window) {
        why = `context window ${r.context_window} is smaller than the ${needCtx} tokens needed`;
      } else {
        const missing = analysis.capabilities.filter((c) => !(r.capabilities ?? []).includes(c));
        if (missing.length) {
          const known = r.capabilities !== null ? "" : " (capabilities unknown; set them in the config)";
          why = `lacks ${missing.join(", ")}${known}`;
        }
      }
      if (why === null) usable.push({ r, eff, cost: cost! });
      candidates.set(spec.id, {
        model: spec.id,
        quality: spec.quality,
        effective_quality: eff,
        estimated_cost_usd: cost,
        eligible: why === null,
        rejected_because: why,
      });
    }

    if (usable.length === 0) {
      const detail = [...candidates.values()].map((c) => `${c.model}: ${c.rejected_because}`).join("; ");
      throw new NoEligibleModelError(`No allowed model can serve this request. ${detail}`);
    }

    const req = analysis.required_quality;
    const qualified = usable.filter((u) => u.eff >= req).sort(order);
    const below = usable.filter((u) => u.eff < req).sort((a, b) => b.eff - a.eff || order(a, b));
    for (const u of below) {
      const c = candidates.get(u.r.spec.id)!;
      c.eligible = false;
      c.rejected_because = `quality tier ${u.eff} is below the required ${req}`;
    }

    const label = analysis.category ? `${analysis.category} task` : "task";
    let chosen: Usable;
    let rest: string[];
    let reason: string;
    if (qualified.length) {
      chosen = qualified[0];
      rest = qualified.slice(1).map((u) => u.r.spec.id);
      reason = `Cheapest of ${qualified.length} allowed model(s) at quality tier ${req}+ for a ${label} of complexity ${analysis.complexity}/5`;
      if (chosen.eff > chosen.r.spec.quality) {
        reason += ` ('${chosen.r.spec.id}' counts one tier higher: ${analysis.category} is a listed strength)`;
      }
    } else {
      if (this.config.settings.strict_quality) {
        throw new NoEligibleModelError(
          `No allowed model reaches quality tier ${req} for this request (strict_quality is on). ` +
            `Best available is tier ${below[0].eff} ('${below[0].r.spec.id}').`,
        );
      }
      chosen = below[0];
      rest = below.slice(1).map((u) => u.r.spec.id);
      const c = candidates.get(chosen.r.spec.id)!;
      c.eligible = true;
      c.rejected_because = null;
      reason = `No allowed model reaches quality tier ${req}; using the best available (tier ${chosen.eff}) for a ${label}`;
      warnings.push(`Required quality tier ${req} is not available; picked the highest tier that is (${chosen.eff})`);
    }

    const r = chosen.r;
    const spec = r.spec;
    const source = table.source === "none" || r.from_config_price ? "config" : table.source;
    const first = candidates.get(spec.id)!;
    candidates.delete(spec.id);
    return {
      model: spec.id,
      provider: spec.provider,
      access: spec.access,
      api_key_env: spec.api_key_env,
      base_url: spec.base_url ?? (spec.access === "openrouter" ? OPENROUTER_BASE_URL : null),
      openrouter_id: priceLookupId(spec),
      quality: spec.quality,
      estimated_cost_usd: chosen.cost,
      input_price_per_mtok: r.input_per_mtok!,
      output_price_per_mtok: r.output_per_mtok!,
      context_window: r.context_window,
      capabilities: [...(r.capabilities ?? [])],
      reason,
      analysis,
      fallbacks: rest.slice(0, 3),
      candidates: [first, ...candidates.values()],
      price_source: source,
      warnings,
    };
  }
}

/** One-shot convenience: load the config and pick. Prefer a long-lived ModelPicker in agents. */
export function pickModel(opts: PickOptions & { config?: string | null }): Promise<Decision> {
  const { config, ...rest } = opts;
  return ModelPicker.fromFile(config).pick(rest);
}
