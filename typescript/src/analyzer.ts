/** Rule-based task analysis. Deterministic; mirrors python/src/model_picker/analyzer.py. */

import { readFileSync } from "node:fs";
import type { Capability } from "./types.js";
import { asInt, asciiStrip, clip, digitsToInt, isBlank, own } from "./util.js";

export const DEFAULT_INPUT_TOKENS = 2000;
export const DEFAULT_OUTPUT_TOKENS = 1000;
/** Per field; bounds the work a huge goal or task can cause. */
export const MAX_ANALYSED_CHARS = 20_000;
const COMPLEXITY_NAMES: Record<string, number> = { low: 1, medium: 3, high: 5 };

interface Rules {
  default_complexity: number;
  categories: { name: string; base_complexity: number; keywords: string[] }[];
  complexity_up: string[];
  complexity_down: string[];
  capabilities: Record<Capability, string[]>;
  confidence: { base: number; category_matched: number; clear_winner: number; modifier_matched: number };
}

let rulesCache: Rules | null = null;
export function loadRules(): Rules {
  rulesCache ??= JSON.parse(readFileSync(new URL("./rules.json", import.meta.url), "utf8")) as Rules;
  return rulesCache;
}

export function categoryNames(): string[] {
  return loadRules().categories.map((c) => c.name);
}

const patterns = new Map<string, RegExp>();
function pattern(keyword: string): RegExp {
  let re = patterns.get(keyword);
  if (!re) {
    const prefix = keyword.endsWith("*");
    const body = (prefix ? keyword.slice(0, -1) : keyword).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    re = new RegExp("(?<![a-z0-9])" + body + (prefix ? "" : "(?![a-z0-9])"));
    patterns.set(keyword, re);
  }
  return re;
}

function hits(text: string, keywords: string[]): string[] {
  return keywords.filter((k) => pattern(k).test(text));
}

export interface RuleResult {
  category: string | null;
  complexity: number;
  capabilities: Capability[];
  confidence: number;
  signals: string[];
}

export function clamp(n: number, lo = 1, hi = 5): number {
  return Math.max(lo, Math.min(hi, n));
}

/** Accept 1-5 or 'low' / 'medium' / 'high'. */
export function parseComplexity(value: unknown): number | null {
  if (value === null || value === undefined) return null;
  let v: unknown = value;
  if (typeof v === "string") {
    const s = asciiStrip(v).toLowerCase();
    const named = own(COMPLEXITY_NAMES, s);
    if (named !== undefined) return named;
    v = digitsToInt(s);
  }
  const n = asInt(v);
  if (n !== null && n >= 1 && n <= 5) return n;
  throw new TypeError("complexity must be 1-5 or one of: low, medium, high");
}

/**
 * Classify the work from keywords.
 *
 * The task, when given, decides complexity; the goal only helps choose the
 * category and capabilities. That lets an agent with an ambitious goal still
 * send its easy steps to a cheap model.
 */
export function analyzeRules(goal: string, task = ""): RuleResult {
  const rules = loadRules();
  goal ??= "";
  task ??= "";
  const signals: string[] = [];
  const clipped = [["goal", goal], ["task", task]].filter(([, s]) => s.length > MAX_ANALYSED_CHARS).map(([name]) => name);
  const goalL = clip(goal, MAX_ANALYSED_CHARS).toLowerCase();
  const taskL = clip(task, MAX_ANALYSED_CHARS).toLowerCase();
  const focus = isBlank(taskL) ? goalL : taskL;

  let best: Rules["categories"][number] | null = null;
  let bestHits: string[] = [];
  let bestScore = 0;
  let secondScore = 0;
  for (const cat of rules.categories) {
    const tHits = hits(taskL, cat.keywords);
    const gHits = hits(goalL, cat.keywords);
    const score = 2 * tHits.length + gHits.length;
    if (score > bestScore) {
      secondScore = bestScore;
      best = cat;
      bestScore = score;
      bestHits = [...new Set([...tHits, ...gHits])].sort();
    } else if (score > secondScore) {
      secondScore = score;
    }
  }

  const up = hits(focus, rules.complexity_up);
  const down = hits(focus, rules.complexity_down);
  const base = best ? best.base_complexity : rules.default_complexity;
  const complexity = clamp(base + Math.min(up.length, 2) - Math.min(down.length, 2));

  const caps: Capability[] = [];
  for (const [cap, kws] of Object.entries(rules.capabilities) as [Capability, string[]][]) {
    const found = hits(goalL + "\n" + taskL, kws);
    if (found.length) {
      caps.push(cap);
      signals.push(`needs ${cap}: ${found.join(", ")}`);
    }
  }

  const conf = rules.confidence;
  let score = conf.base;
  if (best) {
    score += conf.category_matched;
    signals.unshift(`category ${best.name}: ${bestHits.join(", ")}`);
    if (bestScore > secondScore) score += conf.clear_winner;
  }
  if (up.length || down.length) score += conf.modifier_matched;
  if (up.length) signals.push(`harder: ${up.join(", ")}`);
  if (down.length) signals.push(`easier: ${down.join(", ")}`);

  if (clipped.length) signals.push(`only the first ${MAX_ANALYSED_CHARS} characters of the ${clipped.join(" and ")} were analysed`);

  return {
    category: best ? best.name : null,
    complexity,
    capabilities: caps,
    confidence: Math.min(score, 100) / 100,
    signals,
  };
}
