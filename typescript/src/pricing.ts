/**
 * Live model prices and capabilities from OpenRouter, with an on-disk cache.
 * The cache file format is shared with the Python package.
 */

import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { requestJson } from "./http.js";
import { CAPABILITIES, type Capability } from "./types.js";
import { asInt, isNum, toPrice } from "./util.js";

export const OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models";
const CLOCK_SKEW_SECONDS = 300;

export interface ModelInfo {
  input_per_mtok: number;
  output_per_mtok: number;
  context_window: number | null;
  capabilities: Capability[];
}

export interface PriceTable {
  models: Map<string, ModelInfo>;
  source: "live" | "cache" | "stale-cache" | "none";
  warning: string | null;
}

interface CachedModel {
  prompt: number;
  completion: number;
  context_length: number | null;
  capabilities: Capability[];
}
interface CacheFile {
  fetched_at: number;
  models: Record<string, CachedModel>;
}

export function defaultCachePath(): string {
  const base = process.env.XDG_CACHE_HOME || join(homedir(), ".cache");
  return join(base, "model-picker", "openrouter-models.json");
}

function fetchOpenRouter(timeoutMs: number): Promise<unknown> {
  return requestJson(OPENROUTER_MODELS_URL, { timeoutMs, maxBytes: 64_000_000 });
}

/** One validated price entry, or null if the prices are unusable. Shared by the live and cache paths. */
function entry(prompt: unknown, completion: unknown, contextLength: unknown, capabilities: unknown): CachedModel | null {
  const p = toPrice(prompt);
  const c = toPrice(completion);
  if (p === null || c === null) return null;
  const ctx = asInt(contextLength);
  const caps = Array.isArray(capabilities) ? capabilities : [];
  return {
    prompt: p,
    completion: c,
    context_length: ctx !== null && ctx > 0 ? ctx : null,
    capabilities: CAPABILITIES.filter((cap) => caps.includes(cap)),
  };
}

const isObj = (v: unknown): v is Record<string, any> => typeof v === "object" && v !== null && !Array.isArray(v);

/**
 * Trim OpenRouter's /models response to what the picker needs.
 * The response is untrusted: anything malformed is skipped rather than trusted or allowed to crash a pick.
 */
export function parseOpenRouterModels(payload: unknown): Record<string, CachedModel> {
  if (!isObj(payload) || !Array.isArray(payload.data)) throw new Error("unexpected response shape from OpenRouter");
  const out: Record<string, CachedModel> = Object.create(null);
  for (const m of payload.data) {
    if (!isObj(m) || typeof m.id !== "string" || m.id === "") continue;
    if (!isObj(m.pricing)) continue;
    const params: unknown[] = Array.isArray(m.supported_parameters) ? m.supported_parameters : [];
    const modalities = isObj(m.architecture) ? m.architecture.input_modalities : null;
    const inputs: unknown[] = Array.isArray(modalities) ? modalities : [];
    const caps: Capability[] = [];
    if (params.includes("tools")) caps.push("tools");
    if (inputs.includes("image")) caps.push("vision");
    if (params.includes("response_format") || params.includes("structured_outputs")) caps.push("json");
    // OpenRouter uses -1 for variable-price routers; toPrice rejects negatives
    const e = entry(m.pricing.prompt, m.pricing.completion, m.context_length, caps);
    if (e) out[m.id] = e;
  }
  return out;
}

/** USD per token -> USD per million tokens, without float noise like 0.09999999999999999. */
const perMtok = (perToken: number) => Number((perToken * 1_000_000).toPrecision(12));

function toInfos(models: Record<string, CachedModel>): Map<string, ModelInfo> {
  const out = new Map<string, ModelInfo>();
  for (const [id, v] of Object.entries(models)) {
    out.set(id, {
      input_per_mtok: perMtok(v.prompt),
      output_per_mtok: perMtok(v.completion),
      context_window: v.context_length ?? null,
      capabilities: [...(v.capabilities ?? [])],
    });
  }
  return out;
}

export interface OpenRouterPricesOptions {
  ttlHours?: number;
  cachePath?: string | null;
  fetcher?: () => unknown | Promise<unknown>;
  timeoutMs?: number;
  /** Seconds since the epoch; injectable for tests. */
  clock?: () => number;
}

/** Fresh cache -> live fetch -> stale cache -> nothing (caller falls back to config prices). */
export class OpenRouterPrices {
  readonly cachePath: string;
  private ttlSeconds: number;
  private fetcher: () => unknown | Promise<unknown>;
  private clock: () => number;
  private memo: { at: number; table: PriceTable } | null = null;
  private inFlight: Promise<PriceTable> | null = null;

  constructor(opts: OpenRouterPricesOptions = {}) {
    this.ttlSeconds = (opts.ttlHours ?? 24) * 3600;
    this.cachePath = opts.cachePath ? opts.cachePath.replace(/^~(?=\/|$)/, homedir()) : defaultCachePath();
    this.fetcher = opts.fetcher ?? (() => fetchOpenRouter(opts.timeoutMs ?? 10_000));
    this.clock = opts.clock ?? (() => Date.now() / 1000);
  }

  /** The cache file with invalid entries dropped, or null if it is missing, corrupt or empty. */
  private readCache(): CacheFile | null {
    let data: unknown;
    try {
      data = JSON.parse(readFileSync(this.cachePath, "utf8"));
    } catch {
      return null;
    }
    if (!isObj(data) || !isNum(data.fetched_at) || !isObj(data.models)) return null;
    const models: Record<string, CachedModel> = Object.create(null);
    let count = 0;
    for (const [id, v] of Object.entries(data.models)) {
      if (!isObj(v)) continue;
      const e = entry(v.prompt, v.completion, v.context_length, v.capabilities);
      if (e) {
        models[id] = e;
        count++;
      }
    }
    return count ? { fetched_at: data.fetched_at, models } : null;
  }

  private writeCache(data: CacheFile): void {
    try {
      mkdirSync(dirname(this.cachePath), { recursive: true });
      const tmp = `${this.cachePath}.${process.pid}.tmp`;
      writeFileSync(tmp, JSON.stringify(data), "utf8");
      renameSync(tmp, this.cachePath);
    } catch {
      // an unwritable cache only costs a refetch
    }
  }

  // A timestamp from the future (clock change, tampered file) must not keep prices alive forever.
  private fresh(fetchedAt: number, now: number): boolean {
    return fetchedAt <= now + CLOCK_SKEW_SECONDS && now - fetchedAt < this.ttlSeconds;
  }

  /** Concurrent callers share one lookup, so a burst of picks makes a single request. */
  get(refresh = false): Promise<PriceTable> {
    this.inFlight ??= this.load(refresh).finally(() => {
      this.inFlight = null;
    });
    return this.inFlight;
  }

  private async load(refresh: boolean): Promise<PriceTable> {
    const now = this.clock();
    if (!refresh && this.memo && this.fresh(this.memo.at, now)) return this.memo.table;

    const cached = this.readCache();
    if (!refresh && cached && this.fresh(cached.fetched_at, now)) {
      const table: PriceTable = { models: toInfos(cached.models), source: "cache", warning: null };
      this.memo = { at: cached.fetched_at, table };
      return table;
    }

    let models: Record<string, CachedModel>;
    try {
      models = parseOpenRouterModels(await this.fetcher());
      if (Object.keys(models).length === 0) throw new Error("OpenRouter returned no priced models");
    } catch (e) {
      // network, HTTP or shape errors all mean "no live prices"
      const msg = (e as Error).message;
      if (cached) {
        const ageH = Math.round(Math.max(0, now - cached.fetched_at) / 3600);
        return {
          models: toInfos(cached.models),
          source: "stale-cache",
          warning: `OpenRouter price lookup failed (${msg}); using cached prices ${ageH}h old`,
        };
      }
      return {
        models: new Map(),
        source: "none",
        warning: `OpenRouter price lookup failed (${msg}) and there is no cache; using config fallback prices`,
      };
    }

    this.writeCache({ fetched_at: now, models });
    const table: PriceTable = { models: toInfos(models), source: "live", warning: null };
    this.memo = { at: now, table };
    return table;
  }
}
