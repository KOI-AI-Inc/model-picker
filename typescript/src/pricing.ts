/**
 * Live model prices and capabilities from OpenRouter, with an on-disk cache.
 * The cache file format is shared with the Python package.
 */

import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { Capability } from "./types.js";

export const OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models";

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

async function fetchOpenRouter(timeoutMs: number): Promise<unknown> {
  const res = await fetch(OPENROUTER_MODELS_URL, {
    headers: { "User-Agent": "model-picker" },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/** Trim OpenRouter's /models response to what the picker needs. */
export function parseOpenRouterModels(payload: any): Record<string, CachedModel> {
  const out: Record<string, CachedModel> = {};
  for (const m of payload.data) {
    const prompt = Number.parseFloat(m.pricing?.prompt);
    const completion = Number.parseFloat(m.pricing?.completion);
    // OpenRouter uses -1 for variable-price routers
    if (!Number.isFinite(prompt) || !Number.isFinite(completion) || prompt < 0 || completion < 0) continue;
    const params: string[] = m.supported_parameters ?? [];
    const inputs: string[] = m.architecture?.input_modalities ?? [];
    const caps: Capability[] = [];
    if (params.includes("tools")) caps.push("tools");
    if (inputs.includes("image")) caps.push("vision");
    if (params.includes("response_format") || params.includes("structured_outputs")) caps.push("json");
    out[m.id] = { prompt, completion, context_length: m.context_length ?? null, capabilities: caps };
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

  constructor(opts: OpenRouterPricesOptions = {}) {
    this.ttlSeconds = (opts.ttlHours ?? 24) * 3600;
    this.cachePath = opts.cachePath ? opts.cachePath.replace(/^~(?=\/|$)/, homedir()) : defaultCachePath();
    this.fetcher = opts.fetcher ?? (() => fetchOpenRouter(opts.timeoutMs ?? 10_000));
    this.clock = opts.clock ?? (() => Date.now() / 1000);
  }

  private readCache(): CacheFile | null {
    try {
      const data = JSON.parse(readFileSync(this.cachePath, "utf8"));
      if (typeof data?.fetched_at === "number" && typeof data?.models === "object" && data.models !== null) return data;
    } catch {
      // missing or corrupt cache is the same as no cache
    }
    return null;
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

  async get(refresh = false): Promise<PriceTable> {
    const now = this.clock();
    if (!refresh && this.memo && now - this.memo.at < this.ttlSeconds) return this.memo.table;

    const cached = this.readCache();
    if (!refresh && cached && now - cached.fetched_at < this.ttlSeconds) {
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
        const ageH = Math.round((now - cached.fetched_at) / 3600);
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
