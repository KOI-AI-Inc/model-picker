/** Load and validate the org's allowed-models config (YAML or JSON). */

import { existsSync, readFileSync } from "node:fs";
import { extname } from "node:path";
import { parse as parseYaml } from "yaml";
import { CAPABILITIES, ConfigError, type Capability, type Config, type ModelSpec, type Settings } from "./types.js";

export const CONFIG_ENV = "MODEL_PICKER_CONFIG";
export const DEFAULT_CONFIG_NAMES = ["model-picker.yaml", "model-picker.yml", "model-picker.json"];

const KEY_ENVS: Record<string, string> = {
  anthropic: "ANTHROPIC_API_KEY",
  openai: "OPENAI_API_KEY",
  google: "GOOGLE_API_KEY",
};

export function defaultApiKeyEnv(provider: string, access: string): string {
  if (access === "openrouter") return "OPENROUTER_API_KEY";
  return KEY_ENVS[provider] ?? provider.toUpperCase().replaceAll("-", "_") + "_API_KEY";
}

/** Explicit path, then $MODEL_PICKER_CONFIG, then model-picker.{yaml,yml,json} in the cwd. */
export function findConfigPath(path?: string | null): string {
  if (path) return path;
  if (process.env[CONFIG_ENV]) return process.env[CONFIG_ENV]!;
  for (const name of DEFAULT_CONFIG_NAMES) if (existsSync(name)) return name;
  throw new ConfigError(
    `No config found. Pass a path, set $${CONFIG_ENV}, or create one of: ${DEFAULT_CONFIG_NAMES.join(", ")}`,
  );
}

export function loadConfig(path?: string | null): Config {
  const p = findConfigPath(path);
  let text: string;
  try {
    text = readFileSync(p, "utf8");
  } catch (e) {
    throw new ConfigError(`Cannot read config ${p}: ${(e as Error).message}`);
  }
  const ext = extname(p).toLowerCase();
  if (![".json", ".yaml", ".yml"].includes(ext)) throw new ConfigError(`Config ${p} must end in .yaml, .yml or .json`);
  let raw: unknown;
  try {
    raw = ext === ".json" ? JSON.parse(text) : parseYaml(text);
  } catch (e) {
    throw new ConfigError(`Cannot parse config ${p}: ${(e as Error).message}`);
  }
  return parseConfig(raw);
}

type Obj = Record<string, any>;

const parsed = new WeakSet<object>();
/** True for objects returned by parseConfig / loadConfig. */
export const isParsedConfig = (v: unknown): v is Config => typeof v === "object" && v !== null && parsed.has(v);

function check(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new ConfigError(msg);
}
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const isInt = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);
const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function onlyKeys(obj: Obj, allowed: string[], where: string): void {
  const extra = Object.keys(obj).filter((k) => !allowed.includes(k)).sort();
  check(extra.length === 0, `${where}: unknown key(s) ${extra.join(", ")}`);
}

function strList(v: unknown, where: string): string[] {
  check(Array.isArray(v) && v.every((s) => typeof s === "string"), `${where} must be a list of strings`);
  return [...(v as string[])];
}

/** Validate a config already parsed into an object. */
export function parseConfig(raw: unknown): Config {
  check(isObj(raw), "Config must be a mapping with a 'models' list");
  onlyKeys(raw, ["version", "settings", "models"], "config");
  check((raw.version ?? 1) === 1, "Unsupported config version (expected 1)");

  const s = raw.settings ?? {};
  check(isObj(s), "settings must be a mapping");
  onlyKeys(s, ["min_quality", "strict_quality", "price_cache_ttl_hours", "price_cache_path", "classifier"], "settings");
  const c = s.classifier ?? {};
  check(isObj(c), "settings.classifier must be a mapping");
  onlyKeys(c, ["enabled", "model", "confidence_threshold", "timeout_seconds"], "settings.classifier");

  const settings: Settings = {
    min_quality: s.min_quality ?? 1,
    strict_quality: s.strict_quality ?? false,
    price_cache_ttl_hours: s.price_cache_ttl_hours ?? 24,
    price_cache_path: s.price_cache_path ?? null,
    classifier: {
      enabled: c.enabled ?? true,
      model: c.model ?? null,
      confidence_threshold: c.confidence_threshold ?? 0.65,
      timeout_seconds: c.timeout_seconds ?? 15,
    },
  };
  check(isInt(settings.min_quality) && settings.min_quality >= 1 && settings.min_quality <= 5, "settings.min_quality must be an integer 1-5");
  check(typeof settings.strict_quality === "boolean", "settings.strict_quality must be true or false");
  check(isNum(settings.price_cache_ttl_hours) && settings.price_cache_ttl_hours >= 0, "settings.price_cache_ttl_hours must be a number >= 0");
  check(settings.price_cache_path === null || typeof settings.price_cache_path === "string", "settings.price_cache_path must be a string");
  const cl = settings.classifier;
  check(typeof cl.enabled === "boolean", "settings.classifier.enabled must be true or false");
  check(cl.model === null || typeof cl.model === "string", "settings.classifier.model must be a model id or null");
  check(isNum(cl.confidence_threshold) && cl.confidence_threshold >= 0 && cl.confidence_threshold <= 1, "settings.classifier.confidence_threshold must be between 0 and 1");
  check(isNum(cl.timeout_seconds) && cl.timeout_seconds > 0, "settings.classifier.timeout_seconds must be > 0");

  const modelsRaw = raw.models;
  check(Array.isArray(modelsRaw) && modelsRaw.length > 0, "Config needs a non-empty 'models' list");
  const models: ModelSpec[] = [];
  const seen = new Set<string>();
  modelsRaw.forEach((m: unknown, i: number) => {
    let where = `models[${i}]`;
    check(isObj(m), `${where} must be a mapping`);
    onlyKeys(
      m,
      ["id", "provider", "access", "openrouter_id", "quality", "strengths", "capabilities", "context_window", "fallback_pricing", "api_key_env", "base_url"],
      where,
    );
    const id = m.id;
    check(typeof id === "string" && id !== "", `${where}.id must be a non-empty string`);
    where = `model '${id}'`;
    check(!seen.has(id), `${where} is listed twice`);
    seen.add(id);

    const access = m.access;
    check(access === "direct" || access === "openrouter", `${where}: access must be 'direct' or 'openrouter'`);
    let provider = m.provider ?? null;
    if (provider === null && access === "openrouter" && id.includes("/")) provider = id.slice(0, id.indexOf("/"));
    check(typeof provider === "string" && provider !== "", `${where}: provider is required`);
    provider = provider.toLowerCase();

    check(isInt(m.quality) && m.quality >= 1 && m.quality <= 5, `${where}: quality must be an integer 1-5`);
    const orid = m.openrouter_id ?? null;
    check(orid === null || typeof orid === "string", `${where}: openrouter_id must be a string`);

    const fp = m.fallback_pricing ?? null;
    let fin: number | null = null;
    let fout: number | null = null;
    if (fp !== null) {
      check(isObj(fp), `${where}: fallback_pricing must be a mapping`);
      onlyKeys(fp, ["input_per_mtok", "output_per_mtok"], `${where}.fallback_pricing`);
      check(
        isNum(fp.input_per_mtok) && fp.input_per_mtok >= 0 && isNum(fp.output_per_mtok) && fp.output_per_mtok >= 0,
        `${where}: fallback_pricing needs input_per_mtok and output_per_mtok (USD per million tokens, >= 0)`,
      );
      fin = fp.input_per_mtok;
      fout = fp.output_per_mtok;
    }
    check(
      access === "openrouter" || orid !== null || fp !== null,
      `${where}: a direct model needs openrouter_id (for live prices) or fallback_pricing`,
    );

    let caps: Capability[] | null = null;
    if (m.capabilities != null) {
      const list = strList(m.capabilities, `${where}: capabilities`);
      const bad = list.filter((x) => !(CAPABILITIES as readonly string[]).includes(x));
      check(bad.length === 0, `${where}: unknown capability ${bad[0]} (allowed: ${CAPABILITIES.join(", ")})`);
      caps = list as Capability[];
    }
    const ctx = m.context_window ?? null;
    check(ctx === null || (isInt(ctx) && ctx > 0), `${where}: context_window must be a positive integer`);
    const keyEnv = m.api_key_env ?? null;
    check(keyEnv === null || (typeof keyEnv === "string" && keyEnv !== ""), `${where}: api_key_env must be a string`);
    const baseUrl = m.base_url ?? null;
    check(baseUrl === null || typeof baseUrl === "string", `${where}: base_url must be a string`);

    models.push({
      id,
      provider,
      access,
      quality: m.quality,
      openrouter_id: orid,
      strengths: strList(m.strengths ?? [], `${where}: strengths`).map((x) => x.toLowerCase()),
      capabilities: caps,
      context_window: ctx,
      fallback_input_per_mtok: fin,
      fallback_output_per_mtok: fout,
      api_key_env: keyEnv ?? defaultApiKeyEnv(provider, access),
      base_url: baseUrl,
    });
  });

  if (cl.model !== null) check(seen.has(cl.model), `settings.classifier.model '${cl.model}' is not in the models list`);
  const config: Config = { models, settings };
  parsed.add(config);
  return config;
}
