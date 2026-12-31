import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { stringify } from "yaml";
import { litellmModelId, openaiClientOptions } from "../src/adapters/index.js";
import { toAdk } from "../src/adapters/adk.js";
import { parseReply } from "../src/classifier.js";
import { ConfigError, ModelPicker, NoEligibleModelError, OpenRouterPrices, loadConfig, parseConfig, type Classifier } from "../src/index.js";

const ROOT = new URL("../../../", import.meta.url); // dist/test -> repo root
const load = (name: string) => JSON.parse(readFileSync(new URL(`shared/${name}`, ROOT), "utf8"));
const tmp = () => mkdtempSync(join(tmpdir(), "model-picker-"));
const prices = (dir = tmp()) => new OpenRouterPrices({ cachePath: join(dir, "p.json"), fetcher: () => load("fixture-prices.json") });
const classifierConfig = () => {
  const raw = load("fixture-config.json");
  raw.settings.classifier.enabled = true;
  return raw;
};

async function runCase(picker: ModelPicker, input: any) {
  try {
    const d = await picker.pick(input);
    const a = d.analysis;
    return {
      model: d.model, fallbacks: d.fallbacks, estimated_cost_usd: d.estimated_cost_usd, price_source: d.price_source,
      category: a.category, complexity: a.complexity, required_quality: a.required_quality,
      capabilities: a.capabilities, confidence: a.confidence, method: a.method, warnings: d.warnings.length,
    };
  } catch (e) {
    return { error: (e as Error).name };
  }
}

test("matches the Python implementation on the shared parity cases", async () => {
  const picker = new ModelPicker(load("fixture-config.json"), { prices: prices() });
  for (const c of load("parity-cases.json")) assert.deepEqual(await runCase(picker, c.input), c.expected, JSON.stringify(c.input));
});

test("bundled rules match the shared rules", () => {
  assert.equal(readFileSync(new URL("typescript/src/rules.json", ROOT), "utf8"), readFileSync(new URL("shared/rules.json", ROOT), "utf8"));
});

test("example config loads; JSON and YAML agree", () => {
  const cfg = loadConfig(new URL("model-picker.example.yaml", ROOT).pathname.replaceAll("%20", " "));
  assert.equal(cfg.models[0].api_key_env, "ANTHROPIC_API_KEY");
  assert.equal(cfg.models[3].provider, "openai");
  assert.equal(cfg.models[3].api_key_env, "OPENROUTER_API_KEY");
  const dir = tmp();
  const raw = load("fixture-config.json");
  writeFileSync(join(dir, "c.json"), JSON.stringify(raw));
  writeFileSync(join(dir, "c.yaml"), stringify(raw));
  assert.deepEqual(loadConfig(join(dir, "c.json")), loadConfig(join(dir, "c.yaml")));
});

test("invalid configs are rejected with a clear message", () => {
  const cases: [(c: any) => void, RegExp][] = [
    [(c) => (c.models = []), /non-empty/],
    [(c) => (c.models[0].quality = 6), /quality/],
    [(c) => (c.models[0].access = "proxy"), /access/],
    [(c) => delete c.models[0].openrouter_id, /openrouter_id/],
    [(c) => (c.models[0].capabilities = ["audio"]), /capability/],
    [(c) => (c.models[0].typo = 1), /unknown key/],
    [(c) => c.models.push({ ...c.models[0] }), /twice/],
    [(c) => (c.settings.classifier.model = "nope"), /not in the models list/],
  ];
  for (const [mutate, message] of cases) {
    const raw = load("fixture-config.json");
    mutate(raw);
    assert.throws(() => parseConfig(raw), (e: Error) => e instanceof ConfigError && message.test(e.message));
  }
});

test("prices: live, then cache, then stale cache, then config fallback", async () => {
  const dir = tmp();
  let now = 1000;
  let calls = 0;
  const fetcher = () => {
    if (++calls > 1) throw new Error("offline");
    return load("fixture-prices.json");
  };
  const picker = () =>
    new ModelPicker(load("fixture-config.json"), {
      prices: new OpenRouterPrices({ ttlHours: 1, cachePath: join(dir, "p.json"), fetcher, clock: () => now }),
    });
  assert.equal((await picker().pick({ goal: "Classify this" })).price_source, "live");
  assert.equal((await picker().pick({ goal: "Classify this" })).price_source, "cache");
  assert.equal(calls, 1);
  now += 7200;
  let d = await picker().pick({ goal: "Classify this" });
  assert.equal(d.price_source, "stale-cache");
  assert.match(d.warnings[0], /cached prices/);
  rmSync(join(dir, "p.json"));
  d = await picker().pick({ goal: "Classify this" });
  assert.deepEqual([d.model, d.price_source], ["top", "config"]);
  assert.ok(d.warnings.some((w) => w.includes("tiny")));
});

test("best effort below the quality bar, or an error when strict", async () => {
  const raw = load("fixture-config.json");
  raw.models = raw.models.slice(0, 2);
  const d = await new ModelPicker(raw, { prices: prices() }).pick({ goal: "x", complexity: 5 });
  assert.equal(d.model, "acme/small");
  assert.ok(d.warnings.length);
  raw.settings.strict_quality = true;
  await assert.rejects(new ModelPicker(raw, { prices: prices() }).pick({ goal: "x", complexity: 5 }), NoEligibleModelError);
});

test("classifier runs only when the rules are unsure", async () => {
  let seen = 0;
  const classifier: Classifier = () => {
    seen++;
    return { category: "coding", complexity: 4, capabilities: ["tools"] };
  };
  const picker = new ModelPicker(classifierConfig(), { prices: prices(), classifier });
  const d = await picker.pick({ goal: "Help me", task: "Do the thing" });
  assert.deepEqual([d.analysis.method, d.analysis.complexity, d.model], ["classifier", 4, "mid"]);
  assert.deepEqual(d.analysis.capabilities, ["tools"]);
  assert.match(d.reason, /listed strength/);
  assert.equal((await picker.pick({ goal: "Classify the sentiment" })).analysis.method, "rules");
  assert.equal((await picker.pick({ goal: "Help me", use_classifier: false })).analysis.method, "rules");
  assert.equal((await picker.pick({ goal: "Help me", complexity: "low" })).analysis.method, "hint");
  assert.equal(seen, 1);
});

test("a failing or unavailable classifier falls back to the rules", async () => {
  const boom: Classifier = () => {
    throw new Error("nope");
  };
  let d = await new ModelPicker(classifierConfig(), { prices: prices(), classifier: boom }).pick({ goal: "Help me" });
  assert.equal(d.analysis.method, "rules");
  assert.match(d.warnings[0], /failed/);
  for (const env of ["ACME_API_KEY", "BETA_API_KEY", "GAMMA_API_KEY", "OPENROUTER_API_KEY"]) delete process.env[env];
  d = await new ModelPicker(classifierConfig(), { prices: prices() }).pick({ goal: "Help me" });
  assert.equal(d.analysis.method, "rules");
  assert.match(d.warnings[0], /no classifier model/);
});

test("built-in classifier calls the cheapest model that has a key", async () => {
  process.env.OPENROUTER_API_KEY = "test";
  const realFetch = globalThis.fetch;
  const called: any[] = [];
  globalThis.fetch = (async (url: string, init: any) => {
    called.push([url, JSON.parse(init.body).model, init.headers.Authorization]);
    return new Response(JSON.stringify({ choices: [{ message: { content: '{"category": "other", "complexity": 2}' } }] }));
  }) as typeof fetch;
  try {
    const d = await new ModelPicker(classifierConfig(), { prices: prices() }).pick({ goal: "Help me" });
    assert.deepEqual(called, [["https://openrouter.ai/api/v1/chat/completions", "acme/small", "Bearer test"]]);
    assert.deepEqual([d.analysis.method, d.model], ["classifier", "acme/small"]);
  } finally {
    globalThis.fetch = realFetch;
    delete process.env.OPENROUTER_API_KEY;
  }
});

test("parseReply tolerates wrapping text and rejects bad replies", () => {
  assert.deepEqual(parseReply('Sure:\n```json\n{"category": "coding", "complexity": 4, "needs_tools": true}\n```'), {
    category: "coding", complexity: 4, capabilities: ["tools"],
  });
  assert.equal(parseReply('{"category": "poetry", "complexity": 2}').category, null);
  for (const bad of ["no json", '{"complexity": 9}', '{"complexity": "3"}']) assert.throws(() => parseReply(bad));
});

test("invalid pick options are rejected", async () => {
  const picker = new ModelPicker(load("fixture-config.json"), { prices: prices() });
  const bad: any[] = [{}, { goal: "x", complexity: 7 }, { goal: "x", needs: ["audio"] }, { goal: "x", min_quality: 0 }, { goal: "x", input_tokens: -1 }];
  for (const opts of bad) await assert.rejects(picker.pick(opts), TypeError);
});

test("adapter helpers and listModels", async () => {
  const picker = new ModelPicker(load("fixture-config.json"), { prices: prices() });
  process.env.OPENROUTER_API_KEY = "or-key";
  const viaOr = await picker.pick({ goal: "Plan the strategy" });
  assert.equal(litellmModelId(viaOr), "openrouter/beta/large");
  assert.deepEqual(openaiClientOptions(viaOr), { apiKey: "or-key", baseURL: "https://openrouter.ai/api/v1" });
  delete process.env.OPENROUTER_API_KEY;
  const direct = await picker.pick({ goal: "Write a Python function" });
  assert.equal(litellmModelId(direct), "beta/mid");
  assert.ok(!("baseURL" in openaiClientOptions(direct)));
  assert.throws(() => toAdk(direct));
  assert.equal(toAdk({ ...direct, provider: "google", model: "gemini-x" }), "gemini-x");
  const models = await picker.listModels();
  assert.equal(models[0].model, "tiny");
  assert.ok(Math.abs(models[0].input_price_per_mtok! - 0.05) < 1e-9);
});

// -- regressions found by tools/adversarial.py and tools/adversarial_e2e.py --------------

const fixedPrices = (payload: unknown, cache?: string) => {
  const dir = tmp();
  if (cache !== undefined) writeFileSync(join(dir, "p.json"), cache);
  return new OpenRouterPrices({ cachePath: join(dir, "p.json"), fetcher: () => payload, clock: () => 1000 });
};

test("an unusable live price drops only that model", async () => {
  for (const value of ["NaN", "Infinity", "1e400", "0x10", "1,5", "1_0", "-1", "", null, true, [], 1e308]) {
    const payload = load("fixture-prices.json");
    payload.data[0].pricing.prompt = value;
    const d = await new ModelPicker(load("fixture-config.json"), { prices: fixedPrices(payload) }).pick({ goal: "Classify this" });
    assert.equal(d.model, "acme/small", String(value));
    assert.ok(Math.abs(d.estimated_cost_usd - 0.0012) < 1e-12 && d.warnings.some((w) => w.includes("tiny")));
  }
});

test("a malformed price response or corrupt cache never crashes a pick", async () => {
  for (const payload of [null, [], "<html>", { data: null }, { data: [1, null, "x", {}] }]) {
    const d = await new ModelPicker(load("fixture-config.json"), { prices: fixedPrices(payload) }).pick({ goal: "Classify this" });
    assert.deepEqual([d.model, d.price_source], ["top", "config"]);
  }
  const caches = ["", "{", "[]", '{"fetched_at": 900, "models": {"acme/tiny": null}}', '{"fetched_at": 900, "models": {"acme/tiny": {}}}',
    '{"fetched_at": 900, "models": {"acme/tiny": {"prompt": "x", "completion": 1}}}', '{"fetched_at": true, "models": {}}'];
  for (const cache of caches) {
    const d = await new ModelPicker(load("fixture-config.json"), { prices: fixedPrices(load("fixture-prices.json"), cache) }).pick({ goal: "Classify this" });
    assert.deepEqual([d.model, d.price_source], ["tiny", "live"], cache);
  }
});

test("a cache dated in the future is not trusted", async () => {
  const good = { fetched_at: 1e12, models: { "acme/tiny": { prompt: 5e-8, completion: 2e-7, context_length: 16000, capabilities: [] } } };
  assert.equal((await fixedPrices(load("fixture-prices.json"), JSON.stringify(good)).get()).source, "live");
});

test("strict YAML and identifiers", () => {
  const dir = tmp();
  const cases: [string, RegExp][] = [
    ["models:\n  - {id: a/b, access: openrouter, quality: 3, id: c/d}\n", /parse/],
    ["models:\n  - {id: a/b, access: openrouter, quality: 3}\nsettings: {strict_quality: yes}\n", /strict_quality/],
    ["models:\n  - {id: a/b, access: openrouter, quality: 3, context_window: 1_000_000}\n", /context_window/],
    ["models:\n  - {id: 'a b', access: openrouter, quality: 3}\n", /model id/],
    ["models:\n  - {id: a/b, access: openrouter, quality: 3, base_url: 'file:///etc/passwd'}\n", /base_url/],
    ["models:\n  - {id: a/b, access: openrouter, quality: 3, api_key_env: 'A B'}\n", /api_key_env/],
    ["models:\n  - !!js/function 'function(){}'\n", /parse/],
  ];
  for (const [text, message] of cases) {
    writeFileSync(join(dir, "c.yaml"), text);
    assert.throws(() => loadConfig(join(dir, "c.yaml")), (e: Error) => e instanceof ConfigError && message.test(e.message), text);
  }
  writeFileSync(join(dir, "c.yaml"), "models:\n  - {id: no/yes, access: openrouter, quality: 3.0, strengths: [on, off]}\n");
  const m = loadConfig(join(dir, "c.yaml")).models[0];
  assert.deepEqual([m.id, m.provider, m.quality, m.strengths], ["no/yes", "no", 3, ["on", "off"]]);
});

test("inherited property names are not treated as known values", async () => {
  const picker = new ModelPicker(load("fixture-config.json"), { prices: prices() });
  for (const word of ["constructor", "__proto__", "toString", "hasOwnProperty"]) {
    await assert.rejects(picker.pick({ goal: "x", complexity: word }), TypeError, word);
  }
  const raw = load("fixture-config.json");
  raw.models[0].provider = "constructor";
  assert.equal(parseConfig(raw).models[0].api_key_env, "CONSTRUCTOR_API_KEY");
});

test("odd pick inputs are rejected, JSON-style numbers accepted", async () => {
  const picker = new ModelPicker(load("fixture-config.json"), { prices: prices() });
  assert.equal((await picker.pick({ goal: "Chat", complexity: 3.0, input_tokens: 10.0, min_quality: 2.0 })).analysis.complexity, 3);
  const bad: any[] = [{ goal: "x", complexity: "٣" }, { goal: "x", complexity: true }, { goal: "x", complexity: 2.5 }, { goal: "x", input_tokens: 1e30 },
    { goal: "x", needs: "tools" }, { goal: "x", needs: [null] }, { goal: "x", min_quality: "3" }, { goal: 5 }, { goal: ["code"] }, { goal: "\t\n ", task: " " }, null];
  for (const opts of bad) await assert.rejects(picker.pick(opts), TypeError, JSON.stringify(opts));
});

test("garbage from a custom classifier is contained", async () => {
  for (const junk of [null, 5, "x", { complexity: "4" }, { complexity: 4.5 }, { complexity: true }] as any[]) {
    const d = await new ModelPicker(classifierConfig(), { prices: prices(), classifier: () => junk }).pick({ goal: "Help me" });
    assert.equal(d.analysis.method, "rules");
    assert.match(d.warnings[0], /failed/);
  }
  const weird = () => ({ complexity: 99, capabilities: { tools: true }, category: "constructor" }) as any;
  const d = await new ModelPicker(classifierConfig(), { prices: prices(), classifier: weird }).pick({ goal: "Help me" });
  assert.deepEqual([d.analysis.complexity, d.analysis.capabilities, d.analysis.category], [5, [], null]);
});

test("a huge goal is clipped, and concurrent picks share one price request", async () => {
  const picker = new ModelPicker(load("fixture-config.json"), { prices: prices() });
  const d = await picker.pick({ goal: "classify " + "x".repeat(3_000_000) + " architecture" });
  assert.equal(d.analysis.category, "classification");
  assert.ok(d.analysis.signals.some((s) => s.includes("first 20000")));
  let fetches = 0;
  const slow = new OpenRouterPrices({ cachePath: join(tmp(), "p.json"), fetcher: async () => (fetches++, await new Promise((r) => setTimeout(r, 20)), load("fixture-prices.json")) });
  const burst = new ModelPicker(load("fixture-config.json"), { prices: slow });
  await Promise.all(Array.from({ length: 100 }, () => burst.pick({ goal: "Classify this" })));
  assert.equal(fetches, 1);
});
