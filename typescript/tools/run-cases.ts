/** Runs adversarial cases from a JSON file and prints normalized results. Driven by tools/adversarial.py. */

import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseReply } from "../src/classifier.js";
import { ConfigError, ModelPicker, NoEligibleModelError, OpenRouterPrices, loadConfig, parseConfig } from "../src/index.js";

const job = JSON.parse(readFileSync(process.argv[2], "utf8"));
const dir = mkdtempSync(join(tmpdir(), "mp-adv-"));
let n = 0;

function errName(e: unknown): string {
  if (e instanceof ConfigError) return "ConfigError";
  if (e instanceof NoEligibleModelError) return "NoEligibleModelError";
  // The library signals bad caller input with TypeError; engine TypeErrors (real bugs) have these shapes.
  const engine = /(Cannot read|Cannot convert|is not a function|is not iterable|is not defined|of undefined|of null|in operator)/;
  if (e instanceof TypeError && !engine.test((e as Error).message)) return "InvalidInput";
  return `CRASH:${(e as Error)?.name}:${(e as Error)?.message}`;
}

function prices(payload: unknown, cacheText?: string, now = 1000) {
  const cachePath = join(dir, `p${n++}.json`);
  if (cacheText !== undefined) writeFileSync(cachePath, cacheText);
  return new OpenRouterPrices({
    cachePath,
    ttlHours: 1,
    clock: () => now,
    fetcher: () => {
      if (payload === "__FAIL__") throw new Error("offline");
      return payload;
    },
  });
}

async function pick(config: unknown, p: OpenRouterPrices, input: any, classifier?: any) {
  const d: any = await new ModelPicker(config as any, { prices: p, classifier }).pick(input);
  const warnings = d.warnings.length;
  delete d.warnings;
  if (d.analysis.method === "classifier") d.analysis.signals = d.analysis.signals.slice(0, -1);
  return { ...d, warnings };
}

const out: unknown[] = [];
for (const c of job.cases) {
  try {
    if (c.kind === "pick") out.push(await pick(job.config, prices(job.prices), c.input));
    else if (c.kind === "config") out.push({ ok: parseConfig(c.raw).models.map((m) => [m.id, m.provider, m.api_key_env]) });
    else if (c.kind === "prices") out.push(await pick(job.config, prices(c.payload, c.cache, c.now), { goal: "Classify this" }));
    else if (c.kind === "file") {
      const path = join(dir, `cfg${n++}${c.ext !== "/" ? c.ext : ""}`);
      if (c.text !== null) writeFileSync(path, c.text);
      else if (c.ext === "/") mkdirSync(path);
      out.push({ ok: loadConfig(path).models.map((m) => [m.id, m.provider, m.api_key_env, m.quality, m.access]) });
    } else if (c.kind === "reply") {
      try {
        out.push(parseReply(c.text));
      } catch {
        out.push({ error: "rejected" });
      }
    }
    else if (c.kind === "classifier") {
      const cfg = structuredClone(job.config);
      cfg.settings.classifier.enabled = true;
      out.push(await pick(cfg, prices(job.prices), { goal: "Help me" }, () => c.result));
    }
  } catch (e) {
    out.push({ error: errName(e) });
  }
}
process.stdout.write(JSON.stringify(out));
