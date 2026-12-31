/** Node side of tools/adversarial_e2e.py. Usage: node e2e-helper.js <mode> <json-args> */

import { readFileSync } from "node:fs";
import { ModelPicker, OpenRouterPrices } from "../src/index.js";

const mode = process.argv[2];
const args = JSON.parse(readFileSync(process.argv[3], "utf8"));
const started = Date.now();

if (mode === "pick") {
  // {config, opts}: one pick from a config file; prints the decision or the error.
  try {
    const d = await ModelPicker.fromFile(args.config).pick(args.opts);
    console.log(JSON.stringify({ decision: d, ms: Date.now() - started }));
  } catch (e) {
    console.log(JSON.stringify({ error: (e as Error).name, message: (e as Error).message, ms: Date.now() - started }));
  }
} else if (mode === "burst") {
  // {config, prices, cachePath, n}: n concurrent picks on a cold cache; reports how many fetches happened.
  let fetches = 0;
  const prices = new OpenRouterPrices({
    cachePath: args.cachePath,
    fetcher: async () => {
      fetches++;
      await new Promise((r) => setTimeout(r, 50));
      return args.prices;
    },
  });
  const picker = new ModelPicker(args.config, { prices });
  const out = await Promise.all(Array.from({ length: args.n }, (_, i) => picker.pick({ goal: i % 2 ? "Classify this" : "Plan the strategy" })));
  console.log(JSON.stringify({ fetches, models: [...new Set(out.map((d) => d.model))].sort(), ms: Date.now() - started }));
} else if (mode === "perf") {
  // {config, prices, cachePath, goal, n}: time n picks of a large goal.
  const prices = new OpenRouterPrices({ cachePath: args.cachePath, fetcher: () => args.prices });
  const picker = new ModelPicker(args.config, { prices });
  await picker.pick({ goal: "warm up" });
  const t = Date.now();
  let model = "";
  for (let i = 0; i < args.n; i++) model = (await picker.pick({ goal: args.goal })).model;
  console.log(JSON.stringify({ model, ms_per_pick: (Date.now() - t) / args.n }));
}
