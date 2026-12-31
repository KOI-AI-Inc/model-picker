# model-picker

**Helps an AI agent choose which AI model to use, so you get good results without overpaying.**

AI models come in different sizes. Big ones are smart and expensive; small ones are fast and
cheap. Most of what an agent does (sorting, summarizing, small edits) does not need the biggest
model, but some of it (hard debugging, planning, proofs) does. `model-picker` looks at what the
agent is about to do and answers one question:

> *Of the models my organization allows, which is the cheapest one that is good enough for this?*

```python
from model_picker import ModelPicker

picker = ModelPicker.from_file("model-picker.yaml")

picker.pick(goal="Support bot", task="Label this ticket's sentiment").model
# -> "claude-haiku-5-5"   (easy job, cheap model)

picker.pick(goal="Support bot", task="Debug the failing unit tests in billing").model
# -> a stronger model     (harder job)
```

> **An open source project from [KOI AI Inc.](https://github.com/KOI-AI-Inc)**, released under the
> [Apache License 2.0](LICENSE). You are free to use, change and share it, including commercially.

It only **recommends** a model. It never calls the model for you and never sits between your
agent and the model.

---

## Contents

- [The ideas in 60 seconds](#the-ideas-in-60-seconds)
- [Quick start (Python)](#quick-start-python)
- [Quick start (TypeScript)](#quick-start-typescript)
- [Step 1: write your config file](#step-1-write-your-config-file)
- [Step 2: ask for a model](#step-2-ask-for-a-model)
- [Step 3: plug it into your agent framework](#step-3-plug-it-into-your-agent-framework)
- [Reading the answer](#reading-the-answer)
- [How a pick is made](#how-a-pick-is-made)
- [Troubleshooting](#troubleshooting)
- [Developer documentation](#developer-documentation)
- [License](#license)

---

## The ideas in 60 seconds

| Word | What it means here |
| --- | --- |
| **Model** | An AI system you can send text to, such as Claude Sonnet or Gemini Flash. |
| **Agent** | A program that uses a model to do a job in several steps. |
| **Goal** | What the agent is for overall: "Maintain the billing service". |
| **Task** | The one step it is doing right now: "Rename this variable". |
| **Token** | The unit models charge by, roughly ¾ of a word. Prices are in dollars per million tokens. |
| **Quality tier** | A score from 1 (basic) to 5 (best) that **you** give each model. |
| **Allow-list / config** | One file listing the models your organization permits, with their tiers. |
| **OpenRouter** | A service that offers many models behind one account. We also read its public price list. |

The picker reads your config, works out how hard the job is (1 to 5), and returns the cheapest
allowed model whose tier is at least that high.

## Quick start (Python)

You need Python 3.10 or newer. From the folder you cloned this repository into:

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install ./python
```

```bash
cp model-picker.example.yaml model-picker.yaml
```

```bash
python -m model_picker pick --goal "Support bot" --task "Summarize this thread briefly" --no-classifier
```

You should see a block of JSON whose first line is the chosen model. No API key is needed for
this: prices come from a public list, and `--no-classifier` keeps the picker from calling any model.

## Quick start (TypeScript)

You need Node.js 18 or newer.

```bash
cd typescript && npm install && npm run build
```

```ts
import { ModelPicker } from "model-picker";

const picker = ModelPicker.fromFile("model-picker.yaml");
const decision = await picker.pick({ goal: "Support bot", task: "Summarize this thread briefly" });
console.log(decision.model, decision.reason);
```

Both languages read the same config file and give the same answers. Field names are
`snake_case` in both, on purpose, so anything you learn in one applies to the other.

---

## Step 1: write your config file

Copy [model-picker.example.yaml](model-picker.example.yaml) to `model-picker.yaml` and edit it.
This is the whole idea in a few lines:

```yaml
version: 1

models:
  # A model you call straight from its maker (here, Anthropic).
  - id: claude-sonnet-5-6                        # the name you use when calling the model
    provider: anthropic
    access: direct
    openrouter_id: anthropic/claude-sonnet-5.6   # only used to look up its price
    quality: 4                                   # your judgement, 1 (basic) to 5 (best)
    strengths: [coding, writing]                 # optional: what it is especially good at

  # A model you call through OpenRouter.
  - id: google/gemini-3.5-flash                  # OpenRouter's name for it
    access: openrouter
    quality: 3
```

The model names and tiers in the example file are placeholders. Replace them with the models
your organization actually allows.

Where the picker looks for the file, in order: the path you pass in, the `MODEL_PICKER_CONFIG`
environment variable, then `model-picker.yaml` / `.yml` / `.json` in the current folder.

### Every field for a model

| Field | Needed? | What it does |
| --- | --- | --- |
| `id` | yes | The model name your agent uses when calling the model. |
| `access` | yes | `direct` (you call the maker's API) or `openrouter`. |
| `quality` | yes | Your tier for it, a whole number 1 to 5. |
| `provider` | for `direct` | `anthropic`, `openai`, `google`, or any short name. Worked out from the id for `openrouter`. |
| `openrouter_id` | for `direct`, unless you set `fallback_pricing` | Which OpenRouter entry to read this model's price from. |
| `strengths` | no | Kinds of work where it counts one tier higher: `coding`, `reasoning`, `math`, `research`, `writing`, `summarization`, `extraction`, `classification`, `translation`, `chat`. |
| `fallback_pricing` | no | `{input_per_mtok: 0.10, output_per_mtok: 0.50}` in US dollars per million tokens, used when live prices cannot be fetched. |
| `capabilities` | no | Override what it can do: any of `tools`, `vision`, `json`. Normally read from OpenRouter. |
| `context_window` | no | Override the most tokens it can take at once. |
| `api_key_env` | no | Name of the environment variable that holds its key. Defaults to `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, or `<PROVIDER>_API_KEY`. |
| `base_url` | no | A custom OpenAI-compatible endpoint (`http://` or `https://`). |

### Optional settings

```yaml
settings:
  min_quality: 1              # never pick below this tier
  strict_quality: false       # true = raise an error if nothing is good enough (default: use the best available and warn)
  price_cache_ttl_hours: 24   # how long downloaded prices are reused
  price_cache_path: null      # where to keep them (default ~/.cache/model-picker/openrouter-models.json)
  classifier:
    enabled: true             # may the picker ask a cheap model when it is unsure how hard a job is?
    model: null               # which one (null = the cheapest allowed model that has an API key set)
    confidence_threshold: 0.65
    timeout_seconds: 15
```

The file is checked strictly so mistakes fail loudly instead of silently changing which models
are allowed: unknown or repeated keys are errors, and `yes` / `on` are not accepted in place of
`true`.

## Step 2: ask for a model

```python
decision = picker.pick(
    goal="Maintain the billing service",          # what the agent is for
    task="Debug the failing unit tests",          # this step (leave out to pick once for the whole agent)
)
```

You can give hints when you know more than the text says. All are optional:

| Hint | Example | Effect |
| --- | --- | --- |
| `complexity` | `4` or `"high"` | You decide how hard it is (1 to 5, or `low` / `medium` / `high`); the picker skips guessing. |
| `needs` | `["tools", "vision"]` | Only consider models that can call tools / read images / return JSON. |
| `input_tokens`, `output_tokens` | `20000`, `1500` | Expected size of one call, for the cost estimate and to rule out models that cannot fit it. |
| `min_quality` | `3` | A floor for this one call. |
| `use_classifier` | `False` | Rules only; never call a model to judge difficulty. |

**Pick once or pick per step?** Either. Passing only a `goal` suits an agent that keeps one
model for its whole run. Passing a `task` each time lets easy steps go to cheap models and hard
steps to strong ones, which is where most of the savings come from.

Python also has `await picker.apick(...)`. Create one `ModelPicker` and reuse it; it remembers prices.

## Step 3: plug it into your agent framework

The decision tells you which model to use. Adapters turn it into the object your framework wants.

**LangChain / LangGraph** (`pip install "./python[langchain]"` plus your provider's package, e.g. `langchain-anthropic`)

```python
from model_picker.adapters.langchain import to_langchain
llm = to_langchain(decision)          # a ready-to-use chat model
```

**CrewAI** (`pip install "./python[crewai]"`; needs Python 3.13 or older, and `crewai[anthropic]` etc. for makers you call directly)

```python
from model_picker.adapters.crewai import to_crewai
agent = Agent(role="...", goal="...", backstory="...", llm=to_crewai(decision))
```

**Google ADK** (`pip install "./python[adk]"`)

```python
from model_picker.adapters.adk import to_adk
agent = Agent(name="helper", model=to_adk(decision))
```

**Anything else** that speaks the OpenAI API or uses LiteLLM-style names:

```python
from model_picker.adapters import openai_client_kwargs, litellm_model_id
client = OpenAI(**openai_client_kwargs(decision))    # then use model=decision.model
name = litellm_model_id(decision)                    # e.g. "anthropic/claude-sonnet-5-6"
```

**TypeScript:** `toLangChain` from `model-picker/adapters/langchain`, `openaiClientOptions` and
`litellmModelId` from `model-picker/adapters`, and `toAdk` from `model-picker/adapters/adk`
(Gemini models called directly only).

**As a tool the agent calls itself (MCP).** Both languages ship a server with two tools,
`pick_model` and `list_models`. Add it to any MCP-capable agent:

```json
{
  "mcpServers": {
    "model-picker": {
      "command": "model-picker-mcp",
      "args": ["--config", "/full/path/to/model-picker.yaml"]
    }
  }
}
```

`model-picker-mcp` is installed by `pip install "./python[mcp]"`. The Node version is
`node typescript/dist/src/mcp-server.js --config ...`.

## Reading the answer

```jsonc
{
  "model": "claude-sonnet-5-6",        // use this
  "provider": "anthropic",
  "access": "direct",                  // or "openrouter"
  "api_key_env": "ANTHROPIC_API_KEY",  // which environment variable holds the key (never the key itself)
  "quality": 4,
  "estimated_cost_usd": 0.014,         // for one call of the expected size
  "reason": "Cheapest of 2 allowed model(s) at quality tier 4+ for a coding task of complexity 4/5",
  "analysis": {
    "category": "coding", "complexity": 4, "required_quality": 4,
    "method": "rules",                 // "rules", "hint" (you said), or "classifier" (a model judged)
    "confidence": 0.8,
    "signals": ["category coding: debug*, unit test*", "harder: production"]
  },
  "fallbacks": ["claude-opus-5-6"],    // good next choices if the call fails
  "candidates": [ /* every allowed model, with why it was or was not chosen */ ],
  "price_source": "live",              // "live", "cache", "stale-cache" or "config"
  "warnings": []                       // anything you should know, e.g. prices were stale
}
```

Always glance at `warnings`. An empty list means the pick was made with current prices and the
quality bar was met.

## How a pick is made

```mermaid
flowchart TD
    A[goal + task + hints] --> B[Keyword rules: category, complexity 1-5, capabilities]
    B --> C{Confident?}
    C -- yes --> E
    C -- no, and a classifier is available --> D[Ask the cheapest allowed model]
    D -- usable answer --> E
    D -- error, timeout or nonsense: keep the rules' estimate --> E
    E[Required tier = complexity, raised to any min_quality] --> F[Drop models lacking a capability, context room, or a price]
    F --> G[Cheapest model at or above the tier]
    G --> H[Decision with reason, fallbacks, warnings]
```

1. **Rules first.** Words in the text are matched against [shared/rules.json](shared/rules.json):
   "debug" suggests coding, "architecture" makes it harder, "typo" makes it easier, "screenshot"
   means the model must read images. When there is a task, the task alone sets the difficulty, so
   a grand-sounding goal does not make every small step expensive.
2. **A model's opinion only when needed.** If the rules are unsure and you allow it, the cheapest
   allowed model is asked to rate the job. If it is slow, down, or answers nonsense, the rules'
   estimate is used and a warning is added. A pick never fails because of the classifier.
3. **Filter, then choose the cheapest that clears the bar.** A model counts one tier higher for
   work listed in its `strengths`.
4. **If nothing clears the bar**, the best available model is returned with a warning, or an
   error is raised when `strict_quality: true`.

**Where prices come from.** [OpenRouter's public model list](https://openrouter.ai/api/v1/models)
(no key needed), saved on disk for 24 hours. If it cannot be reached: the saved copy is used even
if old; failing that, the `fallback_pricing` in your config; a model with no price at all is
skipped. For `direct` models, OpenRouter's price stands in for the maker's own price.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `No config found` | Pass the path, or set `MODEL_PICKER_CONFIG`, or create `model-picker.yaml` in the folder you run from. |
| `unknown key(s) ...` | A typo in the config. The message names it. |
| `a direct model needs openrouter_id (for live prices) or fallback_pricing` | Add one of the two so the picker can price that model. |
| `No allowed model can serve this request` | The message lists why each model was ruled out (missing capability, too small, no price). Loosen `needs`, or allow a model that fits. |
| Warning: `no classifier model has an API key set` | Harmless. Set a key for one allowed model to enable the second opinion, or set `classifier.enabled: false` to silence it. |
| Warning: `using cached prices ...h old` | The price list could not be downloaded; the last saved copy was used. |
| It picks a weaker model than you expected | Look at `analysis.signals`. Pass `complexity` or `min_quality` yourself, raise `settings.min_quality`, or remove a `strengths` entry that is lifting a model a tier. |
| `import model_picker` fails after `pip install -e` on macOS | Python 3.13+ skips path files that macOS has marked hidden (common inside `.venv` in a synced folder). Run `chflags nohidden .venv/lib/python*/site-packages/*.pth`, or install without `-e`. |
| CrewAI will not install | It needs Python 3.13 or older at the time of writing. |

---

# Developer documentation

Everything below is for people changing the picker itself.

## Repository layout

```
model-picker.example.yaml   Example allow-list
shared/                     Single source of truth shared by both languages
  rules.json                Keyword rules (categories, harder/easier words, capability words)
  fixture-config.json       Test allow-list
  fixture-prices.json       Test price list in OpenRouter's response shape
  parity-inputs.json        Hand-written requests
  parity-cases.json         Expected results for those requests (generated)
python/                     Python package (src/model_picker) and tests
typescript/                 TypeScript package (src) and tests
tools/                      Adversarial test harnesses
```

## Architecture

The two packages are deliberately the same program written twice, module for module:

| Concern | Python (`python/src/model_picker/`) | TypeScript (`typescript/src/`) |
| --- | --- | --- |
| Data types, errors | `types.py` | `types.ts` |
| Config loading and validation | `config.py`, `_yaml.py` | `config.ts` |
| Prices: fetch, validate, cache | `pricing.py` | `pricing.ts` |
| Keyword rules | `analyzer.py` + `rules.json` | `analyzer.ts` + `rules.json` |
| LLM second opinion | `classifier.py` | `classifier.ts` |
| HTTP with deadline and size cap | `_http.py` | `http.ts` |
| Shared validation helpers | `_util.py` | `util.ts` |
| The pick itself | `picker.py` | `picker.ts` |
| Framework adapters | `adapters/` | `adapters/` |
| MCP server | `mcp_server.py` | `mcp-server.ts` |
| CLI | `__main__.py` | (none) |

A pick flows `picker` → `pricing` (get a price table) → `analyzer` (rules) → optionally
`classifier` → the selection step in `picker` (filter and rank). Only `pricing` and `classifier`
touch the network, and both go through the small HTTP helper.

Design choices worth knowing before you change things:

- **No runtime dependencies beyond a YAML parser.** Frameworks, the MCP SDK and provider SDKs are
  optional and imported lazily inside the adapter or server that needs them.
- **Decisions are explainable.** Every pick carries the reason, the signals that fired, and why
  each other model lost. Keep that true when adding logic.
- **Nothing outside the process is trusted.** The price list, the cache file, the classifier's
  reply and the caller's arguments are all validated; a bad value is skipped or rejected, never
  allowed to crash a pick or produce a non-finite cost.
- **The classifier can only fail soft.** Any error, timeout or malformed reply falls back to the
  rules with a warning.
- **Secrets stay in the environment.** A decision names the environment variable; the key is read
  only at the moment of a classifier call or inside an adapter, and is sent only to that model's
  configured endpoint.

## Setting up

```bash
cd python && python3 -m venv .venv && .venv/bin/pip install -e ".[dev,mcp]"
```

```bash
cd typescript && npm install
```

## Running the tests

```bash
cd python && .venv/bin/python -m pytest
```

```bash
cd typescript && npm test
```

The unit tests need no network and no API keys. The Python tests import from `src/` directly, so
they work even if the editable install does not.

## How the two languages are kept identical

- `shared/rules.json` is the source of the rules. Each package bundles a copy, and a test in each
  suite fails if a copy differs from the source.
- `shared/parity-cases.json` holds requests and the exact expected result. It is generated by the
  Python implementation and both test suites must reproduce it.
- `tools/adversarial.py` runs thousands of generated inputs through both and fails on any
  difference (see below).

To change the rules, edit `shared/rules.json`, then:

```bash
cp shared/rules.json python/src/model_picker/rules.json && cp shared/rules.json typescript/src/rules.json
```

```bash
python/.venv/bin/python python/tests/gen_parity.py
```

Then review the diff of `shared/parity-cases.json`: it shows exactly which picks your change
moved. Any logic change must be made in both languages in the same commit.

## Adversarial testing

Two harnesses try to break the picker. Both need the TypeScript package built
(`cd typescript && npm run build`).

**Differential fuzzing.** Hostile inputs go to both implementations; any crash, any difference
between them, or any broken guarantee is a failure:

```bash
python/.venv/bin/python tools/adversarial.py --seed 1 --cases 5000
```

It covers random goal/task text (keywords mixed with regex metacharacters, control characters,
emoji, very long strings, look-alike Unicode), invalid option values, about 150 malformed configs,
about 100 hostile config files (YAML type tricks, repeated keys, unsafe tags, alias bombs, bad
JSON), about 200 malformed price lists and corrupt cache files, and malformed classifier output.
Guarantees checked on every successful pick: the model is on the allow-list, the cost is finite
and non-negative, required capabilities and context size are satisfied, nothing eligible is
cheaper, and a missed quality bar always carries a warning.

**End-to-end attacks.** Real processes, real sockets, dummy keys, all on `127.0.0.1`:

```bash
python/.venv/bin/python tools/adversarial_e2e.py
```

| Area | What is thrown at it |
| --- | --- |
| Model endpoint | A local server that returns errors, HTML, broken or wrong-shaped JSON, a 260 MB body, a response dripped one byte at a time, redirects, dropped connections, and an error body that echoes the API key |
| MCP servers | Wrong types, out-of-range numbers, unknown tools, 200 kB input, control characters, prompt injection in the goal, then a check that the server still answers correctly; startup with a missing config |
| Command line | Missing or impossible arguments, missing config, shell-looking text |
| Load | A 2 MB goal, an allow-list of 5,000 models, 400 simultaneous picks on a cold cache |
| Cache location | A directory, a read-only folder, a symlink loop, and Python and Node writing the same cache file at once |

Run any one area by name: `tools/adversarial_e2e.py endpoint` (or `mcp`, `cli`, `load`, `cache`).

What these found and fixed is recorded as regression tests at the bottom of
`python/tests/test_picker.py` and `typescript/test/picker.test.ts`.

## Common changes

**Add a category or keyword.** Edit `shared/rules.json`, copy it into both packages, regenerate
the parity cases. A keyword ending in `*` matches any word starting with it. Matching is
case-insensitive and whole-word.

**Add a capability** (say `audio`). Add it to `CAPABILITIES` in `types.py` and `types.ts`, to
`capabilities` in `rules.json`, and to the capability detection in `parse_openrouter_models` /
`parseOpenRouterModels`.

**Add a framework adapter.** Add `adapters/<name>.py` (and `.ts` if the framework has a JS
version). Import the framework inside the function so it stays optional, build on
`litellm_model_id` or `openai_client_kwargs`, add an extra in `pyproject.toml`, and document it above.

**Add a price source.** `OpenRouterPrices` takes a `fetcher` that returns data in OpenRouter's
`/models` shape; pass your own with `ModelPicker(config, prices=OpenRouterPrices(fetcher=...))`.

## Limits you should know about

- **The rules read English keywords.** Text in other languages, or with no recognizable words,
  gets the default complexity of 3 unless the classifier is on or you pass `complexity`.
- **Text can argue for a cheaper model.** Words like "simple" lower the rules' estimate by at most
  two levels, and a classifier model can be talked into a low rating by the text it is rating.
  If the goal or task comes from an untrusted source, set `min_quality` (per call or in settings)
  or pass `complexity` yourself.
- **Only the first 20,000 characters** of each of the goal and task are analysed.
- **Prices for `direct` models are OpenRouter's**, which can differ from the maker's own.
- **Not verified against live services:** the built-in classifier call was tested against a local
  server and stubs, not against a real provider; the TypeScript LangChain adapter was not run
  against the real LangChain.js package; the Python adapters were checked by constructing real
  LangChain, CrewAI and ADK model objects, without sending a request.
- **Cost is an estimate for one call** of the size you gave (default 2,000 tokens in, 1,000 out),
  not a bill.

---

# License

`model-picker` is an open source project from KOI AI Inc., licensed under the
[Apache License, Version 2.0](LICENSE). Copyright 2026 KOI AI Inc.

In short: you may use, modify and distribute it, including in commercial products, provided you
keep the license and copyright notices ([LICENSE](LICENSE) and [NOTICE](NOTICE)) and say what you
changed. It comes with no warranty. The license text is the authority; this summary is not legal advice.

Contributions are welcome. Unless you state otherwise, anything you submit for inclusion is
licensed under the same terms.
