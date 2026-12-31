# model-picker

A lightweight model picker for agents. An organization lists the models it allows
in one config file; an agent describes its goal and task; the picker returns the
cheapest allowed model that is good enough for that work.

It is a picker, not a proxy: it never sits in the path of your model calls.

- **Python** (`python/`) and **TypeScript** (`typescript/`) libraries with the same config, behaviour and output shape
- **MCP server** in both languages, so an agent can ask for a model as a tool call
- **Adapters** for LangChain / LangGraph, CrewAI and Google ADK, plus helpers for anything OpenAI- or LiteLLM-compatible
- **Live prices** from [OpenRouter's public model list](https://openrouter.ai/api/v1/models), cached on disk

## How a pick is made

1. **Size up the work.** Keyword rules ([shared/rules.json](shared/rules.json)) assign a category
   (coding, reasoning, summarization, …), a complexity from 1 to 5, and any required
   capabilities (`tools`, `vision`, `json`). When a task is given it decides the complexity,
   and the goal only helps with category, so an agent with an ambitious goal still sends easy
   steps to a cheap model.
2. **Ask an LLM only if the rules are unsure.** If the rules' confidence is below
   `confidence_threshold`, the cheapest allowed model that has an API key set classifies the
   work instead. If that is unavailable or fails, the rules' estimate is used and the decision
   carries a warning. A caller-supplied `complexity` skips both.
3. **Filter.** Drop models that lack a required capability, whose context window is too small
   for the expected tokens, or that have no price.
4. **Choose.** Required quality tier = complexity (raised to any `min_quality`). Among models at
   or above that tier, pick the lowest estimated cost for one call. A model counts one tier
   higher for categories listed in its `strengths`.
5. **Explain.** The decision includes the reason, the analysis, ranked fallbacks, why each
   other model was not chosen, where the prices came from, and any warnings.

If no model reaches the required tier, the highest tier available is returned with a warning,
or an error is raised when `strict_quality: true`.

## Config

Copy [model-picker.example.yaml](model-picker.example.yaml) to `model-picker.yaml` (YAML or JSON).
The picker looks for an explicit path, then `$MODEL_PICKER_CONFIG`, then
`model-picker.{yaml,yml,json}` in the working directory.

```yaml
version: 1
settings:
  min_quality: 1              # never pick below this tier
  strict_quality: false       # error instead of best effort when the bar can't be met
  price_cache_ttl_hours: 24
  classifier:
    enabled: true
    model: null               # null = cheapest allowed model with an API key set
    confidence_threshold: 0.65
models:
  - id: claude-sonnet-5-6     # the id your agent calls the model with
    provider: anthropic
    access: direct            # called at the provider
    openrouter_id: anthropic/claude-sonnet-5.6   # used only to look up prices
    quality: 4                # your tier, 1 (basic) to 5 (best)
    strengths: [coding, writing]
  - id: google/gemini-3.5-flash
    access: openrouter        # called through OpenRouter; id is the OpenRouter id
    quality: 3
```

Per-model fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Model id the agent uses when calling the model |
| `access` | yes | `direct` (provider API) or `openrouter` |
| `quality` | yes | Org-assigned tier, 1 to 5 |
| `provider` | for `direct` | `anthropic`, `openai`, `google`, or any name; inferred from the id for `openrouter` |
| `openrouter_id` | for `direct`, unless `fallback_pricing` is set | OpenRouter id to price this model by |
| `strengths` | no | Categories where the model counts one tier higher: `coding`, `reasoning`, `math`, `research`, `writing`, `summarization`, `extraction`, `classification`, `translation`, `chat` |
| `fallback_pricing` | no | `{input_per_mtok, output_per_mtok}` in USD, used when no live or cached price exists |
| `capabilities` | no | Override of `tools` / `vision` / `json` (otherwise read from OpenRouter) |
| `context_window` | no | Override in tokens |
| `api_key_env` | no | Env var holding the key; defaults to `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, or `<PROVIDER>_API_KEY` |
| `base_url` | no | Custom OpenAI-compatible endpoint |

Unknown keys are rejected, so typos fail loudly.

### Prices and working offline

Prices come from OpenRouter's public model list (no API key) and are cached at
`~/.cache/model-picker/openrouter-models.json` for `price_cache_ttl_hours`. If a refresh fails,
the stale cache is used; with no cache, each model's `fallback_pricing` is used; a model with
neither is skipped. `decision.price_source` says which applied: `live`, `cache`, `stale-cache`
or `config`. For `direct` models the OpenRouter price is a proxy for the provider's own price.

## Python

```bash
pip install -e "python[mcp]"
```

Extras: `mcp`, `langchain`, `crewai`, `adk`. Each framework also needs its own package for the
providers you call directly (for example `langchain-anthropic`, or `crewai[anthropic]`).
CrewAI currently needs Python 3.13 or older.

```python
from model_picker import ModelPicker

picker = ModelPicker.from_file("model-picker.yaml")   # create once, reuse

# Once per agent, from its goal
decision = picker.pick(goal="Triage inbound support tickets")

# Or per task
decision = picker.pick(
    goal="Maintain the billing service",
    task="Debug the failing unit tests in the invoice module",
    needs=["tools"],            # optional hints
    input_tokens=20_000,
)

decision.model        # "claude-sonnet-5-6"
decision.access       # "direct" | "openrouter"
decision.reason       # why this model
decision.fallbacks    # next-best models to retry with
decision.to_dict()    # everything, JSON-serializable
```

`await picker.apick(...)` is the async form. Other `pick` arguments: `complexity`
(1-5 or `"low"`/`"medium"`/`"high"`), `output_tokens`, `min_quality`, `use_classifier=False`.
Pass `classifier=my_fn` to `ModelPicker` to use your own `(goal, task) -> {"complexity": 1-5, ...}`
function instead of the built-in LLM call.

Framework adapters:

```python
from model_picker.adapters.langchain import to_langchain   # LangChain / LangGraph chat model
from model_picker.adapters.crewai import to_crewai         # crewai.LLM
from model_picker.adapters.adk import to_adk               # value for ADK's Agent(model=...)
from model_picker.adapters import litellm_model_id, openai_client_kwargs   # anything else

llm = to_langchain(decision)
agent = crewai.Agent(role="...", goal="...", backstory="...", llm=to_crewai(decision))
agent = google.adk.agents.Agent(name="...", model=to_adk(decision))
```

CLI: `python -m model_picker pick --goal "..." --task "..."` and `python -m model_picker models`.

## TypeScript

```bash
cd typescript && npm install && npm run build
```

```ts
import { ModelPicker } from "model-picker";
import { toLangChain } from "model-picker/adapters/langchain";
import { openaiClientOptions } from "model-picker/adapters";

const picker = ModelPicker.fromFile("model-picker.yaml");
const decision = await picker.pick({
  goal: "Maintain the billing service",
  task: "Debug the failing unit tests in the invoice module",
  needs: ["tools"],
});

const llm = await toLangChain(decision);                    // LangChain.js / LangGraph.js
const client = new OpenAI(openaiClientOptions(decision));   // any OpenAI-compatible client
```

Field names are snake_case in both languages so configs, decisions and MCP output are interchangeable.
`toAdk` (in `model-picker/adapters/adk`) covers Gemini models called directly.

## MCP server

Both servers speak stdio and expose the same two tools: `pick_model` and `list_models`.

```bash
model-picker-mcp --config /path/to/model-picker.yaml          # Python (pip install "model-picker[mcp]")
node typescript/dist/src/mcp-server.js --config /path/to/model-picker.yaml
```

Example client entry:

```json
{
  "mcpServers": {
    "model-picker": {
      "command": "model-picker-mcp",
      "args": ["--config", "/path/to/model-picker.yaml"]
    }
  }
}
```

## Development

```bash
cd python && python -m venv .venv && .venv/bin/pip install -e ".[dev,mcp]" && .venv/bin/python -m pytest
cd typescript && npm install && npm test
```

On macOS with Python 3.13+, an editable install inside a folder the system marks hidden (such as
`.venv` in a synced Documents folder) can fail to import, because Python skips hidden `.pth` files.
If `import model_picker` fails, run `chflags nohidden .venv/lib/python*/site-packages/*.pth`.
The tests do not depend on this; they import from `src/` directly.

The two implementations are kept in step by shared fixtures in [shared/](shared/):

- `rules.json` is the source of the keyword rules; each package bundles a copy and a test fails if a copy drifts.
- `parity-cases.json` holds picks generated by the Python implementation (`python tests/gen_parity.py`);
  both test suites must reproduce them exactly.

After changing the rules: edit `shared/rules.json`, copy it to `python/src/model_picker/rules.json`
and `typescript/src/rules.json`, regenerate the parity cases, and review the diff.
