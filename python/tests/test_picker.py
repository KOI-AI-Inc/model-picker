import json

import pytest

from helpers import SHARED, fixture_picker, load, run_case
from model_picker import ConfigError, ModelPicker, NoEligibleModelError, OpenRouterPrices, load_config, parse_config
from model_picker.adapters import litellm_model_id, openai_client_kwargs
from model_picker.classifier import parse_reply

ROOT = SHARED.parent


def fixture_prices(tmp_path):
    return OpenRouterPrices(cache_path=str(tmp_path / "p.json"), fetcher=lambda: load("fixture-prices.json"))


def classifier_config():
    raw = load("fixture-config.json")
    raw["settings"]["classifier"]["enabled"] = True
    return raw


def test_parity_cases(tmp_path):
    picker = fixture_picker(tmp_path)
    for case in load("parity-cases.json"):
        assert run_case(picker, case["input"]) == case["expected"], case["input"]


def test_rules_copies_match():
    shared = (SHARED / "rules.json").read_text()
    assert (ROOT / "python/src/model_picker/rules.json").read_text() == shared
    assert (ROOT / "typescript/src/rules.json").read_text() == shared


def test_example_config_loads():
    cfg = load_config(ROOT / "model-picker.example.yaml")
    assert [m.id for m in cfg.models][:2] == ["claude-haiku-5-5", "claude-sonnet-5-6"]
    assert cfg.models[0].api_key_env == "ANTHROPIC_API_KEY"
    assert cfg.models[3].provider == "openai" and cfg.models[3].api_key_env == "OPENROUTER_API_KEY"


def test_json_and_yaml_configs_agree(tmp_path):
    import yaml

    raw = load("fixture-config.json")
    (tmp_path / "c.json").write_text(json.dumps(raw))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw))
    assert load_config(tmp_path / "c.json") == load_config(tmp_path / "c.yaml")


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c.update(models=[]), "non-empty"),
    (lambda c: c["models"][0].update(quality=6), "quality"),
    (lambda c: c["models"][0].update(access="proxy"), "access"),
    (lambda c: c["models"][0].pop("openrouter_id"), "openrouter_id"),
    (lambda c: c["models"][0].update(capabilities=["audio"]), "capability"),
    (lambda c: c["models"][0].update(typo=1), "unknown key"),
    (lambda c: c["models"].append(dict(c["models"][0])), "twice"),
    (lambda c: c["settings"]["classifier"].update(model="nope"), "not in the models list"),
])
def test_invalid_configs(mutate, message):
    raw = load("fixture-config.json")
    mutate(raw)
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


def test_price_cache_then_stale_then_config(tmp_path):
    now = [1000.0]
    calls = []

    def fetch():
        calls.append(1)
        if len(calls) > 1:
            raise OSError("offline")
        return load("fixture-prices.json")

    def picker():
        prices = OpenRouterPrices(ttl_hours=1, cache_path=str(tmp_path / "p.json"), fetcher=fetch, clock=lambda: now[0])
        return ModelPicker(load("fixture-config.json"), prices=prices)

    assert picker().pick("Classify this").price_source == "live"
    assert picker().pick("Classify this").price_source == "cache" and len(calls) == 1
    now[0] += 7200  # cache expired and the fetch fails
    d = picker().pick("Classify this")
    assert d.price_source == "stale-cache" and "cached prices" in d.warnings[0]
    (tmp_path / "p.json").unlink()  # no cache either: only 'top' has prices in the config
    d = picker().pick("Classify this")
    assert (d.model, d.price_source) == ("top", "config")
    assert any("tiny" in w for w in d.warnings)


def test_best_effort_and_strict(tmp_path):
    raw = load("fixture-config.json")
    raw["models"] = raw["models"][:2]
    d = ModelPicker(raw, prices=fixture_prices(tmp_path)).pick("x", complexity=5)
    assert d.model == "acme/small" and d.warnings
    raw["settings"]["strict_quality"] = True
    with pytest.raises(NoEligibleModelError, match="strict_quality"):
        ModelPicker(raw, prices=fixture_prices(tmp_path)).pick("x", complexity=5)


def test_classifier_used_only_when_rules_unsure(tmp_path):
    seen = []

    def classify(goal, task):
        seen.append((goal, task))
        return {"category": "coding", "complexity": 4, "capabilities": ["tools"]}

    picker = ModelPicker(classifier_config(), prices=fixture_prices(tmp_path), classifier=classify)
    d = picker.pick("Help me", "Do the thing")
    assert d.analysis.method == "classifier" and d.analysis.complexity == 4
    assert d.model == "mid" and d.analysis.capabilities == ["tools"]  # coding strength lifts mid to tier 4
    assert "listed strength" in d.reason
    assert picker.pick("Classify the sentiment").analysis.method == "rules"
    assert picker.pick("Help me", "Do the thing", use_classifier=False).analysis.method == "rules"
    assert picker.pick("Help me", complexity="low").analysis.method == "hint"
    assert len(seen) == 1


def test_classifier_failure_falls_back_to_rules(tmp_path, monkeypatch):
    def boom(goal, task):
        raise RuntimeError("nope")

    d = ModelPicker(classifier_config(), prices=fixture_prices(tmp_path), classifier=boom).pick("Help me")
    assert d.analysis.method == "rules" and "failed" in d.warnings[0]
    for env in ("ACME_API_KEY", "BETA_API_KEY", "GAMMA_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    d = ModelPicker(classifier_config(), prices=fixture_prices(tmp_path)).pick("Help me")
    assert d.analysis.method == "rules" and "no classifier model" in d.warnings[0]


def test_builtin_classifier_picks_cheapest_model_with_key(tmp_path, monkeypatch):
    import model_picker.picker as mod

    monkeypatch.delenv("ACME_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    used = []

    def fake(spec, goal, task, timeout):
        used.append(spec.id)
        return {"category": None, "complexity": 2, "capabilities": []}

    monkeypatch.setattr(mod, "classify_with_model", fake)
    d = ModelPicker(classifier_config(), prices=fixture_prices(tmp_path)).pick("Help me")
    assert used == ["acme/small"] and d.analysis.method == "classifier" and d.model == "acme/small"


def test_parse_reply():
    assert parse_reply('Sure:\n```json\n{"category": "coding", "complexity": 4, "needs_tools": true}\n```') == {
        "category": "coding", "complexity": 4, "capabilities": ["tools"]}
    assert parse_reply('{"category": "poetry", "complexity": 2}')["category"] is None
    for bad in ("no json", '{"complexity": 9}', '{"complexity": "3"}'):
        with pytest.raises(ValueError):
            parse_reply(bad)


def test_input_validation(tmp_path):
    picker = fixture_picker(tmp_path)
    for kwargs in ({}, {"goal": "x", "complexity": 7}, {"goal": "x", "needs": ["audio"]},
                   {"goal": "x", "min_quality": 0}, {"goal": "x", "input_tokens": -1}):
        with pytest.raises(ValueError):
            picker.pick(**kwargs)


def test_adapter_helpers(tmp_path, monkeypatch):
    picker = fixture_picker(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    via_or = picker.pick("Plan the strategy")
    assert via_or.model == "beta/large" and litellm_model_id(via_or) == "openrouter/beta/large"
    assert openai_client_kwargs(via_or) == {"api_key": "or-key", "base_url": "https://openrouter.ai/api/v1"}
    direct = picker.pick("Write a Python function")
    assert litellm_model_id(direct) == "beta/mid" and "base_url" not in openai_client_kwargs(direct)
    assert json.dumps(direct.to_dict())  # serializable for MCP


def test_list_models_and_async(tmp_path):
    import asyncio

    picker = fixture_picker(tmp_path)
    models = picker.list_models()
    assert models[0]["model"] == "tiny" and models[0]["input_price_per_mtok"] == pytest.approx(0.05)
    assert asyncio.run(picker.apick("Classify this")).model == "tiny"
