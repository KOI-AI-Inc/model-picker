import json
from pathlib import Path

from model_picker import ModelPicker, OpenRouterPrices
from model_picker.types import ModelPickerError

SHARED = Path(__file__).resolve().parents[2] / "shared"


def load(name):
    return json.loads((SHARED / name).read_text())


def fixture_picker(tmp_path, **kwargs):
    prices = OpenRouterPrices(cache_path=str(tmp_path / "prices.json"), fetcher=lambda: load("fixture-prices.json"))
    return ModelPicker(load("fixture-config.json"), prices=prices, **kwargs)


def run_case(picker, case):
    """Reduce a pick to the fields both language implementations must agree on."""
    args = dict(case)
    try:
        d = picker.pick(args.pop("goal", ""), args.pop("task", ""), **args)
    except (ModelPickerError, ValueError) as e:
        return {"error": type(e).__name__}
    a = d.analysis
    return {
        "model": d.model,
        "fallbacks": d.fallbacks,
        "estimated_cost_usd": d.estimated_cost_usd,
        "price_source": d.price_source,
        "category": a.category,
        "complexity": a.complexity,
        "required_quality": a.required_quality,
        "capabilities": a.capabilities,
        "confidence": a.confidence,
        "method": a.method,
        "warnings": len(d.warnings),
    }
