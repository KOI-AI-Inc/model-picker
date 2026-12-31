"""The picker: cheapest allowed model that clears the quality bar for the work."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

from ._util import as_int, is_blank
from .analyzer import DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, analyze_rules, category_names, clamp, parse_complexity
from .classifier import can_classify, classify_with_model
from .config import load_config, parse_config
from .pricing import OpenRouterPrices, PriceTable
from .types import (
    CAPABILITIES,
    OPENROUTER_BASE_URL,
    Candidate,
    Config,
    Decision,
    ModelSpec,
    NoEligibleModelError,
    TaskAnalysis,
)

Classifier = Callable[[str, str], dict]


@dataclass
class _Resolved:
    spec: ModelSpec
    input_per_mtok: Optional[float]
    output_per_mtok: Optional[float]
    context_window: Optional[int]
    capabilities: Optional[list[str]]  # None = unknown
    from_config_price: bool

    def cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        if self.input_per_mtok is None or self.output_per_mtok is None:
            return None
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class ModelPicker:
    """Pick a model for an agent's goal and task from the org's allowed list.

        picker = ModelPicker.from_file("model-picker.yaml")
        decision = picker.pick(goal="Triage support tickets", task="Label this ticket's sentiment")
        decision.model  # id to call the model with
    """

    def __init__(
        self,
        config: Union[Config, dict],
        *,
        prices: Optional[OpenRouterPrices] = None,
        classifier: Optional[Classifier] = None,
    ):
        self.config = config if isinstance(config, Config) else parse_config(config)
        s = self.config.settings
        self.prices = prices or OpenRouterPrices(ttl_hours=s.price_cache_ttl_hours, cache_path=s.price_cache_path)
        self.classifier = classifier

    @classmethod
    def from_file(cls, path: Optional[Union[str, Path]] = None, **kwargs) -> "ModelPicker":
        """Load the config from `path`, $MODEL_PICKER_CONFIG, or ./model-picker.{yaml,yml,json}."""
        return cls(load_config(path), **kwargs)

    # -- public API ---------------------------------------------------------

    def pick(
        self,
        goal: str = "",
        task: str = "",
        *,
        complexity: Union[int, str, None] = None,
        needs: Optional[Iterable[str]] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        min_quality: Optional[int] = None,
        use_classifier: Optional[bool] = None,
    ) -> Decision:
        """Choose a model.

        goal:          what the agent is for overall.
        task:          the specific step, if picking per task. Omit to pick once per agent.
        complexity:    1-5 or "low"/"medium"/"high"; skips analysis of difficulty when given.
        needs:         capabilities the model must have: "tools", "vision", "json".
        input_tokens / output_tokens: expected size of one call, for cost and context checks.
        min_quality:   quality-tier floor (1-5) for this call.
        use_classifier: False forces rules-only; default follows the config.
        """
        goal = "" if goal is None else goal
        task = "" if task is None else task
        if not isinstance(goal, str) or not isinstance(task, str):
            raise ValueError("goal and task must be strings")
        if is_blank(goal) and is_blank(task):
            raise ValueError("pick() needs a goal, a task, or both")
        hint = parse_complexity(complexity)
        if needs is None:
            needs = []
        if not isinstance(needs, (list, tuple)):
            raise ValueError("needs must be a list of capabilities")
        for n in needs:
            if not isinstance(n, str) or n not in CAPABILITIES:
                raise ValueError(f"unknown capability {n!r} (allowed: {', '.join(CAPABILITIES)})")
        needs = list(needs)
        tokens = {}
        for name, v in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
            tokens[name] = None if v is None else as_int(v)
            if v is not None and (tokens[name] is None or tokens[name] < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        input_tokens, output_tokens = tokens["input_tokens"], tokens["output_tokens"]
        if min_quality is not None:
            min_quality = as_int(min_quality)
            if min_quality is None or not 1 <= min_quality <= 5:
                raise ValueError("min_quality must be an integer 1-5")

        settings = self.config.settings
        warnings: list[str] = []
        table = self.prices.get()
        if table.warning:
            warnings.append(table.warning)
        resolved = self._resolve(table)

        rules = analyze_rules(goal, task)
        category, level, caps = rules.category, rules.complexity, list(rules.capabilities)
        method, confidence, signals = "rules", rules.confidence, list(rules.signals)

        if hint is not None:
            level, method, confidence = hint, "hint", 1.0
            signals.append(f"complexity given by caller: {hint}")
        elif (
            rules.confidence < settings.classifier.confidence_threshold
            and settings.classifier.enabled
            and use_classifier is not False
        ):
            result, note = self._classify(goal, task, resolved, input_tokens, output_tokens)
            if result is not None:
                category = result.get("category") or category
                level, method = result["complexity"], "classifier"
                caps += [c for c in result.get("capabilities") or [] if c not in caps]
                signals.append(note)
            else:
                warnings.append(note)

        caps += [n for n in needs if n not in caps]
        caps = [c for c in CAPABILITIES if c in caps]
        analysis = TaskAnalysis(
            category=category,
            complexity=level,
            required_quality=max(level, settings.min_quality, min_quality or 1),
            capabilities=caps,
            input_tokens=DEFAULT_INPUT_TOKENS if input_tokens is None else input_tokens,
            output_tokens=DEFAULT_OUTPUT_TOKENS if output_tokens is None else output_tokens,
            confidence=confidence,
            method=method,
            signals=signals,
        )
        return self._select(analysis, resolved, table, warnings)

    async def apick(self, goal: str = "", task: str = "", **kwargs) -> Decision:
        """Async version of pick() for async agent frameworks."""
        return await asyncio.to_thread(self.pick, goal, task, **kwargs)

    def list_models(self) -> list[dict]:
        """The allowed models with their current prices."""
        table = self.prices.get()
        return [
            {
                "model": r.spec.id,
                "provider": r.spec.provider,
                "access": r.spec.access,
                "quality": r.spec.quality,
                "strengths": r.spec.strengths,
                "input_price_per_mtok": r.input_per_mtok,
                "output_price_per_mtok": r.output_per_mtok,
                "context_window": r.context_window,
                "capabilities": r.capabilities,
            }
            for r in self._resolve(table)
        ]

    # -- internals ----------------------------------------------------------

    def _resolve(self, table: PriceTable) -> list[_Resolved]:
        out = []
        for spec in self.config.models:
            info = table.models.get(spec.price_lookup_id) if spec.price_lookup_id else None
            if info:
                inp, outp, from_config = info.input_per_mtok, info.output_per_mtok, False
            else:
                inp, outp, from_config = spec.fallback_input_per_mtok, spec.fallback_output_per_mtok, True
            ctx = spec.context_window or (info.context_window if info else None)
            caps = spec.capabilities if spec.capabilities is not None else (info.capabilities if info else None)
            out.append(_Resolved(spec, inp, outp, ctx, caps, from_config))
        return out

    def _classify(self, goal, task, resolved, input_tokens, output_tokens):
        """Returns (result or None, note). Never raises: a failed classifier falls back to the rules."""
        if self.classifier is not None:
            name, call = "custom classifier", lambda: self.classifier(goal, task)
        else:
            wanted = self.config.settings.classifier.model
            usable = [r for r in resolved if can_classify(r.spec) and (wanted is None or r.spec.id == wanted)]
            if wanted is None:
                usable = [r for r in usable if r.cost(1, 1) is not None]
                usable.sort(key=lambda r: (r.cost(DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS), r.spec.id))
            if not usable:
                return None, "Rules were not confident and no classifier model has an API key set; used the rules' estimate"
            spec = usable[0].spec
            timeout = self.config.settings.classifier.timeout_seconds
            name, call = spec.id, lambda: classify_with_model(spec, goal, task, timeout)
        try:
            result = call()
            if not isinstance(result, dict):
                raise ValueError("classifier must return a mapping")
            level = as_int(result.get("complexity"))
            if level is None:
                raise ValueError("complexity must be an integer")
            category, caps = result.get("category"), result.get("capabilities")
            result = {
                "category": category if isinstance(category, str) and category in category_names() else None,
                "complexity": clamp(level),
                "capabilities": [c for c in CAPABILITIES if isinstance(caps, list) and any(isinstance(x, str) and x == c for x in caps)],
            }
            return result, f"classified by {name}: complexity {result['complexity']}"
        except Exception as e:
            return None, f"Classifier ({name}) failed: {e}; used the rules' estimate"

    def _select(self, analysis: TaskAnalysis, resolved: list[_Resolved], table: PriceTable, warnings: list[str]) -> Decision:
        need_ctx = analysis.input_tokens + analysis.output_tokens
        usable: list[tuple[_Resolved, int, float]] = []  # passes hard limits: (model, effective quality, cost)
        candidates: dict[str, Candidate] = {}

        for r in resolved:
            spec = r.spec
            strong = analysis.category is not None and analysis.category in spec.strengths
            eff = min(5, spec.quality + (1 if strong else 0))
            cost = r.cost(analysis.input_tokens, analysis.output_tokens)
            why = None
            if cost is None:
                why = "no price available (not on OpenRouter and no fallback_pricing)"
                warnings.append(f"Skipped '{spec.id}': {why}")
            elif r.context_window is not None and need_ctx > r.context_window:
                why = f"context window {r.context_window} is smaller than the {need_ctx} tokens needed"
            else:
                missing = [c for c in analysis.capabilities if c not in (r.capabilities or [])]
                if missing:
                    known = "" if r.capabilities is not None else " (capabilities unknown; set them in the config)"
                    why = f"lacks {', '.join(missing)}{known}"
            if why is None:
                usable.append((r, eff, cost))
            candidates[spec.id] = Candidate(spec.id, spec.quality, eff, cost, eligible=why is None, rejected_because=why)

        if not usable:
            detail = "; ".join(f"{c.model}: {c.rejected_because}" for c in candidates.values())
            raise NoEligibleModelError(f"No allowed model can serve this request. {detail}")

        def order(item):
            r, eff, cost = item
            return (cost, -eff, -r.spec.quality, r.spec.id)

        req = analysis.required_quality
        qualified = sorted((u for u in usable if u[1] >= req), key=order)
        below = sorted((u for u in usable if u[1] < req), key=lambda u: (-u[1], *order(u)))
        for r, eff, _ in below:
            candidates[r.spec.id].eligible = False
            candidates[r.spec.id].rejected_because = f"quality tier {eff} is below the required {req}"

        label = f"{analysis.category} task" if analysis.category else "task"
        if qualified:
            r, eff, cost = qualified[0]
            rest = [u[0].spec.id for u in qualified[1:]]
            reason = (
                f"Cheapest of {len(qualified)} allowed model(s) at quality tier {req}+ "
                f"for a {label} of complexity {analysis.complexity}/5"
            )
            if eff > r.spec.quality:
                reason += f" ('{r.spec.id}' counts one tier higher: {analysis.category} is a listed strength)"
        else:
            if self.config.settings.strict_quality:
                raise NoEligibleModelError(
                    f"No allowed model reaches quality tier {req} for this request (strict_quality is on). "
                    f"Best available is tier {below[0][1]} ('{below[0][0].spec.id}')."
                )
            r, eff, cost = below[0]
            rest = [u[0].spec.id for u in below[1:]]
            candidates[r.spec.id].eligible = True
            candidates[r.spec.id].rejected_because = None
            reason = f"No allowed model reaches quality tier {req}; using the best available (tier {eff}) for a {label}"
            warnings.append(f"Required quality tier {req} is not available; picked the highest tier that is ({eff})")

        if table.source == "none" or r.from_config_price:
            source = "config"
        else:
            source = table.source
        spec = r.spec
        chosen = candidates.pop(spec.id)
        return Decision(
            model=spec.id,
            provider=spec.provider,
            access=spec.access,
            api_key_env=spec.api_key_env,
            base_url=spec.base_url or (OPENROUTER_BASE_URL if spec.access == "openrouter" else None),
            openrouter_id=spec.price_lookup_id,
            quality=spec.quality,
            estimated_cost_usd=cost,
            input_price_per_mtok=r.input_per_mtok,
            output_price_per_mtok=r.output_per_mtok,
            context_window=r.context_window,
            capabilities=list(r.capabilities or []),
            reason=reason,
            analysis=analysis,
            fallbacks=rest[:3],
            candidates=[chosen, *candidates.values()],
            price_source=source,
            warnings=warnings,
        )


def pick_model(goal: str = "", task: str = "", *, config: Optional[Union[str, Path]] = None, **kwargs) -> Decision:
    """One-shot convenience: load the config and pick. Prefer a long-lived ModelPicker in agents."""
    return ModelPicker.from_file(config).pick(goal, task, **kwargs)
