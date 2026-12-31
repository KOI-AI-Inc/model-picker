"""LLM fallback classifier, used only when the rules are not confident.

Talks plain HTTP so the core package needs no provider SDKs.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from ._http import request_json
from ._util import as_int
from .analyzer import category_names
from .types import OPENROUTER_BASE_URL, ModelSpec

_OPENAI_COMPATIBLE = {
    "openai": "https://api.openai.com/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
}


def api_key_for(spec: ModelSpec) -> Optional[str]:
    key = os.environ.get(spec.api_key_env)
    if not key and spec.api_key_env == "GOOGLE_API_KEY":
        key = os.environ.get("GEMINI_API_KEY")
    return key or None


def can_classify(spec: ModelSpec) -> bool:
    """True if we know how to reach this model and its API key is set."""
    if not api_key_for(spec):
        return False
    return spec.access == "openrouter" or spec.provider == "anthropic" or spec.provider in _OPENAI_COMPATIBLE or bool(spec.base_url)


def build_prompt(goal: str, task: str) -> str:
    return (
        "You size up work for an AI agent so the right model can be chosen. "
        "Reply with one JSON object and nothing else:\n"
        '{"category": one of ' + json.dumps(category_names() + ["other"]) + ", "
        '"complexity": integer 1-5 (1 = trivial lookup or formatting, 3 = typical professional task, '
        "5 = hard multi-step reasoning or expert work), "
        '"needs_tools": boolean, "needs_vision": boolean, "needs_json": boolean}\n\n'
        f"Agent goal: {goal or '(none)'}\nCurrent task: {task or '(same as goal)'}"
    )


def parse_reply(text: str) -> dict:
    """Pull the JSON object out of the model's reply and validate it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("classifier reply had no JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as e:
        raise ValueError(f"classifier reply was not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError("classifier reply had no JSON object")
    complexity = as_int(data.get("complexity"))
    if complexity is None or not 1 <= complexity <= 5:
        raise ValueError("classifier reply had no valid complexity")
    category = data.get("category")
    if not isinstance(category, str) or category not in category_names():
        category = None
    caps = [c for c in ("tools", "vision", "json") if data.get(f"needs_{c}") is True]
    return {"category": category, "complexity": complexity, "capabilities": caps}


def _post(url: str, headers: dict, body: dict, timeout: float) -> Any:
    return request_json(url, headers=headers, body=body, timeout=timeout, max_bytes=1_000_000)


def classify_with_model(spec: ModelSpec, goal: str, task: str, timeout: float = 15.0) -> dict:
    """Ask `spec` to classify the work. Raises on any failure."""
    key = api_key_for(spec)
    if not key:
        raise RuntimeError(f"${spec.api_key_env} is not set")
    prompt = build_prompt(goal, task)

    if spec.access == "direct" and spec.provider == "anthropic" and not spec.base_url:
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            {"model": spec.id, "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]},
            timeout,
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    else:
        if spec.access == "openrouter":
            base = spec.base_url or OPENROUTER_BASE_URL
        else:
            base = spec.base_url or _OPENAI_COMPATIBLE.get(spec.provider)
        if not base:
            raise RuntimeError(f"no known endpoint for provider '{spec.provider}'; set base_url")
        data = _post(
            base.rstrip("/") + "/chat/completions",
            {"Authorization": f"Bearer {key}"},
            {"model": spec.id, "messages": [{"role": "user", "content": prompt}]},
            timeout,
        )
        text = data["choices"][0]["message"]["content"]
    if not isinstance(text, str):
        raise ValueError("classifier reply had no text")
    return parse_reply(text)
