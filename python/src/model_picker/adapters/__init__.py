"""Turn a Decision into a framework's model object. Each framework is an optional dependency."""

from __future__ import annotations

import os
from typing import Optional

from ..types import OPENROUTER_BASE_URL, Decision


def api_key(decision: Decision) -> Optional[str]:
    key = os.environ.get(decision.api_key_env)
    if not key and decision.api_key_env == "GOOGLE_API_KEY":
        key = os.environ.get("GEMINI_API_KEY")
    return key or None


def litellm_model_id(decision: Decision) -> str:
    """The provider-prefixed id LiteLLM expects (used by CrewAI and ADK)."""
    if decision.access == "openrouter":
        return f"openrouter/{decision.model}"
    if decision.base_url:  # self-hosted or other OpenAI-compatible endpoint
        return f"openai/{decision.model}"
    prefix = "gemini" if decision.provider == "google" else decision.provider
    return f"{prefix}/{decision.model}"


def openai_client_kwargs(decision: Decision) -> dict:
    """kwargs for any OpenAI-compatible client: openai.OpenAI(**kwargs), then model=decision.model."""
    if decision.access == "openrouter":
        base = decision.base_url or OPENROUTER_BASE_URL
    else:
        base = decision.base_url
    out = {"api_key": api_key(decision)}
    if base:
        out["base_url"] = base
    return out
