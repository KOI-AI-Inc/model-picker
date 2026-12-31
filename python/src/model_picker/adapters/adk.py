"""Google ADK adapter. Needs `google-adk` (and `litellm` for non-Gemini models)."""

from __future__ import annotations

from ..types import Decision
from . import api_key, litellm_model_id


def to_adk(decision: Decision, **kwargs):
    """Value for ADK's Agent(model=...): a Gemini model name, or a LiteLlm wrapper for anything else."""
    if decision.access == "direct" and decision.provider == "google" and not decision.base_url:
        return decision.model
    from google.adk.models.lite_llm import LiteLlm

    if decision.base_url:
        kwargs.setdefault("api_base", decision.base_url)
    key = api_key(decision)
    if key:
        kwargs.setdefault("api_key", key)
    return LiteLlm(model=litellm_model_id(decision), **kwargs)
