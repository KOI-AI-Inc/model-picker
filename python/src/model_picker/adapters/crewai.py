"""CrewAI adapter. Needs `crewai`."""

from __future__ import annotations

from ..types import Decision
from . import api_key, litellm_model_id


def to_crewai(decision: Decision, **kwargs):
    """Build a crewai.LLM for the picked model: Agent(llm=to_crewai(decision), ...)."""
    from crewai import LLM

    if decision.base_url:
        kwargs.setdefault("base_url", decision.base_url)
    key = api_key(decision)
    if key:
        kwargs.setdefault("api_key", key)
    return LLM(model=litellm_model_id(decision), **kwargs)
