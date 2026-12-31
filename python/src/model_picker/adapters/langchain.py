"""LangChain / LangGraph adapter. Needs `langchain` plus the provider package you use."""

from __future__ import annotations

from ..types import Decision
from . import openai_client_kwargs

_PROVIDERS = {"google": "google_genai"}


def to_langchain(decision: Decision, **kwargs):
    """Build a LangChain chat model for the picked model. Extra kwargs go to the model."""
    if decision.access == "openrouter" or decision.base_url:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=decision.model, **openai_client_kwargs(decision), **kwargs)
    from langchain.chat_models import init_chat_model

    return init_chat_model(decision.model, model_provider=_PROVIDERS.get(decision.provider, decision.provider), **kwargs)
