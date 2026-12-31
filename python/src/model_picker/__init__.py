"""Lightweight model picker for agents: cheapest allowed model that is good enough for the work."""

from .config import load_config, parse_config
from .picker import ModelPicker, pick_model
from .pricing import OpenRouterPrices
from .types import (
    Candidate,
    Config,
    ConfigError,
    Decision,
    ModelPickerError,
    ModelSpec,
    NoEligibleModelError,
    TaskAnalysis,
)

__all__ = [
    "ModelPicker", "pick_model", "load_config", "parse_config", "OpenRouterPrices",
    "Decision", "TaskAnalysis", "Candidate", "Config", "ModelSpec",
    "ModelPickerError", "ConfigError", "NoEligibleModelError",
]
__version__ = "0.1.0"
