"""Plain data types shared across the picker."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CAPABILITIES = ("tools", "vision", "json")


class ModelPickerError(Exception):
    """Base error for the picker."""


class ConfigError(ModelPickerError):
    """The config file is missing, unreadable or invalid."""


class NoEligibleModelError(ModelPickerError):
    """No allowed model can serve the request."""


@dataclass
class ModelSpec:
    """One allowed model, as declared in the org config."""

    id: str
    provider: str
    access: str  # "direct" | "openrouter"
    quality: int
    openrouter_id: Optional[str] = None
    strengths: list[str] = field(default_factory=list)
    capabilities: Optional[list[str]] = None
    context_window: Optional[int] = None
    fallback_input_per_mtok: Optional[float] = None
    fallback_output_per_mtok: Optional[float] = None
    api_key_env: str = ""
    base_url: Optional[str] = None

    @property
    def price_lookup_id(self) -> Optional[str]:
        return self.openrouter_id or (self.id if self.access == "openrouter" else None)


@dataclass
class ClassifierSettings:
    enabled: bool = True
    model: Optional[str] = None
    confidence_threshold: float = 0.65
    timeout_seconds: float = 15.0


@dataclass
class Settings:
    min_quality: int = 1
    strict_quality: bool = False
    price_cache_ttl_hours: float = 24.0
    price_cache_path: Optional[str] = None
    classifier: ClassifierSettings = field(default_factory=ClassifierSettings)


@dataclass
class Config:
    models: list[ModelSpec]
    settings: Settings = field(default_factory=Settings)


@dataclass
class TaskAnalysis:
    """What the picker concluded about the goal and task."""

    category: Optional[str]
    complexity: int  # 1-5
    required_quality: int  # 1-5
    capabilities: list[str]
    input_tokens: int
    output_tokens: int
    confidence: float
    method: str  # "rules" | "hint" | "classifier"
    signals: list[str] = field(default_factory=list)


@dataclass
class Candidate:
    """How one allowed model fared for this request."""

    model: str
    quality: int
    effective_quality: int
    estimated_cost_usd: Optional[float]
    eligible: bool
    rejected_because: Optional[str] = None


@dataclass
class Decision:
    """The picker's answer. `model` is the id to call the model with."""

    model: str
    provider: str
    access: str
    api_key_env: str
    base_url: Optional[str]
    openrouter_id: Optional[str]
    quality: int
    estimated_cost_usd: float
    input_price_per_mtok: float
    output_price_per_mtok: float
    context_window: Optional[int]
    capabilities: list[str]
    reason: str
    analysis: TaskAnalysis
    fallbacks: list[str]
    candidates: list[Candidate]
    price_source: str  # "live" | "cache" | "stale-cache" | "config"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
