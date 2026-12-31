"""Live model prices and capabilities from OpenRouter, with an on-disk cache.

The cache file format is shared with the TypeScript package.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


@dataclass
class ModelInfo:
    input_per_mtok: float
    output_per_mtok: float
    context_window: Optional[int]
    capabilities: list[str]


@dataclass
class PriceTable:
    models: dict[str, ModelInfo]
    source: str  # "live" | "cache" | "stale-cache" | "none"
    warning: Optional[str] = None


def default_cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "model-picker" / "openrouter-models.json"


def _fetch_openrouter(timeout: float) -> Any:
    req = urllib.request.Request(OPENROUTER_MODELS_URL, headers={"User-Agent": "model-picker"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_openrouter_models(payload: Any) -> dict[str, dict]:
    """Trim OpenRouter's /models response to what the picker needs."""
    out: dict[str, dict] = {}
    for m in payload["data"]:
        pricing = m.get("pricing") or {}
        try:
            prompt = float(pricing["prompt"])
            completion = float(pricing["completion"])
        except (KeyError, TypeError, ValueError):
            continue
        if prompt < 0 or completion < 0:  # OpenRouter uses -1 for variable-price routers
            continue
        params = m.get("supported_parameters") or []
        inputs = (m.get("architecture") or {}).get("input_modalities") or []
        caps = []
        if "tools" in params:
            caps.append("tools")
        if "image" in inputs:
            caps.append("vision")
        if "response_format" in params or "structured_outputs" in params:
            caps.append("json")
        out[m["id"]] = {
            "prompt": prompt,
            "completion": completion,
            "context_length": m.get("context_length"),
            "capabilities": caps,
        }
    return out


def _per_mtok(per_token: float) -> float:
    """USD per token -> USD per million tokens, without float noise like 0.09999999999999999."""
    return float(f"{per_token * 1_000_000:.12g}")


def _to_infos(models: dict[str, dict]) -> dict[str, ModelInfo]:
    return {
        mid: ModelInfo(
            input_per_mtok=_per_mtok(v["prompt"]),
            output_per_mtok=_per_mtok(v["completion"]),
            context_window=v.get("context_length"),
            capabilities=list(v.get("capabilities") or []),
        )
        for mid, v in models.items()
    }


class OpenRouterPrices:
    """Fresh cache -> live fetch -> stale cache -> nothing (caller falls back to config prices)."""

    def __init__(
        self,
        ttl_hours: float = 24.0,
        cache_path: Optional[str] = None,
        fetcher: Optional[Callable[[], Any]] = None,
        timeout: float = 10.0,
        clock: Callable[[], float] = time.time,
    ):
        self.ttl_seconds = ttl_hours * 3600
        self.cache_path = Path(cache_path).expanduser() if cache_path else default_cache_path()
        self._fetcher = fetcher or (lambda: _fetch_openrouter(timeout))
        self._clock = clock
        self._memo: Optional[tuple[float, PriceTable]] = None

    def _read_cache(self) -> Optional[dict]:
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data.get("fetched_at"), (int, float)) and isinstance(data.get("models"), dict):
                return data
        except (OSError, ValueError, AttributeError):
            pass
        return None

    def _write_cache(self, data: dict) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except OSError:
            pass  # an unwritable cache only costs a refetch

    def get(self, refresh: bool = False) -> PriceTable:
        now = self._clock()
        if not refresh and self._memo and now - self._memo[0] < self.ttl_seconds:
            return self._memo[1]

        cached = self._read_cache()
        if not refresh and cached and now - cached["fetched_at"] < self.ttl_seconds:
            table = PriceTable(_to_infos(cached["models"]), "cache")
            self._memo = (cached["fetched_at"], table)
            return table

        try:
            models = parse_openrouter_models(self._fetcher())
            if not models:
                raise ValueError("OpenRouter returned no priced models")
        except Exception as e:  # network, HTTP or shape errors all mean "no live prices"
            if cached:
                age_h = (now - cached["fetched_at"]) / 3600
                return PriceTable(
                    _to_infos(cached["models"]),
                    "stale-cache",
                    f"OpenRouter price lookup failed ({e}); using cached prices {age_h:.0f}h old",
                )
            return PriceTable({}, "none", f"OpenRouter price lookup failed ({e}) and there is no cache; using config fallback prices")

        self._write_cache({"fetched_at": now, "models": models})
        table = PriceTable(_to_infos(models), "live")
        self._memo = (now, table)
        return table
