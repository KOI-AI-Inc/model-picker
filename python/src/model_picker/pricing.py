"""Live model prices and capabilities from OpenRouter, with an on-disk cache.

The cache file format is shared with the TypeScript package.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from ._http import request_json
from ._util import as_int, is_num, to_price
from .types import CAPABILITIES

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
CLOCK_SKEW_SECONDS = 300
MAX_RESPONSE_BYTES = 64_000_000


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
    return request_json(OPENROUTER_MODELS_URL, timeout=timeout, max_bytes=MAX_RESPONSE_BYTES)


def _entry(prompt: Any, completion: Any, context_length: Any, capabilities: Any) -> Optional[dict]:
    """One validated price entry, or None if the prices are unusable. Shared by the live and cache paths."""
    prompt, completion = to_price(prompt), to_price(completion)
    if prompt is None or completion is None:
        return None
    ctx = as_int(context_length)
    caps = capabilities if isinstance(capabilities, list) else []
    return {
        "prompt": prompt,
        "completion": completion,
        "context_length": ctx if ctx is not None and ctx > 0 else None,
        "capabilities": [c for c in CAPABILITIES if any(isinstance(x, str) and x == c for x in caps)],
    }


def parse_openrouter_models(payload: Any) -> dict[str, dict]:
    """Trim OpenRouter's /models response to what the picker needs.

    The response is untrusted: anything malformed is skipped rather than trusted or allowed to crash a pick.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("unexpected response shape from OpenRouter")
    out: dict[str, dict] = {}
    for m in payload["data"]:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or m["id"] == "":
            continue
        pricing = m.get("pricing")
        if not isinstance(pricing, dict):
            continue
        params = m.get("supported_parameters")
        params = params if isinstance(params, list) else []
        arch = m.get("architecture")
        inputs = arch.get("input_modalities") if isinstance(arch, dict) else None
        inputs = inputs if isinstance(inputs, list) else []
        caps = []
        if "tools" in params:
            caps.append("tools")
        if "image" in inputs:
            caps.append("vision")
        if "response_format" in params or "structured_outputs" in params:
            caps.append("json")
        # OpenRouter uses -1 for variable-price routers; to_price rejects negatives
        entry = _entry(pricing.get("prompt"), pricing.get("completion"), m.get("context_length"), caps)
        if entry is not None:
            out[m["id"]] = entry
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
        self._lock = threading.Lock()

    def _read_cache(self) -> Optional[dict]:
        """The cache file with invalid entries dropped, or None if it is missing, corrupt or empty."""
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not is_num(data.get("fetched_at")) or not isinstance(data.get("models"), dict):
            return None
        models = {}
        for mid, v in data["models"].items():
            if isinstance(v, dict):
                entry = _entry(v.get("prompt"), v.get("completion"), v.get("context_length"), v.get("capabilities"))
                if entry is not None:
                    models[mid] = entry
        return {"fetched_at": data["fetched_at"], "models": models} if models else None

    def _write_cache(self, data: dict) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except OSError:
            pass  # an unwritable cache only costs a refetch

    def _fresh(self, fetched_at: float, now: float) -> bool:
        # A timestamp from the future (clock change, tampered file) must not keep prices alive forever.
        return fetched_at <= now + CLOCK_SKEW_SECONDS and now - fetched_at < self.ttl_seconds

    def get(self, refresh: bool = False) -> PriceTable:
        with self._lock:  # one fetch at a time, however many threads are picking
            return self._get(refresh)

    def _get(self, refresh: bool) -> PriceTable:
        now = self._clock()
        if not refresh and self._memo and self._fresh(self._memo[0], now):
            return self._memo[1]

        cached = self._read_cache()
        if not refresh and cached and self._fresh(cached["fetched_at"], now):
            table = PriceTable(_to_infos(cached["models"]), "cache")
            self._memo = (cached["fetched_at"], table)
            return table

        try:
            models = parse_openrouter_models(self._fetcher())
            if not models:
                raise ValueError("OpenRouter returned no priced models")
        except Exception as e:  # network, HTTP or shape errors all mean "no live prices"
            if cached:
                age_h = max(0.0, now - cached["fetched_at"]) / 3600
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
