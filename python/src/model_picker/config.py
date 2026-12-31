"""Load and validate the org's allowed-models config (YAML or JSON)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional, Union

from ._util import MAX_PRICE, as_int, is_num, to_price
from .types import CAPABILITIES, ClassifierSettings, Config, ConfigError, ModelSpec, Settings

CONFIG_ENV = "MODEL_PICKER_CONFIG"
DEFAULT_CONFIG_NAMES = ("model-picker.yaml", "model-picker.yml", "model-picker.json")

_KEY_ENVS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
}


def default_api_key_env(provider: str, access: str) -> str:
    if access == "openrouter":
        return "OPENROUTER_API_KEY"
    return _KEY_ENVS.get(provider, provider.upper().replace("-", "_") + "_API_KEY")


def find_config_path(path: Optional[Union[str, Path]] = None) -> Path:
    """Explicit path, then $MODEL_PICKER_CONFIG, then model-picker.{yaml,yml,json} in the cwd."""
    if path:
        return Path(path)
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV])
    for name in DEFAULT_CONFIG_NAMES:
        if Path(name).is_file():
            return Path(name)
    raise ConfigError(
        f"No config found. Pass a path, set ${CONFIG_ENV}, or create one of: "
        + ", ".join(DEFAULT_CONFIG_NAMES)
    )


def load_config(path: Optional[Union[str, Path]] = None) -> Config:
    p = find_config_path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"Cannot read config {p}: {e}") from e
    try:
        if p.suffix.lower() == ".json":
            raw = json.loads(text)
        elif p.suffix.lower() in (".yaml", ".yml"):
            from ._yaml import load_yaml

            raw = load_yaml(text)
        else:
            raise ConfigError(f"Config {p} must end in .yaml, .yml or .json")
    except ConfigError:
        raise
    except Exception as e:
        raise ConfigError(f"Cannot parse config {p}: {e}") from e
    return parse_config(raw)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _is_int(v: Any) -> bool:
    return as_int(v) is not None


_is_num = is_num


def _mapping(v: Any, where: str) -> dict:
    """An optional mapping: missing or null means empty; any other non-mapping is an error."""
    if v is None:
        return {}
    _check(isinstance(v, dict), f"{where} must be a mapping")
    _check(all(isinstance(k, str) for k in v), f"{where}: keys must be strings")
    return v


def _get(obj: dict, key: str, default: Any) -> Any:
    """Like dict.get, but an explicit null also means the default."""
    v = obj.get(key)
    return default if v is None else v


_ID = re.compile(r"[\x21-\x7e]{1,200}")  # printable ASCII, no spaces
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,199}")
_PROVIDER = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")
_URL = re.compile(r"https?://[\x21-\x7e]{1,2000}")


def _only_keys(obj: dict, allowed: set, where: str) -> None:
    extra = sorted(str(k) for k in set(obj) - allowed)
    _check(not extra, f"{where}: unknown key(s) {', '.join(map(str, extra))}")


def _str_list(v: Any, where: str) -> list[str]:
    _check(isinstance(v, list) and all(isinstance(s, str) for s in v), f"{where} must be a list of strings")
    return list(v)


def parse_config(raw: Any) -> Config:
    """Validate a config already parsed into a dict."""
    _check(isinstance(raw, dict), "Config must be a mapping with a 'models' list")
    _check(all(isinstance(k, str) for k in raw), "config: keys must be strings")
    _only_keys(raw, {"version", "settings", "models"}, "config")
    _check(as_int(_get(raw, "version", 1)) == 1, "Unsupported config version (expected 1)")

    s = _mapping(raw.get("settings"), "settings")
    _only_keys(s, {"min_quality", "strict_quality", "price_cache_ttl_hours", "price_cache_path", "classifier"}, "settings")
    c = _mapping(s.get("classifier"), "settings.classifier")
    _only_keys(c, {"enabled", "model", "confidence_threshold", "timeout_seconds"}, "settings.classifier")

    settings = Settings(
        min_quality=_get(s, "min_quality", 1),
        strict_quality=_get(s, "strict_quality", False),
        price_cache_ttl_hours=_get(s, "price_cache_ttl_hours", 24),
        price_cache_path=s.get("price_cache_path"),
        classifier=ClassifierSettings(
            enabled=_get(c, "enabled", True),
            model=c.get("model"),
            confidence_threshold=_get(c, "confidence_threshold", 0.65),
            timeout_seconds=_get(c, "timeout_seconds", 15),
        ),
    )
    settings.min_quality = as_int(settings.min_quality) if _is_int(settings.min_quality) else settings.min_quality
    _check(_is_int(settings.min_quality) and 1 <= settings.min_quality <= 5, "settings.min_quality must be an integer 1-5")
    _check(isinstance(settings.strict_quality, bool), "settings.strict_quality must be true or false")
    _check(_is_num(settings.price_cache_ttl_hours) and settings.price_cache_ttl_hours >= 0, "settings.price_cache_ttl_hours must be a number >= 0")
    _check(settings.price_cache_path is None or isinstance(settings.price_cache_path, str), "settings.price_cache_path must be a string")
    cl = settings.classifier
    _check(isinstance(cl.enabled, bool), "settings.classifier.enabled must be true or false")
    _check(cl.model is None or isinstance(cl.model, str), "settings.classifier.model must be a model id or null")
    _check(_is_num(cl.confidence_threshold) and 0 <= cl.confidence_threshold <= 1, "settings.classifier.confidence_threshold must be between 0 and 1")
    _check(_is_num(cl.timeout_seconds) and cl.timeout_seconds > 0, "settings.classifier.timeout_seconds must be > 0")

    models_raw = raw.get("models")
    _check(isinstance(models_raw, list) and len(models_raw) > 0, "Config needs a non-empty 'models' list")
    models: list[ModelSpec] = []
    seen: set[str] = set()
    for i, m in enumerate(models_raw):
        where = f"models[{i}]"
        _check(isinstance(m, dict), f"{where} must be a mapping")
        _check(all(isinstance(k, str) for k in m), f"{where}: keys must be strings")
        _only_keys(
            m,
            {"id", "provider", "access", "openrouter_id", "quality", "strengths", "capabilities",
             "context_window", "fallback_pricing", "api_key_env", "base_url"},
            where,
        )
        mid = m.get("id")
        _check(isinstance(mid, str) and _ID.fullmatch(mid), f"{where}.id must be a model id (printable characters, no spaces)")
        where = f"model '{mid}'"
        _check(mid not in seen, f"{where} is listed twice")
        seen.add(mid)

        access = m.get("access")
        _check(access in ("direct", "openrouter"), f"{where}: access must be 'direct' or 'openrouter'")
        provider = m.get("provider")
        if provider is None and access == "openrouter" and "/" in mid:
            provider = mid.split("/", 1)[0]
        _check(isinstance(provider, str) and provider != "", f"{where}: provider is required")
        provider = provider.lower()
        _check(_PROVIDER.fullmatch(provider), f"{where}: provider must be a short name such as 'anthropic' (letters, digits, . _ -)")

        quality = m.get("quality")
        _check(_is_int(quality) and 1 <= quality <= 5, f"{where}: quality must be an integer 1-5")
        quality = as_int(quality)

        orid = m.get("openrouter_id")
        _check(orid is None or (isinstance(orid, str) and _ID.fullmatch(orid)), f"{where}: openrouter_id must be a model id (printable characters, no spaces)")

        fp = m.get("fallback_pricing")
        fin = fout = None
        if fp is not None:
            _check(isinstance(fp, dict), f"{where}: fallback_pricing must be a mapping")
            _check(all(isinstance(k, str) for k in fp), f"{where}.fallback_pricing: keys must be strings")
            _only_keys(fp, {"input_per_mtok", "output_per_mtok"}, f"{where}.fallback_pricing")
            fin, fout = fp.get("input_per_mtok"), fp.get("output_per_mtok")
            _check(to_price(fin) is not None and to_price(fout) is not None and _is_num(fin) and _is_num(fout),
                   f"{where}: fallback_pricing needs input_per_mtok and output_per_mtok (USD per million tokens, 0 to {MAX_PRICE})")
        _check(access == "openrouter" or orid is not None or fp is not None,
               f"{where}: a direct model needs openrouter_id (for live prices) or fallback_pricing")

        caps = m.get("capabilities")
        if caps is not None:
            caps = _str_list(caps, f"{where}: capabilities")
            bad = [x for x in caps if x not in CAPABILITIES]
            _check(not bad, f"{where}: unknown capability {bad[:1]} (allowed: {', '.join(CAPABILITIES)})")

        ctx = m.get("context_window")
        _check(ctx is None or (_is_int(ctx) and ctx > 0), f"{where}: context_window must be a positive integer")
        ctx = as_int(ctx)
        key_env = m.get("api_key_env")
        _check(key_env is None or (isinstance(key_env, str) and _ENV.fullmatch(key_env)), f"{where}: api_key_env must be an environment variable name")
        base_url = m.get("base_url")
        _check(base_url is None or (isinstance(base_url, str) and _URL.fullmatch(base_url)), f"{where}: base_url must start with http:// or https://")

        models.append(
            ModelSpec(
                id=mid,
                provider=provider,
                access=access,
                quality=quality,
                openrouter_id=orid,
                strengths=[x.lower() for x in _str_list(_get(m, "strengths", []), f"{where}: strengths")],
                capabilities=caps,
                context_window=ctx,
                fallback_input_per_mtok=None if fin is None else float(fin),
                fallback_output_per_mtok=None if fout is None else float(fout),
                api_key_env=key_env or default_api_key_env(provider, access),
                base_url=base_url,
            )
        )

    if cl.model is not None:
        _check(cl.model in seen, f"settings.classifier.model '{cl.model}' is not in the models list")
    return Config(models=models, settings=settings)
