"""Small validation helpers. Kept byte-for-byte equivalent in behaviour to typescript/src/util.ts."""

from __future__ import annotations

import math
import re
from typing import Any, Optional

MAX_SAFE_INT = 2**53 - 1  # JSON numbers above this lose precision in JavaScript
MAX_PRICE = 1_000_000  # sanity bound; also keeps every cost calculation finite
_ASCII_SPACE = " \t\n\r\f\v"
_PRICE = re.compile(r"[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?")
_DIGITS = re.compile(r"[0-9]{1,6}")


def as_int(v: Any) -> Optional[int]:
    """v as an int if it is a whole number in the JSON-safe range, else None.

    3.0 counts (JSON does not distinguish it from 3); True, "3" and NaN do not.
    """
    if isinstance(v, bool):
        return None
    if isinstance(v, float):
        if not math.isfinite(v) or not v.is_integer():
            return None
        v = int(v)
    if isinstance(v, int) and -MAX_SAFE_INT <= v <= MAX_SAFE_INT:
        return v
    return None


def is_num(v: Any) -> bool:
    """A finite number (not a bool)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def ascii_strip(s: str) -> str:
    return s.strip(_ASCII_SPACE)


def is_blank(s: str) -> bool:
    return ascii_strip(s) == ""


def clip(s: str, limit: int) -> str:
    """The first `limit` UTF-16 code units of s (the unit JavaScript strings count in)."""
    if len(s) * 2 <= limit:  # cannot exceed the limit even if every character is astral
        return s
    return s.encode("utf-16-le", "surrogatepass")[: 2 * limit].decode("utf-16-le", "surrogatepass")


def digits_to_int(s: str) -> Optional[int]:
    """'3' or '03' -> 3. ASCII digits only."""
    return int(s) if _DIGITS.fullmatch(s) else None


def to_price(v: Any) -> Optional[float]:
    """A price as a float in [0, MAX_PRICE], or None. Accepts numbers and plain decimal strings."""
    if isinstance(v, str):
        v = ascii_strip(v)
        if not _PRICE.fullmatch(v):
            return None
        v = float(v)
    if not is_num(v) or v < 0 or v > MAX_PRICE:
        return None
    return float(v)
