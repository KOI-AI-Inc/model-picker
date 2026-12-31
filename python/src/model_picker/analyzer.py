"""Rule-based task analysis. Deterministic; mirrors typescript/src/analyzer.ts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from ._util import as_int, ascii_strip, clip, digits_to_int, is_blank

DEFAULT_INPUT_TOKENS = 2000
DEFAULT_OUTPUT_TOKENS = 1000
MAX_ANALYSED_CHARS = 20_000  # per field; bounds the work a huge goal or task can cause
COMPLEXITY_NAMES = {"low": 1, "medium": 3, "high": 5}


@lru_cache(maxsize=1)
def load_rules() -> dict:
    return json.loads((Path(__file__).parent / "rules.json").read_text(encoding="utf-8"))


def category_names() -> list[str]:
    return [c["name"] for c in load_rules()["categories"]]


@lru_cache(maxsize=None)
def _pattern(keyword: str) -> "re.Pattern[str]":
    prefix = keyword.endswith("*")
    body = re.escape(keyword[:-1] if prefix else keyword)
    return re.compile(r"(?<![a-z0-9])" + body + ("" if prefix else r"(?![a-z0-9])"))


def _hits(text: str, keywords: list[str]) -> list[str]:
    return [k for k in keywords if _pattern(k).search(text)]


@dataclass
class RuleResult:
    category: Optional[str]
    complexity: int
    capabilities: list[str]
    confidence: float
    signals: list[str]


def clamp(n: int, lo: int = 1, hi: int = 5) -> int:
    return max(lo, min(hi, n))


def parse_complexity(value) -> Optional[int]:
    """Accept 1-5 or 'low' / 'medium' / 'high'."""
    if value is None:
        return None
    if isinstance(value, str):
        v = ascii_strip(value).lower()
        if v in COMPLEXITY_NAMES:
            return COMPLEXITY_NAMES[v]
        value = digits_to_int(v)
    n = as_int(value)
    if n is not None and 1 <= n <= 5:
        return n
    raise ValueError("complexity must be 1-5 or one of: low, medium, high")


def analyze_rules(goal: str, task: str = "") -> RuleResult:
    """Classify the work from keywords.

    The task, when given, decides complexity; the goal only helps choose the
    category and capabilities. That lets an agent with an ambitious goal still
    send its easy steps to a cheap model.
    """
    rules = load_rules()
    goal, task = goal or "", task or ""
    signals: list[str] = []
    clipped = [name for name, s in (("goal", goal), ("task", task)) if clip(s, MAX_ANALYSED_CHARS) != s]
    goal_l, task_l = clip(goal, MAX_ANALYSED_CHARS).lower(), clip(task, MAX_ANALYSED_CHARS).lower()
    focus = goal_l if is_blank(task_l) else task_l

    best, best_score, second_score = None, 0, 0
    for cat in rules["categories"]:
        t_hits, g_hits = _hits(task_l, cat["keywords"]), _hits(goal_l, cat["keywords"])
        score = 2 * len(t_hits) + len(g_hits)
        if score > best_score:
            best, best_score, second_score = cat, score, best_score
            best_hits = sorted(set(t_hits + g_hits))
        elif score > second_score:
            second_score = score

    up = _hits(focus, rules["complexity_up"])
    down = _hits(focus, rules["complexity_down"])
    base = best["base_complexity"] if best else rules["default_complexity"]
    complexity = clamp(base + min(len(up), 2) - min(len(down), 2))

    caps = []
    for cap, kws in rules["capabilities"].items():
        found = _hits(goal_l + "\n" + task_l, kws)
        if found:
            caps.append(cap)
            signals.append(f"needs {cap}: {', '.join(found)}")

    conf = rules["confidence"]
    score = conf["base"]
    if best:
        score += conf["category_matched"]
        signals.insert(0, f"category {best['name']}: {', '.join(best_hits)}")
        if best_score > second_score:
            score += conf["clear_winner"]
    if up or down:
        score += conf["modifier_matched"]
    if up:
        signals.append(f"harder: {', '.join(up)}")
    if down:
        signals.append(f"easier: {', '.join(down)}")

    if clipped:
        signals.append(f"only the first {MAX_ANALYSED_CHARS} characters of the {' and '.join(clipped)} were analysed")

    return RuleResult(
        category=best["name"] if best else None,
        complexity=complexity,
        capabilities=caps,
        confidence=min(score, 100) / 100,
        signals=signals,
    )
