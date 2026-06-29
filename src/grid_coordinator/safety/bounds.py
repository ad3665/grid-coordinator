"""Operational bounds + per-tick rate limits (L2 in the safety stack)."""
from __future__ import annotations

from ..config import CONFIG


def clamp_to_bounds(mw: float) -> float:
    return max(CONFIG.trigger_min_mw, min(CONFIG.trigger_max_mw, mw))


def exceeds_rate_limit(previous_mw: float, new_mw: float) -> bool:
    return abs(new_mw - previous_mw) > CONFIG.trigger_max_delta
