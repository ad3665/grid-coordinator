"""SafetyCheck guardrail (used by Critic and by the Safety agent)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..config import CONFIG
from .bounds import exceeds_rate_limit


@dataclass
class SafetyCheckResult:
    ok: bool
    reason: str = ""


def safety_check(plan: List[Dict], current_triggers: Dict[str, float]) -> SafetyCheckResult:
    """Reject plans that violate bounds or rate limits."""
    for action in plan:
        sub = action.get("substation")
        mw = action.get("mw")
        if mw is None or sub is None:
            return SafetyCheckResult(False, "missing substation or mw")
        if mw < CONFIG.trigger_min_mw or mw > CONFIG.trigger_max_mw:
            return SafetyCheckResult(False, f"{sub}={mw} outside [{CONFIG.trigger_min_mw}, {CONFIG.trigger_max_mw}]")
        if sub in current_triggers and exceeds_rate_limit(current_triggers[sub], mw):
            return SafetyCheckResult(False, f"{sub}={mw} exceeds rate limit from {current_triggers[sub]}")
    return SafetyCheckResult(True)
