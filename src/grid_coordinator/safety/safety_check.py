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
    """Reject plans that violate bounds or rate limits.

    Trigger actions (set_trigger) are bound-checked. Dispatch-DR actions are
    checked separately — they request a positive MW within a per-action cap.
    """
    for action in plan:
        sub = action.get("substation")
        mw = action.get("mw")
        if mw is None or sub is None:
            return SafetyCheckResult(False, "missing substation or mw")
        kind = action.get("action", "set_trigger")
        if kind == "dispatch_dr":
            if mw <= 0 or mw > CONFIG.max_dr_mw_per_action:
                return SafetyCheckResult(False,
                    f"dispatch_dr {sub}={mw} outside (0, {CONFIG.max_dr_mw_per_action}]")
            continue
        # set_trigger path
        if mw < CONFIG.trigger_min_mw or mw > CONFIG.trigger_max_mw:
            return SafetyCheckResult(False,
                f"{sub}={mw} outside [{CONFIG.trigger_min_mw}, {CONFIG.trigger_max_mw}]")
        if sub in current_triggers and exceeds_rate_limit(current_triggers[sub], mw):
            return SafetyCheckResult(False,
                f"{sub}={mw} exceeds rate limit from {current_triggers[sub]}")
    return SafetyCheckResult(True)
