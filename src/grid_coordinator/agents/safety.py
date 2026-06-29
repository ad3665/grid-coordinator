"""Safety / Guardrail agent — last stop before actuation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..safety import safety_check, clamp_to_bounds, exceeds_rate_limit


@dataclass
class SafetyDecision:
    accepted: bool
    plan: List[Dict]
    reason: Optional[str] = None
    clamped: bool = False


class SafetyAgent:
    """Re-checks the winning plan and either accepts, clamps, or rejects."""

    def review(self, plan: List[Dict], current_triggers: Dict[str, float]) -> SafetyDecision:
        sc = safety_check(plan, current_triggers)
        if not sc.ok:
            # Try clamping in-bounds and re-checking
            clamped = []
            for a in plan:
                a2 = dict(a)
                a2["mw"] = clamp_to_bounds(a2["mw"])
                clamped.append(a2)
            sc2 = safety_check(clamped, current_triggers)
            if sc2.ok:
                return SafetyDecision(accepted=True, plan=clamped, reason="clamped to bounds", clamped=True)
            return SafetyDecision(accepted=False, plan=plan, reason=sc.reason)
        return SafetyDecision(accepted=True, plan=plan)
