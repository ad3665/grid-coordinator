"""Beam search at the Decide step.

A *thought* is a partial action plan (ordered SetTrigger calls).
A *branch* extends the plan with one more SetTrigger.
We keep the top-W plans at each depth (beam width) and stop at the depth limit,
when a 'good leaf' is reached, or when the budget is hit.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..agents.critic import PlanScore, score_plan
from ..agents.forecaster import Forecaster
from ..config import CONFIG
from ..rag.retriever import RAGResult


@dataclass
class BeamResult:
    chosen_plan: Dict
    chosen_score: PlanScore
    explored: int


def _extend_plan(plan: Dict, next_action: Dict) -> Dict:
    new = copy.deepcopy(plan)
    new.setdefault("sequence", []).append(next_action)
    rats = (plan.get("rationale", "") + " | " + next_action.get("rationale", "")).strip(" |")
    new["rationale"] = rats
    return new


def beam_search(seed_plans: List[Dict],
                forecaster: Forecaster,
                current_triggers: Dict[str, float],
                retrieved: List[RAGResult],
                beam_width: Optional[int] = None,
                depth_limit: Optional[int] = None,
                scenario: Optional[str] = None,
                ) -> BeamResult:
    beam_width = beam_width or CONFIG.beam_width
    depth_limit = depth_limit or CONFIG.depth_limit

    # Depth 1: score the seed plans
    scored: List[PlanScore] = [score_plan(p, forecaster, current_triggers, scenario=scenario) for p in seed_plans]
    # Drop safety violations and below-floor scores
    scored = [s for s in scored if s.safety.ok and s.score > -1e6]
    if not scored:
        return BeamResult(chosen_plan={"sequence": []},
                          chosen_score=PlanScore({}, -1.0, {}, None),
                          explored=len(seed_plans))

    scored.sort(key=lambda x: -x.score)
    beam = scored[:beam_width]
    explored = len(scored)
    best_overall = beam[0]

    for depth in range(2, depth_limit + 1):
        next_candidates: List[PlanScore] = []
        # For each beam plan, try extending it with one more action over remaining substations
        used_substations_per_plan = [{a["substation"] for a in ps.plan.get("sequence", [])}
                                     for ps in beam]
        for ps_idx, ps in enumerate(beam):
            used = used_substations_per_plan[ps_idx]
            for sub in current_triggers:
                if sub in used:
                    continue
                for delta in (-8, -12):
                    new_mw = max(40, min(120, current_triggers[sub] + delta))
                    extended = _extend_plan(ps.plan, {"substation": sub, "mw": round(new_mw, 1)})
                    s2 = score_plan(extended, forecaster, current_triggers, scenario=scenario)
                    if s2.safety.ok and s2.score > -1e6:
                        next_candidates.append(s2)
                        explored += 1
        if not next_candidates:
            break
        next_candidates.sort(key=lambda x: -x.score)
        beam = next_candidates[:beam_width]
        if beam[0].score > best_overall.score:
            best_overall = beam[0]
        # Good leaf: if the best plan has positive headroom and zero over-shed, we can stop
        comp = beam[0].components
        if comp.get("frequency_margin", -1) > 5 and comp.get("over_shed", 1e9) < 0.1:
            break

    return BeamResult(chosen_plan=best_overall.plan,
                      chosen_score=best_overall,
                      explored=explored)
