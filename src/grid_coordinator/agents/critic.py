"""Critic — scores plans by simulating their outcome in a sandbox copy."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..agents.forecaster import Forecaster
from ..llm import chat_json
from ..config import CONFIG
from ..safety import safety_check, SafetyCheckResult

EVAL_HORIZON = 12   # ticks of mini-simulation per candidate plan


@dataclass
class PlanScore:
    plan: Dict
    score: float
    components: Dict[str, float]
    safety: SafetyCheckResult


NOMINAL_HZ = 60.0
HZ_BAND = 0.5


def score_plan(plan: Dict, forecaster: Forecaster, current_triggers: Dict[str, float],
               scenario: Optional[str] = None) -> PlanScore:
    # Defensive: handle malformed LLM plans
    if not isinstance(plan, dict):
        return PlanScore(plan={"sequence": []}, score=-99999.0,
                         components={"malformed_plan": 1.0}, safety=SafetyCheckResult(False, "non-dict plan"))
    sequence = plan.get("sequence", [])
    # Defensive: filter out any non-dict items (LLMs sometimes emit strings)
    sequence = [a for a in sequence if isinstance(a, dict) and "substation" in a and "mw" in a]
    # Split by action type so safety_check only sees trigger actions
    trigger_actions = [a for a in sequence if a.get("action", "set_trigger") == "set_trigger"]
    dr_actions = [a for a in sequence if a.get("action") == "dispatch_dr"]

    sc = safety_check(trigger_actions, current_triggers)
    if not sc.ok:
        return PlanScore(plan=plan, score=-9999.0,
                         components={"safety_violation": 1.0}, safety=sc)

    sim = forecaster.sim
    snap = sim.snapshot()
    try:
        # Apply trigger changes
        for a in trigger_actions:
            sim.set_trigger(a["substation"], a["mw"])
        # Dispatch DR
        for a in dr_actions:
            sim.dispatch_dr(a["substation"], a["mw"],
                            duration=a.get("duration", 8))

        total_shed = 0.0
        peak_excursion = 0.0
        min_headroom = 1e9
        for _ in range(EVAL_HORIZON):
            sim.step(scenario=scenario)
            h = sim.state.history[-1]
            total_shed += h.get("total_shed_mw", 0.0)
            f_avg = sum(sim.state.frequencies.values()) / len(sim.state.frequencies)
            ex = abs(60.0 - f_avg)
            if ex > peak_excursion:
                peak_excursion = ex
            for s in sim.substations:
                hr = sim.state.triggers[s] - sim.state.loads[s]
                if hr < min_headroom:
                    min_headroom = hr
    finally:
        sim.restore(snap)

    move_size = sum(abs(a.get("mw", 0)) for a in dr_actions)
    move_size += sum(abs(a["mw"] - current_triggers.get(a["substation"], a["mw"])) for a in trigger_actions)

    components = {
        "sim_total_shed_mw": round(total_shed, 2),
        "sim_peak_freq_excursion_hz": round(peak_excursion, 4),
        "sim_min_headroom_mw": round(min_headroom, 2),
        "move_size": round(move_size, 2),
        "dr_actions": len(dr_actions),
        "trigger_actions": len(trigger_actions),
    }
    # Score: penalise excursion and shed; small action-count penalty so we
    # don't prefer marginal action over no-op.
    action_count_penalty = 0.3 * (len(trigger_actions) + len(dr_actions))
    # DR has a small per-MW cost — operator pain — but much less than shed
    dr_cost = 0.3 * sum(a.get("mw", 0) for a in dr_actions)
    score = (- (500.0 * peak_excursion)
             - (1.0 * total_shed)
             - dr_cost
             + (0.3 * min_headroom)
             - (0.05 * move_size)
             - action_count_penalty)
    return PlanScore(plan=plan, score=round(score, 3), components=components, safety=sc)


def llm_tiebreaker(top_plans: List[PlanScore],
                   retrieved_summary: str = "") -> int:
    if len(top_plans) <= 1:
        return 0
    payload = {
        "candidates": [{
            "index": i,
            "sequence": ps.plan.get("sequence"),
            "rationale": ps.plan.get("rationale"),
            "components": ps.components,
        } for i, ps in enumerate(top_plans)],
        "retrieved_summary": retrieved_summary,
    }
    sys = (
        "You are the Critic agent acting as an LLM-as-judge tie-breaker. "
        "Choose the more defensible plan among the candidates, using the retrieved "
        "precedents to justify your pick. Return ONLY JSON: "
        '{"winner_index": N, "rationale": "..."}.'
    )
    if CONFIG.agent_use_llm:
        try:
            result = chat_json([
                {"role": "system", "content": sys},
                {"role": "user", "content": json.dumps(payload)},
            ])
            if isinstance(result, dict) and "winner_index" in result:
                idx = int(result["winner_index"])
                if 0 <= idx < len(top_plans):
                    return idx
        except Exception:
            pass
    return min(range(len(top_plans)), key=lambda i: top_plans[i].components.get("move_size", 1e9))
