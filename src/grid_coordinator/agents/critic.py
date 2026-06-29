"""Critic — scores plans by simulating their outcome in a sandbox copy.

For each candidate plan:
  1) Snapshot the simulator.
  2) Apply the plan's triggers.
  3) Step the simulator forward EVAL_HORIZON ticks under the current scenario.
  4) Measure: total shed, peak frequency excursion, min headroom.
  5) Restore the snapshot.

This is the MCP branch-sandbox pattern from Checkpoint 4.1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..agents.forecaster import Forecaster
from ..llm import chat_json
from ..config import CONFIG
from ..safety import safety_check, SafetyCheckResult

EVAL_HORIZON = 4  # ticks of mini-simulation per candidate plan (was 2 — 2 was
#                  too short to see the oscillation cost from sudden shed)


@dataclass
class PlanScore:
    plan: Dict
    score: float
    components: Dict[str, float]
    safety: SafetyCheckResult


# Frequency target: 60 Hz +/- 0.5 Hz
NOMINAL_HZ = 60.0
HZ_BAND = 0.5


def score_plan(plan: Dict, forecaster: Forecaster, current_triggers: Dict[str, float],
               scenario: Optional[str] = None) -> PlanScore:
    """Score a plan by mini-simulating EVAL_HORIZON ticks with it applied."""
    sequence = plan.get("sequence", [])
    sc = safety_check(sequence, current_triggers)
    if not sc.ok:
        return PlanScore(plan=plan, score=-9999.0,
                         components={"safety_violation": 1.0}, safety=sc)

    sim = forecaster.sim
    snap = sim.snapshot()
    try:
        # Apply the plan's triggers
        for a in sequence:
            sim.set_trigger(a["substation"], a["mw"])
        # Step EVAL_HORIZON times under the current scenario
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

    move_size = sum(abs((dict(current_triggers) | {a["substation"]: a["mw"]})[s] - current_triggers[s])
                    for s in current_triggers for a in [{"substation": s, "mw": next((a["mw"] for a in sequence if a["substation"] == s), current_triggers[s])}])
    # Simpler move-size calc
    move_size = sum(abs(a["mw"] - current_triggers.get(a["substation"], a["mw"])) for a in sequence)

    components = {
        "sim_total_shed_mw": round(total_shed, 2),
        "sim_peak_freq_excursion_hz": round(peak_excursion, 4),
        "sim_min_headroom_mw": round(min_headroom, 2),
        "move_size": round(move_size, 2),
    }
    # Score: penalise excursion and shed at ratios closer to the project's
    # damage metric (excursion is 5000x shed in damage). Also add a small
    # constant penalty for non-empty plans so the Critic doesn't pick
    # tiny-benefit shed over no-op.
    action_count_penalty = 0.5 * len(sequence)   # 06-28 do-nothing bias
    score = (- (500.0 * peak_excursion)
             - (1.0 * total_shed)
             + (0.3 * min_headroom)
             - (0.1 * move_size)
             - action_count_penalty)
    return PlanScore(plan=plan, score=round(score, 3), components=components, safety=sc)


def llm_tiebreaker(top_plans: List[PlanScore],
                   retrieved_summary: str = "") -> int:
    """Ask the LLM to pick among close-scoring plans. Returns the winner index in top_plans."""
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
    # Fall back to "more conservative plan" — smallest total move
    return min(range(len(top_plans)), key=lambda i: top_plans[i].components.get("move_size", 1e9))
