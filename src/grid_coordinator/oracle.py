"""Oracle agent — hand-tuned 'theoretically optimal' plan per scenario.

The oracle KNOWS the scenario's future load curve (it was hand-tuned with that
knowledge). Use it as the ceiling against which your real agent is measured.
The agent can never beat the oracle because the agent doesn't have future info.

Each plan is a dict mapping {tick_at_which_to_apply: [SetTrigger actions]}.
"""
from __future__ import annotations

from typing import Dict, List


# Per-scenario hand-tuned action plans.
# Each entry: tick -> list of {substation, mw} actions to apply AT THAT TICK
# (before sim.step is called for that tick).
ORACLE_PLANS: Dict[str, Dict[int, List[Dict]]] = {
    "calm": {},

    # Heat wave: weather temp rises after tick 5 at 0.12C/tick, eventually +10C above 22.
    # At long horizons (70+ ticks), substations near their starting trigger of ~100 MW
    # may shed. Oracle modestly lowers triggers on the highest-loaded subs (S15-S20)
    # right when temp impact starts compounding (~tick 25).
    "heat_wave": {
        25: [{"substation": "S20", "mw": 96.0},
             {"substation": "S19", "mw": 95.0},
             {"substation": "S18", "mw": 95.0}],
        26: [{"substation": "S17", "mw": 95.0},
             {"substation": "S16", "mw": 95.0}],
    },

    # Demand spike on S06 ticks 8-16. Minimal: just lower S06 to 92 at tick 7.
    "demand_spike_one": {
        7: [{"substation": "S06", "mw": 92.0}],
    },

    # Cluster rise on S10-S13 starting tick 5 (+1.5 MW/tick for 26 ticks).
    # Minimal: lower them by 8 MW at tick 4, distributed over 2 ticks (rate limit).
    "cluster_rise": {
        4: [{"substation": "S10", "mw": 92.0},
            {"substation": "S11", "mw": 93.0}],
        5: [{"substation": "S12", "mw": 94.0},
            {"substation": "S13", "mw": 92.0}],
    },

    # Cold snap on S01-S06 starting tick 10 (+1.2 MW/tick for 20 ticks).
    # Minimal: small drops at tick 9 to absorb the rise.
    "cold_snap": {
        9: [{"substation": "S01", "mw": 95.0},
            {"substation": "S02", "mw": 96.0},
            {"substation": "S03", "mw": 96.0}],
        10: [{"substation": "S04", "mw": 92.0},
             {"substation": "S05", "mw": 93.0},
             {"substation": "S06", "mw": 94.0}],
    },
}


def get_oracle_actions_for_tick(scenario: str, next_tick: int) -> List[Dict]:
    """Return the oracle's action plan for the tick about to be executed.

    next_tick is the tick number that sim.step() is about to advance TO
    (i.e., current state.tick + 1).
    """
    plan = ORACLE_PLANS.get(scenario, {})
    return plan.get(next_tick, [])
