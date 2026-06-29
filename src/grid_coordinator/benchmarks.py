"""Benchmark harness: runs each scenario in 4 modes and computes a performance
score for each mode against the no-agent baseline and the oracle ceiling.

Modes:
  - no_agent:   pure simulation, no intervention
  - oracle:     hand-tuned scenario-aware plan (knows future; defines ceiling)
  - heuristic:  controller with AGENT_USE_LLM=false  (Planner uses fast heuristic)
  - llm_react:  controller with AGENT_USE_LLM=true   (Planner uses Ollama LLM)

Damage function:
  damage = w_shed * total_shed_mw
         + w_freq * (peak_freq_excursion_hz * 100)
         + w_cascade * cascade_events
  (lower is better)

Performance score (per agent):
  score = (damage_no_agent - damage_agent) / max(eps, damage_no_agent - damage_oracle)
  0.0 = no improvement (matched baseline)
  1.0 = matched oracle (perfect)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .config import CONFIG
from .controller import GridCoordinatorController
from .oracle import get_oracle_actions_for_tick
from .rag.indexer import Indexer
from .rag.retriever import Retriever
from .rag.store import VectorStore
from .simulator import Simulator, SCENARIOS


# Per-scenario tick counts at which the scenario produces measurable stress
SCENARIO_DEFAULT_TICKS = {
    "calm": 30,
    "demand_spike_one": 25,
    "cluster_rise": 40,
    "cold_snap": 40,
    "heat_wave": 70,
}

# Damage weights (tunable)
W_SHED = 1.0
W_FREQ = 50.0    # 1 Hz excursion ≈ 50 MW of shed equivalent in damage
W_CASCADE = 20.0


@dataclass
class RunMetrics:
    mode: str
    scenario: str
    ticks: int
    total_shed_mw: float = 0.0
    peak_freq_excursion_hz: float = 0.0
    cascade_events: int = 0
    actions_taken: int = 0
    wall_clock_sec: float = 0.0
    damage: float = 0.0
    score: Optional[float] = None  # only set for agent modes

    def to_dict(self) -> Dict:
        return asdict(self)


def _build_retriever() -> Retriever:
    store = VectorStore()
    ix = Indexer(store)
    ix.load_runbooks("data/runbooks")
    ix.load_physics_notes("data/physics_notes")
    ix.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    return Retriever(store)


def _measure(scenario: str, sim: Simulator, ticks: int, actions_taken: int,
             wall_clock: float, mode: str) -> RunMetrics:
    total_shed = sum(h.get("total_shed_mw", 0.0) for h in sim.state.history[-ticks:])
    peak_excursion = max((abs(60.0 - h["frequency"]) for h in sim.state.history[-ticks:]),
                        default=0.0)
    metrics = RunMetrics(
        mode=mode,
        scenario=scenario,
        ticks=ticks,
        total_shed_mw=round(total_shed, 2),
        peak_freq_excursion_hz=round(peak_excursion, 4),
        cascade_events=sim.state.cascade_events,
        actions_taken=actions_taken,
        wall_clock_sec=round(wall_clock, 2),
    )
    metrics.damage = round(
        W_SHED * metrics.total_shed_mw
        + W_FREQ * (metrics.peak_freq_excursion_hz * 100)
        + W_CASCADE * metrics.cascade_events,
        2,
    )
    return metrics


def run_no_agent(scenario: str, ticks: int = 30, n_substations: int = 20,
                 seed: int = 42) -> RunMetrics:
    subs = [f"S{i+1:02d}" for i in range(n_substations)]
    sim = Simulator(substations=subs, seed=seed)
    t0 = time.time()
    for _ in range(ticks):
        sim.step(scenario=scenario)
    return _measure(scenario, sim, ticks, 0, time.time() - t0, "no_agent")


def run_oracle(scenario: str, ticks: int = 30, n_substations: int = 20,
               seed: int = 42) -> RunMetrics:
    subs = [f"S{i+1:02d}" for i in range(n_substations)]
    sim = Simulator(substations=subs, seed=seed)
    actions = 0
    t0 = time.time()
    for _ in range(ticks):
        # Get oracle actions for the tick that's about to happen
        next_tick = sim.state.tick + 1
        for a in get_oracle_actions_for_tick(scenario, next_tick):
            if a["substation"] in sim.state.triggers:
                sim.set_trigger(a["substation"], a["mw"])
                actions += 1
        sim.step(scenario=scenario)
    return _measure(scenario, sim, ticks, actions, time.time() - t0, "oracle")


def run_agent(scenario: str, mode: str, ticks: int = 30, n_substations: int = 20,
              seed: int = 42) -> RunMetrics:
    """mode in {'heuristic', 'llm_react'}. Temporarily flips AGENT_USE_LLM for llm_react."""
    assert mode in ("heuristic", "llm_react"), f"bad mode {mode}"

    # Flip the config flag for the duration of this run
    previous_env = os.environ.get("AGENT_USE_LLM")
    os.environ["AGENT_USE_LLM"] = "true" if mode == "llm_react" else "false"
    # Reload CONFIG by re-importing the module (CONFIG is frozen at import time)
    from . import config as _cfg_mod
    import importlib
    importlib.reload(_cfg_mod)
    # Also reload modules that imported CONFIG by reference
    from .agents import planner as _planner_mod
    from .agents import critic as _critic_mod
    importlib.reload(_planner_mod)
    importlib.reload(_critic_mod)

    subs = [f"S{i+1:02d}" for i in range(n_substations)]
    sim = Simulator(substations=subs, seed=seed)
    retriever = _build_retriever()
    controller = GridCoordinatorController(sim, retriever, scenario=scenario)
    actions = 0
    t0 = time.time()
    try:
        for _ in range(ticks):
            summary = controller.run_tick(log=False)
            actions += len(summary.get("chosen_plan") or [])
    finally:
        # Restore the env
        if previous_env is None:
            os.environ.pop("AGENT_USE_LLM", None)
        else:
            os.environ["AGENT_USE_LLM"] = previous_env
        importlib.reload(_cfg_mod)
        importlib.reload(_planner_mod)
        importlib.reload(_critic_mod)

    return _measure(scenario, sim, ticks, actions, time.time() - t0, mode)


def benchmark(scenario: str, ticks: int = 25, include_llm: bool = False,
              n_substations: int = 20, seed: int = 42) -> Dict:
    """Run no_agent, oracle, heuristic (and optionally llm_react). Compute scores."""
    no = run_no_agent(scenario, ticks, n_substations, seed)
    oracle_m = run_oracle(scenario, ticks, n_substations, seed)
    heur = run_agent(scenario, "heuristic", ticks, n_substations, seed)
    llm = run_agent(scenario, "llm_react", ticks, n_substations, seed) if include_llm else None

    # Performance score: how close to oracle's improvement
    # The score only makes sense if the oracle is actually better than the baseline.
    # If oracle damage >= baseline damage, the "oracle" plan was bad and the score
    # would be misleading — we return None and report raw improvement instead.
    eps = 0.01
    oracle_actually_helps = oracle_m.damage < no.damage - eps

    def score(agent_m: RunMetrics) -> Optional[float]:
        if not oracle_actually_helps:
            return None
        improvement = no.damage - agent_m.damage
        span = no.damage - oracle_m.damage
        return round(improvement / span, 3)

    heur.score = score(heur)
    if llm:
        llm.score = score(llm)

    return {
        "scenario": scenario,
        "ticks": ticks,
        "damage_weights": {"shed": W_SHED, "freq×100": W_FREQ, "cascade": W_CASCADE},
        "runs": {
            "no_agent":  no.to_dict(),
            "oracle":    oracle_m.to_dict(),
            "heuristic": heur.to_dict(),
            **({"llm_react": llm.to_dict()} if llm else {}),
        },
        "summary": {
            "baseline_damage": no.damage,
            "oracle_damage": oracle_m.damage,
            "max_improvement_possible_per_oracle": round(no.damage - oracle_m.damage, 2),
            "oracle_actually_better_than_baseline": oracle_actually_helps,
            "heuristic_improvement_over_baseline": round(no.damage - heur.damage, 2),
            "heuristic_score": heur.score,
            **({"llm_react_improvement_over_baseline": round(no.damage - llm.damage, 2),
                "llm_react_score": llm.score} if llm else {}),
            "interpretation": (
                "Score: 0=matched baseline, 1=matched oracle ceiling, <0=worse than baseline. "
                "When oracle is NOT better than baseline (oracle_actually_better_than_baseline=false), "
                "the score is reported as null because the 'ceiling' is invalid; use "
                "*_improvement_over_baseline directly (positive = agent helped)."
            ),
        },
    }
