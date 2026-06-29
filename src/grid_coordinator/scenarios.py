"""Scenario runner. Runs a named stress scenario over N ticks, optionally
with or without the agent's intervention, and collects outcome metrics.

This is the core "demonstration" — the value of the project is shown by
comparing what happens without the agent (cascades) vs with it (avoided).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .controller import GridCoordinatorController
from .rag.indexer import Indexer
from .rag.retriever import Retriever
from .rag.store import VectorStore
from .simulator import Simulator, SCENARIOS


@dataclass
class ScenarioRun:
    scenario: str
    ticks: int
    with_agent: bool
    cascade_events: int = 0
    peak_freq_excursion_hz: float = 0.0     # max distance from 60 Hz
    total_shed_mw: float = 0.0
    min_headroom_mw: float = 0.0
    final_frequency_avg: float = 0.0
    actions_taken: int = 0
    history_snapshot: List[Dict] = field(default_factory=list)


def _build_retriever() -> Retriever:
    store = VectorStore()
    indexer = Indexer(store)
    indexer.load_runbooks("data/runbooks")
    indexer.load_physics_notes("data/physics_notes")
    indexer.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    return Retriever(store)


def run_scenario(scenario_name: str, ticks: int = 60, with_agent: bool = True,
                 n_substations: int = 20, seed: int = 42) -> ScenarioRun:
    """Run a scenario from scratch."""
    if scenario_name not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario_name}; "
                         f"choose from {list(SCENARIOS.keys())}")

    subs = [f"S{i+1:02d}" for i in range(n_substations)]
    sim = Simulator(substations=subs, seed=seed)
    retriever = _build_retriever()
    controller = GridCoordinatorController(sim, retriever) if with_agent else None

    run = ScenarioRun(scenario=scenario_name, ticks=ticks, with_agent=with_agent)
    total_shed = 0.0
    peak_excursion = 0.0
    min_headroom = 1e9
    actions = 0

    if with_agent and controller is not None:
        controller.scenario = scenario_name

    for t in range(ticks):
        if with_agent and controller is not None:
            summary = controller.run_tick(log=False)
            actions += len(summary.get("chosen_plan", [])) if isinstance(summary.get("chosen_plan"), list) else 0
        else:
            sim.step(scenario=scenario_name)

        # Measure
        f_avg = sum(sim.state.frequencies.values()) / len(sim.state.frequencies)
        excursion = abs(60.0 - f_avg)
        if excursion > peak_excursion:
            peak_excursion = excursion
        # Min headroom across substations
        for s in sim.substations:
            headroom = sim.state.triggers[s] - sim.state.loads[s]
            if headroom < min_headroom:
                min_headroom = headroom
        if sim.state.history:
            total_shed += sim.state.history[-1].get("total_shed_mw", 0.0)

    run.cascade_events = sim.state.cascade_events
    run.peak_freq_excursion_hz = round(peak_excursion, 4)
    run.total_shed_mw = round(total_shed, 2)
    run.min_headroom_mw = round(min_headroom, 2)
    run.final_frequency_avg = round(sum(sim.state.frequencies.values()) /
                                     len(sim.state.frequencies), 4)
    run.actions_taken = actions
    run.history_snapshot = sim.state.history[:]
    return run


def compare(scenario_name: str, ticks: int = 60,
            n_substations: int = 20, seed: int = 42) -> Dict:
    """Run the same scenario twice (without agent, then with) and return both."""
    without = run_scenario(scenario_name, ticks=ticks, with_agent=False,
                           n_substations=n_substations, seed=seed)
    with_ = run_scenario(scenario_name, ticks=ticks, with_agent=True,
                         n_substations=n_substations, seed=seed)
    return {
        "scenario": scenario_name,
        "ticks": ticks,
        "without_agent": {
            "cascade_events": without.cascade_events,
            "peak_freq_excursion_hz": without.peak_freq_excursion_hz,
            "total_shed_mw": without.total_shed_mw,
            "min_headroom_mw": without.min_headroom_mw,
            "final_frequency_avg": without.final_frequency_avg,
        },
        "with_agent": {
            "cascade_events": with_.cascade_events,
            "peak_freq_excursion_hz": with_.peak_freq_excursion_hz,
            "total_shed_mw": with_.total_shed_mw,
            "min_headroom_mw": with_.min_headroom_mw,
            "final_frequency_avg": with_.final_frequency_avg,
            "actions_taken": with_.actions_taken,
        },
        "without_history": without.history_snapshot,
        "with_history": with_.history_snapshot,
    }
