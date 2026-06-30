"""MCP-style shared state. Holds the live frontier, retrieved evidence,
forecast cache, procedural-memory updates, and gives each ToT branch an
isolated simulator-state sandbox.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..simulator import Simulator, SimulatorState


@dataclass
class BranchSandbox:
    branch_id: str
    snapshot: SimulatorState
    forecast_cache: Dict[str, Any] = field(default_factory=dict)


class MCPState:
    def __init__(self, sim: Simulator):
        self.sim = sim
        self._snapshot: Optional[SimulatorState] = None
        self.frontier: List[Dict] = []
        self.retrieved_evidence: List[Dict] = []
        self.procedural_memory: List[str] = []

    def tick_start_snapshot(self) -> None:
        self._snapshot = self.sim.snapshot()
        self.frontier.clear()
        self.retrieved_evidence.clear()

    def get_branch_sandbox(self, branch_id: str) -> BranchSandbox:
        assert self._snapshot is not None, "tick_start_snapshot() must be called first"
        return BranchSandbox(branch_id=branch_id, snapshot=copy.deepcopy(self._snapshot))

    def commit_to_real_simulator(self, plan: List[Dict]) -> None:
        """Apply chosen plan to the real simulator. Touched once per tick."""
        for action in plan:
            if not isinstance(action, dict) or "substation" not in action or "mw" not in action:
                continue  # defensive: skip malformed LLM-emitted actions
            kind = action.get("action", "set_trigger")
            if kind == "dispatch_dr":
                self.sim.dispatch_dr(action["substation"], action["mw"],
                                     duration=action.get("duration", 8))
            else:
                self.sim.set_trigger(action["substation"], action["mw"])

    def add_procedural_lesson(self, lesson: str) -> None:
        if lesson:
            self.procedural_memory.append(lesson)
