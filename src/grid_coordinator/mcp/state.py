"""MCP-style shared state. Holds the live frontier, retrieved evidence,
forecast cache, procedural-memory updates, and gives each ToT branch an
isolated simulator-state sandbox.

In production this would run as a real MCP server. For the MVP we use an
in-process class with the same interface and isolation guarantees.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..simulator import Simulator, SimulatorState


@dataclass
class BranchSandbox:
    """A per-branch copy of simulator state. The branch only ever touches its copy."""
    branch_id: str
    snapshot: SimulatorState
    forecast_cache: Dict[str, Any] = field(default_factory=dict)


class MCPState:
    """Shared store. Snapshots the simulator at the start of each tick and hands
    out branch-isolated copies on request."""

    def __init__(self, sim: Simulator):
        self.sim = sim
        self._snapshot: Optional[SimulatorState] = None
        self.frontier: List[Dict] = []
        self.retrieved_evidence: List[Dict] = []
        self.procedural_memory: List[str] = []

    def tick_start_snapshot(self) -> None:
        """Take one snapshot at the start of a tick; all branches branch from this."""
        self._snapshot = self.sim.snapshot()
        self.frontier.clear()
        self.retrieved_evidence.clear()

    def get_branch_sandbox(self, branch_id: str) -> BranchSandbox:
        assert self._snapshot is not None, "tick_start_snapshot() must be called first"
        return BranchSandbox(branch_id=branch_id, snapshot=copy.deepcopy(self._snapshot))

    def commit_to_real_simulator(self, plan: List[Dict]) -> None:
        """Apply a chosen plan to the REAL simulator. Touched exactly once per tick."""
        for action in plan:
            self.sim.set_trigger(action["substation"], action["mw"])

    def add_procedural_lesson(self, lesson: str) -> None:
        if lesson:
            self.procedural_memory.append(lesson)
