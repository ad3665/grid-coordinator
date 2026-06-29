"""Main ReAct + ToT control loop. Wires together every component."""
from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Optional

from .agents.critic import llm_tiebreaker
from .agents.forecaster import Forecaster
from .agents.planner import propose_plans
from .agents.safety import SafetyAgent
from .audit import log_event
from .config import CONFIG
from .mcp.state import MCPState
from .rag.retriever import Retriever
from .safety.input_validation import validate_telemetry, TelemetryValidationError
from .simulator import Simulator
from .tot.beam import beam_search


class GridCoordinatorController:
    """Orchestrates one ReAct tick. The Decide step is replaced by ToT beam search."""

    def __init__(self, sim: Simulator, retriever: Retriever, scenario: Optional[str] = None):
        self.sim = sim
        self.retriever = retriever
        self.forecaster = Forecaster(sim)
        self.safety_agent = SafetyAgent()
        self.mcp = MCPState(sim)
        self.scenario: Optional[str] = scenario
        self.last_tick_summary: Optional[Dict] = None

    def run_tick(self, log: bool = True) -> Dict:
        """Run one control tick."""
        # 1. Sense - read telemetry
        telemetry = self.sim.get_telemetry()
        try:
            validate_telemetry(telemetry)
        except TelemetryValidationError as e:
            log_event("input_validation_failed", {"reason": str(e)})
            # Fallback: do nothing this tick (hold previous trigger)
            self.sim.step(scenario=self.scenario)
            self.last_tick_summary = {"tick": self.sim.state.tick, "status": "fallback_input"}
            return self.last_tick_summary

        # 2. Forecast & detect
        forecasts = self.forecaster.forecast()
        at_risk = [s for s, f in forecasts.items() if f.cascade_risk > 0]

        # 3. Decide via ToT (using MCP branch sandboxes for isolation)
        self.mcp.tick_start_snapshot()

        # RAG: retrieve precedents
        risky_subs = ",".join(at_risk) if at_risk else "general"
        query = f"frequency dip or cascade risk involving {risky_subs}"
        retrieved = self.retriever.search(
            query, k=5,
            filter={"substations": at_risk} if at_risk else None,
        )
        # If metadata filter returned nothing, retry without it
        if not retrieved:
            retrieved = self.retriever.search(query, k=5)

        # Planner proposes K candidates
        current_triggers = self.sim.get_active_config()
        seed_plans = propose_plans(forecasts, retrieved, current_triggers)

        # ToT beam search
        beam_result = beam_search(seed_plans, self.forecaster, current_triggers, retrieved, scenario=self.scenario)

        # Tie-breaker if scores cluster
        # (For MVP we run it only when forced; the score-based pick is usually enough.)
        # 4. Safety review
        safety_decision = self.safety_agent.review(
            beam_result.chosen_plan.get("sequence", []), current_triggers)

        if not safety_decision.accepted:
            log_event("safety_rejected", {
                "plan": beam_result.chosen_plan,
                "reason": safety_decision.reason})
            # Fallback: hold previous trigger
            self.sim.step(scenario=self.scenario)
            self.last_tick_summary = {
                "tick": self.sim.state.tick,
                "status": "safety_rejected",
                "reason": safety_decision.reason,
                "retrieved": [r.chunk_id for r in retrieved],
            }
            return self.last_tick_summary

        # 5. Act - actuation through MCP (touches real simulator exactly once)
        self.mcp.commit_to_real_simulator(safety_decision.plan)

        # 6. World step (the sim advances by one tick)
        self.sim.step(scenario=self.scenario)

        # 7. Observe + Verify - log outcome for episodic memory
        post_telem = self.sim.get_telemetry()
        post_freqs = {s: t.frequency_hz for s, t in post_telem.items()}
        avg_freq = sum(post_freqs.values()) / len(post_freqs)
        reward = -abs(60.0 - avg_freq)  # closer to 60 Hz is better

        summary = {
            "tick": self.sim.state.tick,
            "status": "ok",
            "at_risk": at_risk,
            "retrieved": [r.chunk_id for r in retrieved],
            "considered_plans": beam_result.explored,
            "chosen_plan": safety_decision.plan,
            "chosen_score": beam_result.chosen_score.score,
            "score_components": beam_result.chosen_score.components,
            "safety_clamped": safety_decision.clamped,
            "post_frequency_avg": round(avg_freq, 4),
            "reward": round(reward, 4),
        }
        if log:
            log_event("tick_summary", summary)
        self.last_tick_summary = summary
        return summary
