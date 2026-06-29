"""Forecaster — per-substation near-term stress projection.

Genuinely predictive: uses rate-of-change over recent telemetry plus the
weather trajectory to project where each substation's load will be over
the next FORECAST_HORIZON ticks, and flags substations whose projected
load will EXCEED their trigger BEFORE the load actually does.

That's the value: cascade_risk fires *before* the substation gets in trouble,
which lets the Planner lower the trigger pre-emptively to create headroom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..simulator import Simulator


FORECAST_HORIZON_TICKS = 30   # roughly 30 seconds of grid time
LOOKBACK = 8                  # ticks of history used to estimate slope


@dataclass
class StressForecast:
    substation: str
    current_load_mw: float
    current_trigger_mw: float
    predicted_load_peak_mw: float    # peak load expected within horizon
    ticks_to_violation: Optional[int] # None if no violation within horizon
    cascade_risk: float              # 0..1 — higher = more urgent
    rationale: str


class Forecaster:
    def __init__(self, sim: Simulator, horizon_ticks: int = FORECAST_HORIZON_TICKS):
        self.sim = sim
        self.horizon_ticks = horizon_ticks

    def _estimate_slope(self, series: List[float]) -> float:
        """Average per-tick slope over the last LOOKBACK points."""
        if len(series) < 2:
            return 0.0
        deltas = [series[i] - series[i - 1] for i in range(1, len(series))]
        return sum(deltas) / len(deltas)

    def _weather_slope(self) -> float:
        hist = self.sim.get_history(last_n=LOOKBACK + 2)
        if len(hist) < 2:
            return 0.0
        temps = [h.get("weather_temp_c", self.sim.state.weather_temp_c) for h in hist[-LOOKBACK:]]
        if len(temps) < 2:
            return 0.0
        return (temps[-1] - temps[0]) / max(1, len(temps) - 1)

    def forecast(self) -> Dict[str, StressForecast]:
        out: Dict[str, StressForecast] = {}
        hist = self.sim.get_history(last_n=LOOKBACK + 2)
        wslope = self._weather_slope()
        for s in self.sim.substations:
            current_load = self.sim.state.loads[s]
            trigger = self.sim.state.triggers[s]

            recent = [h["loads"][s] for h in hist[-LOOKBACK:]] if hist else [current_load]
            slope = self._estimate_slope(recent)

            # Add weather-driven load slope (0.7 MW per degree threshold model — see sim)
            effective_slope = slope + max(0.0, wslope) * 0.7

            # Project load at horizon
            projected_peak = current_load + effective_slope * self.horizon_ticks

            # When (if ever) does projected load cross trigger?
            ticks_to_violation: Optional[int] = None
            if effective_slope > 0:
                headroom = trigger - current_load
                if headroom <= 0:
                    ticks_to_violation = 0
                else:
                    ticks_to_violation = int(headroom / effective_slope)
                    if ticks_to_violation > self.horizon_ticks:
                        ticks_to_violation = None

            # Cascade risk: flag if violation is projected within a generous
            # horizon OR current headroom is already low. Loosened on 06-28
            # so heuristic mode actually fires.
            cur_headroom = max(0.0, trigger - current_load)
            headroom_pct = cur_headroom / max(1.0, trigger)
            if (ticks_to_violation is not None
                    and ticks_to_violation < 25
                    and headroom_pct < 0.50):
                # 1.0 when violation imminent (<=3 ticks), 0.4 at 25-tick edge
                urgency = 1.0 - min(1.0, ticks_to_violation / 25.0) * 0.6
            elif cur_headroom < 5:
                urgency = 0.7
            else:
                urgency = 0.0

            rationale = self._explain(slope, wslope, ticks_to_violation, cur_headroom)
            out[s] = StressForecast(
                substation=s,
                current_load_mw=round(current_load, 2),
                current_trigger_mw=round(trigger, 2),
                predicted_load_peak_mw=round(projected_peak, 2),
                ticks_to_violation=ticks_to_violation,
                cascade_risk=round(urgency, 3),
                rationale=rationale,
            )
        return out

    def _explain(self, slope: float, wslope: float,
                 tv: Optional[int], headroom: float) -> str:
        parts = []
        if slope > 0.5:
            parts.append(f"load rising fast (+{slope:.1f} MW/tick)")
        elif slope > 0.1:
            parts.append(f"load rising slowly (+{slope:.1f} MW/tick)")
        elif slope < -0.1:
            parts.append(f"load falling ({slope:.1f} MW/tick)")
        else:
            parts.append("load steady")
        if wslope > 0.1:
            parts.append(f"weather adding {wslope*0.7:.1f} MW/tick")
        if tv is not None:
            parts.append(f"violates trigger in {tv} ticks")
        elif headroom < 5:
            parts.append(f"only {headroom:.1f} MW headroom")
        return "; ".join(parts)

    def project_after_plan(self, plan: List[Dict]) -> Dict[str, Dict]:
        """Project per-substation outcome AFTER the plan is applied.

        Returns dict {substation -> {projected_load, shed_mw, headroom}}.
        Uses one-step-ahead projection from the current state with the plan's
        triggers applied, then applies ring-topology spillover from any
        substation that sheds.
        """
        triggers = dict(self.sim.state.triggers)
        for a in plan:
            triggers[a["substation"]] = a["mw"]

        fc = self.forecast()
        n = len(self.sim.substations)

        # Step 1: project peak load per substation, cap at new trigger
        projected_load: Dict[str, float] = {}
        per_sub_shed: Dict[str, float] = {}
        for s in self.sim.substations:
            peak = fc[s].predicted_load_peak_mw
            new_trigger = triggers[s]
            if peak > new_trigger:
                per_sub_shed[s] = peak - new_trigger
                projected_load[s] = new_trigger
            else:
                per_sub_shed[s] = 0.0
                projected_load[s] = peak

        # Step 2: ring-topology spillover
        spillover = {s: 0.0 for s in self.sim.substations}
        for i, s in enumerate(self.sim.substations):
            shed = per_sub_shed[s]
            if shed > 0:
                left = self.sim.substations[(i - 1) % n]
                right = self.sim.substations[(i + 1) % n]
                spillover[left] += shed * 0.30
                spillover[right] += shed * 0.30

        # Step 3: apply spillover (capped at post-plan trigger)
        for s in self.sim.substations:
            projected_load[s] = min(projected_load[s] + spillover[s], triggers[s])

        return {s: {
            "projected_load_mw": round(projected_load[s], 2),
            "shed_mw": round(per_sub_shed[s], 2),
            "headroom_mw": round(triggers[s] - projected_load[s], 2),
            "post_trigger_mw": triggers[s],
        } for s in self.sim.substations}
