"""Per-substation telemetry simulator + control API.

The simulator generates synthetic telemetry for N coupled substations and exposes
GetTelemetry / GetActiveConfig / GetHistory / SetTrigger / RequestCapture /
DispatchDR (Module 7 addition).

Coupling: ring topology. When a substation sheds, a fraction of the shed
load redistributes to its two ring neighbours.

Scenarios: a `scenario_step()` API lets you drive load with a known stress
curve (heat wave ramp, demand spike, cold snap, predictable peak storm).
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SubstationTelemetry:
    name: str
    timestamp: float
    load_mw: float
    voltage_pu: float
    frequency_hz: float
    neighbour_spillover: float
    weather_temp_c: float
    active_trigger_mw: float


@dataclass
class SimulatorState:
    substations: List[str]
    triggers: Dict[str, float]
    loads: Dict[str, float]
    voltages: Dict[str, float]
    frequencies: Dict[str, float]
    spillovers: Dict[str, float]
    weather_temp_c: float
    tick: int
    cascade_events: int = 0
    active_dr: Dict[str, float] = field(default_factory=dict)
    dr_dispatched_total: float = 0.0
    history: List[Dict] = field(default_factory=list)


DEFAULT_SUBSTATIONS = [f"S{i+1:02d}" for i in range(20)]


# ===================== Scenarios =====================

def scenario_calm(tick: int, n: int) -> Dict[int, float]:
    return {}


def scenario_heat_wave(tick: int, n: int) -> Dict[int, float]:
    return {}


def scenario_demand_spike_one(tick: int, n: int) -> Dict[int, float]:
    if 8 <= tick <= 16:
        return {5: 30.0 / 8}
    return {}


def scenario_cold_snap(tick: int, n: int) -> Dict[int, float]:
    if 10 <= tick <= 30:
        return {i: 1.2 for i in range(0, 6)}
    return {}


def _scenario_weather_offset(name: str, tick: int) -> Optional[float]:
    if name == "heat_wave":
        if tick < 5:
            return None
        return 22.0 + 0.12 * (tick - 5)
    if name == "cold_snap":
        if tick < 10:
            return None
        return 22.0 - 0.10 * (tick - 10)
    return None


def scenario_cluster_rise(tick: int, n: int) -> Dict[int, float]:
    if 5 <= tick <= 30:
        return {9: 1.5, 10: 1.5, 11: 1.5, 12: 1.5}
    return {}


def scenario_predictable_peak_storm(tick: int, n: int) -> Dict[int, float]:
    """Predictable wave hitting S07..S12. Without intervention all six cross
    their 100 MW triggers and shed simultaneously; with predictive DR the
    agent can keep each substation just below trigger."""
    deltas: Dict[int, float] = {}
    if 5 <= tick < 30:
        rise = 1.6
    elif 30 <= tick < 45:
        rise = 0.0
    elif 45 <= tick < 70:
        rise = -1.6
    else:
        return deltas
    for idx in (6, 7, 8, 9, 10, 11):
        deltas[idx] = rise
    return deltas


def scenario_recurring_storm(tick: int, n: int) -> Dict[int, float]:
    """200-tick scenario with 4 recurring peak cycles on different clusters.

    Each cycle: 25-tick rise (+1.5 MW/tick), 10-tick plateau, 15-tick decline.
    Different cluster peaks each cycle so the agent has to forecast each time:
      Cycle 1 (0..50):   S05, S06, S07
      Cycle 2 (50..100): S08, S09, S10
      Cycle 3 (100..150): S11, S12, S13
      Cycle 4 (150..200): S14, S15, S16

    A predictable, repeating pattern. Long-run cumulative damage diverges
    sharply between agent and no-action as each cycle adds to the baseline.
    """
    cycle = tick // 50
    t_in_cycle = tick % 50
    if cycle < 0 or cycle > 3:
        return {}
    # Substation indices for this cycle (0-based: S05=idx 4)
    base_idx = 4 + cycle * 3
    cluster = (base_idx, base_idx + 1, base_idx + 2)
    if 0 <= t_in_cycle < 25:
        rise = 1.5
    elif 25 <= t_in_cycle < 35:
        rise = 0.0
    elif 35 <= t_in_cycle < 50:
        rise = -1.5
    else:
        return {}
    return {idx: rise for idx in cluster if idx < n}



def scenario_fakeout_storm(tick: int, n: int) -> Dict[int, float]:
    """LLM-favoured scenario: deceptive 'head-fake' load profile.

    Each 50-tick cycle has a head-fake: load rises sharply, drops briefly,
    then rises again to a higher peak. A naive slope-based forecaster sees
    the drop and concludes 'no violation coming'. An LLM that has read the
    'fake_out_pattern' precedent recognises this as a known head-fake and
    pre-emptively dispatches DR before the real peak.

    Cycles run for 250 ticks (5 cycles), each hitting a different cluster.
    """
    cycle = tick // 50
    t_in_cycle = tick % 50
    if cycle < 0 or cycle > 4:
        return {}
    base_idx = 4 + cycle * 3
    cluster = (base_idx, base_idx + 1, base_idx + 2)
    if 0 <= t_in_cycle < 12:
        rise = 1.7       # first rise (+20 MW over 12 ticks)
    elif 12 <= t_in_cycle < 18:
        rise = -1.5      # the head-fake — slope estimator gets fooled
    elif 18 <= t_in_cycle < 35:
        rise = 1.6       # the real peak (+27 MW over 17 ticks)
    elif 35 <= t_in_cycle < 50:
        rise = -1.5      # cool down
    else:
        return {}
    return {idx: rise for idx in cluster if idx < n}


def scenario_shifted_cluster(tick: int, n: int) -> Dict[int, float]:
    """LLM-favoured scenario: critical substation hides among non-critical ones.

    Four substations (S07..S10) rise together — but only S08 has had its
    trigger reduced to 92 MW by an earlier maintenance event. Heuristic
    treats them symmetrically and dispatches DR on all four. LLM that has
    read the 'reduced_capacity_S08' precedent knows to focus DR there.

    Useful when paired with a Critic cost on total DR dispatched: precise
    targeting beats blanket dispatch.
    """
    if 5 <= tick < 30:
        return {6: 1.5, 7: 1.5, 8: 1.5, 9: 1.5}
    if 30 <= tick < 50:
        return {6: -1.5, 7: -1.5, 8: -1.5, 9: -1.5}
    return {}


SCENARIOS = {
    "calm": scenario_calm,
    "heat_wave": scenario_heat_wave,
    "demand_spike_one": scenario_demand_spike_one,
    "cold_snap": scenario_cold_snap,
    "cluster_rise": scenario_cluster_rise,
    "predictable_peak_storm": scenario_predictable_peak_storm,
    "recurring_storm": scenario_recurring_storm,
    "fakeout_storm": scenario_fakeout_storm,
    "shifted_cluster": scenario_shifted_cluster,
}


# ===================== Simulator =====================

class Simulator:
    """Synthetic N-substation grid simulator with ring coupling."""

    def __init__(self,
                 substations: Optional[List[str]] = None,
                 seed: int = 7,
                 spillover_fraction: float = 0.30):
        self.substations = substations or list(DEFAULT_SUBSTATIONS)
        self._rng = random.Random(seed)
        self.spillover_fraction = spillover_fraction
        n = len(self.substations)
        triggers = {s: 100.0 + (i % 4) for i, s in enumerate(self.substations)}
        loads = {s: 65.0 + (i * 10.0 / max(1, n - 1)) for i, s in enumerate(self.substations)}
        self.state = SimulatorState(
            substations=self.substations,
            triggers=triggers,
            loads=loads,
            voltages={s: 1.00 for s in self.substations},
            frequencies={s: 60.00 for s in self.substations},
            spillovers={s: 0.0 for s in self.substations},
            weather_temp_c=22.0,
            tick=0,
        )

    # ---------- control API ----------
    def set_trigger(self, substation: str, mw: float) -> Dict:
        if substation not in self.state.triggers:
            return {"ok": False, "error": f"unknown substation {substation}"}
        previous = self.state.triggers[substation]
        self.state.triggers[substation] = float(mw)
        return {"ok": True, "substation": substation, "previous": previous, "new": float(mw)}

    def dispatch_dr(self, substation: str, mw: float, duration: int = 8) -> Dict:
        if substation not in self.state.triggers:
            return {"ok": False, "error": f"unknown substation {substation}"}
        mw = max(0.0, float(mw))
        existing = self.state.active_dr.get(substation, 0.0)
        new_level = max(existing, mw)
        self.state.active_dr[substation] = new_level
        self.state.dr_dispatched_total += max(0.0, new_level - existing)
        return {"ok": True, "substation": substation,
                "dr_mw": new_level, "duration_ticks": duration}

    def get_telemetry(self) -> Dict[str, SubstationTelemetry]:
        out = {}
        for s in self.substations:
            out[s] = SubstationTelemetry(
                name=s, timestamp=time.time(),
                load_mw=round(self.state.loads[s], 2),
                voltage_pu=round(self.state.voltages[s], 4),
                frequency_hz=round(self.state.frequencies[s], 4),
                neighbour_spillover=round(self.state.spillovers[s], 2),
                weather_temp_c=round(self.state.weather_temp_c, 2),
                active_trigger_mw=round(self.state.triggers[s], 2),
            )
        return out

    def get_active_config(self) -> Dict[str, float]:
        return dict(self.state.triggers)

    def get_history(self, last_n: int = 60) -> List[Dict]:
        return self.state.history[-last_n:]

    def request_capture(self) -> Dict:
        return {"ok": True, "tick": self.state.tick}

    # ---------- step ----------
    def step(self,
             exogenous_demand_change: Optional[Dict[str, float]] = None,
             scenario: Optional[str] = None) -> None:
        self.state.tick += 1
        exogenous_demand_change = dict(exogenous_demand_change or {})

        if scenario:
            wt = _scenario_weather_offset(scenario, self.state.tick)
            if wt is not None:
                self.state.weather_temp_c = wt
            else:
                self.state.weather_temp_c += self._rng.uniform(-0.15, 0.15)
            fn = SCENARIOS.get(scenario)
            if fn:
                idx_deltas = fn(self.state.tick, len(self.substations))
                for idx, delta in idx_deltas.items():
                    if 0 <= idx < len(self.substations):
                        s = self.substations[idx]
                        exogenous_demand_change[s] = (
                            exogenous_demand_change.get(s, 0.0) + delta
                        )
        else:
            self.state.weather_temp_c += self._rng.uniform(-0.15, 0.15)

        new_loads: Dict[str, float] = {}
        sheddings: Dict[str, float] = {}
        for s in self.substations:
            natural_drift = self._rng.uniform(-0.5, 0.5)
            base = self.state.loads[s] + exogenous_demand_change.get(s, natural_drift)
            tdiff = abs(self.state.weather_temp_c - 22.0)
            temp_load = max(0.0, (tdiff - 1.0) * 0.25)
            dr_active = self.state.active_dr.get(s, 0.0)
            target = base + temp_load - dr_active
            trigger = self.state.triggers[s]
            if target > trigger:
                shed = target - trigger
                sheddings[s] = shed
                actual = trigger
            else:
                sheddings[s] = 0.0
                actual = target
            new_loads[s] = max(20.0, actual)

        # Decay active DR
        for s in list(self.state.active_dr.keys()):
            self.state.active_dr[s] = max(0.0, self.state.active_dr[s] - 0.3)
            if self.state.active_dr[s] <= 0.01:
                del self.state.active_dr[s]

        # Spillover
        spillover = {s: 0.0 for s in self.substations}
        n = len(self.substations)
        for i, s in enumerate(self.substations):
            shed = sheddings.get(s, 0.0)
            if shed > 0:
                left = self.substations[(i - 1) % n]
                right = self.substations[(i + 1) % n]
                spillover[left] += shed * self.spillover_fraction
                spillover[right] += shed * self.spillover_fraction

        secondary_shed = 0.0
        for s in self.substations:
            new_loads[s] += spillover[s]
            if new_loads[s] > self.state.triggers[s]:
                secondary_shed += new_loads[s] - self.state.triggers[s]
                new_loads[s] = self.state.triggers[s]

        new_voltages = {}
        for s in self.substations:
            utilisation = new_loads[s] / max(1.0, self.state.triggers[s])
            new_voltages[s] = round(1.03 - 0.06 * utilisation + self._rng.uniform(-0.004, 0.004), 4)

        total_shed = sum(sheddings.values()) + secondary_shed
        prev_f = sum(self.state.frequencies.values()) / len(self.state.frequencies)
        new_f = prev_f - 0.012 * total_shed + (60.0 - prev_f) * 0.35 + self._rng.uniform(-0.008, 0.008)

        if abs(60.0 - new_f) > 0.5:
            self.state.cascade_events += 1

        self.state.frequencies = {s: round(new_f + self._rng.uniform(-0.004, 0.004), 4)
                                  for s in self.substations}
        self.state.loads = new_loads
        self.state.voltages = new_voltages
        self.state.spillovers = spillover
        self.state.history.append({
            "tick": self.state.tick,
            "loads": dict(new_loads),
            "frequency": round(new_f, 4),
            "weather_temp_c": self.state.weather_temp_c,
            "total_shed_mw": round(total_shed, 2),
            "scenario": scenario,
        })

    # ---------- snapshot / restore ----------
    def snapshot(self):
        """Returns (state, rng_state) — RNG included so candidate forward-sims see the same future."""
        return (copy.deepcopy(self.state), self._rng.getstate())

    def restore(self, snap) -> None:
        if isinstance(snap, tuple):
            state, rng_state = snap
            self.state = copy.deepcopy(state)
            self._rng.setstate(rng_state)
        else:
            self.state = copy.deepcopy(snap)
