"""Per-substation telemetry simulator + control API.

The simulator generates synthetic telemetry for N coupled substations and exposes
GetTelemetry / GetActiveConfig / GetHistory / SetTrigger / RequestCapture.

Coupling: ring topology. When a substation sheds, a fraction of the shed
load redistributes to its two ring neighbours. With high enough utilisation
across the ring, redistribution can self-amplify into a cascade.

Scenarios: a `scenario_step()` API lets you drive load with a known stress
curve (heat wave ramp, demand spike, cold snap) so we can demonstrate the
Forecaster's value.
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
    cascade_events: int = 0          # count of frequency excursions outside [59.5, 60.5]
    history: List[Dict] = field(default_factory=list)


DEFAULT_SUBSTATIONS = [f"S{i+1:02d}" for i in range(20)]


# ===================== Scenarios =====================
# A scenario is a function (tick, n_substations) -> per-substation MW delta.
# These are pre-baked stress patterns.

def scenario_calm(tick: int, n: int) -> Dict[int, float]:
    """Quiet baseline: small random drift only."""
    return {}


def scenario_heat_wave(tick: int, n: int) -> Dict[int, float]:
    """Temperature rises every tick from tick 5 onward, peaks at +12C around tick 60.
    Drives cooling load across ALL substations. Tests preventative coordination."""
    # Note: the simulator adds temp_load = 0.5 MW per degree above 22 automatically.
    # This scenario just nudges the weather; load growth is global.
    return {}  # All work via _scenario_weather_offset below


def scenario_demand_spike_one(tick: int, n: int) -> Dict[int, float]:
    """A single substation (S06) gets a steep +8 MW/tick demand spike from tick 8 to tick 16.
    Without intervention, S06 sheds heavily and spillover cascades to S05 + S07."""
    if 8 <= tick <= 16:
        return {5: 8.0}
    return {}


def scenario_cold_snap(tick: int, n: int) -> Dict[int, float]:
    """Heating load rises on a 'residential cluster' (substations 0..6) starting tick 10."""
    if 10 <= tick <= 30:
        return {i: 1.2 for i in range(0, 6)}
    return {}


def _scenario_weather_offset(name: str, tick: int) -> float:
    """Per-tick weather temperature change driven by the scenario."""
    if name == "heat_wave":
        # Ramp from 25C at tick 0 to 38C around tick 60, then plateau
        target = 22.0 + min(10.0, 0.12 * max(0, tick - 5))
        return target
    if name == "cold_snap":
        target = 22.0 - min(12.0, 0.15 * max(0, tick - 5))
        return target
    return None  # natural drift


def scenario_cluster_rise(tick: int, n: int) -> Dict[int, float]:
    """Slow load rise on 4 adjacent substations (S10..S13) starting tick 5.
    Each adds +1.5 MW/tick. By tick 25 they're at their trigger.
    The Forecaster has plenty of time to see this coming."""
    if 5 <= tick <= 30:
        return {9: 1.5, 10: 1.5, 11: 1.5, 12: 1.5}
    return {}


SCENARIOS = {
    "calm": scenario_calm,
    "heat_wave": scenario_heat_wave,
    "demand_spike_one": scenario_demand_spike_one,
    "cold_snap": scenario_cold_snap,
    "cluster_rise": scenario_cluster_rise,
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
        # Initial triggers vary slightly per substation so behaviour is non-trivial
        triggers = {s: 100.0 + (i % 4) for i, s in enumerate(self.substations)}
        # Initial loads spread from 60 to 80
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

    def get_telemetry(self) -> Dict[str, SubstationTelemetry]:
        return {
            s: SubstationTelemetry(
                name=s,
                timestamp=time.time(),
                load_mw=self.state.loads[s],
                voltage_pu=self.state.voltages[s],
                frequency_hz=self.state.frequencies[s],
                neighbour_spillover=self.state.spillovers[s],
                weather_temp_c=self.state.weather_temp_c,
                active_trigger_mw=self.state.triggers[s],
            ) for s in self.substations
        }

    def get_active_config(self) -> Dict[str, float]:
        return dict(self.state.triggers)

    def get_history(self, last_n: int = 60) -> List[Dict]:
        return self.state.history[-last_n:]

    def request_capture(self) -> Dict:
        return {
            "tick": self.state.tick,
            "triggers": dict(self.state.triggers),
            "loads": dict(self.state.loads),
            "frequencies": dict(self.state.frequencies),
        }

    # ---------- world-step ----------
    def step(self,
             exogenous_demand_change: Optional[Dict[str, float]] = None,
             scenario: Optional[str] = None) -> None:
        """Advance the simulator by one tick.

        scenario: optional name from SCENARIOS, drives additional stress.
        """
        self.state.tick += 1
        exogenous_demand_change = dict(exogenous_demand_change or {})

        # Scenario-driven weather override
        if scenario:
            wt = _scenario_weather_offset(scenario, self.state.tick)
            if wt is not None:
                self.state.weather_temp_c = wt
            else:
                self.state.weather_temp_c += self._rng.uniform(-0.15, 0.15)
            # Scenario-driven per-substation load delta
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

        # Update load and apply trigger-based shedding
        new_loads: Dict[str, float] = {}
        sheddings: Dict[str, float] = {}
        for s in self.substations:
            natural_drift = self._rng.uniform(-0.5, 0.5)
            base = self.state.loads[s] + exogenous_demand_change.get(s, natural_drift)
            # Temperature load: above 22C -> cooling, below 22C -> heating; both add load
            tdiff = abs(self.state.weather_temp_c - 22.0)
            temp_load = max(0.0, (tdiff - 1.0) * 0.25)  # threshold 1C before adding
            target = base + temp_load
            trigger = self.state.triggers[s]
            if target > trigger:
                shed = target - trigger
                sheddings[s] = shed
                actual = trigger
            else:
                sheddings[s] = 0.0
                actual = target
            new_loads[s] = max(20.0, actual)

        # Spillover: ring topology. Each sheddings spreads to immediate neighbours.
        spillover = {s: 0.0 for s in self.substations}
        n = len(self.substations)
        for i, s in enumerate(self.substations):
            shed = sheddings.get(s, 0.0)
            if shed > 0:
                left = self.substations[(i - 1) % n]
                right = self.substations[(i + 1) % n]
                spillover[left] += shed * self.spillover_fraction
                spillover[right] += shed * self.spillover_fraction

        # Apply spillover (capped at trigger; excess becomes secondary shed)
        secondary_shed = 0.0
        for s in self.substations:
            new_loads[s] += spillover[s]
            if new_loads[s] > self.state.triggers[s]:
                secondary_shed += new_loads[s] - self.state.triggers[s]
                new_loads[s] = self.state.triggers[s]

        # Voltage
        new_voltages = {}
        for s in self.substations:
            utilisation = new_loads[s] / max(1.0, self.state.triggers[s])
            new_voltages[s] = round(1.03 - 0.06 * utilisation + self._rng.uniform(-0.004, 0.004), 4)

        # System-wide frequency: drops with total instantaneous shed, decays toward 60
        total_shed = sum(sheddings.values()) + secondary_shed
        prev_f = sum(self.state.frequencies.values()) / len(self.substations)
        # 0.012 Hz per MW shed (stronger so cascades are visible)
        new_f = prev_f - 0.012 * total_shed + (60.0 - prev_f) * 0.35 + self._rng.uniform(-0.008, 0.008)

        # Cascade event count: when frequency leaves the operating band
        if new_f < 59.5 or new_f > 60.5:
            self.state.cascade_events += 1

        self.state.loads = new_loads
        self.state.voltages = new_voltages
        self.state.frequencies = {s: round(new_f + self._rng.uniform(-0.004, 0.004), 4)
                                  for s in self.substations}
        self.state.spillovers = {s: round(v, 3) for s, v in spillover.items()}

        self.state.history.append({
            "tick": self.state.tick,
            "loads": dict(self.state.loads),
            "triggers": dict(self.state.triggers),
            "frequency": new_f,
            "shed_mw": dict(sheddings),
            "spillover": dict(spillover),
            "total_shed_mw": total_shed,
            "weather_temp_c": self.state.weather_temp_c,
            "scenario": scenario,
        })

    # ---------- snapshot / restore ----------
    def snapshot(self):
        """Returns a (state, rng_state) tuple. Includes RNG so candidate
        forward-simulations see the same future as the real timeline."""
        return (copy.deepcopy(self.state), self._rng.getstate())

    def restore(self, snap) -> None:
        # Backwards compat: old snapshots were just SimulatorState
        if isinstance(snap, tuple):
            state, rng_state = snap
            self.state = copy.deepcopy(state)
            self._rng.setstate(rng_state)
        else:
            self.state = copy.deepcopy(snap)
