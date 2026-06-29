import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.simulator import Simulator
from grid_coordinator.agents.forecaster import Forecaster


def test_forecaster_returns_per_substation_projection():
    sim = Simulator(seed=3)
    for _ in range(5):
        sim.step({"A": 2.0, "B": 2.0, "C": 2.0})
    f = Forecaster(sim).forecast()
    assert set(f.keys()) == {"A", "B", "C"}
    for s, fc in f.items():
        assert 0 <= fc.cascade_risk <= 1
        assert fc.predicted_load_peak_mw > 0
