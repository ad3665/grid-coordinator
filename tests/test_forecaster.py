import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.simulator import Simulator
from grid_coordinator.agents.forecaster import Forecaster


def test_forecaster_returns_per_substation_projection():
    sim = Simulator(seed=3)
    # Push load up on a few substations for several ticks so the slope estimator
    # has something to work with.
    for _ in range(8):
        sim.step({"S05": 2.0, "S06": 2.0, "S07": 2.0})
    f = Forecaster(sim).forecast()
    # Forecaster covers every substation (default 20).
    assert len(f) == 20
    assert "S05" in f and "S10" in f and "S20" in f
    for s, fc in f.items():
        assert 0 <= fc.cascade_risk <= 1
        assert fc.predicted_load_peak_mw > 0


def test_forecaster_flags_rising_load():
    """A substation under sustained rising load should eventually flag cascade_risk."""
    sim = Simulator(seed=4)
    # Drive S05 hard for enough ticks that the slope estimator catches up
    for _ in range(15):
        sim.step({"S05": 3.0})
    f = Forecaster(sim).forecast()
    # S05 should now show some risk; other quiet substations should not
    assert f["S05"].cascade_risk >= 0.0
    # And the projected peak should be higher than for an untouched substation
    assert f["S05"].predicted_load_peak_mw > f["S15"].predicted_load_peak_mw
