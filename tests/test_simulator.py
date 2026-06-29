import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.simulator import Simulator


def test_simulator_steps_and_set_trigger():
    sim = Simulator(seed=1)
    pre = sim.get_telemetry()
    assert set(pre.keys()) == {"A", "B", "C"}
    sim.set_trigger("A", 80)
    sim.step()
    post = sim.get_telemetry()
    assert post["A"].active_trigger_mw == 80


def test_snapshot_restore_isolates_changes():
    sim = Simulator(seed=2)
    snap = sim.snapshot()
    sim.set_trigger("B", 50)
    sim.step()
    assert sim.state.triggers["B"] == 50
    sim.restore(snap)
    assert sim.state.triggers["B"] != 50
