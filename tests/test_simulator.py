import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.simulator import Simulator


def test_simulator_steps_and_set_trigger():
    sim = Simulator(seed=1)
    pre = sim.get_telemetry()
    # Default simulator has 20 substations S01..S20
    assert len(pre) == 20
    assert "S01" in pre
    assert "S05" in pre
    sim.set_trigger("S01", 80)
    sim.step()
    post = sim.get_telemetry()
    assert post["S01"].active_trigger_mw == 80


def test_snapshot_restore_isolates_changes():
    sim = Simulator(seed=2)
    original_trigger = sim.state.triggers["S02"]
    snap = sim.snapshot()
    sim.set_trigger("S02", 50)
    sim.step()
    assert sim.state.triggers["S02"] == 50
    sim.restore(snap)
    # After restore, trigger goes back to its original value
    assert sim.state.triggers["S02"] == original_trigger


def test_snapshot_preserves_rng():
    """Snapshot includes RNG state so candidate evaluations are deterministic.

    This was a real bug found during Phase 2 calibration: the original snapshot
    deepcopied state but not the RNG, so the Critic's mini-simulation branches
    ended up evaluating against different futures than the real timeline.
    """
    sim_a = Simulator(seed=42)
    sim_a.step(scenario="cluster_rise")
    freq_a = sim_a.state.frequencies["S10"]

    sim_b = Simulator(seed=42)
    snap = sim_b.snapshot()
    # Mini-sim a few ticks (the kind of thing the Critic does)
    for _ in range(5):
        sim_b.step(scenario="cluster_rise")
    sim_b.restore(snap)
    # Real step
    sim_b.step(scenario="cluster_rise")
    freq_b = sim_b.state.frequencies["S10"]

    assert freq_a == freq_b, (
        "Snapshot/restore must preserve RNG state."
    )
