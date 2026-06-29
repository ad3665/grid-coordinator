"""One-tick demo. Prints what the agent sees, retrieves, plans, scores, and acts."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.controller import GridCoordinatorController
from grid_coordinator.rag.indexer import Indexer
from grid_coordinator.rag.retriever import Retriever
from grid_coordinator.rag.store import VectorStore
from grid_coordinator.simulator import Simulator
from grid_coordinator.audit import reset_log


def main() -> None:
    reset_log()

    # Build the RAG store
    store = VectorStore()
    indexer = Indexer(store)
    indexer.load_runbooks("data/runbooks")
    indexer.load_physics_notes("data/physics_notes")
    indexer.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    retriever = Retriever(store)

    # Simulator + controller
    sim = Simulator(substations=["A", "B", "C"], seed=42)

    # Pre-warm: push loads up so there's something to plan around
    for _ in range(5):
        sim.step({"A": 3.0, "B": 4.5, "C": 2.0})

    controller = GridCoordinatorController(sim, retriever)

    print("=" * 70)
    print("TICK", sim.state.tick + 1)
    print("=" * 70)
    print("Pre-tick telemetry:")
    for s, t in sim.get_telemetry().items():
        print(f"  {s}: load={t.load_mw:.1f} trigger={t.active_trigger_mw:.1f} "
              f"freq={t.frequency_hz:.3f} voltage={t.voltage_pu:.3f}")
    print()

    summary = controller.run_tick()

    print("--- Decision summary ---")
    print(json.dumps(summary, indent=2, default=str))
    print()
    print("Post-tick telemetry:")
    for s, t in sim.get_telemetry().items():
        print(f"  {s}: load={t.load_mw:.1f} trigger={t.active_trigger_mw:.1f} "
              f"freq={t.frequency_hz:.3f}")


if __name__ == "__main__":
    main()
