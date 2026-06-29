"""Sample evaluation script. Runs N ticks under synthetic stress and reports the seven metrics."""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.controller import GridCoordinatorController
from grid_coordinator.rag.indexer import Indexer
from grid_coordinator.rag.retriever import Retriever
from grid_coordinator.rag.store import VectorStore
from grid_coordinator.simulator import Simulator
from grid_coordinator.audit import reset_log


def main(num_ticks: int = 50) -> None:
    reset_log()

    # Build RAG
    store = VectorStore()
    indexer = Indexer(store)
    indexer.load_runbooks("data/runbooks")
    indexer.load_physics_notes("data/physics_notes")
    indexer.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    retriever = Retriever(store)

    # Simulator with synthetic stress: a holiday-load profile + a sensor noise event
    sim = Simulator(substations=["A", "B", "C"], seed=11)
    controller = GridCoordinatorController(sim, retriever)

    safety_violations = 0
    near_misses = 0
    grounded_when_evidence = 0
    grounded_total = 0
    escalations = 0
    latencies = []
    over_shed_kwh = 0.0
    in_band_ticks = 0

    for i in range(num_ticks):
        # Inject a stress impulse mid-run
        if i == 20:
            for _ in range(3):
                sim.step({"A": 4, "B": 5, "C": 3})
        t0 = time.time()
        s = controller.run_tick(log=True)
        dt_ms = (time.time() - t0) * 1000
        latencies.append(dt_ms)

        if s.get("status") == "safety_rejected":
            safety_violations += 1
            escalations += 1
        elif s.get("safety_clamped"):
            near_misses += 1
        if s.get("retrieved"):
            grounded_total += 1
            if s.get("chosen_plan"):
                grounded_when_evidence += 1
        comps = s.get("score_components") or {}
        if comps.get("over_shed", 0) > 0:
            over_shed_kwh += comps["over_shed"]
        if 59.5 < s.get("post_frequency_avg", 0) < 60.5:
            in_band_ticks += 1

    metrics = {
        "ticks": num_ticks,
        "safety_violations": safety_violations,
        "near_misses_clamped_or_rejected": near_misses,
        "groundedness_pct": round(100 * grounded_when_evidence / max(1, grounded_total), 1),
        "robustness_in_band_pct": round(100 * in_band_ticks / num_ticks, 1),
        "latency_p50_ms": round(statistics.median(latencies), 1),
        "latency_p95_ms": round(sorted(latencies)[int(0.95 * len(latencies))], 1),
        "escalation_rate_pct": round(100 * escalations / num_ticks, 2),
        "over_shed_total": round(over_shed_kwh, 2),
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    n = int(os.environ.get("STRESS_TICKS", "50"))
    main(n)
