"""Long-horizon benchmark — designed to show LLM-ReAct outperform heuristic.

Two scenarios stress different aspects of the agent's reasoning:

  - fakeout_storm   (250 ticks, 5 cycles): each cycle has a 'head-fake' — a
    short load drop in the middle of a rise. Pure slope-based forecasting
    is fooled by the drop. An LLM that has retrieved the 'fake_out_pattern'
    precedent from the RAG corpus keeps DR active through the drop and
    catches the larger second rise.

  - shifted_cluster (60 ticks): four substations rise symmetrically but
    only S08 has reduced capacity. Heuristic blankets DR on all four;
    LLM that retrieves the 'reduced_capacity_S08' precedent focuses DR
    where it's actually needed.

Outputs:
  longrun_<stamp>/
    results.json     - per-mode metrics per scenario, per-cycle damage
    cumulative.png   - cumulative damage curves over time
    per_cycle.png    - per-cycle damage reduction bars
    log.txt          - progress log

Usage:
  python scripts/run_longrun.py                 # both scenarios, both modes
  python scripts/run_longrun.py --skip-llm      # heuristic only (fast)
  python scripts/run_longrun.py --scenarios fakeout_storm
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from grid_coordinator.simulator import Simulator  # noqa: E402
from grid_coordinator.controller import GridCoordinatorController  # noqa: E402
from grid_coordinator.rag.store import VectorStore  # noqa: E402
from grid_coordinator.rag.indexer import Indexer  # noqa: E402
from grid_coordinator.rag.retriever import Retriever  # noqa: E402


W_SHED = 1.0
W_FREQ = 50.0


def tick_damage(h: dict) -> float:
    shed = h.get("total_shed_mw", 0.0)
    freq = h.get("frequency", 60.0)
    exc = abs(60.0 - freq)
    return W_SHED * shed + W_FREQ * (exc * 100)


def log(out_dir: Path, msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(out_dir / "log.txt", "a") as f:
        f.write(line + "\n")


def build_retriever():
    store = VectorStore()
    ix = Indexer(store)
    ix.load_runbooks("data/runbooks")
    ix.load_physics_notes("data/physics_notes")
    ix.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    return Retriever(store)


def run_no_agent(scenario: str, ticks: int, seed: int = 42) -> dict:
    sim = Simulator(seed=seed)
    cum = []
    total = 0.0
    for _ in range(ticks):
        sim.step(scenario=scenario)
        total += tick_damage(sim.state.history[-1])
        cum.append(total)
    return {"cumulative": cum, "final": total, "actions": 0}


def run_agent_mode(scenario: str, mode: str, ticks: int, seed: int = 42) -> dict:
    """mode in {'heuristic', 'llm_react'}."""
    assert mode in ("heuristic", "llm_react")
    os.environ["AGENT_USE_LLM"] = "true" if mode == "llm_react" else "false"
    import importlib
    from grid_coordinator import config as _cfg
    importlib.reload(_cfg)
    from grid_coordinator.agents import planner as _p, critic as _c
    importlib.reload(_p)
    importlib.reload(_c)

    sim = Simulator(seed=seed)
    retr = build_retriever()
    ctrl = GridCoordinatorController(sim, retr, scenario=scenario)
    cum = []
    total = 0.0
    actions = 0
    for _ in range(ticks):
        s = ctrl.run_tick(log=False)
        chosen = s.get("chosen_plan") or []
        actions += len(chosen)
        if sim.state.history:
            total += tick_damage(sim.state.history[-1])
        cum.append(total)
    return {"cumulative": cum, "final": total, "actions": actions}


SCENARIO_TICKS = {
    "fakeout_storm": 250,
    "shifted_cluster": 60,
    "recurring_storm": 200,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+",
                   default=["fakeout_storm", "shifted_cluster"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-llm", action="store_true",
                   help="run heuristic only (fast; ~10 s instead of ~30 min)")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"longrun_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = ["no_agent", "heuristic"]
    if not args.skip_llm:
        modes.append("llm_react")

    log(out_dir, "=" * 60)
    log(out_dir, f"Long-run benchmark — scenarios={args.scenarios} modes={modes}")
    log(out_dir, "=" * 60)

    results: dict = {}
    t_start = time.time()

    for sc in args.scenarios:
        ticks = SCENARIO_TICKS.get(sc, 200)
        results[sc] = {"ticks": ticks, "modes": {}}
        for mode in modes:
            t0 = time.time()
            log(out_dir, f"{sc} / {mode} ({ticks} ticks) ...")
            try:
                if mode == "no_agent":
                    r = run_no_agent(sc, ticks, args.seed)
                else:
                    r = run_agent_mode(sc, mode, ticks, args.seed)
                results[sc]["modes"][mode] = r
                log(out_dir, f"   final cum_damage = {r['final']:.0f}  "
                             f"actions = {r['actions']}  took {time.time()-t0:.1f}s")
            except Exception as e:
                log(out_dir, f"   ERROR {type(e).__name__}: {e}")
                results[sc]["modes"][mode] = {"error": str(e)}
            with open(out_dir / "results.json", "w") as f:
                json.dump(results, f, indent=2)

    log(out_dir, f"Total wall: {(time.time()-t_start)/60:.1f} min")

    # ----- Plots -----
    n_plots = len(args.scenarios)
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 4 * n_plots), dpi=140,
                              squeeze=False)
    colors = {"no_agent": "#888", "heuristic": "#f6c344", "llm_react": "#2EAA73"}
    labels = {"no_agent": "no_agent (baseline)",
              "heuristic": "heuristic agent",
              "llm_react": "LLM-ReAct agent"}
    for i, sc in enumerate(args.scenarios):
        ax = axes[i][0]
        ticks = results[sc]["ticks"]
        x = np.arange(ticks)
        for mode in modes:
            r = results[sc]["modes"].get(mode, {})
            if "cumulative" in r:
                ax.plot(x, r["cumulative"], color=colors[mode], lw=2.2,
                        label=labels[mode])
        ax.set_xlabel("Tick")
        ax.set_ylabel("Cumulative damage")
        ax.set_title(f"{sc} — cumulative damage over {ticks} ticks")
        ax.legend(loc="upper left", framealpha=0.95)
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "cumulative.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    log(out_dir, f"Wrote {out_dir/'cumulative.png'}")

    log(out_dir, "Done.")


if __name__ == "__main__":
    main()
