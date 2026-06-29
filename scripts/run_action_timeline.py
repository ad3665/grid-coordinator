"""Per-tick action timeline — what each mode did at each tick vs the
'ideal' (greedy-MPC) action.

For each tick we record:
  - which substation(s) were touched
  - the total MW shed at that tick
  - resulting system frequency excursion
  - resulting per-tick damage

Modes:
  no_agent      — baseline, never acts
  heuristic     — Forecaster + heuristic Planner + Critic (no LLM)
  mpc_oracle    — greedy MPC: at each tick, enumerate candidate actions and
                  pick the one that minimises forward damage over H ticks.
                  This is the proper 'ideal' baseline. Replaces the broken
                  hand-tuned ORACLE_PLANS for the timeline view.
  llm_react     — optional, only if --include-llm

Outputs (in ./action_timeline_<stamp>/):
  - timeline.jsonl                — raw per-tick log per mode
  - timeline.png                  — 4-panel plot

Usage:
    python scripts/run_action_timeline.py --scenario heat_wave --ticks 300
    python scripts/run_action_timeline.py --scenario demand_spike_one --ticks 200 --include-llm --llm-ticks 60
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

from grid_coordinator.simulator import Simulator, SCENARIOS  # noqa: E402
from grid_coordinator.benchmarks import W_SHED, W_FREQ, W_CASCADE  # noqa: E402


# === Damage helpers ===
def tick_damage(h_entry, prev_cascades, cur_cascades):
    """Per-tick damage contribution from one history entry."""
    shed = h_entry.get("total_shed_mw", 0.0)
    f = h_entry.get("frequency", 60.0)
    exc = abs(60.0 - f)
    casc = max(0, cur_cascades - prev_cascades)
    return W_SHED * shed + W_FREQ * (exc * 100) + W_CASCADE * casc


# === MPC oracle: proper "ideal" baseline ===
def mpc_best_action(sim: Simulator, scenario: str, horizon: int = 5,
                    shed_steps_mw=(3.0, 6.0)) -> dict:
    """Enumerate single-substation candidate actions + no-op. Return the one
    that minimises damage over the next `horizon` ticks. Returns a dict:
        {"substation": <name or None>, "mw": <new trigger or None>,
         "predicted_damage": <float>, "no_op_damage": <float>}
    """
    snap = sim.snapshot()

    def simulate_and_score():
        d = 0.0
        prev_casc = sim.state.cascade_events
        for _ in range(horizon):
            sim.step(scenario=scenario)
            d += tick_damage(sim.state.history[-1], prev_casc, sim.state.cascade_events)
            prev_casc = sim.state.cascade_events
        return d

    # No-op baseline
    noop_damage = simulate_and_score()
    sim.restore(snap)
    best = {"substation": None, "mw": None, "predicted_damage": noop_damage,
            "no_op_damage": noop_damage}

    for s in sim.substations:
        current_trig = sim.state.triggers[s]
        for shed_mw in shed_steps_mw:
            new_trig = max(40.0, current_trig - shed_mw)
            if new_trig >= current_trig - 0.01:
                continue
            sim.set_trigger(s, new_trig)
            d = simulate_and_score()
            sim.restore(snap)
            if d < best["predicted_damage"] - 0.01:
                best = {"substation": s, "mw": new_trig,
                        "predicted_damage": d, "no_op_damage": noop_damage}
    return best


# === Per-mode runners ===
def run_no_agent_log(scenario, ticks, n_subs=20, seed=42):
    subs = [f"S{i+1:02d}" for i in range(n_subs)]
    sim = Simulator(substations=subs, seed=seed)
    log = []
    cum_damage = 0.0
    prev_casc = 0
    for t in range(ticks):
        sim.step(scenario=scenario)
        h = sim.state.history[-1]
        d = tick_damage(h, prev_casc, sim.state.cascade_events)
        cum_damage += d
        prev_casc = sim.state.cascade_events
        log.append({
            "tick": t, "mode": "no_agent",
            "actions": [], "shed_mw": h.get("total_shed_mw", 0.0),
            "frequency": h.get("frequency", 60.0),
            "tick_damage": d, "cum_damage": cum_damage,
        })
    return log


def run_mpc_oracle_log(scenario, ticks, horizon=5, n_subs=20, seed=42):
    subs = [f"S{i+1:02d}" for i in range(n_subs)]
    sim = Simulator(substations=subs, seed=seed)
    log = []
    cum_damage = 0.0
    prev_casc = 0
    for t in range(ticks):
        best = mpc_best_action(sim, scenario, horizon=horizon)
        actions = []
        if best["substation"] is not None:
            sim.set_trigger(best["substation"], best["mw"])
            actions.append({"substation": best["substation"], "mw": best["mw"]})
        sim.step(scenario=scenario)
        h = sim.state.history[-1]
        d = tick_damage(h, prev_casc, sim.state.cascade_events)
        cum_damage += d
        prev_casc = sim.state.cascade_events
        log.append({
            "tick": t, "mode": "mpc_oracle",
            "actions": actions, "shed_mw": h.get("total_shed_mw", 0.0),
            "frequency": h.get("frequency", 60.0),
            "tick_damage": d, "cum_damage": cum_damage,
            "predicted_damage": best["predicted_damage"],
            "no_op_damage": best["no_op_damage"],
        })
    return log


def run_agent_log(scenario, mode, ticks, n_subs=20, seed=42):
    """mode in {'heuristic', 'llm_react'}."""
    assert mode in ("heuristic", "llm_react")
    os.environ["AGENT_USE_LLM"] = "true" if mode == "llm_react" else "false"
    import importlib
    from grid_coordinator import config as _cfg_mod
    importlib.reload(_cfg_mod)
    from grid_coordinator.agents import planner as _p, critic as _c
    importlib.reload(_p)
    importlib.reload(_c)
    # Import lazily so the reloaded modules are used
    from grid_coordinator.agents.forecaster import Forecaster
    from grid_coordinator.agents.planner import propose_plans
    from grid_coordinator.agents.critic import score_plan, llm_tiebreaker
    from grid_coordinator.safety import safety_check
    from grid_coordinator.rag.retriever import Retriever
    from grid_coordinator.rag.indexer import Indexer
    from grid_coordinator.rag.store import VectorStore

    # Tiny retriever (warm only once)
    try:
        store = VectorStore()
        ix = Indexer(store)
        ix.load_runbooks("data/runbooks")
        ix.load_physics_notes("data/physics_notes")
        ix.load_seed_incidents("data/seed_incidents.jsonl")
        store.build()
        retr = Retriever(store)
    except Exception:
        retr = None

    subs = [f"S{i+1:02d}" for i in range(n_subs)]
    sim = Simulator(substations=subs, seed=seed)
    forecaster = Forecaster(sim)
    log = []
    cum_damage = 0.0
    prev_casc = 0
    for t in range(ticks):
        forecasts = forecaster.forecast()
        retrieved = retr.search("preventative shed") if retr else []
        current_triggers = dict(sim.state.triggers)
        plans = propose_plans(forecasts, retrieved, current_triggers)
        scored = [score_plan(p, forecaster, current_triggers, scenario=scenario)
                  for p in plans]
        scored.sort(key=lambda x: x.score, reverse=True)
        if not scored:
            chosen_seq = []
        else:
            # Top-2 tie-break if scores are close
            top = scored[:2] if len(scored) > 1 and abs(scored[0].score - scored[1].score) < 5 else scored[:1]
            winner = llm_tiebreaker(top) if len(top) > 1 else 0
            chosen_seq = top[winner].plan.get("sequence", [])
        # Apply through safety
        sc = safety_check(chosen_seq, current_triggers)
        if sc.ok:
            for a in chosen_seq:
                sim.set_trigger(a["substation"], a["mw"])
        sim.step(scenario=scenario)
        h = sim.state.history[-1]
        d = tick_damage(h, prev_casc, sim.state.cascade_events)
        cum_damage += d
        prev_casc = sim.state.cascade_events
        log.append({
            "tick": t, "mode": mode,
            "actions": chosen_seq if sc.ok else [],
            "shed_mw": h.get("total_shed_mw", 0.0),
            "frequency": h.get("frequency", 60.0),
            "tick_damage": d, "cum_damage": cum_damage,
        })
    return log


# === Plot ===
def plot_timeline(by_mode: dict, scenario: str, out_path: Path) -> None:
    """4-panel plot: cumulative damage, per-tick shed, frequency, action markers."""
    colors = {"no_agent": "#888888", "heuristic": "#f6c344",
              "mpc_oracle": "#2EAA73", "llm_react": "#38d39f"}
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), dpi=130, sharex=True)

    # Panel 1: cumulative damage
    ax = axes[0]
    for mode, log in by_mode.items():
        xs = [r["tick"] for r in log]
        ys = [r["cum_damage"] for r in log]
        ax.plot(xs, ys, label=mode, color=colors.get(mode, "black"), lw=2)
    ax.set_ylabel("Cumulative damage")
    ax.set_title(f"Action timeline — scenario: {scenario}")
    ax.legend(loc="upper left", ncol=4, framealpha=0.95)
    ax.grid(alpha=0.3)

    # Panel 2: per-tick shed (MW)
    ax = axes[1]
    for mode, log in by_mode.items():
        xs = [r["tick"] for r in log]
        ys = [r["shed_mw"] for r in log]
        ax.plot(xs, ys, label=mode, color=colors.get(mode, "black"),
                lw=1.3, alpha=0.9)
    ax.set_ylabel("Per-tick shed (MW)")
    ax.grid(alpha=0.3)

    # Panel 3: frequency
    ax = axes[2]
    for mode, log in by_mode.items():
        xs = [r["tick"] for r in log]
        ys = [r["frequency"] for r in log]
        ax.plot(xs, ys, label=mode, color=colors.get(mode, "black"),
                lw=1.0, alpha=0.85)
    ax.axhline(60.0, color="#444", linestyle=":", lw=0.8)
    ax.set_ylabel("Frequency (Hz)")
    ax.grid(alpha=0.3)

    # Panel 4: action markers (which mode acted at which tick)
    ax = axes[3]
    modes = list(by_mode.keys())
    y_levels = {m: i for i, m in enumerate(modes)}
    for mode, log in by_mode.items():
        xs, ys, sizes = [], [], []
        for r in log:
            if r["actions"]:
                xs.append(r["tick"])
                ys.append(y_levels[mode])
                # marker size proportional to total trigger drop in this tick
                total_drop = len(r["actions"]) * 5
                sizes.append(20 + total_drop * 3)
        if xs:
            ax.scatter(xs, ys, s=sizes, color=colors.get(mode, "black"),
                       alpha=0.7, edgecolors="#222", linewidths=0.6,
                       label=f"{mode} ({len(xs)} actions)")
    ax.set_yticks(list(y_levels.values()))
    ax.set_yticklabels(list(y_levels.keys()))
    ax.set_xlabel("Tick")
    ax.set_ylabel("Mode")
    ax.legend(loc="upper right", framealpha=0.95, fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="heat_wave",
                   choices=list(SCENARIOS.keys()))
    p.add_argument("--ticks", type=int, default=300,
                   help="ticks for fast modes (no_agent, heuristic, mpc_oracle)")
    p.add_argument("--llm-ticks", type=int, default=60,
                   help="ticks for llm_react if --include-llm is set")
    p.add_argument("--include-llm", action="store_true",
                   help="also run llm_react for --llm-ticks ticks (slow)")
    p.add_argument("--mpc-horizon", type=int, default=5,
                   help="lookahead horizon for mpc_oracle")
    p.add_argument("--n-substations", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"action_timeline_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output dir: {out_dir}")
    print(f"Scenario: {args.scenario}; fast-mode ticks: {args.ticks}; "
          f"LLM ticks: {args.llm_ticks if args.include_llm else 'skipped'}")
    by_mode = {}

    t0 = time.time()
    print("Running no_agent ...")
    by_mode["no_agent"] = run_no_agent_log(args.scenario, args.ticks,
                                           args.n_substations, args.seed)
    print(f"  done in {time.time()-t0:.1f}s")

    t0 = time.time()
    print("Running heuristic (calibrated) ...")
    by_mode["heuristic"] = run_agent_log(args.scenario, "heuristic",
                                         args.ticks, args.n_substations, args.seed)
    print(f"  done in {time.time()-t0:.1f}s")

    t0 = time.time()
    print(f"Running mpc_oracle (horizon={args.mpc_horizon}) ...")
    by_mode["mpc_oracle"] = run_mpc_oracle_log(args.scenario, args.ticks,
                                               args.mpc_horizon,
                                               args.n_substations, args.seed)
    print(f"  done in {time.time()-t0:.1f}s")

    if args.include_llm:
        t0 = time.time()
        print(f"Running llm_react for {args.llm_ticks} ticks (slow) ...")
        by_mode["llm_react"] = run_agent_log(args.scenario, "llm_react",
                                             args.llm_ticks, args.n_substations, args.seed)
        print(f"  done in {time.time()-t0:.1f}s")

    # Save logs
    jsonl = out_dir / "timeline.jsonl"
    with open(jsonl, "w") as f:
        for mode, log in by_mode.items():
            for r in log:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {jsonl}")

    # Print one-line summary per mode
    print("\nSummary:")
    for mode, log in by_mode.items():
        final = log[-1]
        n_actions = sum(1 for r in log if r["actions"])
        total_shed = sum(r["shed_mw"] for r in log)
        print(f"  {mode:12s}  ticks={len(log):4d}  final_damage={final['cum_damage']:8.1f}  "
              f"actions={n_actions:3d}  total_shed={total_shed:7.1f} MW")

    # Plot
    png = out_dir / "timeline.png"
    plot_timeline(by_mode, args.scenario, png)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
