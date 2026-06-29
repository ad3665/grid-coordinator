"""30-minute calibrated comparison run.

Runs all four modes on demand_spike_one and cluster_rise at 60 ticks, single seed,
using the calibrated stack (loosened Forecaster, smaller Planner shed amounts,
4-tick Critic horizon with no-op bias, RNG-preserving MCP sandbox).

The LLM-ReAct mode dominates the wall clock at roughly 20 s/tick on qwen2.5:7b.
Two scenarios x 60 ticks = ~40 min total. Set --scenarios to one to fit in 20.

Outputs:
  calibrated_compare_<stamp>/
    results.json     — per-mode metrics per scenario
    compare.png      — head-to-head bar chart
    log.txt          — progress log

Usage:
  python scripts/run_calibrated_compare.py                 # both scenarios (~40 min)
  python scripts/run_calibrated_compare.py --scenarios demand_spike_one   # ~20 min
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

from grid_coordinator.benchmarks import (  # noqa: E402
    run_no_agent, run_oracle, run_agent,
)


def log(out_dir: Path, msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(out_dir / "log.txt", "a") as f:
        f.write(line + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+",
                   default=["demand_spike_one", "cluster_rise"],
                   help="scenarios to run")
    p.add_argument("--ticks", type=int, default=60,
                   help="ticks per scenario (default 60)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-substations", type=int, default=20)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"calibrated_compare_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    log(out_dir, "=" * 60)
    log(out_dir, f"Calibrated comparison run — scenarios={args.scenarios} ticks={args.ticks}")
    est_min = len(args.scenarios) * args.ticks * 20 / 60.0
    log(out_dir, f"Estimated wall clock (LLM-ReAct dominates): ~{est_min:.0f} min")
    log(out_dir, "=" * 60)

    results = {}   # scenario -> mode -> metrics dict
    t_start = time.time()

    for sc in args.scenarios:
        results[sc] = {}
        for mode_name, runner in [
            ("no_agent",   lambda: run_no_agent(sc, args.ticks, args.n_substations, args.seed)),
            ("oracle",     lambda: run_oracle(sc, args.ticks, args.n_substations, args.seed)),
            ("heuristic",  lambda: run_agent(sc, "heuristic", args.ticks, args.n_substations, args.seed)),
            ("llm_react",  lambda: run_agent(sc, "llm_react", args.ticks, args.n_substations, args.seed)),
        ]:
            t0 = time.time()
            log(out_dir, f"{sc} / {mode_name} ...")
            try:
                m = runner()
                dt = time.time() - t0
                rec = m.to_dict()
                results[sc][mode_name] = rec
                log(out_dir, f"   damage={m.damage:.1f}  shed={m.total_shed_mw:.1f} MW  "
                             f"excursion={m.peak_freq_excursion_hz:.4f} Hz  "
                             f"actions={m.actions_taken}  took={dt:.1f}s")
            except Exception as e:
                log(out_dir, f"   ERROR: {type(e).__name__}: {e}")
                results[sc][mode_name] = {"error": str(e)}

            # Save after every run (crash-safe)
            with open(out_dir / "results.json", "w") as f:
                json.dump(results, f, indent=2)

    log(out_dir, "=" * 60)
    log(out_dir, f"Total wall clock: {(time.time() - t_start)/60:.1f} min")

    # === Build the comparison chart ===
    modes = ["no_agent", "oracle", "heuristic", "llm_react"]
    mode_labels = {
        "no_agent":  "no_agent\n(baseline)",
        "oracle":    "hand-tuned\noracle",
        "heuristic": "heuristic\nagent (calibrated)",
        "llm_react": "LLM-ReAct\n(calibrated)",
    }
    colors = {"no_agent": "#888888", "oracle": "#58c4dc",
              "heuristic": "#f6c344", "llm_react": "#38d39f"}

    scenarios = list(results.keys())
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=140)
    x = np.arange(len(scenarios))
    n_modes = len(modes)
    width = 0.78 / n_modes

    all_vals = []
    for i, m in enumerate(modes):
        vals = []
        for sc in scenarios:
            d = results[sc].get(m, {}).get("damage")
            vals.append(d if d is not None else 0)
            all_vals.append(d if d is not None else 0)
        offset = (i - (n_modes - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                      label=mode_labels[m], color=colors[m],
                      edgecolor="#222", linewidth=0.6)
        for b, v in zip(bars, vals):
            if v:
                ax.text(b.get_x() + b.get_width()/2, v + max(all_vals)*0.012,
                        f"{v:.0f}", ha="center", va="bottom",
                        fontsize=9, color="#222")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=12)
    ax.set_ylabel("Damage   (lower = better)", fontsize=12)
    ax.set_title("Calibrated stack — head-to-head, 60 ticks per scenario, "
                 "seed 42", fontsize=13, pad=10)
    ax.legend(loc="upper center", ncol=4, framealpha=0.95, fontsize=10,
              bbox_to_anchor=(0.5, -0.10), borderaxespad=0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if all_vals:
        ax.set_ylim(0, max(all_vals) * 1.15)

    fig.tight_layout()
    fig.savefig(out_dir / "compare.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    log(out_dir, f"Wrote {out_dir / 'compare.png'}")


if __name__ == "__main__":
    main()
