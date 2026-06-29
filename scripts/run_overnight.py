"""Overnight benchmark harness — runs the full evaluation matrix.

Matrix: 5 scenarios x N seeds x 4 modes (no_agent, oracle, heuristic, llm_react)
at scenario-appropriate horizons. Each completed run is written to a JSONL
checkpoint immediately, so partial progress survives a Ctrl+C.

At the end (or on Ctrl+C) writes:
  - benchmark_overnight.jsonl   (raw per-run records)
  - benchmark_overnight.md      (presentation-ready markdown table)
  - benchmark_overnight.png     (bar-chart comparison)
  - benchmark_overnight.log     (tee of progress messages)

Usage from the project root:
  python scripts/run_overnight.py                  # defaults: 3 seeds, 7B LLM
  python scripts/run_overnight.py --seeds 2        # 2 seeds (~3 hr instead of ~5)
  python scripts/run_overnight.py --skip-llm       # skip LLM-React mode (fast)
  python scripts/run_overnight.py --scenarios demand_spike_one cold_snap
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from grid_coordinator.benchmarks import (  # noqa: E402
    run_no_agent, run_oracle, run_agent,
)
from grid_coordinator.simulator import SCENARIOS  # noqa: E402


# Scenario-appropriate horizons. Heat wave needs the longest to develop;
# calm is short because nothing is supposed to happen.
SCENARIO_TICKS = {
    "calm":             30,
    "demand_spike_one": 60,
    "cluster_rise":     60,
    "cold_snap":        60,
    "heat_wave":        80,
}


# === State ===
RESULTS: list = []          # accumulated run records
OUT_DIR: Path = Path(".")   # filled in at runtime
LOG_FILE = None             # filled in at runtime
INTERRUPTED = False


def log(msg: str) -> None:
    """Print and tee to log file."""
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if LOG_FILE is not None:
        LOG_FILE.write(line + "\n")
        LOG_FILE.flush()


def save_checkpoint() -> None:
    """Write the JSONL of completed runs (overwrites each time)."""
    out = OUT_DIR / "benchmark_overnight.jsonl"
    with open(out, "w") as f:
        for r in RESULTS:
            f.write(json.dumps(r) + "\n")


def handle_sigint(signum, frame) -> None:
    global INTERRUPTED
    if INTERRUPTED:
        log("second Ctrl+C — exiting hard")
        sys.exit(2)
    INTERRUPTED = True
    log(">>> Ctrl+C received — finishing current run, saving partial results "
        "and writing summary. Press Ctrl+C again to skip summary.")


signal.signal(signal.SIGINT, handle_sigint)


def write_markdown_summary() -> None:
    """Aggregate RESULTS into a presentation-ready markdown table."""
    if not RESULTS:
        return

    # Group by (scenario, mode); compute mean +/- stdev of damage across seeds
    groups: dict[tuple, list[dict]] = {}
    for r in RESULTS:
        key = (r["scenario"], r["mode"])
        groups.setdefault(key, []).append(r)

    out = OUT_DIR / "benchmark_overnight.md"
    with open(out, "w") as f:
        f.write("# Grid Coordinator — overnight benchmark\n\n")
        f.write(f"_Generated: {datetime.now().isoformat(timespec='seconds')}_\n\n")
        f.write("Damage = 1*shed_MW + 50*peak_excursion_Hz_scaled + 20*cascade_events. "
                "Lower is better. Wall-clock is per-run.\n\n")

        scenarios = sorted({k[0] for k in groups})
        modes_order = ["no_agent", "oracle", "heuristic", "llm_react"]

        for sc in scenarios:
            f.write(f"## Scenario: `{sc}`\n\n")
            f.write("| Mode | Damage (mean) | Damage (stdev) | Shed (MW) | "
                    "Peak excursion (Hz) | Actions | Wall (s) |\n")
            f.write("|---|---:|---:|---:|---:|---:|---:|\n")
            for m in modes_order:
                runs = groups.get((sc, m))
                if not runs:
                    continue
                damages = [r["damage"] for r in runs]
                sheds = [r["total_shed_mw"] for r in runs]
                excs = [r["peak_freq_excursion_hz"] for r in runs]
                acts = [r["actions_taken"] for r in runs]
                walls = [r["wall_clock_sec"] for r in runs]
                d_mean = statistics.mean(damages)
                d_sd = statistics.stdev(damages) if len(damages) > 1 else 0.0
                f.write(f"| {m} | {d_mean:.1f} | {d_sd:.1f} | "
                        f"{statistics.mean(sheds):.1f} | "
                        f"{statistics.mean(excs):.4f} | "
                        f"{statistics.mean(acts):.1f} | "
                        f"{statistics.mean(walls):.1f} |\n")
            f.write("\n")

            # Performance interpretation
            no_runs = groups.get((sc, "no_agent"))
            or_runs = groups.get((sc, "oracle"))
            heur_runs = groups.get((sc, "heuristic"))
            llm_runs = groups.get((sc, "llm_react"))
            if no_runs and or_runs and heur_runs:
                d_no = statistics.mean([r["damage"] for r in no_runs])
                d_or = statistics.mean([r["damage"] for r in or_runs])
                d_heu = statistics.mean([r["damage"] for r in heur_runs])
                span = d_no - d_or
                heu_improv = d_no - d_heu
                f.write(f"**Interpretation:** baseline damage **{d_no:.1f}**, "
                        f"oracle damage **{d_or:.1f}**, heuristic improvement "
                        f"over baseline **{heu_improv:+.1f}**")
                if llm_runs:
                    d_llm = statistics.mean([r["damage"] for r in llm_runs])
                    llm_improv = d_no - d_llm
                    f.write(f", LLM-ReAct improvement over baseline **{llm_improv:+.1f}**")
                if abs(span) > 0.01 and d_or < d_no:
                    heu_score = heu_improv / span
                    f.write(f". Heuristic score (0=baseline, 1=oracle): **{heu_score:.2f}**")
                    if llm_runs:
                        d_llm = statistics.mean([r["damage"] for r in llm_runs])
                        llm_score = (d_no - d_llm) / span
                        f.write(f"; LLM-ReAct score: **{llm_score:.2f}**")
                f.write(".\n\n")

    log(f"wrote markdown summary -> {out}")


def write_bar_chart() -> None:
    """Bar chart: damage per scenario x mode (mean across seeds)."""
    if not RESULTS:
        return
    groups: dict[tuple, list[dict]] = {}
    for r in RESULTS:
        key = (r["scenario"], r["mode"])
        groups.setdefault(key, []).append(r)

    scenarios = sorted({k[0] for k in groups})
    modes = ["no_agent", "oracle", "heuristic", "llm_react"]
    colors = {"no_agent": "#ef5a5a", "oracle": "#58c4dc",
              "heuristic": "#f6c344", "llm_react": "#38d39f"}

    n_modes = len(modes)
    width = 0.8 / n_modes
    fig, ax = plt.subplots(figsize=(12, 5), dpi=140)
    for i, m in enumerate(modes):
        ys, xs = [], []
        for j, sc in enumerate(scenarios):
            runs = groups.get((sc, m))
            if runs:
                ys.append(statistics.mean([r["damage"] for r in runs]))
                xs.append(j + (i - (n_modes - 1) / 2) * width)
        if ys:
            ax.bar(xs, ys, width, color=colors[m], label=m, edgecolor="#222")
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(scenarios, rotation=10, ha="right")
    ax.set_ylabel("Damage (lower is better)")
    ax.set_title("Grid Coordinator — overnight benchmark (damage by scenario x mode)")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = OUT_DIR / "benchmark_overnight.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote bar chart -> {out}")


def main() -> None:
    global OUT_DIR, LOG_FILE

    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3,
                   help="number of random seeds per scenario (default 3)")
    p.add_argument("--scenarios", nargs="+", default=None,
                   help="subset of scenarios to run (default: all)")
    p.add_argument("--skip-llm", action="store_true",
                   help="skip the LLM-ReAct mode (much faster)")
    p.add_argument("--ticks", type=int, default=None,
                   help="override per-scenario tick count")
    p.add_argument("--n-substations", type=int, default=20)
    p.add_argument("--out-dir", default=None,
                   help="directory for output files (default: timestamped)")
    args = p.parse_args()

    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        OUT_DIR = Path(f"benchmark_overnight_{stamp}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE = open(OUT_DIR / "benchmark_overnight.log", "w")

    scenarios = args.scenarios if args.scenarios else list(SCENARIO_TICKS.keys())
    # validate
    for sc in scenarios:
        if sc not in SCENARIOS:
            log(f"WARNING: unknown scenario '{sc}' — known: {list(SCENARIOS.keys())}")
    seeds = list(range(42, 42 + args.seeds))

    log("=" * 70)
    log(f"Overnight benchmark — output dir: {OUT_DIR}")
    log(f"scenarios: {scenarios}")
    log(f"seeds: {seeds}")
    log(f"include LLM-ReAct: {not args.skip_llm}")
    if args.skip_llm:
        log("(skipping LLM-ReAct = fast mode, full matrix in seconds)")
    else:
        total_ticks = sum(args.ticks or SCENARIO_TICKS.get(sc, 30) for sc in scenarios)
        est_min = (total_ticks * len(seeds) * 21) / 60.0   # ~21s/tick on 7B
        log(f"estimated wall clock for LLM-ReAct only: ~{est_min:.0f} min "
            f"({est_min/60:.1f} hr) — assuming ~21 sec/tick on qwen2.5:7b")
    log("=" * 70)

    matrix_total = (3 + (0 if args.skip_llm else 1)) * len(scenarios) * len(seeds)
    done = 0
    start_time = time.time()

    for sc in scenarios:
        if INTERRUPTED:
            break
        ticks = args.ticks if args.ticks else SCENARIO_TICKS.get(sc, 30)
        for seed in seeds:
            if INTERRUPTED:
                break
            modes = ["no_agent", "oracle", "heuristic"]
            if not args.skip_llm:
                modes.append("llm_react")

            for mode in modes:
                if INTERRUPTED:
                    break
                t0 = time.time()
                log(f"[{done+1}/{matrix_total}] {sc} seed={seed} mode={mode} "
                    f"ticks={ticks} ...")
                try:
                    if mode == "no_agent":
                        m = run_no_agent(sc, ticks, args.n_substations, seed)
                    elif mode == "oracle":
                        m = run_oracle(sc, ticks, args.n_substations, seed)
                    else:
                        m = run_agent(sc, mode, ticks, args.n_substations, seed)
                    record = m.to_dict()
                    record["seed"] = seed
                    RESULTS.append(record)
                    save_checkpoint()
                    dt = time.time() - t0
                    log(f"    -> damage {m.damage:.1f}, shed {m.total_shed_mw:.1f} MW, "
                        f"excursion {m.peak_freq_excursion_hz:.4f} Hz, "
                        f"actions {m.actions_taken}, took {dt:.1f}s")
                except Exception as e:
                    log(f"    !!! exception {type(e).__name__}: {e}")
                done += 1

    elapsed = time.time() - start_time
    log("=" * 70)
    log(f"Completed {len(RESULTS)} / {matrix_total} runs in {elapsed/60:.1f} min")
    log("Writing summary...")
    save_checkpoint()
    try:
        write_markdown_summary()
        write_bar_chart()
    except Exception as e:
        log(f"summary writer error: {type(e).__name__}: {e}")
    log("Done.")
    if LOG_FILE:
        LOG_FILE.close()


if __name__ == "__main__":
    main()
