"""Full performance benchmark across all scenarios and agent modes.

Usage:
  python scripts/run_benchmark.py                  # all scenarios, no LLM (fast)
  python scripts/run_benchmark.py --include-llm    # also runs LLM-ReAct (slow)
  python scripts/run_benchmark.py --scenario heat_wave --ticks 100

Output: a table to stdout AND a JSON file at benchmark_results.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.benchmarks import benchmark, SCENARIO_DEFAULT_TICKS
from grid_coordinator.simulator import SCENARIOS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default=None,
                   help="single scenario name, or omit for all")
    p.add_argument("--ticks", type=int, default=None,
                   help="override default ticks")
    p.add_argument("--include-llm", action="store_true",
                   help="also run LLM-ReAct mode (SLOW)")
    p.add_argument("--n-substations", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="benchmark_results.json")
    args = p.parse_args()

    scenarios = [args.scenario] if args.scenario else list(SCENARIOS.keys())
    all_results = []

    print(f"\n{'scenario':20s} {'ticks':>5s} {'mode':>11s} "
          f"{'damage':>9s} {'shed':>9s} {'excursion':>10s} "
          f"{'actions':>8s} {'wall':>7s} {'score':>7s}")
    print("-" * 105)

    from grid_coordinator.benchmarks import (
        run_no_agent, run_oracle, run_agent, W_SHED, W_FREQ, W_CASCADE)

    def _print_row(sc, ticks, mode, m, score=None):
        score_str = "—" if score is None else f"{score:>6.2f}"
        print(f"{sc:20s} {ticks:>5d} {mode:>11s} "
              f"{m.damage:>9.1f} {m.total_shed_mw:>9.1f} "
              f"{m.peak_freq_excursion_hz:>10.4f} "
              f"{m.actions_taken:>8d} {m.wall_clock_sec:>6.2f}s {score_str:>7s}",
              flush=True)

    for sc in scenarios:
        ticks = args.ticks if args.ticks else SCENARIO_DEFAULT_TICKS.get(sc, 30)
        print(f"# Running {sc} for {ticks} ticks...", flush=True)
        # Run each mode and print immediately
        no = run_no_agent(sc, ticks, args.n_substations, args.seed)
        _print_row(sc, ticks, "no_agent", no)
        oracle_m = run_oracle(sc, ticks, args.n_substations, args.seed)
        _print_row(sc, ticks, "oracle", oracle_m)
        print(f"# heuristic starting...", flush=True)
        heur = run_agent(sc, "heuristic", ticks, args.n_substations, args.seed)
        eps = 0.01
        oracle_helps = oracle_m.damage < no.damage - eps
        def _score(am):
            if not oracle_helps:
                return None
            return round((no.damage - am.damage) / (no.damage - oracle_m.damage), 3)
        heur.score = _score(heur)
        _print_row(sc, ticks, "heuristic", heur, heur.score)
        llm = None
        if args.include_llm:
            print(f"# llm_react starting (this is slow — ~5-15s per tick × {ticks} ticks)...", flush=True)
            llm = run_agent(sc, "llm_react", ticks, args.n_substations, args.seed)
            llm.score = _score(llm)
            _print_row(sc, ticks, "llm_react", llm, llm.score)
        runs_dict = {
            "no_agent": no.to_dict(), "oracle": oracle_m.to_dict(),
            "heuristic": heur.to_dict(),
            **({"llm_react": llm.to_dict()} if llm else {}),
        }
        all_results.append({
            "scenario": sc, "ticks": ticks,
            "damage_weights": {"shed": W_SHED, "freq×100": W_FREQ, "cascade": W_CASCADE},
            "runs": runs_dict,
        })
        print()

    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Detailed results written to {args.out}")
    print()
    print("INTERPRETATION:")
    print("  score = (baseline_damage - agent_damage) / (baseline_damage - oracle_damage)")
    print("  0.0  = agent matched the no-agent baseline (did nothing useful)")
    print("  1.0  = agent matched the oracle ceiling (perfect)")
    print("  <0   = agent made things WORSE than no intervention")
    print("  >1   = agent beat the oracle (oracle was sub-optimal)")


if __name__ == "__main__":
    main()
