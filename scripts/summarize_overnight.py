"""Post-hoc summarizer for an overnight run that was interrupted.

Reads the JSONL checkpoint and regenerates the markdown table + bar chart,
without re-running anything.

Usage:
    python scripts/summarize_overnight.py benchmark_overnight_YYYYMMDD_HHMMSS
"""
from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python scripts/summarize_overnight.py <out-dir>")
        sys.exit(1)
    out_dir = Path(sys.argv[1])
    jsonl = out_dir / "benchmark_overnight.jsonl"
    if not jsonl.exists():
        print(f"no jsonl at {jsonl}")
        sys.exit(1)

    records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    print(f"loaded {len(records)} runs from {jsonl}")

    groups: dict[tuple, list[dict]] = {}
    for r in records:
        key = (r["scenario"], r["mode"])
        groups.setdefault(key, []).append(r)

    scenarios = sorted({k[0] for k in groups})
    modes_order = ["no_agent", "oracle", "heuristic", "llm_react"]

    # === Markdown ===
    md = out_dir / "benchmark_overnight.md"
    with open(md, "w") as f:
        f.write("# Grid Coordinator — overnight benchmark (partial)\n\n")
        f.write(f"_Generated: {datetime.now().isoformat(timespec='seconds')}_  \n")
        f.write(f"_{len(records)} runs across {len(scenarios)} scenarios_\n\n")
        f.write("Damage = 1*shed_MW + 50*peak_excursion_Hz_scaled + 20*cascade_events. "
                "Lower is better.\n\n")

        for sc in scenarios:
            f.write(f"## Scenario: `{sc}`\n\n")
            f.write("| Mode | Runs | Damage (mean) | Damage (stdev) | "
                    "Shed (MW) | Peak excursion (Hz) | Actions | Wall (s) |\n")
            f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
            for m in modes_order:
                runs = groups.get((sc, m))
                if not runs:
                    continue
                damages = [r["damage"] for r in runs]
                d_mean = statistics.mean(damages)
                d_sd = statistics.stdev(damages) if len(damages) > 1 else 0.0
                f.write(f"| {m} | {len(runs)} | {d_mean:.1f} | {d_sd:.1f} | "
                        f"{statistics.mean(r['total_shed_mw'] for r in runs):.1f} | "
                        f"{statistics.mean(r['peak_freq_excursion_hz'] for r in runs):.4f} | "
                        f"{statistics.mean(r['actions_taken'] for r in runs):.1f} | "
                        f"{statistics.mean(r['wall_clock_sec'] for r in runs):.1f} |\n")
            f.write("\n")

            no_runs = groups.get((sc, "no_agent"))
            heur_runs = groups.get((sc, "heuristic"))
            llm_runs = groups.get((sc, "llm_react"))
            if no_runs:
                d_no = statistics.mean([r["damage"] for r in no_runs])
                f.write(f"**Interpretation:** baseline (no_agent) damage **{d_no:.1f}**")
                if heur_runs:
                    d_h = statistics.mean([r["damage"] for r in heur_runs])
                    f.write(f"; heuristic **{d_h:.1f}** ({d_h - d_no:+.1f} vs baseline)")
                if llm_runs:
                    d_l = statistics.mean([r["damage"] for r in llm_runs])
                    a_l = statistics.mean([r["actions_taken"] for r in llm_runs])
                    f.write(f"; LLM-ReAct **{d_l:.1f}** ({d_l - d_no:+.1f} vs baseline, "
                            f"~{a_l:.0f} actions/run)")
                f.write(".\n\n")

    print(f"wrote {md}")

    # === Bar chart ===
    colors = {"no_agent": "#ef5a5a", "oracle": "#58c4dc",
              "heuristic": "#f6c344", "llm_react": "#38d39f"}
    n_modes = len(modes_order)
    width = 0.8 / n_modes
    fig, ax = plt.subplots(figsize=(12, 5), dpi=140)
    for i, m in enumerate(modes_order):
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
    png = out_dir / "benchmark_overnight.png"
    fig.savefig(png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
