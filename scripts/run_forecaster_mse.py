"""Forecaster accuracy demonstration.

Runs the Forecaster on two substations with deterministic piecewise-linear
load trajectories, then plots predicted-vs-actual over 100+ ticks with MSE
and RMSE in the title. Used to validate that the slope-based forecaster
tracks predictable load patterns.

Outputs forecaster_mse_plot.png in the current directory.

Usage:
    python scripts/run_forecaster_mse.py
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grid_coordinator.simulator import Simulator
from grid_coordinator.agents.forecaster import Forecaster


HORIZON = 10
TOTAL_TICKS = 110
SUBS_OF_INTEREST = ("S05", "S06")


def true_load(tick: int, sub_idx: int) -> float:
    """Predictable piecewise-linear load trajectories."""
    if sub_idx == 4:  # S05 — morning peak
        if tick < 20:
            base = 62.0 + 0.10 * tick
        elif tick < 60:
            base = 64.0 + 0.50 * (tick - 20)
        elif tick < 85:
            base = 84.0
        else:
            base = 84.0 - 0.30 * (tick - 85)
        return base + 0.4 * math.sin(tick / 7.0)
    elif sub_idx == 5:  # S06 — demand event
        if tick < 25:
            base = 68.0
        elif tick < 50:
            base = 68.0 + 0.80 * (tick - 25)
        elif tick < 80:
            base = 88.0 - 0.10 * (tick - 50)
        else:
            base = 85.0 - 0.45 * (tick - 80)
        return base + 0.3 * math.cos(tick / 5.0)
    else:
        return 70.0


def main() -> None:
    subs = [f"S{i+1:02d}" for i in range(20)]
    sim = Simulator(substations=subs, seed=42)
    forecaster = Forecaster(sim, horizon_ticks=HORIZON)

    actual = {s: [] for s in SUBS_OF_INTEREST}
    predicted_at_horizon = {s: [] for s in SUBS_OF_INTEREST}
    forecast_ticks = []

    for t in range(TOTAL_TICKS + 1):
        sim.state.tick = t
        sim.state.loads = {f"S{i+1:02d}": true_load(t, i) for i in range(20)}
        for s in SUBS_OF_INTEREST:
            actual[s].append(true_load(t, int(s[1:]) - 1))
        sim.state.history.append({
            "tick": t,
            "loads": dict(sim.state.loads),
            "frequency": 60.0,
            "weather_temp_c": 22.0,
        })
        if len(sim.state.history) > 20:
            sim.state.history = sim.state.history[-20:]
        if t >= 8 and t + HORIZON <= TOTAL_TICKS:
            forecasts = forecaster.forecast()
            for s in SUBS_OF_INTEREST:
                predicted_at_horizon[s].append(forecasts[s].predicted_load_peak_mw)
            forecast_ticks.append(t)

    mse, rmse = {}, {}
    for s in SUBS_OF_INTEREST:
        preds = np.array(predicted_at_horizon[s])
        truth = np.array([actual[s][t + HORIZON] for t in forecast_ticks])
        err = preds - truth
        mse[s] = float(np.mean(err ** 2))
        rmse[s] = float(np.sqrt(mse[s]))
    print(f"S05: MSE={mse['S05']:.2f} MW^2, RMSE={rmse['S05']:.2f} MW")
    print(f"S06: MSE={mse['S06']:.2f} MW^2, RMSE={rmse['S06']:.2f} MW")
    print(f"Predictions made: {len(forecast_ticks)}")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), dpi=140, sharex=True)
    for ax, s in zip(axes, SUBS_OF_INTEREST):
        ticks_full = np.arange(TOTAL_TICKS + 1)
        ax.plot(ticks_full, actual[s], color="#2c3e50", lw=2.2,
                label="actual load (ground truth)", zorder=3)
        pred_target_ticks = [t + HORIZON for t in forecast_ticks]
        ax.plot(pred_target_ticks, predicted_at_horizon[s],
                color="#e67e22", lw=1.6, linestyle="--", alpha=0.95,
                label=f"forecaster (predicted {HORIZON} ticks ahead)",
                zorder=2)
        err_vals = (np.array(predicted_at_horizon[s])
                    - np.array([actual[s][t + HORIZON] for t in forecast_ticks]))
        ax.fill_between(pred_target_ticks,
                        np.array(predicted_at_horizon[s]) - np.abs(err_vals),
                        np.array(predicted_at_horizon[s]) + np.abs(err_vals),
                        color="#e67e22", alpha=0.10, zorder=1)
        ax.set_ylabel(f"{s} load (MW)", fontsize=11)
        ax.legend(loc="upper left", framealpha=0.95, fontsize=10)
        ax.grid(alpha=0.3); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[-1].set_xlabel("tick", fontsize=11)
    fig.suptitle(
        f"Forecaster accuracy on predictable load — "
        f"S05 RMSE = {rmse['S05']:.2f} MW   (MSE {mse['S05']:.1f} MW^2),    "
        f"S06 RMSE = {rmse['S06']:.2f} MW   (MSE {mse['S06']:.1f} MW^2)",
        fontsize=12, y=0.995,
    )
    fig.tight_layout()
    out = "forecaster_mse_plot.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
