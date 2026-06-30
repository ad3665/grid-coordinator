"""Tools the operator chatbot can call.

Each tool returns either:
  - a JSON-serialisable dict (returned to the LLM as text)
  - or, for plot tools, an "artifact" dict with image data (kept aside, not
    sent back to the LLM; included in the final API response so the UI can
    render it inline)

The dispatch happens in `run_tool` based on a {"tool": name, "args": {...}}
payload emitted by the LLM.
"""
from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class ToolResult:
    """A single tool execution."""
    ok: bool
    tool: str
    args: Dict
    summary_for_llm: str           # what the LLM sees as the tool's reply
    artifacts: List[Dict] = field(default_factory=list)
    error: Optional[str] = None


# Each tool function takes (context, **args) and returns a ToolResult.
# context provides access to the simulator + history.

def _tool_get_telemetry(ctx: Dict, substations: Optional[List[str]] = None) -> ToolResult:
    sim = ctx["sim"]
    telem = sim.get_telemetry()
    if substations:
        telem = {s: t for s, t in telem.items() if s in substations}
    out = {
        s: {"load_mw": round(t.load_mw, 2),
            "trigger_mw": round(t.active_trigger_mw, 2),
            "voltage_pu": t.voltage_pu,
            "frequency_hz": t.frequency_hz}
        for s, t in telem.items()
    }
    return ToolResult(ok=True, tool="get_telemetry",
                      args={"substations": substations},
                      summary_for_llm=json.dumps(out))


def _tool_get_history(ctx: Dict, n: int = 10) -> ToolResult:
    n_int = int(n)
    all_recent = ctx["recent"]
    recent = all_recent[-n_int:]
    actions_total = sum(len(r.get("chosen_plan") or []) for r in recent)
    at_risk_count = sum(1 for r in recent if r.get("at_risk"))
    at_risk_subs_set = set()
    for r in recent:
        for s in (r.get("at_risk") or []):
            at_risk_subs_set.add(s)
    safety_rejected = sum(1 for r in recent if r.get("status") == "safety_rejected")
    truncation_note = None
    if n_int > len(all_recent):
        truncation_note = (f"You requested {n_int} ticks but only {len(all_recent)} exist; "
                          f"returned all {len(all_recent)}.")
    # Sample first, last, and a couple of middle for the LLM
    sample = []
    if recent:
        sample.append(recent[0])
        if len(recent) > 2:
            sample.append(recent[len(recent) // 2])
        if len(recent) > 1:
            sample.append(recent[-1])
    out = {
        "ticks_requested": n_int,
        "ticks_actually_returned": len(recent),
        "tick_range": [recent[0]["tick"], recent[-1]["tick"]] if recent else None,
        "total_actions_in_window": actions_total,
        "ticks_with_at_risk_substations": at_risk_count,
        "distinct_at_risk_substations": sorted(at_risk_subs_set),
        "safety_rejections": safety_rejected,
        "sample_ticks": [{
            "tick": r.get("tick"),
            "status": r.get("status"),
            "at_risk": r.get("at_risk", []),
            "chosen_plan": r.get("chosen_plan", []),
            "score": r.get("chosen_score"),
            "post_frequency_avg": r.get("post_frequency_avg"),
        } for r in sample],
        "limitation": truncation_note,
    }
    return ToolResult(ok=True, tool="get_history",
                      args={"n": n_int},
                      summary_for_llm=json.dumps(out))


def _tool_plot_loads(ctx: Dict, substations: Optional[List[str]] = None,
                     last_n_ticks: int = 20) -> ToolResult:
    sim = ctx["sim"]
    history = sim.get_history(last_n=int(last_n_ticks))
    substations = substations or sim.substations

    if not history:
        return ToolResult(ok=True, tool="plot_loads", args={
            "substations": substations, "last_n_ticks": last_n_ticks},
            summary_for_llm=json.dumps({"note": "no history yet; click Run one tick first"}))

    ticks = [h["tick"] for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=120)
    palette = ["#58c4dc", "#f6c344", "#38d39f", "#ef5a5a", "#a78bfa", "#fb923c"]

    for i, s in enumerate(substations):
        loads = [h["loads"].get(s) for h in history]
        triggers = [h["triggers"].get(s) for h in history]
        c = palette[i % len(palette)]
        ax.plot(ticks, loads, color=c, label=f"{s} load (MW)", linewidth=1.8)
        ax.plot(ticks, triggers, color=c, linestyle=":", linewidth=1.0, alpha=0.7,
                label=f"{s} trigger")

    ax.set_xlabel("Tick", fontsize=10)
    ax.set_ylabel("MW", fontsize=10)
    ax.set_title(f"Substation load & trigger (last {len(history)} ticks)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    ax.set_facecolor("#0e1a2b")
    fig.patch.set_facecolor("#14263d")
    for spine in ax.spines.values():
        spine.set_color("#97a8c4")
    ax.tick_params(colors="#e6eef8", labelsize=9)
    ax.xaxis.label.set_color("#e6eef8")
    ax.yaxis.label.set_color("#e6eef8")
    ax.title.set_color("#e6eef8")
    leg = ax.get_legend()
    if leg:
        for txt in leg.get_texts():
            txt.set_color("#e6eef8")
        leg.get_frame().set_facecolor("#1c3252")
        leg.get_frame().set_edgecolor("#2c4569")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    truncation_note = None
    if int(last_n_ticks) > len(history):
        truncation_note = (f"You requested {last_n_ticks} ticks but only "
                          f"{len(history)} ticks of history exist. The plot shows "
                          f"the last {len(history)} ticks (all available).")
    return ToolResult(
        ok=True, tool="plot_loads",
        args={"substations": substations, "last_n_ticks": last_n_ticks},
        summary_for_llm=json.dumps({
            "plot_generated": True,
            "substations_plotted": substations,
            "ticks_requested": int(last_n_ticks),
            "ticks_actually_plotted": len(history),
            "first_tick_in_plot": history[0]["tick"] if history else None,
            "last_tick_in_plot": history[-1]["tick"] if history else None,
            "limitation": truncation_note,
            "note": "Image attached to the response.",
        }),
        artifacts=[{"type": "image", "format": "png",
                    "data": b64,
                    "alt": f"Load & trigger plot for {', '.join(substations)}"}],
    )


def _tool_explain_tick(ctx: Dict, tick: Optional[int] = None) -> ToolResult:
    """Return the full decision trace for a tick (default: latest)."""
    recent = ctx["recent"]
    if not recent:
        return ToolResult(ok=True, tool="explain_tick",
                          args={"tick": tick},
                          summary_for_llm=json.dumps({"note": "no ticks yet"}))
    target = None
    if tick is None:
        target = recent[-1]
    else:
        for r in recent:
            if r.get("tick") == int(tick):
                target = r
                break
        if not target:
            target = recent[-1]
    return ToolResult(
        ok=True, tool="explain_tick",
        args={"tick": target.get("tick")},
        summary_for_llm=json.dumps({
            "tick": target.get("tick"),
            "status": target.get("status"),
            "at_risk": target.get("at_risk", []),
            "retrieved_evidence_ids": target.get("retrieved", []),
            "considered_plans": target.get("considered_plans"),
            "chosen_plan": target.get("chosen_plan"),
            "score": target.get("chosen_score"),
            "score_components": target.get("score_components"),
            "safety_clamped": target.get("safety_clamped"),
            "post_frequency_avg": target.get("post_frequency_avg"),
            "reward": target.get("reward"),
        }),
    )


def _tool_forecast_now(ctx: Dict, top_n: int = 5) -> ToolResult:
    """Return the Forecaster's current per-substation projection."""
    from .agents.forecaster import Forecaster
    fc = Forecaster(ctx["sim"]).forecast()
    sorted_subs = sorted(fc.items(), key=lambda kv: -kv[1].cascade_risk)
    at_risk_subs = [s for s, f in fc.items() if f.cascade_risk > 0]
    out_top = [{
        "substation": s,
        "load_mw": f.current_load_mw,
        "trigger_mw": f.current_trigger_mw,
        "headroom_mw": round(f.current_trigger_mw - f.current_load_mw, 2),
        "predicted_peak_mw": f.predicted_load_peak_mw,
        "ticks_to_violation": f.ticks_to_violation,
        "cascade_risk": f.cascade_risk,
        "rationale": f.rationale,
    } for s, f in sorted_subs[:int(top_n)]]
    return ToolResult(ok=True, tool="forecast_now", args={"top_n": top_n},
                      summary_for_llm=json.dumps({
                          "total_at_risk_count": len(at_risk_subs),
                          "at_risk_substations": at_risk_subs,
                          "ground_truth": ("No substations are at risk."
                                          if not at_risk_subs
                                          else f"{len(at_risk_subs)} substation(s) at risk: {', '.join(at_risk_subs)}"),
                          "top_substations_by_risk": out_top,
                      }))


def _tool_run_scenario(ctx: Dict, scenario: str, ticks: int = 20) -> ToolResult:
    """Run a named stress scenario forward for N ticks WITH the agent enabled,
    using the live simulator. Updates the displayed telemetry/history.
    """
    if scenario not in ctx.get("scenarios_available", {}):
        return ToolResult(ok=False, tool="run_scenario",
                          args={"scenario": scenario, "ticks": ticks},
                          summary_for_llm=json.dumps({
                              "error": f"unknown scenario {scenario}",
                              "available": list(ctx.get("scenarios_available", {})),
                          }))
    controller = ctx["controller"]
    controller.scenario = scenario
    for _ in range(int(ticks)):
        summary = controller.run_tick(log=False)
        ctx["recent"].append(summary)
        if len(ctx["recent"]) > 200:
            ctx["recent"].pop(0)
    controller.scenario = None
    last_history = controller.sim.get_history(last_n=ticks)
    total_shed = sum(h.get("total_shed_mw", 0.0) for h in last_history)
    excursion = max(abs(60.0 - h["frequency"]) for h in last_history) if last_history else 0.0
    return ToolResult(ok=True, tool="run_scenario",
                      args={"scenario": scenario, "ticks": ticks},
                      summary_for_llm=json.dumps({
                          "scenario": scenario,
                          "ticks_executed": ticks,
                          "actions_taken_total": sum(
                              len(s.get("chosen_plan", [])) if isinstance(s.get("chosen_plan"), list) else 0
                              for s in ctx["recent"][-int(ticks):]),
                          "total_shed_mw": round(total_shed, 2),
                          "peak_freq_excursion_hz": round(excursion, 4),
                      }))


def _tool_compare_scenario(ctx: Dict, scenario: str, ticks: int = 25) -> ToolResult:
    """Compare a scenario WITH vs WITHOUT the agent. Returns metrics + a comparison plot."""
    from .scenarios import compare
    res = compare(scenario, ticks=int(ticks),
                  n_substations=len(ctx["sim"].substations))

    # Build comparison plot: total shed per tick AND avg frequency per tick, with/without
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), dpi=120, sharex=True)
    palette_w = "#ef5a5a"
    palette_a = "#38d39f"
    wh = res["without_history"]; ah = res["with_history"]
    if wh and ah:
        ticks_x = list(range(1, len(wh) + 1))
        # shed
        ax = axes[0]
        ax.plot(ticks_x, [h.get("total_shed_mw", 0.0) for h in wh],
                color=palette_w, linewidth=2, label="without agent")
        ax.plot(ticks_x[:len(ah)], [h.get("total_shed_mw", 0.0) for h in ah],
                color=palette_a, linewidth=2, label="with agent")
        ax.set_ylabel("Shed (MW)", color="#e6eef8")
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"Scenario: {scenario}", color="#e6eef8")
        ax.grid(alpha=0.25)
        # frequency
        ax = axes[1]
        ax.plot(ticks_x, [h["frequency"] for h in wh],
                color=palette_w, linewidth=2, label="without agent")
        ax.plot(ticks_x[:len(ah)], [h["frequency"] for h in ah],
                color=palette_a, linewidth=2, label="with agent")
        ax.axhline(60.0, color="#97a8c4", linestyle=":", linewidth=1)
        ax.axhline(59.5, color="#97a8c4", linestyle="--", linewidth=0.5)
        ax.axhline(60.5, color="#97a8c4", linestyle="--", linewidth=0.5)
        ax.set_ylabel("Avg freq (Hz)", color="#e6eef8")
        ax.set_xlabel("Tick", color="#e6eef8")
        ax.grid(alpha=0.25)

    for ax in axes:
        ax.set_facecolor("#0e1a2b")
        for spine in ax.spines.values():
            spine.set_color("#97a8c4")
        ax.tick_params(colors="#e6eef8", labelsize=9)
    fig.patch.set_facecolor("#14263d")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    summary = {
        "scenario": scenario,
        "without_agent": res["without_agent"],
        "with_agent": res["with_agent"],
        "shed_avoided_mw": round(res["without_agent"]["total_shed_mw"]
                                  - res["with_agent"]["total_shed_mw"], 2),
        "freq_excursion_reduced_hz": round(res["without_agent"]["peak_freq_excursion_hz"]
                                            - res["with_agent"]["peak_freq_excursion_hz"], 4),
    }
    return ToolResult(ok=True, tool="compare_scenario",
                      args={"scenario": scenario, "ticks": ticks},
                      summary_for_llm=json.dumps(summary),
                      artifacts=[{"type": "image", "format": "png",
                                  "data": b64,
                                  "alt": f"Comparison plot for {scenario}"}])



def _tool_benchmark_scenario(ctx: Dict, scenario: str, ticks: Optional[int] = None,
                              include_llm: bool = False) -> ToolResult:
    """Run the full 3- or 4-mode benchmark for a scenario:
    no_agent baseline · oracle ceiling · heuristic agent · (optional) LLM-ReAct agent.
    Returns metrics + performance scores.

    include_llm=True is SLOW (~30-180 seconds depending on model size). Use sparingly.
    """
    from .benchmarks import benchmark, SCENARIO_DEFAULT_TICKS
    if ticks is None:
        ticks = SCENARIO_DEFAULT_TICKS.get(scenario, 30)
    if scenario not in ctx.get("scenarios_available", {}):
        return ToolResult(ok=False, tool="benchmark_scenario",
                          args={"scenario": scenario, "ticks": ticks},
                          summary_for_llm=json.dumps({
                              "error": f"unknown scenario {scenario}",
                              "available": list(ctx.get("scenarios_available", {})),
                          }))
    result = benchmark(scenario, ticks=int(ticks), include_llm=bool(include_llm),
                       n_substations=len(ctx["sim"].substations))

    # Build a comparison bar chart: damage per mode
    runs = result["runs"]
    modes = list(runs.keys())
    damages = [runs[m]["damage"] for m in modes]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    colors = {"no_agent": "#ef5a5a", "oracle": "#58c4dc",
              "heuristic": "#f6c344", "llm_react": "#38d39f"}
    bar_colors = [colors.get(m, "#999") for m in modes]
    bars = ax.bar(modes, damages, color=bar_colors)
    ax.set_ylabel("Damage (lower is better)", color="#e6eef8")
    ax.set_title(f"Scenario: {scenario} ({ticks} ticks)", color="#e6eef8")
    for b, d in zip(bars, damages):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(damages) * 0.01,
                f"{d:.0f}", ha="center", va="bottom", color="#e6eef8", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.set_facecolor("#0e1a2b")
    fig.patch.set_facecolor("#14263d")
    for spine in ax.spines.values():
        spine.set_color("#97a8c4")
    ax.tick_params(colors="#e6eef8", labelsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    summary_for_llm = {
        "scenario": scenario,
        "ticks": ticks,
        "baseline_damage": result["summary"]["baseline_damage"],
        "oracle_damage": result["summary"]["oracle_damage"],
        "max_improvement_possible": result["summary"]["max_improvement_possible"],
        "heuristic_score": result["summary"]["heuristic_score"],
        "interpretation": (
            "Score 0 = matched no-agent baseline. Score 1 = matched the oracle ceiling. "
            "Negative = made things worse than doing nothing."
        ),
        "per_mode_metrics": {
            m: {"damage": runs[m]["damage"], "shed_mw": runs[m]["total_shed_mw"],
                "peak_freq_excursion_hz": runs[m]["peak_freq_excursion_hz"],
                "actions_taken": runs[m]["actions_taken"],
                "wall_clock_sec": runs[m]["wall_clock_sec"]}
            for m in modes
        },
    }
    if "llm_react_score" in result["summary"]:
        summary_for_llm["llm_react_score"] = result["summary"]["llm_react_score"]

    return ToolResult(
        ok=True, tool="benchmark_scenario",
        args={"scenario": scenario, "ticks": ticks, "include_llm": include_llm},
        summary_for_llm=json.dumps(summary_for_llm),
        artifacts=[{"type": "image", "format": "png", "data": b64,
                    "alt": f"Damage comparison for {scenario}"}],
    )



# Registry
TOOLS = {
    "get_telemetry": _tool_get_telemetry,
    "get_history": _tool_get_history,
    "plot_loads": _tool_plot_loads,
    "explain_tick": _tool_explain_tick,
    "forecast_now": _tool_forecast_now,
    "run_scenario": _tool_run_scenario,
    "compare_scenario": _tool_compare_scenario,
    "benchmark_scenario": _tool_benchmark_scenario,
}


TOOL_DESCRIPTIONS = """
Available tools (call ONE per turn by emitting JSON ONLY, no prose):

1) get_telemetry(substations=null|["S01"...]) -> dict per substation of load_mw, trigger_mw, voltage_pu, frequency_hz
2) get_history(n=10) -> last n tick decision summaries
3) plot_loads(substations=null, last_n_ticks=20) -> generates a PNG plot of load & trigger; image is attached to the response
4) explain_tick(tick=null) -> full decision trace for a tick (null = latest)
5) forecast_now(top_n=5) -> the Forecaster's current per-substation projection (predicted_peak_mw, ticks_to_violation, cascade_risk)
6) run_scenario(scenario, ticks=20) -> inject a stress scenario for N ticks. Available scenarios:
     - calm                     : nominal load, no stress
     - heat_wave                : sustained high demand across all substations
     - demand_spike_one         : sharp spike on a single substation
     - cold_snap                : sustained spike from heating load
     - cluster_rise             : correlated rise across a substation cluster
     - predictable_peak_storm   : periodic, forecastable peaks — agent should pre-empt
     - recurring_storm          : repeating peak pattern for long-horizon testing
     - fakeout_storm            : head-fake demand drops mid-rise; tests RAG precedents
     - shifted_cluster          : 4-substation cluster rise where only S08 has reduced capacity
7) compare_scenario(scenario, ticks=25) -> runs the scenario WITH and WITHOUT the agent and returns metrics + a comparison plot (image attached)
8) benchmark_scenario(scenario, ticks=null, include_llm=false) -> full evaluation harness: runs no_agent baseline, oracle ceiling, heuristic agent (and optionally LLM-ReAct agent). Returns damage metrics + performance score (0=baseline, 1=oracle) + comparison bar chart. include_llm=true is SLOW (~30-180s).

To CALL a tool, return ONLY a JSON object like:
  {"tool": "plot_loads", "args": {"substations": ["S01","S02","S03"], "last_n_ticks": 20}}
  {"tool": "run_scenario", "args": {"scenario": "predictable_peak_storm", "ticks": 25}}
  {"tool": "forecast_now", "args": {"top_n": 5}}

After the tool result comes back, give the FINAL plain-text answer to the operator
(do not wrap the final answer in JSON). Summarise the tool result faithfully.
""".strip()


def run_tool(name: str, args: Dict, ctx: Dict) -> ToolResult:
    fn = TOOLS.get(name)
    if not fn:
        return ToolResult(ok=False, tool=name, args=args,
                          summary_for_llm=json.dumps({"error": f"unknown tool {name}"}),
                          error=f"unknown tool {name}")
    try:
        return fn(ctx, **(args or {}))
    except TypeError as e:
        return ToolResult(ok=False, tool=name, args=args,
                          summary_for_llm=json.dumps({"error": f"bad args: {e}"}),
                          error=str(e))
    except Exception as e:
        return ToolResult(ok=False, tool=name, args=args,
                          summary_for_llm=json.dumps({"error": str(e)}),
                          error=str(e))
