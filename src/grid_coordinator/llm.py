"""LLM client. Supports Ollama (open-source local) and a deterministic mock.

The mock is *agent-aware*: when the chatbot tool-calling loop calls it,
it pattern-matches the user's question and emits an appropriate tool call,
then on the follow-up call (after the tool result) it emits a sensible
natural-language reply that summarises the tool result.

This way the chatbot is genuinely useful even without Ollama installed.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional

import httpx

from .config import CONFIG

log = logging.getLogger(__name__)


# ------------------------- Ollama ---------------------------

def _ollama_chat(messages: List[Dict], model: Optional[str] = None,
                 timeout: Optional[float] = None) -> str:
    if timeout is None:
        import os as _os
        try:
            timeout = float(_os.environ.get("OLLAMA_TIMEOUT_SEC", "120"))
        except ValueError:
            timeout = 120.0
    """Call a local Ollama server. Returns the assistant message text."""
    url = f"{CONFIG.ollama_base_url}/api/chat"
    payload = {
        "model": model or CONFIG.ollama_model,
        "messages": messages,
        "stream": False,
        # num_predict 350 was too small — qwen often cuts off mid-sentence on
        # longer telemetry/history summaries. 800 is safe and still snappy.
        "options": {"temperature": 0.05, "num_predict": 800},
    }
    r = httpx.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("message", {}).get("content", "").strip()


def warm_up_ollama() -> tuple[bool, str]:
    """Issue a tiny call to load the model into VRAM. Returns (ok, message)."""
    try:
        out = _ollama_chat(
            [{"role": "user", "content": "Reply with exactly: OK"}],
            timeout=180.0,
        )
        return True, out[:40]
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


# ------------------------- Mock -----------------------------

def _last_user(messages: List[Dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def _all_system(messages: List[Dict]) -> str:
    return " | ".join(m.get("content", "") for m in messages if m.get("role") == "system")


def _has_tool_result(messages: List[Dict]) -> bool:
    return any(m.get("role") in ("tool", "system") and "TOOL_RESULT:" in m.get("content", "")
               for m in messages)


def _last_tool_result_summary(messages: List[Dict]) -> str:
    for m in reversed(messages):
        if "TOOL_RESULT:" in m.get("content", ""):
            return m["content"]
    return ""


def _planner_response(user: str) -> str:
    """Mock planner: derives the at-risk subs from the user message and returns
    forecaster-informed candidate plans."""
    # Parse forecast block to find at-risk substations
    at_risk = []
    try:
        # crude: find every S0X with cascade_risk > 0
        import re
        for m in re.finditer(r'"(S\d{2}|[A-Z])"\s*:\s*\{[^}]*"cascade_risk"\s*:\s*([\d.]+)', user):
            sub, risk = m.group(1), float(m.group(2))
            if risk > 0:
                at_risk.append((sub, risk))
    except Exception:
        pass
    at_risk.sort(key=lambda kv: -kv[1])
    if not at_risk:
        return json.dumps([{"sequence": [], "rationale": "no action needed"}])
    top = [s for s, _ in at_risk[:6]]
    # Try to parse current triggers from the user message to respect rate limits.
    cur = {}
    try:
        import re
        for m in re.finditer(r'"(S\d{2}|[A-Z])"\s*:\s*\{[^}]*"trigger_mw"\s*:\s*([\d.]+)', user):
            cur[m.group(1)] = float(m.group(2))
    except Exception:
        pass
    def t(sub, delta):
        base = cur.get(sub, 95.0)
        return round(max(40.0, base - min(8.0, delta)), 1)  # cap delta at 8 (under 10 MW rate limit)
    plans = []
    plans.append({"sequence": [{"substation": s, "mw": t(s, 5)} for s in top[:3]],
                  "rationale": f"pre-emptive cautious drop on {top[:3]}"})
    plans.append({"sequence": [{"substation": s, "mw": t(s, 8)} for s in top[:2]],
                  "rationale": f"aggressive drop on {top[:2]}"})
    plans.append({"sequence": [{"substation": top[0], "mw": t(top[0], 7)}],
                  "rationale": f"single intervention on {top[0]}"})
    if len(top) >= 4:
        plans.append({"sequence": [{"substation": s, "mw": t(s, 4)} for s in top[:4]],
                      "rationale": "distributed light drop"})
    plans.append({"sequence": [], "rationale": "no-op baseline"})
    return json.dumps(plans)


def _critic_response(_user: str) -> str:
    return json.dumps({"winner_index": 0,
                       "rationale": "lowest cascade risk based on retrieved precedent"})


def _operator_chat_response(messages: List[Dict]) -> str:
    """Multi-step: emit tool call OR final answer depending on history."""
    user = _last_user(messages).lower()

    # If a tool result has already been added, produce the final natural-language answer
    if _has_tool_result(messages):
        last_result = _last_tool_result_summary(messages)
        try:
            payload = json.loads(last_result.split("TOOL_RESULT:", 1)[1].strip())
        except Exception:
            payload = {}
        tool = payload.get("_tool", "")

        if tool == "plot_loads":
            subs = payload.get("substations") or []
            n = payload.get("ticks_plotted", 0)
            if n == 0:
                return ("There's no tick history yet. Click 'Run one tick' or "
                        "'Auto-tick' a few times, then ask me to plot again.")
            sub_str = ", ".join(str(s) for s in subs) if subs else "the requested substations"
            return (f"Here is the load and trigger plot for {sub_str} "
                    f"over the last {n} ticks. Solid lines are measured load, "
                    f"dotted lines are the active trigger. Load that touches the "
                    f"trigger means the substation is shedding non-critical load.")

        if tool == "get_telemetry":
            data = {k: v for k, v in payload.items() if k != "_tool"}
            parts = []
            for s, t in data.items():
                parts.append(f"{s}: load {t.get('load_mw')} MW, trigger "
                             f"{t.get('trigger_mw')} MW, freq {t.get('frequency_hz')} Hz")
            return "Current telemetry — " + "; ".join(parts) + "."

        if tool == "get_history":
            hist = payload.get("_history", [])
            n = len(hist)
            if n == 0:
                return ("No tick history yet — run a scenario or /tick first, then ask again.")
            # Summarise the most recent N: how many ticks took action, latest chosen plan
            with_actions = sum(1 for h in hist if h.get("chosen_plan"))
            latest = hist[-1]
            latest_plan = latest.get("chosen_plan") or []
            plan_desc = f"{len(latest_plan)} action(s)" if latest_plan else "no action"
            return (f"Last {n} tick(s): the agent took action in {with_actions} of them. "
                    f"Most recent decision (tick {latest.get('tick')}): {plan_desc} "
                    f"with score {latest.get('chosen_score')}.")

        if tool == "explain_tick":
            t = payload.get("tick")
            plan = payload.get("chosen_plan", [])
            comps = payload.get("score_components", {})
            evidence = payload.get("retrieved_evidence_ids", [])
            return (f"Tick {t}: chose plan {plan}. Score components were {comps}. "
                    f"Retrieved {len(evidence)} evidence chunks "
                    f"({', '.join(evidence[:4])}). Post-tick frequency averaged "
                    f"{payload.get('post_frequency_avg')} Hz.")

        if tool == "forecast_now":
            n = payload.get("total_at_risk", 0)
            top = payload.get("top", [])[:3]
            if n == 0:
                return "All 20 substations have adequate headroom; no near-term violations projected."
            parts = [f"{x.get('substation')} (risk {x.get('cascade_risk')}, "
                     f"{x.get('ticks_to_violation')} ticks to violation)" for x in top]
            return f"{n} substations flagged at risk. Top: " + "; ".join(parts) + "."

        if tool == "run_scenario":
            return (f"Ran '{payload.get('scenario')}' for {payload.get('ticks_executed')} ticks. "
                    f"Total shed {payload.get('total_shed_mw')} MW, "
                    f"peak frequency excursion {payload.get('peak_freq_excursion_hz')} Hz. "
                    f"Agent took {payload.get('actions_taken_total')} actions during this run.")

        if tool == "compare_scenario":
            w = payload.get("without_agent", {})
            a = payload.get("with_agent", {})
            return (f"Scenario '{payload.get('scenario')}' comparison: "
                    f"WITHOUT agent shed {w.get('total_shed_mw')} MW and peak excursion "
                    f"{w.get('peak_freq_excursion_hz')} Hz. "
                    f"WITH agent shed {a.get('total_shed_mw')} MW and peak excursion "
                    f"{a.get('peak_freq_excursion_hz')} Hz. "
                    f"The agent avoided {payload.get('shed_avoided_mw')} MW of shed "
                    f"and reduced peak excursion by {payload.get('freq_excursion_reduced_hz')} Hz. "
                    f"Plot attached.")

        if tool == "benchmark_scenario":
            modes = payload.get("per_mode_metrics", {})
            baseline = payload.get("baseline_damage", 0)
            oracle = payload.get("oracle_damage", 0)
            heur_score = payload.get("heuristic_score", 0)
            heur_dmg = modes.get("heuristic", {}).get("damage", 0)
            lines = [f"Benchmark for '{payload.get('scenario')}' over {payload.get('ticks')} ticks:"]
            lines.append(f"  - no-agent damage: {baseline}")
            lines.append(f"  - oracle (ceiling) damage: {oracle}  "
                         f"(max improvement possible: {payload.get('max_improvement_possible')})")
            lines.append(f"  - heuristic agent damage: {heur_dmg}  score: {heur_score} "
                         f"(0=baseline, 1=oracle)")
            if "llm_react_score" in payload:
                llm_dmg = modes.get("llm_react", {}).get("damage", 0)
                lines.append(f"  - LLM-ReAct agent damage: {llm_dmg}  "
                             f"score: {payload['llm_react_score']}")
            lines.append("Chart attached.")
            return "\n".join(lines)

        # Fallback
        return "I called the requested tool and got a result, but I'm not sure how to summarise it."

    # First turn: decide which tool to call based on intent
    plot_keywords = ["plot", "graph", "chart", "visualis", "visualiz", "draw"]
    history_keywords = ["history", "previous tick", "last few", "what have you done",
                        "decisions", "recent decisions", "tick decisions", "summary"]
    telem_keywords = ["telemetry", "current load", "right now", "current state", "what's the load",
                      "what is the load", "frequency", "voltage"]
    explain_keywords = ["why", "explain", "reason", "rationale", "how come"]

    def has(kws): return any(k in user for k in kws)

    # Benchmark / performance intent first
    benchmark_keywords = ["benchmark", "evaluate", "performance", "how well", "how good",
                          "score", "oracle"]
    if any(w in user for w in benchmark_keywords):
        sc_map = {"heat wave": "heat_wave", "heat_wave": "heat_wave",
                  "demand spike": "demand_spike_one", "demand_spike": "demand_spike_one",
                  "cold snap": "cold_snap", "cold_snap": "cold_snap",
                  "cluster rise": "cluster_rise", "cluster_rise": "cluster_rise",
                  "calm": "calm"}
        scen = None
        for k, v in sc_map.items():
            if k in user: scen = v; break
        include_llm = "llm" in user or "include" in user
        if scen:
            return json.dumps({"tool": "benchmark_scenario",
                               "args": {"scenario": scen, "include_llm": include_llm}})

    # Plot intent has highest priority — if the user wants a visual, give them
    # one, even if their sentence also contains words like "forecast" or "show".
    # Example: "forecast the load for S01 and plot it" → plot_loads, not forecast_now.
    if has(plot_keywords) or ("show" in user and "me" in user and ("load" in user or "plot" in user or "graph" in user)):
        subs = []
        # Match S01..S99 substations
        for m in re.finditer(r"\bS(\d{1,2})\b", user, re.IGNORECASE):
            subs.append(f"S{int(m.group(1)):02d}")
        # Also match single-letter substations for backward compat
        for c in ["A", "B", "C", "D", "E"]:
            if re.search(rf"\b{c}\b", user, re.IGNORECASE):
                subs.append(c)
        # Dedupe preserving order
        seen = set()
        subs = [s for s in subs if not (s in seen or seen.add(s))]
        if not subs:
            subs = [f"S{i+1:02d}" for i in range(5)]   # default: first 5 substations
        m = re.search(r"last\s+(\d+)", user)
        n = int(m.group(1)) if m else 20
        return json.dumps({"tool": "plot_loads",
                           "args": {"substations": subs, "last_n_ticks": n}})

    # Forecast intent — "at risk", "predict" etc are more specific than other keywords
    if any(w in user for w in ["forecast", "predict", "at risk", "going to", "what's coming", "what is coming"]):
        return json.dumps({"tool": "forecast_now", "args": {}})

    # History — terms like "decisions" / "summary" are more specific
    if has(history_keywords):
        m = re.search(r"last\s+(\d+)", user)
        n = int(m.group(1)) if m else 5
        return json.dumps({"tool": "get_history", "args": {"n": n}})

    if has(telem_keywords):
        return json.dumps({"tool": "get_telemetry", "args": {}})

    if has(explain_keywords):
        m = re.search(r"tick\s+(\d+)", user)
        return json.dumps({"tool": "explain_tick",
                           "args": {"tick": int(m.group(1))} if m else {}})

    # Scenario / compare detection
    scenario_keywords = ["heat_wave", "heat wave", "demand_spike", "demand spike",
                         "cold_snap", "cold snap", "cluster_rise", "cluster rise",
                         "calm scenario"]
    sc_map = {"heat wave": "heat_wave", "demand spike": "demand_spike_one",
              "cold snap": "cold_snap", "cluster rise": "cluster_rise", "calm": "calm"}
    found_scenario = None
    for k, v in sc_map.items():
        if k in user:
            found_scenario = v
            break
    if found_scenario is None:
        for k in ["heat_wave", "demand_spike_one", "cold_snap", "cluster_rise"]:
            if k in user:
                found_scenario = k; break

    if found_scenario:
        if any(w in user for w in ["compare", "with and without", "would happen"]):
            m = re.search(r"(\d+)\s*ticks?", user)
            ticks = int(m.group(1)) if m else 25
            return json.dumps({"tool": "compare_scenario",
                               "args": {"scenario": found_scenario, "ticks": ticks}})
        else:
            m = re.search(r"(\d+)\s*ticks?", user)
            ticks = int(m.group(1)) if m else 20
            return json.dumps({"tool": "run_scenario",
                               "args": {"scenario": found_scenario, "ticks": ticks}})

    # Default for any other operator question
    return json.dumps({"tool": "explain_tick", "args": {}})


# ------------------------- Top-level chat -----------------------------

def chat(messages: List[Dict], model: Optional[str] = None) -> str:
    """Top-level chat call. Routes to Ollama or mock per CONFIG.llm_backend."""
    backend = CONFIG.llm_backend.lower()
    if backend == "mock":
        return _mock_route(messages)

    try:
        return _ollama_chat(messages, model=model)
    except Exception as e:
        log.warning("Ollama call failed (%s); falling back to mock.", e)
        return _mock_route(messages)


def _mock_route(messages: List[Dict]) -> str:
    sys_msg = _all_system(messages)
    if "Planner" in sys_msg:
        return _planner_response(_last_user(messages))
    if "Critic" in sys_msg:
        return _critic_response(_last_user(messages))
    if "Operator" in sys_msg or "operator chatbot" in sys_msg.lower():
        return _operator_chat_response(messages)
    # Generic fallback
    return _operator_chat_response(messages)


def chat_json(messages: List[Dict], model: Optional[str] = None) -> object:
    """Convenience: ask the LLM to return JSON, then parse."""
    raw = chat(messages, model=model)
    raw = raw.strip()
    if raw.startswith("```"):
        lines = [l for l in raw.split("\n") if not l.startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        for opener, closer in [("[", "]"), ("{", "}")]:
            i = raw.find(opener)
            j = raw.rfind(closer)
            if 0 <= i < j:
                try:
                    return json.loads(raw[i:j + 1])
                except json.JSONDecodeError:
                    continue
        raise
