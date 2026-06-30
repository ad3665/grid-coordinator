"""Planner — proposes K candidate action plans.

Two action types supported:
  - set_trigger: lower a substation's MW trigger threshold.
  - dispatch_dr: actively cut MW from a substation's load for `duration` ticks.

dispatch_dr is the realistic operator lever — it reduces load rather than just
reshaping the trigger. Use it preventatively when load is forecast to exceed
trigger; set_trigger remains useful for permanent operating-point changes.
"""
from __future__ import annotations

import json
from typing import Dict, List

from ..config import CONFIG
from ..llm import chat_json
from ..rag.retriever import RAGResult


SYSTEM_PROMPT = (
    "You are the Planner agent for a grid coordinator over N substations. "
    "Given current telemetry, near-term forecasts (with predicted time-to-violation "
    "per substation), and retrieved precedents, propose K candidate action plans. "
    "Each action is either: "
    '{"action": "set_trigger", "substation": "X", "mw": <new_threshold>} or '
    '{"action": "dispatch_dr", "substation": "X", "mw": <mw_to_cut>}. '
    "Prefer dispatch_dr when forecast peak exceeds trigger. "
    "Return ONLY a JSON array of plans: "
    '[{"sequence": [...], "rationale": "short"}, ...]'
)


def _heuristic_plans(forecasts: Dict, current_triggers: Dict[str, float], k: int
                     ) -> List[Dict]:
    """Deterministic backup. Generates set_trigger and dispatch_dr plans."""
    def urgency_key(item):
        s, f = item
        ttv = f.ticks_to_violation if f.ticks_to_violation is not None else 999
        return (ttv, -f.cascade_risk)

    flagged = [(s, f) for s, f in forecasts.items() if f.cascade_risk > 0]
    flagged.sort(key=urgency_key)
    if not flagged:
        return [{"sequence": [], "rationale": "no action needed; all substations have headroom"}]

    plans: List[Dict] = []

    # Plan DR-A: dispatch DR on every substation whose forecast peak is over
    # the current trigger. This is the strongest preventative move.
    dr_candidates = [(s, f) for s, f in flagged
                     if f.predicted_load_peak_mw > f.current_trigger_mw]
    if dr_candidates:
        seq_dr_full = []
        for s, f in dr_candidates[:6]:
            overshoot = f.predicted_load_peak_mw - f.current_trigger_mw
            dr_mw = max(2.0, min(12.0, overshoot + 2.0))
            seq_dr_full.append({"action": "dispatch_dr",
                                "substation": s,
                                "mw": round(dr_mw, 1)})
        plans.append({"sequence": seq_dr_full,
                      "rationale": f"dispatch DR on {len(seq_dr_full)} substations to shave forecast peak"})

        # Smaller-cost DR plan: only the top-3 most urgent
        if len(dr_candidates) > 3:
            seq_dr_small = seq_dr_full[:3]
            plans.append({"sequence": seq_dr_small,
                          "rationale": "dispatch DR on top-3 most urgent only"})

    # Plan A: pre-emptive trigger drop (kept for backward compatibility / scenarios
    # where the LLM can choose between approaches)
    top3 = flagged[:3]
    seq_a = [{"substation": s, "mw": round(max(40.0, current_triggers[s] - 3.0), 1)}
             for s, _ in top3]
    plans.append({"sequence": seq_a,
                  "rationale": f"small trigger drop on top-3 at-risk ({', '.join(s for s,_ in top3)})"})

    # Plan E: no-op baseline
    plans.append({"sequence": [], "rationale": "no-op baseline"})

    return plans[:k]


def propose_plans(forecasts: Dict, retrieved: List[RAGResult],
                  current_triggers: Dict[str, float], k: int = None) -> List[Dict]:
    k = k or CONFIG.planner_k
    forecast_summary = {s: {
        "load_mw": fc.current_load_mw,
        "trigger_mw": fc.current_trigger_mw,
        "predicted_peak_mw": fc.predicted_load_peak_mw,
        "ticks_to_violation": fc.ticks_to_violation,
        "cascade_risk": fc.cascade_risk,
    } for s, fc in forecasts.items()}
    precedent_summary = [{"id": r.chunk_id,
                          "similarity": round(r.similarity, 3),
                          "text": r.text[:200]}
                         for r in retrieved[:3]]
    user_msg = (
        f"Forecasts: {json.dumps(forecast_summary)}\n"
        f"Retrieved precedents: {json.dumps(precedent_summary)}\n"
        f"Propose {k} candidate plans."
    )
    if CONFIG.agent_use_llm:
        try:
            result = chat_json([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ])
            validated = _validate_llm_plans(result, k)
            if validated:
                # Always include the heuristic no-op + DR fallbacks as
                # safety-net plans so the Critic can compare to a known-good baseline
                return validated + _heuristic_plans(forecasts, current_triggers, k)[:2]
        except Exception:
            pass
    return _heuristic_plans(forecasts, current_triggers, k)


def _validate_llm_plans(result, k):
    """Normalise whatever shape the LLM returned into a list of plan dicts.

    Accepts:
      - List of {"sequence": [...], "rationale": "..."} (canonical)
      - List of lists (treats each inner list as a sequence)
      - List of actions (treats the whole thing as one plan)
      - Dict with "plans" key
    Returns [] if nothing parses cleanly.
    """
    if isinstance(result, dict) and "plans" in result:
        result = result["plans"]
    if not isinstance(result, list):
        return []

    plans = []
    actions_buffer = []
    for item in result:
        if isinstance(item, dict):
            if "sequence" in item and isinstance(item["sequence"], list):
                plans.append({
                    "sequence": item["sequence"],
                    "rationale": item.get("rationale", "LLM plan"),
                })
            elif "action" in item or ("substation" in item and "mw" in item):
                # A single action; accumulate
                actions_buffer.append(item)
        elif isinstance(item, list):
            # A list of actions, treat as a sequence
            plans.append({"sequence": item, "rationale": "LLM plan"})
    if actions_buffer:
        plans.append({"sequence": actions_buffer, "rationale": "LLM plan (combined)"})
    return plans[:k]
