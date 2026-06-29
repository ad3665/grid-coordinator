"""Planner — proposes K candidate action plans, preventatively.

If the Forecaster flags substations whose load WILL violate the trigger within
the forecast horizon, the Planner proposes plans that LOWER those substations'
triggers now — creating headroom before the actual violation. That's the
"forecast and prevent" loop the project is about.

LLM-driven when available (uses retrieved precedents). Falls back to a
deterministic heuristic when the LLM is busy or unparseable.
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
    "Each plan is an ordered list of SetTrigger calls. Prefer PREVENTATIVE plans: "
    "lower triggers on substations forecast to violate FIRST, before they hit limit. "
    "Return ONLY a JSON array. Each item: "
    '{"sequence": [{"substation": "X", "mw": 80}, ...], "rationale": "short"}.'
)


def _heuristic_plans(forecasts: Dict, current_triggers: Dict[str, float], k: int
                     ) -> List[Dict]:
    """Deterministic backup. Orders substations by urgency (time-to-violation + risk)
    and proposes preventative trigger drops."""
    def urgency_key(item):
        s, f = item
        ttv = f.ticks_to_violation if f.ticks_to_violation is not None else 999
        # Lower ttv + higher cascade_risk -> earlier
        return (ttv, -f.cascade_risk)

    flagged = [(s, f) for s, f in forecasts.items() if f.cascade_risk > 0]
    flagged.sort(key=urgency_key)
    if not flagged:
        return [{"sequence": [], "rationale": "no action needed; all substations have headroom"}]

    plans: List[Dict] = []
    # Calibrated 06-28: shed caps tightened from 8/12/10/5 MW per substation
    # down to 3/4/3/2 MW. Earlier shed-too-much caused worse excursion via
    # spillover oscillation (each shed itself is a disturbance).
    #
    # Plan A: pre-emptive small drop on top-3 at-risk by 3 MW
    top3 = flagged[:3]
    seq_a = [{"substation": s, "mw": round(max(40.0, current_triggers[s] - 3.0), 1)}
             for s, _ in top3]
    plans.append({"sequence": seq_a,
                  "rationale": f"pre-emptive small drop on top-3 at-risk ({', '.join(s for s,_ in top3)})"})

    # Plan B: medium drop on top-2 (4 MW)
    top2 = flagged[:2]
    seq_b = [{"substation": s, "mw": round(max(40.0, current_triggers[s] - 4.0), 1)}
             for s, _ in top2]
    plans.append({"sequence": seq_b,
                  "rationale": "medium drop on top-2 at-risk"})

    # Plan C: single most-urgent only, 3 MW
    s_top = flagged[0][0]
    plans.append({"sequence": [{"substation": s_top,
                                "mw": round(max(40.0, current_triggers[s_top] - 3.0), 1)}],
                  "rationale": f"single-substation intervention on {s_top}"})

    # Plan D: cautious cluster drop on top-4 by 2 MW each (now the smallest
    # nonzero move) — preferred for cluster_rise-style scenarios
    if len(flagged) >= 4:
        top4 = flagged[:4]
        seq_d = [{"substation": s, "mw": round(max(40.0, current_triggers[s] - 2.0), 1)}
                 for s, _ in top4]
        plans.append({"sequence": seq_d,
                      "rationale": "cautious distributed small drop on top-4"})

    # Plan E: no-op (do nothing) - as a baseline the Critic can compare against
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
    # Skip LLM entirely unless explicitly enabled — keeps per-tick latency low
    if CONFIG.agent_use_llm:
        try:
            result = chat_json([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ])
            if isinstance(result, list):
                return result[:k]
        except Exception:
            pass
    return _heuristic_plans(forecasts, current_triggers, k)
