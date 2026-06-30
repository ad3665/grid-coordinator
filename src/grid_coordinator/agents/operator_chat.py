"""Operator chatbot — two-way natural-language interface, now with tools.

The chatbot runs a tool-calling loop:
  1) Send (system, user) to the LLM.
  2) If the LLM returns JSON {"tool": ..., "args": ...}, run the tool, append
     the result, and loop.
  3) If the LLM returns plain text, that's the final answer.
  4) Cap at MAX_ITERS to prevent runaway loops.

Image artifacts produced by tools (e.g., plots) are returned separately so
the API can render them inline in the UI without wasting LLM tokens on
base64.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..audit import log_event
from ..llm import chat
from ..tools import TOOL_DESCRIPTIONS, run_tool, ToolResult


SYSTEM_PROMPT = (
    "You are the Operator Chatbot for a multi-agent grid coordinator over 20 "
    "substations (S01..S20). Your ONLY source of truth is the tool results "
    "provided to you. Follow these rules:\n"
    "\n"
    "1. NEVER invent numbers, substation names, or facts. Quote numbers from tool "
    "   results verbatim. If a number does not appear in a tool result, do not state it.\n"
    "2. Your reply must summarise the SPECIFIC tool result you were given. Do NOT "
    "   reuse a canned reply that does not match the tool that was called:\n"
    "     - For get_telemetry: list the current load, trigger, frequency per substation.\n"
    "     - For get_history: summarise how many ticks the agent took action, what the "
    "       most recent decision was, and the latest score.\n"
    "     - For forecast_now: state the at-risk count. If 'total_at_risk_count' is 0, "
    "       say 'No substations are currently flagged at risk.' Otherwise list the "
    "       top at-risk substations with their predicted_peak_mw and ticks_to_violation.\n"
    "     - For run_scenario: state the scenario name, ticks executed, total shed in MW, "
    "       peak frequency excursion in Hz, and number of actions taken.\n"
    "     - For explain_tick: state the tick number, the chosen plan, the score, "
    "       and which evidence chunks were retrieved.\n"
    "     - For plot_loads: confirm the plot was generated and briefly describe what "
    "       substations and how many ticks are shown. Do NOT write markdown or HTML "
    "       image syntax — the UI renders the attached image automatically.\n"
    "     - For run_scenario / compare_scenario / benchmark_scenario: report the "
    "       numeric results that came back, not 'no substations at risk'.\n"
    "3. If a tool result includes a 'limitation' or 'note' field, surface it.\n"
    "4. Be concise (1-4 sentences). Never bluff. If uncertain, say so.\n"
    "5. NEVER write markdown image syntax like ![alt](url) or HTML <img> tags. "
    "   Tool-attached images are rendered by the UI; image links you write will appear "
    "   broken.\n"
    "\n"
    + TOOL_DESCRIPTIONS
)


# Strips hallucinated image references the LLM might emit even after being
# told not to. Matches both markdown ![alt](url) and bare <img ...> tags.
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img[^>]*>", re.IGNORECASE)


def _strip_hallucinated_images(text: str) -> str:
    text = _MD_IMG_RE.sub("", text)
    text = _HTML_IMG_RE.sub("", text)
    return text.strip()


MAX_ITERS = 4


@dataclass
class ChatResult:
    reply: str
    artifacts: List[Dict] = field(default_factory=list)
    tool_calls: List[Dict] = field(default_factory=list)


def _try_parse_tool_call(text: str) -> Dict | None:
    """If the LLM emitted a JSON tool-call, parse it. Otherwise None.

    Robust to:
      - leading/trailing prose around the JSON
      - markdown code fences (```json ... ```)
      - trailing commas / minor formatting issues qwen tends to emit
      - missing "args" key (defaults to {})
    """
    t = (text or "").strip()
    if not t:
        return None

    # Strip code fences if present
    if "```" in t:
        # Take the content between the first pair of fences
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.DOTALL)
        if fence_match:
            t = fence_match.group(1).strip()
        else:
            t = re.sub(r"```(?:json)?", "", t).replace("```", "").strip()

    # Find the first balanced { ... } block that mentions "tool"
    candidates = []
    if t.startswith("{"):
        candidates.append(t)
    # Also try locating JSON anywhere in the text
    for m in re.finditer(r"\{[^{}]*?\"tool\"[^{}]*?\}", t, re.DOTALL):
        candidates.append(m.group(0))
    # And a more permissive nested-brace finder
    brace_match = re.search(r"\{.*\}", t, re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            # Try stripping trailing commas
            cleaned = re.sub(r",(\s*[}\]])", r"\1", c)
            try:
                obj = json.loads(cleaned)
            except json.JSONDecodeError:
                continue
        if isinstance(obj, dict) and "tool" in obj:
            obj.setdefault("args", {})
            return obj
    return None


def operator_message(user_text: str, ctx: Dict) -> ChatResult:
    """Run one operator chat turn.

    ctx must include:
      - sim          : the Simulator instance
      - recent       : list of recent tick summaries (newest last)
    """
    messages: List[Dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    artifacts: List[Dict] = []
    tool_log: List[Dict] = []

    for _ in range(MAX_ITERS):
        raw = chat(messages)
        call = _try_parse_tool_call(raw)
        if not call:
            # Plain-text final answer. Strip any hallucinated image links the
            # LLM might have invented — only real tool artifacts should render.
            cleaned = _strip_hallucinated_images(raw)
            log_event("operator_message", {
                "text": user_text, "reply": cleaned,
                "tool_calls": tool_log})
            return ChatResult(reply=cleaned, artifacts=artifacts, tool_calls=tool_log)

        # Execute the tool
        result: ToolResult = run_tool(call["tool"], call.get("args", {}), ctx)
        tool_log.append({"tool": result.tool, "args": result.args, "ok": result.ok})
        if result.artifacts:
            artifacts.extend(result.artifacts)

        # Append assistant tool-call and tool result, then loop
        messages.append({"role": "assistant", "content": raw})
        # Tag the tool name into the payload so the mock LLM can route on it
        try:
            payload = json.loads(result.summary_for_llm)
            if isinstance(payload, dict):
                payload["_tool"] = result.tool
            elif isinstance(payload, list):
                payload = {"_tool": result.tool, "_history": payload}
            tagged = json.dumps(payload)
        except json.JSONDecodeError:
            tagged = json.dumps({"_tool": result.tool, "raw": result.summary_for_llm})
        messages.append({"role": "system",
                         "content": f"TOOL_RESULT: {tagged}"})

    # Hit the iteration cap — return whatever we have
    reply = "I called a tool but did not finish reasoning in time. Please re-ask."
    log_event("operator_message", {"text": user_text,
                                   "reply": reply, "tool_calls": tool_log,
                                   "warning": "max_iters"})
    return ChatResult(reply=reply, artifacts=artifacts, tool_calls=tool_log)
