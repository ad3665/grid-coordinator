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
from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..audit import log_event
from ..llm import chat
from ..tools import TOOL_DESCRIPTIONS, run_tool, ToolResult


SYSTEM_PROMPT = (
    "You are the Operator Chatbot for a multi-agent grid coordinator over 20 "
    "substations (S01..S20). Your ONLY source of truth is the tool results "
    "provided to you. You MUST follow these rules without exception:\n"
    "\n"
    "1. NEVER invent numbers, substation names, or facts. If a number does not "
    "   appear in a tool result, do not state it. If the user asks about state "
    "   you have not queried, call the appropriate tool first.\n"
    "2. If a tool result says 'total_at_risk: 0' or returns an empty list, then "
    "   NO substations are at risk. Do NOT claim any substation is at risk in that "
    "   case. Reply with 'No substations are currently flagged at risk.'\n"
    "3. If a tool result includes a 'limitation' or 'note' field (e.g., the user "
    "   asked for 10000 ticks but only 553 exist), you MUST surface that limitation "
    "   to the operator. Do NOT claim you returned more than the tool actually did.\n"
    "4. Quote numbers from tool results verbatim. Do not round or paraphrase them.\n"
    "5. Be concise (1-4 sentences). When a plot is attached, briefly describe what "
    "   it shows based on what the tool result claims, without inventing trends.\n"
    "6. If you are uncertain or the tool returned no useful data, say so explicitly. "
    "   Never bluff.\n"
    "\n"
    + TOOL_DESCRIPTIONS
)


MAX_ITERS = 4


@dataclass
class ChatResult:
    reply: str
    artifacts: List[Dict] = field(default_factory=list)
    tool_calls: List[Dict] = field(default_factory=list)


def _try_parse_tool_call(text: str) -> Dict | None:
    """If the LLM emitted a JSON tool-call, parse it. Otherwise None."""
    t = text.strip()
    if t.startswith("```"):
        lines = [l for l in t.split("\n") if not l.startswith("```")]
        t = "\n".join(lines).strip()
    if not t.startswith("{"):
        return None
    try:
        obj = json.loads(t)
        if isinstance(obj, dict) and "tool" in obj and "args" in obj:
            return obj
    except json.JSONDecodeError:
        pass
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
            # Plain-text final answer
            log_event("operator_message", {
                "text": user_text, "reply": raw,
                "tool_calls": tool_log})
            return ChatResult(reply=raw, artifacts=artifacts, tool_calls=tool_log)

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
