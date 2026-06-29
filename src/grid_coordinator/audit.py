"""Audit log + observability. Every decision, evidence used, and escalation gets a line."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict

_LOG_PATH = os.environ.get("AUDIT_LOG_PATH", "audit_log.jsonl")


def log_event(event_type: str, payload: Dict[str, Any]) -> None:
    line = {
        "ts": time.time(),
        "event": event_type,
        **payload,
    }
    try:
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str) + "\n")
    except OSError:
        pass


def reset_log() -> None:
    try:
        os.remove(_LOG_PATH)
    except FileNotFoundError:
        pass
