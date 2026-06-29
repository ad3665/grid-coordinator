"""Indexer: pulls runbooks, physics notes, and (live-growing) event log into the store.

For the MVP, runbooks and physics notes are plain text files under data/.
The event log is the simulator's history tuples.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List

from .store import Chunk, VectorStore


def _chunk_text(text: str, target_tokens: int = 400) -> List[str]:
    """Split prose by structural headings or paragraph runs."""
    parts = re.split(r"\n(?=#{1,3} |\n)", text)
    chunks = []
    buf = ""
    for p in parts:
        if len(buf) + len(p) < target_tokens * 4:  # ~4 chars per token estimate
            buf += "\n" + p
        else:
            if buf.strip():
                chunks.append(buf.strip())
            buf = p
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


class Indexer:
    def __init__(self, store: VectorStore):
        self.store = store
        self._chunk_counter = 0

    def _next_id(self, prefix: str) -> str:
        self._chunk_counter += 1
        return f"{prefix}-{self._chunk_counter:05d}"

    def load_runbooks(self, dir_path: str) -> int:
        n = 0
        if not os.path.isdir(dir_path):
            return 0
        for fn in sorted(os.listdir(dir_path)):
            if not fn.endswith(".md"):
                continue
            path = os.path.join(dir_path, fn)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for ch_text in _chunk_text(text):
                self.store.add(Chunk(
                    chunk_id=self._next_id("RB"),
                    text=ch_text,
                    metadata={"source_type": "runbook", "file": fn},
                ))
                n += 1
        return n

    def load_physics_notes(self, dir_path: str) -> int:
        n = 0
        if not os.path.isdir(dir_path):
            return 0
        for fn in sorted(os.listdir(dir_path)):
            if not fn.endswith(".md"):
                continue
            path = os.path.join(dir_path, fn)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for ch_text in _chunk_text(text, target_tokens=200):
                self.store.add(Chunk(
                    chunk_id=self._next_id("PHY"),
                    text=ch_text,
                    metadata={"source_type": "physics", "file": fn},
                ))
                n += 1
        return n

    def load_seed_incidents(self, jsonl_path: str) -> int:
        n = 0
        if not os.path.isfile(jsonl_path):
            return 0
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = (f"Incident on {rec.get('timestamp', '')}: "
                        f"substations={rec.get('substations')}. "
                        f"State: {rec.get('state_summary', '')}. "
                        f"Recommendation: {rec.get('recommendation', '')}. "
                        f"Outcome: {rec.get('outcome', '')}. "
                        f"Reward: {rec.get('reward', '')}. "
                        f"Lesson: {rec.get('lesson', '')}.")
                self.store.add(Chunk(
                    chunk_id=self._next_id("EVT"),
                    text=text,
                    metadata={"source_type": "event_log",
                              "substations": rec.get("substations", []),
                              "timestamp": rec.get("timestamp"),
                              "outcome_class": rec.get("outcome_class", "neutral")},
                ))
                n += 1
        return n

    def index_event(self, rec: Dict) -> None:
        """Add a freshly-observed (state, action, outcome) tuple to the store."""
        text = (f"Live event tick {rec.get('tick')}: "
                f"substations involved={rec.get('substations')}. "
                f"Plan {rec.get('plan')}. Outcome {rec.get('outcome')}. "
                f"Reward {rec.get('reward')}. Lesson {rec.get('lesson', '')}.")
        self.store.add(Chunk(
            chunk_id=self._next_id("EVT"),
            text=text,
            metadata={"source_type": "event_log",
                      "substations": rec.get("substations", []),
                      "tick": rec.get("tick"),
                      "outcome_class": rec.get("outcome_class", "neutral")},
        ))
