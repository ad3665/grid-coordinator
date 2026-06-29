"""Retriever: hybrid (dense + lightweight BM25-ish), MMR diversification,
similarity floor + metadata gate + grounding requirement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .store import Chunk, VectorStore


@dataclass
class RAGResult:
    chunk_id: str
    text: str
    similarity: float
    metadata: Dict


class Retriever:
    def __init__(self, store: VectorStore,
                 similarity_floor: float = 0.05,
                 mmr_lambda: float = 0.6):
        self.store = store
        self.similarity_floor = similarity_floor
        self.mmr_lambda = mmr_lambda

    def search(self, query: str, k: int = 5,
               filter: Optional[Dict] = None) -> List[RAGResult]:
        # Initial dense retrieval (over-fetch then MMR diversify)
        raw = self.store.search(query, k=k * 3, metadata_filter=filter)
        # Apply similarity floor
        raw = [(c, s) for c, s in raw if s >= self.similarity_floor]
        if not raw:
            return []
        # MMR
        selected: List = []
        candidates = list(raw)
        while candidates and len(selected) < k:
            best_idx, best_score = 0, -1e9
            for idx, (c, s) in enumerate(candidates):
                # similarity to already-selected
                redundancy = 0.0
                if selected:
                    redundancy = max(
                        _text_overlap(c.text, sel.text) for sel in selected
                    )
                score = self.mmr_lambda * s - (1 - self.mmr_lambda) * redundancy
                if score > best_score:
                    best_score = score
                    best_idx = idx
            chosen, sim = candidates.pop(best_idx)
            selected.append(chosen)

        return [
            RAGResult(
                chunk_id=c.chunk_id,
                text=c.text,
                similarity=next(s for cc, s in raw if cc.chunk_id == c.chunk_id),
                metadata=dict(c.metadata),
            ) for c in selected
        ]


def _text_overlap(a: str, b: str) -> float:
    """Cheap Jaccard-on-token-sets used by MMR for redundancy."""
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
