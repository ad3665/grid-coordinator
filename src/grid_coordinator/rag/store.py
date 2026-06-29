"""TF-IDF + cosine similarity vector store. Light dependency; swap in
sentence-transformers + FAISS for production."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: Dict


class VectorStore:
    def __init__(self):
        self._chunks: List[Chunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    def add(self, chunk: Chunk) -> None:
        self._chunks.append(chunk)

    def add_many(self, chunks: List[Chunk]) -> None:
        self._chunks.extend(chunks)

    def build(self) -> None:
        if not self._chunks:
            return
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform([c.text for c in self._chunks])

    def search(self, query: str, k: int = 5, metadata_filter: Optional[Dict] = None
               ) -> List[tuple]:
        """Returns list of (Chunk, similarity_score) sorted desc."""
        if self._vectorizer is None or self._matrix is None:
            return []
        # Pre-filter by metadata
        if metadata_filter:
            mask = []
            for c in self._chunks:
                ok = True
                for mk, mv in metadata_filter.items():
                    val = c.metadata.get(mk)
                    if isinstance(mv, (list, set, tuple)):
                        if val not in mv:
                            ok = False
                            break
                    elif val != mv:
                        ok = False
                        break
                mask.append(ok)
            if not any(mask):
                return []
            idxs = [i for i, ok in enumerate(mask) if ok]
        else:
            idxs = list(range(len(self._chunks)))

        qv = self._vectorizer.transform([query])
        sims = cosine_similarity(qv, self._matrix[idxs]).flatten()
        ranked = sorted(zip(idxs, sims), key=lambda x: -x[1])[:k]
        return [(self._chunks[i], float(s)) for i, s in ranked]

    def __len__(self) -> int:
        return len(self._chunks)
