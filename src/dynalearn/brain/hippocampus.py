from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..memory.compression import compress_to_coreset
from ..memory.vector_store import EpisodicMemory


class Hippocampus:
    """FAISS episodic memory with optional coreset compression."""

    def __init__(self, dim: int):
        self.mem = EpisodicMemory(dim=dim)

    def encode(self, embeddings: np.ndarray, payloads: List[Dict]) -> None:
        self.mem.add(embeddings, payloads)

    def recall(self, queries: np.ndarray, k: int = 5):
        return self.mem.search(queries, k=k)

    def compress(self, max_entries: int, coreset_k: int) -> None:
        if self.mem.size() <= max_entries:
            return
        embeddings = self.mem.embeddings
        if embeddings.shape[0] <= coreset_k:
            return
        keep = compress_to_coreset(embeddings, k=coreset_k)
        self.mem.prune_to_indices(keep)

    def size(self) -> int:
        return self.mem.size()
