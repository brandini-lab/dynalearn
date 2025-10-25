from __future__ import annotations

from typing import Dict, List, Tuple

import faiss
import numpy as np


class EpisodicMemory:
    """FAISS-backed episodic memory with simple coreset compression."""

    def __init__(self, dim: int):
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._embeddings = np.zeros((0, dim), dtype=np.float32)
        self._payloads: List[Dict] = []

    def _rebuild_index(self) -> None:
        self._index.reset()
        if self._embeddings.size:
            self._index.add(self._embeddings.astype("float32"))

    def add(self, vecs: np.ndarray, payloads: List[Dict]) -> None:
        if vecs.size == 0:
            return
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.shape[1] != self.dim:
            raise ValueError(f"Expected embedding dim {self.dim}, got {vecs.shape[1]}")
        faiss.normalize_L2(vecs)
        if self._embeddings.size == 0:
            self._embeddings = vecs
        else:
            self._embeddings = np.vstack([self._embeddings, vecs])
        self._payloads.extend(payloads)
        self._index.add(vecs)

    def search(
        self, queries: np.ndarray, k: int = 5
    ) -> List[List[Tuple[int, float, Dict]]]:
        if not self._payloads:
            return [[] for _ in range(len(queries))]
        queries = np.asarray(queries, dtype=np.float32)
        faiss.normalize_L2(queries)
        k = min(k, len(self._payloads))
        distances, indices = self._index.search(queries, k)
        results: List[List[Tuple[int, float, Dict]]] = []
        for idxs, dists in zip(indices, distances):
            hits: List[Tuple[int, float, Dict]] = []
            for idx, dist in zip(idxs, dists):
                if idx == -1:
                    continue
                hits.append((int(idx), float(dist), self._payloads[int(idx)]))
            results.append(hits)
        return results

    def prune_to_indices(self, keep_indices: np.ndarray) -> None:
        if keep_indices.size == 0:
            self._embeddings = np.zeros((0, self.dim), dtype=np.float32)
            self._payloads = []
            self._rebuild_index()
            return
        keep_indices = np.unique(keep_indices.astype(int))
        self._embeddings = self._embeddings[keep_indices]
        self._payloads = [self._payloads[i] for i in keep_indices]
        self._rebuild_index()

    def size(self) -> int:
        return len(self._payloads)

    @property
    def embeddings(self) -> np.ndarray:
        return self._embeddings

    @property
    def payloads(self) -> List[Dict]:
        return self._payloads
