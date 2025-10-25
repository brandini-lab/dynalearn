import random
from typing import Any, Dict, Iterable, List


class ReplayBuffer:
    """Reservoir sampling buffer for experience replay."""

    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self._storage: List[Dict[str, Any]] = []
        self._seen = 0

    def add(self, item: Dict[str, Any]) -> None:
        self._seen += 1
        if len(self._storage) < self.capacity:
            self._storage.append(item)
            return
        idx = random.randint(0, self._seen - 1)
        if idx < self.capacity:
            self._storage[idx] = item

    def add_batch(self, items: Iterable[Dict[str, Any]]) -> None:
        for item in items:
            self.add(item)

    def sample(self, k: int = 64) -> List[Dict[str, Any]]:
        if not self._storage:
            return []
        return random.sample(self._storage, min(k, len(self._storage)))

    def __len__(self) -> int:
        return len(self._storage)
