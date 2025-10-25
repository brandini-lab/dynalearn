from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass
class AdapterRecord:
    score: float = 0.0
    uses: int = 0


class Neurogenesis:
    """Utility-driven policy to grow or prune LoRA adapters."""

    def __init__(
        self,
        score_threshold_add: float = 0.15,
        score_threshold_prune: float = 0.05,
        min_uses_to_prune: int = 2,
    ):
        self.add_thr = score_threshold_add
        self.prune_thr = score_threshold_prune
        self.min_uses = min_uses_to_prune
        self._records: Dict[str, AdapterRecord] = {}

    def register(self, adapter_name: str) -> None:
        self._records.setdefault(adapter_name, AdapterRecord())

    def touch(self, adapter_name: str) -> None:
        rec = self._records.setdefault(adapter_name, AdapterRecord())
        rec.uses += 1

    def consider(self, adapter_name: str, score: float) -> Tuple[str, str]:
        rec = self._records.setdefault(adapter_name, AdapterRecord())
        rec.score = score
        action = ""
        if rec.uses == 0 and score >= self.add_thr:
            action = "add"
        elif rec.uses >= self.min_uses and score <= self.prune_thr:
            action = "prune_candidate"
        return (action, adapter_name) if action else ("", adapter_name)

    def prune(self, protected: Iterable[str]) -> List[str]:
        protected = set(protected)
        to_remove = []
        for name, rec in list(self._records.items()):
            if name in protected:
                continue
            if rec.uses >= self.min_uses and rec.score <= self.prune_thr:
                to_remove.append(name)
                del self._records[name]
        return to_remove

    def tracked(self) -> List[str]:
        return list(self._records.keys())
