from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass
class AdapterRecord:
    score: float = 0.0
    uses: int = 0
    utility: float = 0.0
    last_retention_gain: float = 0.0
    replay_contribution: int = 0
    steps_since_add: int = 0


class Neurogenesis:
    """Utility-driven policy to grow or prune LoRA adapters."""

    def __init__(
        self,
        score_threshold_add: float = 0.15,
        score_threshold_prune: float = 0.05,
        min_uses_to_prune: int = 2,
        add_threshold: float = 0.12,
        prune_threshold: float = 0.03,
        cooldown_steps: int = 50,
    ):
        # Legacy params (backward compat)
        self.add_thr = score_threshold_add
        self.prune_thr = score_threshold_prune
        self.min_uses = min_uses_to_prune
        
        # New utility-based params
        self.utility_add_thr = add_threshold
        self.utility_prune_thr = prune_threshold
        self.cooldown = cooldown_steps
        
        self._records: Dict[str, AdapterRecord] = {}
        self._stage = 0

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
    
    def update_retention_gain(
        self, adapter_name: str, retention_gain: float
    ) -> None:
        """Update retention gain (Δ mean perf on past tasks) for an adapter."""
        rec = self._records.setdefault(adapter_name, AdapterRecord())
        rec.last_retention_gain = retention_gain
    
    def update_utilities(self) -> None:
        """
        Compute utility for each adapter:
        utility = retention_gain + usage_frequency + replay_contribution
        """
        self._stage += 1
        for name, rec in self._records.items():
            rec.steps_since_add += 1
            
            # Usage frequency normalized by stage
            usage_freq = rec.uses / max(1, self._stage)
            
            # Replay contribution normalized
            replay_contrib = rec.replay_contribution / max(1, self._stage * 100)
            
            # Combined utility
            rec.utility = (
                rec.last_retention_gain + 
                usage_freq * 0.1 + 
                replay_contrib * 0.05
            )
    
    def consider_utility_based(
        self, adapter_name: str, retention_gain: float
    ) -> Tuple[str, str]:
        """
        Utility-based add/prune decision.
        Returns (action, adapter_name).
        """
        rec = self._records.setdefault(adapter_name, AdapterRecord())
        rec.last_retention_gain = retention_gain
        
        # Update utility
        usage_freq = rec.uses / max(1, self._stage)
        replay_contrib = rec.replay_contribution / max(1, self._stage * 100)
        rec.utility = retention_gain + usage_freq * 0.1 + replay_contrib * 0.05
        
        action = ""
        if rec.utility >= self.utility_add_thr and rec.steps_since_add > self.cooldown:
            action = "add_candidate"
        elif rec.utility <= self.utility_prune_thr and rec.uses >= self.min_uses:
            action = "prune_candidate"
        
        return (action, adapter_name) if action else ("", adapter_name)
    
    def prune_by_utility(self, protected: Iterable[str]) -> List[str]:
        """Prune adapters below utility threshold."""
        protected = set(protected)
        to_remove = []
        for name, rec in list(self._records.items()):
            if name in protected:
                continue
            if rec.utility <= self.utility_prune_thr and rec.uses >= self.min_uses:
                to_remove.append(name)
                del self._records[name]
        return to_remove
    
    def get_utilities(self) -> Dict[str, float]:
        """Return current utilities for all adapters."""
        return {name: rec.utility for name, rec in self._records.items()}
