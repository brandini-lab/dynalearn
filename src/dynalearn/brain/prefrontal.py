from __future__ import annotations

import random
from typing import Dict, Iterable, List, Sequence


class PrefrontalCortex:
    """Simple meta-controller coordinating scheduling and replay mixture."""

    def __init__(self, replay_ratio: float = 0.3, hippo_priority: float = 0.5):
        self.history: List[str] = []
        self.replay_ratio = replay_ratio
        self.hippo_priority = min(max(hippo_priority, 0.0), 1.0)
        self.last_replay_mix: Dict[str, int] = {"hippocampus": 0, "buffer": 0}

    def plan_sequence(self, tasks: Sequence[str]) -> List[str]:
        ordered = list(tasks)
        self.history.extend(ordered)
        return ordered

    def mix_curriculum(
        self,
        new_texts: Sequence[str],
        replay_texts: Sequence[str],
    ) -> List[str]:
        new_texts = list(new_texts)
        replay_texts = list(replay_texts)
        if not replay_texts:
            random.shuffle(new_texts)
            return new_texts

        desired_replay = int(len(new_texts) * self.replay_ratio)
        desired_replay = max(desired_replay, min(len(replay_texts), len(new_texts)))
        replay_subset = random.sample(replay_texts, min(desired_replay, len(replay_texts)))
        curriculum = list(new_texts) + replay_subset
        random.shuffle(curriculum)
        return curriculum

    def select_for_replay(
        self,
        buffer_samples: Sequence[Dict[str, str]],
        hippocampal_samples: Sequence[str],
        limit: int,
    ) -> List[str]:
        buffer_pool = [item["text"] for item in buffer_samples]
        hippo_pool = list(hippocampal_samples)

        if limit <= 0:
            combined = buffer_pool + hippo_pool
            random.shuffle(combined)
            hippo_take = len(hippo_pool)
            buffer_take = len(buffer_pool)
            self.last_replay_mix = {"hippocampus": hippo_take, "buffer": buffer_take}
            return combined

        hippo_target = int(limit * self.hippo_priority)
        hippo_take = min(len(hippo_pool), hippo_target)
        buffer_take = min(len(buffer_pool), limit - hippo_take)

        remaining = limit - (hippo_take + buffer_take)
        if remaining > 0:
            extra_buffer = min(len(buffer_pool) - buffer_take, remaining)
            buffer_take += extra_buffer
            remaining -= extra_buffer
        if remaining > 0:
            hippo_take += min(len(hippo_pool) - hippo_take, remaining)

        if hippo_take > 0:
            hippo_selected = random.sample(hippo_pool, hippo_take)
        else:
            hippo_selected = []
        if buffer_take > 0:
            buffer_selected = random.sample(buffer_pool, buffer_take)
        else:
            buffer_selected = []

        combined = hippo_selected + buffer_selected
        random.shuffle(combined)
        self.last_replay_mix = {"hippocampus": len(hippo_selected), "buffer": len(buffer_selected)}
        return combined
