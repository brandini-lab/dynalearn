from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence


class PrefrontalCortex:
    """
    Meta-controller with UCB bandit scheduling and replay mixture.
    
    Uses UCB1 to select tasks based on retention performance improvement.
    """

    def __init__(
        self,
        replay_ratio: float = 0.3,
        hippo_priority: float = 0.5,
        ucb_c: float = 1.0,
        use_ucb: bool = True,
    ):
        self.history: List[str] = []
        self.replay_ratio = replay_ratio
        self.hippo_priority = min(max(hippo_priority, 0.0), 1.0)
        self.last_replay_mix: Dict[str, int] = {"hippocampus": 0, "buffer": 0}
        
        # UCB bandit scheduling
        self.use_ucb = use_ucb
        self.ucb_c = ucb_c
        self.task_pulls: Dict[str, int] = {}
        self.task_rewards: Dict[str, float] = {}
        self.total_pulls = 0
        self.last_ucb_scores: Dict[str, float] = {}

    def plan_sequence(self, tasks: Sequence[str]) -> List[str]:
        """
        Plan task sequence. If UCB disabled, returns tasks as-is.
        If UCB enabled, just initializes task tracking (actual selection via select_next_task).
        """
        # Initialize task stats
        for task in tasks:
            if task not in self.task_pulls:
                self.task_pulls[task] = 0
                self.task_rewards[task] = 0.0
        
        if not self.use_ucb:
            # Simple sequential ordering
            ordered = list(tasks)
            self.history.extend(ordered)
            return ordered
        
        # For UCB, we'll select tasks one at a time
        # Return the full list initially (main.py will iterate)
        return list(tasks)
    
    def select_next_task(
        self, available_tasks: Sequence[str], current_stage: int = 0
    ) -> str:
        """
        Select next task using UCB1 bandit algorithm.
        
        UCB1: argmax(mean_reward + c * sqrt(ln(total_pulls) / task_pulls))
        """
        if not self.use_ucb or self.total_pulls == 0:
            # First pull: random selection
            return random.choice(list(available_tasks))
        
        best_task = None
        best_score = float("-inf")
        ucb_scores = {}
        
        for task in available_tasks:
            pulls = self.task_pulls.get(task, 0)
            
            if pulls == 0:
                # Ensure each task is tried at least once
                return task
            
            mean_reward = self.task_rewards[task] / max(1, pulls)
            exploration = self.ucb_c * math.sqrt(
                math.log(self.total_pulls + 1) / pulls
            )
            ucb_score = mean_reward + exploration
            ucb_scores[task] = ucb_score
            
            if ucb_score > best_score:
                best_score = ucb_score
                best_task = task
        
        self.last_ucb_scores = ucb_scores
        return best_task if best_task else random.choice(list(available_tasks))
    
    def update_reward(self, task: str, reward: float) -> None:
        """
        Update reward signal for a task.
        
        Reward = improvement in mean retained performance (BWT-related).
        """
        self.task_pulls[task] = self.task_pulls.get(task, 0) + 1
        self.task_rewards[task] = self.task_rewards.get(task, 0.0) + reward
        self.total_pulls += 1
        self.history.append(task)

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
