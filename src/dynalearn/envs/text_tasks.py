from __future__ import annotations

import random
from typing import Dict, List


def _repeat_until(items, target_len: int) -> List[str]:
    seq = []
    while len(seq) < target_len:
        for item in items:
            if len(seq) >= target_len:
                break
            seq.append(item)
    return seq[:target_len]


def toy_text_tasks(n_per_task: int = 200) -> Dict[str, List[str]]:
    """Three lightweight domains to simulate non-stationary text streams."""
    random.seed(1337)

    groceries = ["apples", "bananas", "oranges", "grapes", "pears", "peaches"]
    stories = [
        f"Alice went to the market and bought {item}."
        for item in _repeat_until(groceries, n_per_task)
    ]

    math_sentences = []
    for a in range(0, 20):
        for b in range(0, 20):
            math_sentences.append(f"Compute {a}+{b} equals {a+b}.")
    math_sentences = _repeat_until(math_sentences, n_per_task)

    hooks = ["la la la", "na na na", "da da da", "boom boom clap", "doo wop"]
    lyrics = [
        f"{random.choice(hooks)} we sing tonight"
        for _ in range(n_per_task)
    ]

    return {"task_A": stories, "task_B": math_sentences, "task_C": lyrics}
