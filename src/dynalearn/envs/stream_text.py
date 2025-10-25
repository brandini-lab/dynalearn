from __future__ import annotations

import os
from typing import Dict, List

# Support persistent HF cache for Colab (Google Drive)
CACHE_DIR = os.getenv("HF_DATASETS_CACHE", os.path.expanduser("~/.cache/huggingface/datasets"))


def stream_text_tasks(n_per_task: int = 500) -> Dict[str, List[str]]:
    """
    Sequential tasks from AG News dataset (domain-shifted text streams).
    
    AG News has 4 classes:
    - 0: World
    - 1: Sports
    - 2: Business
    - 3: Sci/Tech
    
    We create 3 sequential tasks by grouping classes:
    - task_A: World news
    - task_B: Sports + Business (mixed domain)
    - task_C: Sci/Tech
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets library required for stream_text. "
            "Install with: pip install datasets"
        )
    
    # Load AG News dataset with persistent cache
    dataset = load_dataset("ag_news", split="train", cache_dir=CACHE_DIR)
    
    # Group by label
    world_texts = []
    sports_texts = []
    business_texts = []
    scitech_texts = []
    
    for item in dataset:
        text = item["text"]
        label = item["label"]
        
        if label == 0:  # World
            world_texts.append(text)
        elif label == 1:  # Sports
            sports_texts.append(text)
        elif label == 2:  # Business
            business_texts.append(text)
        elif label == 3:  # Sci/Tech
            scitech_texts.append(text)
    
    # Cap to n_per_task (T4-safe)
    task_a = world_texts[:n_per_task]
    task_b = (sports_texts + business_texts)[: n_per_task]
    task_c = scitech_texts[:n_per_task]
    
    return {
        "task_A": task_a,
        "task_B": task_b,
        "task_C": task_c,
    }

