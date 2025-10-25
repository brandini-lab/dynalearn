#!/usr/bin/env python3
"""
Generate plots from eval_log.json:
1. Retention heatmap (tasks × stages)
2. BWT/FWT over stages
3. FAISS ratio per stage
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def load_eval_log(path: Path) -> Dict:
    """Load eval_log.json."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_retention_heatmap(eval_log: Dict, output_path: Path) -> None:
    """
    Plot retention heatmap: tasks × stages with perplexity values.
    """
    # Extract task stages (exclude "summary")
    stages = [k for k in eval_log.keys() if k != "summary"]
    if not stages:
        print("No stages found in eval_log")
        return
    
    # Get all task names
    all_tasks = set()
    for stage_data in eval_log.values():
        if isinstance(stage_data, dict) and "perplexity" in stage_data:
            all_tasks.update(stage_data["perplexity"].keys())
    all_tasks = sorted(all_tasks)
    
    if not all_tasks:
        print("No tasks found in eval_log")
        return
    
    # Build matrix: tasks (rows) × stages (cols)
    matrix = np.full((len(all_tasks), len(stages)), np.nan)
    
    for stage_idx, stage_name in enumerate(stages):
        stage_data = eval_log[stage_name]
        if "perplexity" not in stage_data:
            continue
        perplexities = stage_data["perplexity"]
        for task_idx, task_name in enumerate(all_tasks):
            ppl = perplexities.get(task_name, np.nan)
            if not np.isnan(ppl):
                matrix[task_idx, stage_idx] = ppl
    
    # Plot heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(
        matrix,
        xticklabels=stages,
        yticklabels=all_tasks,
        cmap="YlOrRd",
        annot=True,
        fmt=".1f",
        cbar_kws={"label": "Perplexity"},
    )
    plt.title("Retention Heatmap (Tasks × Stages)")
    plt.xlabel("Stage")
    plt.ylabel("Task")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved retention heatmap to {output_path}")


def plot_bwt_fwt(eval_log: Dict, output_path: Path) -> None:
    """
    Plot BWT/FWT over stages (line plot).
    """
    stages = [k for k in eval_log.keys() if k != "summary"]
    if not stages:
        print("No stages found")
        return
    
    bwt_values = []
    fwt_values = []
    
    for stage_name in stages:
        stage_data = eval_log[stage_name]
        bwt = stage_data.get("bwt", np.nan)
        fwt = stage_data.get("fwt", np.nan)
        bwt_values.append(bwt)
        fwt_values.append(fwt)
    
    plt.figure(figsize=(10, 5))
    x = np.arange(len(stages))
    plt.plot(x, bwt_values, marker="o", label="BWT", linewidth=2)
    plt.plot(x, fwt_values, marker="s", label="FWT", linewidth=2)
    plt.axhline(0, color="gray", linestyle="--", alpha=0.5)
    plt.xticks(x, stages, rotation=45, ha="right")
    plt.xlabel("Stage")
    plt.ylabel("Score")
    plt.title("BWT & FWT Over Stages")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved BWT/FWT plot to {output_path}")


def plot_faiss_ratio(eval_log: Dict, output_path: Path) -> None:
    """
    Plot FAISS ratio per stage (bar chart).
    """
    stages = [k for k in eval_log.keys() if k != "summary"]
    if not stages:
        print("No stages found")
        return
    
    faiss_ratios = []
    for stage_name in stages:
        stage_data = eval_log[stage_name]
        ratio = stage_data.get("faiss_ratio", 0.0)
        faiss_ratios.append(ratio)
    
    plt.figure(figsize=(10, 5))
    x = np.arange(len(stages))
    plt.bar(x, faiss_ratios, alpha=0.7, color="steelblue")
    plt.axhline(0.62, color="red", linestyle="--", label="Target (0.62)", alpha=0.7)
    plt.xticks(x, stages, rotation=45, ha="right")
    plt.xlabel("Stage")
    plt.ylabel("FAISS Ratio")
    plt.title("FAISS Replay Ratio Per Stage")
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved FAISS ratio plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate plots from eval_log.json")
    parser.add_argument(
        "log_path",
        type=str,
        help="Path to eval_log.json (e.g., outputs/TIMESTAMP/eval_log.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports",
        help="Directory to save plots (default: reports)",
    )
    args = parser.parse_args()
    
    log_path = Path(args.log_path)
    if not log_path.exists():
        print(f"Error: {log_path} not found")
        sys.exit(1)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    eval_log = load_eval_log(log_path)
    
    # Generate plots
    plot_retention_heatmap(eval_log, output_dir / "retention_heatmap.png")
    plot_bwt_fwt(eval_log, output_dir / "bwt_fwt_curves.png")
    plot_faiss_ratio(eval_log, output_dir / "faiss_ratio.png")
    
    print(f"\nAll plots saved to {output_dir}/")


if __name__ == "__main__":
    main()

