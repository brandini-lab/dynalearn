#!/usr/bin/env python3
"""
Automated experiment grid runner for DynaLearn.

Sweeps over:
- ewc.lambda_: [0.5, 1.0, 2.0, 4.0]
- replay.hippo_priority: [0.4, 0.6, 0.8]
- train.steps_per_task: [40, 80, 160]
- lora.r: [4, 8, 16]

Logs results to reports/exp_grid.csv.
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


def load_base_config(path: str) -> Dict:
    """Load base config YAML."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_config_variant(
    base_cfg: Dict,
    ewc_lambda: float,
    hippo_priority: float,
    steps_per_task: int,
    lora_r: int,
) -> Dict:
    """Create a config variant with specified hyperparams."""
    cfg = dict(base_cfg)
    cfg["ewc"]["lambda_"] = ewc_lambda
    cfg["replay"]["hippo_priority"] = hippo_priority
    cfg["train"]["steps_per_task"] = steps_per_task
    cfg["lora"]["r"] = lora_r
    return cfg


def run_experiment(
    config_path: str, tasks: str = "toy_text"
) -> Tuple[float, float, float]:
    """
    Run a single experiment and extract metrics.
    
    Returns:
        (abs_bwt, final_avg_ppl, runtime_seconds)
    """
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "dynalearn.main",
                "train",
                "--config",
                config_path,
                "--tasks",
                tasks,
            ],
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min timeout
        )
        
        if result.returncode != 0:
            print(f"  [ERROR] Experiment failed:\n{result.stderr}")
            return float("nan"), float("nan"), float("nan")
        
        # Find output directory from stdout
        lines = result.stdout.strip().split("\n")
        eval_log_path = None
        for line in lines:
            if "Saved eval log to" in line:
                # Extract path
                eval_log_path = line.split("Saved eval log to")[-1].strip()
                break
        
        if not eval_log_path:
            print("  [ERROR] Could not find eval_log path in output")
            return float("nan"), float("nan"), float("nan")
        
        # Load eval_log
        with open(eval_log_path, "r", encoding="utf-8") as f:
            eval_log = json.load(f)
        
        # Extract metrics
        summary = eval_log.get("summary", {})
        abs_bwt = abs(summary.get("bwt", float("nan")))
        
        # Compute final avg perplexity
        stages = [k for k in eval_log.keys() if k != "summary"]
        if stages:
            last_stage = stages[-1]
            perplexities = eval_log[last_stage].get("perplexity", {})
            valid_ppls = [p for p in perplexities.values() if not (p != p)]  # filter NaN
            final_avg_ppl = sum(valid_ppls) / len(valid_ppls) if valid_ppls else float("nan")
        else:
            final_avg_ppl = float("nan")
        
        runtime = time.time() - start_time
        return abs_bwt, final_avg_ppl, runtime
    
    except subprocess.TimeoutExpired:
        print("  [ERROR] Experiment timed out")
        return float("nan"), float("nan"), float("nan")
    except Exception as e:
        print(f"  [ERROR] Exception: {e}")
        return float("nan"), float("nan"), float("nan")


def main():
    parser = argparse.ArgumentParser(description="Run experiment grid")
    parser.add_argument(
        "--base-config",
        type=str,
        default="src/dynalearn/config/default.yaml",
        help="Base config to modify",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="toy_text",
        help="Task curriculum (default: toy_text)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/exp_grid.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--ewc-lambda",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 4.0],
        help="EWC lambda values to sweep",
    )
    parser.add_argument(
        "--hippo-priority",
        type=float,
        nargs="+",
        default=[0.4, 0.6, 0.8],
        help="Hippocampus priority values to sweep",
    )
    parser.add_argument(
        "--steps-per-task",
        type=int,
        nargs="+",
        default=[40, 80, 160],
        help="Steps per task values to sweep",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        nargs="+",
        default=[4, 8, 16],
        help="LoRA r values to sweep",
    )
    args = parser.parse_args()
    
    # Load base config
    base_cfg = load_base_config(args.base_config)
    
    # Build grid
    grid = list(
        product(
            args.ewc_lambda,
            args.hippo_priority,
            args.steps_per_task,
            args.lora_r,
        )
    )
    
    print(f"Running {len(grid)} experiments...")
    
    # Prepare output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if file exists to determine if we need header
    write_header = not output_path.exists()
    
    with open(output_path, "a", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "ewc_lambda",
            "hippo_priority",
            "steps_per_task",
            "lora_r",
            "abs_bwt",
            "final_avg_ppl",
            "runtime_sec",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if write_header:
            writer.writeheader()
        
        for idx, (ewc_lambda, hippo_priority, steps_per_task, lora_r) in enumerate(grid, 1):
            print(
                f"\n[{idx}/{len(grid)}] ewc_λ={ewc_lambda}, "
                f"hippo_priority={hippo_priority}, "
                f"steps={steps_per_task}, "
                f"lora_r={lora_r}"
            )
            
            # Create config variant
            cfg = create_config_variant(
                base_cfg, ewc_lambda, hippo_priority, steps_per_task, lora_r
            )
            
            # Write to temp file
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False, encoding="utf-8"
            ) as tmp_cfg:
                yaml.dump(cfg, tmp_cfg)
                tmp_cfg_path = tmp_cfg.name
            
            # Run experiment
            abs_bwt, final_avg_ppl, runtime = run_experiment(
                tmp_cfg_path, tasks=args.tasks
            )
            
            # Clean up temp file
            Path(tmp_cfg_path).unlink()
            
            # Write result
            writer.writerow(
                {
                    "ewc_lambda": ewc_lambda,
                    "hippo_priority": hippo_priority,
                    "steps_per_task": steps_per_task,
                    "lora_r": lora_r,
                    "abs_bwt": abs_bwt,
                    "final_avg_ppl": final_avg_ppl,
                    "runtime_sec": runtime,
                }
            )
            csvfile.flush()
            
            print(
                f"  → |BWT|={abs_bwt:.4f}, "
                f"final_ppl={final_avg_ppl:.2f}, "
                f"runtime={runtime:.1f}s"
            )
    
    print(f"\nGrid complete! Results saved to {output_path}")


if __name__ == "__main__":
    main()

