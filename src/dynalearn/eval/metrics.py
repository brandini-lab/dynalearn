from __future__ import annotations

import math
from typing import Dict, List


def aggregate_perplexities(pp: Dict[str, float]) -> float:
    return sum(pp.values()) / max(1, len(pp))


def compute_bwt_fwt(ppx_table: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Compute forward and backward transfer metrics from perplexity logs.

    Args:
        ppx_table: Ordered mapping {stage_name: {task_name: perplexity}}

    Returns:
        {
            "per_stage": {stage_name: {"bwt": float, "fwt": float}},
            "summary": {"bwt": float, "fwt": float},
        }
    """

    stages: List[str] = list(ppx_table.keys())
    if not stages:
        return {"per_stage": {}, "summary": {"bwt": float("nan"), "fwt": float("nan")}}

    # Convert perplexity to performance (higher is better)
    perf_table: Dict[str, Dict[str, float]] = {}
    for stage, task_scores in ppx_table.items():
        perf_table[stage] = {}
        for task, ppx in task_scores.items():
            if ppx is None or (isinstance(ppx, float) and math.isnan(ppx)):
                perf_table[stage][task] = float("nan")
            else:
                perf_table[stage][task] = -float(ppx)

    # Baseline per task: earliest non-nan performance record
    baseline_perf: Dict[str, float] = {}
    for stage in stages:
        for task, perf in perf_table[stage].items():
            if task not in baseline_perf and not math.isnan(perf):
                baseline_perf[task] = perf

    # Diagonal performance (task evaluated on its own stage)
    diagonal_perf: Dict[str, float] = {}
    for stage in stages:
        perf = perf_table[stage].get(stage)
        if perf is not None and not math.isnan(perf):
            diagonal_perf[stage] = perf

    per_stage_metrics: Dict[str, Dict[str, float]] = {}
    bwt_values: List[float] = []
    fwt_values: List[float] = []

    for idx, stage in enumerate(stages):
        # Backward Transfer: compare to historical optimal (diagonal) values
        bwt_terms: List[float] = []
        for prev_stage in stages[:idx]:
            prev_perf = perf_table[stage].get(prev_stage)
            ref_perf = diagonal_perf.get(prev_stage)
            if prev_perf is None or ref_perf is None:
                continue
            if math.isnan(prev_perf) or math.isnan(ref_perf):
                continue
            bwt_terms.append(prev_perf - ref_perf)
        bwt = sum(bwt_terms) / len(bwt_terms) if bwt_terms else float("nan")

        # Forward Transfer: performance on future tasks compared to baseline
        fwt_terms: List[float] = []
        for future_stage in stages[idx + 1 :]:
            task_perf = perf_table[stage].get(future_stage)
            baseline = baseline_perf.get(future_stage)
            if task_perf is None or baseline is None:
                continue
            if math.isnan(task_perf) or math.isnan(baseline):
                continue
            fwt_terms.append(task_perf - baseline)
        fwt = sum(fwt_terms) / len(fwt_terms) if fwt_terms else float("nan")

        per_stage_metrics[stage] = {"bwt": bwt, "fwt": fwt}
        if not math.isnan(bwt):
            bwt_values.append(bwt)
        if not math.isnan(fwt):
            fwt_values.append(fwt)

    summary = {
        "bwt": sum(bwt_values) / len(bwt_values) if bwt_values else float("nan"),
        "fwt": sum(fwt_values) / len(fwt_values) if fwt_values else float("nan"),
    }

    return {"per_stage": per_stage_metrics, "summary": summary}
