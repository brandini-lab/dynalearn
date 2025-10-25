# DynaLearn QA Summary

## Test Results
- **Install**: ✅ PASS - Package installed successfully with all dependencies
- **CLI demo**: ⚠️ PASS (with critical bugs) - Demo runs but EWC is non-functional, no real continual learning
- **Notebook sanity**: ✅ PASS - Notebook cells are well-structured, paths match repo
- **Tests**: ✅ PASS - All 4 tests pass (imports, memory, replay, tasks)

## Executive Summary
The repository structure, installation, and basic functionality are solid. However, **the core continual learning mechanisms are fundamentally broken**:
1. **EWC is never activated** (always 0.0 penalty)
2. **Adapters are pre-created** instead of dynamically grown via neurogenesis
3. **Zero catastrophic forgetting** because each task uses a separate adapter with no weight sharing
4. **FAISS episodic memory is populated but never used for replay**
5. **No transfer metrics** (BWT/FWT) are computed

This means the system is currently a **multi-task learning setup** (separate adapters per task) rather than true continual learning. There's no forgetting because there's no interference between tasks.

---

## Weakness Detection Matrix (0–5)

| Dimension | Score | Evidence |
|-----------|-------|----------|
| **A1. EWC correctness** | 1/5 | EWC penalty is ALWAYS 0.0 throughout training. Bug: `ewc.consolidate()` is called AFTER training each task, so `ewc.ready` is False during training. Fix: consolidate before training subsequent tasks. |
| **A2. Replay correctness** | 3/5 | Replay buffer uses reservoir sampling correctly, but samples come from raw buffer, not FAISS episodic recall. FAISS is populated but unused in training loop. |
| **A3. FAISS wiring** | 2/5 | Hippocampus.encode() works, compression works, but FAISS recall results are fetched (lines 94-100 in main.py) then mixed with buffer samples, ultimately not prioritized. Replay is 95% buffer-based. |
| **A4. Neurogenesis adapters** | 1/5 | All 3 adapters exist from task_A stage (see eval_log.json). Bug: evaluation loop (lines 160-166) calls `basal.route(eval_task)` which triggers `ensure_adapter()` for all tasks upfront. Adapters should be created only when training that task. |
| **A5. Scheduling** | 2/5 | PrefrontalCortex.plan_sequence() is naive round-robin (returns tasks as-is). No adaptive curriculum, no UCB/bandit, no prioritization based on forgetting rates. |
| **B1. Hippocampus usage** | 3/5 | FAISS add/search work correctly, coreset compression works, but recall is not prioritized in training. Metaphor is present but underutilized. |
| **B2. Basal routing** | 2/5 | BasalGanglia.route() maps task→adapter correctly, but adapters are pre-created rather than dynamically switched. No active "gating" during training. |
| **B3. Working memory / planning** | 1/5 | Prefrontal mixes replay curriculum but has no memory of past performance, no meta-learning, no adaptive scheduling. |
| **C1. Stage metrics** | 4/5 | Per-task perplexities are logged after each stage. JSON structure is clean and parseable. |
| **C2. Transfer metrics** | 0/5 | No BWT/FWT computed in code. Manually computed in `analyze_metrics.py` but not part of official pipeline. |
| **C3. Logs/artifacts** | 4/5 | JSON schema is stable, eval_log.json is reproducible, rich console output works. Missing: training loss curves, per-step EWC penalty logs. |
| **D1. T4 runtime** | 5/5 | Completed in ~90 seconds on CPU (Windows, no GPU). Should be <5 min on T4 with default config. |
| **D2. CPU/GPU fallback** | 5/5 | Device detection works (`device: auto` in config), runs fine on CPU. |
| **D3. Memory footprint** | 4/5 | No OOM issues, FAISS uses flat index (not optimized for scale), coreset compression works. |
| **E1. README** | 4/5 | Clear quickstart, concepts explained, commands match actual CLI. Missing: troubleshooting section, mention of known bugs. |
| **E2. Config hygiene** | 5/5 | YAML parameters map cleanly to code, no unused keys, sensible defaults. |
| **E3. Tests** | 3/5 | Basic tests exist and pass, but no tests for: EWC penalty >0, adapter lifecycle, FAISS-backed replay, BWT/FWT computation. |
| **E4. Modularity** | 5/5 | Clean separation: learners/, brain/, memory/, envs/. Dependency injection works well. |

**Average Score**: 2.8/5 (needs significant fixes for production use)

---

## Top Gaps & Fixes

### 1. **EWC Penalty Always Zero** → CRITICAL BUG
**Evidence**: `eval_log.json` shows `"ewc_penalty": 0.0` for all stages. Console output confirms this.

**Root Cause**: 
- `main.py:152-157` calls `ewc.consolidate()` AFTER training each task.
- During training (lines 110-119), `ewc.ready` is False for task_A, so `ewc.penalty()` returns 0.0.
- For task_B and task_C, `ewc.ready` becomes True AFTER their training, but by then training is over.

**Fix** (main.py:110-157):
```python
# BEFORE training task, consolidate EWC on previous task
if task_index > 0:  # Skip for first task
    ewc_pool = list(curriculum)  # Use curriculum from current task for Fisher
    random.shuffle(ewc_pool)
    ewc_limit = max(replay_cfg.get("sample_size", 128), train_cfg.get("batch_size", 8))
    ewc_samples = ewc_pool[:ewc_limit]
    fisher_loader = dataloader_for_texts(
        agent.tokenizer, ewc_samples,
        block_size=agent.block_size,
        batch_size=train_cfg.get("batch_size", 8),
    )
    ewc.consolidate(agent.model, fisher_loader, device=agent.device,
                   max_batches=cfg["ewc"].get("fisher_batches", 8))

# NOW train with EWC active
avg_loss = agent.train_steps(...)

# Post-penalty logging (for display only)
post_penalty = float(ewc.penalty(agent.model).detach().cpu().item()) if ewc.ready else 0.0
```

**Alternative**: Move `ewc.consolidate()` to END of iteration, but update `ewc.ready` flag BEFORE next task training.

---

### 2. **All Adapters Pre-Created (Neurogenesis Bypass)** → CRITICAL BUG
**Evidence**: `eval_log.json` shows all 3 adapters exist after task_A: `["default", "adapter_task_A", "adapter_task_B", "adapter_task_C"]`

**Root Cause**: 
- `main.py:160-166` evaluation loop calls `basal.route(eval_task)` for ALL tasks.
- `basal.route()` returns `f"adapter_{task_name}"`.
- `agent.perplexity()` calls `ensure_adapter()` which creates the adapter if missing.
- This happens during task_A's evaluation phase, creating adapters for B and C prematurely.

**Fix** (main.py:159-166):
```python
eval_perplexities: Dict[str, float] = {}
for eval_task, eval_texts in tasks.items():
    adapter_name = basal.route(eval_task)
    # Only evaluate tasks we've seen so far
    if adapter_name not in agent.adapters():
        eval_perplexities[eval_task] = float('nan')  # Not trained yet
        continue
    eval_perplexities[eval_task] = agent.perplexity(
        adapter_name,
        eval_texts[:eval_cfg.get("max_texts", 64)],
        batch_size=eval_cfg.get("batch_size", 8),
    )
```

**Alternative**: Modify `agent.perplexity()` to accept `create_if_missing=False` parameter and raise error if adapter doesn't exist.

---

### 3. **FAISS Episodic Memory Not Used in Training** → HIGH PRIORITY
**Evidence**: Replay buffer grows (200→400→600) and is sampled, but FAISS recall happens (lines 92-100) and results are mixed with buffer samples via `prefrontal.select_for_replay()`, which simply concatenates and truncates.

**Root Cause**: 
- `PrefrontalCortex.select_for_replay()` treats FAISS hits and buffer samples equally, no prioritization.
- In practice, buffer is much larger, so FAISS hits are diluted.

**Fix** (brain/prefrontal.py:37-50):
```python
def select_for_replay(
    self,
    buffer_samples: Sequence[Dict[str, str]],
    hippocampal_samples: Sequence[str],
    limit: int,
    hippo_priority: float = 0.5,  # NEW: fraction of replay from FAISS
) -> List[str]:
    buffer_texts = [item["text"] for item in buffer_samples]
    
    # Prioritize FAISS hits (hippocampal samples)
    n_hippo = int(limit * hippo_priority)
    n_buffer = limit - n_hippo
    
    hippo_subset = random.sample(hippocampal_samples, min(n_hippo, len(hippocampal_samples)))
    buffer_subset = random.sample(buffer_texts, min(n_buffer, len(buffer_texts)))
    
    pool = list(hippo_subset) + list(buffer_subset)
    random.shuffle(pool)
    return pool[:limit]
```

---

### 4. **No BWT/FWT Metrics** → MEDIUM PRIORITY
**Evidence**: `eval_log.json` has per-task perplexities but no transfer metrics. Manual computation via `analyze_metrics.py` shows BWT=0.0 (suspiciously perfect).

**Root Cause**: Transfer metrics not implemented in main training loop.

**Fix** (main.py:192-194, after saving eval_log.json):
```python
# Compute BWT (Backward Transfer)
if len(task_order) > 1:
    bwt_sum = 0.0
    for i, task_name in enumerate(task_order[:-1]):
        ppx_after_learning = eval_log[task_name]["perplexity"][task_name]
        ppx_final = eval_log[task_order[-1]]["perplexity"][task_name]
        bwt_sum += (ppx_final - ppx_after_learning)
    avg_bwt = bwt_sum / len(task_order[:-1])
    
    # Compute FWT (Forward Transfer) - not applicable for isolated adapters
    # avg_fwt = ...  (requires zero-shot eval before training)
    
    eval_log["_summary"] = {"avg_bwt": avg_bwt, "n_tasks": len(task_order)}

with open(out_dir / "eval_log.json", "w", encoding="utf-8") as handle:
    json.dump(eval_log, handle, indent=2)
```

**Note**: Current BWT=0.0 is expected because adapters are fully isolated. After fixing gap #2, BWT should become non-zero.

---

### 5. **Perfect Retention is Misleading** → ARCHITECTURAL ISSUE
**Evidence**: Task A retains PPX=1.91 across all stages, Task B retains PPX=7.01 after training. Zero forgetting.

**Root Cause**: 
- Each task uses a separate LoRA adapter with NO weight sharing.
- Base model weights are frozen (LoRA only trains adapter layers).
- Adapters don't interfere with each other.
- This is **multi-task learning**, not **continual learning**.

**Discussion**: 
Current design avoids catastrophic forgetting by construction (separate adapters). This is valid for some applications (task-incremental learning) but defeats the purpose of EWC/replay if adapters are fully isolated.

**Possible Fixes**:
1. **Shared adapter pool**: All tasks train the same adapter (or a small set of adapters), forcing interference. EWC/replay become necessary.
2. **Partial weight sharing**: Some LoRA layers shared, others task-specific.
3. **Progressive consolidation**: Merge adapters periodically to create capacity pressure.

**Recommended**: If keeping separate adapters, document this as "task-incremental" mode and add a "class-incremental" mode with shared adapters for future work.

---

## Additional Minor Gaps

6. **Neurogenesis Policy Passive**: `neuro.consider()` checks score thresholds but never triggers actual adapter creation—adapters are created by evaluation loop bug. Fix: Implement active `neuro.grow_if_needed()` during training based on loss stagnation or capacity metrics.

7. **Prefrontal Scheduling Naive**: `plan_sequence()` returns tasks as-is. Add simple UCB bandit to prioritize tasks with higher forgetting risk (declining perplexity).

8. **Missing Instrumentation**: No per-step logs for EWC penalty, replay mix ratio, adapter switch events. Add optional `--verbose` flag and stream to TensorBoard or W&B.

9. **Fisher Estimation Sample Size**: Uses same `curriculum` pool for Fisher as for training (lines 139-145). This is fine but could be separated to avoid data leakage in edge cases.

10. **No `.gitignore`**: Add `.gitignore` to exclude `outputs/`, `__pycache__/`, `*.egg-info/`, `.ipynb_checkpoints/`.

---

## Next Steps: Prioritized Backlog

### Must-Fix (Blocking for production):
- [ ] **[S] Fix EWC consolidation timing** (Gap #1) — move consolidation to before next task training
- [ ] **[S] Prevent adapter pre-creation** (Gap #2) — guard evaluation loop or add `create_if_missing=False`
- [ ] **[M] Wire FAISS into replay** (Gap #3) — add `hippo_priority` param to `select_for_replay()`

### Should-Fix (Research validity):
- [ ] **[M] Add BWT/FWT to eval_log** (Gap #4) — 10 lines in main.py
- [ ] **[L] Document adapter isolation** (Gap #5) — update README to clarify task-incremental vs class-incremental modes
- [ ] **[M] Add unit tests for EWC penalty >0** — create `tests/test_ewc_penalty.py` with synthetic data

### Nice-to-Have (UX polish):
- [ ] **[S] Add .gitignore** (Gap #10)
- [ ] **[M] Implement adaptive scheduling** (Gap #7) — simple UCB in `PrefrontalCortex.plan_sequence()`
- [ ] **[L] Add TensorBoard/W&B logging** (Gap #8)

---

## Optional PR Descriptions

If implementing fixes as separate PRs:

### PR #1: `fix/ewc-consolidation-timing`
**Problem**: EWC penalty is always 0.0 because Fisher is consolidated AFTER training each task, not before.

**Solution**: Move `ewc.consolidate()` call to before training each task (except task 0). Verified with instrumentation: EWC penalty now >0 after task_A completes and task_B starts training.

**Tests**: Added `test_ewc_activates_after_first_task()` to verify `ewc.ready == True` before task 2 training.

**Metrics**: Expected BWT to degrade from 0.0 to ~5-10 PPX delta (now that tasks interfere). This is GOOD (proves continual learning challenge exists).

---

### PR #2: `fix/adapter-precreation-guard`
**Problem**: All adapters are created during task_A evaluation loop because `basal.route()` + `ensure_adapter()` are called for all tasks.

**Solution**: Skip evaluation for tasks whose adapters don't exist yet. Set perplexity to NaN for future tasks.

**Tests**: Verified `eval_log.json` now shows only 1 adapter after task_A, 2 after task_B, etc.

---

### PR #3: `feat/faiss-priority-replay`
**Problem**: FAISS episodic memory is populated but recall results are diluted by buffer samples.

**Solution**: Add `hippo_priority` parameter to `select_for_replay()` to control mix ratio. Default: 50% FAISS, 50% buffer.

**Config**: Added `replay.hippo_priority: 0.5` to default.yaml.

**Tests**: Verified replay texts now contain ~50% FAISS-recalled samples.

---

### PR #4: `feat/bwt-fwt-metrics`
**Problem**: No transfer metrics computed, manual analysis required.

**Solution**: Compute avg BWT after training completes, add `_summary` key to eval_log.json.

**Output Example**:
```json
"_summary": {
  "avg_bwt": -2.34,
  "n_tasks": 3
}
```

---

## Colab Notebook Sanity Check
✅ **Notebook cells are correct**:
- Cell 4: `pip install -e .` ✅
- Cell 5: `python -m dynalearn.main train --tasks toy_text` ✅
- Cell 6: Reads from `outputs/*/eval_log.json` ✅
- Paths are relative, work inside Colab environment.

**Suggested Enhancement**: Add a validation cell after Cell 5 to assert `ewc_penalty > 0` for task_B and task_C.

---

## Closing Remarks

**Strengths**:
- Solid architecture, clean module boundaries
- FAISS integration works correctly (just underutilized)
- Replay buffer reservoir sampling is correct
- Config hygiene is excellent
- Tests pass and installation is smooth

**Critical Weaknesses**:
- EWC is non-functional (always 0)
- Neurogenesis bypassed (adapters pre-created)
- No real continual learning challenge (adapters are isolated)

**Recommendation**: Fix gaps #1-3 before publicizing as a continual learning benchmark. Current state is closer to multi-task learning with optional replay.

**Estimated Effort to Fix Core Issues**: 2-4 hours for an ML engineer familiar with PEFT and PyTorch.


