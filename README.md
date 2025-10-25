# DynaLearn

## Overview
DynaLearn is a brain-inspired continual-learning playground that fits in a single Google Colab T4. DistilGPT-2 is augmented with LoRA adapters, diagonal EWC, hippocampal replay via FAISS, and a lightweight neurogenesis policy that grows or prunes skills on demand. The default demo trains sequentially on three tiny text domains while tracking forgetting, replay pressure, and adapter utility.

## Quickstart (Colab)
1. Open `colab/DynaLearn_Colab_Starter.ipynb` in Google Colab (runtime: GPU T4, Python 3.10+).
2. Run **Setup** to install dependencies and prepare the workspace.
3. Execute **Run Demo** to launch `python -m dynalearn.main train --tasks toy_text`. The notebook streams rich logs and stores metrics under `outputs/<timestamp>/eval_log.json`.
4. Inspect the eval log or open the generated JSON in the notebook to review per-task perplexity, EWC penalties, and memory sizes.

## Concepts
- **LoRA Adapters** - Every skill is a LoRA adapter on DistilGPT-2's attention blocks. Basal Ganglia maps tasks to adapters, while Neurogenesis decides when to add or retire adapters.
- **Elastic Weight Consolidation (EWC)** - A diagonal Fisher estimate consolidates recently trained adapters. The penalty activates from the second task onward, reducing catastrophic forgetting.
- **Hippocampal Replay** - Experiences flow into a FAISS episodic memory with reservoir sampling plus lightweight compression. Prefrontal Cortex mixes replay samples with fresh data for continual training.
- **Meta-Controller** - Prefrontal Cortex plans the task curriculum, blends replay ratios, and logs replay pressure. Adapter utility scores drive Neurogenesis decisions.
- **Metrics & Logging** - Each stage records perplexity per task, EWC penalty magnitude, replay-buffer size, and hippocampal capacity. Results live under `outputs/<timestamp>/eval_log.json`.

## Modes: Shared vs Isolated
- `mode: "shared"` (default) reuses a single adapter (`adapter_shared`) across every task. This exposes transfer dynamics and realistic forgetting because all tasks share the same LoRA weights.
- `mode: "isolated"` provisions one adapter per task (the previous behaviour). Forgetting is near zero, making it ideal for ablations and upper-bound comparisons.
- Switch modes in `config/default.yaml` or via CLI overrides, e.g. `python -m dynalearn.main train --config my_cfg.yaml`.

## Replay Mixing with FAISS
- `replay.hippo_priority` controls what fraction of each replay batch originates from FAISS recall, with the remainder drawn from the reservoir buffer.
- Stage logs now include `replay_faiss_k` and `replay_buffer_k` so you can confirm the actual sampling ratio against the configuration.
- Lowering the priority emphasises diverse raw buffer samples; raising it leans on nearest-neighbour recall for tighter rehearsal.

## Commands
- `pip install -e .` - Editable install for local development.
- `python -m dynalearn.main train --tasks toy_text` - Run the continual-learning demo using the default YAML config.
- `python -m dynalearn.main train --config custom.yaml` - Point the CLI at your own configuration (LoRA sizes, replay mix, task definitions, etc.).
- `python -m dynalearn.main eval --log-path outputs/<timestamp>/eval_log.json` - Pretty-print a saved evaluation log.

## Plotting
After any run, generate figures (retention heatmap, BWT/FWT over stages, FAISS ratio):
```bash
python scripts/report_curves.py outputs/$(ls -t outputs | head -1)/eval_log.json
# outputs to reports/retention_heatmap.png, reports/bwt_fwt_curves.png, reports/faiss_ratio.png
```

## Next Steps
1. Swap in your own sequential datasets by extending `src/dynalearn/envs/text_tasks.py` and wiring them through the YAML `tasks` block.
2. Experiment with adapter growth and pruning thresholds in `neurogenesis` to explore utility-driven skill management.
3. Tune replay ratios, hippocampal coreset sizes, or Fisher batch budgets to study the trade-offs between speed, memory, and forgetting.

## Safety & Responsible Use
DynaLearn is a research scaffold, not a production model. The toy corpora are synthetic and safe by design, but if you plug in real-world data ensure proper cleaning, privacy, and bias checks. Continual-learning systems can memorise sensitive inputs; review the repository before deploying with personal or proprietary datasets.
