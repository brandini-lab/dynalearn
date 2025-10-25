# DynaLearn Colab-Readiness QA Report

**Generated:** 2025-10-25T13:07:45.430197

**Verdict:** PASS

---


## Summary

- **Total Checks:** 39
- **Passed:** 38
- **Failed:** 0
- **Warnings:** 1

## Detailed Results


### File exists: configs/qa_shared.yaml
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\configs\qa_shared.yaml

### File exists: configs/qa_isolated.yaml
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\configs\qa_isolated.yaml

### File exists: src/dynalearn/envs/stream_text.py
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\src\dynalearn\envs\stream_text.py

### File exists: src/dynalearn/main.py
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\src\dynalearn\main.py

### File exists: src/dynalearn/brain/neurogenesis.py
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\src\dynalearn\brain\neurogenesis.py

### File exists: src/dynalearn/brain/prefrontal.py
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\src\dynalearn\brain\prefrontal.py

### File exists: scripts/report_curves.py
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\scripts\report_curves.py

### File exists: colab/DynaLearn_Colab_Starter.ipynb
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\colab\DynaLearn_Colab_Starter.ipynb

### File exists: README.md
**Status:** [PASS]
**Evidence:** Found at C:\Users\brand\Downloads\dynalearn\dynalearn\README.md

### configs/qa_shared.yaml: mode = 'shared'
**Status:** [PASS]
**Evidence:** Value: shared

### configs/qa_shared.yaml: has key 'replay.hippo_priority'
**Status:** [PASS]
**Evidence:** Value: 0.62

### configs/qa_shared.yaml: has key 'memory.query_batch_size'
**Status:** [PASS]
**Evidence:** Value: 16

### configs/qa_shared.yaml: has key 'replay.hippo_k'
**Status:** [PASS]
**Evidence:** Value: 5

### configs/qa_shared.yaml: has key 'neurogenesis.add_threshold'
**Status:** [PASS]
**Evidence:** Value: 0.12

### configs/qa_shared.yaml: has key 'neurogenesis.prune_threshold'
**Status:** [PASS]
**Evidence:** Value: 0.03

### configs/qa_shared.yaml: has key 'neurogenesis.cooldown_steps'
**Status:** [PASS]
**Evidence:** Value: 50

### configs/qa_shared.yaml: has key 'prefrontal.ucb_c'
**Status:** [PASS]
**Evidence:** Value: 1.0

### configs/qa_isolated.yaml: mode = 'isolated'
**Status:** [PASS]
**Evidence:** Value: isolated

### shared_toy: EWC penalty nonzero (stage 2+)
**Status:** [PASS]
**Evidence:** Penalties: [2.3701852224652006e-05, 3.459291351859406e-05]

### shared_toy: BWT present
**Status:** [PASS]
**Evidence:** BWT: 70.32959536435519

### shared_toy: FWT present
**Status:** [PASS]
**Evidence:** FWT: 1007.7256988625503

### shared_toy: Stage 1 FAISS ratio
**Status:** [PASS]
**Evidence:** Ratio: 0.617, target: 0.62 ± 0.2

### shared_toy: Stage 2 FAISS ratio
**Status:** [PASS]
**Evidence:** Ratio: 0.617, target: 0.62 ± 0.2

### shared_toy: PFC/UCB selection logged
**Status:** [PASS]
**Evidence:** Found PFC scheduling logs (ucb_scores)

### shared_toy: Neurogenesis utility logged
**Status:** [PASS]
**Evidence:** Found neurogenesis logs

### isolated_toy: BWT present
**Status:** [PASS]
**Evidence:** BWT: 0.0

### isolated_toy: FWT present
**Status:** [PASS]
**Evidence:** FWT: nan

### isolated_toy: Stage 1 FAISS ratio
**Status:** [PASS]
**Evidence:** Ratio: 0.617, target: 0.62 ± 0.2

### isolated_toy: Stage 2 FAISS ratio
**Status:** [PASS]
**Evidence:** Ratio: 0.617, target: 0.62 ± 0.2

### isolated_toy: PFC/UCB selection logged
**Status:** [PASS]
**Evidence:** Found PFC scheduling logs (ucb_scores)

### isolated_toy: Neurogenesis utility logged
**Status:** [PASS]
**Evidence:** Found neurogenesis logs

### Plotting script execution
**Status:** [PASS]
**Evidence:** Generated 3 plot(s): ['bwt_fwt_curves.png', 'faiss_ratio.png', 'retention_heatmap.png']

### Notebook: pip install -e .
**Status:** [PASS]
**Evidence:** Found pip install command

### Notebook: training command
**Status:** [PASS]
**Evidence:** Found training command

### README: modes section
**Status:** [PASS]
**Evidence:** Found keywords: ['shared', 'isolated']

### README: ag news section
**Status:** [PASS]
**Evidence:** Found keywords: ['stream', 'dataset']

### README: faiss section
**Status:** [PASS]
**Evidence:** Found keywords: ['faiss', 'hippo', 'replay']

### README: ucb section
**Status:** [PASS]
**Evidence:** Found keywords: ['prefrontal']

### README: plot section
**Status:** [WARN]
**Evidence:** Missing keywords: ['plot', 'curves', 'visualization']

## Warnings

1. README: plot section: Missing keywords: ['plot', 'curves', 'visualization']

## Recommendation

[PASS] All critical checks passed. Repo is **COLAB-READY**.

Suggested tag: `v0.2`