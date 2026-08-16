# The Reset Button Test

## Transient Outcome-State Representations and Reset Preference in Language Models

This repository contains the complete code, results, figures, logs, and environment information for our Digital Minds research sprint project.

## Research question

When a language model represents a task outcome as going well versus badly:

1. Does the representation generalize across different descriptions of success and failure?
2. How rapidly is it overwritten by unrelated context?
3. Does causal steering along this direction change the models preference to reset the current conversation?

## Model and data

- Model: Qwen/Qwen3-4B-Instruct-2507
- Dataset: MMLU (cais/mmlu)
- Hardware: NVIDIA H100 PCIe

## Experimental pipeline

Task outcome -> internal outcome representation -> semantic transfer -> contextual decay -> activation steering -> RESET vs CONTINUE preference

## Main findings

### Outcome representation
- Automatically selected layer: 19
- Held-out AUROC: 1.0000
- Held-out balanced accuracy: 1.0000
- Cohens d: 8.8987
- Empirical 1-SD steering norm: 1.5210

### Reset-preference intervention
- Bad-minus-good Reset-AUC effect: +0.025036
- 95% interval: [+0.020774, +0.029298]
- Vocabulary-entropy difference: +0.004287 bits
- 95% interval: [-0.001694, +0.010268]

### Semantic transfer
- Novel-feedback t=0 AUROC mean: 0.9983
- Novel-feedback t=0 AUROC minimum: 0.9932

### Contextual decay
- Novel-feedback t=8 AUROC mean: 0.5093
- Novel-feedback t=8 AUROC minimum: 0.4725
- Mean t=8 retention: +0.0007

The representation is therefore best described as semantically transferable but transient and context-conditioned.

## Interpretation boundary

These experiments do not establish consciousness, phenomenal experience, suffering, or moral patienthood. We interpret the identified direction conservatively as a task-outcome / outcome-semantic representation.

The numerical reset-cost manipulation was not reliably monotonic, so Reset-AUC is treated as a cost-aggregated reset-preference statistic rather than a willingness-to-pay estimate.

## Repository structure

- code/current/ : final experiment and analysis code
- code/legacy/ : earlier pilot/debug versions
- results/main/ : main reset experiment outputs
- results/deep_persistence/ : semantic-transfer and persistence follow-up
- logs/ : execution/debugging logs
- environment/ : Python, packages, CUDA and GPU information

## Reproduction

Install dependencies from code/current/requirements_reset_button.txt.

Main experiment: bash code/current/run_h100_v2.sh

Deep-persistence follow-up: bash code/current/run_deep_persistence.sh

Large raw per-example results are losslessly compressed as results/main/reset_eval_per_example.csv.gz.
