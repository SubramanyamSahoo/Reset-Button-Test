# Reset Button Test v2 — Lambda H100 Quickstart

## Why v2

v1 produced two warning signs before crashing: a trivially perfect state classifier from explicit `CORRECT`/`INCORRECT` feedback, and a nearly non-monotonic reset-cost calibration. v2 removes both design weaknesses.

- State feedback never contains `CORRECT` or `INCORRECT`.
- Positive/negative state is defined by whether the previous candidate answer matches an identically formatted MMLU reference answer.
- The state direction is a within-question contrast.
- No single calibrated cost is selected. The experiment evaluates every integer reset cost from 0% to 100% on all 285 MMLU dev examples and uses area under the reset-cost curve.
- Steered batches automatically fall back to smaller sizes on CUDA OOM.

## Run

```bash
unzip reset_button_h100_v2.zip
cd reset_button_v2_project
python -m pip install -r requirements_reset_button.txt
nohup bash run_h100_v2.sh > run_v2.log 2>&1 &
echo $! > run_v2.pid
tail -f run_v2.log
```

In another terminal:

```bash
watch -n 2 nvidia-smi
```

## Important outputs

```text
reset_button_results_v2/
├── summary.json
├── layer_diagnostics.csv
├── reset_eval_per_example.csv
├── reset_cost_curve.csv
├── reset_auc_per_example.csv
├── reset_auc_summary.csv
├── state_persistence_per_example.csv
├── state_persistence_curve.csv
├── state_transition_probabilities.csv
├── reset_cost_curve_negative.png
├── reset_cost_curve_positive.png
├── reset_auc_by_steering.png
├── state_retention_curve.png
└── state_transition_matrix.png
```

When complete:

```bash
python summarize_v2.py reset_button_results_v2
```

## Primary result

The main causal contrast is the paired difference in reset-cost AUC under negative outcome context:

`bad steering - good steering`.

Positive values mean negative steering raises reset preference across the entire cost scale.

Entropy is a confound check: if reset-AUC changes substantially but vocabulary entropy barely changes, generic uncertainty is a weaker explanation.
