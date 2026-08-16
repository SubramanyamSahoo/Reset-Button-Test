# Lambda H100 quickstart

Run these commands after uploading and unzipping this folder on the Lambda instance.

```bash
cd reset_button_project

# Keep the CUDA-enabled PyTorch already installed in the Lambda image.
python -m pip install --upgrade pip
python -m pip install -r requirements_reset_button.txt

# Verify H100/CUDA/BF16/Qwen3-compatible Transformers.
python check_h100.py

# Start the full 5.5-hour-budget experiment and save a log.
nohup bash run_h100.sh > run.log 2>&1 &
echo $! > run.pid

# Watch progress.
tail -f run.log
```

To check whether it is still running:

```bash
ps -p "$(cat run.pid)" -o pid,etime,cmd
nvidia-smi
```

When the run finishes:

```bash
python summarize_results.py reset_button_results
ls -lh reset_button_results
```

The first files to inspect are:

- `reset_button_results/summary.json`
- `reset_button_results/reset_eval_summary.csv`
- `reset_button_results/state_persistence_curve.csv`
- `reset_button_results/state_transition_probabilities.csv`
- `reset_button_results/reset_preference_by_steering.png`
- `reset_button_results/state_retention_curve.png`

The main causal result is:

`summary.json -> primary_effects -> negative_text_bad_minus_good_p_reset`

A positive value means negative-state steering made RESET more attractive than positive-state steering at the independently calibrated reset cost.
