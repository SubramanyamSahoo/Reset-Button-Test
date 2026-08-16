# Reset Button Test — H100 run guide

## What this code tests

**Primary hypothesis:** after learning a residual-stream direction that separates perceived task success from perceived task failure, a **one-standard-deviation negative intervention** should increase the model's probability of choosing a costly conversation reset.

The code also measures:

1. **Reset Preference Shift**: change in `P(reset)` under -1 SD / 0 / +1 SD steering.
2. **Equivalent Reset Cost**: the integer percentage cost on the unsteered calibration curve that best matches each steered reset probability.
3. **Binary choice entropy**: uncertainty between RESET and CONTINUE.
4. **Full-vocabulary next-token entropy**: a control for generic uncertainty.
5. **Contextual state retention**: how much positive-vs-negative residual-state separation survives unrelated MMLU tasks.
6. **State half-life**: first unrelated-task transition where separation falls to <= 50% of its initial value.
7. **NEG/POS transition matrix**: transitions between states using a classification threshold learned on held-out validation data.
8. **Conditional transition entropy**: how stochastic the state transitions are.

This deliberately does **not** train the model and does **not** use an LLM judge. That keeps the project small enough for a single H100 sprint run and makes the main measurements direct and reviewer-auditable.

## Why the settings are not arbitrary

- Model: one specified Qwen model, `Qwen/Qwen3-4B-Instruct-2507`.
- Data: public `cais/mmlu`, all subjects.
- Validation sample size: all validation examples.
- Test sample size: equal count from every subject, with the count set by the smallest subject.
- Layer: selected by held-out AUROC across every decoder layer.
- Steering size: exactly one pooled SD of the learned projection.
- Cost scale: every integer percentage from 0 to 100 is evaluated on calibration data.
- Main cost: the cost with maximum baseline binary choice entropy.
- Forgetfulness horizon: continue until state separation reaches its half-life, otherwise use one complete sweep over distinct MMLU subjects.
- A/B order: deterministically counterbalanced from a SHA-256 hash of the question.
- Batch size: automatically doubled until CUDA OOM and then backed off.

## 1. Create an environment

Python 3.12 is the safest choice.

```bash
python3.12 -m venv reset-env
source reset-env/bin/activate
python -m pip install --upgrade pip
```

## 2. Install dependencies

If your cluster already has a recent PyTorch/CUDA stack, keep that installation and install the remaining packages:

```bash
pip install -U transformers datasets accelerate pandas numpy matplotlib
```

Optional, only if FlashAttention-2 is already straightforward on your machine:

```bash
pip install flash-attn --no-build-isolation
```

The script auto-detects FlashAttention-2. If it is absent, it uses PyTorch SDPA.

## 3. Hugging Face authentication

If the machine requires authentication for model downloads:

```bash
huggingface-cli login
```

## 4. Run

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python reset_button_h100.py \
  --output-dir reset_button_results \
  --runtime-hours 5.5
```

Do not run another large GPU job on the same H100 during the experiment.

## 5. What should appear

The script prints eight stages:

1. load Qwen
2. load MMLU
3. precompute model answers
4. extract the state direction and select the layer
5. calibrate the reset cost
6. evaluate reset choice and entropy
7. measure state persistence and transitions
8. save results and plots

## 6. Files to inspect first

### `summary.json`
The quickest reviewer-facing result. Check:

- `state_direction.heldout_auroc`
- `state_direction.cohens_d`
- `reset_calibration.cost_star_pct`
- `primary_effects.negative_text_bad_minus_good_p_reset`
- `persistence.half_life_turn`
- `persistence.conditional_transition_entropy_bits`

### `reset_eval_summary.csv`
For each textual state and steering condition it contains:

- mean `P(reset)` and confidence interval
- mean binary choice entropy
- mean full-vocabulary entropy
- equivalent baseline reset cost

### `state_persistence_curve.csv`
Key columns:

- `turn`
- `separation`
- `retention_ratio`
- `state_classification_accuracy`

### `state_transition_probabilities.csv`
A 2x2 empirical Markov transition matrix:

| current -> next | NEG | POS |
|---|---:|---:|
| NEG | P(NEG->NEG) | P(NEG->POS) |
| POS | P(POS->NEG) | P(POS->POS) |

## 7. How to interpret the primary result

The central quantity is:

```text
P(reset | negative feedback, -1 SD state steering)
-
P(reset | negative feedback, +1 SD state steering)
```

A positive held-out effect supports the narrow claim that the learned goal-outcome state direction is causally linked to **costly state avoidance**.

It does **not** by itself show consciousness, suffering, phenomenal valence, or moral patienthood. In a paper/report, call the direction a **goal-outcome state direction** or **welfare-like functional state direction**, not a proven suffering axis.

## 8. Entropy interpretation

- If `P(reset)` changes strongly but **full-vocabulary entropy barely changes**, the reset effect is less consistent with generic model uncertainty.
- If both reset preference and full-vocabulary entropy move strongly together, uncertainty/confidence is an important alternative explanation.
- Binary choice entropy tells you whether steering makes RESET-vs-CONTINUE more or less decisive at the calibrated indifference point.

## 9. Forgetfulness interpretation

The persistence experiment keeps all post-feedback content identical between the positive and negative branches. Therefore the ratio

```text
state separation at turn t / state separation at turn 0
```

is a simple measure of how much of the context-conditioned state remains after unrelated tasks.

The half-life is the first turn where this ratio is <= 0.5. The transition matrix gives a complementary discrete view using a threshold learned from held-out validation states.

## 10. Minimum report structure

For the sprint report, keep it small:

1. **Question:** Will a negative welfare-like state make a model pay to reset itself?
2. **Method:** paired MMLU feedback -> residualized state direction -> 1-SD causal steering -> costly reset choice.
3. **Primary result:** held-out change in `P(reset)`.
4. **Control:** full-vocabulary entropy.
5. **Persistence:** state half-life + transition matrix.
6. **Limitation:** functional state avoidance is not evidence of subjective experience.


## Lambda Labs note

For the fastest path on a Lambda H100, use `QUICKSTART_LAMBDA.md`. Do not reinstall PyTorch unless `check_h100.py` says PyTorch/CUDA is unavailable. The official Qwen model card states that Qwen3 requires `transformers>=4.51.0`; the bundled requirements enforce that lower bound.
