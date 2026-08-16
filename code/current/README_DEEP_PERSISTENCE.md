# Deep persistence follow-up

This is a deadline-sized follow-up to the completed Reset Button experiment.

It reuses `reset_button_results_v2/state_direction.pt` and does **not** rerun
state extraction or the 0..100 reset-cost sweep.

It adds:
1. Four unseen semantic feedback formats with neither `CORRECT` nor `INCORRECT`.
2. A forced persistence sweep over every unrelated-task transition t=0..8,
   rather than stopping at the first <=50% retention crossing.
3. A lexical-only projection control for each feedback family.
4. Stratification by whether the model's original anchor answer was actually correct.

## Run

Put all files in:
`/home/ubuntu/reset_button_v21_project/`

Then:

```bash
cd /home/ubuntu/reset_button_v21_project
chmod +x run_deep_persistence.sh
python -m py_compile deep_persistence_semantic_transfer.py

tmux new-session -d -s reset_deep "bash -lc 'cd /home/ubuntu/reset_button_v21_project && bash run_deep_persistence.sh'"
```

Monitor:

```bash
pgrep -af 'deep_persistence_semantic_transfer.py|run_deep_persistence'
tail -f reset_button_results_deep_persistence/logs/run.log
```

Completion marker:

`DEEP PERSISTENCE FOLLOW-UP COMPLETE`

Upload afterward:
- `deep_persistence_summary.json`
- `deep_persistence_summary.csv`
- `deep_persistence_family_summary.csv`
- `deep_persistence_by_anchor_correctness.csv`
- `lexical_only_control.csv`
- `novel_feedback_aggregate.csv`
- `deep_persistence_retention.pdf`
- `deep_persistence_auroc.pdf`

Interpretation boundary: this is persistence of a **context-conditioned**
outcome-state representation because the evaluator feedback remains in the
conversation history. It is not evidence for a hidden recurrent state that
survives removal of its textual cause.
