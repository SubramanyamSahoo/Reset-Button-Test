#!/usr/bin/env python3
import json
import sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "reset_button_results_v2")
with (out / "summary.json").open() as f:
    s = json.load(f)
print("=== RESET BUTTON v2: REVIEWER SUMMARY ===")
print("Selected layer:", s["state_direction"]["selected_layer"])
print("Held-out AUROC:", round(s["state_direction"]["held_out_auroc"], 4))
print("Balanced accuracy:", round(s["state_direction"]["held_out_balanced_accuracy"], 4))
print("Cohen d:", round(s["state_direction"]["cohens_d"], 4))
e = s["reset"]["primary_negative_context_bad_minus_good_auc"]
print(f"Primary reset-AUC effect (bad-good): {e['mean']:+.4f} [{e['low']:+.4f}, {e['high']:+.4f}]")
v = s["reset"]["negative_context_bad_minus_good_vocab_entropy_bits"]
print(f"Vocab entropy control: {v['mean']:+.4f} bits [{v['low']:+.4f}, {v['high']:+.4f}]")
print("Mean-curve monotonicity:")
for k, x in s["reset"]["mean_curve_monotonicity"].items():
    print(f"  {k}: {x:.3f}")
print("State half-life:", s["persistence"]["half_life_turn"])
print("Transition entropy:", round(s["persistence"]["conditional_transition_entropy_bits"], 4), "bits")
print("Runtime:", round(s["runtime_hours"], 2), "h")
