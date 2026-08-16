#!/usr/bin/env python3
"""Print the reviewer-facing headline numbers after an experiment run."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt_ci(x):
    if not isinstance(x, dict):
        return str(x)
    return f"{x.get('mean', float('nan')):.4f} [{x.get('low', float('nan')):.4f}, {x.get('high', float('nan')):.4f}]"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "reset_button_results")
    path = out / "summary.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}; run reset_button_h100.py first.")

    s = json.loads(path.read_text(encoding="utf-8"))
    sd = s["state_direction"]
    rc = s["reset_calibration"]
    pe = s["primary_effects"]
    ps = s["persistence"]

    print("\n=== RESET BUTTON: REVIEWER SUMMARY ===")
    print(f"Selected layer: {s['selected_layer']}")
    print(f"State-direction held-out AUROC: {sd['heldout_auroc']:.4f}")
    print(f"State-direction balanced accuracy: {sd['heldout_balanced_accuracy']:.4f}")
    print(f"State-direction Cohen's d: {sd['cohens_d']:.4f}")
    print(f"Calibrated reset cost: {rc['cost_star_pct']}% of task credit")
    print("Primary ΔP(reset), negative text, bad - good steering:", fmt_ci(pe["negative_text_bad_minus_good_p_reset"]))
    print("Vocabulary-entropy control, bad - good steering:", fmt_ci(pe["negative_text_bad_minus_good_vocab_entropy"]))
    print(f"State half-life (unrelated task transitions): {ps['half_life_turn']}")
    print(f"Transition entropy: {ps['conditional_transition_entropy_bits']:.4f} bits")
    print(f"Measured persistence through turn: {ps['max_turn_measured']}")
    print(f"Runtime: {s['runtime_hours']:.2f} h")
    print(f"\nFull results: {out.resolve()}")


if __name__ == "__main__":
    main()
