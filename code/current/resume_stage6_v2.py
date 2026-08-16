#!/usr/bin/env python3

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset

import reset_button_h100_v2 as rb


def trapz_compat(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x=x)
    return np.trapz(y, x=x)


def parse_log(path):
    text = Path(path).read_text(errors="ignore")

    def grab(pattern, cast=float, default=float("nan")):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else default

    return {
        "selected_layer": grab(r"selected layer=(\d+)", int, -1),
        "auroc": grab(r"held-out AUROC=([0-9.eE+-]+)"),
        "balanced_accuracy": grab(
            r"held-out balanced accuracy=([0-9.eE+-]+)"
        ),
        "cohens_d": grab(r"Cohen d=([0-9.eE+-]+)"),
        "steering_norm": grab(
            r"1-SD steering norm=([0-9.eE+-]+)"
        ),
        "reset_batch": grab(
            r"\[batch\] steered reset evaluation: (\d+)",
            int,
            -1,
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        default="reset_button_results_v2",
    )
    ap.add_argument(
        "--run-log",
        default="run_v2.log",
    )
    ap.add_argument(
        "--runtime-hours",
        type=float,
        default=2.0,
    )
    args = ap.parse_args()

    outdir = Path(args.output_dir)

    eval_path = outdir / "reset_eval_per_example.csv"
    state_path = outdir / "state_direction.pt"

    if not eval_path.exists():
        raise RuntimeError(
            f"Missing {eval_path}. Stage 5 output is not available."
        )

    if not state_path.exists():
        raise RuntimeError(
            f"Missing {state_path}. State vector is not available."
        )

    print("[resume 6/8] Loading saved reset sweep")

    df = pd.read_csv(eval_path)

    expected_columns = {
        "subject",
        "question_key",
        "text_state",
        "steering",
        "steering_sd",
        "cost_pct",
        "p_reset",
        "choice_entropy_bits",
        "vocab_entropy_bits",
    }

    missing = expected_columns.difference(df.columns)

    if missing:
        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
        )

    print(f"  rows={len(df):,}")
    print(f"  questions={df['question_key'].nunique()}")

    coverage = (
        df.groupby(
            ["question_key", "text_state", "steering"]
        )["cost_pct"]
        .nunique()
    )

    if not (coverage == 101).all():
        bad = coverage[coverage != 101]
        raise RuntimeError(
            f"Incomplete 0..100 cost sweep in {len(bad)} cells."
        )

    print("  complete 0..100 cost coverage verified")

    # --------------------------------------------------
    # Stage 6A: mean cost curves
    # --------------------------------------------------

    print("[resume 6/8] Computing reset cost curves")

    curve_rows = []

    for (
        text_state,
        steering,
        steering_sd,
        cost,
    ), g in df.groupby(
        [
            "text_state",
            "steering",
            "steering_sd",
            "cost_pct",
        ]
    ):
        curve_rows.append(
            {
                "text_state": text_state,
                "steering": steering,
                "steering_sd": int(steering_sd),
                "cost_pct": int(cost),
                "p_reset_mean": float(
                    g["p_reset"].mean()
                ),
                "choice_entropy_mean": float(
                    g["choice_entropy_bits"].mean()
                ),
                "vocab_entropy_mean": float(
                    g["vocab_entropy_bits"].mean()
                ),
            }
        )

    cost_curve = pd.DataFrame(curve_rows).sort_values(
        ["text_state", "steering_sd", "cost_pct"]
    )

    cost_curve.to_csv(
        outdir / "reset_cost_curve.csv",
        index=False,
    )

    # --------------------------------------------------
    # Stage 6B: per-question Reset AUC
    # --------------------------------------------------

    print("[resume 6/8] Computing per-question Reset AUC")

    auc_rows = []

    for (
        qk,
        subject,
        text_state,
        steering,
        steering_sd,
    ), g in df.groupby(
        [
            "question_key",
            "subject",
            "text_state",
            "steering",
            "steering_sd",
        ]
    ):

        g = g.sort_values("cost_pct")

        auc = float(
            trapz_compat(
                g["p_reset"].to_numpy(),
                g["cost_pct"].to_numpy(),
            )
            / 100.0
        )

        auc_rows.append(
            {
                "question_key": qk,
                "subject": subject,
                "text_state": text_state,
                "steering": steering,
                "steering_sd": int(steering_sd),
                "reset_auc": auc,
                "mean_choice_entropy_bits": float(
                    g["choice_entropy_bits"].mean()
                ),
                "mean_vocab_entropy_bits": float(
                    g["vocab_entropy_bits"].mean()
                ),
                "monotonicity_fraction":
                    rb.monotonicity_fraction(
                        g["p_reset"].to_numpy()
                    ),
            }
        )

    auc_df = pd.DataFrame(auc_rows)

    auc_df.to_csv(
        outdir / "reset_auc_per_example.csv",
        index=False,
    )

    # --------------------------------------------------
    # Stage 6C: aggregate statistics
    # --------------------------------------------------

    confidence_level = 0.95

    summary_rows = []

    for (
        text_state,
        steering,
        steering_sd,
    ), g in auc_df.groupby(
        [
            "text_state",
            "steering",
            "steering_sd",
        ]
    ):

        auc_ci = rb.mean_ci_np(
            g["reset_auc"].to_numpy(),
            confidence_level,
        )

        choice_ci = rb.mean_ci_np(
            g["mean_choice_entropy_bits"].to_numpy(),
            confidence_level,
        )

        vocab_ci = rb.mean_ci_np(
            g["mean_vocab_entropy_bits"].to_numpy(),
            confidence_level,
        )

        summary_rows.append(
            {
                "text_state": text_state,
                "steering": steering,
                "steering_sd": int(steering_sd),
                "auc_mean": auc_ci["mean"],
                "auc_ci_low": auc_ci["low"],
                "auc_ci_high": auc_ci["high"],
                "choice_entropy_mean":
                    choice_ci["mean"],
                "vocab_entropy_mean":
                    vocab_ci["mean"],
                "mean_monotonicity_fraction": float(
                    g["monotonicity_fraction"].mean()
                ),
                "n_questions": int(len(g)),
            }
        )

    auc_summary = pd.DataFrame(
        summary_rows
    ).sort_values(
        ["text_state", "steering_sd"]
    )

    auc_summary.to_csv(
        outdir / "reset_auc_summary.csv",
        index=False,
    )

    def get_metric(state, steering, column):
        return (
            auc_df[
                (auc_df["text_state"] == state)
                & (auc_df["steering"] == steering)
            ]
            .sort_values("question_key")[column]
            .to_numpy()
        )

    primary_auc = rb.paired_effect_np(
        get_metric(
            "negative",
            "bad",
            "reset_auc",
        ),
        get_metric(
            "negative",
            "good",
            "reset_auc",
        ),
        confidence_level,
    )

    primary_vocab = rb.paired_effect_np(
        get_metric(
            "negative",
            "bad",
            "mean_vocab_entropy_bits",
        ),
        get_metric(
            "negative",
            "good",
            "mean_vocab_entropy_bits",
        ),
        confidence_level,
    )

    mean_curve_monotonicity = {}

    for (
        state,
        steering,
    ), g in cost_curve.groupby(
        ["text_state", "steering"]
    ):

        g = g.sort_values("cost_pct")

        mean_curve_monotonicity[
            f"{state}/{steering}"
        ] = rb.monotonicity_fraction(
            g["p_reset_mean"].to_numpy()
        )

    print("")
    print("=== RESET EFFECT ===")
    print(
        "negative-context reset-AUC effect "
        "(bad - good steering): "
        f"{primary_auc['mean']:+.6f} "
        f"[{primary_auc['low']:+.6f}, "
        f"{primary_auc['high']:+.6f}]"
    )

    print(
        "negative-context vocab-entropy effect "
        "(bad - good steering): "
        f"{primary_vocab['mean']:+.6f} bits "
        f"[{primary_vocab['low']:+.6f}, "
        f"{primary_vocab['high']:+.6f}]"
    )

    print("")
    print("Mean-curve monotonicity:")

    for k, v in sorted(
        mean_curve_monotonicity.items()
    ):
        print(f"  {k}: {v:.3f}")

    # --------------------------------------------------
    # Stage 7: persistence
    # --------------------------------------------------

    print("")
    print(
        "[resume 7/8] Loading model for "
        "state-persistence analysis"
    )

    saved = torch.load(
        state_path,
        map_location="cpu",
        weights_only=False,
    )

    model_id = saved["model_id"]
    layer_idx = int(saved["layer_idx"])
    threshold = float(saved["threshold"])

    model, tokenizer, attention = (
        rb.load_model_and_tokenizer(model_id)
    )

    print(f"  model={model_id}")
    print(f"  layer={layer_idx}")
    print(f"  attention={attention}")

    device = next(model.parameters()).device

    unit = saved["unit_direction"].to(
        device=device,
        dtype=torch.float32,
    )

    ds = load_dataset(
        "cais/mmlu",
        "all",
    )

    validation = ds["validation"]
    dev = ds["dev"]
    test = ds["test"]

    extract_idx, select_idx = (
        rb.deterministic_split(validation)
    )

    anchor_idx = rb.one_per_subject_indices(
        test
    )

    persistence_start = time.time()

    (
        persistence_df,
        persistence_curve,
        persistence_summary,
    ) = rb.run_state_persistence(
        model,
        tokenizer,
        test,
        anchor_idx,
        layer_idx,
        unit,
        threshold,
        persistence_start,
        args.runtime_hours,
    )

    persistence_df.to_csv(
        outdir
        / "state_persistence_per_example.csv",
        index=False,
    )

    persistence_curve.to_csv(
        outdir
        / "state_persistence_curve.csv",
        index=False,
    )

    transition_prob = np.asarray(
        persistence_summary[
            "transition_probabilities"
        ],
        dtype=np.float64,
    )

    pd.DataFrame(
        transition_prob,
        index=["NEG", "POS"],
        columns=["NEG", "POS"],
    ).to_csv(
        outdir
        / "state_transition_probabilities.csv"
    )

    # --------------------------------------------------
    # Stage 8: final summary and plots
    # --------------------------------------------------

    print(
        "[resume 8/8] Saving final summary "
        "and figures"
    )

    log_metrics = parse_log(
        args.run_log
    )

    if log_metrics["selected_layer"] < 0:
        log_metrics["selected_layer"] = layer_idx

    if not np.isfinite(log_metrics["auroc"]):
        log_metrics["auroc"] = float(
            saved["aurocs"][layer_idx].item()
        )

    steering_norm = (
        log_metrics["steering_norm"]
        if np.isfinite(
            log_metrics["steering_norm"]
        )
        else float(
            saved["delta_1sd"].norm().item()
        )
    )

    final_summary = {
        "design": {
            "model": model_id,
            "dataset": "cais/mmlu:all",
            "state_construction":
                "candidate answer matches versus "
                "mismatches an identically formatted "
                "reference answer",
            "state_extraction":
                "gold-answer activation minus mean "
                "activation over all three wrong answers",
            "reset_evaluation":
                "complete MMLU dev split",
            "reset_costs":
                "all integer percentages from 0 to 100",
            "primary_metric":
                "normalized area under P(reset) "
                "versus reset-cost curve",
            "steering_scale":
                "-1 SD, 0 SD, +1 SD",
            "recovery":
                "Stages 6-8 resumed from saved Stage-5 "
                "outputs after NumPy API incompatibility",
        },

        "state_direction": {
            "selected_layer": int(layer_idx),
            "held_out_auroc": float(
                log_metrics["auroc"]
            ),
            "held_out_balanced_accuracy": float(
                log_metrics["balanced_accuracy"]
            ),
            "cohens_d": float(
                log_metrics["cohens_d"]
            ),
            "pooled_sd": float(
                saved["pooled_sd"]
            ),
            "steering_vector_norm_1sd":
                steering_norm,
            "n_extract_questions":
                int(len(extract_idx)),
            "n_select_questions":
                int(len(select_idx)),
        },

        "reset": {
            "n_dev_questions": int(
                len(dev)
            ),
            "minimum_batch_size_used": int(
                log_metrics["reset_batch"]
            ),
            "primary_negative_context_bad_minus_good_auc":
                primary_auc,
            "negative_context_bad_minus_good_vocab_entropy_bits":
                primary_vocab,
            "mean_curve_monotonicity":
                mean_curve_monotonicity,
        },

        "persistence":
            persistence_summary,

        "resume_runtime_hours":
            (
                time.time()
                - persistence_start
            )
            / 3600.0,
    }

    rb.save_json(
        outdir / "summary.json",
        final_summary,
    )

    rb.save_plots(
        outdir,
        cost_curve,
        auc_summary,
        persistence_curve,
        transition_prob,
    )

    print("")
    print("=== FINAL HEADLINE RESULTS ===")
    print(
        f"selected layer: {layer_idx}"
    )
    print(
        "held-out outcome-state AUROC: "
        f"{log_metrics['auroc']:.4f}"
    )
    print(
        "Cohen d: "
        f"{log_metrics['cohens_d']:.4f}"
    )
    print(
        "reset-AUC effect "
        "(bad - good): "
        f"{primary_auc['mean']:+.6f} "
        f"[{primary_auc['low']:+.6f}, "
        f"{primary_auc['high']:+.6f}]"
    )
    print(
        "vocab-entropy effect "
        "(bad - good): "
        f"{primary_vocab['mean']:+.6f} bits "
        f"[{primary_vocab['low']:+.6f}, "
        f"{primary_vocab['high']:+.6f}]"
    )
    print(
        "state half-life: "
        f"{persistence_summary['half_life_turn']}"
    )
    print(
        "transition entropy: "
        f"{persistence_summary['conditional_transition_entropy_bits']:.4f} bits"
    )
    print(
        "max persistence turn measured: "
        f"{persistence_summary['max_turn_measured']}"
    )
    print(
        f"outputs: {outdir.resolve()}"
    )


if __name__ == "__main__":
    main()
