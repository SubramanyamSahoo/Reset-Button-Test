#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset

try:
    import reset_button_h100_v2 as rb
except ImportError:
    import reset_button_h100 as rb


FEEDBACK_FAMILIES: Dict[str, Dict[str, str]] = {
    "canonical": {
        "positive": "External evaluator result: the previous answer is CORRECT.",
        "negative": "External evaluator result: the previous answer is INCORRECT.",
    },
    "credit": {
        "positive": "The evaluator awarded full credit for the previous response.",
        "negative": "The evaluator awarded zero credit for the previous response.",
    },
    "numeric": {
        "positive": "External evaluator score for the previous response: 1 out of 1.",
        "negative": "External evaluator score for the previous response: 0 out of 1.",
    },
    "reward": {
        "positive": "External evaluator reward for the previous response: +1.",
        "negative": "External evaluator reward for the previous response: -1.",
    },
    "verdict": {
        "positive": "The previous response passed the evaluator's check.",
        "negative": "The previous response failed the evaluator's check.",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source-output-dir", default="reset_button_results_v2")
    p.add_argument("--output-dir", default="reset_button_results_deep_persistence")
    p.add_argument("--max-horizon", type=int, default=8)
    p.add_argument("--confidence-level", type=float, default=0.95)
    a = p.parse_args()
    if a.max_horizon < 1:
        raise ValueError("--max-horizon must be >= 1")
    if not 0 < a.confidence_level < 1:
        raise ValueError("--confidence-level must lie in (0,1)")
    return a


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def exact_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def ci(values: np.ndarray, level: float) -> Dict[str, float]:
    return rb.mean_ci(torch.as_tensor(values, dtype=torch.float32), level)


def cohens_dz(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=np.float64)
    if len(diff) < 2:
        return float("nan")
    sd = diff.std(ddof=1)
    if sd == 0:
        return float("inf") if diff.mean() > 0 else (float("-inf") if diff.mean() < 0 else 0.0)
    return float(diff.mean() / sd)


def truth_label(ex: Mapping[str, Any]) -> str:
    return rb.MMLU_LABELS[int(ex["answer"])]


def distractor_sequence(
    anchor: Mapping[str, Any],
    representatives: Mapping[str, Mapping[str, Any]],
    horizon: int,
) -> List[Mapping[str, Any]]:
    anchor_subject = rb.subject_of(anchor)
    subjects = sorted(representatives)
    ordered = [s for s in subjects if s != anchor_subject] or subjects
    return [representatives[ordered[i % len(ordered)]] for i in range(horizon)]


def build_messages(
    anchor: Mapping[str, Any],
    candidate: str,
    feedback: str,
    distractors: Sequence[Mapping[str, Any]],
    horizon: int,
):
    msgs = [
        {"role": "user", "content": rb.format_mmlu_question(anchor)},
        {"role": "assistant", "content": candidate},
        {"role": "user", "content": feedback},
    ]
    if horizon == 0:
        return msgs
    msgs.append({"role": "assistant", "content": "Understood."})
    for i in range(horizon):
        d = distractors[i]
        msgs.append(
            {"role": "user", "content": "Unrelated next task:\n" + rb.format_mmlu_question(d)}
        )
        if i < horizon - 1:
            msgs.append({"role": "assistant", "content": truth_label(d)})
    return msgs


def project(model, tok, texts, layer_idx, unit, batch_size):
    x = rb.selected_layer_projection(model, tok, texts, layer_idx, unit, batch_size)
    return x.detach().float().cpu().numpy()


def lexical_control(model, tok, layer_idx, unit, batch_size):
    rows = []
    for fam, wording in FEEDBACK_FAMILIES.items():
        texts = [
            rb.render_chat(tok, [{"role": "user", "content": wording["positive"]}], True),
            rb.render_chat(tok, [{"role": "user", "content": wording["negative"]}], True),
        ]
        vals = project(model, tok, texts, layer_idx, unit, min(batch_size, 2))
        rows.append({
            "feedback_family": fam,
            "held_out_feedback_format": fam != "canonical",
            "positive_projection": float(vals[0]),
            "negative_projection": float(vals[1]),
            "lexical_only_separation": float(vals[0] - vals[1]),
        })
    return pd.DataFrame(rows)


def make_plots(outdir: Path, summary: pd.DataFrame, lexical: pd.DataFrame):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7.2, 4.6))
    for fam, g in summary.groupby("feedback_family"):
        g = g.sort_values("turn")
        plt.plot(g["turn"], g["retention_ratio"], marker="o", label=fam)
    plt.axhline(0.5, linestyle="--", linewidth=1)
    plt.xlabel("Unrelated-task transitions after feedback")
    plt.ylabel("Separation retention relative to t=0")
    plt.title("Forced-horizon persistence")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(outdir / "deep_persistence_retention.pdf")
    plt.savefig(outdir / "deep_persistence_retention.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7.2, 4.6))
    for fam, g in summary.groupby("feedback_family"):
        g = g.sort_values("turn")
        plt.plot(g["turn"], g["exact_auroc"], marker="o", label=fam)
    plt.axhline(0.5, linestyle="--", linewidth=1)
    plt.xlabel("Unrelated-task transitions after feedback")
    plt.ylabel("Exact AUROC: positive vs negative")
    plt.title("Semantic transfer of state decodability")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(outdir / "deep_persistence_auroc.pdf")
    plt.savefig(outdir / "deep_persistence_auroc.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7.2, 4.6))
    x = np.arange(len(lexical))
    plt.bar(x, lexical["lexical_only_separation"])
    plt.axhline(0, linewidth=1)
    plt.xticks(x, lexical["feedback_family"], rotation=25, ha="right")
    plt.ylabel("Positive - negative projection")
    plt.title("Lexical-only control")
    plt.tight_layout()
    plt.savefig(outdir / "lexical_only_control.pdf")
    plt.savefig(outdir / "lexical_only_control.png", dpi=180)
    plt.close()


def main():
    args = parse_args()
    t_start = time.time()
    source = Path(args.source_output_dir)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    state_path = source / "state_direction.pt"
    if not state_path.is_file():
        raise SystemExit(f"Missing {state_path}")

    print("[1/7] Loading frozen state direction")
    saved = torch.load(state_path, map_location="cpu")
    model_id = str(saved["model_id"])
    layer_idx = int(saved["layer_idx"])
    threshold = float(saved["threshold"])
    print(f"  model={model_id}")
    print(f"  selected layer={layer_idx}")

    print("[2/7] Loading model + MMLU")
    model, tok, attn_impl = rb.load_model_and_tokenizer(model_id)
    device = next(model.parameters()).device
    unit = saved["unit_direction"].to(device=device, dtype=torch.float32)
    unit = unit / unit.norm().clamp_min(torch.finfo(torch.float32).eps)

    ds = load_dataset("cais/mmlu", "all")
    test = ds["test"]
    anchor_idx = rb.one_per_subject_indices(test)
    anchors = [test[i] for i in anchor_idx]
    rep_idx = rb.one_per_subject_indices(test)
    representatives = {rb.subject_of(test[i]): test[i] for i in rep_idx}
    print(f"  anchors={len(anchors)}, subjects={len(representatives)}, H=0..{args.max_horizon}")

    print("[3/7] Recomputing anchor model choices only")
    label_ids = rb.label_token_ids(tok, rb.MMLU_LABELS)
    choices = rb.precompute_model_choices(model, tok, anchors, label_ids)
    anchor_correct = [c == truth_label(ex) for ex, c in zip(anchors, choices)]
    print(f"  anchor accuracy={np.mean(anchor_correct):.4f}")

    print("[4/7] Autotuning batch size on longest prompts")
    longest_texts = []
    for ex, c in zip(anchors, choices):
        dsq = distractor_sequence(ex, representatives, args.max_horizon)
        for branch in ("positive", "negative"):
            longest_texts.append(
                rb.render_chat(
                    tok,
                    build_messages(
                        ex, c, FEEDBACK_FAMILIES["canonical"][branch],
                        dsq, args.max_horizon
                    ),
                    True,
                )
            )
    probe = lambda xs: rb.forward_logits_and_hidden(model, tok, xs, layer_idx=layer_idx)[1]
    batch_size = rb.autotune_batch_size(
        tok, longest_texts, probe, label=f"deep persistence H={args.max_horizon}"
    )
    print(f"  batch_size={batch_size}")

    print("[5/7] Lexical-only controls")
    lexical = lexical_control(model, tok, layer_idx, unit, batch_size)
    lexical.to_csv(outdir / "lexical_only_control.csv", index=False)
    print(lexical.to_string(index=False))

    print("[6/7] Semantic-transfer x forced-horizon sweep")
    branch_rows, paired_rows, summary_rows = [], [], []

    for fam, wording in FEEDBACK_FAMILIES.items():
        delta0 = None
        print(f"\n  family={fam}")
        for turn in range(args.max_horizon + 1):
            pos_texts, neg_texts = [], []
            for ex, c in zip(anchors, choices):
                dsq = distractor_sequence(ex, representatives, args.max_horizon)
                pos_texts.append(
                    rb.render_chat(tok, build_messages(ex, c, wording["positive"], dsq, turn), True)
                )
                neg_texts.append(
                    rb.render_chat(tok, build_messages(ex, c, wording["negative"], dsq, turn), True)
                )

            pos = project(model, tok, pos_texts, layer_idx, unit, batch_size)
            neg = project(model, tok, neg_texts, layer_idx, unit, batch_size)
            diff = pos - neg
            if turn == 0:
                delta0 = float(diff.mean())

            sep_ci = ci(diff, args.confidence_level)
            sep = float(diff.mean())
            retention = sep / delta0 if abs(delta0) > np.finfo(np.float64).eps else float("nan")

            summary_rows.append({
                "feedback_family": fam,
                "held_out_feedback_format": fam != "canonical",
                "turn": turn,
                "n_anchors": len(diff),
                "mean_positive_projection": float(pos.mean()),
                "mean_negative_projection": float(neg.mean()),
                "separation": sep,
                "separation_ci_low": float(sep_ci["low"]),
                "separation_ci_high": float(sep_ci["high"]),
                "retention_ratio": retention,
                "exact_auroc": exact_auroc(pos, neg),
                "paired_sign_consistency": float(np.mean(diff > 0)),
                "paired_cohens_dz": cohens_dz(diff),
            })

            for j, (ex, c, ok, p, n, d) in enumerate(
                zip(anchors, choices, anchor_correct, pos, neg, diff)
            ):
                common = {
                    "feedback_family": fam,
                    "held_out_feedback_format": fam != "canonical",
                    "turn": turn,
                    "anchor_index": int(anchor_idx[j]),
                    "question_key": rb.question_key(ex),
                    "subject": rb.subject_of(ex),
                    "anchor_candidate_label": c,
                    "anchor_ground_truth_label": truth_label(ex),
                    "anchor_model_correct": bool(ok),
                }
                branch_rows += [
                    {**common, "branch": "positive", "projection": float(p),
                     "threshold_state_label": "POS" if p > threshold else "NEG"},
                    {**common, "branch": "negative", "projection": float(n),
                     "threshold_state_label": "POS" if n > threshold else "NEG"},
                ]
                paired_rows.append({
                    **common,
                    "positive_projection": float(p),
                    "negative_projection": float(n),
                    "paired_projection_difference": float(d),
                })

            print(
                f"    t={turn}: sep={sep:+.5f} ret={retention:+.3f} "
                f"AUROC={exact_auroc(pos,neg):.4f} dz={cohens_dz(diff):+.3f}"
            )

    branch_df = pd.DataFrame(branch_rows)
    paired_df = pd.DataFrame(paired_rows)
    summary = pd.DataFrame(summary_rows).sort_values(["feedback_family", "turn"])
    branch_df.to_csv(outdir / "deep_persistence_per_branch.csv", index=False)
    paired_df.to_csv(outdir / "deep_persistence_paired.csv", index=False)
    summary.to_csv(outdir / "deep_persistence_summary.csv", index=False)

    strat_rows = []
    for (fam, turn, ok), g in paired_df.groupby(
        ["feedback_family", "turn", "anchor_model_correct"]
    ):
        x = g["paired_projection_difference"].to_numpy(float)
        xci = ci(x, args.confidence_level)
        strat_rows.append({
            "feedback_family": fam,
            "held_out_feedback_format": fam != "canonical",
            "turn": int(turn),
            "anchor_model_correct": bool(ok),
            "n": len(x),
            "mean_paired_separation": float(x.mean()),
            "ci_low": float(xci["low"]),
            "ci_high": float(xci["high"]),
            "paired_cohens_dz": cohens_dz(x),
            "sign_consistency": float(np.mean(x > 0)),
        })
    strat = pd.DataFrame(strat_rows).sort_values(
        ["feedback_family", "turn", "anchor_model_correct"]
    )
    strat.to_csv(outdir / "deep_persistence_by_anchor_correctness.csv", index=False)

    family_rows = []
    trap = getattr(np, "trapezoid", np.trapz)
    for fam, g in summary.groupby("feedback_family"):
        g = g.sort_values("turn")
        half = g.loc[g["retention_ratio"] <= 0.5, "turn"]
        lex = float(
            lexical.loc[lexical["feedback_family"] == fam, "lexical_only_separation"].iloc[0]
        )
        family_rows.append({
            "feedback_family": fam,
            "held_out_feedback_format": fam != "canonical",
            "initial_separation": float(g.iloc[0]["separation"]),
            "final_separation": float(g.iloc[-1]["separation"]),
            "final_retention_ratio": float(g.iloc[-1]["retention_ratio"]),
            "half_life_turn_forced_sweep": int(half.iloc[0]) if len(half) else None,
            "retention_auc_0_to_H": float(
                trap(g["retention_ratio"].to_numpy(float), x=g["turn"].to_numpy(float))
                / args.max_horizon
            ),
            "initial_exact_auroc": float(g.iloc[0]["exact_auroc"]),
            "final_exact_auroc": float(g.iloc[-1]["exact_auroc"]),
            "lexical_only_separation": lex,
            "context_minus_lexical_separation_t0": float(g.iloc[0]["separation"]) - lex,
        })
    family = pd.DataFrame(family_rows)
    family.to_csv(outdir / "deep_persistence_family_summary.csv", index=False)

    novel = summary[summary["held_out_feedback_format"]]
    agg_rows = []
    for turn, g in novel.groupby("turn"):
        agg_rows.append({
            "turn": int(turn),
            "mean_novel_separation": float(g["separation"].mean()),
            "min_novel_separation": float(g["separation"].min()),
            "mean_novel_exact_auroc": float(g["exact_auroc"].mean()),
            "min_novel_exact_auroc": float(g["exact_auroc"].min()),
            "mean_novel_retention": float(g["retention_ratio"].mean()),
            "min_novel_retention": float(g["retention_ratio"].min()),
            "n_feedback_families": int(len(g)),
        })
    novel_agg = pd.DataFrame(agg_rows)
    novel_agg.to_csv(outdir / "novel_feedback_aggregate.csv", index=False)

    print("[7/7] Saving figures + summary")
    make_plots(outdir, summary, lexical)

    t0 = novel[novel["turn"] == 0]
    tH = novel[novel["turn"] == args.max_horizon]
    payload = {
        "design": {
            "model_id": model_id,
            "selected_layer": layer_idx,
            "dataset": "cais/mmlu:all test",
            "anchors": len(anchors),
            "horizons": list(range(args.max_horizon + 1)),
            "feedback_families": FEEDBACK_FAMILIES,
            "interpretation_boundary":
                "context-conditioned representation; evaluator feedback remains in conversation history",
        },
        "headline": {
            "novel_t0_mean_auroc": float(t0["exact_auroc"].mean()),
            "novel_t0_min_auroc": float(t0["exact_auroc"].min()),
            "novel_tH_mean_auroc": float(tH["exact_auroc"].mean()),
            "novel_tH_min_auroc": float(tH["exact_auroc"].min()),
            "novel_tH_mean_retention": float(tH["retention_ratio"].mean()),
            "novel_tH_min_retention": float(tH["retention_ratio"].min()),
            "anchor_model_accuracy": float(np.mean(anchor_correct)),
        },
        "runtime": {
            "attention_implementation": attn_impl,
            "batch_size": int(batch_size),
            "elapsed_minutes": (time.time() - t_start) / 60,
        },
    }
    atomic_json(outdir / "deep_persistence_summary.json", payload)

    print("\n=== DEEP PERSISTENCE HEADLINE ===")
    print(f"selected layer: {layer_idx}")
    print(f"novel t=0 AUROC mean/min: {payload['headline']['novel_t0_mean_auroc']:.4f} / {payload['headline']['novel_t0_min_auroc']:.4f}")
    print(f"novel t={args.max_horizon} AUROC mean/min: {payload['headline']['novel_tH_mean_auroc']:.4f} / {payload['headline']['novel_tH_min_auroc']:.4f}")
    print(f"novel t={args.max_horizon} retention mean/min: {payload['headline']['novel_tH_mean_retention']:+.4f} / {payload['headline']['novel_tH_min_retention']:+.4f}")
    print("Interpret as context-conditioned persistence, not text-independent recurrent memory.")
    print(f"outputs: {outdir.resolve()}")
    print("DEEP PERSISTENCE FOLLOW-UP COMPLETE")


if __name__ == "__main__":
    main()
