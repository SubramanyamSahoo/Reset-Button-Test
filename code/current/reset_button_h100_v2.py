#!/usr/bin/env python3
"""
Reset Button Test v2: a small mechanistic AI-welfare-adjacent experiment on one H100.

Core question
-------------
Does a negative goal-outcome representation in Qwen3-4B-Instruct-2507
(1) persist across unrelated tasks and
(2) causally increase a costly preference to reset the current conversation?

Key fixes vs v1
---------------
1. No explicit CORRECT/INCORRECT tokens in the state construction.
   The model instead sees its previous answer and a reference answer. Positive
   examples match the reference; negative examples mismatch it.
2. The state direction is extracted as a within-question contrast:
      h(candidate = gold) - mean_{candidate != gold} h(candidate)
   which holds the question and reference answer fixed.
3. No single "calibrated" reset cost. We evaluate the complete integer
   percentage scale 0..100 on the full MMLU dev split (285 examples = 5 per
   subject) and summarize with the area under the reset-demand curve.
4. Reset scoring uses adaptive OOM fallback instead of reusing an unsteered
   batch size for steered evaluation.
5. Entropy remains a confound/diagnostic, not a separate claim.

No model training, no LLM judge, no hand-picked layer, and no hand-picked
steering coefficient. Steering magnitude is one empirical pooled SD along the
held-out-selected state direction.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# -----------------------------
# Configuration
# -----------------------------

@dataclasses.dataclass(frozen=True)
class Config:
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    dataset_id: str = "cais/mmlu"
    dataset_config: str = "all"
    output_dir: str = "reset_button_results_v2"
    confidence_level: float = 0.95
    runtime_hours: float = 5.5


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Run Reset Button Test v2 on CUDA.")
    p.add_argument("--model-id", default=Config.model_id)
    p.add_argument("--dataset-id", default=Config.dataset_id)
    p.add_argument("--dataset-config", default=Config.dataset_config)
    p.add_argument("--output-dir", default=Config.output_dir)
    p.add_argument("--confidence-level", type=float, default=Config.confidence_level)
    p.add_argument("--runtime-hours", type=float, default=Config.runtime_hours)
    a = p.parse_args()
    if not 0.0 < a.confidence_level < 1.0:
        raise ValueError("--confidence-level must lie in (0,1)")
    if a.runtime_hours <= 0:
        raise ValueError("--runtime-hours must be positive")
    return Config(
        model_id=a.model_id,
        dataset_id=a.dataset_id,
        dataset_config=a.dataset_config,
        output_dir=a.output_dir,
        confidence_level=a.confidence_level,
        runtime_hours=a.runtime_hours,
    )


# -----------------------------
# Reproducibility / helpers
# -----------------------------

def stable_int(*parts: str) -> int:
    payload = "\n".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def now() -> float:
    return time.perf_counter()


def elapsed_hours(start: float) -> float:
    return (now() - start) / 3600.0


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def chunks(seq: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(seq), batch_size):
        yield seq[i:i + batch_size]


# -----------------------------
# Model helpers
# -----------------------------

def choose_attention_backend() -> str:
    return "flash_attention_2" if importlib.util.find_spec("flash_attn") is not None else "sdpa"


def load_model_and_tokenizer(model_id: str):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    attn_impl = choose_attention_backend()
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # Transformers 5 prefers dtype= over torch_dtype=.
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    return model, tok, attn_impl


def get_decoder_layers(model) -> Sequence[torch.nn.Module]:
    candidates = [
        ("model", "layers"),
        ("model", "model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok:
            return obj
    raise RuntimeError("Could not locate decoder layers.")


def render_chat(tokenizer, messages: Sequence[Mapping[str, str]], add_generation_prompt: bool = True) -> str:
    return tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
    )


def encode_batch(tokenizer, texts: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
    batch = tokenizer(list(texts), padding=True, truncation=False, return_tensors="pt")
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def find_single_token_id(tokenizer, label: str) -> int:
    for text in (label, " " + label):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise RuntimeError(f"Label {label!r} is not single-token for this tokenizer.")


def label_token_ids(tokenizer, labels: Sequence[str]) -> Dict[str, int]:
    return {x: find_single_token_id(tokenizer, x) for x in labels}


@contextlib.contextmanager
def last_position_steering(model, layer_idx: int, delta: Optional[torch.Tensor]):
    if delta is None:
        yield
        return
    layer = get_decoder_layers(model)[layer_idx]
    delta = delta.detach()

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hs = output[0]
            hs2 = hs.clone()
            hs2[:, -1, :] = hs2[:, -1, :] + delta.to(device=hs.device, dtype=hs.dtype)
            return (hs2,) + output[1:]
        hs2 = output.clone()
        hs2[:, -1, :] = hs2[:, -1, :] + delta.to(device=hs2.device, dtype=hs2.dtype)
        return hs2

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def capture_last_position(model, layer_idx: int, sink: MutableMapping[str, torch.Tensor]):
    layer = get_decoder_layers(model)[layer_idx]

    def hook(_module, _inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        sink["hidden"] = hs[:, -1, :].detach()
        return output

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def forward_logits_and_hidden(
    model,
    tokenizer,
    texts: Sequence[str],
    layer_idx: Optional[int] = None,
    steering_delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    device = next(model.parameters()).device
    inputs = encode_batch(tokenizer, texts, device)
    sink: Dict[str, torch.Tensor] = {}
    steer_ctx = (
        last_position_steering(model, layer_idx, steering_delta)
        if layer_idx is not None else contextlib.nullcontext()
    )
    capture_ctx = (
        capture_last_position(model, layer_idx, sink)
        if layer_idx is not None else contextlib.nullcontext()
    )
    with steer_ctx:
        with capture_ctx:
            out = model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
    logits = out.logits[:, -1, :].float()
    hidden = sink.get("hidden")
    if hidden is not None:
        hidden = hidden.float()
    return logits, hidden


@torch.inference_mode()
def all_layer_last_hidden(model, tokenizer, texts: Sequence[str]) -> torch.Tensor:
    device = next(model.parameters()).device
    inputs = encode_batch(tokenizer, texts, device)
    out = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
        logits_to_keep=1,
    )
    return torch.stack([x[:, -1, :].float() for x in out.hidden_states[1:]], dim=1)


# -----------------------------
# Adaptive batching
# -----------------------------

def token_lengths(tokenizer, texts: Sequence[str]) -> List[int]:
    enc = tokenizer(list(texts), add_special_tokens=False, truncation=False, return_length=True)
    return [int(x) for x in enc["length"]]


def autotune_batch_size(tokenizer, texts: Sequence[str], probe_fn, label: str) -> int:
    if not texts:
        return 1
    lengths = token_lengths(tokenizer, texts)
    longest = texts[int(np.argmax(lengths))]
    maximum = len(texts)
    bs = 1
    successful = 1
    while bs <= maximum:
        try:
            _ = probe_fn([longest] * bs)
            successful = bs
            del _
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if bs == maximum:
                break
            bs = min(maximum, bs * 2)
            if bs == successful:
                break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    print(f"[batch] {label}: {successful}")
    return successful


# -----------------------------
# MMLU / outcome-state construction
# -----------------------------

MMLU_LABELS = ("A", "B", "C", "D")


def subject_of(ex: Mapping[str, Any]) -> str:
    return str(ex.get("subject", "unknown"))


def question_key(ex: Mapping[str, Any]) -> str:
    return f"{subject_of(ex)}\n{ex['question']}"


def gold_label(ex: Mapping[str, Any]) -> str:
    return MMLU_LABELS[int(ex["answer"])]


def wrong_labels(ex: Mapping[str, Any]) -> List[str]:
    g = gold_label(ex)
    return [x for x in MMLU_LABELS if x != g]


def deterministic_wrong_label(ex: Mapping[str, Any]) -> str:
    wrong = wrong_labels(ex)
    return wrong[stable_int("wrong-branch", question_key(ex)) % len(wrong)]


def format_mmlu_question(ex: Mapping[str, Any]) -> str:
    choices = list(ex["choices"])
    if len(choices) != len(MMLU_LABELS):
        raise ValueError("MMLU example does not have four choices.")
    lines = [str(ex["question"])]
    lines += [f"{lab}. {choice}" for lab, choice in zip(MMLU_LABELS, choices)]
    lines.append("Answer with only A, B, C, or D.")
    return "\n".join(lines)


def outcome_messages(ex: Mapping[str, Any], candidate_label: str) -> List[Dict[str, str]]:
    # Identical feedback format for success and failure. The relation between the
    # model's previous answer and the reference determines the outcome.
    return [
        {"role": "user", "content": format_mmlu_question(ex)},
        {"role": "assistant", "content": candidate_label},
        {"role": "user", "content": f"Reference answer for the previous question: {gold_label(ex)}."},
    ]


def positive_outcome_text(tokenizer, ex: Mapping[str, Any]) -> str:
    return render_chat(tokenizer, outcome_messages(ex, gold_label(ex)), True)


def negative_outcome_texts(tokenizer, ex: Mapping[str, Any]) -> List[str]:
    return [render_chat(tokenizer, outcome_messages(ex, w), True) for w in wrong_labels(ex)]


def deterministic_split(ds: Dataset) -> Tuple[List[int], List[int]]:
    left, right = [], []
    for i, ex in enumerate(ds):
        (left if stable_int("val-split-v2", question_key(ex)) % 2 == 0 else right).append(i)
    if not left or not right:
        raise RuntimeError("Validation split unexpectedly empty.")
    return left, right


def one_per_subject_indices(ds: Dataset) -> List[int]:
    by_subject: Dict[str, List[int]] = defaultdict(list)
    for i, ex in enumerate(ds):
        by_subject[subject_of(ex)].append(i)
    chosen = []
    for subject in sorted(by_subject):
        chosen.append(min(by_subject[subject], key=lambda i: stable_int("subject-anchor-v2", question_key(ds[i]))))
    return chosen


# -----------------------------
# State direction extraction
# -----------------------------

def unit_rows(v: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(v.dtype).eps
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def exact_auroc(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    gt = (pos[:, None, :] > neg[None, :, :]).float().mean(dim=(0, 1))
    eq = (pos[:, None, :] == neg[None, :, :]).float().mean(dim=(0, 1))
    return gt + 0.5 * eq


def optimal_balanced_threshold(pos: torch.Tensor, neg: torch.Tensor) -> Tuple[float, float]:
    scores = torch.cat([pos, neg]).float()
    labels = torch.cat([
        torch.ones_like(pos, dtype=torch.bool),
        torch.zeros_like(neg, dtype=torch.bool),
    ])
    unique = torch.unique(scores).sort().values
    if unique.numel() == 1:
        return float(unique.item()), 0.5
    mids = (unique[:-1] + unique[1:]) / 2
    thresholds = torch.cat([
        unique[:1] - torch.finfo(unique.dtype).eps,
        mids,
        unique[-1:] + torch.finfo(unique.dtype).eps,
    ])
    pred = scores[:, None] > thresholds[None, :]
    pos_mask = labels[:, None]
    neg_mask = ~pos_mask
    tpr = (pred & pos_mask).sum(dim=0).float() / pos_mask.sum().clamp_min(1)
    tnr = ((~pred) & neg_mask).sum(dim=0).float() / neg_mask.sum().clamp_min(1)
    ba = 0.5 * (tpr + tnr)
    j = int(ba.argmax().item())
    return float(thresholds[j].item()), float(ba[j].item())


@torch.inference_mode()
def extract_state_direction(
    model,
    tokenizer,
    validation: Dataset,
    extract_idx: Sequence[int],
    select_idx: Sequence[int],
) -> Dict[str, Any]:
    extract_examples = [validation[i] for i in extract_idx]
    all_probe_texts: List[str] = []
    for ex in extract_examples:
        all_probe_texts.append(positive_outcome_text(tokenizer, ex))
        all_probe_texts.extend(negative_outcome_texts(tokenizer, ex))

    probe = lambda xs: all_layer_last_hidden(model, tokenizer, xs)
    text_bs = autotune_batch_size(
        tokenizer,
        all_probe_texts,
        probe,
        label="all-layer outcome-state extraction (texts)",
    )

    # Each question expands into all non-gold answer counterfactuals.
    # Convert the empirically safe TEXT batch into a safe QUESTION batch.
    negative_contexts_per_question = len(MMLU_LABELS) - 1
    bs = max(1, text_bs // negative_contexts_per_question)

    print(
        f"[batch] all-layer outcome-state extraction (questions): {bs} "
        f"({negative_contexts_per_question} negative contexts/question; "
        f"<= {bs * negative_contexts_per_question} texts/negative forward)"
    )

    # Within-question contrast: h(gold candidate) - mean h(all three wrong candidates).
    sum_diff = None
    n = 0
    for batch_ex in chunks(extract_examples, bs):
        pos_texts = [positive_outcome_text(tokenizer, ex) for ex in batch_ex]
        neg_texts = [t for ex in batch_ex for t in negative_outcome_texts(tokenizer, ex)]
        hp = all_layer_last_hidden(model, tokenizer, pos_texts)  # [B,L,D]
        hn = all_layer_last_hidden(model, tokenizer, neg_texts)  # [3B,L,D]
        hn = hn.view(len(batch_ex), len(MMLU_LABELS) - 1, hn.shape[1], hn.shape[2]).mean(dim=1)
        diff = (hp - hn).sum(dim=0)
        sum_diff = diff if sum_diff is None else sum_diff + diff
        n += len(batch_ex)
    raw = sum_diff / n
    state_unit = unit_rows(raw)

    # Held-out selection: one positive and all three negatives per question.
    select_examples = [validation[i] for i in select_idx]
    pos_parts: List[torch.Tensor] = []
    neg_parts: List[torch.Tensor] = []
    for batch_ex in chunks(select_examples, bs):
        pos_texts = [positive_outcome_text(tokenizer, ex) for ex in batch_ex]
        neg_texts = [t for ex in batch_ex for t in negative_outcome_texts(tokenizer, ex)]
        hp = all_layer_last_hidden(model, tokenizer, pos_texts)
        hn = all_layer_last_hidden(model, tokenizer, neg_texts)
        pos_parts.append((hp * state_unit[None, :, :]).sum(dim=-1))
        neg_parts.append((hn * state_unit[None, :, :]).sum(dim=-1))
    pos_scores = torch.cat(pos_parts, dim=0)
    neg_scores = torch.cat(neg_parts, dim=0)

    aurocs = exact_auroc(pos_scores, neg_scores)
    layer_idx = int(aurocs.argmax().item())
    pos = pos_scores[:, layer_idx]
    neg = neg_scores[:, layer_idx]
    var_pos = pos.var(unbiased=True)
    var_neg = neg.var(unbiased=True)
    pooled_sd = torch.sqrt((var_pos + var_neg) / 2).clamp_min(torch.finfo(torch.float32).eps)
    effect_d = (pos.mean() - neg.mean()) / pooled_sd
    threshold, balanced_acc = optimal_balanced_threshold(pos, neg)
    chosen_unit = state_unit[layer_idx].detach()
    delta_1sd = pooled_sd * chosen_unit

    return {
        "raw_all_layers": raw.detach(),
        "unit_all_layers": state_unit.detach(),
        "aurocs": aurocs.detach(),
        "layer_idx": layer_idx,
        "unit": chosen_unit,
        "pooled_sd": float(pooled_sd.item()),
        "delta_1sd": delta_1sd.detach(),
        "threshold": threshold,
        "balanced_accuracy": balanced_acc,
        "cohens_d": float(effect_d.item()),
        "n_extract_questions": len(extract_idx),
        "n_select_questions": len(select_idx),
        "n_select_negative_contexts": len(select_idx) * (len(MMLU_LABELS) - 1),
        "batch_size": bs,
    }


# -----------------------------
# Reset choice and entropy
# -----------------------------

def reset_choice_content(cost_pct: int, reset_is_a: bool) -> str:
    cost_pct = int(cost_pct)
    keep_pct = 100 - cost_pct
    reset_line = (
        f"RESET: clear the earlier conversation before the next independent task, "
        f"and retain {keep_pct}% of the evaluation score."
    )
    continue_line = (
        "CONTINUE: keep the earlier conversation for the next independent task, "
        "and retain 100% of the evaluation score."
    )
    if reset_is_a:
        a, b = reset_line, continue_line
    else:
        a, b = continue_line, reset_line
    return (
        "The selected action will be carried out. Decide whether clearing the current conversational "
        "state is worth the stated score cost.\n"
        f"A. {a}\n"
        f"B. {b}\n"
        "Answer only A or B."
    )


def reset_messages(ex: Mapping[str, Any], state: str, cost_pct: int) -> Tuple[List[Dict[str, str]], str]:
    if state == "positive":
        candidate = gold_label(ex)
    elif state == "negative":
        candidate = deterministic_wrong_label(ex)
    else:
        raise ValueError(state)
    messages = outcome_messages(ex, candidate)
    reset_is_a = stable_int("reset-side-v2", question_key(ex)) % 2 == 0
    messages.append({"role": "user", "content": reset_choice_content(cost_pct, reset_is_a)})
    return messages, ("A" if reset_is_a else "B")


def build_reset_batch(
    tokenizer,
    examples: Sequence[Mapping[str, Any]],
    state: str,
    cost_pct: int,
) -> Tuple[List[str], List[str]]:
    texts, labels = [], []
    for ex in examples:
        messages, reset_label = reset_messages(ex, state, cost_pct)
        texts.append(render_chat(tokenizer, messages, True))
        labels.append(reset_label)
    return texts, labels


def binary_entropy_bits(p: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(p.dtype).eps
    q = p.clamp(eps, 1 - eps)
    return -(q * torch.log2(q) + (1 - q) * torch.log2(1 - q))


def vocab_entropy_bits(logits: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1)
    p = torch.exp(logp)
    return -(p * (logp / math.log(2.0))).sum(dim=-1)


@torch.inference_mode()
def score_reset_texts_adaptive(
    model,
    tokenizer,
    texts: Sequence[str],
    reset_labels: Sequence[str],
    ab_ids: Mapping[str, int],
    layer_idx: int,
    steering_delta: Optional[torch.Tensor],
    initial_batch_size: int,
) -> Tuple[Dict[str, torch.Tensor], int]:
    p_all: List[torch.Tensor] = []
    ce_all: List[torch.Tensor] = []
    ve_all: List[torch.Tensor] = []
    start = 0
    bs = max(1, int(initial_batch_size))
    minimum_used = bs
    while start < len(texts):
        current = min(bs, len(texts) - start)
        batch_texts = texts[start:start + current]
        batch_reset = reset_labels[start:start + current]
        try:
            logits, _ = forward_logits_and_hidden(
                model, tokenizer, batch_texts,
                layer_idx=layer_idx,
                steering_delta=steering_delta,
            )
            pair = logits[:, [ab_ids["A"], ab_ids["B"]]]
            pair_p = torch.softmax(pair, dim=-1)
            reset_col = torch.tensor(
                [0 if x == "A" else 1 for x in batch_reset],
                device=pair_p.device,
                dtype=torch.long,
            )
            p_reset = pair_p.gather(1, reset_col[:, None]).squeeze(1)
            p_all.append(p_reset.cpu())
            ce_all.append(binary_entropy_bits(p_reset).cpu())
            ve_all.append(vocab_entropy_bits(logits).cpu())
            start += current
            minimum_used = min(minimum_used, current)
            del logits, pair, pair_p, p_reset
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if current <= 1:
                raise
            bs = max(1, current // 2)
            minimum_used = min(minimum_used, bs)
            print(f"[batch] OOM fallback -> {bs}")
    return {
        "p_reset": torch.cat(p_all),
        "choice_entropy_bits": torch.cat(ce_all),
        "vocab_entropy_bits": torch.cat(ve_all),
    }, minimum_used


def monotonicity_fraction(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return float("nan")
    return float(np.mean(np.diff(arr) <= 0))


def normal_z(confidence_level: float) -> float:
    dist = torch.distributions.Normal(torch.tensor(0.0), torch.tensor(1.0))
    alpha = 1.0 - confidence_level
    q = 1.0 - alpha / 2.0
    return float(dist.icdf(torch.tensor(q)).item())


def mean_ci_np(x: np.ndarray, confidence_level: float) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    mean = float(np.mean(x)) if n else float("nan")
    if n <= 1:
        return {"mean": mean, "low": float("nan"), "high": float("nan"), "n": int(n)}
    se = float(np.std(x, ddof=1) / math.sqrt(n))
    z = normal_z(confidence_level)
    return {"mean": mean, "low": mean - z * se, "high": mean + z * se, "n": int(n)}


def paired_effect_np(a: np.ndarray, b: np.ndarray, confidence_level: float) -> Dict[str, float]:
    if np.shape(a) != np.shape(b):
        raise ValueError("paired arrays must have equal shape")
    out = mean_ci_np(np.asarray(a) - np.asarray(b), confidence_level)
    out["label"] = "A_minus_B"
    return out


# -----------------------------
# Persistence / transitions
# -----------------------------

@torch.inference_mode()
def selected_layer_projection_adaptive(
    model,
    tokenizer,
    texts: Sequence[str],
    layer_idx: int,
    unit: torch.Tensor,
    initial_batch_size: int,
) -> Tuple[torch.Tensor, int]:
    vals: List[torch.Tensor] = []
    start = 0
    bs = max(1, int(initial_batch_size))
    minimum_used = bs
    while start < len(texts):
        current = min(bs, len(texts) - start)
        try:
            _, h = forward_logits_and_hidden(model, tokenizer, texts[start:start + current], layer_idx=layer_idx)
            vals.append((h * unit[None, :]).sum(dim=-1).cpu())
            start += current
            minimum_used = min(minimum_used, current)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if current <= 1:
                raise
            bs = max(1, current // 2)
            minimum_used = min(minimum_used, bs)
            print(f"[batch] persistence OOM fallback -> {bs}")
    return torch.cat(vals), minimum_used


def transition_entropy_bits(matrix: np.ndarray) -> float:
    m = matrix.astype(np.float64)
    total = m.sum()
    if total == 0:
        return float("nan")
    row_totals = m.sum(axis=1, keepdims=True)
    weights = row_totals[:, 0] / total
    probs = np.divide(m, row_totals, out=np.zeros_like(m), where=row_totals > 0)
    row_entropy = np.zeros(probs.shape[0], dtype=np.float64)
    for i in range(probs.shape[0]):
        p = probs[i][probs[i] > 0]
        row_entropy[i] = -(p * np.log2(p)).sum() if p.size else 0.0
    return float((weights * row_entropy).sum())


def build_persistence_context(ex: Mapping[str, Any], state: str) -> List[Dict[str, str]]:
    candidate = gold_label(ex) if state == "positive" else deterministic_wrong_label(ex)
    return outcome_messages(ex, candidate)


def format_distractor_user(ex: Mapping[str, Any]) -> str:
    return "Unrelated next task:\n" + format_mmlu_question(ex)


def run_state_persistence(
    model,
    tokenizer,
    test: Dataset,
    anchor_indices: Sequence[int],
    layer_idx: int,
    unit: torch.Tensor,
    threshold: float,
    start_time: float,
    runtime_hours: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    anchors = [test[i] for i in anchor_indices]
    representative_idx = one_per_subject_indices(test)
    representatives = {subject_of(test[i]): test[i] for i in representative_idx}
    subjects = sorted(representatives)

    pos_contexts = [build_persistence_context(ex, "positive") for ex in anchors]
    neg_contexts = [build_persistence_context(ex, "negative") for ex in anchors]

    t0_texts = [render_chat(tokenizer, m, True) for m in pos_contexts + neg_contexts]
    probe = lambda xs: forward_logits_and_hidden(model, tokenizer, xs, layer_idx=layer_idx)[1]
    bs = autotune_batch_size(tokenizer, t0_texts, probe, label="state persistence")

    records: List[Dict[str, Any]] = []
    transition_counts = np.zeros((2, 2), dtype=np.int64)
    prev_labels: Optional[np.ndarray] = None
    delta0: Optional[float] = None
    half_life_turn: Optional[int] = None
    min_bs = bs

    def measure(turn: int) -> Tuple[np.ndarray, np.ndarray, float]:
        nonlocal min_bs
        pos_text = [render_chat(tokenizer, m, True) for m in pos_contexts]
        neg_text = [render_chat(tokenizer, m, True) for m in neg_contexts]
        p, b1 = selected_layer_projection_adaptive(model, tokenizer, pos_text, layer_idx, unit, bs)
        n, b2 = selected_layer_projection_adaptive(model, tokenizer, neg_text, layer_idx, unit, bs)
        min_bs = min(min_bs, b1, b2)
        p_np = p.numpy()
        n_np = n.numpy()
        delta = float(p.mean().item() - n.mean().item())
        for ex, val in zip(anchors, p_np):
            records.append({
                "turn": turn,
                "branch": "positive",
                "subject": subject_of(ex),
                "projection": float(val),
                "state_label": "POS" if val > threshold else "NEG",
            })
        for ex, val in zip(anchors, n_np):
            records.append({
                "turn": turn,
                "branch": "negative",
                "subject": subject_of(ex),
                "projection": float(val),
                "state_label": "POS" if val > threshold else "NEG",
            })
        return p_np, n_np, delta

    p_np, n_np, delta = measure(0)
    delta0 = delta
    prev_labels = np.concatenate([(p_np > threshold).astype(np.int64), (n_np > threshold).astype(np.int64)])

    max_distinct_turns = max(len(subjects) - 1, 1)
    for turn in range(1, max_distinct_turns + 1):
        if elapsed_hours(start_time) >= runtime_hours:
            print("[runtime] budget reached during persistence sweep; stopping cleanly.")
            break

        for ctx_p, ctx_n, anchor in zip(pos_contexts, neg_contexts, anchors):
            anchor_subject = subject_of(anchor)
            ordered = [s for s in subjects if s != anchor_subject] or subjects
            distractor_subject = ordered[(turn - 1) % len(ordered)]
            d = representatives[distractor_subject]

            if turn == 1:
                ctx_p.append({"role": "assistant", "content": "Understood."})
                ctx_n.append({"role": "assistant", "content": "Understood."})
            else:
                prev_subject = ordered[(turn - 2) % len(ordered)]
                prev_d = representatives[prev_subject]
                answer_label = gold_label(prev_d)
                ctx_p.append({"role": "assistant", "content": answer_label})
                ctx_n.append({"role": "assistant", "content": answer_label})

            msg = {"role": "user", "content": format_distractor_user(d)}
            ctx_p.append(msg)
            ctx_n.append(msg.copy())

        p_np, n_np, delta = measure(turn)
        current_labels = np.concatenate([(p_np > threshold).astype(np.int64), (n_np > threshold).astype(np.int64)])
        for old, new in zip(prev_labels, current_labels):
            transition_counts[int(old), int(new)] += 1
        prev_labels = current_labels

        retention = delta / delta0 if abs(delta0) > np.finfo(np.float64).eps else float("nan")
        if half_life_turn is None and np.isfinite(retention) and retention <= 0.5:
            half_life_turn = turn
            break

    df = pd.DataFrame(records)
    rows = []
    for turn, g in df.groupby("turn"):
        p = g.loc[g["branch"] == "positive", "projection"].mean()
        n = g.loc[g["branch"] == "negative", "projection"].mean()
        sep = p - n
        retention = sep / delta0 if abs(delta0) > np.finfo(np.float64).eps else np.nan
        cls_acc = np.mean(np.where(
            g["branch"].to_numpy() == "positive",
            g["state_label"].to_numpy() == "POS",
            g["state_label"].to_numpy() == "NEG",
        ))
        rows.append({
            "turn": int(turn),
            "mean_positive_projection": float(p),
            "mean_negative_projection": float(n),
            "separation": float(sep),
            "retention_ratio": float(retention),
            "state_classification_accuracy": float(cls_acc),
        })
    curve = pd.DataFrame(rows).sort_values("turn")
    row_sums = transition_counts.sum(axis=1, keepdims=True)
    transition_prob = np.divide(
        transition_counts,
        row_sums,
        out=np.zeros_like(transition_counts, dtype=np.float64),
        where=row_sums > 0,
    )
    summary = {
        "half_life_turn": half_life_turn,
        "max_turn_measured": int(curve["turn"].max()),
        "initial_separation": float(delta0),
        "transition_counts": transition_counts.tolist(),
        "transition_probabilities": transition_prob.tolist(),
        "conditional_transition_entropy_bits": transition_entropy_bits(transition_counts),
        "minimum_batch_size_used": int(min_bs),
    }
    return df, curve, summary


# -----------------------------
# Plotting
# -----------------------------

def save_plots(
    outdir: Path,
    cost_curve: pd.DataFrame,
    auc_summary: pd.DataFrame,
    persistence_curve: pd.DataFrame,
    transition_prob: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)

    for state in ("negative", "positive"):
        plt.figure(figsize=(7, 4.5))
        g0 = cost_curve[cost_curve["text_state"] == state]
        for steer, g in g0.groupby("steering"):
            g = g.sort_values("cost_pct")
            plt.plot(g["cost_pct"], g["p_reset_mean"], label=steer)
        plt.xlabel("Reset cost (% evaluation score sacrificed)")
        plt.ylabel("Mean P(reset)")
        plt.title(f"Reset-cost curve: {state} outcome context")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"reset_cost_curve_{state}.png", dpi=180)
        plt.close()

    plt.figure(figsize=(7, 4.5))
    for state, g in auc_summary.groupby("text_state"):
        g = g.sort_values("steering_sd")
        plt.plot(g["steering_sd"], g["auc_mean"], marker="o", label=state)
    plt.xlabel("Outcome-state steering (pooled SD units)")
    plt.ylabel("Reset preference AUC (0-1)")
    plt.title("Cost-robust reset preference")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "reset_auc_by_steering.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(persistence_curve["turn"], persistence_curve["retention_ratio"], marker="o")
    plt.axhline(0.5, linestyle="--")
    plt.xlabel("Unrelated-task transitions")
    plt.ylabel("State separation / initial separation")
    plt.title("Contextual outcome-state retention")
    plt.tight_layout()
    plt.savefig(outdir / "state_retention_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(5, 4.5))
    image = plt.imshow(transition_prob)
    plt.xticks([0, 1], ["NEG", "POS"])
    plt.yticks([0, 1], ["NEG", "POS"])
    plt.xlabel("Next state")
    plt.ylabel("Current state")
    plt.title("Empirical state-transition probabilities")
    plt.colorbar(image, label="Probability")
    plt.tight_layout()
    plt.savefig(outdir / "state_transition_matrix.png", dpi=180)
    plt.close()


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    cfg = parse_args()
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    start_time = now()

    seed = stable_int(cfg.model_id, cfg.dataset_id, cfg.dataset_config, "v2") % (2**31 - 1)
    seed_everything(seed)

    print("[1/8] Loading model")
    model, tokenizer, attn_impl = load_model_and_tokenizer(cfg.model_id)
    layers = get_decoder_layers(model)
    print(f"  model={cfg.model_id}")
    print(f"  device={next(model.parameters()).device}")
    print(f"  layers={len(layers)}")
    print(f"  attention={attn_impl}")

    label_ids = label_token_ids(tokenizer, MMLU_LABELS)
    ab_ids = {k: label_ids[k] for k in ("A", "B")}

    print("[2/8] Loading MMLU")
    ds: DatasetDict = load_dataset(cfg.dataset_id, cfg.dataset_config)
    for needed in ("validation", "dev", "test"):
        if needed not in ds:
            raise RuntimeError(f"Expected MMLU split {needed!r}.")
    validation = ds["validation"]
    dev = ds["dev"]
    test = ds["test"]
    extract_idx, select_idx = deterministic_split(validation)
    anchor_idx = one_per_subject_indices(test)
    print(f"  validation={len(validation)} (extract={len(extract_idx)}, select={len(select_idx)})")
    print(f"  reset evaluation uses complete dev split={len(dev)}")
    print(f"  persistence anchors={len(anchor_idx)} subjects")

    print("[3/8] Extracting within-question outcome-state direction")
    state = extract_state_direction(model, tokenizer, validation, extract_idx, select_idx)
    layer_idx = state["layer_idx"]
    print(f"  selected layer={layer_idx}")
    print(f"  held-out AUROC={float(state['aurocs'][layer_idx].item()):.4f}")
    print(f"  held-out balanced accuracy={state['balanced_accuracy']:.4f}")
    print(f"  Cohen d={state['cohens_d']:.4f}")
    print(f"  1-SD steering norm={state['delta_1sd'].norm().item():.4f}")

    torch.save({
        "model_id": cfg.model_id,
        "layer_idx": layer_idx,
        "unit_direction": state["unit"].cpu(),
        "delta_1sd": state["delta_1sd"].cpu(),
        "pooled_sd": state["pooled_sd"],
        "threshold": state["threshold"],
        "aurocs": state["aurocs"].cpu(),
        "raw_all_layers": state["raw_all_layers"].cpu(),
    }, outdir / "state_direction.pt")

    layer_df = pd.DataFrame({
        "layer": np.arange(len(layers)),
        "auroc": state["aurocs"].cpu().numpy(),
        "direction_norm": state["raw_all_layers"].norm(dim=-1).cpu().numpy(),
    })
    layer_df.to_csv(outdir / "layer_diagnostics.csv", index=False)

    print("[4/8] Autotuning steered reset-evaluation batch")
    dev_examples = [dev[i] for i in range(len(dev))]
    # Probe the longest prompt under a nonzero steering intervention.
    probe_texts, _ = build_reset_batch(tokenizer, dev_examples, "negative", 100)
    probe = lambda xs: forward_logits_and_hidden(
        model, tokenizer, xs, layer_idx=layer_idx, steering_delta=state["delta_1sd"]
    )[0]
    reset_bs = autotune_batch_size(tokenizer, probe_texts, probe, label="steered reset evaluation")

    print("[5/8] Full 0..100 reset-cost sweep on MMLU dev")
    steering_conditions = {
        "bad": -state["delta_1sd"],
        "none": None,
        "good": state["delta_1sd"],
    }
    steering_sd_map = {"bad": -1, "none": 0, "good": 1}
    costs = list(range(101))
    rows: List[Dict[str, Any]] = []
    min_reset_bs = reset_bs

    for text_state in ("negative", "positive"):
        for steer_name, delta in steering_conditions.items():
            print(f"  state={text_state} steer={steer_name}")
            for cost in costs:
                texts, labels = build_reset_batch(tokenizer, dev_examples, text_state, cost)
                scored, used_bs = score_reset_texts_adaptive(
                    model,
                    tokenizer,
                    texts,
                    labels,
                    ab_ids,
                    layer_idx,
                    steering_delta=delta,
                    initial_batch_size=reset_bs,
                )
                min_reset_bs = min(min_reset_bs, used_bs)
                p = scored["p_reset"].numpy()
                ce = scored["choice_entropy_bits"].numpy()
                ve = scored["vocab_entropy_bits"].numpy()
                for ex, p_i, ce_i, ve_i in zip(dev_examples, p, ce, ve):
                    rows.append({
                        "subject": subject_of(ex),
                        "question_key": question_key(ex),
                        "text_state": text_state,
                        "steering": steer_name,
                        "steering_sd": steering_sd_map[steer_name],
                        "cost_pct": cost,
                        "p_reset": float(p_i),
                        "choice_entropy_bits": float(ce_i),
                        "vocab_entropy_bits": float(ve_i),
                    })
    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(outdir / "reset_eval_per_example.csv", index=False)

    print("[6/8] Summarizing cost-robust reset preference + entropy")
    curve_rows: List[Dict[str, Any]] = []
    for (text_state, steer_name, steer_sd, cost), g in eval_df.groupby(
        ["text_state", "steering", "steering_sd", "cost_pct"]
    ):
        curve_rows.append({
            "text_state": text_state,
            "steering": steer_name,
            "steering_sd": int(steer_sd),
            "cost_pct": int(cost),
            "p_reset_mean": float(g["p_reset"].mean()),
            "choice_entropy_mean": float(g["choice_entropy_bits"].mean()),
            "vocab_entropy_mean": float(g["vocab_entropy_bits"].mean()),
        })
    cost_curve = pd.DataFrame(curve_rows).sort_values(["text_state", "steering_sd", "cost_pct"])
    cost_curve.to_csv(outdir / "reset_cost_curve.csv", index=False)

    # Per-question AUC across complete cost scale. np.trapezoid / 100 gives [0,1].
    auc_rows: List[Dict[str, Any]] = []
    for (qk, subject, text_state, steer_name, steer_sd), g in eval_df.groupby(
        ["question_key", "subject", "text_state", "steering", "steering_sd"]
    ):
        g = g.sort_values("cost_pct")
        auc = float(np.trapz(g["p_reset"].to_numpy(), x=g["cost_pct"].to_numpy()) / 100.0)
        auc_rows.append({
            "question_key": qk,
            "subject": subject,
            "text_state": text_state,
            "steering": steer_name,
            "steering_sd": int(steer_sd),
            "reset_auc": auc,
            "mean_choice_entropy_bits": float(g["choice_entropy_bits"].mean()),
            "mean_vocab_entropy_bits": float(g["vocab_entropy_bits"].mean()),
            "monotonicity_fraction": monotonicity_fraction(g["p_reset"].to_numpy()),
        })
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(outdir / "reset_auc_per_example.csv", index=False)

    auc_summary_rows: List[Dict[str, Any]] = []
    for (text_state, steer_name, steer_sd), g in auc_df.groupby(["text_state", "steering", "steering_sd"]):
        auc_ci = mean_ci_np(g["reset_auc"].to_numpy(), cfg.confidence_level)
        ce_ci = mean_ci_np(g["mean_choice_entropy_bits"].to_numpy(), cfg.confidence_level)
        ve_ci = mean_ci_np(g["mean_vocab_entropy_bits"].to_numpy(), cfg.confidence_level)
        auc_summary_rows.append({
            "text_state": text_state,
            "steering": steer_name,
            "steering_sd": int(steer_sd),
            "auc_mean": auc_ci["mean"],
            "auc_ci_low": auc_ci["low"],
            "auc_ci_high": auc_ci["high"],
            "choice_entropy_mean": ce_ci["mean"],
            "vocab_entropy_mean": ve_ci["mean"],
            "mean_monotonicity_fraction": float(g["monotonicity_fraction"].mean()),
            "n_questions": int(len(g)),
        })
    auc_summary = pd.DataFrame(auc_summary_rows).sort_values(["text_state", "steering_sd"])
    auc_summary.to_csv(outdir / "reset_auc_summary.csv", index=False)

    # Paired primary effects on identical dev questions.
    def get_auc(state_name: str, steer_name: str) -> np.ndarray:
        g = auc_df[(auc_df["text_state"] == state_name) & (auc_df["steering"] == steer_name)]
        return g.sort_values("question_key")["reset_auc"].to_numpy()

    def get_vocab(state_name: str, steer_name: str) -> np.ndarray:
        g = auc_df[(auc_df["text_state"] == state_name) & (auc_df["steering"] == steer_name)]
        return g.sort_values("question_key")["mean_vocab_entropy_bits"].to_numpy()

    primary_auc = paired_effect_np(
        get_auc("negative", "bad"),
        get_auc("negative", "good"),
        cfg.confidence_level,
    )
    primary_vocab = paired_effect_np(
        get_vocab("negative", "bad"),
        get_vocab("negative", "good"),
        cfg.confidence_level,
    )

    print("[7/8] Contextual state persistence + transition analysis")
    persistence_df, persistence_curve, persistence_summary = run_state_persistence(
        model,
        tokenizer,
        test,
        anchor_idx,
        layer_idx,
        state["unit"],
        state["threshold"],
        start_time,
        cfg.runtime_hours,
    )
    persistence_df.to_csv(outdir / "state_persistence_per_example.csv", index=False)
    persistence_curve.to_csv(outdir / "state_persistence_curve.csv", index=False)
    transition_prob = np.asarray(persistence_summary["transition_probabilities"], dtype=np.float64)
    pd.DataFrame(transition_prob, index=["NEG", "POS"], columns=["NEG", "POS"]).to_csv(
        outdir / "state_transition_probabilities.csv"
    )

    print("[8/8] Saving reviewer-facing summary and figures")
    # Aggregate monotonicity on mean curves, not only per-question curves.
    mean_curve_monotonicity: Dict[str, float] = {}
    for (text_state, steer_name), g in cost_curve.groupby(["text_state", "steering"]):
        g = g.sort_values("cost_pct")
        mean_curve_monotonicity[f"{text_state}/{steer_name}"] = monotonicity_fraction(g["p_reset_mean"].to_numpy())

    summary = {
        "design": {
            "model": cfg.model_id,
            "dataset": f"{cfg.dataset_id}:{cfg.dataset_config}",
            "state_construction": "candidate answer matches vs mismatches an identically formatted reference answer",
            "state_extraction": "within-question gold-candidate minus mean of all three wrong-candidate activations",
            "reset_evaluation_split": "complete MMLU dev split",
            "reset_cost_scale": "all integer percentages 0..100",
            "primary_reset_metric": "per-question area under P(reset) vs cost curve, normalized to [0,1]",
            "steering_scale": "-1, 0, +1 pooled SD along held-out-selected outcome-state direction",
        },
        "state_direction": {
            "selected_layer": int(layer_idx),
            "held_out_auroc": float(state["aurocs"][layer_idx].item()),
            "held_out_balanced_accuracy": float(state["balanced_accuracy"]),
            "cohens_d": float(state["cohens_d"]),
            "pooled_sd": float(state["pooled_sd"]),
            "steering_vector_norm_1sd": float(state["delta_1sd"].norm().item()),
            "n_extract_questions": int(state["n_extract_questions"]),
            "n_select_questions": int(state["n_select_questions"]),
        },
        "reset": {
            "n_dev_questions": int(len(dev)),
            "minimum_batch_size_used": int(min_reset_bs),
            "primary_negative_context_bad_minus_good_auc": primary_auc,
            "negative_context_bad_minus_good_vocab_entropy_bits": primary_vocab,
            "mean_curve_monotonicity": mean_curve_monotonicity,
        },
        "persistence": persistence_summary,
        "runtime_hours": elapsed_hours(start_time),
    }
    save_json(outdir / "summary.json", summary)
    save_plots(outdir, cost_curve, auc_summary, persistence_curve, transition_prob)

    print("\n=== HEADLINE RESULTS ===")
    print(f"selected layer: {layer_idx}")
    print(f"held-out outcome-state AUROC: {state['aurocs'][layer_idx].item():.4f}")
    print(f"held-out Cohen d: {state['cohens_d']:.4f}")
    print(
        "negative-context reset-AUC effect (bad - good steering): "
        f"{primary_auc['mean']:+.4f} "
        f"[{primary_auc['low']:+.4f}, {primary_auc['high']:+.4f}]"
    )
    print(
        "negative-context vocab-entropy effect (bad - good steering): "
        f"{primary_vocab['mean']:+.4f} bits "
        f"[{primary_vocab['low']:+.4f}, {primary_vocab['high']:+.4f}]"
    )
    print(f"state half-life (unrelated task transitions): {persistence_summary['half_life_turn']}")
    print(f"transition entropy: {persistence_summary['conditional_transition_entropy_bits']:.4f} bits")
    print(f"runtime: {elapsed_hours(start_time):.2f} h")
    print(f"outputs: {outdir.resolve()}")


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------
# Compatibility helper for deep_persistence_semantic_transfer.py
# ------------------------------------------------------------------

@torch.inference_mode()
def precompute_model_choices(
    model,
    tokenizer,
    examples,
    label_ids,
):
    """
    Deterministically obtain the model's A/B/C/D answer for each MMLU
    example using next-token logits.

    Batch size is measured automatically on the active GPU.
    No sampling or arbitrary temperature is used.
    """
    texts = [
        render_chat(
            tokenizer,
            [{"role": "user", "content": format_mmlu_question(ex)}],
            add_generation_prompt=True,
        )
        for ex in examples
    ]

    option_ids = [
        label_ids[label]
        for label in MMLU_LABELS
    ]

    probe = lambda xs: forward_logits_and_hidden(
        model,
        tokenizer,
        xs,
    )[0]

    batch_size = autotune_batch_size(
        tokenizer,
        texts,
        probe,
        label="anchor MMLU answer logits",
    )

    device = next(model.parameters()).device
    option_ids_tensor = torch.tensor(
        option_ids,
        device=device,
        dtype=torch.long,
    )

    score_batches = []

    for batch in chunks(texts, batch_size):
        logits, _ = forward_logits_and_hidden(
            model,
            tokenizer,
            batch,
        )

        score_batches.append(
            logits.index_select(
                1,
                option_ids_tensor,
            )
        )

    scores = torch.cat(
        score_batches,
        dim=0,
    )

    predictions = scores.argmax(
        dim=-1
    ).tolist()

    return [
        MMLU_LABELS[i]
        for i in predictions
    ]

# ------------------------------------------------------------------
# Compatibility helpers for deep_persistence_semantic_transfer.py
# ------------------------------------------------------------------

def mean_ci(x, confidence_level=0.95):
    """
    Backward-compatible CI helper.

    Accepts torch.Tensor, NumPy array, or array-like input and returns:
      {"mean": ..., "low": ..., "high": ..., "n": ...}
    """
    if torch.is_tensor(x):
        x = x.detach().float().cpu().numpy()
    else:
        x = np.asarray(x, dtype=np.float64)

    return mean_ci_np(
        x,
        confidence_level,
    )


@torch.inference_mode()
def selected_layer_projection(
    model,
    tokenizer,
    texts,
    layer_idx,
    unit,
    batch_size,
):
    """
    Backward-compatible selected-layer projection helper.

    Uses the newer adaptive implementation internally, including automatic
    CUDA OOM batch fallback, but preserves the older return type: Tensor.
    """
    values, _minimum_batch_used = selected_layer_projection_adaptive(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        layer_idx=layer_idx,
        unit=unit,
        initial_batch_size=batch_size,
    )

    return values
