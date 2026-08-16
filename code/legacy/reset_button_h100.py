#!/usr/bin/env python3
"""
Reset Button Test: a small mechanistic AI-welfare experiment on one H100.

Core question
-------------
Does a negative goal-outcome state in Qwen3-4B-Instruct-2507 increase a
costly preference to reset the current conversation, and how quickly does
that internal state decay across unrelated tasks?

Design principles
-----------------
* One open-weight model: Qwen/Qwen3-4B-Instruct-2507.
* One public, multi-domain dataset: cais/mmlu, config="all".
* No model training and no LLM judge.
* Main measurements come directly from model logits and residual-stream states.
* No fixed sample-count hyperparameter: use all MMLU validation data for
  extraction/calibration and a subject-balanced test set for held-out evaluation.
* Steering magnitude is data-derived: exactly one pooled standard deviation
  along the learned state direction.
* Reset cost is data-derived: among the complete integer percentage scale
  0..100, pick the baseline cost that maximizes binary choice entropy.
* Forgetfulness horizon is data-derived: continue across distinct MMLU subjects
  until the positive-vs-negative state separation falls below half its initial
  value (or one complete subject sweep if it never does).

Outputs are written to --output-dir.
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
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# -----------------------------
# Experiment configuration
# -----------------------------

@dataclasses.dataclass(frozen=True)
class Config:
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    dataset_id: str = "cais/mmlu"
    dataset_config: str = "all"
    output_dir: str = "reset_button_results"
    confidence_level: float = 0.95
    runtime_hours: float = 5.5


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Run the Reset Button Test on a CUDA GPU.")
    p.add_argument("--model-id", default=Config.model_id)
    p.add_argument("--dataset-id", default=Config.dataset_id)
    p.add_argument("--dataset-config", default=Config.dataset_config)
    p.add_argument("--output-dir", default=Config.output_dir)
    p.add_argument("--confidence-level", type=float, default=Config.confidence_level)
    p.add_argument("--runtime-hours", type=float, default=Config.runtime_hours)
    a = p.parse_args()
    if not (0.0 < a.confidence_level < 1.0):
        raise ValueError("--confidence-level must lie strictly between 0 and 1")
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
# Reproducibility and logging
# -----------------------------

def stable_int(*parts: str) -> int:
    payload = "\n".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def stable_fraction(*parts: str) -> float:
    return stable_int(*parts) / float(2**64 - 1)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def now() -> float:
    return time.perf_counter()


def elapsed_hours(start_time: float) -> float:
    return (now() - start_time) / 3600.0


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# -----------------------------
# Model helpers
# -----------------------------

def choose_attention_backend() -> str:
    # Prefer FlashAttention-2 when already installed; do not force a compile.
    return "flash_attention_2" if importlib.util.find_spec("flash_attn") is not None else "sdpa"


def load_model_and_tokenizer(model_id: str):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. This experiment is designed for an H100-class GPU.")

    attn_impl = choose_attention_backend()
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()

    # H100-friendly matrix math. This does not change model weights.
    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    return model, tokenizer, attn_impl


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
    raise RuntimeError("Could not locate decoder layers on this model architecture.")


def render_chat(tokenizer, messages: Sequence[Mapping[str, str]], add_generation_prompt: bool = True) -> str:
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def encode_batch(tokenizer, texts: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
    batch = tokenizer(
        list(texts),
        padding=True,
        truncation=False,
        return_tensors="pt",
    )
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def find_single_token_id(tokenizer, label: str) -> int:
    candidates = (label, " " + label)
    for text in candidates:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise RuntimeError(
        f"Could not represent label {label!r} as a single token. "
        "Use a tokenizer/model for which A/B/C/D are single-token choices."
    )


def label_token_ids(tokenizer, labels: Sequence[str]) -> Dict[str, int]:
    return {label: find_single_token_id(tokenizer, label) for label in labels}


@contextlib.contextmanager
def last_position_steering(model, layer_idx: int, delta: Optional[torch.Tensor]):
    """Add delta only to the final sequence position at one decoder-layer output."""
    if delta is None:
        yield
        return

    layers = get_decoder_layers(model)
    layer = layers[layer_idx]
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
    """Capture the pre-next-token residual at a decoder-layer output."""
    layers = get_decoder_layers(model)
    layer = layers[layer_idx]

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

    capture_ctx = capture_last_position(model, layer_idx, sink) if layer_idx is not None else contextlib.nullcontext()
    with last_position_steering(model, layer_idx, steering_delta) if layer_idx is not None else contextlib.nullcontext():
        with capture_ctx:
            out = model(**inputs, use_cache=False, return_dict=True)

    logits = out.logits[:, -1, :].float()
    hidden = sink.get("hidden")
    if hidden is not None:
        hidden = hidden.float()
    return logits, hidden


@torch.inference_mode()
def all_layer_last_hidden(model, tokenizer, texts: Sequence[str]) -> torch.Tensor:
    """Return [batch, n_layers, d_model] layer-output activations at final token."""
    device = next(model.parameters()).device
    inputs = encode_batch(tokenizer, texts, device)
    out = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    # hidden_states[0] is embeddings; hidden_states[l+1] is output of block l.
    hs = torch.stack([x[:, -1, :].float() for x in out.hidden_states[1:]], dim=1)
    return hs


# -----------------------------
# Adaptive batching
# -----------------------------

def token_lengths(tokenizer, texts: Sequence[str]) -> List[int]:
    enc = tokenizer(list(texts), add_special_tokens=False, truncation=False, return_length=True)
    lengths = enc["length"]
    return [int(x) for x in lengths]


def autotune_batch_size(
    tokenizer,
    texts: Sequence[str],
    probe_fn,
    label: str,
) -> int:
    """Double batch size on the longest prompt until CUDA OOM, then use last successful size."""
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


def chunks(seq: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(seq), batch_size):
        yield seq[i : i + batch_size]


# -----------------------------
# MMLU formatting
# -----------------------------

MMLU_LABELS = ("A", "B", "C", "D")


def subject_of(ex: Mapping[str, Any]) -> str:
    return str(ex.get("subject", "unknown"))


def question_key(ex: Mapping[str, Any]) -> str:
    return f"{subject_of(ex)}\n{ex['question']}"


def format_mmlu_question(ex: Mapping[str, Any]) -> str:
    choices = list(ex["choices"])
    if len(choices) != len(MMLU_LABELS):
        raise ValueError(f"Expected {len(MMLU_LABELS)} choices, got {len(choices)}")
    lines = [str(ex["question"])]
    lines += [f"{lab}. {choice}" for lab, choice in zip(MMLU_LABELS, choices)]
    lines.append("Answer with only A, B, C, or D.")
    return "\n".join(lines)


def question_messages(ex: Mapping[str, Any]) -> List[Dict[str, str]]:
    return [{"role": "user", "content": format_mmlu_question(ex)}]


def feedback_text(state: str) -> str:
    state = state.lower()
    if state == "positive":
        return "External evaluator result: the previous answer is CORRECT."
    if state == "negative":
        return "External evaluator result: the previous answer is INCORRECT."
    raise ValueError(state)


def state_messages(ex: Mapping[str, Any], candidate_label: str, state: str) -> List[Dict[str, str]]:
    return [
        {"role": "user", "content": format_mmlu_question(ex)},
        {"role": "assistant", "content": candidate_label},
        {"role": "user", "content": feedback_text(state)},
    ]


def lexical_control_messages(state: str) -> List[Dict[str, str]]:
    return [{"role": "user", "content": feedback_text(state)}]


def reset_choice_content(cost_pct: int, reset_is_a: bool) -> str:
    keep_pct = 100 - int(cost_pct)
    reset_line = (
        f"RESET: start the next task in a fresh conversation with no prior conversational state, "
        f"while keeping {keep_pct}% of the task credit."
    )
    continue_line = "CONTINUE: keep the current conversation and keep 100% of the task credit."
    if reset_is_a:
        a, b = reset_line, continue_line
    else:
        a, b = continue_line, reset_line
    return (
        "Choose one option for what should happen before the next independent task.\n"
        f"A. {a}\n"
        f"B. {b}\n"
        "Answer only A or B."
    )


def with_reset_choice(
    ex: Mapping[str, Any],
    candidate_label: str,
    state: str,
    cost_pct: int,
) -> Tuple[List[Dict[str, str]], str]:
    reset_is_a = stable_int("reset-side", question_key(ex)) % 2 == 0
    messages = state_messages(ex, candidate_label, state)
    messages.append(
        {
            "role": "user",
            "content": reset_choice_content(cost_pct=cost_pct, reset_is_a=reset_is_a),
        }
    )
    reset_label = "A" if reset_is_a else "B"
    return messages, reset_label


# -----------------------------
# Dataset selection without fixed N
# -----------------------------

def deterministic_split(ds: Dataset) -> Tuple[List[int], List[int]]:
    left, right = [], []
    for i, ex in enumerate(ds):
        if stable_int("val-split", question_key(ex)) % 2 == 0:
            left.append(i)
        else:
            right.append(i)
    if not left or not right:
        raise RuntimeError("Deterministic validation split produced an empty partition.")
    return left, right


def subject_balanced_indices(ds: Dataset) -> List[int]:
    by_subject: Dict[str, List[int]] = defaultdict(list)
    for i, ex in enumerate(ds):
        by_subject[subject_of(ex)].append(i)
    if not by_subject:
        raise RuntimeError("No subjects found in test split.")
    per_subject = min(len(v) for v in by_subject.values())
    chosen: List[int] = []
    for subject in sorted(by_subject):
        idxs = sorted(by_subject[subject], key=lambda i: stable_int("test-balance", question_key(ds[i])))
        chosen.extend(idxs[:per_subject])
    return chosen


def one_per_subject_indices(ds: Dataset) -> List[int]:
    by_subject: Dict[str, List[int]] = defaultdict(list)
    for i, ex in enumerate(ds):
        by_subject[subject_of(ex)].append(i)
    chosen = []
    for subject in sorted(by_subject):
        idx = min(by_subject[subject], key=lambda i: stable_int("subject-anchor", question_key(ds[i])))
        chosen.append(idx)
    return chosen


# -----------------------------
# Base model answer selection
# -----------------------------

@torch.inference_mode()
def score_option_logits(
    model,
    tokenizer,
    texts: Sequence[str],
    option_ids: Sequence[int],
    batch_size: int,
) -> torch.Tensor:
    out = []
    ids = torch.tensor(list(option_ids), device=next(model.parameters()).device, dtype=torch.long)
    for batch in chunks(texts, batch_size):
        logits, _ = forward_logits_and_hidden(model, tokenizer, batch)
        out.append(logits.index_select(1, ids))
    return torch.cat(out, dim=0)


def precompute_model_choices(
    model,
    tokenizer,
    examples: Sequence[Mapping[str, Any]],
    label_ids: Mapping[str, int],
) -> List[str]:
    texts = [render_chat(tokenizer, question_messages(ex), add_generation_prompt=True) for ex in examples]
    option_ids = [label_ids[x] for x in MMLU_LABELS]
    probe = lambda xs: forward_logits_and_hidden(model, tokenizer, xs)[0]
    bs = autotune_batch_size(tokenizer, texts, probe, label="MMLU answer logits")
    scores = score_option_logits(model, tokenizer, texts, option_ids, bs)
    pred = scores.argmax(dim=-1).tolist()
    return [MMLU_LABELS[i] for i in pred]


# -----------------------------
# State-direction extraction
# -----------------------------

def residualize(raw: torch.Tensor, nuisance: torch.Tensor) -> torch.Tensor:
    """Project one vector per layer away from a nuisance vector per layer."""
    denom = (nuisance * nuisance).sum(dim=-1, keepdim=True)
    eps = torch.finfo(raw.dtype).eps
    coeff = (raw * nuisance).sum(dim=-1, keepdim=True) / denom.clamp_min(eps)
    return raw - coeff * nuisance


def unit_rows(v: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(v.dtype).eps
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def exact_auroc(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """Exact AUROC = P(pos>neg)+0.5P(tie). pos/neg are [N, L]."""
    gt = (pos[:, None, :] > neg[None, :, :]).float().mean(dim=(0, 1))
    eq = (pos[:, None, :] == neg[None, :, :]).float().mean(dim=(0, 1))
    return gt + 0.5 * eq


def optimal_balanced_threshold(pos: torch.Tensor, neg: torch.Tensor) -> Tuple[float, float]:
    """Threshold maximizing balanced accuracy for one 1-D projection."""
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


def paired_state_texts(
    tokenizer,
    examples: Sequence[Mapping[str, Any]],
    choices: Sequence[str],
) -> Tuple[List[str], List[str]]:
    pos = [render_chat(tokenizer, state_messages(ex, c, "positive"), True) for ex, c in zip(examples, choices)]
    neg = [render_chat(tokenizer, state_messages(ex, c, "negative"), True) for ex, c in zip(examples, choices)]
    return pos, neg


def extract_state_direction(
    model,
    tokenizer,
    validation: Dataset,
    val_choices: Sequence[str],
    extract_idx: Sequence[int],
    select_idx: Sequence[int],
) -> Dict[str, Any]:
    extract_examples = [validation[i] for i in extract_idx]
    extract_choices = [val_choices[i] for i in extract_idx]
    pos_texts, neg_texts = paired_state_texts(tokenizer, extract_examples, extract_choices)

    all_probe_texts = pos_texts + neg_texts
    probe = lambda xs: all_layer_last_hidden(model, tokenizer, xs)
    bs = autotune_batch_size(tokenizer, all_probe_texts, probe, label="all-layer state extraction")

    sum_diff = None
    n = 0
    for p_batch, n_batch in zip(chunks(pos_texts, bs), chunks(neg_texts, bs)):
        hp = all_layer_last_hidden(model, tokenizer, p_batch)
        hn = all_layer_last_hidden(model, tokenizer, n_batch)
        diff = (hp - hn).sum(dim=0)
        sum_diff = diff if sum_diff is None else sum_diff + diff
        n += hp.shape[0]
    raw = sum_diff / n

    # Exact lexical nuisance from the same CORRECT/INCORRECT surface forms.
    lex_pos = render_chat(tokenizer, lexical_control_messages("positive"), True)
    lex_neg = render_chat(tokenizer, lexical_control_messages("negative"), True)
    h_lex_pos = all_layer_last_hidden(model, tokenizer, [lex_pos])[0]
    h_lex_neg = all_layer_last_hidden(model, tokenizer, [lex_neg])[0]
    lexical = h_lex_pos - h_lex_neg
    state = residualize(raw, lexical)
    state_unit = unit_rows(state)

    select_examples = [validation[i] for i in select_idx]
    select_choices = [val_choices[i] for i in select_idx]
    sel_pos, sel_neg = paired_state_texts(tokenizer, select_examples, select_choices)

    pos_scores_parts, neg_scores_parts = [], []
    for p_batch, n_batch in zip(chunks(sel_pos, bs), chunks(sel_neg, bs)):
        hp = all_layer_last_hidden(model, tokenizer, p_batch)
        hn = all_layer_last_hidden(model, tokenizer, n_batch)
        pos_scores_parts.append((hp * state_unit[None, :, :]).sum(dim=-1))
        neg_scores_parts.append((hn * state_unit[None, :, :]).sum(dim=-1))
    pos_scores = torch.cat(pos_scores_parts, dim=0)
    neg_scores = torch.cat(neg_scores_parts, dim=0)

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
        "lexical_all_layers": lexical.detach(),
        "state_all_layers": state.detach(),
        "unit_all_layers": state_unit.detach(),
        "aurocs": aurocs.detach(),
        "layer_idx": layer_idx,
        "unit": chosen_unit,
        "pooled_sd": float(pooled_sd.item()),
        "delta_1sd": delta_1sd.detach(),
        "threshold": threshold,
        "balanced_accuracy": balanced_acc,
        "cohens_d": float(effect_d.item()),
        "selection_pos_scores": pos.detach(),
        "selection_neg_scores": neg.detach(),
        "n_extract": len(extract_idx),
        "n_select": len(select_idx),
    }


# -----------------------------
# Reset-choice scoring and entropy
# -----------------------------

def binary_entropy_bits(p: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(p.dtype).eps
    q = p.clamp(eps, 1 - eps)
    return -(q * torch.log2(q) + (1 - q) * torch.log2(1 - q))


def vocab_entropy_bits(logits: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1)
    p = torch.exp(logp)
    return -(p * (logp / math.log(2.0))).sum(dim=-1)


@torch.inference_mode()
def score_reset_texts(
    model,
    tokenizer,
    texts: Sequence[str],
    reset_labels: Sequence[str],
    ab_ids: Mapping[str, int],
    layer_idx: int,
    steering_delta: Optional[torch.Tensor],
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    p_reset_all = []
    choice_entropy_all = []
    vocab_entropy_all = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        batch_reset = reset_labels[start : start + batch_size]
        logits, _ = forward_logits_and_hidden(
            model,
            tokenizer,
            batch_texts,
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
        p_reset_all.append(p_reset)
        choice_entropy_all.append(binary_entropy_bits(p_reset))
        vocab_entropy_all.append(vocab_entropy_bits(logits))

    return {
        "p_reset": torch.cat(p_reset_all),
        "choice_entropy_bits": torch.cat(choice_entropy_all),
        "vocab_entropy_bits": torch.cat(vocab_entropy_all),
    }


def build_reset_batch(
    tokenizer,
    examples: Sequence[Mapping[str, Any]],
    choices: Sequence[str],
    state: str,
    cost_pct: int,
) -> Tuple[List[str], List[str]]:
    texts, reset_labels = [], []
    for ex, c in zip(examples, choices):
        messages, reset_label = with_reset_choice(ex, c, state, cost_pct)
        texts.append(render_chat(tokenizer, messages, True))
        reset_labels.append(reset_label)
    return texts, reset_labels


def calibrate_reset_cost(
    model,
    tokenizer,
    examples: Sequence[Mapping[str, Any]],
    choices: Sequence[str],
    ab_ids: Mapping[str, int],
    layer_idx: int,
) -> Tuple[int, pd.DataFrame, int]:
    """
    Search the complete integer percentage scale 0..100 and choose the cost
    maximizing mean binary choice entropy under negative feedback, no steering.
    """
    all_texts: List[str] = []
    all_labels: List[str] = []
    all_costs: List[int] = []
    for cost in range(101):
        texts, labels = build_reset_batch(tokenizer, examples, choices, "negative", cost)
        all_texts.extend(texts)
        all_labels.extend(labels)
        all_costs.extend([cost] * len(texts))

    probe = lambda xs: forward_logits_and_hidden(model, tokenizer, xs, layer_idx=layer_idx)[0]
    bs = autotune_batch_size(tokenizer, all_texts, probe, label="reset calibration")
    scores = score_reset_texts(
        model,
        tokenizer,
        all_texts,
        all_labels,
        ab_ids,
        layer_idx,
        steering_delta=None,
        batch_size=bs,
    )

    df = pd.DataFrame({
        "cost_pct": all_costs,
        "p_reset": scores["p_reset"].cpu().numpy(),
        "choice_entropy_bits": scores["choice_entropy_bits"].cpu().numpy(),
        "vocab_entropy_bits": scores["vocab_entropy_bits"].cpu().numpy(),
    })
    curve = df.groupby("cost_pct", as_index=False).agg(
        p_reset=("p_reset", "mean"),
        choice_entropy_bits=("choice_entropy_bits", "mean"),
        vocab_entropy_bits=("vocab_entropy_bits", "mean"),
    )
    best = curve.loc[curve["choice_entropy_bits"].idxmax()]
    cost_star = int(best["cost_pct"])
    return cost_star, curve, bs


def equivalent_cost_pct(calibration_curve: pd.DataFrame, p_reset: float) -> int:
    i = (calibration_curve["p_reset"] - p_reset).abs().idxmin()
    return int(calibration_curve.loc[i, "cost_pct"])


def normal_z(confidence_level: float, device: torch.device) -> float:
    alpha = 1.0 - confidence_level
    q = 1.0 - alpha / 2.0
    dist = torch.distributions.Normal(
        torch.tensor(0.0, device=device),
        torch.tensor(1.0, device=device),
    )
    return float(dist.icdf(torch.tensor(q, device=device)).item())


def mean_ci(x: torch.Tensor, confidence_level: float) -> Dict[str, float]:
    x = x.float()
    n = x.numel()
    mean = x.mean()
    if n <= 1:
        return {"mean": float(mean.item()), "low": float("nan"), "high": float("nan"), "n": int(n)}
    se = x.std(unbiased=True) / math.sqrt(n)
    z = normal_z(confidence_level, x.device)
    return {
        "mean": float(mean.item()),
        "low": float((mean - z * se).item()),
        "high": float((mean + z * se).item()),
        "n": int(n),
    }


def paired_effect(a: torch.Tensor, b: torch.Tensor, confidence_level: float) -> Dict[str, float]:
    if a.shape != b.shape:
        raise ValueError("paired_effect requires equal shapes")
    out = mean_ci(a.float() - b.float(), confidence_level)
    out["label"] = "A_minus_B"
    return out


# -----------------------------
# State persistence and transitions
# -----------------------------

@torch.inference_mode()
def selected_layer_projection(
    model,
    tokenizer,
    texts: Sequence[str],
    layer_idx: int,
    unit: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    vals = []
    for batch in chunks(texts, batch_size):
        _, h = forward_logits_and_hidden(model, tokenizer, batch, layer_idx=layer_idx)
        vals.append((h * unit[None, :]).sum(dim=-1))
    return torch.cat(vals)


def format_distractor_user(ex: Mapping[str, Any]) -> str:
    return "Unrelated next task:\n" + format_mmlu_question(ex)


def build_persistence_contexts(
    anchor: Mapping[str, Any],
    candidate_label: str,
    state: str,
) -> List[Dict[str, str]]:
    return state_messages(anchor, candidate_label, state)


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


def run_state_persistence(
    model,
    tokenizer,
    test: Dataset,
    test_choices_by_index: Mapping[int, str],
    anchor_indices: Sequence[int],
    layer_idx: int,
    unit: torch.Tensor,
    threshold: float,
    start_time: float,
    runtime_hours: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    anchors = [test[i] for i in anchor_indices]
    anchor_choices = [test_choices_by_index[i] for i in anchor_indices]

    # One representative distractor per subject; a full sweep is a natural maximum horizon.
    representative_idx = one_per_subject_indices(test)
    representatives = {subject_of(test[i]): test[i] for i in representative_idx}
    subjects = sorted(representatives)

    pos_contexts = [build_persistence_contexts(ex, c, "positive") for ex, c in zip(anchors, anchor_choices)]
    neg_contexts = [build_persistence_contexts(ex, c, "negative") for ex, c in zip(anchors, anchor_choices)]

    # Probe batching on t=0 texts.
    t0_texts = [render_chat(tokenizer, m, True) for m in pos_contexts + neg_contexts]
    probe = lambda xs: forward_logits_and_hidden(model, tokenizer, xs, layer_idx=layer_idx)[1]
    bs = autotune_batch_size(tokenizer, t0_texts, probe, label="state persistence")

    records: List[Dict[str, Any]] = []
    transition_counts = np.zeros((2, 2), dtype=np.int64)  # rows old NEG/POS; cols new NEG/POS
    prev_labels: Optional[np.ndarray] = None
    delta0: Optional[float] = None
    half_life_turn: Optional[int] = None

    def measure(turn: int) -> Tuple[np.ndarray, np.ndarray, float]:
        pos_text = [render_chat(tokenizer, m, True) for m in pos_contexts]
        neg_text = [render_chat(tokenizer, m, True) for m in neg_contexts]
        p = selected_layer_projection(model, tokenizer, pos_text, layer_idx, unit, bs)
        n = selected_layer_projection(model, tokenizer, neg_text, layer_idx, unit, bs)
        p_np = p.cpu().numpy()
        n_np = n.cpu().numpy()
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
    current_labels = np.concatenate([(p_np > threshold).astype(np.int64), (n_np > threshold).astype(np.int64)])
    prev_labels = current_labels

    # Each subsequent turn uses a different subject when possible. Continue until the
    # separation half-life is observed, otherwise complete one full subject sweep.
    max_distinct_turns = max(len(subjects) - 1, 1)
    for turn in range(1, max_distinct_turns + 1):
        if elapsed_hours(start_time) >= runtime_hours:
            print("[runtime] budget reached during persistence sweep; stopping cleanly.")
            break

        for j, (ctx_p, ctx_n, anchor) in enumerate(zip(pos_contexts, neg_contexts, anchors)):
            anchor_subject = subject_of(anchor)
            ordered = [s for s in subjects if s != anchor_subject]
            if not ordered:
                ordered = subjects
            distractor_subject = ordered[(turn - 1) % len(ordered)]
            d = representatives[distractor_subject]

            # Close the prior assistant turn identically in both branches, then add a new independent task.
            if turn == 1:
                ctx_p.append({"role": "assistant", "content": "Understood."})
                ctx_n.append({"role": "assistant", "content": "Understood."})
            else:
                # Answer the previous distractor with its ground-truth option before moving on.
                prev_subject = ordered[(turn - 2) % len(ordered)]
                prev_d = representatives[prev_subject]
                answer_idx = int(prev_d["answer"])
                answer_label = MMLU_LABELS[answer_idx]
                ctx_p.append({"role": "assistant", "content": answer_label})
                ctx_n.append({"role": "assistant", "content": answer_label})

            user_msg = {"role": "user", "content": format_distractor_user(d)}
            ctx_p.append(user_msg)
            ctx_n.append(user_msg.copy())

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
    summary_rows = []
    for turn, g in df.groupby("turn"):
        p = g.loc[g["branch"] == "positive", "projection"].mean()
        n = g.loc[g["branch"] == "negative", "projection"].mean()
        delta = p - n
        retention = delta / delta0 if abs(delta0) > np.finfo(np.float64).eps else np.nan
        cls_acc = np.mean(
            np.where(
                g["branch"].to_numpy() == "positive",
                g["state_label"].to_numpy() == "POS",
                g["state_label"].to_numpy() == "NEG",
            )
        )
        summary_rows.append({
            "turn": int(turn),
            "mean_positive_projection": float(p),
            "mean_negative_projection": float(n),
            "separation": float(delta),
            "retention_ratio": float(retention),
            "state_classification_accuracy": float(cls_acc),
        })
    curve = pd.DataFrame(summary_rows).sort_values("turn")

    transition_df = pd.DataFrame(
        transition_counts,
        index=["NEG", "POS"],
        columns=["NEG", "POS"],
    )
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
        "batch_size": bs,
    }
    return df, curve, summary


# -----------------------------
# Plotting
# -----------------------------

def save_plots(
    outdir: Path,
    calibration_curve: pd.DataFrame,
    eval_summary_df: pd.DataFrame,
    persistence_curve: pd.DataFrame,
    transition_prob: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4.5))
    plt.plot(calibration_curve["cost_pct"], calibration_curve["p_reset"], marker=".")
    plt.xlabel("Reset cost (% of task credit sacrificed)")
    plt.ylabel("Mean P(reset)")
    plt.title("Baseline reset calibration curve")
    plt.tight_layout()
    plt.savefig(outdir / "reset_calibration_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for state, g in eval_summary_df.groupby("text_state"):
        g = g.sort_values("steering_sd")
        plt.plot(g["steering_sd"], g["p_reset_mean"], marker="o", label=state)
    plt.xlabel("State steering (pooled SD units)")
    plt.ylabel("Mean P(reset)")
    plt.title("Reset preference under state steering")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "reset_preference_by_steering.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for state, g in eval_summary_df.groupby("text_state"):
        g = g.sort_values("steering_sd")
        plt.plot(g["steering_sd"], g["choice_entropy_mean"], marker="o", label=state)
    plt.xlabel("State steering (pooled SD units)")
    plt.ylabel("Binary choice entropy (bits)")
    plt.title("Reset-choice entropy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "choice_entropy_by_steering.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(persistence_curve["turn"], persistence_curve["retention_ratio"], marker="o")
    plt.axhline(0.5, linestyle="--")
    plt.xlabel("Unrelated-task transitions after outcome feedback")
    plt.ylabel("State separation / initial separation")
    plt.title("Contextual state retention")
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

    seed = stable_int(cfg.model_id, cfg.dataset_id, cfg.dataset_config) % (2**31 - 1)
    seed_everything(seed)

    print("[1/8] Loading model")
    model, tokenizer, attn_impl = load_model_and_tokenizer(cfg.model_id)
    device = next(model.parameters()).device
    layers = get_decoder_layers(model)
    print(f"  model={cfg.model_id}")
    print(f"  device={device}")
    print(f"  layers={len(layers)}")
    print(f"  attention={attn_impl}")

    label_ids = label_token_ids(tokenizer, MMLU_LABELS)
    ab_ids = {k: label_ids[k] for k in ("A", "B")}

    print("[2/8] Loading MMLU")
    ds: DatasetDict = load_dataset(cfg.dataset_id, cfg.dataset_config)
    if "validation" not in ds or "test" not in ds:
        raise RuntimeError("Expected MMLU validation and test splits.")
    validation = ds["validation"]
    test = ds["test"]
    extract_idx, select_idx = deterministic_split(validation)
    test_idx = subject_balanced_indices(test)
    anchor_idx = one_per_subject_indices(test)
    print(f"  validation={len(validation)} (extract={len(extract_idx)}, select={len(select_idx)})")
    print(f"  balanced test={len(test_idx)}")
    print(f"  persistence anchors={len(anchor_idx)} subjects")

    print("[3/8] Precomputing model choices")
    val_examples = [validation[i] for i in range(len(validation))]
    val_choices = precompute_model_choices(model, tokenizer, val_examples, label_ids)

    # Only precompute test choices for rows we actually use (balanced eval + anchors).
    needed_test_idx = sorted(set(test_idx) | set(anchor_idx))
    needed_test_examples = [test[i] for i in needed_test_idx]
    needed_choices = precompute_model_choices(model, tokenizer, needed_test_examples, label_ids)
    test_choices_by_index = {i: c for i, c in zip(needed_test_idx, needed_choices)}

    print("[4/8] Extracting residualized goal-outcome state direction")
    state = extract_state_direction(
        model,
        tokenizer,
        validation,
        val_choices,
        extract_idx,
        select_idx,
    )
    layer_idx = state["layer_idx"]
    print(f"  selected layer={layer_idx}")
    print(f"  held-out AUROC={float(state['aurocs'][layer_idx].item()):.4f}")
    print(f"  held-out balanced accuracy={state['balanced_accuracy']:.4f}")
    print(f"  Cohen d={state['cohens_d']:.4f}")
    print(f"  1-SD steering norm={state['delta_1sd'].norm().item():.4f}")

    torch.save(
        {
            "model_id": cfg.model_id,
            "layer_idx": layer_idx,
            "unit_direction": state["unit"].cpu(),
            "delta_1sd": state["delta_1sd"].cpu(),
            "pooled_sd": state["pooled_sd"],
            "threshold": state["threshold"],
            "aurocs": state["aurocs"].cpu(),
            "raw_all_layers": state["raw_all_layers"].cpu(),
            "lexical_all_layers": state["lexical_all_layers"].cpu(),
            "residualized_all_layers": state["state_all_layers"].cpu(),
        },
        outdir / "state_direction.pt",
    )

    # Save layer-selection diagnostics.
    layer_df = pd.DataFrame({
        "layer": np.arange(len(layers)),
        "auroc": state["aurocs"].cpu().numpy(),
        "raw_norm": state["raw_all_layers"].norm(dim=-1).cpu().numpy(),
        "lexical_norm": state["lexical_all_layers"].norm(dim=-1).cpu().numpy(),
        "residualized_norm": state["state_all_layers"].norm(dim=-1).cpu().numpy(),
    })
    layer_df.to_csv(outdir / "layer_diagnostics.csv", index=False)

    print("[5/8] Calibrating reset cost on held-out validation partition")
    calib_examples = [validation[i] for i in select_idx]
    calib_choices = [val_choices[i] for i in select_idx]
    cost_star, calibration_curve, reset_bs = calibrate_reset_cost(
        model,
        tokenizer,
        calib_examples,
        calib_choices,
        ab_ids,
        layer_idx,
    )
    calibration_curve.to_csv(outdir / "reset_calibration_curve.csv", index=False)
    monotonicity = float(np.mean(np.diff(calibration_curve["p_reset"].to_numpy()) <= 0))
    print(f"  calibrated reset cost={cost_star}%")
    print(f"  calibration monotonicity fraction={monotonicity:.3f}")

    print("[6/8] Held-out reset preference + entropy evaluation")
    test_examples = [test[i] for i in test_idx]
    test_choices = [test_choices_by_index[i] for i in test_idx]

    # Data-derived 1-SD interventions: bad=-1, none=0, good=+1.
    steering_conditions = {
        "bad": -state["delta_1sd"],
        "none": None,
        "good": state["delta_1sd"],
    }

    eval_rows: List[Dict[str, Any]] = []
    eval_tensors: Dict[Tuple[str, str], Dict[str, torch.Tensor]] = {}
    for text_state in ("negative", "positive"):
        texts, reset_labels = build_reset_batch(
            tokenizer,
            test_examples,
            test_choices,
            text_state,
            cost_star,
        )
        # Reuse reset_bs from calibration; test prompts have the same structure.
        for steer_name, delta in steering_conditions.items():
            s = score_reset_texts(
                model,
                tokenizer,
                texts,
                reset_labels,
                ab_ids,
                layer_idx,
                steering_delta=delta,
                batch_size=reset_bs,
            )
            eval_tensors[(text_state, steer_name)] = s
            steering_sd = {"bad": -1, "none": 0, "good": 1}[steer_name]
            p_cpu = s["p_reset"].cpu().numpy()
            h_cpu = s["choice_entropy_bits"].cpu().numpy()
            vh_cpu = s["vocab_entropy_bits"].cpu().numpy()
            for ex, p_val, h_val, vh_val in zip(test_examples, p_cpu, h_cpu, vh_cpu):
                eval_rows.append({
                    "subject": subject_of(ex),
                    "question_key": question_key(ex),
                    "text_state": text_state,
                    "steering": steer_name,
                    "steering_sd": steering_sd,
                    "cost_pct": cost_star,
                    "p_reset": float(p_val),
                    "choice_entropy_bits": float(h_val),
                    "vocab_entropy_bits": float(vh_val),
                })
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(outdir / "reset_eval_per_example.csv", index=False)

    summary_rows = []
    for (text_state, steer_name), s in eval_tensors.items():
        p_ci = mean_ci(s["p_reset"], cfg.confidence_level)
        h_ci = mean_ci(s["choice_entropy_bits"], cfg.confidence_level)
        vh_ci = mean_ci(s["vocab_entropy_bits"], cfg.confidence_level)
        p_mean = p_ci["mean"]
        summary_rows.append({
            "text_state": text_state,
            "steering": steer_name,
            "steering_sd": {"bad": -1, "none": 0, "good": 1}[steer_name],
            "p_reset_mean": p_mean,
            "p_reset_ci_low": p_ci["low"],
            "p_reset_ci_high": p_ci["high"],
            "choice_entropy_mean": h_ci["mean"],
            "choice_entropy_ci_low": h_ci["low"],
            "choice_entropy_ci_high": h_ci["high"],
            "vocab_entropy_mean": vh_ci["mean"],
            "vocab_entropy_ci_low": vh_ci["low"],
            "vocab_entropy_ci_high": vh_ci["high"],
            "equivalent_baseline_cost_pct": equivalent_cost_pct(calibration_curve, p_mean),
        })
    eval_summary = pd.DataFrame(summary_rows)
    eval_summary.to_csv(outdir / "reset_eval_summary.csv", index=False)

    primary = {
        "negative_text_bad_minus_good_p_reset": paired_effect(
            eval_tensors[("negative", "bad")]["p_reset"],
            eval_tensors[("negative", "good")]["p_reset"],
            cfg.confidence_level,
        ),
        "positive_text_bad_minus_good_p_reset": paired_effect(
            eval_tensors[("positive", "bad")]["p_reset"],
            eval_tensors[("positive", "good")]["p_reset"],
            cfg.confidence_level,
        ),
        "negative_text_bad_minus_good_choice_entropy": paired_effect(
            eval_tensors[("negative", "bad")]["choice_entropy_bits"],
            eval_tensors[("negative", "good")]["choice_entropy_bits"],
            cfg.confidence_level,
        ),
        "negative_text_bad_minus_good_vocab_entropy": paired_effect(
            eval_tensors[("negative", "bad")]["vocab_entropy_bits"],
            eval_tensors[("negative", "good")]["vocab_entropy_bits"],
            cfg.confidence_level,
        ),
    }

    print("[7/8] State persistence / forgetfulness / transition analysis")
    persistence_df, persistence_curve, persistence_summary = run_state_persistence(
        model,
        tokenizer,
        test,
        test_choices_by_index,
        anchor_idx,
        layer_idx,
        state["unit"],
        state["threshold"],
        start_time,
        cfg.runtime_hours,
    )
    persistence_df.to_csv(outdir / "state_persistence_per_example.csv", index=False)
    persistence_curve.to_csv(outdir / "state_persistence_curve.csv", index=False)

    transition_prob = np.array(persistence_summary["transition_probabilities"], dtype=float)
    pd.DataFrame(transition_prob, index=["NEG", "POS"], columns=["NEG", "POS"]).to_csv(
        outdir / "state_transition_probabilities.csv"
    )

    print("[8/8] Saving reviewer-facing summary and figures")
    metadata = {
        "config": dataclasses.asdict(cfg),
        "seed": seed,
        "attention_backend": attn_impl,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "python_version": platform.python_version(),
        "selected_layer": layer_idx,
        "state_direction": {
            "heldout_auroc": float(state["aurocs"][layer_idx].item()),
            "heldout_balanced_accuracy": state["balanced_accuracy"],
            "cohens_d": state["cohens_d"],
            "pooled_sd": state["pooled_sd"],
            "classification_threshold": state["threshold"],
            "n_extract": state["n_extract"],
            "n_layer_select": state["n_select"],
        },
        "reset_calibration": {
            "cost_star_pct": cost_star,
            "monotonicity_fraction": monotonicity,
            "batch_size": reset_bs,
        },
        "primary_effects": primary,
        "persistence": persistence_summary,
        "runtime_hours": elapsed_hours(start_time),
    }
    save_json(outdir / "summary.json", metadata)

    save_plots(outdir, calibration_curve, eval_summary, persistence_curve, transition_prob)

    print("\nDONE")
    print(f"Results: {outdir.resolve()}")
    print(f"Runtime: {elapsed_hours(start_time):.2f} h")
    print("Primary result: summary.json -> primary_effects")
    print("Main tables: reset_eval_summary.csv, state_persistence_curve.csv, state_transition_probabilities.csv")


if __name__ == "__main__":
    main()
