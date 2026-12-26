"""
Part 3: Prompt-Masked (-100) vs. Unmasked Fine-Tuning Race on SQuAD

Trains two IDENTICAL LoRA runs on HuggingFaceTB/SmolLM2-1.7B using 200 real SQuAD train examples
and grades both on 50 strictly unseen SQuAD validation examples:
  - Baseline: Untouched base model (0 steps)
  - Run A (Unmasked): computes cross-entropy loss on BOTH prompt + answer tokens
  - Run B (Prompt-Masked): masks prompt tokens with -100, computing loss ONLY on answer + <STOP>
"""

import copy
import json
import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
SEED = 42
NUM_TRAIN = 200
NUM_EVAL = 50
MAX_TOKENS = 256
EPOCHS = 2
GRAD_ACCUM = 8
LR = 3e-4
LORA_R = 16
LORA_ALPHA = 32


class LoRALinear(nn.Module):
    """Minimal, readable LoRA adapter wrapping a frozen Linear layer."""

    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        # Keep trainable LoRA weights in fp32 for rock-solid AdamW stability
        self.A = nn.Parameter(torch.empty(r, base_layer.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base_layer.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return base_out + lora_out.to(base_out.dtype)


def attach_lora(model, target_names=("q_proj", "k_proj", "v_proj", "o_proj"), r=16, alpha=32):
    """Freeze base model and wrap attention projection layers with LoRA."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for module in model.modules():
        for name in target_names:
            if hasattr(module, name):
                layer = getattr(module, name)
                if isinstance(layer, nn.Linear):
                    setattr(module, name, LoRALinear(layer, r=r, alpha=alpha))
                    replaced += 1
    return replaced


def get_lora_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def load_lora_state(model, state):
    with torch.no_grad():
        for k, v in model.named_parameters():
            if v.requires_grad:
                v.copy_(state[k].to(v.device))


def format_prompt(context: str, question: str) -> str:
    return f"Passage: {context}\nQuestion: {question}\nAnswer:"


def prepare_examples(dataset, tokenizer, count, seed):
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    picked = []
    for i in indices:
        row = dataset[i]
        prompt = format_prompt(row["context"], row["question"])
        answer = " " + row["answers"]["text"][0].strip()
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(p_ids) + len(a_ids) <= MAX_TOKENS and len(a_ids) >= 2:
            picked.append({
                "title": row["title"],
                "question": row["question"],
                "answer_text": row["answers"]["text"][0].strip(),
                "all_answers": [a.strip() for a in row["answers"]["text"]],
                "prompt_ids": p_ids,
                "answer_ids": a_ids,
                "full_ids": p_ids + a_ids,
            })
        if len(picked) == count:
            break
    return picked


def normalize(s: str) -> str:
    return " ".join(s.lower().strip().strip(".,!?;:\"'").split())


@torch.no_grad()
def evaluate_model(model, tokenizer, eval_examples, device):
    model.eval()
    ans_losses = []
    stop_losses = []
    stop_probs = []
    exact_hits = 0
    contains_hits = 0
    clean_stops = 0
    gen_lengths = []
    samples = []

    for idx, ex in enumerate(eval_examples):
        full_ids = torch.tensor([ex["full_ids"]], device=device)
        labels = [-100] * len(ex["prompt_ids"]) + ex["answer_ids"]
        label_tensor = torch.tensor([labels], device=device)

        logits = model(full_ids).logits[0].float()
        shift_logits = logits[:-1]
        shift_labels = label_tensor[0, 1:]

        # Answer-only loss (always measured on answer + <STOP> for fair comparison)
        ans_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100).item()
        ans_losses.append(ans_loss)

        # <STOP> token probability and loss
        probs = F.softmax(shift_logits[-1], dim=-1)
        p_stop = probs[tokenizer.eos_token_id].item()
        stop_probs.append(p_stop)
        stop_losses.append(-math.log(max(p_stop, 1e-30)))

        # Greedy generation from prompt (max 24 new tokens)
        prompt_tensor = torch.tensor([ex["prompt_ids"]], device=device)
        gen_out = model.generate(
            prompt_tensor,
            max_new_tokens=24,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen_out[0, len(ex["prompt_ids"]):].tolist()
        stopped_cleanly = (tokenizer.eos_token_id in new_tokens)
        if stopped_cleanly:
            clean_stops += 1
            cut = new_tokens.index(tokenizer.eos_token_id)
            pred_text = tokenizer.decode(new_tokens[:cut]).strip()
            gen_lengths.append(cut)
        else:
            pred_text = tokenizer.decode(new_tokens).strip()
            gen_lengths.append(len(new_tokens))

        norm_pred = normalize(pred_text)
        norm_targets = [normalize(a) for a in ex["all_answers"]]
        is_exact = norm_pred in norm_targets
        is_contains = any(t and (t in norm_pred or norm_pred == t) for t in norm_targets)
        if is_exact:
            exact_hits += 1
        if is_contains:
            contains_hits += 1

        if idx < 6:
            samples.append({
                "question": ex["question"],
                "target": ex["answer_text"],
                "prediction": pred_text,
                "stopped_cleanly": stopped_cleanly,
                "exact": is_exact,
            })

    n = len(eval_examples)
    return {
        "exact_match_pct": round(100.0 * exact_hits / n, 1),
        "contains_acc_pct": round(100.0 * contains_hits / n, 1),
        "clean_stop_pct": round(100.0 * clean_stops / n, 1),
        "avg_gen_tokens": round(sum(gen_lengths) / n, 1),
        "avg_answer_loss": round(sum(ans_losses) / n, 4),
        "avg_stop_loss": round(sum(stop_losses) / n, 4),
        "avg_stop_prob_pct": round(100.0 * sum(stop_probs) / n, 1),
        "samples": samples,
    }


def train_run(model, train_examples, mask_prompt: bool, device):
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)

    t0 = time.perf_counter()
    prompt_tok_total = 0
    answer_tok_total = 0

    for epoch in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        for step, ex in enumerate(train_examples, start=1):
            full_ids = torch.tensor([ex["full_ids"]], device=device)
            if mask_prompt:
                labels = [-100] * len(ex["prompt_ids"]) + ex["answer_ids"]
            else:
                labels = list(ex["full_ids"])

            prompt_tok_total += len(ex["prompt_ids"])
            answer_tok_total += len(ex["answer_ids"])

            label_tensor = torch.tensor([labels], device=device)
            logits = model(full_ids).logits[0].float()
            loss = F.cross_entropy(logits[:-1], label_tensor[0, 1:], ignore_index=-100)
            (loss / GRAD_ACCUM).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_examples):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "train_seconds": elapsed,
        "prompt_tokens_seen": prompt_tok_total,
        "answer_tokens_seen": answer_tok_total,
        "pct_tokens_prompt": round(100.0 * prompt_tok_total / (prompt_tok_total + answer_tok_total), 1),
    }


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    replaced = attach_lora(model, r=LORA_R, alpha=LORA_ALPHA)
    model.to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"LoRA attached to {replaced} layers | Trainable: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    # Save the EXACT initial LoRA weights (B=0 -> identical to untouched base model!)
    init_lora = get_lora_state(model)

    print("Loading SQuAD train (200) + strictly unseen validation (50) ...")
    squad_train = load_dataset("rajpurkar/squad", split="train")
    squad_val = load_dataset("rajpurkar/squad", split="validation")
    train_examples = prepare_examples(squad_train, tokenizer, NUM_TRAIN, SEED)
    eval_examples = prepare_examples(squad_val, tokenizer, NUM_EVAL, SEED + 1)

    print("\n[0/2] Evaluating Untouched Base Model on 50 unseen SQuAD questions ...")
    base_eval = evaluate_model(model, tokenizer, eval_examples, device)
    print(f"Base   -> Exact: {base_eval['exact_match_pct']}% | Clean Stop: {base_eval['clean_stop_pct']}% | Ans Loss: {base_eval['avg_answer_loss']} | <STOP> Loss: {base_eval['avg_stop_loss']}")

    print("\n[1/2] Training Run A: UNMASKED Loss (grades prompt + answer) ...")
    load_lora_state(model, init_lora)
    unmasked_train = train_run(model, train_examples, mask_prompt=False, device=device)
    unmasked_eval = evaluate_model(model, tokenizer, eval_examples, device)
    print(f"Run A (Unmasked) -> Exact: {unmasked_eval['exact_match_pct']}% | Clean Stop: {unmasked_eval['clean_stop_pct']}% | Ans Loss: {unmasked_eval['avg_answer_loss']} | <STOP> Loss: {unmasked_eval['avg_stop_loss']} ({unmasked_train['train_seconds']}s)")

    print("\n[2/2] Training Run B: PROMPT-MASKED Loss (-100 on prompt, answer + <STOP> only) ...")
    load_lora_state(model, init_lora)
    masked_train = train_run(model, train_examples, mask_prompt=True, device=device)
    masked_eval = evaluate_model(model, tokenizer, eval_examples, device)
    print(f"Run B (Masked)   -> Exact: {masked_eval['exact_match_pct']}% | Clean Stop: {masked_eval['clean_stop_pct']}% | Ans Loss: {masked_eval['avg_answer_loss']} | <STOP> Loss: {masked_eval['avg_stop_loss']} ({masked_train['train_seconds']}s)")

    print("\n" + "=" * 72)
    print("SIDE-BY-SIDE UNSEEN SQuAD SAMPLES (First 5)")
    print("=" * 72)
    for i in range(5):
        print(f"\nQ{i+1}: {base_eval['samples'][i]['question']}")
        print(f"  Target:   {base_eval['samples'][i]['target']!r}")
        print(f"  Base:     {base_eval['samples'][i]['prediction']!r} (stop={base_eval['samples'][i]['stopped_cleanly']})")
        print(f"  Unmasked: {unmasked_eval['samples'][i]['prediction']!r} (stop={unmasked_eval['samples'][i]['stopped_cleanly']})")
        print(f"  Masked:   {masked_eval['samples'][i]['prediction']!r} (stop={masked_eval['samples'][i]['stopped_cleanly']})")

    payload = {
        "model": MODEL_ID,
        "dataset": "rajpurkar/squad (200 train / 50 unseen val)",
        "trainable_params": trainable_params,
        "total_params": total_params,
        "pct_tokens_prompt": unmasked_train["pct_tokens_prompt"],
        "base": base_eval,
        "unmasked_train": unmasked_train,
        "unmasked_eval": unmasked_eval,
        "masked_train": masked_train,
        "masked_eval": masked_eval,
    }
    print("\n---JSON_START---")
    print(json.dumps(payload))
    print("---JSON_END---")


if __name__ == "__main__":
    main()
