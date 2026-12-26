"""
Part 1: Fine-Tuning Loss Microscope on SQuAD (Zero Training — Pure X-Ray)

Runs 4 checks on 10 real SQuAD validation examples using HuggingFaceTB/SmolLM2-1.7B:
  1. Token-by-token loss table (p_correct, top wrong guess, -ln(p), and <STOP> penalty)
  2. Manual mean(-ln(p_correct)) vs. PyTorch F.cross_entropy(ignore_index=-100) exact match
  3. Live single-backward-pass logits.grad proof (prompt=0.0, answer tokens = (p - 1) / N)
  4. Live fp16 & fp32 probability-multiplication underflow cliff vs. safe log-loss sum
"""

import json
import math
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
NUM_EXAMPLES = 10


def format_prompt(context: str, question: str) -> str:
    return f"Passage: {context}\nQuestion: {question}\nAnswer: "


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    print(f"Loading model: {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    print("Loading SQuAD validation split (rajpurkar/squad) ...")
    squad = load_dataset("rajpurkar/squad", split="validation")

    # Pick 10 diverse examples (spread across articles, preferring multi-token answers)
    picked = []
    seen_titles = set()
    for row in squad:
        ans = row["answers"]["text"][0].strip()
        if row["title"] in seen_titles:
            continue
        # Ensure at least 2 tokens so we see multi-token answers clearly
        if len(tokenizer.encode(ans, add_special_tokens=False)) >= 2:
            picked.append(row)
            seen_titles.add(row["title"])
        if len(picked) == NUM_EXAMPLES:
            break

    all_summaries = []
    hero_report = None
    max_manual_vs_pytorch_diff = 0.0

    for idx, row in enumerate(picked):
        prompt = format_prompt(row["context"], row["question"])
        answer = row["answers"]["text"][0].strip()

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        full_ids = prompt_ids + answer_ids

        # Labels: mask prompt tokens with -100 so loss is computed ONLY on answer + <STOP>
        labels = [-100] * len(prompt_ids) + answer_ids

        input_tensor = torch.tensor([full_ids], device=device)
        label_tensor = torch.tensor([labels], device=device)

        # Forward pass (keep gradients enabled ONLY on the hero example so we can inspect logits.grad)
        is_hero = (idx == 0)
        if is_hero:
            model.zero_grad(set_to_none=True)
            outputs = model(input_tensor)
            # Cast logits to fp32 for exact loss & gradient math
            logits = outputs.logits[0].float()
            logits.retain_grad()
        else:
            with torch.no_grad():
                outputs = model(input_tensor)
                logits = outputs.logits[0].float()

        # Standard causal LM shift: logit at position t predicts token at position t + 1
        shift_logits = logits[:-1]          # shape: [seq_len - 1, vocab_size]
        shift_labels = label_tensor[0, 1:]  # shape: [seq_len - 1]

        # --- Check 2: PyTorch Cross-Entropy Loss ---
        pytorch_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        # --- Check 1 & 2: Manual -ln(p_correct) on every answer token ---
        probs = F.softmax(shift_logits, dim=-1)
        answer_positions = (shift_labels != -100).nonzero(as_tuple=True)[0]
        num_ans = len(answer_positions)

        manual_token_losses = []
        token_rows = []
        for pos in answer_positions.tolist():
            target_id = shift_labels[pos].item()
            p_correct = probs[pos, target_id].item()
            top_prob, top_id = probs[pos].max(dim=-1)
            tok_loss = -math.log(max(p_correct, 1e-30))
            manual_token_losses.append(tok_loss)

            target_str = "<STOP>" if target_id == tokenizer.eos_token_id else tokenizer.decode([target_id])
            top_str = "<STOP>" if top_id.item() == tokenizer.eos_token_id else tokenizer.decode([top_id.item()])
            token_rows.append({
                "pos": pos,
                "target": target_str,
                "p_correct": round(p_correct, 6),
                "top_guess": top_str,
                "top_prob": round(top_prob.item(), 6),
                "is_top1": (top_id.item() == target_id),
                "loss": round(tok_loss, 6),
            })

        manual_loss = sum(manual_token_losses) / num_ans
        diff = abs(manual_loss - pytorch_loss.item())
        max_manual_vs_pytorch_diff = max(max_manual_vs_pytorch_diff, diff)

        content_losses = [r["loss"] for r in token_rows[:-1]]
        stop_loss = token_rows[-1]["loss"]
        stop_prob = token_rows[-1]["p_correct"]

        all_summaries.append({
            "idx": idx,
            "title": row["title"],
            "question": row["question"],
            "answer": answer,
            "prompt_tokens": len(prompt_ids),
            "answer_tokens": num_ans,
            "pytorch_loss": round(pytorch_loss.item(), 6),
            "manual_loss": round(manual_loss, 6),
            "abs_diff": diff,
            "avg_content_loss": round(sum(content_losses) / len(content_losses), 4),
            "stop_prob": round(stop_prob, 6),
            "stop_loss": round(stop_loss, 4),
            "top1_content_hits": sum(1 for r in token_rows[:-1] if r["is_top1"]),
            "num_content_tokens": len(token_rows) - 1,
        })

        # --- Check 3: Live Single-Backward-Pass logits.grad Proof (Hero Example) ---
        if is_hero:
            pytorch_loss.backward()
            grad = logits.grad  # shape: [seq_len, vocab_size]

            # Check masked prompt positions (0 .. len(prompt_ids)-2 in shift space)
            prompt_max_grad = grad[: len(prompt_ids) - 1].abs().max().item()

            grad_rows = []
            for r in token_rows:
                pos = r["pos"]
                target_id = shift_labels[pos].item()
                actual_grad = grad[pos, target_id].item()
                expected_grad = (r["p_correct"] - 1.0) / num_ans
                grad_rows.append({
                    "target": r["target"],
                    "p_correct": r["p_correct"],
                    "actual_grad": round(actual_grad, 6),
                    "expected_grad": round(expected_grad, 6),
                    "grad_diff": abs(actual_grad - expected_grad),
                })

            # --- Check 4: Live Underflow Cliff across the full SQuAD passage ---
            with torch.no_grad():
                all_target_ids = input_tensor[0, 1:]
                all_probs = F.softmax(logits[:-1].detach(), dim=-1)
                seq_p = all_probs[torch.arange(len(all_target_ids), device=device), all_target_ids]

                prod_fp16 = torch.tensor(1.0, dtype=torch.float16, device=device)
                prod_fp32 = torch.tensor(1.0, dtype=torch.float32, device=device)
                log_loss_sum = 0.0
                fp16_zero_at = None
                fp32_zero_at = None
                underflow_trace = []

                for step_i, p_val in enumerate(seq_p.tolist(), start=1):
                    prod_fp16 = prod_fp16 * torch.tensor(p_val, dtype=torch.float16, device=device)
                    prod_fp32 = prod_fp32 * torch.tensor(p_val, dtype=torch.float32, device=device)
                    log_loss_sum += -math.log(max(p_val, 1e-30))

                    if fp16_zero_at is None and prod_fp16.item() == 0.0:
                        fp16_zero_at = step_i
                    if fp32_zero_at is None and prod_fp32.item() == 0.0:
                        fp32_zero_at = step_i

                    if step_i <= 60 or step_i % 10 == 0 or step_i == len(seq_p):
                        underflow_trace.append({
                            "step": step_i,
                            "p_tok": round(p_val, 5),
                            "prod_fp16": float(prod_fp16.item()),
                            "prod_fp32": float(prod_fp32.item()),
                            "log_loss_sum": round(log_loss_sum, 4),
                        })

            hero_report = {
                "title": row["title"],
                "question": row["question"],
                "answer": answer,
                "prompt_tokens": len(prompt_ids),
                "answer_tokens": num_ans,
                "pytorch_loss": round(pytorch_loss.item(), 6),
                "manual_loss": round(manual_loss, 6),
                "abs_diff": diff,
                "token_rows": token_rows,
                "prompt_max_grad": prompt_max_grad,
                "grad_rows": grad_rows,
                "total_seq_tokens": len(seq_p),
                "fp16_zero_at": fp16_zero_at,
                "fp32_zero_at": fp32_zero_at,
                "final_log_loss_sum": round(log_loss_sum, 4),
                "underflow_trace": underflow_trace,
            }

    # --- Print Clean Human-Readable Report ---
    print("\n" + "=" * 72)
    print(f"HERO SQuAD EXAMPLE: [{hero_report['title']}]")
    print(f"Q: {hero_report['question']}")
    print(f"Target Answer: '{hero_report['answer']}' (+ <STOP>)")
    print(f"Prompt tokens (MASKED -100): {hero_report['prompt_tokens']} | Answer tokens: {hero_report['answer_tokens']}")
    print("=" * 72)

    print("\n[CHECK 1] Token-by-Token Loss Table:")
    print(f"{'Target':<16} {'p_correct':>10} {'Top Guess':<16} {'Top p':>8} {'Hit?':>6} {'-ln(p)':>9}")
    for r in hero_report["token_rows"]:
        print(f"{r['target']!r:<16} {r['p_correct']:>10.4f} {r['top_guess']!r:<16} {r['top_prob']:>8.4f} {str(r['is_top1']):>6} {r['loss']:>9.4f}")

    print("\n[CHECK 2] Manual mean(-ln(p)) vs. PyTorch F.cross_entropy (10 SQuAD examples):")
    print(f"Hero Manual:  {hero_report['manual_loss']:.6f}")
    print(f"Hero PyTorch: {hero_report['pytorch_loss']:.6f}")
    print(f"Max abs diff across all 10 examples: {max_manual_vs_pytorch_diff:.2e}")

    avg_content = sum(s["avg_content_loss"] for s in all_summaries) / len(all_summaries)
    avg_stop = sum(s["stop_loss"] for s in all_summaries) / len(all_summaries)
    avg_stop_p = sum(s["stop_prob"] for s in all_summaries) / len(all_summaries)
    print(f"10-Example Avg Content Token Loss: {avg_content:.4f}")
    print(f"10-Example Avg <STOP>  Token Loss: {avg_stop:.4f} (avg p_stop = {avg_stop_p:.5f})")

    print("\n[CHECK 3] Single loss.backward() -> logits.grad Proof:")
    print(f"Max |grad| on ALL {hero_report['prompt_tokens']-1} masked prompt tokens: {hero_report['prompt_max_grad']:.1e}")
    print(f"{'Target':<16} {'p_correct':>10} {'actual grad':>13} {'(p-1)/N':>13} {'diff':>10}")
    for g in hero_report["grad_rows"]:
        print(f"{g['target']!r:<16} {g['p_correct']:>10.4f} {g['actual_grad']:>13.6f} {g['expected_grad']:>13.6f} {g['grad_diff']:>10.2e}")

    print("\n[CHECK 4] Live Probability Underflow Cliff (Full Passage):")
    print(f"Total tokens checked: {hero_report['total_seq_tokens']}")
    print(f"fp16 product hit 0.0 at token: {hero_report['fp16_zero_at']}")
    print(f"fp32 product hit 0.0 at token: {hero_report['fp32_zero_at']}")
    print(f"Safe sum(-ln(p)) at final token: {hero_report['final_log_loss_sum']:.2f}")

    output_payload = {
        "model": MODEL_ID,
        "dataset": "rajpurkar/squad (validation)",
        "max_manual_vs_pytorch_diff": max_manual_vs_pytorch_diff,
        "avg_content_loss": round(avg_content, 4),
        "avg_stop_loss": round(avg_stop, 4),
        "avg_stop_prob": round(avg_stop_p, 6),
        "hero": hero_report,
        "summaries": all_summaries,
    }
    print("\n---JSON_START---")
    print(json.dumps(output_payload))
    print("---JSON_END---")


if __name__ == "__main__":
    main()
