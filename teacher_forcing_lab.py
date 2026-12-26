"""
Part 2: Teacher Forcing Lab on SQuAD (Zero Training — Speed & Snowball Test)

Runs 2 experiments on real SQuAD validation examples using HuggingFaceTB/SmolLM2-1.7B:
  A. Error Snowballing: Teacher-forced vs. Self-fed token-by-token scoring on 16 multi-token answers
  B. GPU Speed Race: 1 parallel Teacher-Forced pass vs. T sequential Self-Fed passes (with & without KV cache)
"""

import json
import math
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
NUM_EXAMPLES = 16


def format_prompt(context: str, question: str) -> str:
    return f"Passage: {context}\nQuestion: {question}\nAnswer: "


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    squad = load_dataset("rajpurkar/squad", split="validation")

    # Pick 16 diverse SQuAD examples with multi-token answers (>= 3 tokens, including Super Bowl 50)
    picked = []
    seen_titles = set()
    for row in squad:
        ans = row["answers"]["text"][0].strip()
        if row["title"] in seen_titles:
            continue
        ans_ids = tokenizer.encode(ans, add_special_tokens=False)
        if 3 <= len(ans_ids) <= 12:
            picked.append(row)
            seen_titles.add(row["title"])
        if len(picked) == NUM_EXAMPLES:
            break

    # =========================================================================
    # EXPERIMENT A: Error Snowballing (Teacher-Forced vs. Self-Fed)
    # =========================================================================
    snowball_results = []
    with torch.no_grad():
        for idx, row in enumerate(picked):
            prompt = format_prompt(row["context"], row["question"])
            answer = row["answers"]["text"][0].strip()

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(answer, add_special_tokens=False)
            T = len(target_ids)

            # 1) Teacher-Forced: ONE parallel forward pass on [prompt + true_answer]
            full_ids = torch.tensor([prompt_ids + target_ids], device=device)
            tf_logits = model(full_ids).logits[0].float()
            # Position len(prompt_ids)-1 predicts target_ids[0], etc.
            tf_losses = []
            tf_probs = []
            for t in range(T):
                pos = len(prompt_ids) - 1 + t
                p = F.softmax(tf_logits[pos], dim=-1)[target_ids[t]].item()
                tf_probs.append(p)
                tf_losses.append(-math.log(max(p, 1e-30)))

            # 2) Self-Fed: Feed the model's OWN greedy guess into the next step
            cur_ids = list(prompt_ids)
            sf_losses = []
            sf_probs = []
            sf_guesses = []
            for t in range(T):
                inp = torch.tensor([cur_ids], device=device)
                last_logits = model(inp).logits[0, -1].float()
                probs = F.softmax(last_logits, dim=-1)
                p_true = probs[target_ids[t]].item()
                guess_id = probs.argmax().item()
                sf_probs.append(p_true)
                sf_losses.append(-math.log(max(p_true, 1e-30)))
                sf_guesses.append(tokenizer.decode([guess_id]))
                cur_ids.append(guess_id)

            token_trace = []
            for t in range(T):
                token_trace.append({
                    "step": t + 1,
                    "target": tokenizer.decode([target_ids[t]]),
                    "tf_p": round(tf_probs[t], 5),
                    "tf_loss": round(tf_losses[t], 4),
                    "sf_guess": sf_guesses[t],
                    "sf_p": round(sf_probs[t], 5),
                    "sf_loss": round(sf_losses[t], 4),
                })

            snowball_results.append({
                "idx": idx,
                "title": row["title"],
                "question": row["question"],
                "answer": answer,
                "self_fed_text": "".join(sf_guesses),
                "num_tokens": T,
                "tf_avg_loss": round(sum(tf_losses) / T, 4),
                "sf_avg_loss": round(sum(sf_losses) / T, 4),
                "token_trace": token_trace,
            })

    avg_tf_loss = sum(r["tf_avg_loss"] for r in snowball_results) / len(snowball_results)
    avg_sf_loss = sum(r["sf_avg_loss"] for r in snowball_results) / len(snowball_results)

    # =========================================================================
    # EXPERIMENT B: GPU Speed Race (Batch of 16 SQuAD passages)
    # =========================================================================
    # Build a clean fixed-shape batch [B=16, prompt_len=128] from our 16 SQuAD examples
    BATCH_SIZE = 16
    PROMPT_LEN = 128
    batch_prompts = []
    for row in picked[:BATCH_SIZE]:
        ids = tokenizer.encode(format_prompt(row["context"], row["question"]), add_special_tokens=False)
        if len(ids) >= PROMPT_LEN:
            ids = ids[:PROMPT_LEN]
        else:
            ids = [tokenizer.pad_token_id] * (PROMPT_LEN - len(ids)) + ids
        batch_prompts.append(ids)

    prompt_batch = torch.tensor(batch_prompts, device=device)
    speed_results = []

    for T_steps in [16, 32]:
        # Fake/real target slice of length T_steps (same shape as real answers)
        target_batch = torch.randint(100, 10000, (BATCH_SIZE, T_steps), device=device)
        full_batch = torch.cat([prompt_batch, target_batch], dim=1)

        with torch.no_grad():
            # Warmup
            _ = model(full_batch)
            torch.cuda.synchronize()

            # 1) Teacher-Forced: 1 single parallel forward pass
            RUNS = 5
            t0 = time.perf_counter()
            for _ in range(RUNS):
                _ = model(full_batch)
                torch.cuda.synchronize()
            tf_ms = (time.perf_counter() - t0) * 1000.0 / RUNS

            # 2) Self-Fed WITH KV-Cache: 1 prefill + (T-1) decode steps
            t0 = time.perf_counter()
            for _ in range(RUNS):
                out = model(prompt_batch, use_cache=True)
                past_kv = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _step in range(T_steps - 1):
                    out = model(next_tok, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize()
            sf_kv_ms = (time.perf_counter() - t0) * 1000.0 / RUNS

            # 3) Self-Fed NAIVE (no KV-cache, re-running full sequence each step)
            t0 = time.perf_counter()
            cur = prompt_batch.clone()
            for _step in range(T_steps):
                out = model(cur, use_cache=False)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=1)
            torch.cuda.synchronize()
            sf_naive_ms = (time.perf_counter() - t0) * 1000.0

        speed_results.append({
            "T_tokens": T_steps,
            "batch_size": BATCH_SIZE,
            "prompt_len": PROMPT_LEN,
            "tf_ms": round(tf_ms, 2),
            "sf_kv_ms": round(sf_kv_ms, 2),
            "sf_naive_ms": round(sf_naive_ms, 2),
            "speedup_vs_kv": round(sf_kv_ms / tf_ms, 2),
            "speedup_vs_naive": round(sf_naive_ms / tf_ms, 2),
        })

    # --- Print Clean Summary ---
    print("\n" + "=" * 72)
    print("EXPERIMENT A: Error Snowballing (16 Multi-Token SQuAD Answers)")
    print("=" * 72)
    print(f"16-Example Avg Teacher-Forced Loss: {avg_tf_loss:.4f}")
    print(f"16-Example Avg Self-Fed       Loss: {avg_sf_loss:.4f} ({avg_sf_loss/avg_tf_loss:.2f}x worse!)")

    hero = snowball_results[0]
    print(f"\nHero Example: [{hero['title']}] Target = {hero['answer']!r} | Self-Fed Output = {hero['self_fed_text']!r}")
    print(f"{'Step':<5} {'Target':<12} {'TF p':>8} {'TF loss':>9} | {'SF Guess':<12} {'SF p':>8} {'SF loss':>9}")
    for r in hero["token_trace"]:
        print(f"{r['step']:<5} {r['target']!r:<12} {r['tf_p']:>8.4f} {r['tf_loss']:>9.4f} | {r['sf_guess']!r:<12} {r['sf_p']:>8.4f} {r['sf_loss']:>9.4f}")

    print("\n" + "=" * 72)
    print("EXPERIMENT B: GPU Speed Race (Batch=16, Prompt=128 tokens)")
    print("=" * 72)
    for s in speed_results:
        print(
            f"T={s['T_tokens']:2d} tokens | Teacher-Forced (1 pass): {s['tf_ms']:7.2f} ms | "
            f"Self-Fed+KV ({s['T_tokens']} passes): {s['sf_kv_ms']:7.2f} ms ({s['speedup_vs_kv']}x slower) | "
            f"Self-Fed Naive: {s['sf_naive_ms']:8.2f} ms ({s['speedup_vs_naive']}x slower)"
        )

    payload = {
        "model": MODEL_ID,
        "dataset": "rajpurkar/squad (validation)",
        "avg_tf_loss": round(avg_tf_loss, 4),
        "avg_sf_loss": round(avg_sf_loss, 4),
        "snowball_ratio": round(avg_sf_loss / avg_tf_loss, 2),
        "hero": hero,
        "all_examples": snowball_results,
        "speed_results": speed_results,
    }
    print("\n---JSON_START---")
    print(json.dumps(payload))
    print("---JSON_END---")


if __name__ == "__main__":
    main()
