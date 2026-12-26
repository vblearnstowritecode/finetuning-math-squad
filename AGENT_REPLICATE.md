# Agent Replication Guide: `finetuning-math-squad`

Exact instructions to verify math locally and reproduce all three live GPU fine-tuning experiments on `HuggingFaceTB/SmolLM2-1.7B` with SQuAD.

## Prerequisites & Hardware
- **Local unit tests:** Python 3.10+, zero external packages, zero GPU.
- **GPU experiments:** Any CUDA GPU with ≥16 GB VRAM (originally verified on NVIDIA Tesla T4; ~`0.13 CU` total on Colab, ~`53s` for the Part 3 LoRA race).

## Environment Setup
```bash
pip install torch transformers datasets
```

## 1. Local Verification (CPU, No Dependencies)
```bash
python test_loss_math.py
```
Verifies manual cross-entropy `-ln(p_correct)`, `-100` masking, and exact per-token gradient `(p - 1) / N`.

## 2. Live GPU Experiments (CUDA)
Run the three experiment scripts in order:
```bash
# Part 1: Token-by-token loss, <STOP> probability, single-backprop lanes, fp16/fp32 underflow cliff
python loss_microscope.py

# Part 2: Teacher-forced vs. self-fed error snowballing (16 SQuAD answers) & T4 speed race
python teacher_forcing_lab.py

# Part 3: Head-to-head LoRA (r=16, 0.37% params, 200 train / 50 unseen val) Unmasked vs. Prompt-Masked (-100)
python masking_race.py
```

## Key File Map
- `test_loss_math.py` — Pure-Python unit tests for masked cross-entropy and gradient math.
- `loss_microscope.py` — Part 1 GPU script (`SmolLM2-1.7B` on SQuAD: loss, `<STOP>`, single-backprop gradients, underflow).
- `teacher_forcing_lab.py` — Part 2 GPU script (error snowballing + parallel prefill vs. KV-cached/naive decode benchmark).
- `masking_race.py` — Part 3 GPU script (LoRA `r=16` training race: unmasked vs. `-100` prompt-masked).
- `part1_run_output.txt`, `part2_run_output.txt`, `part3_run_output.txt` — Saved Tesla T4 console logs.
- `images/` — Six benchmark charts (`finding1_token_loss.png` through `part3_masking_race.png`).
