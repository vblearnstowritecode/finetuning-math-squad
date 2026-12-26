# Day 19: Fine-Tuning Math on SQuAD (Loss, Single-Backprop Lanes, Teacher Forcing & Prompt Masking)

Putting LLM fine-tuning math under a live **Tesla T4** microscope using `HuggingFaceTB/SmolLM2-1.7B` on real **SQuAD** (Stanford Question Answering Dataset) examples—proving **cross-entropy loss**, **one-scalar separate-lane gradients**, **GPU underflow**, **teacher forcing speed & snowballing**, and **prompt-masked (`-100`) vs. unmasked fine-tuning** (`0.13 CU` total).

---

## 1. Part 1: Token-by-Token Loss, `<STOP>`, and One-Pass Gradients

Fine-tuning computes cross-entropy loss (`-ln(p_correct)`) **only on answer + `<STOP>` tokens**, masking prompt tokens with `-100`.

![Token-by-Token Loss on SQuAD](images/finding1_token_loss.png)

* **Exact match to PyTorch:** Manual `mean(-ln(p_correct))` matched `F.cross_entropy(ignore_index=-100)` across 10 real SQuAD examples to **`2.57 × 10⁻⁷`**.
* **Why base models ramble:** Across 10 SQuAD questions, untouched `SmolLM2-1.7B` gave `<STOP>` an average probability of just **`3.6%`** (avg `<STOP>` loss **`3.59`**). Even when it nailed Nikola Tesla's birth year (`1856`, content loss `0.17`), `<STOP>` loss was **`4.01`**.

### One Scalar Loss → Separate Per-Token Gradient Lanes

Calling `loss.backward()` **once** on a single scalar (`2.79`) does **not** blur right and wrong tokens together. PyTorch's `+` gate splits the signal into parallel lanes:

![One Scalar Loss Splits into Separate Token Lanes](images/finding2_single_backprop.png)

* All **199 masked prompt tokens** received exact **`0.0000`** gradient.
* Right tokens (`ver`, `Bron`, `cos`) sent quiet whispers (`-0.0004` to `-0.0012`), while wrong tokens (`Den`, `<STOP>`) sent shouts (`-0.2000` and `-0.1919`) — **440× louder**, matching `(p - 1) / N` to **`9.06 × 10⁻⁸`**.

### Why AI Adds Logs Instead of Multiplying Probabilities

Multiplying token probabilities across a real **204-token** SQuAD passage physically underflows GPU hardware to **`0.0`** (killing gradients):

![Live GPU Underflow Cliff](images/finding3_underflow_cliff.png)

* **`fp16`** crashed to `0.0` at **Token 4**.
* **`fp32`** crashed to `0.0` at **Token 127**.
* **`sum(-ln(p))`** finished cleanly at **`253.12`**.

---

## 2. Part 2: Teacher Forcing — Error Snowballing & GPU Speed Race

In **teacher forcing**, we feed the *true* previous token into the next step even when the model guessed wrong.

![Teacher-Forced vs Self-Fed Error Snowball](images/part2_finding1_snowball.png)

* On Super Bowl 50 (`Target: "Denver Broncos"`), the base model guessed `'4'` on Step 1. Feeding `'4'` back in made it write **`"49ers\n"`** (loss **`14.83`** vs. **`2.69`** — **5.5× worse**).
* Across **16 multi-token SQuAD answers**, self-fed loss was **4.01× worse** (`10.32` vs. `2.57`).

Because teacher forcing already knows the full answer, the GPU scores every token in **1 parallel matrix multiply** (Prefill) instead of slow sequential loops (Decode):

![Real T4 GPU Speed Race](images/part2_finding2_speed.png)

| Answer Length (`Batch=16`, `Prompt=128`) | Teacher-Forced (`1` pass) | Self-Fed + KV Cache | Self-Fed Naive (No Cache) |
| :---: | :---: | :---: | :---: |
| **`16` tokens** | **`384.9 ms`** (`1.0×`) | `812.2 ms` (`2.11×` slower) | `6,198.5 ms` (`16.1×` slower) |
| **`32` tokens** | **`438.6 ms`** (`1.0×`) | `1,243.5 ms` (`2.83×` slower) | `13,160.0 ms` (`30.0×` slower) |

---

## 3. Part 3: Head-to-Head Fine-Tuning Race (Prompt-Masked vs. Unmasked)

Trained two identical LoRA runs (`r=16`, `0.37%` trainable weights, `200` SQuAD train examples, `53s` on T4) and evaluated on **50 strictly unseen SQuAD validation questions**:

![Prompt-Masked vs Unmasked SQuAD Race](images/part3_masking_race.png)

| Run | Unseen Exact Match | Clean `<STOP>` Rate | Unseen Answer Loss | Unseen `<STOP>` Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Untouched Base (`0` steps)** | `0.0%` | `0.0%` | `2.4695` | `5.5031` |
| **Run A: Unmasked** *(96.6% prompt tokens)* | `78.0%` | `100.0%` | `0.5061` | `0.0947` |
| **Run B: Prompt-Masked (`-100`)** | **`80.0%`** | **`100.0%`** | **`0.4938`** | **`0.0888`** |

**PM & Systems Takeaway:** Prompt masking focused 100% of gradients on the `3.4%` answer tokens and won every metric—while unmasked still reached `78%` because Wikipedia prompts were already quiet whispers compared to `<STOP>`'s loud `5.50` shout.

---

## Try It

Run the pure-Python unit tests locally (zero GPU needed):
```bash
python test_loss_math.py
```

Run the 3 GPU experiments on any CUDA GPU (Tesla T4 / L4 / A100):
```bash
python loss_microscope.py
python teacher_forcing_lab.py
python masking_race.py
```
