# Day 19: Fine-Tuning Math on SQuAD

## For Humans

Live **Tesla T4** experiments on `SmolLM2-1.7B` proving how fine-tuning loss, single-pass gradients, teacher forcing, and prompt masking (`-100`) actually work.

### Core Intuition
- **Masked loss (`-100`):** Fine-tuning scores only answer + `<STOP>` tokens. One `loss.backward()` splits cleanly into separate lanes—prompt tokens get exact `0.0` gradient, while wrong tokens shout **440× louder** than right ones.
- **Why logs, not products:** Multiplying probabilities crashes to `0.0` in `fp16` at **Token 4** and `fp32` at **Token 127**. Adding `-ln(p)` stays exact.
- **Teacher forcing:** Feeding the true previous token stops errors from snowballing (`4.01×` lower loss) and runs the whole answer in **1 parallel GPU pass** (`30×` faster than naive decode).

![One Scalar Loss Splits into Separate Token Lanes](images/finding2_single_backprop.png)

![Real T4 GPU Speed Race](images/part2_finding2_speed.png)

![Prompt-Masked vs Unmasked SQuAD Race](images/part3_masking_race.png)

### Headline T4 Results (`SmolLM2-1.7B`, 50 Unseen SQuAD Questions)

| Run (`LoRA r=16`, `200` train Qs, `53s`) | Unseen Exact Match | Clean `<STOP>` | Unseen Answer Loss |
| :--- | :---: | :---: | :---: |
| **Untouched Base (`0` steps)** | `0.0%` | `0.0%` | `2.4695` |
| **Unmasked** *(96.6% prompt tokens)* | `78.0%` | `100.0%` | `0.5061` |
| **Prompt-Masked (`-100`)** | **`80.0%`** | **`100.0%`** | **`0.4938`** |

- Manual `-ln(p)` matched `F.cross_entropy(ignore_index=-100)` to `2.57 × 10⁻⁷`; base `<STOP>` probability averaged just `3.6%`.
- At `32` answer tokens (`Batch=16`, `Prompt=128`), teacher forcing ran in **`438.6 ms`** vs. `1,243.5 ms` (KV cache) and `13,160.0 ms` (naive, **`30.0×`** slower).

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, local tests, GPU scripts, and file layout.
