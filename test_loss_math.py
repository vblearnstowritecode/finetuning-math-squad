"""
Local unit tests for Day 19: Fine-Tuning Loss Math (pure Python, zero GPU required).

Verifies:
  1. Joint probability -ln(p1 * p2 * p3) == sum(-ln(p_i))
  2. Prompt masking (-100) excludes prompt tokens from both loss and denominator
  3. Single-pass analytical gradient (p - 1) / N matches numerical finite differences
  4. Masked prompt tokens receive exact 0.0 gradient
  5. Probability product underflows to 0.0 while log-loss sum stays clean
  6. Edge cases: perfect confidence (p -> 1.0) and uniform guessing (1 / V)
"""

import math


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def masked_cross_entropy(logits_seq, labels):
    """Exact cross-entropy loss matching PyTorch F.cross_entropy(ignore_index=-100)."""
    losses = []
    for logits, target in zip(logits_seq, labels):
        if target == -100:
            continue
        p = softmax(logits)[target]
        losses.append(-math.log(p))
    return sum(losses) / len(losses)


def analytical_logits_grad(logits_seq, labels):
    """Exact single-backward-pass gradient d(Loss)/d(logits)."""
    n_active = sum(1 for y in labels if y != -100)
    grads = []
    for logits, target in zip(logits_seq, labels):
        if target == -100:
            grads.append([0.0] * len(logits))
        else:
            probs = softmax(logits)
            g = [p / n_active for p in probs]
            g[target] = (probs[target] - 1.0) / n_active
            grads.append(g)
    return grads


def test_log_turns_product_into_sum():
    probs = [0.5, 0.5, 0.5]
    joint = -math.log(probs[0] * probs[1] * probs[2])
    summed = sum(-math.log(p) for p in probs)
    assert abs(joint - summed) < 1e-12, f"Expected {joint} == {summed}"
    print("PASS: test_log_turns_product_into_sum")


def test_prompt_masking_excludes_prompt():
    # 2 prompt tokens (masked) + 2 answer tokens
    logits_seq = [
        [5.0, 0.0, 0.0],   # prompt (masked)
        [0.0, 5.0, 0.0],   # prompt (masked)
        [0.0, 0.0, 0.0],   # answer 1 -> uniform 1/3 -> loss = ln(3)
        [0.0, 0.0, 0.0],   # answer 2 -> uniform 1/3 -> loss = ln(3)
    ]
    labels = [-100, -100, 0, 2]
    loss = masked_cross_entropy(logits_seq, labels)
    expected = math.log(3.0)
    assert abs(loss - expected) < 1e-12, f"Expected {expected}, got {loss}"
    print("PASS: test_prompt_masking_excludes_prompt")


def test_single_backprop_matches_finite_differences():
    logits_seq = [
        [1.2, -0.5, 0.3],   # prompt (masked)
        [2.5, 0.1, -1.0],   # answer 1 (confident right -> whisper)
        [-1.0, 2.0, 0.2],   # answer 2 (wrong -> shout)
    ]
    labels = [-100, 0, 0]
    analytic = analytical_logits_grad(logits_seq, labels)

    # Check masked prompt has exact 0.0 gradient
    assert all(g == 0.0 for g in analytic[0]), f"Masked prompt grad not zero: {analytic[0]}"

    # Compare every entry against central finite difference
    eps = 1e-6
    max_diff = 0.0
    for t in range(len(logits_seq)):
        for v in range(len(logits_seq[t])):
            logits_plus = [row[:] for row in logits_seq]
            logits_minus = [row[:] for row in logits_seq]
            logits_plus[t][v] += eps
            logits_minus[t][v] -= eps
            num_grad = (
                masked_cross_entropy(logits_plus, labels)
                - masked_cross_entropy(logits_minus, labels)
            ) / (2 * eps)
            max_diff = max(max_diff, abs(num_grad - analytic[t][v]))

    assert max_diff < 1e-7, f"Grad mismatch: max_diff={max_diff}"
    # Verify whisper vs shout: token 2 (wrong) shouts louder than token 1 (right)
    assert abs(analytic[2][0]) > abs(analytic[1][0]) * 5.0
    print(f"PASS: test_single_backprop_matches_finite_differences (max_diff={max_diff:.2e})")


def test_underflow_vs_log_sum():
    prod = 1.0
    log_sum = 0.0
    for _ in range(350):
        prod *= 0.1
        log_sum += -math.log(0.1)
    assert prod == 0.0, f"Expected float64 underflow to 0.0, got {prod}"
    assert math.isfinite(log_sum) and abs(log_sum - 350 * math.log(10)) < 1e-9
    print(f"PASS: test_underflow_vs_log_sum (prod=0.0, log_sum={log_sum:.2f})")


def test_edge_cases_perfect_and_uniform():
    # Near-perfect confidence
    perfect_loss = masked_cross_entropy([[50.0, 0.0, 0.0]], [0])
    assert perfect_loss < 1e-12
    perfect_grad = analytical_logits_grad([[50.0, 0.0, 0.0]], [0])[0][0]
    assert abs(perfect_grad) < 1e-12

    # All-equal logits (uniform 1/4)
    uniform_loss = masked_cross_entropy([[0.0, 0.0, 0.0, 0.0]], [3])
    assert abs(uniform_loss - math.log(4.0)) < 1e-12
    print("PASS: test_edge_cases_perfect_and_uniform")


if __name__ == "__main__":
    tests = [
        test_log_turns_product_into_sum,
        test_prompt_masking_excludes_prompt,
        test_single_backprop_matches_finite_differences,
        test_underflow_vs_log_sum,
        test_edge_cases_perfect_and_uniform,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED.")
