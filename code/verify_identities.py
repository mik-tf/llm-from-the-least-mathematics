#!/usr/bin/env python3
"""Pure-Python numerical checks for 'LLM AI from the least mathematics'.

Uses only the Python standard library (zero external packages, zero GPU).
Run from this folder or anywhere:
    python3 verify_identities.py

Every numerical claim in the accompanying text is checked here with a fixed
random seed for exact reproducibility.
"""
import math
import random
from collections import Counter


def check_rope():
    """Check RoPE exactness: (R_m q)^T (R_n k) = q^T R_{n-m} k and ||R_m q|| = ||q||."""
    rng = random.Random(42)
    d = 64
    base = 10000.0
    thetas = [base ** (-2.0 * j / d) for j in range(d // 2)]

    def rotate(vec, pos):
        out = [0.0] * d
        for j in range(d // 2):
            ang = pos * thetas[j]
            c, s = math.cos(ang), math.sin(ang)
            x0, x1 = vec[2 * j], vec[2 * j + 1]
            out[2 * j] = c * x0 - s * x1
            out[2 * j + 1] = s * x0 + c * x1
        return out

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def norm(a):
        return math.sqrt(dot(a, a))

    q = [rng.gauss(0.0, 1.0) for _ in range(d)]
    k = [rng.gauss(0.0, 1.0) for _ in range(d)]
    q_norm = norm(q)

    max_rel_err = 0.0
    max_norm_err = 0.0
    for _ in range(50):
        m = rng.randint(0, 2048)
        n = rng.randint(0, 2048)
        rm_q = rotate(q, m)
        rn_k = rotate(k, n)
        lhs = dot(rm_q, rn_k)
        rhs = dot(q, rotate(k, n - m))
        max_rel_err = max(max_rel_err, abs(lhs - rhs))
        max_norm_err = max(max_norm_err, abs(norm(rm_q) - q_norm))

    assert max_rel_err < 1e-12, f"RoPE relative error too large: {max_rel_err}"
    assert max_norm_err < 1e-12, f"RoPE norm error too large: {max_norm_err}"
    print(f"[PASS] RoPE (d={d}, 50 pairs in [0, 2048]): "
          f"max |(R_m q)^T (R_n k) - q^T R_(n-m) k| = {max_rel_err:.2e}, "
          f"max norm err = {max_norm_err:.2e}")


def check_attention_variance():
    """Check Var(q^T k) = d_k vs Var(q^T k / sqrt(d_k)) = 1 and softmax entropy."""
    rng = random.Random(123)
    n_trials = 10000
    print("[PASS] Attention variance scaling (N=10000 Gaussian pairs per d_k):")
    for dk in (16, 64, 256):
        raw_vals = []
        for _ in range(n_trials):
            s = sum(rng.gauss(0.0, 1.0) * rng.gauss(0.0, 1.0) for _ in range(dk))
            raw_vals.append(s)
        mean_raw = sum(raw_vals) / n_trials
        var_raw = sum((v - mean_raw) ** 2 for v in raw_vals) / (n_trials - 1)
        var_scaled = var_raw / dk
        assert abs(var_scaled - 1.0) < 0.05, f"Scaled variance drifted: {var_scaled}"
        print(f"       d_k={dk:3d}: empirical Var(q^T k) = {var_raw:6.2f}, "
              f"Var(q^T k / sqrt(d_k)) = {var_scaled:.4f}")

    # Softmax saturation check at d_k = 256, L = 32 keys
    dk, seq_len, n_q = 256, 32, 500
    ent_raw, ent_scaled = 0.0, 0.0
    maxw_raw, maxw_scaled = 0.0, 0.0
    for _ in range(n_q):
        q = [rng.gauss(0.0, 1.0) for _ in range(dk)]
        logits_raw = [
            sum(q[r] * rng.gauss(0.0, 1.0) for r in range(dk))
            for _ in range(seq_len)
        ]
        for scaled, logits in ((False, logits_raw), (True, [v / math.sqrt(dk) for v in logits_raw])):
            m = max(logits)
            exps = [math.exp(v - m) for v in logits]
            z = sum(exps)
            probs = [e / z for e in exps]
            ent = -sum(p * math.log(p) for p in probs if p > 0.0)
            mx = max(probs)
            if scaled:
                ent_scaled += ent
                maxw_scaled += mx
            else:
                ent_raw += ent
                maxw_raw += mx
    ent_raw /= n_q
    ent_scaled /= n_q
    maxw_raw /= n_q
    maxw_scaled /= n_q
    assert maxw_raw > 0.85 and maxw_scaled < 0.30
    print(f"       Softmax saturation (d_k={dk}, L={seq_len}, max H={math.log(seq_len):.2f} nats): "
          f"unscaled H={ent_raw:.2f}, max_w={maxw_raw:.3f} | "
          f"scaled H={ent_scaled:.2f}, max_w={maxw_scaled:.3f}")


def check_bpe():
    """Check greedy BPE compression ratio and exact lossless round-trip."""
    sample = (
        "A language model assigns a probability to every finite string of tokens. "
        "By the chain rule of probability, the probability of a string factors into "
        "a product of conditional probabilities, each predicting the next token from "
        "all previous tokens. Minimizing cross-entropy loss on a text corpus is "
        "mathematically equivalent to minimizing the Kullback-Leibler divergence "
        "between the empirical token distribution and the model distribution. "
        "Byte-pair encoding starts from raw UTF-8 bytes and repeatedly merges the "
        "most frequent adjacent pair of symbols into a single new symbol. "
        "Frequent words and common subwords become single tokens, shortening the "
        "sequence length while keeping the vocabulary finite and lossless. "
        "Every sequence of tokens decodes back to the exact sequence of bytes "
        "without any unknown-token failures. Shorter sequences reduce the quadratic "
        "cost of self-attention over the context window, while a moderate vocabulary "
        "keeps the embedding matrix compact and well trained on finite data."
    )
    raw_bytes = sample.encode("utf-8")
    ids = list(raw_bytes)
    n_bytes = len(ids)

    merges = []
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    n_merges = 100

    for _ in range(n_merges):
        pair_counts = Counter(zip(ids, ids[1:]))
        if not pair_counts:
            break
        best_pair, best_count = pair_counts.most_common(1)[0]
        if best_count < 2:
            break
        new_ids = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
                new_ids.append(next_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        merges.append((best_pair, next_id))
        vocab[next_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
        ids = new_ids
        next_id += 1

    decoded = b"".join(vocab[t] for t in ids)
    assert decoded == raw_bytes, "BPE decoding failed lossless round-trip!"
    ratio = n_bytes / len(ids)
    reduction_pct = 100.0 * (1.0 - len(ids) / n_bytes)
    print(f"[PASS] BPE ({len(merges)} merges): {n_bytes} bytes -> {len(ids)} tokens "
          f"({ratio:.2f} bytes/token, {reduction_pct:.1f}% shorter), lossless round-trip exact")


def check_distillation_limit():
    """Check T^2 * grad_zS KL(p_T || p_S) -> (1/V)(z_S - z_T) as T -> infinity."""
    z_t = [2.4, 1.1, 0.3, -0.2, -0.5, -0.8, -1.0, -1.3]
    z_s = [1.5, 0.8, 0.9, -0.4, -0.1, -0.7, -0.9, -1.1]
    # Center both vectors so sum(z) = 0
    v = len(z_t)
    mt = sum(z_t) / v
    ms = sum(z_s) / v
    z_t = [x - mt for x in z_t]
    z_s = [x - ms for x in z_s]

    def softmax_t(z, temp):
        scaled = [x / temp for x in z]
        m = max(scaled)
        exps = [math.exp(x - m) for x in scaled]
        s = sum(exps)
        return [e / s for e in exps]

    target_grad = [(zs - zt) / v for zs, zt in zip(z_s, z_t)]
    errs = {}
    for temp in (1.0, 2.0, 10.0, 100.0, 1000.0):
        pt = softmax_t(z_t, temp)
        ps = softmax_t(z_s, temp)
        # Exact gradient of T^2 * KL(p_T || p_S) w.r.t. z_S is T * (p_S - p_T)
        grad = [temp * (a - b) for a, b in zip(ps, pt)]
        max_err = max(abs(g - tg) for g, tg in zip(grad, target_grad))
        errs[temp] = max_err

    assert errs[1000.0] < 5e-4, f"High-T distillation limit error too large: {errs[1000.0]}"
    assert 9.5 < errs[100.0] / errs[1000.0] < 10.5, "Expected O(1/T) decay"
    print("[PASS] Distillation high-T gradient limit (V=8, max |T(p_S - p_T) - (z_S - z_T)/V|): "
          + ", ".join(f"T={int(t)}: {e:.2e}" for t, e in errs.items()))


def check_dpo_equivalence():
    """Check closed-form KL-regularized optimum and exact DPO partition cancellation."""
    rng = random.Random(7)
    n_y = 12
    raw_ref = [rng.uniform(0.2, 2.0) for _ in range(n_y)]
    z_ref = sum(raw_ref)
    pi_ref = [x / z_ref for x in raw_ref]
    rewards = [rng.gauss(0.0, 1.5) for _ in range(n_y)]
    beta = 0.25

    unnorm = [p * math.exp(r / beta) for p, r in zip(pi_ref, rewards)]
    z_part = sum(unnorm)
    pi_star = [u / z_part for u in unnorm]

    def objective(pi):
        expected_r = sum(p * r for p, r in zip(pi, rewards))
        kl = sum(p * math.log(p / pr) for p, pr in zip(pi, pi_ref) if p > 0.0)
        return expected_r - beta * kl

    j_star = objective(pi_star)
    j_theory = beta * math.log(z_part)
    assert abs(j_star - j_theory) < 1e-13

    # Verify 200 random perturbations on the simplex strictly decrease the objective
    for _ in range(200):
        cand = [max(1e-9, p + rng.gauss(0.0, 0.02)) for p in pi_star]
        s = sum(cand)
        cand = [c / s for c in cand]
        assert objective(cand) <= j_star + 1e-13

    def sigmoid(x):
        return 1.0 / (1.0 + math.exp(-x))

    max_bt_err = 0.0
    for w in range(n_y):
        for l in range(n_y):
            p_bt = sigmoid(rewards[w] - rewards[l])
            dpo_margin = beta * (
                math.log(pi_star[w] / pi_ref[w]) - math.log(pi_star[l] / pi_ref[l])
            )
            p_dpo = sigmoid(dpo_margin)
            max_bt_err = max(max_bt_err, abs(p_bt - p_dpo))

    assert max_bt_err < 1e-14
    print(f"[PASS] DPO equivalence (|Y|={n_y}, beta={beta}): "
          f"|J(pi*) - beta*log Z| = {abs(j_star - j_theory):.2e}, "
          f"max |P_BT - P_DPO| = {max_bt_err:.2e}")


def check_quantization():
    """Check symmetric quantization error bound |w_hat - w| <= s/2 and INT4/INT8 SQNR."""
    rng = random.Random(99)
    n = 4096
    w_gauss = [rng.gauss(0.0, 1.0) for _ in range(n)]
    w_outlier = list(w_gauss)
    # Inject 0.5% heavy outliers (20 weights at +/- 10 sigma)
    for idx in range(0, n, 200):
        w_outlier[idx] = 10.0 if (idx // 200) % 2 == 0 else -10.0

    def quantize_groupwise(weights, bits, group_size):
        qmax = (1 << (bits - 1)) - 1
        out = []
        max_bound_violation = 0.0
        for start in range(0, len(weights), group_size):
            blk = weights[start : start + group_size]
            amax = max(abs(x) for x in blk)
            scale = amax / qmax if amax > 0.0 else 1.0
            for x in blk:
                q = max(-qmax, min(qmax, round(x / scale)))
                w_hat = q * scale
                out.append(w_hat)
                err = abs(w_hat - x)
                if err > scale / 2.0 + 1e-12:
                    max_bound_violation = max(max_bound_violation, err - scale / 2.0)
        sig = sum(x * x for x in weights)
        noise = sum((x - y) ** 2 for x, y in zip(weights, out))
        sqnr_db = 10.0 * math.log10(sig / noise)
        assert max_bound_violation == 0.0, f"Error bound violated: {max_bound_violation}"
        return sqnr_db

    sqnr_g_int4_tensor = quantize_groupwise(w_gauss, 4, n)
    sqnr_g_int8_tensor = quantize_groupwise(w_gauss, 8, n)
    sqnr_g_int4_g64 = quantize_groupwise(w_gauss, 4, 64)
    sqnr_o_int4_tensor = quantize_groupwise(w_outlier, 4, n)
    sqnr_o_int4_g64 = quantize_groupwise(w_outlier, 4, 64)

    gain_per_bit = (sqnr_g_int8_tensor - sqnr_g_int4_tensor) / 4.0
    assert 5.5 < gain_per_bit < 6.5
    assert sqnr_o_int4_g64 > sqnr_o_int4_tensor + 4.0
    print(f"[PASS] Quantization (n={n}, bound |w_hat - w| <= s/2 exact on all weights):")
    print(f"       Gaussian per-tensor:  INT4 = {sqnr_g_int4_tensor:.2f} dB, "
          f"INT8 = {sqnr_g_int8_tensor:.2f} dB ({gain_per_bit:.2f} dB/bit)")
    print(f"       Gaussian group g=64:  INT4 = {sqnr_g_int4_g64:.2f} dB")
    print(f"       Outliers per-tensor:  INT4 = {sqnr_o_int4_tensor:.2f} dB")
    print(f"       Outliers group g=64:  INT4 = {sqnr_o_int4_g64:.2f} dB "
          f"(+{sqnr_o_int4_g64 - sqnr_o_int4_tensor:.2f} dB recovery)")


def check_chinchilla_lagrange():
    """Check Lagrange multiplier optimum for L(N, D) = E + A N^-a + B D^-b s.t. 6ND = C."""
    # Hoffmann et al. (2022) Approach 3 fitted parameters
    E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28
    C = 1e23  # 10^23 FLOPs
    # Analytical optimum from alpha * A * N^-alpha = beta * B * D^-beta and D = C / (6 N)
    # => N^(alpha + beta) = (alpha * A / (beta * B)) * (C / 6)^beta
    n_opt = ((alpha * A / (beta * B)) * ((C / 6.0) ** beta)) ** (1.0 / (alpha + beta))
    d_opt = C / (6.0 * n_opt)

    def loss(n):
        d = C / (6.0 * n)
        return E + A * (n ** (-alpha)) + B * (d ** (-beta))

    l_opt = loss(n_opt)
    # Check local optimality via +/- 0.1% perturbation
    assert loss(n_opt * 1.001) > l_opt and loss(n_opt * 0.999) > l_opt
    lhs = alpha * A * (n_opt ** (-alpha))
    rhs = beta * B * (d_opt ** (-beta))
    assert abs(lhs - rhs) < 1e-12
    print(f"[PASS] Chinchilla Lagrange optimum (C=1e23 FLOPs): "
          f"N_opt={n_opt/1e9:.2f}B, D_opt={d_opt/1e9:.1f}B (D/N={d_opt/n_opt:.1f}), "
          f"L_opt={l_opt:.4f}, |alpha A N^-a - beta B D^-b| = {abs(lhs - rhs):.2e}")


def main():
    check_rope()
    check_attention_variance()
    check_bpe()
    check_distillation_limit()
    check_dpo_equivalence()
    check_quantization()
    check_chinchilla_lagrange()
    print("All 7 numerical checks passed.")


if __name__ == "__main__":
    main()
