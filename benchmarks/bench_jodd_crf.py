"""Benchmark tables for jodd-crf-lab.  Pure Python, ~40 seconds.

Every number is either exact (forward-backward / enumeration) or a
Monte-Carlo mean over a stated number of sampled sequences from a fixed
seed.  Ground truth is a chain distribution we control; this isolates the
decoding mechanism, it does not reproduce the paper's language-model
numbers.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jodd_crf_lab.core import (  # noqa: E402
    beta_gradient,
    decode_random_order,
    decode_steps,
    entropy,
    expected_nll,
    expected_violation,
    forward_backward,
    joint_logprob,
    kl_between_chains,
    low_rank_approx,
    make_unary,
    match_entropy_temperature,
    pairwise_matrix,
    product_entropy,
    product_pair_marginals,
    ring_exact,
    tempered_marginals,
    total_correlation,
    train_beta_moment,
    unary_marginals,
    violation_rate,
)


def table1_beta_sweep():
    print("## 1. Dependence strength: joint vs independent (exact, L=32, V=8, sigma_u=1)")
    print("| beta | H(joint) | total corr. | NLL indep-marginals | NLL unary | viol joint | viol indep | viol unary |")
    print("|---|---|---|---|---|---|---|---|")
    unary = make_unary(32, 8, 1.0, seed=7)
    for beta in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        W = pairwise_matrix(8, beta)
        log_z, marginals, pair_marginals = forward_backward(unary, W)
        um = unary_marginals(unary)
        print(
            f"| {beta} | {entropy(unary, W):.3f} | {total_correlation(unary, W):.3f} | "
            f"{expected_nll(marginals, product_pair_marginals(marginals), unary, W, log_z):.3f} | "
            f"{expected_nll(um, product_pair_marginals(um), unary, W, log_z):.3f} | "
            f"{expected_violation(pair_marginals, 8):.3f} | "
            f"{expected_violation(product_pair_marginals(marginals), 8):.3f} | "
            f"{expected_violation(product_pair_marginals(um), 8):.3f} |"
        )
    print()


def table2_steps():
    print("## 2. Steps to reveal (Monte-Carlo 400 seqs, L=32, V=8, beta=2; joint entropy = 43.08)")
    print("| steps | JoDD NLL | JoDD viol | native NLL | native viol | unary NLL | unary viol |")
    print("|---|---|---|---|---|---|---|")
    unary = make_unary(32, 8, 1.0, seed=7)
    W = pairwise_matrix(8, 2.0)
    log_z, _, _ = forward_backward(unary, W)
    for steps in (1, 2, 4, 8, 16, 32):
        cells = []
        for mode in ("jodd", "native", "unary"):
            rng = random.Random(1)
            nll = viol = 0.0
            for _ in range(400):
                seq = decode_steps(unary, W, steps, mode, rng)
                nll += -joint_logprob(seq, unary, W, log_z)
                viol += violation_rate(seq, 8)
            cells.append(f"{nll / 400:.3f} | {viol / 400:.3f}")
        print(f"| {steps} | " + " | ".join(cells) + " |")
    print()


def table3_random_order():
    print("## 3. Random reveal order instead of blocks (Monte-Carlo 200 seqs, L=32, beta=2)")
    print("| steps | JoDD NLL | native NLL | native viol |")
    print("|---|---|---|---|")
    unary = make_unary(32, 8, 1.0, seed=7)
    W = pairwise_matrix(8, 2.0)
    log_z, _, _ = forward_backward(unary, W)
    for steps in (1, 2, 4, 8, 32):
        out = []
        for mode in ("jodd", "native"):
            rng = random.Random(2)
            nll = viol = 0.0
            for _ in range(200):
                seq = decode_random_order(unary, W, steps, mode, rng)
                nll += -joint_logprob(seq, unary, W, log_z)
                viol += violation_rate(seq, 8)
            out.append((nll / 200, viol / 200))
        print(f"| {steps} | {out[0][0]:.3f} | {out[1][0]:.3f} | {out[1][1]:.3f} |")
    print()


def table4_reveal_supervision():
    print("## 4. Reveal-all vs small-reveal supervision (true beta=2, V=8, L=32, 40 examples/trial, 12 trials)")
    print("| reveal rate r | P(adjacent pair co-masked)=r^2 | co-masked pairs/trial | beta_hat mean | beta_hat sd |")
    print("|---|---|---|---|---|")
    for rate in (0.05, 0.1, 0.25, 0.5, 1.0):
        hats, pairs = [], []
        for trial in range(12):
            rng = random.Random(100 + trial)
            hat, n_pairs = train_beta_moment(40, rate, 2.0, 8, 32, rng)
            pairs.append(n_pairs)
            if hat is not None:
                hats.append(hat)
        mean = sum(hats) / len(hats) if hats else float("nan")
        sd = math.sqrt(sum((h - mean) ** 2 for h in hats) / len(hats)) if hats else float("nan")
        print(f"| {rate} | {rate * rate:.4f} | {sum(pairs) / len(pairs):.1f} | {mean:.3f} | {sd:.3f} |")
    # Fraction of examples whose beta-gradient is exactly zero.
    print()
    print("Fraction of training examples with beta-gradient exactly 0 (no co-masked neighbours), L=32:")
    for rate in (0.05, 0.1, 0.25, 0.5, 1.0):
        rng = random.Random(4)
        zero = 0
        trials = 200
        for _ in range(trials):
            masked = [i for i in range(32) if rng.random() < rate]
            if not any((i + 1) in set(masked) for i in masked):
                zero += 1
        print(f"- r={rate}: {zero / trials:.3f}")
    print()


def table5_low_rank():
    print("## 5. Low-rank pairwise approximation (V=16, beta=2, L=32; KL(q_rank || p_true), nats/seq)")
    unary = make_unary(32, 16, 1.0, seed=3)
    W = pairwise_matrix(16, 2.0)
    print("| rank | KL | params 2Vr (V=16) |")
    print("|---|---|---|")
    for rank in (1, 2, 3, 4, 6, 8, 12, 16):
        approx, sing = low_rank_approx(W, rank)
        print(f"| {rank} | {kl_between_chains(unary, W, approx):.4f} | {2 * 16 * rank} |")
    print("Singular values of W:", ", ".join(f"{s:.3f}" for s in sing))
    print()
    print("Cost accounting per position (multiply-adds), full CRF V^2 vs low-rank V*r vs independent V:")
    print("| V | full V^2 | r=8 | r=16 | independent V | params 2Vr (r=16) |")
    print("|---|---|---|---|---|---|")
    for V in (256, 1024, 8192, 32768):
        print(f"| {V} | {V * V:,} | {V * 8:,} | {V * 16:,} | {V:,} | {2 * V * 16:,} |")
    print()


def table6_entropy_matching():
    print("## 6. Entropy matching by temperature (exact, L=32, V=8)")
    print("| beta | H(joint) | H(indep) | tau to match | NLL tempered | viol tempered | viol joint |")
    print("|---|---|---|---|---|---|---|")
    unary = make_unary(32, 8, 1.0, seed=7)
    for beta in (0.5, 1.0, 2.0, 3.0):
        W = pairwise_matrix(8, beta)
        log_z, marginals, pair_marginals = forward_backward(unary, W)
        target = entropy(unary, W)
        tau = match_entropy_temperature(marginals, target)
        tempered = tempered_marginals(marginals, tau)
        print(
            f"| {beta} | {target:.3f} | {product_entropy(marginals):.3f} | {tau:.3f} | "
            f"{expected_nll(tempered, product_pair_marginals(tempered), unary, W, log_z):.3f} | "
            f"{expected_violation(product_pair_marginals(tempered), 8):.3f} | "
            f"{expected_violation(pair_marginals, 8):.3f} |"
        )
    print()


def table7_head_misspecification():
    print("## 7. Head misspecification (exact expected NLL under truth, L=32, V=8, beta=2, H=43.08)")
    print("| head | NLL | viol |")
    print("|---|---|---|")
    unary = make_unary(32, 8, 1.0, seed=7)
    W = pairwise_matrix(8, 2.0)
    log_z, _, _ = forward_backward(unary, W)
    for label, head_unary, head_W in [
        ("exact CRF", unary, W),
        ("CRF beta_hat=1 (half)", unary, pairwise_matrix(8, 1.0)),
        ("CRF beta_hat=3 (1.5x)", unary, pairwise_matrix(8, 3.0)),
        ("CRF beta_hat=0 (=indep unary)", unary, pairwise_matrix(8, 0.0)),
    ]:
        _, q_marg, q_pair = forward_backward(head_unary, head_W)
        print(f"| {label} | {expected_nll(q_marg, q_pair, unary, W, log_z):.3f} | "
              f"{expected_violation(q_pair, 8):.3f} |")
    rng = random.Random(8)
    for sigma_n in (0.5, 1.0, 2.0):
        noisy = [[v + rng.gauss(0.0, sigma_n) for v in row] for row in unary]
        _, q_marg, q_pair = forward_backward(noisy, W)
        um = unary_marginals(noisy)
        print(f"| CRF, unary noise sigma={sigma_n} | "
              f"{expected_nll(q_marg, q_pair, unary, W, log_z):.3f} | "
              f"{expected_violation(q_pair, 8):.3f} |")
        print(f"| indep unary, noise sigma={sigma_n} | "
              f"{expected_nll(um, product_pair_marginals(um), unary, W, log_z):.3f} | "
              f"{expected_violation(product_pair_marginals(um), 8):.3f} |")
    print()


def table8_length_scaling():
    print("## 8. Length scaling of the independent gap (exact, V=8, beta=2)")
    print("| L | H/L | NLL indep-marginals/L | gap/L | viol joint | viol indep |")
    print("|---|---|---|---|---|---|")
    for L in (8, 16, 32, 64, 128, 256):
        unary = make_unary(L, 8, 1.0, seed=7)
        W = pairwise_matrix(8, 2.0)
        log_z, marginals, pair_marginals = forward_backward(unary, W)
        h = entropy(unary, W)
        nll = expected_nll(marginals, product_pair_marginals(marginals), unary, W, log_z)
        print(
            f"| {L} | {h / L:.4f} | {nll / L:.4f} | {(nll - h) / L:.4f} | "
            f"{expected_violation(pair_marginals, 8):.3f} | "
            f"{expected_violation(product_pair_marginals(marginals), 8):.3f} |"
        )
    print()


def table9_long_range():
    print("## 9. Long-range dependence the chain cannot represent (exact enumeration, L=8, V=4, beta=1.5)")
    print("| eta (bonus x0=x_{L-1}) | P(x0=x_{L-1}) true | P chain model | compatible frac true |")
    print("|---|---|---|---|")
    unary = [[0.0] * 4 for _ in range(8)]
    W = pairwise_matrix(4, 1.5)
    _, marginals, _ = forward_backward(unary, W)
    p_chain = sum(marginals[0][a] * marginals[-1][a] for a in range(4))
    for eta in (0.0, 1.0, 2.0, 4.0):
        _, p_ring, compat = ring_exact(8, 4, 1.5, eta)
        print(f"| {eta} | {p_ring:.3f} | {p_chain:.3f} | {compat:.3f} |")
    print()


def table10_inverting_paper_numbers():
    print("## 10. Inverting the paper's headline numbers (algebra, not simulation)")
    print("- Half the steps at 1.9x throughput: 2/(1+overhead) = 1.9  =>  "
          f"head overhead = {2 / 1.9 - 1:.3f} of one backbone step.")
    print("- If the head cost 25% of a backbone step, half-steps would give "
          f"{2 / 1.25:.2f}x; at 50% overhead, {2 / 1.5:.2f}x; break-even at 100%.")
    print("- ~100k-parameter head: at rank r with hidden dim d, a d x r projection "
          "is 100k when e.g. (d, r) = (768, 130), (1024, 98), (2048, 49), (4096, 24); "
          "two such projections halve r.  A full V x V pairwise table reaches 100k "
          "already at V=316, so the head cannot be a materialised vocab-by-vocab table.")
    print()


if __name__ == "__main__":
    start = time.time()
    table1_beta_sweep()
    table2_steps()
    table3_random_order()
    table4_reveal_supervision()
    table5_low_rank()
    table6_entropy_matching()
    table7_head_misspecification()
    table8_length_scaling()
    table9_long_range()
    table10_inverting_paper_numbers()
    print(f"(benchmark wall time {time.time() - start:.1f}s)")
