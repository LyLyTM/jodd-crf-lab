import itertools
import math
import random
import unittest

from jodd_crf_lab.core import (
    beta_gradient,
    compatible,
    decode_random_order,
    decode_steps,
    entropy,
    estimate_beta,
    expected_compatible_fraction,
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
    sample_exact,
    tempered_marginals,
    total_correlation,
    train_beta_moment,
    unary_marginals,
    violation_rate,
)


class TestExactInference(unittest.TestCase):
    def setUp(self):
        self.unary = make_unary(6, 4, 1.0, seed=11)
        self.W = pairwise_matrix(4, 1.7)

    def test_forward_backward_matches_enumeration(self):
        log_z, marginals, pair_marginals = forward_backward(self.unary, self.W)
        total = 0.0
        marg = [[0.0] * 4 for _ in range(6)]
        for seq in itertools.product(range(4), repeat=6):
            score = sum(self.unary[i][seq[i]] for i in range(6)) + sum(
                self.W[seq[i]][seq[i + 1]] for i in range(5)
            )
            w = math.exp(score)
            total += w
            for i in range(6):
                marg[i][seq[i]] += w
        self.assertAlmostEqual(log_z, math.log(total), places=9)
        for i in range(6):
            for a in range(4):
                self.assertAlmostEqual(marginals[i][a], marg[i][a] / total, places=9)
        for i in range(5):
            self.assertAlmostEqual(
                sum(sum(row) for row in pair_marginals[i]), 1.0, places=9
            )
            for a in range(4):
                self.assertAlmostEqual(
                    sum(pair_marginals[i][a]), marginals[i][a], places=9
                )

    def test_clamp_is_respected(self):
        _, marginals, _ = forward_backward(self.unary, self.W, clamp={2: 3, 5: 0})
        self.assertAlmostEqual(marginals[2][3], 1.0, places=12)
        self.assertAlmostEqual(marginals[5][0], 1.0, places=12)

    def test_beta_zero_independent_is_exact(self):
        W0 = pairwise_matrix(4, 0.0)
        log_z, marginals, pair_marginals = forward_backward(self.unary, W0)
        self.assertAlmostEqual(total_correlation(self.unary, W0), 0.0, places=9)
        self.assertAlmostEqual(
            expected_nll(
                marginals, product_pair_marginals(marginals), self.unary, W0, log_z
            ),
            entropy(self.unary, W0),
            places=9,
        )
        self.assertAlmostEqual(
            expected_violation(pair_marginals, 4),
            expected_violation(product_pair_marginals(marginals), 4),
            places=9,
        )

    def test_independent_marginals_pay_total_correlation_flavour(self):
        unary = make_unary(32, 8, 1.0, seed=7)
        W = pairwise_matrix(8, 2.0)
        log_z, marginals, pair_marginals = forward_backward(unary, W)
        gap = expected_nll(
            marginals, product_pair_marginals(marginals), unary, W, log_z
        ) - entropy(unary, W)
        self.assertGreater(gap, 0.5)  # nats per sequence, not per token
        # gap = KL(product-of-marginals || joint); total correlation is the
        # reverse KL(joint || product).  They differ: here the sampling
        # direction is the expensive one.
        self.assertGreater(gap, total_correlation(unary, W))
        self.assertGreater(
            expected_violation(product_pair_marginals(marginals), 8),
            expected_violation(pair_marginals, 8) + 0.1,
        )

    def test_exact_sampler_marginals(self):
        rng = random.Random(3)
        _, marginals, _ = forward_backward(self.unary, self.W)
        counts = [[0] * 4 for _ in range(6)]
        n = 4000
        for _ in range(n):
            seq = sample_exact(self.unary, self.W, rng)
            for i, a in enumerate(seq):
                counts[i][a] += 1
        for i in range(6):
            for a in range(4):
                self.assertAlmostEqual(counts[i][a] / n, marginals[i][a], delta=0.03)


class TestDecodingSteps(unittest.TestCase):
    def setUp(self):
        self.unary = make_unary(32, 8, 1.0, seed=7)
        self.W = pairwise_matrix(8, 2.0)
        self.log_z, _, _ = forward_backward(self.unary, self.W)

    def _mean_nll(self, steps, mode, n=250, random_order=False):
        rng = random.Random(5)
        total = 0.0
        viol = 0.0
        for _ in range(n):
            if random_order:
                seq = decode_random_order(self.unary, self.W, steps, mode, rng)
            else:
                seq = decode_steps(self.unary, self.W, steps, mode, rng)
            total += -joint_logprob(seq, self.unary, self.W, self.log_z)
            viol += violation_rate(seq, 8)
        return total / n, viol / n

    def test_jodd_one_step_is_exact(self):
        nll, _ = self._mean_nll(1, "jodd")
        self.assertAlmostEqual(nll, entropy(self.unary, self.W), delta=1.0)

    def test_jodd_any_steps_stays_exact(self):
        # Joint sampling of each block given revealed tokens composes to
        # the exact joint at ANY step count.
        for steps in (2, 4, 8):
            nll, _ = self._mean_nll(steps, "jodd")
            self.assertAlmostEqual(nll, entropy(self.unary, self.W), delta=1.0)

    def test_native_needs_steps(self):
        nll1, viol1 = self._mean_nll(1, "native")
        nll32, viol32 = self._mean_nll(32, "native")
        self.assertGreater(nll1, entropy(self.unary, self.W) + 1.0)
        self.assertAlmostEqual(nll32, entropy(self.unary, self.W), delta=1.0)
        self.assertGreater(viol1, viol32 + 0.1)

    def test_random_order_same_story(self):
        nll_j, _ = self._mean_nll(2, "jodd", n=120, random_order=True)
        nll_n, _ = self._mean_nll(2, "native", n=120, random_order=True)
        self.assertAlmostEqual(nll_j, entropy(self.unary, self.W), delta=0.8)
        self.assertGreater(nll_n, nll_j + 0.5)


class TestRevealSupervision(unittest.TestCase):
    def test_gradient_exactly_zero_without_co_revealed_neighbours(self):
        seq = [0, 1, 1, 2, 3, 3, 0, 1]
        grad = beta_gradient([0, 2, 4, 6], seq, beta=1.0, vocab=4)
        self.assertEqual(grad, 0.0)

    def test_gradient_nonzero_with_adjacent_pair(self):
        seq = [0, 1, 1, 2, 3, 3, 0, 1]
        grad = beta_gradient([0, 1, 2, 3], seq, beta=0.0, vocab=4)
        self.assertNotEqual(grad, 0.0)

    def test_moment_map_inverts(self):
        for beta in (0.0, 1.0, 2.0):
            frac = expected_compatible_fraction(beta, 8)
            self.assertAlmostEqual(estimate_beta(frac, 8), beta, delta=0.02)

    def test_reveal_all_identifies_beta_small_reveal_is_noisy(self):
        rng = random.Random(9)
        hat_all, pairs_all = train_beta_moment(60, 1.0, 2.0, 8, 32, rng)
        rng = random.Random(9)
        hat_small, pairs_small = train_beta_moment(60, 0.1, 2.0, 8, 32, rng)
        self.assertGreater(pairs_all, 20 * max(pairs_small, 1))
        self.assertAlmostEqual(hat_all, 2.0, delta=0.35)
        if hat_small is not None:
            self.assertGreater(abs(hat_small - 2.0), abs(hat_all - 2.0))


class TestLowRankAndEntropy(unittest.TestCase):
    def test_full_rank_approx_is_exact(self):
        W = pairwise_matrix(8, 2.0)
        approx, sing = low_rank_approx(W, 8)
        for i in range(8):
            for j in range(8):
                self.assertAlmostEqual(approx[i][j], W[i][j], places=8)
        self.assertEqual(len(sing), 8)

    def test_kl_decreases_with_rank(self):
        unary = make_unary(24, 16, 1.0, seed=3)
        W = pairwise_matrix(16, 2.0)
        kls = []
        for rank in (1, 2, 4, 8, 16):
            approx, _ = low_rank_approx(W, rank)
            kls.append(kl_between_chains(unary, W, approx))
        for earlier, later in zip(kls, kls[1:]):
            self.assertGreaterEqual(earlier + 1e-9, later)
        self.assertAlmostEqual(kls[-1], 0.0, places=8)

    def test_entropy_matching_temperature(self):
        unary = make_unary(32, 8, 1.0, seed=7)
        W = pairwise_matrix(8, 2.0)
        log_z, marginals, pair_marginals = forward_backward(unary, W)
        target = entropy(unary, W)
        tau = match_entropy_temperature(marginals, target)
        tempered = tempered_marginals(marginals, tau)
        self.assertAlmostEqual(product_entropy(tempered), target, delta=1e-6)
        self.assertLess(tau, 1.0)  # must sharpen to remove the excess entropy
        # Matched entropy, still worse joint NLL and more violations than joint.
        self.assertGreater(
            expected_nll(tempered, product_pair_marginals(tempered), unary, W, log_z),
            target + 0.5,
        )
        self.assertGreater(
            expected_violation(product_pair_marginals(tempered), 8),
            expected_violation(pair_marginals, 8),
        )


class TestLongRangeLimit(unittest.TestCase):
    def test_ring_dependence_chain_misses(self):
        _, p_ring_true, _ = ring_exact(8, 4, 1.5, eta=4.0)
        unary = [[0.0] * 4 for _ in range(8)]
        W = pairwise_matrix(4, 1.5)
        _, marginals, _ = forward_backward(unary, W)
        p_ring_chain = sum(marginals[0][a] * marginals[-1][a] for a in range(4))
        self.assertGreater(p_ring_true, p_ring_chain + 0.2)

    def test_ring_eta_zero_matches_chain(self):
        log_z_ring, _, compat_ring = ring_exact(8, 4, 1.5, eta=0.0)
        unary = [[0.0] * 4 for _ in range(8)]
        W = pairwise_matrix(4, 1.5)
        log_z, _, pair_marginals = forward_backward(unary, W)
        self.assertAlmostEqual(log_z_ring, log_z, places=9)
        self.assertAlmostEqual(
            compat_ring, 1.0 - expected_violation(pair_marginals, 4), places=9
        )


if __name__ == "__main__":
    unittest.main()
