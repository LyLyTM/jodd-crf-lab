"""Joint vs independent token sampling for discrete diffusion (JoDD mechanism).

Pure-Python simulation of the mechanism in *Joint Discrete Diffusion*
(arXiv:2612.29437): a linear-chain CRF head over the missing tokens gives
exact full-vocabulary normalization, marginalization and joint sampling,
where native discrete-diffusion decoding samples each token independently
within a step.

Ground truth here is a chain-structured distribution we control exactly:

    p(x)  proportional to  exp( sum_i u_i[x_i] + sum_i W[x_i][x_{i+1}] )

with per-position unary logits ``u`` (the frozen backbone's output) and a
pairwise compatibility matrix ``W`` (bonus ``beta`` when the successor
offset is in an allowed set).  Forward-backward gives exact marginals,
pair marginals, entropy and joint samples, so every comparison below is
against an oracle, not an estimate:

* independent sampling from the *exact* marginals (the best any
  independent decoder can do) vs exact joint sampling;
* independent sampling from the unary softmax (native decoding that
  ignores dependence entirely);
* multi-step decoding: reveal a block of positions per step, either
  sampling the block independently from its conditional marginals
  (native) or jointly from its exact conditional joint (JoDD);
* reveal-all vs small-reveal supervision for learning the pairwise
  strength: with no co-revealed neighbouring pair the likelihood is
  exactly flat in ``beta``;
* low-rank approximation of the pairwise matrix (the paper's low-rank
  contextual parameterization) and its cost accounting;
* entropy matching by temperature, and a long-range dependence the
  chain cannot represent.
"""

from __future__ import annotations

import math
import random

NEG = -1e18


# --------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------

def make_unary(length: int, vocab: int, sigma: float, seed: int) -> list[list[float]]:
    """Per-position unary logits ~ Normal(0, sigma)."""
    rng = random.Random(seed)
    return [[rng.gauss(0.0, sigma) for _ in range(vocab)] for _ in range(length)]


def pairwise_matrix(vocab: int, beta: float, allowed=(0, 1)) -> list[list[float]]:
    """W[a][b] = beta if (b - a) mod vocab is an allowed offset, else 0."""
    allowed_set = set(allowed)
    return [
        [beta if (b - a) % vocab in allowed_set else 0.0 for b in range(vocab)]
        for a in range(vocab)
    ]


def compatible(a: int, b: int, vocab: int, allowed=(0, 1)) -> bool:
    return (b - a) % vocab in set(allowed)


# --------------------------------------------------------------------------
# Forward-backward (exact)
# --------------------------------------------------------------------------

def _logsumexp(vals) -> float:
    vals = list(vals)
    m = max(vals)
    if m <= NEG / 2:
        return NEG
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _scaled_forward(unary, W, clamp=None):
    """Scaled forward pass.  Returns (log_z, alpha_hat, exp_unary, scales,
    exp_W).  Probability domain with per-step normalisation: same exact
    results as the log-domain version, far faster in pure Python."""
    L = len(unary)
    V = len(unary[0])
    u = [row[:] for row in unary]
    if clamp:
        for pos, val in clamp.items():
            u[pos] = [row_v if a == val else NEG for a, row_v in enumerate(u[pos])]
    exp_W = [[math.exp(W[a][b]) for b in range(V)] for a in range(V)]
    exp_unary = []
    shifts = []
    for row in u:
        m = max(row)
        shifts.append(m)
        exp_unary.append([math.exp(v - m) if v > NEG / 2 else 0.0 for v in row])
    alpha = [[0.0] * V for _ in range(L)]
    scales = [0.0] * L
    c = sum(exp_unary[0])
    scales[0] = c
    alpha[0] = [v / c for v in exp_unary[0]]
    for i in range(1, L):
        prev = alpha[i - 1]
        row = [0.0] * V
        for b in range(V):
            s = 0.0
            for a in range(V):
                s += prev[a] * exp_W[a][b]
            row[b] = exp_unary[i][b] * s
        c = sum(row)
        scales[i] = c
        alpha[i] = [v / c for v in row]
    log_z = sum(shifts) + sum(math.log(c) for c in scales)
    return log_z, alpha, exp_unary, scales, exp_W


def forward_backward(unary, W, clamp=None):
    """Exact inference for the chain.

    ``clamp`` optionally fixes positions to values (revealed tokens).
    Returns (logZ, marginals, pair_marginals) where marginals[i][a] =
    p(x_i = a) and pair_marginals[i][a][b] = p(x_i = a, x_{i+1} = b),
    all conditional on the clamp.
    """
    L = len(unary)
    V = len(unary[0])
    log_z, alpha, exp_unary, scales, exp_W = _scaled_forward(unary, W, clamp)
    beta_msg = [[1.0] * V for _ in range(L)]
    for i in range(L - 2, -1, -1):
        nxt = beta_msg[i + 1]
        eu = exp_unary[i + 1]
        c = scales[i + 1]
        row = [0.0] * V
        for a in range(V):
            s = 0.0
            Wa = exp_W[a]
            for b in range(V):
                s += Wa[b] * eu[b] * nxt[b]
            row[a] = s / c
        beta_msg[i] = row
    marginals = []
    for i in range(L):
        row = [alpha[i][a] * beta_msg[i][a] for a in range(V)]
        s = sum(row)
        marginals.append([v / s for v in row])
    pair_marginals = []
    for i in range(L - 1):
        mat = [
            [
                alpha[i][a] * exp_W[a][b] * exp_unary[i + 1][b] * beta_msg[i + 1][b]
                for b in range(V)
            ]
            for a in range(V)
        ]
        s = sum(sum(r) for r in mat)
        pair_marginals.append([[v / s for v in r] for r in mat])
    return log_z, marginals, pair_marginals


def joint_logprob(seq, unary, W, log_z: float) -> float:
    s = sum(unary[i][seq[i]] for i in range(len(seq)))
    s += sum(W[seq[i]][seq[i + 1]] for i in range(len(seq) - 1))
    return s - log_z


def entropy(unary, W) -> float:
    """Exact joint entropy H(p) = logZ - E[unary] - E[pairwise]."""
    log_z, marginals, pair_marginals = forward_backward(unary, W)
    L, V = len(unary), len(unary[0])
    e_u = sum(marginals[i][a] * unary[i][a] for i in range(L) for a in range(V))
    e_w = sum(
        pair_marginals[i][a][b] * W[a][b]
        for i in range(L - 1)
        for a in range(V)
        for b in range(V)
    )
    return log_z - e_u - e_w


def expected_nll(q_marginals, q_pair_marginals, unary, W, log_z: float) -> float:
    """E_q[-log p(x)] given q's marginals and pair marginals (exact)."""
    L, V = len(unary), len(unary[0])
    e_u = sum(q_marginals[i][a] * unary[i][a] for i in range(L) for a in range(V))
    e_w = sum(
        q_pair_marginals[i][a][b] * W[a][b]
        for i in range(L - 1)
        for a in range(V)
        for b in range(V)
    )
    return log_z - e_u - e_w


def expected_violation(q_pair_marginals, vocab: int, allowed=(0, 1)) -> float:
    """Expected fraction of adjacent pairs that are incompatible under q."""
    if not q_pair_marginals:
        return 0.0
    total = 0.0
    for mat in q_pair_marginals:
        for a in range(vocab):
            for b in range(vocab):
                if not compatible(a, b, vocab, allowed):
                    total += mat[a][b]
    return total / len(q_pair_marginals)


def product_pair_marginals(marginals):
    """Pair marginals of the independent product of given marginals."""
    L, V = len(marginals), len(marginals[0])
    return [
        [[marginals[i][a] * marginals[i + 1][b] for b in range(V)] for a in range(V)]
        for i in range(L - 1)
    ]


def unary_marginals(unary):
    out = []
    for row in unary:
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        s = sum(exps)
        out.append([e / s for e in exps])
    return out


def total_correlation(unary, W) -> float:
    """sum_i H(x_i) - H(x) = KL(joint || product of marginals): exactly
    the entropy an independent decoder with exact marginals over-produces.
    Note the sampling gap E_q[-log p] - H(p) = KL(q || p) is the reverse
    divergence and can be much larger."""
    _, marginals, _ = forward_backward(unary, W)
    h_marg = -sum(p * math.log(p) for row in marginals for p in row if p > 0)
    return h_marg - entropy(unary, W)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------

def _draw(probs, rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


def sample_exact(unary, W, rng: random.Random, clamp=None) -> list[int]:
    """Exact joint sample via scaled forward messages + backward sampling."""
    L, V = len(unary), len(unary[0])
    _, alpha, _, _, exp_W = _scaled_forward(unary, W, clamp)
    seq = [0] * L
    seq[L - 1] = _draw(alpha[L - 1], rng)
    for i in range(L - 2, -1, -1):
        nxt = seq[i + 1]
        weights = [alpha[i][a] * exp_W[a][nxt] for a in range(V)]
        s = sum(weights)
        seq[i] = _draw([w / s for w in weights], rng)
    return seq


def sample_independent(marginals, rng: random.Random) -> list[int]:
    return [_draw(row, rng) for row in marginals]


def violation_rate(seq, vocab: int, allowed=(0, 1)) -> float:
    if len(seq) < 2:
        return 0.0
    bad = sum(
        0 if compatible(seq[i], seq[i + 1], vocab, allowed) else 1
        for i in range(len(seq) - 1)
    )
    return bad / (len(seq) - 1)


# --------------------------------------------------------------------------
# Multi-step decoding (reveal a contiguous block per step, left to right)
# --------------------------------------------------------------------------

def decode_steps(unary, W, steps: int, mode: str, rng: random.Random) -> list[int]:
    """Reveal positions in ``steps`` contiguous blocks.

    mode="jodd": each block is sampled from its exact conditional joint
    given everything revealed so far (one forward-backward per step).
    mode="native": each block is sampled independently from the exact
    conditional marginals given revealed tokens only -- the strongest
    possible independent-within-step decoder.
    mode="unary": blocks sampled from the unary softmax, ignoring both
    dependence and revealed neighbours.
    """
    L, V = len(unary), len(unary[0])
    bounds = [round(i * L / steps) for i in range(steps + 1)]
    revealed: dict[int, int] = {}
    seq = [0] * L
    for s in range(steps):
        block = list(range(bounds[s], bounds[s + 1]))
        if not block:
            continue
        if mode == "unary":
            margs = unary_marginals([unary[i] for i in block])
            for j, pos in enumerate(block):
                seq[pos] = _draw(margs[j], rng)
        elif mode == "native":
            _, marginals, _ = forward_backward(unary, W, clamp=revealed or None)
            for pos in block:
                seq[pos] = _draw(marginals[pos], rng)
        elif mode == "jodd":
            # Exact conditional joint of the block: clamp revealed, then
            # sample the whole chain exactly and keep the block.  (The
            # CRF head does this with one forward-backward over the
            # missing runs; here we reuse the exact sampler.)
            full = sample_exact(unary, W, rng, clamp=revealed or None)
            for pos in block:
                seq[pos] = full[pos]
        else:
            raise ValueError(mode)
        for pos in block:
            revealed[pos] = seq[pos]
    return seq


def decode_random_order(unary, W, steps: int, mode: str, rng: random.Random) -> list[int]:
    """Like decode_steps but positions are revealed in a random order,
    chunked into ``steps`` groups.  JoDD's chunk joint is sampled exactly
    by the chain rule (each token conditioned on revealed + earlier chunk
    tokens, marginalizing the rest via forward-backward)."""
    L = len(unary)
    order = list(range(L))
    rng.shuffle(order)
    bounds = [round(i * L / steps) for i in range(steps + 1)]
    revealed: dict[int, int] = {}
    seq = [0] * L
    for s in range(steps):
        chunk = order[bounds[s]:bounds[s + 1]]
        if not chunk:
            continue
        if mode == "native":
            _, marginals, _ = forward_backward(unary, W, clamp=revealed or None)
            for pos in chunk:
                seq[pos] = _draw(marginals[pos], rng)
            for pos in chunk:
                revealed[pos] = seq[pos]
        elif mode == "jodd":
            for pos in chunk:
                _, marginals, _ = forward_backward(unary, W, clamp=revealed or None)
                seq[pos] = _draw(marginals[pos], rng)
                revealed[pos] = seq[pos]
        else:
            raise ValueError(mode)
    return seq


# --------------------------------------------------------------------------
# Reveal-all vs small-reveal supervision
# --------------------------------------------------------------------------

def expected_compatible_fraction(beta: float, vocab: int, allowed=(0, 1)) -> float:
    """E[fraction of compatible adjacent pairs] for a homogeneous chain
    (zero unary) -- the moment used to identify beta."""
    L = 64
    unary = [[0.0] * vocab for _ in range(L)]
    W = pairwise_matrix(vocab, beta, allowed)
    _, _, pair_marginals = forward_backward(unary, W)
    return 1.0 - expected_violation(pair_marginals, vocab, allowed)


def estimate_beta(compatible_fraction: float, vocab: int, allowed=(0, 1)) -> float:
    """Invert the moment map by bisection (monotone in beta)."""
    lo, hi = -2.0, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expected_compatible_fraction(mid, vocab, allowed) < compatible_fraction:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def beta_gradient(masked_positions, seq, beta: float, vocab: int, allowed=(0, 1)) -> float:
    """d/dbeta of the log-likelihood of the masked subset of one sequence
    under a homogeneous chain.  Exactly zero when no two masked positions
    are adjacent: small-reveal training gives no signal about dependence
    on such examples."""
    L = len(seq)
    masked = sorted(masked_positions)
    clamp = {i: seq[i] for i in range(L) if i not in set(masked)}
    unary = [[0.0] * vocab for _ in range(L)]
    W = pairwise_matrix(vocab, beta, allowed)
    _, _, pair_marginals = forward_backward(unary, W, clamp=clamp or None)
    # E_model[# compatible masked-adjacent pairs] under the conditional.
    e_model = 0.0
    data_count = 0.0
    masked_set = set(masked)
    for i in range(L - 1):
        if i in masked_set and (i + 1) in masked_set:
            data_count += 1.0 if compatible(seq[i], seq[i + 1], vocab, allowed) else 0.0
            for a in range(vocab):
                for b in range(vocab):
                    if compatible(a, b, vocab, allowed):
                        e_model += pair_marginals[i][a][b]
    return data_count - e_model


def train_beta_moment(n_examples: int, reveal_rate: float, true_beta: float,
                      vocab: int, length: int, rng: random.Random,
                      allowed=(0, 1)):
    """Estimate beta from co-masked adjacent pairs only.

    Each training example masks each position independently with
    probability ``reveal_rate`` (the fraction scored together in one
    step); only adjacent pairs that are both masked carry dependence
    signal.  Returns (beta_hat or None, n_co_masked_pairs).
    """
    unary = [[0.0] * vocab for _ in range(length)]
    W = pairwise_matrix(vocab, true_beta, allowed)
    compat = 0
    pairs = 0
    for _ in range(n_examples):
        seq = sample_exact(unary, W, rng)
        masked = [rng.random() < reveal_rate for _ in range(length)]
        for i in range(length - 1):
            if masked[i] and masked[i + 1]:
                pairs += 1
                if compatible(seq[i], seq[i + 1], vocab, allowed):
                    compat += 1
    if pairs == 0:
        return None, 0
    frac = compat / pairs
    frac = min(max(frac, 1e-6), 1 - 1e-6)
    return estimate_beta(frac, vocab, allowed), pairs


# --------------------------------------------------------------------------
# Low-rank pairwise approximation
# --------------------------------------------------------------------------

def _jacobi_eigen(mat):
    """Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations.
    Returns (eigenvalues, eigenvectors as columns list-of-lists)."""
    n = len(mat)
    a = [row[:] for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-12:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-14:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    return [a[i][i] for i in range(n)], v


def low_rank_approx(W, rank: int):
    """Best rank-``rank`` approximation of W (Frobenius) via SVD from the
    eigen-decomposition of W W^T.  Returns (W_rank, singular_values)."""
    V = len(W)
    gram = [[sum(W[i][k] * W[j][k] for k in range(V)) for j in range(V)] for i in range(V)]
    eigvals, eigvecs = _jacobi_eigen(gram)
    order = sorted(range(V), key=lambda i: -eigvals[i])
    sing = [math.sqrt(max(eigvals[i], 0.0)) for i in order]
    approx = [[0.0] * V for _ in range(V)]
    for r in range(min(rank, V)):
        idx = order[r]
        if sing[r] < 1e-12:
            continue
        u_col = [eigvecs[i][idx] for i in range(V)]          # left singular vec
        v_col = [sum(W[i][j] * u_col[i] for i in range(V)) / sing[r] for j in range(V)]
        for i in range(V):
            for j in range(V):
                approx[i][j] += sing[r] * u_col[i] * v_col[j]
    return approx, sing


def kl_between_chains(unary, W_true, W_q) -> float:
    """KL(q || p) where q uses W_q and p uses W_true, same unary. Exact."""
    log_z_p, _, _ = forward_backward(unary, W_true)
    log_z_q, q_marg, q_pair = forward_backward(unary, W_q)
    # E_q[-log p] - H(q);  H(q) = logZ_q - E_q[unary] - E_q[W_q]
    e_nll = expected_nll(q_marg, q_pair, unary, W_true, log_z_p)
    L, V = len(unary), len(unary[0])
    e_u = sum(q_marg[i][a] * unary[i][a] for i in range(L) for a in range(V))
    e_wq = sum(q_pair[i][a][b] * W_q[a][b] for i in range(L - 1) for a in range(V) for b in range(V))
    h_q = log_z_q - e_u - e_wq
    return e_nll - h_q


# --------------------------------------------------------------------------
# Entropy matching by temperature
# --------------------------------------------------------------------------

def tempered_marginals(marginals, temperature: float):
    out = []
    for row in marginals:
        logits = [math.log(max(p, 1e-300)) / temperature for p in row]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        out.append([e / s for e in exps])
    return out


def product_entropy(marginals) -> float:
    return -sum(p * math.log(p) for row in marginals for p in row if p > 0)


def match_entropy_temperature(marginals, target_entropy: float) -> float:
    lo, hi = 1e-3, 100.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if product_entropy(tempered_marginals(marginals, mid)) < target_entropy:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


# --------------------------------------------------------------------------
# Long-range dependence a chain cannot represent (exact enumeration oracle)
# --------------------------------------------------------------------------

def ring_exact(length: int, vocab: int, beta: float, eta: float, allowed=(0, 1)):
    """True model = chain + bonus eta if x_0 == x_{L-1}.  Enumerate exactly
    (small L, V).  Returns (logZ, p_ring_equal, expected compatible frac)."""
    W = pairwise_matrix(vocab, beta, allowed)
    total = 0.0
    ring = 0.0
    compat = 0.0
    seq = [0] * length

    def rec(i, score):
        nonlocal total, ring, compat
        if i == length:
            w = math.exp(score + (eta if seq[0] == seq[-1] else 0.0))
            total += w
            if seq[0] == seq[-1]:
                ring += w
            compat += w * (
                sum(1 for j in range(length - 1)
                    if compatible(seq[j], seq[j + 1], vocab, allowed))
                / (length - 1)
            )
            return
        for a in range(vocab):
            seq[i] = a
            rec(i + 1, score + (W[seq[i - 1]][a] if i else 0.0))

    rec(0, 0.0)
    return math.log(total), ring / total, compat / total
