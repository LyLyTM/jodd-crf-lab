"""Simulation of the Joint Discrete Diffusion (JoDD) CRF-head mechanism."""

from .core import (  # noqa: F401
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
    sample_independent,
    tempered_marginals,
    total_correlation,
    train_beta_moment,
    unary_marginals,
    violation_rate,
)

__version__ = "0.1.0"
