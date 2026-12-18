## 1. Dependence strength: joint vs independent (exact, L=32, V=8, sigma_u=1)
| beta | H(joint) | total corr. | NLL indep-marginals | NLL unary | viol joint | viol indep | viol unary |
|---|---|---|---|---|---|---|---|
| 0.0 | 55.892 | 0.000 | 55.892 | 55.892 | 0.759 | 0.759 | 0.759 |
| 0.5 | 55.458 | 0.656 | 56.745 | 56.651 | 0.657 | 0.740 | 0.759 |
| 1.0 | 53.155 | 2.838 | 58.716 | 59.139 | 0.537 | 0.717 | 0.759 |
| 1.5 | 48.820 | 6.432 | 61.611 | 63.550 | 0.412 | 0.687 | 0.759 |
| 2.0 | 43.082 | 10.688 | 64.984 | 69.846 | 0.297 | 0.650 | 0.759 |
| 3.0 | 32.001 | 18.152 | 73.181 | 86.879 | 0.139 | 0.582 | 0.759 |

## 2. Steps to reveal (Monte-Carlo 400 seqs, L=32, V=8, beta=2; joint entropy = 43.08)
| steps | JoDD NLL | JoDD viol | native NLL | native viol | unary NLL | unary viol |
|---|---|---|---|---|---|---|
| 1 | 43.563 | 0.303 | 65.215 | 0.650 | 69.786 | 0.755 |
| 2 | 43.439 | 0.300 | 64.254 | 0.634 | 69.786 | 0.755 |
| 4 | 42.909 | 0.296 | 62.616 | 0.609 | 69.786 | 0.755 |
| 8 | 43.028 | 0.293 | 58.914 | 0.552 | 69.786 | 0.755 |
| 16 | 43.292 | 0.302 | 52.526 | 0.450 | 69.786 | 0.755 |
| 32 | 43.637 | 0.304 | 43.618 | 0.303 | 69.786 | 0.755 |

## 3. Random reveal order instead of blocks (Monte-Carlo 200 seqs, L=32, beta=2)
| steps | JoDD NLL | native NLL | native viol |
|---|---|---|---|
| 1 | 42.827 | 65.315 | 0.653 |
| 2 | 42.827 | 53.925 | 0.469 |
| 4 | 42.827 | 48.143 | 0.378 |
| 8 | 42.827 | 45.490 | 0.334 |
| 32 | 42.827 | 42.827 | 0.293 |

## 4. Reveal-all vs small-reveal supervision (true beta=2, V=8, L=32, 40 examples/trial, 12 trials)
| reveal rate r | P(adjacent pair co-masked)=r^2 | co-masked pairs/trial | beta_hat mean | beta_hat sd |
|---|---|---|---|---|
| 0.05 | 0.0025 | 3.2 | 3.513 | 3.818 |
| 0.1 | 0.0100 | 13.1 | 1.808 | 0.543 |
| 0.25 | 0.0625 | 79.0 | 1.890 | 0.309 |
| 0.5 | 0.2500 | 307.9 | 1.961 | 0.167 |
| 1.0 | 1.0000 | 1240.0 | 2.004 | 0.078 |

Fraction of training examples with beta-gradient exactly 0 (no co-masked neighbours), L=32:
- r=0.05: 0.955
- r=0.1: 0.760
- r=0.25: 0.180
- r=0.5: 0.000
- r=1.0: 0.000

## 5. Low-rank pairwise approximation (V=16, beta=2, L=32; KL(q_rank || p_true), nats/seq)
| rank | KL | params 2Vr (V=16) |
|---|---|---|
| 1 | 9.9226 | 32 |
| 2 | 8.9567 | 64 |
| 3 | 7.8241 | 96 |
| 4 | 6.5859 | 128 |
| 6 | 3.9797 | 192 |
| 8 | 1.7873 | 256 |
| 12 | 0.1761 | 384 |
| 16 | 0.0000 | 512 |
Singular values of W: 4.000, 3.923, 3.923, 3.696, 3.696, 3.326, 3.326, 2.828, 2.828, 2.222, 2.222, 1.531, 1.531, 0.780, 0.780, 0.000

Cost accounting per position (multiply-adds), full CRF V^2 vs low-rank V*r vs independent V:
| V | full V^2 | r=8 | r=16 | independent V | params 2Vr (r=16) |
|---|---|---|---|---|---|
| 256 | 65,536 | 2,048 | 4,096 | 256 | 8,192 |
| 1024 | 1,048,576 | 8,192 | 16,384 | 1,024 | 32,768 |
| 8192 | 67,108,864 | 65,536 | 131,072 | 8,192 | 262,144 |
| 32768 | 1,073,741,824 | 262,144 | 524,288 | 32,768 | 1,048,576 |

## 6. Entropy matching by temperature (exact, L=32, V=8)
| beta | H(joint) | H(indep) | tau to match | NLL tempered | viol tempered | viol joint |
|---|---|---|---|---|---|---|
| 0.5 | 55.458 | 56.114 | 0.961 | 56.091 | 0.740 | 0.657 |
| 1.0 | 53.155 | 55.993 | 0.852 | 55.905 | 0.708 | 0.537 |
| 2.0 | 43.082 | 53.770 | 0.634 | 53.101 | 0.553 | 0.297 |
| 3.0 | 32.001 | 50.153 | 0.515 | 47.730 | 0.377 | 0.139 |

## 7. Head misspecification (exact expected NLL under truth, L=32, V=8, beta=2, H=43.08)
| head | NLL | viol |
|---|---|---|
| exact CRF | 43.082 | 0.297 |
| CRF beta_hat=1 (half) | 56.992 | 0.537 |
| CRF beta_hat=3 (1.5x) | 34.184 | 0.139 |
| CRF beta_hat=0 (=indep unary) | 69.846 | 0.759 |
| CRF, unary noise sigma=0.5 | 44.648 | 0.313 |
| indep unary, noise sigma=0.5 | 70.350 | 0.764 |
| CRF, unary noise sigma=1.0 | 46.836 | 0.319 |
| indep unary, noise sigma=1.0 | 71.927 | 0.745 |
| CRF, unary noise sigma=2.0 | 54.667 | 0.425 |
| indep unary, noise sigma=2.0 | 78.402 | 0.783 |

## 8. Length scaling of the independent gap (exact, V=8, beta=2)
| L | H/L | NLL indep-marginals/L | gap/L | viol joint | viol indep |
|---|---|---|---|---|---|
| 8 | 1.5308 | 2.2190 | 0.6882 | 0.329 | 0.723 |
| 16 | 1.4090 | 2.1008 | 0.6918 | 0.300 | 0.669 |
| 32 | 1.3463 | 2.0307 | 0.6844 | 0.297 | 0.650 |
| 64 | 1.3488 | 2.0324 | 0.6836 | 0.301 | 0.648 |
| 128 | 1.3268 | 2.0157 | 0.6889 | 0.298 | 0.645 |
| 256 | 1.3013 | 1.9639 | 0.6625 | 0.292 | 0.625 |

## 9. Long-range dependence the chain cannot represent (exact enumeration, L=8, V=4, beta=1.5)
| eta (bonus x0=x_{L-1}) | P(x0=x_{L-1}) true | P chain model | compatible frac true |
|---|---|---|---|
| 0.0 | 0.251 | 0.250 | 0.818 |
| 1.0 | 0.477 | 0.250 | 0.818 |
| 2.0 | 0.713 | 0.250 | 0.819 |
| 4.0 | 0.948 | 0.250 | 0.820 |

## 10. Inverting the paper's headline numbers (algebra, not simulation)
- Half the steps at 1.9x throughput: 2/(1+overhead) = 1.9  =>  head overhead = 0.053 of one backbone step.
- If the head cost 25% of a backbone step, half-steps would give 1.60x; at 50% overhead, 1.33x; break-even at 100%.
- ~100k-parameter head: at rank r with hidden dim d, a d x r projection is 100k when e.g. (d, r) = (768, 130), (1024, 98), (2048, 49), (4096, 24); two such projections halve r.  A full V x V pairwise table reaches 100k already at V=316, so the head cannot be a materialised vocab-by-vocab table.

(benchmark wall time 78.5s)
