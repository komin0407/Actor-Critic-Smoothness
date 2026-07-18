# ReLU–SiLU activation ablation

## Protocol

- Environment: Gymnasium `Pendulum-v1`
- Backbone: TD3
- Training: 100,000 environment steps
- Evaluation: deterministic policy, ten fixed validation seeds, one 200-step episode per seed
- Reward: mean episode return; higher is better
- Smoothness: frequency-weighted one-sided FFT magnitude of the action sequence; lower is better
- PAVE reference: reward `-156.1981`, smoothness `0.340948`

The joint score is the weaker percentage gain relative to PAVE:

`score = min((reward - reward0) / |reward0| * 100, (smooth0 - smoothness) / smooth0 * 100)`.

## Measurements

| Activation | Training seed | Reward ↑ | Smoothness ↓ | Score ↑ |
|---|---:|---:|---:|---:|
| PAVE reference | — | -156.1981 | 0.340948 | 0.0000 |
| ReLU | 20260717 | -165.7679 | 0.285078 | -6.1267 |
| SiLU | 20260717 | -157.0709 | 0.363728 | -6.6814 |
| ReLU | 20260718 | -159.3269 | 0.352022 | -3.2481 |
| SiLU | 20260718 | -156.1563 | 0.541940 | -58.9509 |

## Paired differences

| Training seed | Δ reward (SiLU − ReLU) ↑ | Δ smoothness (SiLU − ReLU) ↓ | Δ score (SiLU − ReLU) ↑ |
|---|---:|---:|---:|
| 20260717 | +8.6970 | +0.078650 | -0.5547 |
| 20260718 | +3.1706 | +0.189918 | -55.7028 |

Two-seed means:

| Activation | Mean reward ↑ | Mean smoothness ↓ | Mean score ↑ | Worst score ↑ |
|---|---:|---:|---:|---:|
| ReLU | -162.5474 | 0.318550 | -4.6874 | -6.1267 |
| SiLU | -156.6136 | 0.452834 | -32.8162 | -58.9509 |

## Interpretation

SiLU consistently shifted the learned policy toward higher return, but it did not improve temporal action smoothness. On seed `20260718`, the smoothness degradation was large enough to reduce the joint score by `55.7028` points, well beyond the campaign's `7.5`-point noise-equivalence threshold.

A smooth activation function does not by itself guarantee a low-frequency action sequence along environment trajectories. In this method, changing both actor and critics also changes the geometry and conflict frequency of the normalized return and temporal gradients. The ReLU version therefore remains the canonical method, while the SiLU files are preserved as an exact negative ablation.

No superiority over PAVE is claimed.
