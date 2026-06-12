"""KL divergence cost for distribution alignment.

Ported from ../nomad_pytorch/primate_reaching/train_align.py
"""

import torch
from torch.distributions import MultivariateNormal, kl_divergence


def kl_cost(d0_align: torch.Tensor, dk_align: torch.Tensor) -> torch.Tensor:
    """KL(N(d0) || N(dk)) with full covariance.

    Fits multivariate Gaussians to both sets of samples and computes
    the KL divergence between them.

    Args:
        d0_align: Day 0 representations, shape (N, D) or (B, T, D)
        dk_align: Day k representations, same shape as d0_align

    Returns:
        Scalar KL divergence value.
    """
    jitter = 1e-6

    if d0_align.dim() > 2:
        d = d0_align.shape[-1]
        d0_align = d0_align.reshape(-1, d)
        dk_align = dk_align.reshape(-1, d)

    d0_mean = d0_align.mean(dim=0)
    dk_mean = dk_align.mean(dim=0)

    n = d0_align.shape[0]
    d0_centered = d0_align - d0_mean.unsqueeze(0)
    dk_centered = dk_align - dk_mean.unsqueeze(0)
    d0_cov = (d0_centered.T @ d0_centered) / (n - 1)
    dk_cov = (dk_centered.T @ dk_centered) / (n - 1)

    dim = d0_cov.shape[0]
    jitter_mat = torch.eye(dim, device=d0_cov.device) * jitter
    d0_cov = d0_cov + jitter_mat
    dk_cov = dk_cov + jitter_mat

    d0_dist = MultivariateNormal(d0_mean, d0_cov)
    dk_dist = MultivariateNormal(dk_mean, dk_cov)

    return kl_divergence(d0_dist, dk_dist)
