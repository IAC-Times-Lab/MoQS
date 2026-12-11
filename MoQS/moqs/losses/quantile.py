import torch


def pinball_loss(y, q, taus):
    """Quantile (pinball) loss averaged over samples, steps, variables and levels.

    y [B, H, C], q [B, H, C, J], taus [J]:
        L_q = mean rho_tau(y - Q(tau)),   rho_tau(u) = max(tau u, (tau - 1) u).
    """
    diff = y.unsqueeze(-1) - q
    return torch.maximum(taus * diff, (taus - 1) * diff).mean()


def expert_pinball(expert_q, y, taus):
    """Pinball loss of each expert alone: expert_q [..., K, J], y [...] -> [..., K]."""
    diff = y[..., None, None] - expert_q
    return torch.maximum(taus * diff, (taus - 1) * diff).mean(-1)
