import torch

from .quantile import expert_pinball


def relaxed_wta_loss(expert_q, y, taus, epsilon=0.05):
    """Relaxed winner-takes-all training of the experts (multiple-choice learning).

    expert_q [..., K, J] quantiles of each expert alone, y [...] the realised value.  For every token the
    expert with the lowest pinball loss is the winner; it gets weight 1 - epsilon and every other expert
    epsilon / (K - 1), so that no expert stops learning:
        L_wta = mean_tokens sum_k a_k l_k,   l_k = mean_tau rho_tau(y - Q_k(tau)).
    Returns (loss, winner index [...]).
    """
    loss = expert_pinball(expert_q, y, taus)
    K = loss.size(-1)
    with torch.no_grad():
        winner = loss.argmin(-1)
        a = torch.full_like(loss, epsilon / max(K - 1, 1)).scatter_(-1, winner.unsqueeze(-1), 1. - epsilon)
    return (a * loss).sum(-1).mean(), winner


def oracle_route_targets(expert_q, y, taus, temperature=0.5):
    """Soft routing targets from each expert's pinball loss on the realised future value.

    The per-token losses are standardised over the K experts:
        l_k = mean_tau rho_tau(y - Q_k(tau)),   p*_k = softmax_k(-(l_k - mean l) / (std l + eps) / T).
    Returns (p* [..., K], l [..., K]).  Computed without gradients: it is a target only.
    """
    with torch.no_grad():
        loss = expert_pinball(expert_q, y, taus)
        z = (loss - loss.mean(-1, keepdim=True)) / (loss.std(-1, keepdim=True, unbiased=False) + 1e-8)
        return (-z / temperature).softmax(-1), loss


def oracle_route_loss(router_logits, router_mask, expert_q, y, taus, temperature=0.5):
    """Cross-entropy between the gate and the oracle routing targets, and the hit rate of the best expert."""
    target_p, expert_loss = oracle_route_targets(expert_q, y, taus, temperature)
    loss = -(target_p * router_logits.log_softmax(-1)).sum(-1).mean()
    best = expert_loss.argmin(-1, keepdim=True)
    hit = router_mask.gather(-1, best).mean().detach()
    return loss, hit


def diversity_penalty(shapes, bandwidth=0.5):
    """Expert diversity constraint: mean RBF similarity between the K expert shapes of each token.

    With Dtilde_k = Delta_k / sg(wbar) (shapes divided by the token's mean expert width, without gradient),
        L_div = 1/(K(K-1)) sum_{i != j} exp(-||Dtilde_i - Dtilde_j||^2 / (2 h^2 J)),
    which is 1 when all experts coincide and falls towards 0 as their shapes separate.
    """
    K, J = shapes.shape[-2:]
    s = shapes.reshape(-1, K, J)
    scale = (s[..., -1] - s[..., 0]).mean(-1).detach().clamp_min(1e-6)
    s = s / scale[:, None, None]
    sq = s.square().sum(-1)
    d2 = (sq[:, :, None] + sq[:, None, :] - 2 * s @ s.transpose(-1, -2)) / J
    off = ~torch.eye(K, dtype=torch.bool, device=s.device)
    return (torch.exp(-d2 / (2 * bandwidth ** 2)) * off).sum((-1, -2)).mean() / (K * (K - 1))
