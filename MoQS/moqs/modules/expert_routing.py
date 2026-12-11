"""Fixed-budget sparse routing with optional always-on experts.

The always-on experts occupy the first slots in the same expert pool; the
remaining slots compete for the rest of the activation budget.  Keeping the
gate and all expert modules the same makes the two configurations directly
comparable.
"""

import torch


def route_experts(logits, active, always_on=0, renormalize=False):
    """Return full-softmax scores, the hard activation mask and mixture weights.

    ``active`` includes the always-on experts.  By default the
    weights are the hard mask applied to a softmax over *all* experts and are
    not renormalized, so they sum to at most one.  ``renormalize=True`` divides
    by the selected mass, so the weights form a convex combination over the
    active experts (required by the decoder-side quantile-function experts).
    An always-on expert is always evaluated but its contribution is still
    weighted by the learned gate.
    """
    experts = logits.shape[-1]
    if not (0 <= always_on < active <= experts):
        raise ValueError('require 0 <= always_on < active <= experts')
    routed_logits = logits[..., always_on:]
    routed_count = active - always_on
    routed_prob = routed_logits.softmax(dim=-1)
    probs = logits.softmax(dim=-1)
    indices = routed_logits.topk(routed_count, dim=-1).indices
    routed_mask = torch.zeros_like(routed_logits).scatter_(-1, indices, 1.)
    if always_on:
        mask = torch.cat((torch.ones_like(logits[..., :always_on]), routed_mask), dim=-1)
    else:
        mask = routed_mask
    weights = probs * mask
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return probs, mask, weights, routed_prob
