from torch.nn import functional as F


def future_state_losses(pred, target, recon, y_norm, multi_step=None):
    """Future-state supervision.

    pred [B, H, C, d] predicted future states, target [B, H, C, d] states of the reference branch that
    encodes the realised future, recon [B, H, C] decoding of the reference states, y_norm [B, H, C].
    The reference states are targets only (no gradient through them in the alignment terms).
    multi_step enables the step-difference term (default: more than one step along dim 1).
    Returns the alignment (smooth L1), cosine, reconstruction (L1) and step-difference terms.
    """
    target_sg = target.detach()
    state = F.smooth_l1_loss(pred, target_sg)
    cosine = (1 - F.cosine_similarity(pred, target_sg, dim=-1)).mean()
    reconstruction = F.l1_loss(recon, y_norm)
    if multi_step is None:
        multi_step = pred.size(1) > 1
    if multi_step:
        change = F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1], (target[:, 1:] - target[:, :-1]).detach())
    else:
        change = state.new_zeros(())
    return {"state": state, "cosine": cosine, "recon": reconstruction, "change": change}
