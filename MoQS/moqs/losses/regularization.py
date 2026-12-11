import torch
from torch.nn import functional as F


def variance_covariance(states, dim):
    """Variance and covariance regularization of VICReg (Bardes et al., 2022) on states [..., dim].

        L_var = mean_d max(0, 1 - sqrt(Var(z_d) + 1e-4)),
        L_cov = sum_{d != d'} Cov(z)_{d d'}^2 / dim.
    """
    a = states.reshape(-1, dim)
    variance = F.relu(1 - torch.sqrt(a.var(0, unbiased=False) + 1e-4)).mean()
    centered = a - a.mean(0)
    cov = centered.T @ centered / max(1, a.size(0) - 1)
    covariance = (cov.square().sum() - cov.diagonal().square().sum()) / dim
    return variance, covariance


def representation_regularization(reference, predicted, dim):
    """Anti-collapse terms averaged over the reference and the predicted future states."""
    var_ref, cov_ref = variance_covariance(reference, dim)
    var_pred, cov_pred = variance_covariance(predicted, dim)
    return (var_ref + var_pred) / 2, (cov_ref + cov_pred) / 2
