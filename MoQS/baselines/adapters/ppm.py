"""PPM (ICML 2026): probabilistic forecasting through a K-sample latent MLP.

Official code: https://github.com/ljl8336/PPM  (baselines/official/PPM)
The official network model_ppm/PPMF/MLP_PPM.Model is used unchanged: it
instance-normalises each channel, draws K latent samples and decodes K future
paths in the original scale.  Training uses the official objective of
model_ppm/exp/exp_main.py,
    tau * KDE-NLL(samples, y; Gaussian kernel, bandwidth var) + MSE(sample mean, y),
with the per-window log-likelihood clamped at -25 as in the official code.
The 17 quantiles are the empirical quantiles of K_eval paths.  The network is
channel-independent, so it runs on the target columns.  Defaults follow
scripts/MLP/ETTh1.sh (K = 100, var = 0.3, tau = 0.1, d_model = 256, d_ff = 512).
"""
import math

import torch

from baselines.common import Adapter, Options, empirical_quantiles, enter_official_repo

DEFAULTS = dict(d_model=256, d_ff=512, K=100, K_eval=100, tau=0.1, var=0.3)


def kde_gaussian_nll(pred, true, h):
    """exp_main.kde_loss with kernel='gaussian'; pred [B, K, H, N], true [B, H, N]."""
    K = pred.shape[1]
    u = (pred - true.unsqueeze(1)) / h
    log_kernel = -0.5 * u.pow(2) - 0.5 * math.log(2 * math.pi)
    log_p = (torch.logsumexp(log_kernel, dim=1) - (math.log(K) + math.log(h))).mean(dim=(-1, -2))
    return -torch.clamp(log_p, min=-25).mean()


class PPM(Adapter):
    name = 'ppm'
    source = 'https://github.com/ljl8336/PPM'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        enter_official_repo('PPM')
        from model_ppm.PPMF.MLP_PPM import Model
        self.net = Model(Options(seq_len=cfg.context, pred_len=cfg.horizon, d_model=o.d_model,
                                 d_ff=o.d_ff, K=o.K))

    def official_loss(self, x, y):
        out = self.net(self.targets(x), self.opt.K)[:, :, -self.cfg.horizon:, :]  # [B, K, H, Ct]
        mean_loss = (out.mean(dim=1) - y).pow(2).mean()
        return self.opt.tau * kde_gaussian_nll(out, y, float(self.opt.var)) + mean_loss

    @torch.no_grad()
    def predict(self, x):
        out = self.net(self.targets(x), self.opt.K_eval)[:, :, -self.cfg.horizon:, :]
        return empirical_quantiles(out, self.taus, dim=1)  # [B, H, Ct, J]
