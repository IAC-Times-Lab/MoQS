"""Any-quantile N-BEATS (Information Fusion 2026).

Official code: https://github.com/boreshkinai/any-quantile  (baselines/official/any-quantile)
The official NBEATS-AQ backbones (modules/nbeats.py) and the training recipe of
model/models.py are used: max-abs window normalisation, one random quantile
level per series drawn uniformly in each step, and the multi-quantile pinball
loss.  At evaluation the 17 levels are queried and, as in the paper, sorted
to remove crossings.  The model is univariate and is applied to each target
column independently.  The paper reports FiLM conditioning as the strongest
variant, which is the default here.
"""
import numpy as np
import torch

from baselines.common import Adapter, Options, enter_official_repo

DEFAULTS = dict(backbone='NBEATSAQFILM', num_blocks=30, num_layers=3, layer_width=1024, share=False,
                max_norm=True, q_distribution='uniform', q_parameter=0.3)


class AnyQuantile(Adapter):
    name = 'any_quantile'
    source = 'https://github.com/boreshkinai/any-quantile'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        enter_official_repo('any-quantile')
        import modules.nbeats as nbeats
        backbone = getattr(nbeats, o.backbone)
        self.net = backbone(num_blocks=o.num_blocks, num_layers=o.num_layers, layer_width=o.layer_width,
                            share=o.share, size_in=cfg.context, size_out=cfg.horizon)

    def _series(self, x):
        h = self.targets(x).permute(0, 2, 1).reshape(-1, x.shape[1])  # [B*Ct, L]
        scale = h.abs().max(dim=-1, keepdim=True)[0]
        if self.opt.max_norm:
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        else:
            scale = torch.ones_like(scale)
        return h / scale, scale

    def _forecast(self, x, q):
        h, scale = self._series(x)
        out = self.net(h, q) * scale[..., None]  # [B*Ct, H, Q]
        B, Ct = x.shape[0], self.n_targets
        return out.reshape(B, Ct, self.cfg.horizon, -1).permute(0, 2, 1, 3)

    def predict(self, x):
        q = self.taus.view(1, -1).expand(x.shape[0] * self.n_targets, -1)
        return self._forecast(x, q).sort(dim=-1)[0]

    def official_loss(self, x, y):
        n = x.shape[0] * self.n_targets
        if self.opt.q_distribution == 'uniform':
            q = torch.rand(n, 1, device=x.device)
        else:
            q = torch.as_tensor(np.random.beta(self.opt.q_parameter, self.opt.q_parameter, size=(n, 1)),
                                dtype=x.dtype, device=x.device)
        pred = self._forecast(x, q)[..., 0]  # [B, H, Ct]
        qq = q.view(x.shape[0], self.n_targets).unsqueeze(1)
        # losses/pinball.py MQLoss on standardised targets
        return torch.where(y >= pred, qq * (y - pred), (1 - qq) * (pred - y)).mean()
