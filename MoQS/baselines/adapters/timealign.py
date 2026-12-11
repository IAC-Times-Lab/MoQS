"""TimeAlign (ICLR 2026) with the shared 17-quantile head (+QH).

Official code: https://github.com/TROUBADOUR000/TimeAlign  (baselines/official/TimeAlign)
The official model, its reconstruction branch and its global-local alignment
loss are used unchanged; only the output projection `proj_x` (d*N -> H) is
replaced by d*N -> H*d followed by the quantile head, and the point MSE term
is replaced by the pinball loss.  TimeAlign has no cross-channel mixing, so it
is run on the target columns.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from baselines.common import Adapter, Options, QuantileHead, enter_official_repo, largest_divisor_at_most, pinball

DEFAULTS = dict(d_model=32, d_ff=32, e_layers=2, dropout=0.1, patch_num=24, pos=1, layer_norm=1,
                local_margin=0.5, global_margin=0.0, loc=1, glo=1, w_align=0.1, w_recon=1.0)


class TimeAlignQH(Adapter):
    name = 'timealign_qh'
    source = 'https://github.com/TROUBADOUR000/TimeAlign'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        common = largest_divisor_at_most(math.gcd(cfg.context, cfg.horizon), o.patch_num)
        if common != o.patch_num:
            print(f'[timealign_qh] patch_num {o.patch_num} does not divide L={cfg.context} and H={cfg.horizon}; using {common}')
            o.patch_num = common
        self.opt = o
        enter_official_repo('TimeAlign')
        from models.TimeAlign import Model
        args = Options(task_name='long_term_forecast', seq_len=cfg.context, pred_len=cfg.horizon,
                       enc_in=self.n_targets, **vars(o))
        self.net = Model(args)
        d = cfg.dim
        self.net.proj_x = nn.Linear(o.d_model * o.patch_num, cfg.horizon * d)
        self.head = QuantileHead(cfg, d)

    def _encode(self, x, y=None):
        """Official TimeAlign forward up to the projections (models/TimeAlign.py)."""
        net, o = self.net, self.opt
        B, T, C = x.shape
        x = net.normalization_x(x, 'norm')
        x = net.patch_emb_x(x.permute(0, 2, 1).reshape(-1, C * T))
        training = y is not None
        if training:
            L = y.shape[1]
            y = net.normalization_y(y, 'norm')
            y = net.patch_emb_y(y.permute(0, 2, 1).reshape(-1, C * L))
        align = x.new_zeros(())
        for i in range(net.e_layers):
            x = x + net.encoder[i](x)
            if net.layer_norm:
                x = net.norm_x[i](x)
            if training:
                x_ = net.ffn[i](x)
                y = y + net.autoencoder[i](y)
                if net.layer_norm:
                    y = net.norm_y[i](y)
                align = align + net.align(x_, y.detach())
        align = align / net.e_layers
        y_rec = None
        if training:
            y_rec = net.proj_y(y.reshape(-1, C, net.patch_num, net.d_model).flatten(start_dim=-2)).permute(0, 2, 1)
            y_rec = net.normalization_y(y_rec, 'denorm')
        return x, align, y_rec

    def _quantiles(self, tokens, C):
        net, cfg = self.net, self.cfg
        B = tokens.shape[0]
        state = net.proj_x(tokens.reshape(B, C, net.patch_num, net.d_model).flatten(start_dim=-2))
        state = state.reshape(B, C, cfg.horizon, cfg.dim).permute(0, 2, 1, 3)
        q = self.head(state)  # normalised by the per-window statistics of normalization_x
        mean, std = net.normalization_x.mean, net.normalization_x.stdev  # [B, 1, C]
        return q * std.unsqueeze(-1) + mean.unsqueeze(-1)

    def predict(self, x):
        xt = self.targets(x)
        tokens, _, _ = self._encode(xt)
        return self._quantiles(tokens, xt.shape[2])

    def official_loss(self, x, y):
        xt = self.targets(x)
        tokens, align, y_rec = self._encode(xt, y)
        q = self._quantiles(tokens, xt.shape[2])
        return pinball(q, y, self.taus) + self.opt.w_recon * F.mse_loss(y_rec, y) + self.opt.w_align * align
