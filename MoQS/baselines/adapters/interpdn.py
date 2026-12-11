"""interPDN (AAAI 2026): direct per-step probability distribution modelling.

Official code: https://github.com/leonardokong486/interPDN  (baselines/official/interPDN)
The official network and training objective (arctan-weighted MAE on the
expected value plus the three consistency terms of exp/exp_main.py) are used
unchanged.  The model already outputs a categorical distribution over two
interleaved support sets per step; the 17 quantiles are read from the mixture
that the official forward pass uses for its point output, by interpolating its
cumulative distribution.  The network is channel independent and is run on the
target columns.  The coarse branch downsamples by 4, so H must be divisible by 4.
"""
import math

import torch
import torch.nn.functional as F

from baselines.common import Adapter, Options, discrete_quantiles, enter_official_repo, working_directory

DEFAULTS = dict(patch_len=16, stride=8, padding_patch='end', ma_type='ema', alpha=0.3, beta=0.3,
                revin=1, con_cls_1=0.05, con_cls_2=0.05, con_time=0.1)


class InterPDN(Adapter):
    name = 'interpdn'
    source = 'https://github.com/leonardokong486/interPDN'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        if cfg.horizon % 4:
            raise ValueError('interPDN downsamples the horizon by 4; choose H divisible by 4')
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        root = enter_official_repo('interPDN')
        from models.interPDN import Model
        args = Options(seq_len=cfg.context, pred_len=cfg.horizon, enc_in=self.n_targets, **vars(o))
        original_cuda = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self  # the official __init__ hard-codes .cuda()
        try:
            with working_directory(root):  # reads idx2.xlsx relative to the repository
                self.net = Model(args)
        finally:
            torch.Tensor.cuda = original_cuda
        idx1, idx2 = self.net.idx_1.clone(), self.net.idx_2.clone()
        del self.net.idx_1, self.net.idx_2
        self.net.register_buffer('idx_1', idx1)
        self.net.register_buffer('idx_2', idx2)
        ratio = torch.tensor([-math.atan(i + 1) + math.pi / 4 + 1 for i in range(cfg.horizon)])
        self.register_buffer('ratio', ratio.view(1, -1, 1))

    @staticmethod
    def _branch(raw, idx):
        raw = raw.reshape(raw.shape[0], raw.shape[1] // 25, 25, raw.shape[2])
        cls = torch.softmax(raw, dim=2)
        mean = torch.einsum('blec,ei->blic', cls, idx).squeeze(2)
        return cls, mean

    def _run(self, x):
        """Official Model.forward (models/interPDN.py), also returning the distributions."""
        net = self.net
        if net.revin:
            x = net.revin_layer(x, 'norm')
        if net.ma_type == 'reg':
            s = t = x
        else:
            s, t = net.decomp(x)
        c1, o1 = self._branch(net.net_1(s, t), net.idx_1)
        c2, o2 = self._branch(net.net_2(s, t), net.idx_2)
        e1 = c1.permute(0, 3, 1, 2).max(-1)[0]
        e2 = c2.permute(0, 3, 1, 2).max(-1)[0]
        mask = (e1 / (e1 + e2)).permute(0, 2, 1)
        fine = o1 * mask + o2 * (1 - mask)
        down = fine.reshape(fine.shape[0], fine.shape[1] // 4, 4, fine.shape[2]).mean(2)
        c3, o3 = self._branch(net.net_3(s, t), net.idx_1)
        c4, o4 = self._branch(net.net_4(s, t), net.idx_2)
        e3 = c3.permute(0, 3, 1, 2).max(-1)[0]
        e4 = c4.permute(0, 3, 1, 2).max(-1)[0]
        mask_c = (e3 / (e3 + e4)).permute(0, 2, 1)
        grain = o3 * mask_c + o4 * (1 - mask_c)
        cons = (F.mse_loss(grain, down), F.mse_loss(o2, o1), F.mse_loss(o4, o3))
        output = net.revin_layer(fine, 'denorm') if net.revin else fine
        return output, cons, (c1, c2, mask)

    def _denorm_values(self, v):
        rv = self.net.revin_layer
        if not self.net.revin:
            return v
        if rv.affine:
            v = (v - rv.affine_bias.view(1, 1, -1, 1)) / (rv.affine_weight.view(1, 1, -1, 1) + rv.eps * rv.eps)
        return v * rv.stdev.unsqueeze(-1) + rv.mean.unsqueeze(-1)

    def predict(self, x):
        _, _, (c1, c2, mask) = self._run(self.targets(x))
        B, H, _, C = c1.shape
        values = torch.cat([self.net.idx_1.view(1, 1, 1, 25).expand(B, H, C, 25),
                            self.net.idx_2.view(1, 1, 1, 25).expand(B, H, C, 25)], dim=-1)
        probs = torch.cat([c1.permute(0, 1, 3, 2) * mask.unsqueeze(-1),
                           c2.permute(0, 1, 3, 2) * (1 - mask).unsqueeze(-1)], dim=-1)
        return discrete_quantiles(self._denorm_values(values), probs, self.taus)

    def official_loss(self, x, y):
        out, (con_time, con_1, con_2), _ = self._run(self.targets(x))
        loss = F.l1_loss(out * self.ratio, y * self.ratio)
        return loss + self.opt.con_cls_1 * con_1 + self.opt.con_cls_2 * con_2 + self.opt.con_time * con_time
