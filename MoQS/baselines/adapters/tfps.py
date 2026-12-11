"""TFPS (NeurIPS 2025): time-frequency pattern-specific experts, with the shared 17-quantile head (+QH).

Official code: https://github.com/syrGitHub/TFPS  (baselines/official/TFPS)
The official model models/PatchTST_MoE_cluster.Model is used: RevIN, patching,
the time and frequency encoders, subspace clustering (EDESC) and the
cluster-routed sparse MoE of both branches.  Training adds the official
clustering objective of exp/exp_main.py,
    alpha * L_cluster(time) + gama * L_cluster(frequency),
where each term is beta * KL(s || s~) plus the two orthogonality constraints
on the subspace bases D, with s~ the refined affinity of s.  +QH replaces the
Flatten_Head (2*d_model*P -> H) by the same Flatten_Head with output H*d,
followed by the shared quantile head; the forecasting MSE is replaced by the
pinball loss.  Defaults follow scripts/etth1.sh.

The official code allocates D with torch.Tensor(...) and never initialises it
(layers/InitializeD.py is imported but not called), so its start value is
whatever memory the allocator returns.  D is initialised orthogonally here,
the fixed point of the two constraints.
"""
import torch
from torch import nn

from baselines.common import Adapter, Options, QuantileHead, enter_official_repo, pinball, revin_denorm_quantiles

DEFAULTS = dict(e_layers=3, n_heads=4, d_model=16, d_ff=128, dropout=0.3, fc_dropout=0.3, head_dropout=0.0,
                individual=1, patch_len=16, stride=8, padding_patch='end', revin=1, affine=0, subtract_last=0,
                decomposition=0, kernel_size=25, T_num_expert=16, T_top_k=1, F_num_expert=16, F_top_k=1,
                eta=5, beta=0.1, alpha=1.0, gama=1.0, batch_size=128)


def refined_subspace_affinity(s):
    """Exp_Main._refined_subspace_affinity."""
    weight = s ** 2 / s.sum(0)
    return (weight.t() / weight.sum(1)).t()


class TFPSQH(Adapter):
    name = 'tfps_qh'
    source = 'https://github.com/syrGitHub/TFPS'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        if not o.revin:
            raise ValueError('the official forward only permutes the input when revin=1')
        if o.decomposition:
            raise ValueError('decomposition=1 refers to a class the official repository does not define')
        C = cfg.channels
        n_z = C * o.d_model
        for k in (o.T_num_expert, o.F_num_expert):
            if n_z % k:
                raise ValueError(f'TFPS needs channels*d_model ({n_z}) divisible by the number of experts ({k})')
        self.opt = o
        enter_official_repo('TFPS')
        from models.PatchTST_MoE_cluster import Model, Flatten_Head
        args = Options(enc_in=C, c_out=C, seq_len=cfg.context, pred_len=cfg.horizon, **vars(o))
        self.net = Model(args)
        d = cfg.dim
        # +QH: the official head with H*d outputs instead of H
        self.net.head = Flatten_Head(self.net.individual, self.net.n_vars, self.net.head_nf,
                                     cfg.horizon * d, head_dropout=o.head_dropout)
        self.head = QuantileHead(cfg, d)
        for branch in (self.net.model_time, self.net.model_frequency):
            nn.init.orthogonal_(branch.cluster.D)

    def _forward(self, x):
        """Model.forward of models/PatchTST_MoE_cluster.py up to the head."""
        net, cfg = self.net, self.cfg
        z = net.revin_layer(x, 'norm').permute(0, 2, 1)
        if net.padding_patch == 'end':
            z = net.padding_patch_layer(z)
        z = z.unfold(dimension=-1, size=net.patch_len, step=net.stride).permute(0, 1, 3, 2)
        s_time, _, x_time = net.model_time(z)
        s_freq, _, x_freq = net.model_frequency(z)
        state = net.head(x_time, x_freq)  # [B, C, H*d]
        B = x.shape[0]
        state = state.reshape(B, cfg.channels, cfg.horizon, cfg.dim).index_select(1, self.target_ids)
        q = self.head(state.permute(0, 2, 1, 3))  # RevIN space
        return s_time, s_freq, revin_denorm_quantiles(net.revin_layer, q, self.target_ids)

    def predict(self, x):
        return self._forward(x)[2]

    def official_loss(self, x, y):
        o = self.opt
        s_time, s_freq, q = self._forward(x)
        n_z = self.cfg.channels * o.d_model
        loss_t = self.net.model_time.cluster.total_loss(
            pred=s_time, target=refined_subspace_affinity(s_time.data), dim=n_z // o.T_num_expert,
            n_clusters=o.T_num_expert, beta=o.beta)
        loss_f = self.net.model_frequency.cluster.total_loss(
            pred=s_freq, target=refined_subspace_affinity(s_freq.data), dim=n_z // o.F_num_expert,
            n_clusters=o.F_num_expert, beta=o.beta)
        return pinball(q, y, self.taus) + o.alpha * loss_t + o.gama * loss_f
