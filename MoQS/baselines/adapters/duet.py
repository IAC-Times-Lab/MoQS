"""DUET (KDD 2025): dual clustering of temporal patterns and channels, with the shared 17-quantile head (+QH).

Official code: https://github.com/decisionintelligence/DUET  (baselines/official/DUET)
The official DUETModel (ts_benchmark/baselines/duet/models/duet_model.py) is
used: RevIN, the temporal clustering mixture of linear pattern extractors with
noisy top-k gating, the Mahalanobis channel mask and the masked channel
Transformer.  Training adds the official auxiliary loss returned by the
temporal clustering layer (cv^2 of expert importance + cv^2 of load, weight 1,
as `additional_loss` in duet.py / deep_forecasting_model_base.py).  +QH
replaces linear_head (d_model -> H) by d_model -> H*d with the same dropout,
followed by the shared quantile head; the official MAE is replaced by the
pinball loss.  All channels enter the model; the targets are read out after
the channel Transformer.  Defaults follow
scripts/multivariate_forecast/ETTh1_script/DUET.sh (horizon 96).
"""
import torch
from einops import rearrange
from torch import nn

from baselines.common import (Adapter, Options, QuantileHead, enter_official_repo, namespace_package, pinball,
                               revin_denorm_quantiles)

DEFAULTS = dict(CI=1, d_model=512, d_ff=512, dropout=0.5, e_layers=1, factor=3, fc_dropout=0.1, k=1,
                n_heads=1, num_experts=2, patch_len=48, hidden_size=256, moving_avg=25, noisy_gating=True,
                activation='gelu', output_attention=0, stride=8, period_len=4, seg_len=6, win_size=2,
                freq='h', d_layers=1)


class DUETQH(Adapter):
    name = 'duet_qh'
    source = 'https://github.com/decisionintelligence/DUET'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        root = enter_official_repo('DUET')
        # skip ts_benchmark/baselines/duet/__init__.py, which pulls in the whole benchmark framework
        namespace_package('ts_benchmark', root / 'ts_benchmark')
        namespace_package('ts_benchmark.baselines', root / 'ts_benchmark' / 'baselines')
        namespace_package('ts_benchmark.baselines.duet', root / 'ts_benchmark' / 'baselines' / 'duet')
        from ts_benchmark.baselines.duet.models.duet_model import DUETModel
        C = cfg.channels
        args = Options(seq_len=cfg.context, pred_len=cfg.horizon, horizon=cfg.horizon, enc_in=C, dec_in=C,
                       c_out=C, **vars(o))
        self.net = DUETModel(args)
        self.net.linear_head = nn.Sequential(nn.Linear(o.d_model, cfg.horizon * cfg.dim), nn.Dropout(o.fc_dropout))
        self.head = QuantileHead(cfg, cfg.dim)

    def _forward(self, x):
        """DUETModel.forward with the widened head."""
        net, cfg = self.net, self.cfg
        B = x.shape[0]
        if net.CI:
            out, importance = net.cluster(rearrange(x, 'b l n -> (b n) l 1'))
            feature = rearrange(out, '(b n) l 1 -> b l n', b=B)
        else:
            feature, importance = net.cluster(x)
        feature = rearrange(feature, 'b d n -> b n d')
        if net.n_vars > 1:
            mask = net.mask_generator(rearrange(x, 'b l n -> b n l'))
            feature, _ = net.Channel_transformer(x=feature, attn_mask=mask)
        state = net.linear_head(feature)  # [B, C, H*d]
        state = state.reshape(B, cfg.channels, cfg.horizon, cfg.dim).index_select(1, self.target_ids)
        q = self.head(state.permute(0, 2, 1, 3))  # RevIN space
        return revin_denorm_quantiles(net.cluster.revin, q, self.target_ids), importance

    def predict(self, x):
        return self._forward(x)[0]

    def official_loss(self, x, y):
        q, importance = self._forward(x)
        return pinball(q, y, self.taus) + importance.sum()
