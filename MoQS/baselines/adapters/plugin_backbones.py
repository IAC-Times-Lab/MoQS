"""PatchTST, iTransformer and DLinear with a per-step state head, for the plug-in experiment.

The plug-in experiment asks whether the decoder-side quantile-function experts of MoQS help on top of
backbones other than the MoQS encoder.  Every backbone here ends, like the other +QH adapters
(duet_qh, tfps_qh, ...), in a projection to H * d per target followed by baselines.common.QuantileHead,
which is the shared quantile head (run.py --plugin-head qh) or the decoder-side experts (--plugin-head qe).
Only the output layer differs between the two runs of a backbone.

These are compact re-implementations of the official architectures (no official repository is vendored
for them in baselines/official); the official final projection to H is replaced by a projection to H * d:
  PatchTST     (Nie et al., ICLR 2023; github.com/yuqinie98/PatchTST)  channel-independent patches with end
               replication padding, learned positional encoding, Transformer encoder layers with BatchNorm
               (post-norm, as TSTEncoderLayer), flatten head; RevIN without affine parameters.
  iTransformer (Liu et al., ICLR 2024; github.com/thuml/iTransformer)  each variable's whole history is one
               token (Linear L -> d_model), post-norm Transformer encoder over the variables, final LayerNorm,
               projector; non-stationary normalization (mean / std of the window, no affine parameters).
  DLinear      (Zeng et al., AAAI 2023; github.com/cure-lab/LTSF-Linear)  moving-average decomposition
               (replicate padding), one linear map for the seasonal and one for the trend part, shared by the
               channels (individual=False); no normalization, as in the official model.
Defaults: PatchTST as in the official ETTh1 script (d_model 16, 4 heads, 3 layers, d_ff 128, dropout 0.3);
iTransformer and DLinear with moderate settings close to the official ETTh1 scripts (check them against the
official scripts before the final runs).  Override any of them with --baseline-args (BASELINE_ARGS in the scripts).
PatchTST and DLinear are channel-independent, so only the target channels are processed.
"""
import math

import torch
from torch import nn

from baselines.common import Adapter, Options, QuantileHead, pinball


class WindowNorm(nn.Module):
    """RevIN without affine parameters: per window and channel mean / std over the history."""

    def forward(self, x):
        self.mean = x.mean(1, keepdim=True).detach()
        self.std = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5).detach()
        return (x - self.mean) / self.std

    def denorm_quantiles(self, q, channels=None):
        """q [B, H, Ct, J]; channels selects the columns of the stored statistics (None: all)."""
        mean, std = self.mean, self.std
        if channels is not None:
            mean, std = mean.index_select(2, channels), std.index_select(2, channels)
        return q * std.unsqueeze(-1) + mean.unsqueeze(-1)


def to_state(out, B, n_targets, H, d):
    """[B * Ct, H * d] or [B, Ct, H * d] -> [B, H, Ct, d]."""
    return out.reshape(B, n_targets, H, d).permute(0, 2, 1, 3)


class _BatchNormSeq(nn.Module):
    """BatchNorm1d over the feature axis of [N, T, D] (PatchTST's Transpose -> BatchNorm1d -> Transpose)."""

    def __init__(self, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class _PatchTSTLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, attn_dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=attn_dropout, batch_first=True)
        self.drop_attn = nn.Dropout(dropout)
        self.norm_attn = _BatchNormSeq(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop_ffn = nn.Dropout(dropout)
        self.norm_ffn = _BatchNormSeq(d_model)

    def forward(self, x):
        x = self.norm_attn(x + self.drop_attn(self.attn(x, x, x, need_weights=False)[0]))
        return self.norm_ffn(x + self.drop_ffn(self.ff(x)))


PATCHTST_DEFAULTS = dict(patch_len=16, stride=8, d_model=16, n_heads=4, e_layers=3, d_ff=128, dropout=0.3,
                         attn_dropout=0.0, head_dropout=0.0, revin=1)


class PatchTSTQH(Adapter):
    name = 'patchtst_qh'
    source = 'https://github.com/yuqinie98/PatchTST'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = self.opt = Options.build(PATCHTST_DEFAULTS, overrides)
        if o.d_model % o.n_heads:
            raise ValueError('d_model must be divisible by n_heads')
        if cfg.context < o.patch_len:
            raise ValueError('context shorter than patch_len')
        self.n_patches = (cfg.context - o.patch_len) // o.stride + 1 + 1       # padding_patch='end' adds one patch
        self.pad = nn.ReplicationPad1d((0, o.stride))
        self.norm = WindowNorm() if o.revin else None
        self.W_P = nn.Linear(o.patch_len, o.d_model)
        self.W_pos = nn.Parameter(torch.empty(self.n_patches, o.d_model).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(o.dropout)
        self.layers = nn.ModuleList([_PatchTSTLayer(o.d_model, o.n_heads, o.d_ff, o.dropout, o.attn_dropout)
                                     for _ in range(o.e_layers)])
        self.flatten_head = nn.Sequential(nn.Flatten(start_dim=-2), nn.Dropout(o.head_dropout),
                                          nn.Linear(o.d_model * self.n_patches, cfg.horizon * cfg.dim))
        self.head = QuantileHead(cfg, cfg.dim)

    def predict(self, x):
        cfg, o = self.cfg, self.opt
        xt = self.targets(x)                                     # channel-independent: targets only
        B, L, Ct = xt.shape
        z = self.norm(xt) if self.norm is not None else xt
        z = self.pad(z.permute(0, 2, 1))                         # [B, Ct, L + stride]
        z = z.unfold(-1, o.patch_len, o.stride)                  # [B, Ct, n, patch_len]
        z = self.drop(self.W_P(z).reshape(B * Ct, self.n_patches, o.d_model) + self.W_pos)
        for layer in self.layers:
            z = layer(z)
        state = to_state(self.flatten_head(z), B, Ct, cfg.horizon, cfg.dim)
        q = self.head(state)
        return self.norm.denorm_quantiles(q) if self.norm is not None else q

    def official_loss(self, x, y):
        return pinball(self.predict(x), y, self.taus)


ITRANSFORMER_DEFAULTS = dict(d_model=256, n_heads=8, e_layers=2, d_ff=256, dropout=0.1, use_norm=1)


class ITransformerQH(Adapter):
    name = 'itransformer_qh'
    source = 'https://github.com/thuml/iTransformer'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = self.opt = Options.build(ITRANSFORMER_DEFAULTS, overrides)
        if o.d_model % o.n_heads:
            raise ValueError('d_model must be divisible by n_heads')
        self.norm = WindowNorm() if o.use_norm else None
        self.embed = nn.Sequential(nn.Linear(cfg.context, o.d_model), nn.Dropout(o.dropout))
        layer = nn.TransformerEncoderLayer(o.d_model, o.n_heads, o.d_ff, o.dropout, activation='gelu',
                                           batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, o.e_layers, norm=nn.LayerNorm(o.d_model),
                                             enable_nested_tensor=False)
        self.projector = nn.Linear(o.d_model, cfg.horizon * cfg.dim)
        self.head = QuantileHead(cfg, cfg.dim)

    def predict(self, x):
        cfg = self.cfg
        B = x.shape[0]
        z = self.norm(x) if self.norm is not None else x         # all channels are tokens
        z = self.encoder(self.embed(z.permute(0, 2, 1)))          # [B, C, d_model]
        z = z.index_select(1, self.target_ids)
        state = to_state(self.projector(z), B, self.n_targets, cfg.horizon, cfg.dim)
        q = self.head(state)
        return self.norm.denorm_quantiles(q, self.target_ids) if self.norm is not None else q

    def official_loss(self, x, y):
        return pinball(self.predict(x), y, self.taus)


DLINEAR_DEFAULTS = dict(kernel_size=25)


class DLinearQH(Adapter):
    name = 'dlinear_qh'
    source = 'https://github.com/cure-lab/LTSF-Linear'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = self.opt = Options.build(DLINEAR_DEFAULTS, overrides)
        if o.kernel_size < 1 or o.kernel_size % 2 == 0:
            raise ValueError('kernel_size must be a positive odd number')
        self.avg = nn.AvgPool1d(o.kernel_size, stride=1)
        self.seasonal = nn.Linear(cfg.context, cfg.horizon * cfg.dim)
        self.trend = nn.Linear(cfg.context, cfg.horizon * cfg.dim)
        self.head = QuantileHead(cfg, cfg.dim)

    def decompose(self, x):
        """series_decomp of LTSF-Linear: x [B, L, C] -> (seasonal, trend)."""
        k = (self.opt.kernel_size - 1) // 2
        padded = torch.cat((x[:, :1].repeat(1, k, 1), x, x[:, -1:].repeat(1, k, 1)), 1)
        trend = self.avg(padded.permute(0, 2, 1)).permute(0, 2, 1)
        return x - trend, trend

    def predict(self, x):
        cfg = self.cfg
        xt = self.targets(x)                                     # shared linear maps: targets only
        B = xt.shape[0]
        seasonal, trend = self.decompose(xt)
        out = self.seasonal(seasonal.permute(0, 2, 1)) + self.trend(trend.permute(0, 2, 1))   # [B, Ct, H * d]
        return self.head(to_state(out, B, self.n_targets, cfg.horizon, cfg.dim))

    def official_loss(self, x, y):
        return pinball(self.predict(x), y, self.taus)
