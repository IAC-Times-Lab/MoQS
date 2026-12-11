"""MMPD (ICLR 2026): multi-mode patch diffusion loss on a decoder-only Transformer.

Official code: https://github.com/Thinklab-SJTU/MMPD  (baselines/official/MMPD)
Backbone (models/backbones/decoder_only_transformer.py), MMPD loss and sampler
(models/loss_funcs/mmpd) are used unchanged, with the per-window
normalisation and the std^2-weighted loss of exp/exp_forecast.py.  Quantiles
are the empirical quantiles of `num_samples` diffusion samples.  The method
is channel independent and is run on the target columns.  Defaults follow
scripts/ECL.sh except patch_size, which is shrunk when H < patch_size.
"""
import torch
from einops import rearrange

from baselines.common import Adapter, Options, empirical_quantiles, enter_official_repo

DEFAULTS = dict(backbone='Decoder', patch_size=24, d_model=256, d_ff=512, n_heads=4, d_layers=2, dropout=0.2,
                point_weight=0.01, weighted=True, d_diffusion=256, diffusion_layers=1, radius=3,
                max_diffusion_steps=1000, beta_schedule='linear', num_sampling_steps='20',
                num_samples=100, temperature=1.0, gmm_components=10, prior_pi_decay=0.5,
                prior_precision_shape=1e2, gmm_iterations=10)


def _stats(x):
    # exp/normalization.py get_statistics
    mean = x.mean(-1).detach()
    std = torch.sqrt(torch.var(x, dim=-1, correction=0)).detach()
    std[std < 10 * torch.finfo(std.dtype).eps] = 1.0
    return mean, std


class MMPD(Adapter):
    name = 'mmpd'
    source = 'https://github.com/Thinklab-SJTU/MMPD'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        o.patch_size = min(o.patch_size, cfg.horizon)
        self.opt = o
        enter_official_repo('MMPD')
        from models.backbone_loss_model import BackboneLossModel
        from models.backbones.decoder_only_transformer import DecoderOnlyTransformer
        from models.backbones.encoder_decoder_transformer import EncoderDecoderTransformer
        from models.loss_funcs.mmpd.mmpd_loss import MMPD_Loss
        args = Options(in_len=cfg.context, out_len=cfg.horizon, data_dim=self.n_targets, **vars(o))
        backbone = DecoderOnlyTransformer(args) if o.backbone == 'Decoder' else EncoderDecoderTransformer(args)
        self.net = BackboneLossModel(backbone, MMPD_Loss(args))

    def official_loss(self, x, y):
        bx = rearrange(self.targets(x), 'b l d -> b d l')
        by = rearrange(y, 'b l d -> b d l')
        mean, std = _stats(bx)
        nx = (bx - mean[..., None]) / std[..., None]
        ny = (by - mean[..., None]) / std[..., None]
        loss = self.net.compute_loss(nx, ny, point_weight=self.opt.point_weight)  # [B, D]
        if self.opt.weighted:
            loss = (std ** 2) * loss
        return loss.mean()

    def predict(self, x):
        o = self.opt
        bx = rearrange(self.targets(x), 'b l d -> b d l')
        mean, std = _stats(bx)
        nx = (bx - mean[..., None]) / std[..., None]
        _, _, samples = self.net.predict(nx, prob_pred=True, sample_num=o.num_samples, temperature=o.temperature,
                                         gmm=True, gmm_components=o.gmm_components, prior_pi_decay=o.prior_pi_decay,
                                         prior_precision_shape=o.prior_precision_shape, gmm_iterations=o.gmm_iterations)
        samples = samples * std[..., None, None] + mean[..., None, None]  # [B, D, S, H]
        return empirical_quantiles(samples, self.taus, dim=2).permute(0, 2, 1, 3)  # [B, H, D, J]
