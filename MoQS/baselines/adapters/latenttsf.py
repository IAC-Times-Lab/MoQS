"""LatentTSF (ICML 2026) with the shared 17-quantile head (+QH).

Official code: https://github.com/Muyiiiii/LatentTSF  (baselines/official/LatentTSF)
Stage 1 (run_ae.sh): the point-wise MLP autoencoder of my_AE.AutoEncoder is
pretrained on the training windows with the L1 reconstruction loss and frozen.
Stage 2 (my_train.py, latent mode): a Time-Series-Library backbone (DLinear by
default, as in run_train.sh) maps the LayerNorm-ed history latents to future
latents, trained with alpha*MSE + beta*(1 - cos) against the encoded future
(alpha = 10, beta = 15).  +QH replaces the frozen decoder D(z) by the shared
quantile head on a linear map of each predicted latent, adding the pinball
loss.  The autoencoder and the latent losses need the future of every column it
encodes, so the method is run on the target columns (all columns on the
multivariate benchmarks).
"""
import torch
import torch.nn.functional as F
from torch import nn

from baselines.common import Adapter, Options, QuantileHead, enter_official_repo, pinball, stub_module

DEFAULTS = dict(backbone='DLinear', d_model=32, d_ff=64, moving_avg=25, individual=False, label_len=0,
                mse_weight=10.0, cosine_weight=15.0, use_latent_norm=True,
                ae_epochs=20, ae_lr=5e-4, ae_patience=3)


class LatentTSFQH(Adapter):
    name = 'latenttsf_qh'
    source = 'https://github.com/Muyiiiii/LatentTSF'
    frozen_prefixes = ('ae.',)  # the pretrained autoencoder stays frozen in stage 2

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        stubs = {'wandb': stub_module('wandb'),
                 'my_utils': stub_module('my_utils', args_train=None, set_seed=None, acquire_device=None, get_data=None)}
        enter_official_repo('LatentTSF', stubs=stubs)
        from my_AE import AutoEncoder
        import importlib
        backbone = importlib.import_module(f'models.{o.backbone}')
        self.ae = AutoEncoder(Options(seq_len=cfg.context, enc_in=self.n_targets, d_model=o.d_model, d_ff=o.d_ff))
        args = Options(task_name='long_term_forecast', seq_len=cfg.context, label_len=o.label_len,
                       pred_len=cfg.horizon, enc_in=o.d_model, dec_in=o.d_model, c_out=o.d_model,
                       d_model=o.d_model, d_ff=o.d_ff, moving_avg=o.moving_avg, individual=o.individual,
                       dropout=cfg.dropout, embed='timeF', freq='h', factor=3, n_heads=cfg.heads,
                       e_layers=2, d_layers=1, activation='gelu', output_attention=False,
                       patch_len=16, stride=8, top_k=5, num_kernels=6, distil=True)
        self.net = backbone.Model(args)
        self.latent_norm = nn.LayerNorm(o.d_model, elementwise_affine=False) if o.use_latent_norm else nn.Identity()
        self.to_state = nn.Linear(o.d_model, self.n_targets * cfg.dim)
        self.head = QuantileHead(cfg, cfg.dim)
        self.ae_ready = False

    # ---- stage 1: autoencoder pretraining, called once by run.py before training ----
    def pretrain(self, train_loader, val_loader, device, log=print):
        o = self.opt
        optim = torch.optim.Adam(self.ae.parameters(), lr=o.ae_lr)
        best, stale, best_state = float('inf'), 0, None
        for epoch in range(o.ae_epochs):
            self.ae.train()
            for x, _, _ in train_loader:
                x = self.targets(x.to(device))
                loss = F.l1_loss(self.ae(x), x)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            self.ae.eval()
            with torch.no_grad():
                total, n = 0.0, 0
                for x, _, _ in val_loader:
                    x = self.targets(x.to(device))
                    total += float(F.l1_loss(self.ae(x), x)) * len(x)
                    n += len(x)
            val = total / max(n, 1)
            log({'stage': 'latenttsf_autoencoder', 'epoch': epoch + 1, 'val_l1': val})
            if val < best:
                best, stale = val, 0
                best_state = {k: v.detach().clone() for k, v in self.ae.state_dict().items()}
            else:
                stale += 1
                if stale >= o.ae_patience:
                    break
        self.ae.load_state_dict(best_state)
        for p in self.ae.parameters():
            p.requires_grad = False
        self.ae.eval()
        self.ae_ready = True

    def _latent_forecast(self, x):
        z_x = self.latent_norm(self.ae.encode(self.targets(x)))
        dec = torch.zeros(x.shape[0], self.cfg.horizon, self.opt.d_model, device=x.device)
        return self.net(z_x, None, dec, None)[:, -self.cfg.horizon:, :]

    def _quantiles(self, z):
        B = z.shape[0]
        state = self.to_state(z).reshape(B, self.cfg.horizon, self.n_targets, self.cfg.dim)
        return self.head(state)

    def predict(self, x):
        return self._quantiles(self._latent_forecast(x))

    def official_loss(self, x, y):
        if not self.ae_ready:
            raise RuntimeError('LatentTSF autoencoder has not been pretrained; run.py calls pretrain() first')
        self.ae.eval()
        z_pred = self._latent_forecast(x)
        q = self._quantiles(z_pred)
        with torch.no_grad():
            z_y = self.ae.encode(y)
        mse = F.mse_loss(z_pred, z_y)
        # my_train.cosine_similarity_loss: cosine per time step, averaged
        cos = 1 - F.cosine_similarity(z_pred.reshape(-1, z_pred.shape[-1]), z_y.reshape(-1, z_y.shape[-1]), dim=-1).mean()
        return self.opt.mse_weight * mse + self.opt.cosine_weight * cos + pinball(q, y, self.taus)
