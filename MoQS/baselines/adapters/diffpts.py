"""DiffPTS (NeurIPS 2026): diffusion with a learned non-stationary prior.

Official code: https://github.com/wwy155/DiffPTS  (baselines/official/DiffPTS)
The three official networks of src/experiments/DiffPTS.py are built with the
official arguments: the denoiser src.models.DiffPTS.DiffPTS, the condition
model f(x) (PatchTSTEnc wrapped as in _init_model, cond_backbone='patchtst')
and the variance model g(x) = src.layer.g_backbone.SigmaEstimation.
Training follows _process_train_batch line by line:
    t antithetic,  NLL = 0.5 * (log g + (f - y)^2 / g),
    y_t = q_sample(y, f, ...; noise ~ N(0, cal_forward_noise(g, t))),
    loss = || e - eps_theta(y_t, f, g, t) ||^2 + NLL,
and sampling follows _process_val_batch (p_sample_loop from y_T ~ N(f, g)),
with the 100 samples of configs/nsdiff.yml drawn in chunks.  The 17 quantiles
are the empirical quantiles of the samples.  The diffusion runs on the target
columns, so the condition models see the target columns of the history.
The official code needs time marks only for the input embedding of the
denoiser, whose output the denoiser does not use; zero marks are passed.
"""
import torch

from baselines.common import Adapter, Options, empirical_quantiles, enter_official_repo

DEFAULTS = dict(num_samples=100, sample_chunk=20, beta_start=1e-4, beta_end=1e-2, d_model=512,
                n_heads=8, e_layers=2, d_layers=1, d_ff=1024, diffusion_steps=20, moving_avg=25,
                factor=3, distil=True, dropout=0.05, activation='gelu', k_z=1e-2, k_cond=1, d_z=8,
                CART_input_x_embed_dim=32, p_hidden_layers=2, sigma_hidden=512, patch_len=16, stride=8)

SCHEDULE_FREQ = 'h'
MARK_DIM = 4  # torch_timeseries freq_map['h']


class _PatchTSTCondition(torch.nn.Module):
    """The _PatchTSTAdapter defined inside DiffPTSForecast._init_model."""

    def __init__(self, inner, pred_len, num_features):
        super().__init__()
        self.inner = inner
        self.pred_len = pred_len
        self.num_features = num_features

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *args, **kwargs):
        b = x_enc.size(0)
        out = self.inner(x_enc.transpose(1, 2).contiguous())
        pred = out.reshape(b, self.num_features, self.pred_len).permute(0, 2, 1).contiguous()
        return pred, pred


class DiffPTS(Adapter):
    name = 'diffpts'
    source = 'https://github.com/wwy155/DiffPTS'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        root = enter_official_repo('DiffPTS')
        from src.models.DiffPTS import DiffPTS as Denoiser
        from src.nn.PatchTSTBackbone import PatchTSTEnc
        import src.layer.g_backbone as G
        from src.layer import diffpts_utils
        self.utils = diffpts_utils
        N, L, H = self.n_targets, cfg.context, cfg.horizon
        args = Options(seq_len=L, device='cpu', pred_len=H, label_len=L // 2, features='M',
                       beta_start=o.beta_start, beta_end=o.beta_end, enc_in=N, dec_in=N, c_out=N,
                       d_model=o.d_model, n_heads=o.n_heads, e_layers=o.e_layers, d_layers=o.d_layers,
                       d_ff=o.d_ff, moving_avg=o.moving_avg, timesteps=o.diffusion_steps, factor=o.factor,
                       distil=o.distil, beta_schedule='linear', embed='timeF', dropout=o.dropout,
                       activation=o.activation, output_attention=False, do_predict=True, k_z=o.k_z,
                       k_cond=o.k_cond, p_hidden_dims=[64, 64], freq=SCHEDULE_FREQ,
                       CART_input_x_embed_dim=o.CART_input_x_embed_dim, p_hidden_layers=o.p_hidden_layers,
                       d_z=o.d_z, diffusion_config_dir=str(root / 'configs' / 'nsdiff.yml'), t_in=MARK_DIM)
        # The schedule tensors are plain attributes created on args.device; _apply moves them with the module.
        self.diff = Denoiser(args, torch.device('cpu'))
        enc = PatchTSTEnc(seq_len=L, pred_len=H, enc_in=N, patch_len=o.patch_len, stride=o.stride,
                          n_heads=o.n_heads, d_ff=o.d_ff, activation=o.activation, e_layers=o.e_layers,
                          d_model=o.d_model, dropout=o.dropout)
        self.cond = _PatchTSTCondition(enc, H, N)
        self.sigma = G.SigmaEstimation(L, H, N, o.sigma_hidden)

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        for key, value in list(vars(self.diff).items()):
            if torch.is_tensor(value):
                setattr(self.diff, key, fn(value))
        return self

    def _marks(self, x):
        return x.new_zeros(x.shape[0], x.shape[1], MARK_DIM)

    def _conditions(self, xt):
        fx, _ = self.cond(xt, self._marks(xt), None, None)
        gx = self.sigma(xt)
        return fx, gx

    def official_loss(self, x, y):
        m, u = self.diff, self.utils
        xt = self.targets(x)
        n = xt.size(0)
        t = torch.randint(low=0, high=m.num_timesteps, size=(n // 2 + 1,), device=x.device)
        t = torch.cat([t, m.num_timesteps - 1 - t], dim=0)[:n]
        fx, gx = self._conditions(xt)
        nll_loss = (0.5 * (torch.log(gx) + (fx - y).square() / gx)).mean()
        e = torch.randn_like(y)
        noise = e * torch.sqrt(u.cal_forward_noise(m.betas_bar, gx, t))
        y_t = u.q_sample(y, fx, m.alphas_bar_sqrt, m.one_minus_alphas_bar_sqrt, t, noise=noise)
        output, _ = m(xt, self._marks(xt), y_t, fx, gx, t)
        return (e - output).square().mean() + nll_loss

    @torch.no_grad()
    def predict(self, x):
        m, u, o = self.diff, self.utils, self.opt
        xt = self.targets(x)
        B = xt.shape[0]
        fx, gx = self._conditions(xt)
        samples, drawn = [], 0
        while drawn < o.num_samples:
            r = min(o.sample_chunk, o.num_samples - drawn)
            tile = lambda z: z.repeat_interleave(r, dim=0)
            f_t, g_t, x_t = tile(fx), tile(gx), tile(xt)
            seq = u.p_sample_loop(m, x_t, self._marks(x_t), f_t, g_t, f_t, m.num_timesteps,
                                  m.alphas, m.one_minus_alphas_bar_sqrt, m.alphas_cumprod, m.alphas_cumprod_sum,
                                  m.alphas_cumprod_prev, m.alphas_cumprod_sum_prev, m.betas_tilde, m.betas_bar,
                                  m.betas_tilde_m_1, m.betas_bar_m_1)
            samples.append(seq[m.num_timesteps].reshape(B, r, self.cfg.horizon, -1))
            drawn += r
        return empirical_quantiles(torch.cat(samples, dim=1), self.taus, dim=1)  # [B, H, Ct, J]
