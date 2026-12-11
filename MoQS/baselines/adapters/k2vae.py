"""K²VAE (ICML 2025): Koopman-Kalman enhanced VAE.

Official code: https://github.com/decisionintelligence/K2VAE  (baselines/official/K2VAE, ProbTS)
The network probts/model/nn/prob/k2VAE/k2vae.py is used unchanged; the loss is
k2VAEModel.loss from probts/model/forecaster/prob_forecaster/k2vae.py, copied
line for line because the ProbTS Forecaster wrapper needs its data pipeline.
Quantiles are the empirical quantiles of `num_samples` samples from
k2VAE.sample.  Defaults follow config/ltsf/etth2/k2vae.yaml.  K²VAE models the
joint distribution of the columns it reconstructs, so it is run on the target
columns (all columns on the multivariate benchmarks).
"""
import torch
import torch.nn.functional as F

from baselines.common import Adapter, Options, empirical_quantiles, enter_official_repo, namespace_package

DEFAULTS = dict(d_model=128, d_ff=256, e_layers=1, dropout=0.2, activation='relu', n_heads=8, factor=3,
                patch_len=24, multistep=True, dynamic_dim=128, hidden_layers=3, hidden_dim=256,
                weight_beta=0.01, sample_schedule=20, init_kalman='identity', init_koopman='dynamic',
                output_attention=False, num_samples=100, post_loss_threshold=1e2)


class K2VAE(Adapter):
    name = 'k2vae'
    source = 'https://github.com/decisionintelligence/K2VAE'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        root = enter_official_repo('K2VAE')
        # Import the network without executing probts/__init__.py (Lightning, GluonTS, ...).
        for pkg in ('probts', 'probts.model', 'probts.model.nn', 'probts.model.nn.prob', 'probts.model.nn.prob.k2VAE'):
            namespace_package(pkg, root.joinpath(*pkg.split('.')))
        from probts.model.nn.prob.k2VAE.k2vae import k2VAE
        args = Options(n_vars=self.n_targets, seq_len=cfg.context, pred_len=cfg.horizon, **vars(o))
        self.net = k2VAE(args)

    @staticmethod
    def _kld(dist):
        # k2VAEModel.kld_loss
        mu, cov = dist.loc, dist.covariance_matrix
        log_det = torch.linalg.slogdet(cov)[1]
        trace = torch.einsum('btii->bt', cov)
        kld = 0.5 * (trace + (mu ** 2).sum(-1) - mu.size(-1) - log_det)
        return kld.mean(-1).mean()

    def official_loss(self, x, y):
        xt = self.targets(x)
        rec, prior, post = self.net(xt)
        # k2VAEModel.loss
        rec_loss = F.mse_loss(rec, xt) + F.mse_loss(post.loc, y)
        post_loss = -post.log_prob(y).mean()
        weight_alpha = 1 if post_loss < self.opt.post_loss_threshold else 0
        return rec_loss + weight_alpha * post_loss + self.opt.weight_beta * self._kld(prior)

    def predict(self, x):
        samples = self.net.sample(self.targets(x), self.opt.num_samples)  # [S, B, H, Ct]
        return empirical_quantiles(samples, self.taus, dim=0)
