import unittest

import torch
from torch.nn import functional as F

from moqs.losses import diversity_penalty, oracle_route_targets, pinball_loss, relaxed_wta_loss, variance_covariance
from moqs.model import Config, Model


def reference_losses(m, x, y, out, w):
    """Objective written out term by term, as stated in the paper."""
    loc = x.mean(dim=1, keepdim=True).detach()
    scale = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).clamp_min(m.cfg.local_scale_floor).detach()
    xn = (x - loc) / scale
    yn = (y - loc.index_select(2, m.target_ids)) / scale.index_select(2, m.target_ids)
    tau = m.taus.to(y)
    target = m.future_target(xn, yn)
    diff = y.unsqueeze(-1) - out['quantiles']
    pinball = torch.maximum(tau * diff, (tau - 1) * diff).mean()
    state = F.smooth_l1_loss(out['future'], target.detach())
    cosine = (1 - F.cosine_similarity(out['future'], target.detach(), dim=-1)).mean()
    recon = F.l1_loss(m.reconstruct(target).squeeze(-1), yn)

    def reg(a):
        a = a.reshape(-1, m.cfg.dim)
        v = F.relu(1 - torch.sqrt(a.var(0, unbiased=False) + 1e-4)).mean()
        c = a - a.mean(0)
        cov = c.T @ c / max(1, a.size(0) - 1)
        return v, (cov.square().sum() - cov.diagonal().square().sum()) / m.cfg.dim

    vr, cr = reg(target)
    vp, cp = reg(out['future'])
    zero = y.new_zeros(())
    return (pinball + w['state'] * state + w['cosine'] * cosine + w['recon'] * recon
            + w['var'] * (vr + vp) / 2 + w['cov'] * (cr + cp) / 2 + w['balance'] * out['balance']
            + w['pattern'] * out.get('pattern_recon', zero) + w['kl'] * out.get('pattern_kl', zero))


class TestLosses(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.cfg = Config(channels=2, context=12, horizon=5, patch=3, stride=2, dim=8, experts=4, active=2,
                          group_size=2, quantiles=(.05, .25, .5, .75, .95), local_norm=True)
        self.m = Model(self.cfg).eval()
        self.x = torch.randn(3, 12, 2)
        self.y = torch.randn(3, 5, 2)

    def test_objective_matches_reference(self):
        w = dict(state=.1, cosine=.05, recon=.1, var=.01, cov=.01, balance=.01, pattern=.01, kl=.001)
        with torch.no_grad():
            out = self.m(self.x)
            got = self.m.losses(self.x, self.y, out, state_weight=w['state'], cosine_weight=w['cosine'],
                                recon_weight=w['recon'], var_weight=w['var'], cov_weight=w['cov'],
                                balance_weight=w['balance'], pattern_weight=w['pattern'], kl_weight=w['kl'],
                                dist_weight=0., diffusion_weight=0.)['total']
            ref = reference_losses(self.m, self.x, self.y, out, w)
        torch.testing.assert_close(got, ref)

    def test_pinball(self):
        q = torch.randn(4, 3, 2, 5).sort(-1).values
        tau = torch.tensor([.05, .25, .5, .75, .95])
        y = torch.randn(4, 3, 2)
        d = y.unsqueeze(-1) - q
        torch.testing.assert_close(pinball_loss(y, q, tau), torch.where(d >= 0, tau * d, (tau - 1) * d).mean())

    def test_variance_covariance(self):
        z = torch.randn(64, 8) * 3
        v, c = variance_covariance(z, 8)
        self.assertEqual(v.item(), 0.)
        self.assertGreaterEqual(c.item(), 0.)
        v0, _ = variance_covariance(torch.zeros(64, 8), 8)
        self.assertAlmostEqual(v0.item(), 0.99, places=6)

    def test_expert_objectives(self):
        tau = torch.tensor([.1, .5, .9])
        y = torch.randn(6)
        expert_q = torch.randn(6, 4, 3).sort(-1).values
        loss, winner = relaxed_wta_loss(expert_q, y, tau, epsilon=0.)
        d = y[:, None, None] - expert_q
        per = torch.maximum(tau * d, (tau - 1) * d).mean(-1)
        torch.testing.assert_close(loss, per.min(-1).values.mean())
        torch.testing.assert_close(winner, per.argmin(-1))
        p, _ = oracle_route_targets(expert_q, y, tau)
        torch.testing.assert_close(p.sum(-1), torch.ones(6))
        same = torch.zeros(5, 4, 3) + torch.linspace(-1, 1, 3)
        self.assertAlmostEqual(diversity_penalty(same).item(), 1., places=6)


if __name__ == '__main__':
    unittest.main()
