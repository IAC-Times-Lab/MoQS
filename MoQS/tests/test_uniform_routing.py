import unittest

import torch

from moqs.model import Config, Model


class TestUniformRouting(unittest.TestCase):
    """Ablation 'uniform average of experts (no gate)': every expert gets weight 1/K."""

    def setUp(self):
        torch.manual_seed(0)
        self.K = 6
        self.cfg = Config(channels=3, context=16, horizon=5, patch=4, stride=2, dim=16, experts=self.K, active=2,
                          group_size=2, quantiles=(.05, .25, .5, .75, .95), moe_site="decoder", routing="uniform")
        self.m = Model(self.cfg)

    def test_head_is_equal_weight_quantile_average(self):
        head = self.m.head.eval()
        s, q = torch.randn(4, 16), torch.randn(4, 16)
        with torch.no_grad():
            Q, info = head(s, q)
            expert_q = head.expert_quantiles(s, info["center"])
        torch.testing.assert_close(info["weights"], torch.full_like(info["weights"], 1 / self.K))
        torch.testing.assert_close(Q, expert_q.mean(-2))

    def test_forward_and_loss(self):
        x, y = torch.randn(2, 16, 3), torch.randn(2, 5, 3)
        out = self.m.train()(x)
        self.assertTrue(bool((out["quantiles"].diff(dim=-1) >= 0).all()))
        loss = self.m.losses(x, y, out)["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.m.parameters()))

    def test_requires_decoder_experts(self):
        with self.assertRaises(ValueError):
            Config(channels=3, context=16, horizon=5, patch=4, stride=2, dim=16, experts=4, active=2,
                   moe_site="none", routing="uniform")


if __name__ == "__main__":
    unittest.main()
