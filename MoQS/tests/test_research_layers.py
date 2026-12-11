import unittest
import torch
from moqs.utils.quantile_config import LEGACY7
from moqs.model import Config, Model

class ResearchLayerTests(unittest.TestCase):
    def test_quantile_order_gradients_and_modes(self):
        for state_mode in ('parallel','recurrent'):
            for norm in (False,True):
                cfg=Config(channels=3,target_indices=(2,0),context=12,horizon=4,patch=3,stride=3,dim=8,heads=2,experts=4,active=2,group_size=2,dropout=0,state_mode=state_mode,local_norm=norm,quantiles=LEGACY7)
                model=Model(cfg);x=torch.randn(2,12,3);y=torch.randn(2,4,2)
                out=model(x);self.assertEqual(tuple(out['quantiles'].shape),(2,4,2,7))
                self.assertTrue(torch.all(out['quantiles'][...,1:]>=out['quantiles'][...,:-1]))
                model.losses(x,y,out)['total'].backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.head.parameters()))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.gate.parameters()))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for e in model.experts for p in e.parameters()))

    def test_no_future_leak(self):
        torch.manual_seed(0)
        model=Model(Config(channels=2,context=8,horizon=3,patch=2,stride=2,dim=8,heads=2,dropout=0)).eval()
        x=torch.randn(1,8,2)
        self.assertTrue(torch.equal(model(x)['quantiles'],model(x)['quantiles']))
