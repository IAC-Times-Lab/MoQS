import unittest
import torch
from moqs.model import Config, Model
from run import Windows
import numpy as np
class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12); self.c=Config(channels=2,context=12,horizon=5,patch=3,stride=2,dim=8,experts=3,active=2,group_size=2,quantiles=(.05,.5,.95));self.m=Model(self.c)
    def test_shape_order_inference_and_gradients(self):
        x=torch.randn(3,12,2);y=torch.randn(3,5,2);o=self.m(x)
        self.assertEqual(tuple(o['quantiles'].shape),(3,5,2,3))
        self.assertTrue(torch.all(o['quantiles'][...,1:]>=o['quantiles'][...,:-1]))
        pin=self.m.losses(x,y,o)['pinball'];pin.backward()
        self.assertGreater(self.m.gate[-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(self.m.head.out[-1].weight.grad.abs().sum().item(),0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for e in self.m.experts for p in e.parameters()))
    def test_no_future_input(self):
        x=torch.randn(2,12,2); self.m.eval()
        with torch.no_grad(): a=self.m(x)['quantiles']; _=self.m.future_target(x,torch.randn(2,5,2)); b=self.m(x)['quantiles']
        torch.testing.assert_close(a,b)
    def test_causal_target(self):
        self.m.eval()
        x=torch.randn(2,12,2);y=torch.randn(2,5,2);z=self.m.future_target(x,y); y[:,3:]+=100; z2=self.m.future_target(x,y)
        torch.testing.assert_close(z[:,:3],z2[:,:3])
    def test_split_targets(self):
        ds=Windows(np.zeros((100,2),dtype=np.float32),60,80,12,5)
        self.assertTrue(all(60<=t and t+5<=80 for t in ds.origins))
if __name__=='__main__': unittest.main()
