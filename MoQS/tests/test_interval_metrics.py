import unittest
import torch
from run import interval_metrics
class IntervalMetricsTest(unittest.TestCase):
    def test_three_intervals(self):
        taus=torch.tensor([.05,.1,.25,.5,.75,.9,.95])
        q=torch.tensor([[[[0.,1.,2.,3.,4.,5.,6.]]],[[[0.,1.,2.,3.,4.,5.,6.]]]])
        y=torch.tensor([[[3.]],[[7.]]])
        r=interval_metrics(y,q,taus)
        self.assertEqual(r['90']['picp'],.5)
        self.assertEqual(r['90']['mpiw'],6.)
        self.assertAlmostEqual(r['90']['interval_score'],16.)
        self.assertEqual(r['80']['mpiw'],4.)
        self.assertEqual(r['50']['mpiw'],2.)
        self.assertAlmostEqual(r['90']['coverage_error'],.4)
    def test_missing_quantiles(self):
        result=interval_metrics(torch.zeros(1,1,1),torch.zeros(1,1,1,3),torch.tensor([.05,.5,.95]))
        self.assertTrue(result['90']['available']);self.assertFalse(result['80']['available']);self.assertFalse(result['50']['available'])
if __name__=='__main__': unittest.main()
