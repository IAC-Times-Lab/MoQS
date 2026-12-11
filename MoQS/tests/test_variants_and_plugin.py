"""Variant parsing of the plug-in and encoder ablation experiments, and (with torch) the three heads on every plug-in backbone."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))


def bash(code, **env):
    e = os.environ.copy()
    e.update(env)
    return subprocess.run(['bash', '-c', code], capture_output=True, text=True, cwd=ROOT, env=e)


class PluginScriptsTest(unittest.TestCase):
    def test_group_and_variant_args(self):
        r = bash('source scripts/lib.sh; source scripts/groups.sh; group_variants plugin')
        self.assertEqual(r.returncode, 0, r.stderr)
        variants = r.stdout.split()
        self.assertEqual(len(variants), 18)   # six backbones x three heads
        self.assertIn('plug_patchtst_qe1', variants)
        r = bash('source scripts/lib.sh; for v in plug_patchtst_qh plug_tfps_qe plug_dynamic_tmoe_qe1; do variant_args $v; done')
        self.assertEqual(r.returncode, 0, r.stderr)
        qh, qe, qe1 = r.stdout.strip().splitlines()
        self.assertIn('--model patchtst_qh --plugin-head qh', qh)
        self.assertIn('--model tfps_qh --plugin-head qe --experts 16 --active 4 --routing task', qe)
        self.assertIn('--model dynamic_tmoe_qh --plugin-head qe --experts 1 --active 1 --expert-expansion 32', qe1)
        self.assertIn('--lr 0.0005 --batch-size 128 --epochs 100', qe)          # TFPS recipe for every head
        r = bash('source scripts/lib.sh; variant_args plug_patchtst_qx')
        self.assertNotEqual(r.returncode, 0)

    def test_encoder_ablation_args(self):
        r = bash('source scripts/lib.sh; source scripts/groups.sh; group_variants encoder')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(r.stdout.split()), 6)
        r = bash('source scripts/lib.sh; for v in dec_task_nodf dec_task_nopm dec_task_nodist dec_task_noms dec_task_chfull shared_nodist dec_task; do variant_args $v; done')
        self.assertEqual(r.returncode, 0, r.stderr)
        nodf, nopm, nodist, noms, chfull, shared, full = r.stdout.strip().splitlines()
        self.assertIn('--no-distribution-features', nodf)
        self.assertNotIn('--no-pattern-mixture', nodf)
        self.assertIn('--no-pattern-mixture', nopm)
        self.assertNotIn('--no-distribution-features', nopm)
        self.assertTrue('--no-distribution-features' in nodist and '--no-pattern-mixture' in nodist)
        self.assertIn('--no-multi-scale', noms)
        self.assertIn('--channel-mode full', chfull)
        self.assertTrue('--moe-site none' in shared and '--no-pattern-mixture' in shared)
        for flag in ('--no-distribution-features', '--no-pattern-mixture', '--no-multi-scale', '--channel-mode full'):
            self.assertNotIn(flag, full)


class PluginHeadsTest(unittest.TestCase):
    def test_backbones_with_three_heads(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        from moqs.model import Config
        from baselines.registry import build_baseline
        from baselines.common import QuantileHead
        torch.manual_seed(0)
        heads = {'qh': dict(plugin_head='qh'), 'qe': dict(plugin_head='qe', experts=16, active=4),
                 'qe1': dict(plugin_head='qe', experts=1, active=1, expert_expansion=32)}
        expert_params = {}
        for name in ('patchtst_qh', 'itransformer_qh', 'dlinear_qh'):
            for head, kw in heads.items():
                cfg = Config(channels=5, context=48, horizon=24, dim=32, heads=4, target_indices=(0, 2, 4), group_size=8,
                             quantiles='main17', **kw)
                model = build_baseline(name, cfg)
                x, y = torch.randn(6, 48, 5), torch.randn(6, 24, 3)
                model.train()
                out = model(x)
                ls = model.losses(x, y, out, balance_weight=.01)
                ls['total'].backward()
                self.assertTrue(torch.isfinite(ls['total']))
                self.assertEqual('balance' in ls, head != 'qh', (name, head))
                if head == 'qe':
                    self.assertGreater(ls['balance'].item(), 0)
                model.eval()
                with torch.no_grad():
                    q = model(x)['quantiles']
                self.assertEqual(tuple(q.shape), (6, 24, 3, 17))
                self.assertTrue(bool((q[..., 1:] >= q[..., :-1] - 1e-5).all()), (name, head))
                h = [m for m in model.modules() if isinstance(m, QuantileHead)][0]
                if head != 'qh':
                    expert_params[head] = sum(p.numel() for p in h.decoder.experts.parameters())
        # the single expert is parameter-matched to the 16 experts within 5 %
        self.assertLess(abs(expert_params['qe1'] - expert_params['qe']) / expert_params['qe'], .05)


if __name__ == '__main__':
    unittest.main()
