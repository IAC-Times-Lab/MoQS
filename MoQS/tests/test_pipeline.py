"""Experiment scripts and the metric fields of run.py (torch only for the last test)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ScriptsTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp()
        for rel in ('ETT-small/ETTh1.csv', 'illness/national_illness.csv', 'weather/weather.csv'):
            p = Path(self.td) / 'data' / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('date,a\n')

    def bash(self, code, **env):
        e = os.environ.copy()
        e.update({'DATA_ROOT': str(Path(self.td) / 'data'), **env})
        return subprocess.run(['bash', '-c', code], capture_output=True, text=True, cwd=ROOT, env=e)

    def test_job_commands(self):
        r = self.bash('source scripts/lib.sh; DRY_RUN=1 run_job ETTh1 96 dec_task 42 /tmp/x; '
                      'DRY_RUN=1 run_job illness 24 dec_task_nofss 7 /tmp/x; DRY_RUN=1 run_job weather 96 base_k2vae 1 /tmp/x')
        self.assertEqual(r.returncode, 0, r.stderr)
        ours, nofss, base = r.stdout.strip().splitlines()
        for flag in ('--split ett-hour', '--context 96', '--horizon 96', '--moe-site decoder', '--routing task', '--experts 16',
                     '--active 4', '--batch-size 4', '--lr 0.001', '--local-norm', '--eval-every 250', '--selection-scale normalized',
                     '--target-chunk 7', '--dist-weight 0', '--no-pattern-vae', '--seed 42'):
            self.assertIn(flag, ours)
        self.assertIn('--context 36', nofss)
        self.assertIn('--state-weight 0 --cosine-weight 0 --recon-weight 0 --var-weight 0 --cov-weight 0', nofss)
        self.assertIn('--model k2vae', base)
        self.assertIn('--batch-size 32', base)
        self.assertNotIn('--local-norm', base)
        self.assertNotIn('--moe-site', base)

    def test_benchmark_plan(self):
        out = Path(self.td) / 'bench'
        r = self.bash(f'bash scripts/run_benchmark.sh {out}', DRY_RUN='1', GPUS='0 1', JOBS_PER_GPU='3',
                      DATASETS='ETTh1 illness', VARIANTS='dec_task base_k2vae', SEEDS='1 2')
        self.assertEqual(r.returncode, 0, r.stderr)
        jobs = (out / 'plan' / 'jobs.txt').read_text().splitlines()
        self.assertEqual(len(jobs), 2 * 4 * 2 * 2)                 # 2 datasets x 4 horizons x 2 variants x 2 seeds
        slots = sorted((out / 'plan').glob('slot_*.txt'))
        self.assertEqual(len(slots), 6)
        self.assertEqual(sorted(l for s in slots for l in s.read_text().splitlines()), sorted(jobs))

    def test_unknown_variant_fails_early(self):
        r = self.bash(f'bash scripts/run_dataset.sh ETTh1 {self.td}/r', VARIANTS='dec_tsk')
        self.assertNotEqual(r.returncode, 0)


class MetricFieldsTest(unittest.TestCase):
    def test_nmae_and_crps_fields(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        from moqs.utils.gpu_metrics import StreamingMetrics
        torch.manual_seed(0)
        taus = torch.tensor([.1, .3, .5, .7, .9])
        qn = torch.randn(20, 6, 3, 5).sort(-1).values
        yn = torch.randn(20, 6, 3)
        mean, std = torch.tensor([3., 4., 5.]), torch.ones(3)
        sm = StreamingMetrics(taus, mean, std)
        sm.update(qn, yn)
        out = sm.finalize()
        q, y = qn + mean[:, None], yn + mean
        self.assertAlmostEqual(out['nmae'], ((q[..., 2] - y).abs().sum() / y.abs().sum()).item(), places=5)
        self.assertAlmostEqual(out['crps_quantile'], float(np.mean(out['q_risk_each'])), places=6)
        self.assertAlmostEqual(out['mae_normalized'], (qn[..., 2] - yn).abs().mean().item(), places=5)


if __name__ == '__main__':
    unittest.main()
