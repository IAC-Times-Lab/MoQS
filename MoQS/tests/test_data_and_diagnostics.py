"""Data converters (Solar, GluonTS short-term split), gate risk diagnostics, routing alignment and the experiment scripts.

    python -m pytest -q tests
Tests that need torch are skipped when it is missing; the data converters and the analysis helpers run without it.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

try:
    import torch
except ImportError:
    torch = None


def fake_gluonts(n=4, train_len=120, extra=(24, 48, 80), H=24, seed=0):
    rng = np.random.default_rng(seed)
    full = rng.random((train_len + max(extra), n))
    start = pd.Period('2021-01-01 00:00', freq='h')
    train = [{'target': full[:train_len, i], 'start': start, 'item_id': str(i)} for i in range(n)]
    test = []
    for e in extra:
        for i in rng.permutation(n):
            test.append({'target': full[:train_len + e, i], 'start': start, 'item_id': str(i)})
    return full, train, test, H


class TestConverters(unittest.TestCase):
    def test_gluonts_build_and_write(self):
        from prepare_gluonts import build_wide, write
        full, train, test, H = fake_gluonts()
        values, start, train_end, origins = build_wide(train, test, H)
        self.assertTrue(np.allclose(values, full))
        self.assertEqual(train_end, 120)
        self.assertEqual(origins, [120, 144, 176])
        with tempfile.TemporaryDirectory() as d:
            path, meta = write('fake', values, start, 'h', train_end, origins, H, d)
            df = pd.read_csv(path)
            self.assertEqual(df.shape, (200, 5))
            self.assertEqual(json.loads(Path(str(path) + '.split.json').read_text())['test_origins'], [120, 144, 176])

    def test_gluonts_rejects_misaligned(self):
        from prepare_gluonts import build_wide
        _, train, test, H = fake_gluonts()
        test[0] = dict(test[0], target=test[0]['target'] + 1.)
        with self.assertRaises(ValueError):
            build_wide(train, test, H)

    def test_solar(self):
        from prepare_solar import convert
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'solar_AL.txt'
            np.savetxt(src, np.random.default_rng(0).random((12, 137)), delimiter=',')
            df = convert(src, Path(d) / 'solar.csv')
            self.assertEqual(df.shape, (12, 138))
            self.assertEqual(str(df['date'].iloc[1]), '2006-01-01 00:10:00')
            with self.assertRaises(ValueError):
                convert(src, Path(d) / 'x.csv', expected_columns=10)


class TestAnalysis(unittest.TestCase):
    def test_label_alignment(self):
        from moqs.utils.analysis_utils import label_alignment
        nmi, purity = label_alignment([0, 0, 1, 1, 2, 2], [4, 4, 3, 3, 5, 5])
        self.assertAlmostEqual(nmi, 1.)
        self.assertAlmostEqual(purity, 1.)
        nmi, _ = label_alignment([0] * 6, [0, 1, 2, 0, 1, 2])
        self.assertEqual(nmi, 0.)


class TestScripts(unittest.TestCase):
    def test_bash_syntax(self):
        for f in sorted((ROOT / 'scripts').glob('*.sh')):
            r = subprocess.run(['bash', '-n', str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f'{f.name}: {r.stderr}')

    def test_presets(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in ('ETT-small/ETTh1.csv', 'solar/solar.csv', 'gluonts/exchange_rate_nips.csv', 'gluonts/traffic_nips.csv'):
                (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / rel).touch()
            cmd = (f'cd {ROOT} && source scripts/lib.sh && DATA_ROOT={d} && '
                   'for n in solar ETTh1_S exchange_S traffic_S; do apply_preset $n && echo "$n $P_SPLIT $P_CONTEXT $P_HORIZONS"; done && '
                   'source scripts/groups.sh && group_variants main | wc -w && group_variants plugin')
            r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.splitlines()
            self.assertIn('solar ratio 96 96 192 336 720', lines)
            self.assertIn('ETTh1_S ett-hour 24 24', lines)
            self.assertIn('exchange_S gluonts 30 30', lines)
            self.assertIn('traffic_S gluonts 24 24', lines)
            self.assertEqual(lines[4].strip(), '15')
            self.assertIn('plug_latenttsf_qe', lines[5])


    def _fake_run(self, root, setting, crps, hit=None, net=None, seed=42, ds='ETTh1', h=96):
        d = Path(root) / ds / f'H{h}' / setting / f'seed_{seed}'
        d.mkdir(parents=True, exist_ok=True)
        test = {'q_risk_each': [crps] * 17, 'nmae': 0.3, 'mae_nearest_median': 0.6, 'quantile_calibration_error': [0.01] * 17,
                'intervals': {'90': {'picp': 0.9, 'mpiw': 1.0, 'interval_score': 2.0}}}
        if hit is not None:
            test['oracle_routing'] = {'oracle_hit_rate': hit}
            test['gate_risk'] = {'net_gain_hat': net}
        (d / 'metrics.json').write_text(json.dumps({'test': test, 'args': {'csv': f'data/{ds}.csv', 'seed': seed}, 'config': {'horizon': h}}))


@unittest.skipIf(torch is None, 'torch not installed')
class TestTorch(unittest.TestCase):
    def test_explicit_windows(self):
        from moqs.data.ts_data import ExplicitWindows
        a = np.arange(60, dtype=np.float32).reshape(30, 2)
        ds = ExplicitWindows(a, [20, 10], 4, 3, [1])
        self.assertEqual(ds.origins, [10, 20])
        x, y, _ = ds[1]
        self.assertTrue(np.allclose(x.numpy(), a[16:20]))
        self.assertTrue(np.allclose(y.numpy(), a[20:23, [1]]))
        with self.assertRaises(ValueError):
            ExplicitWindows(a, [29], 4, 3, [1])

    def test_gluonts_split_export(self):
        from prepare_gluonts import build_wide, write
        full, train, test, H = fake_gluonts(n=3, train_len=200, extra=(24, 48), H=24)
        values, start, train_end, origins = build_wide(train, test, H)
        with tempfile.TemporaryDirectory() as d:
            path, _ = write('fake', values, start, 'h', train_end, origins, H, d)
            out = Path(d) / 'w.npz'
            r = subprocess.run([sys.executable, str(ROOT / 'run.py'), '--csv', str(path), '--split', 'gluonts', '--context', '24',
                                '--horizon', '24', '--export-windows', str(out), '--out', str(Path(d) / 'run')],
                               capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr)
            w = np.load(out)
            self.assertEqual(list(w['origins_test']), [200, 224])
            self.assertEqual(list(w['origins_val']), [152, 176])        # two validation windows at the end of training
            self.assertLessEqual(int(w['origins_train'].max()) + 24, 152)

    def test_gate_risk(self):
        from moqs.model import Config, Model
        from run import gate_risk_summary
        torch.manual_seed(0)
        cfg = Config(channels=3, context=32, horizon=16, patch=8, stride=8, dim=16, heads=2, experts=4, active=2,
                     group_size=8, moe_site='decoder', routing='task', local_norm=True, pattern_vae=False)
        m = Model(cfg).eval()
        x, y = torch.randn(2, 32, 3), torch.randn(2, 16, 3)
        with torch.no_grad():
            out = m(x)
            d = m.oracle_diagnostics(x, y, out)
        s = gate_risk_summary(d)
        self.assertEqual(len(s['expert_risk']), 4)
        self.assertTrue(s['bound_holds'])
        self.assertEqual(s['jensen_violation_rate'], 0.)
        self.assertAlmostEqual(s['net_gain_hat'], s['gamma_hat'] - s['gating_error_hat'], places=6)
        self.assertGreaterEqual(s['gamma_hat'], -1e-9)
        self.assertGreaterEqual(s['gating_error_hat'], -1e-9)


if __name__ == '__main__':
    unittest.main()
