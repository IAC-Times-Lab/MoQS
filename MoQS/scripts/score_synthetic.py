"""Score runs on synthetic data against the true conditional quantiles.

    python scripts/score_synthetic.py <run-root> [...] [--ref seg_prompt] [--csv out.csv]

The truth file is found next to the training CSV (<csv>.truth.npz, written by synthetic_data.py) or given
with --truth.  For every run (test set, raw scale):
  qerr        mean |Q_model(tau) - Q_true(tau)| / sigma over windows, steps, targets and quantile levels:
              how far the predicted quantile function is from the true one, in units of the noise scale
              (0 = exact; it does not depend on the sampled noise, unlike the pinball loss);
  excess      pinball(model) - pinball(true quantiles) on the realised values, relative to pinball(true);
  qerr_<group> qerr on the tokens whose true noise family is symmetric / skewed / heavy_or_bimodal;
  cov90_dev   mean over (target, regime) of |coverage of the model's 90% interval - 0.9|;
  mi_family   mutual information (bits) between the expert with the largest routing weight in each step
              group and the true noise family at the middle of that group (decoder experts only; needs the
              routing signature saved with the test predictions);
  nmi_family  the same, normalized to [0, 1];  purity_family  share of tokens whose family is the most
              frequent family of their expert.
Settings are compared with --ref on the seeds both have (paired difference of qerr; negative = better).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moqs.utils.analysis_utils import find_runs, load_predictions, pinball, central_pairs, mutual_information_bits, label_alignment, mean_std, fmt, paired, resolve_device, to_dev, to_np  # noqa: E402
from moqs.data.synthetic_data import FAMILY_GROUP  # noqa: E402

GROUPS = ('symmetric', 'skewed', 'heavy_or_bimodal')


def score_run(run, truth_cache, truth_path=None, dev=None):
    tp = Path(truth_path) if truth_path else Path(str(run['csv']) + '.truth.npz')
    if not tp.exists():
        raise FileNotFoundError(f'truth file not found: {tp} (use --truth)')
    if tp not in truth_cache:
        truth_cache[tp] = dict(np.load(tp, allow_pickle=False))
    tr = truth_cache[tp]
    pred = load_predictions(run['npz'])
    q, y, taus, origins = pred['predictions'], pred['targets'], pred['quantiles'], pred['origins']
    if not np.allclose(taus, tr['taus']):
        raise ValueError('quantile grid of the run differs from the truth file')
    names = list(tr['columns'])
    cols = [names.index(t) for t in pred['meta'].get('targets', names)]
    H = q.shape[1]
    idx = origins[:, None] + np.arange(H)[None, :]                                    # [N, H] rows
    family = tr['family'][idx][:, :, cols].astype(int)
    regime = tr['regime'][idx].astype(int)                                            # [N, H]
    group_of = np.array([GROUPS.index(FAMILY_GROUP[f]) for f in range(max(FAMILY_GROUP) + 1)])
    group = group_of[family]                                                          # vectorized lookup
    # heavy arrays on the GPU when available
    qd, yd, td = to_dev(q, dev), to_dev(y, dev), to_dev(taus, dev)
    true_q = to_dev(tr['true_quantiles'][idx][:, :, cols], dev)                       # [N, H, Ct, J]
    sigma = to_dev(tr['sigma'][idx][:, :, cols], dev)
    err = abs(qd - true_q).mean(-1) / sigma                                           # [N, H, Ct]
    p_model, p_true = pinball(yd, qd, td), pinball(yd, true_q, td)
    err, p_model, p_true = to_np(err), to_np(p_model), to_np(p_true)
    row = {'qerr': float(err.mean()), 'excess': float((p_model.mean() - p_true.mean()) / p_true.mean()),
           'pinball': float(p_model.mean()), 'pinball_true': float(p_true.mean())}
    for gi, g in enumerate(GROUPS):
        m = group == gi
        row[f'qerr_{g}'] = float(err[m].mean()) if m.any() else None
    pairs = central_pairs(taus, (.9,))
    if .9 in pairs:
        lo, hi = pairs[.9]
        covered = (y >= q[..., lo]) & (y <= q[..., hi])                               # [N, H, Ct]
        devs = []
        for r in (0, 1):
            m = regime == r
            if m.any():
                devs.extend(np.abs(covered[m].mean(0) - .9).tolist())                 # one value per target
        row['cov90_dev'] = float(np.mean(devs))
    sig = pred.get('routing_signature')
    if sig is not None:
        gs = int(pred['meta'].get('group_size') or max(1, H // sig.shape[1]))
        mid = np.minimum(np.arange(sig.shape[1]) * gs + gs // 2, H - 1)
        row['mi_family'] = float(mutual_information_bits(sig.argmax(-1), family[:, mid, :]))
        row['nmi_family'], row['purity_family'] = label_alignment(sig.argmax(-1), family[:, mid, :])
    else:
        row['mi_family'] = row['nmi_family'] = row['purity_family'] = None
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('roots', nargs='+')
    p.add_argument('--truth', default='', help='truth file (default: <training csv>.truth.npz)')
    p.add_argument('--ref', default='seg_prompt')
    p.add_argument('--csv', default='')
    p.add_argument('--device', default='auto', help='auto (GPU when available), cuda, or cpu')
    a = p.parse_args()
    dev = resolve_device(a.device)
    print('computing on', dev or 'cpu (numpy)')
    cache, rows = {}, []
    for run in find_runs(a.roots):
        r = score_run(run, cache, a.truth or None, dev)
        r.update({k: run[k] for k in ('dataset', 'horizon', 'setting', 'seed')})
        r['run'] = str(run['run'])
        rows.append(r)
    if not rows:
        raise SystemExit('no runs with test_predictions.npz found')
    keys = ['qerr', 'excess', 'qerr_symmetric', 'qerr_skewed', 'qerr_heavy_or_bimodal', 'cov90_dev', 'mi_family', 'nmi_family', 'purity_family']
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['horizon'], r['setting'])].append(r)
    table = []
    for dataset, horizon in sorted({(d, h) for d, h, _ in groups}):
        print(f'\n========== {dataset}  H={horizon}  (against the true quantiles) ==========')
        ref_rows = groups.get((dataset, horizon, a.ref), [])
        for name in sorted(s for d, h, s in groups if (d, h) == (dataset, horizon)):
            g = groups[(dataset, horizon, name)]
            out = {'dataset': dataset, 'horizon': horizon, 'setting': name, 'runs': len(g)}
            for k in keys:
                out[k + '_mean'], out[k + '_std'] = mean_std([r[k] for r in g])
            cmp = paired(g, 'qerr', ref_rows) if name != a.ref else None
            if cmp:
                out['paired_qerr_diff'], out['paired_qerr_rel'], out['paired_wins'] = cmp
            table.append(out)
            print(f"{name:<22} n={len(g)}  qerr={fmt(out['qerr_mean'], out['qerr_std'])}  excess={fmt(out['excess_mean'], nd=3)}  "
                  f"sym/skew/heavy={fmt(out['qerr_symmetric_mean'], nd=3)}/{fmt(out['qerr_skewed_mean'], nd=3)}/{fmt(out['qerr_heavy_or_bimodal_mean'], nd=3)}  "
                  f"cov90_dev={fmt(out['cov90_dev_mean'], nd=3)}  MI={fmt(out['mi_family_mean'], nd=3)}  NMI={fmt(out['nmi_family_mean'], nd=3)}  purity={fmt(out['purity_family_mean'], nd=3)}")
            if cmp:
                print(f"{'':<22} vs {a.ref}: qerr {cmp[0]:+.4f} ({100 * cmp[1]:+.2f}%) better on {cmp[2]} seeds")
            elif name == a.ref:
                print(f"{'':<22} reference")
    if a.csv:
        fields = sorted({k for r in table for k in r}, key=lambda k: (k not in ('dataset', 'horizon', 'setting', 'runs'), k))
        with open(a.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(table)
        print('\nwritten', a.csv)


if __name__ == '__main__':
    main()
