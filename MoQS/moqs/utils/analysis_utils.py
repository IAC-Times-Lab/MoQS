"""Shared helpers for the analysis scripts.

Large array work (pinball losses, quantile errors, coverage) runs on the GPU through torch when it is
available (device 'auto' -> cuda); otherwise numpy.  Everything is vectorized: no per-element Python loops.
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


def find_runs(roots):
    """Yield dicts for every <root>/**/<setting>/seed_<seed>/ that has metrics.json and test_predictions.npz."""
    for root in roots:
        for path in sorted(Path(root).glob('**/seed_*/test_predictions.npz')):
            run = path.parent
            metrics = json.loads((run / 'metrics.json').read_text()) if (run / 'metrics.json').exists() else {}
            args = metrics.get('args', {})
            yield {'run': run, 'setting': run.parent.name, 'seed': str(args.get('seed', run.name.replace('seed_', ''))),
                   'dataset': Path(args.get('csv', '?')).stem, 'csv': args.get('csv'),
                   'horizon': (metrics.get('config') or {}).get('horizon'), 'metrics': metrics, 'npz': path}


def load_predictions(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d['metadata_json'].item())) if 'metadata_json' in d else {}
    out = {k: d[k] for k in d.files if k != 'metadata_json'}
    out['meta'] = meta
    return out


try:
    import torch
except ImportError:                                   # analysis still works without torch (numpy path)
    torch = None


def resolve_device(device='auto'):
    if torch is None or device == 'cpu':
        return None
    if device == 'auto':
        return torch.device('cuda') if torch.cuda.is_available() else None
    return torch.device(device)


def to_dev(a, dev):
    """numpy array -> float32 tensor on dev (or the array itself on the numpy path)."""
    return a if dev is None else torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)


def to_np(a):
    return a if isinstance(a, np.ndarray) or np.isscalar(a) else a.detach().cpu().numpy()


def pinball(y, q, taus):
    """Mean pinball loss over the last (quantile) axis: y [...], q [..., J] -> [...] (numpy or torch)."""
    diff = y[..., None] - q
    if torch is not None and torch.is_tensor(diff):
        return torch.maximum(taus * diff, (taus - 1) * diff).mean(-1)
    return np.maximum(taus * diff, (taus - 1) * diff).mean(-1)


def central_pairs(taus, levels=(.5, .8, .9, .98)):
    """{nominal: (lower index, upper index)} for the central intervals present in the grid."""
    taus = np.asarray(taus)
    out = {}
    for c in levels:
        lo, hi = (1 - c) / 2, 1 - (1 - c) / 2
        i, j = np.argmin(abs(taus - lo)), np.argmin(abs(taus - hi))
        if abs(taus[i] - lo) < 1e-6 and abs(taus[j] - hi) < 1e-6:
            out[c] = (int(i), int(j))
    return out


def mutual_information_bits(a, b):
    """Plug-in mutual information (bits) between two integer label arrays (vectorized joint histogram)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    joint = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(joint, (ai, bi), 1)
    p = joint / joint.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (pa @ pb)[nz])).sum())


def label_alignment(a, b):
    """Agreement of two integer label arrays (a = expert chosen by the gate, b = true noise family).

    Returns (nmi, purity): nmi = I(a; b) / sqrt(H(a) H(b)) in [0, 1] (0 when either is constant);
    purity = share of tokens whose family is the most frequent family of their expert (1 = every expert
    serves a single family)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    joint = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(joint, (ai, bi), 1)
    p = joint / joint.sum()
    ent = lambda q: float(-(q[q > 0] * np.log2(q[q > 0])).sum())
    ha, hb = ent(p.sum(1)), ent(p.sum(0))
    mi = mutual_information_bits(a, b)
    nmi = mi / np.sqrt(ha * hb) if ha > 0 and hb > 0 else 0.
    return float(nmi), float(joint.max(1).sum() / joint.sum())


def mean_std(values):
    v = [x for x in values if x is not None and np.isfinite(x)]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else None)


def fmt(m, s=None, nd=4):
    if m is None:
        return '-'
    return f'{m:.{nd}f}' + (f'±{s:.{nd}f}' if s is not None else '')


def paired(rows, key, ref_rows, lower_is_better=True):
    """Mean paired difference on the common seeds and the number of seeds where `rows` is better."""
    ref = {r['seed']: r[key] for r in ref_rows if r.get(key) is not None}
    pairs = [(r[key], ref[r['seed']]) for r in rows if r['seed'] in ref and r.get(key) is not None]
    if not pairs:
        return None
    diffs = [x - y for x, y in pairs]
    better = sum((d < 0) if lower_is_better else (d > 0) for d in diffs)
    return statistics.mean(diffs), statistics.mean(diffs) / statistics.mean(abs(y) for _, y in pairs), f'{better}/{len(diffs)}'
