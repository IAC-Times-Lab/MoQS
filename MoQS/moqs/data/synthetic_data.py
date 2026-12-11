"""Synthetic multivariate series with known, task-dependent conditional quantiles.

Every target variable c follows
    y_c(t) = mu_c(t) + sigma_c(r_t) * e_c(t),     e_c(t) ~ F_{c, r_t}  (independent over t and c),
    mu_c(t) = a_c sin(2 pi t / 24 + phi_c) + b_c sin(2 pi t / 168 + psi_c)       (daily + weekly cycle),
    r_t     = 1[ sin(2 pi t / P + phi_0) > 0 ]                                    (two regimes, period P).
The column `regime_driver` = sin(2 pi t / P + phi_0) is an observed input, so both the mean and the
regime of every future step are predictable from the history window.  The conditional distribution of
y_c(t+h) given the history is therefore exactly mu_c(t+h) + sigma_c(r) F_{c,r}, and its quantiles are
known: they are written to the truth file and are the oracle in scripts/score_synthetic.py.

Noise families (all with median 0, so the shared median of the model is well defined):
    0 normal          N(0, 1)
    1 right-skewed    (exp(0.8 Z) - 1) / 0.8
    2 left-skewed     -(exp(0.8 Z) - 1) / 0.8
    3 heavy-tailed    0.5 * Student-t with 2 degrees of freedom (closed-form quantile function)
    4 bimodal         0.5 N(-1.2, 0.35^2) + 0.5 N(1.2, 0.35^2)
    5 narrow normal   N(0, 0.3^2)

Modes (which family each variable uses in regime 0 / regime 1):
    homogeneous  every variable normal in both regimes, same scale: no task heterogeneity (control);
    variable     the family depends on the variable only;
    state        the family depends on the regime only (normal -> bimodal), the same for every variable;
    mixed        the family depends on variable and regime; variables 0-2 share the regime-0 family and
                 differ in regime 1, so the same state calls for different shapes in different tasks.

    python synthetic_data.py --mode mixed --out data/synthetic_mixed.csv
writes the CSV (date, y0..y{C-1}, regime_driver) and <out>.truth.npz.
"""
import argparse
import json
import math
from statistics import NormalDist
from pathlib import Path

import numpy as np
import pandas as pd

from moqs.utils.quantile_config import MAIN17

FAMILIES = ('normal', 'right_skew', 'left_skew', 'heavy_tail', 'bimodal', 'narrow_normal')
FAMILY_GROUP = {0: 'symmetric', 1: 'skewed', 2: 'skewed', 3: 'heavy_or_bimodal', 4: 'heavy_or_bimodal', 5: 'symmetric'}
MODES = {
    'homogeneous': [(0, 0)] * 6,
    'variable': [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)],
    'state': [(0, 4)] * 6,
    'mixed': [(0, 1), (0, 2), (0, 3), (5, 4), (1, 1), (3, 5)],
}
_N = NormalDist()


def _cdf(family, x):
    if family == 0:
        return _N.cdf(x)
    if family == 1:
        return _N.cdf(math.log(1 + .8 * x) / .8) if x > -1 / .8 else 0.
    if family == 2:
        return 1 - _cdf(1, -x)
    if family == 3:
        t = 2 * x
        return .5 + t / (2 * math.sqrt(2 + t * t))
    if family == 4:
        return .5 * (_N.cdf((x + 1.2) / .35) + _N.cdf((x - 1.2) / .35))
    if family == 5:
        return _N.cdf(x / .3)
    raise ValueError(family)


def family_quantile(family, tau):
    """Quantile of a standardized noise family (closed form where available, bisection otherwise)."""
    if family == 0:
        return _N.inv_cdf(tau)
    if family == 1:
        return (math.exp(.8 * _N.inv_cdf(tau)) - 1) / .8
    if family == 2:
        return -family_quantile(1, 1 - tau)
    if family == 3:
        return .5 * (2 * tau - 1) / math.sqrt(2 * tau * (1 - tau))
    if family == 5:
        return .3 * _N.inv_cdf(tau)
    lo, hi = -10., 10.
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _cdf(family, mid) < tau else (lo, mid)
    return (lo + hi) / 2


def sample_family(family, size, rng):
    z = rng.standard_normal(size)
    if family == 0:
        return z
    if family == 1:
        return (np.exp(.8 * z) - 1) / .8
    if family == 2:
        return -(np.exp(.8 * z) - 1) / .8
    if family == 3:
        return .5 * rng.standard_t(2, size)
    if family == 4:
        return np.where(rng.random(size) < .5, -1.2, 1.2) + .35 * z
    if family == 5:
        return .3 * z
    raise ValueError(family)


def generate(mode='mixed', rows=17520, period=480, seed=0, taus=MAIN17):
    if mode not in MODES:
        raise ValueError(f'mode must be one of {sorted(MODES)}')
    rng = np.random.default_rng(seed)
    pairs = MODES[mode]
    C = len(pairs)
    t = np.arange(rows)
    phi0 = rng.uniform(0, 2 * np.pi)
    driver = np.sin(2 * np.pi * t / period + phi0)
    regime = (driver > 0).astype(np.int64)
    a, b = rng.uniform(1, 3, C), rng.uniform(.5, 1.5, C)
    phi, psi = rng.uniform(0, 2 * np.pi, C), rng.uniform(0, 2 * np.pi, C)
    if mode == 'homogeneous':
        base, regime_scale = np.ones(C), np.array([1., 1.])
    else:
        base, regime_scale = np.array([1., .8, 1.2, 1., .6, 1.5]), np.array([1., 1.5])
    mu = a * np.sin(2 * np.pi * t[:, None] / 24 + phi) + b * np.sin(2 * np.pi * t[:, None] / 168 + psi)
    sigma = base[None, :] * regime_scale[regime][:, None]
    family = np.array(pairs)[:, regime].T                                       # [rows, C]
    noise = np.zeros((rows, C))
    for f in np.unique(family):
        idx = family == f
        noise[idx] = sample_family(int(f), int(idx.sum()), rng)
    y = mu + sigma * noise
    table = np.array([[family_quantile(f, tau) for tau in taus] for f in range(len(FAMILIES))])
    true_q = mu[..., None] + sigma[..., None] * table[family]                   # [rows, C, J]
    columns = [f'y{c}' for c in range(C)]
    df = pd.DataFrame(y, columns=columns)
    df.insert(0, 'date', pd.date_range('2020-01-01', periods=rows, freq='h'))
    df['regime_driver'] = driver
    truth = {'columns': np.array(columns), 'taus': np.asarray(taus), 'true_quantiles': true_q.astype(np.float32),
             'mu': mu.astype(np.float32), 'sigma': sigma.astype(np.float32), 'family': family.astype(np.int8),
             'regime': regime.astype(np.int8), 'family_table': table,
             'meta': np.array(json.dumps({'mode': mode, 'rows': rows, 'period': period, 'seed': seed,
                                          'families': FAMILIES, 'pairs': pairs}))}
    return df, truth


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=sorted(MODES), default='mixed')
    p.add_argument('--rows', type=int, default=17520, help='hourly rows (17520 = two years)')
    p.add_argument('--period', type=int, default=480, help='regime period in steps')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True, help='CSV path; the truth file is <out>.truth.npz')
    a = p.parse_args()
    df, truth = generate(a.mode, a.rows, a.period, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    np.savez_compressed(str(out) + '.truth.npz', **truth)
    print(f'written {out} ({len(df)} rows, targets {",".join(c for c in df.columns if c.startswith("y"))}) and {out}.truth.npz')


if __name__ == '__main__':
    main()
