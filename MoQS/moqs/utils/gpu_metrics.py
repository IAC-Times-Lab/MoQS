"""Streaming evaluation metrics on the device.

Every metric is a mean over windows, steps and/or targets, so it is accumulated batch by batch as
float64 sums on the GPU and divided once at the end, without keeping the predictions of a split in
memory (about 11 GB for the Electricity test set and 30 GB for Traffic).  The definitions are those of
interval_metrics, cpaw and the quantile risk.
"""
import math

import torch

from moqs.utils.quantile_config import central_intervals, group_summary, LEGACY7, BENCHMARK9, STANDARD_COVERAGES


class StreamingMetrics:
    def __init__(self, taus, mean, std, selection_only=False):
        """taus [J]; mean, std [Ct] of the targets (dataset standardization), all on the evaluation device."""
        self.taus = taus.double()
        self.mean, self.std = mean.double(), std.double()
        self.levels = [float(t) for t in taus.tolist()]
        self.specs = central_intervals(self.levels)
        self.mid = int(torch.argmin((self.taus - .5).abs()))
        self.selection_only = selection_only
        self.s = None

    def _zeros(self, H, C, J, dev):
        z = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=dev)
        s = {'pin': z(J), 'pin_n': z(J), 'windows': 0}
        if not self.selection_only:
            s.update(abs_y=z(), mae=z(), mse=z(), mae_n=z(), mse_n=z(), below=z(C), above=z(C), bias=z(C), mae_var=z(C), qcov=z(J),
                     cov=z(), width=z(), cross=z(),
                     iv={sp.label: {'cov': z(), 'width': z(), 'score': z(), 'cov_v': z(C), 'width_v': z(C), 'score_v': z(C),
                                    'cov_h': z(H), 'width_h': z(H), 'score_h': z(H)} for sp in self.specs})
        return s

    def update(self, qn, yn):
        """qn [B, H, C, J] and yn [B, H, C] on the standardized scale of the training loss."""
        qn, yn = qn.double(), yn.double()
        B, H, C, J = qn.shape
        if self.s is None:
            self.s, self.shape = self._zeros(H, C, J, qn.device), (H, C, J)
        s, taus = self.s, self.taus
        e = yn[..., None] - qn
        s['pin_n'] += torch.maximum(taus * e, (taus - 1) * e).sum((0, 1, 2))
        if not self.selection_only:                                   # point error of the median, standardized scale
            dn = qn[..., self.mid] - yn
            s['mae_n'] += dn.abs().sum()
            s['mse_n'] += (dn ** 2).sum()
        q = qn * self.std[:, None] + self.mean[:, None]
        y = yn * self.std + self.mean
        e = y[..., None] - q
        s['pin'] += torch.maximum(taus * e, (taus - 1) * e).sum((0, 1, 2))
        s['windows'] += B
        if self.selection_only:
            return
        med = q[..., self.mid]
        s['abs_y'] += y.abs().sum()
        s['mae'] += (med - y).abs().sum()
        s['mse'] += ((med - y) ** 2).sum()
        s['below'] += (y < q[..., 0]).double().sum((0, 1))
        s['above'] += (y > q[..., -1]).double().sum((0, 1))
        s['bias'] += (med - y).sum((0, 1))
        s['mae_var'] += (med - y).abs().sum((0, 1))
        s['qcov'] += (y[..., None] <= q).double().sum((0, 1, 2))
        s['cov'] += ((y >= q[..., 0]) & (y <= q[..., -1])).double().sum()
        s['width'] += (q[..., -1] - q[..., 0]).sum()
        s['cross'] += (q[..., 1:] < q[..., :-1]).double().sum()
        for sp in self.specs:
            lo, hi, alpha = q[..., sp.lower_index], q[..., sp.upper_index], 1 - sp.nominal
            covered = ((y >= lo) & (y <= hi)).double()
            width = hi - lo
            score = width + (2 / alpha) * (lo - y).clamp_min(0) + (2 / alpha) * (y - hi).clamp_min(0)
            a = s['iv'][sp.label]
            for name, v in (('cov', covered), ('width', width), ('score', score)):
                a[name] += v.sum()
                a[name + '_v'] += v.sum((0, 1))
                a[name + '_h'] += v.sum((0, 2))

    def selection(self):
        n = self.s['windows'] * self.shape[0] * self.shape[1]
        pin, pin_n = (self.s['pin'] / n), (self.s['pin_n'] / n)
        return {'pinball_each': pin.tolist(), 'mean_pinball': pin.mean().item(),
                'pinball_each_normalized': pin_n.tolist(), 'mean_pinball_normalized': pin_n.mean().item()}

    def finalize(self, ranges=None):
        """The metric part of the metrics() dictionary (routing and oracle diagnostics are added by the caller)."""
        out = self.selection()
        if self.selection_only:
            return out
        s, (H, C, J), W = self.s, self.shape, self.s['windows']
        n, n_var, n_h = W * H * C, W * H, W * C
        taus = self.taus
        pin = s['pin'] / n
        qcov = s['qcov'] / n
        out.update({
            'diagnostics': {'below_lower_per_variable': (s['below'] / n_var).tolist(), 'above_upper_per_variable': (s['above'] / n_var).tolist(),
                            'median_bias_per_variable': (s['bias'] / n_var).tolist(), 'median_mae_per_variable': (s['mae_var'] / n_var).tolist()},
            'quantiles': self.levels,
            'pinball_groups': {name: group_summary(self.levels, pin.tolist(), lv) for name, lv in (('common7', LEGACY7), ('benchmark9', BENCHMARK9))},
            'quantile_empirical_coverage': qcov.tolist(), 'quantile_calibration_error': (qcov - taus).abs().tolist(),
            'q_risk_each': (2 * s['pin'] / s['abs_y']).tolist() if s['abs_y'].item() > 1e-12 else None,
            'q_risk_note': '2 * sum(pinball) / sum(abs(y)); null if denominator is zero',
            'mae_nearest_median': (s['mae'] / n).item(), 'mse_nearest_median': (s['mse'] / n).item(),
            'nmae': (s['mae'] / s['abs_y']).item() if s['abs_y'].item() > 1e-12 else None,
            'crps_quantile': (2 * s['pin'] / s['abs_y']).mean().item() if s['abs_y'].item() > 1e-12 else None,
            'mae_normalized': (s['mae_n'] / n).item(), 'mse_normalized': (s['mse_n'] / n).item(),
            'interval_nominal': self.levels[-1] - self.levels[0], 'outer_interval_quantiles': [self.levels[0], self.levels[-1]],
            'outer_interval_is_central': abs(self.levels[0] + self.levels[-1] - 1) < 1e-6,
            'coverage': (s['cov'] / n).item(), 'width': (s['width'] / n).item(), 'crossings': int(s['cross'].item()), 'windows': W,
        })
        intervals = {}
        for sp in self.specs:
            a = s['iv'][sp.label]
            cov = (a['cov'] / n).item()
            intervals[sp.label] = {'available': True, 'lower_quantile': sp.lower, 'upper_quantile': sp.upper, 'nominal_coverage': sp.nominal,
                                   'picp': cov, 'coverage_error': abs(cov - sp.nominal), 'mpiw': (a['width'] / n).item(),
                                   'interval_score': (a['score'] / n).item(),
                                   'per_variable': {'picp': (a['cov_v'] / n_var).tolist(), 'mpiw': (a['width_v'] / n_var).tolist(), 'interval_score': (a['score_v'] / n_var).tolist()},
                                   'per_horizon': {'picp': (a['cov_h'] / n_h).tolist(), 'mpiw': (a['width_h'] / n_h).tolist(), 'interval_score': (a['score_h'] / n_h).tolist()}}
        for label in STANDARD_COVERAGES:
            intervals.setdefault(label, {'available': False, 'reason': 'required symmetric quantile pair is missing'})
        out['intervals'] = intervals
        out['cpaw'] = self._cpaw(ranges) if ranges is not None else None
        return out

    def _cpaw(self, ranges):
        """coverage_metrics.cpaw computed from the accumulated per-variable coverage and width."""
        W, (H, C, J) = self.s['windows'], self.shape
        result = {}
        for sp in self.specs:
            a = self.s['iv'][sp.label]
            cov, width, mu = (a['cov_v'] / (W * H)).tolist(), (a['width_v'] / (W * H)).tolist(), sp.nominal
            vals, pins = [], []
            for i, r in enumerate(ranges):
                if r <= 1e-12:
                    vals.append(None)
                    pins.append(None)
                    continue
                pin = width[i] / float(r)
                gamma = float(cov[i] < mu)
                pins.append(pin)
                vals.append(pin * (1 + gamma * math.exp(-(cov[i] - mu))))
            valid = [v for v in vals if v is not None]
            result[sp.label] = {'available': True, 'cpaw_mean': sum(valid) / len(valid) if valid else None, 'cpaw_per_variable': vals,
                                'pinaw_per_variable': pins, 'picp_per_variable': cov, 'normalization': 'training target max minus min',
                                'gamma': '1 if PICP < nominal else 0', 'zero_range': 'null, excluded from mean',
                                'reference': 'QuantileFormer equation 21; conventions not verified against author code'}
        for label in STANDARD_COVERAGES:
            result.setdefault(label, {'available': False})
        return result
