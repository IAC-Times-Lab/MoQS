"""Shared pieces for running official baseline code under the MoQS protocol.

Every adapter receives the same tensors as the main model:
    x  : [B, L, C]  history, standardised with training-set statistics
    y  : [B, H, Ct] future of the target columns, same standardisation
and must return quantiles of shape [B, H, Ct, J] in that standardised space,
so that run.py computes every metric with one code path.
"""
import contextlib
import importlib
import importlib.util
import math
import os
import sys
import types
from pathlib import Path

import torch
from torch import nn

from moqs.modules.research_layers import FutureQuantileDecoder

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL = Path(__file__).resolve().parent / 'official'

# Top-level package names that official repositories reuse; they are purged
# before an official repository is put on sys.path so that its own copies load.
GENERIC_PACKAGES = ('layers', 'models', 'utils', 'exp', 'data_provider', 'modules',
                    'losses', 'metrics', 'model', 'util', 'probts', 'tsExperiments',
                    'dataloader', 'training', 'res', 'src', 'time_moe', 'ts_benchmark', 'model_ppm')


def enter_official_repo(name, stubs=None):
    """Make baselines/official/<name> importable; returns its root path.

    Each training run builds exactly one baseline, so the repository stays on
    sys.path for the whole process (some official modules import lazily).
    """
    root = OFFICIAL / name
    if not root.is_dir():
        raise FileNotFoundError(f'official code for {name} is missing: {root}')
    for key in [k for k in list(sys.modules) if k.split('.')[0] in GENERIC_PACKAGES]:
        sys.modules.pop(key)
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    for key, module in (stubs or {}).items():
        sys.modules[key] = module
    return root


def stub_module(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []  # allow submodule lookups on stub packages
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def namespace_package(name, path):
    """Register a package without executing its __init__.py."""
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


@contextlib.contextmanager
def working_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class Options(types.SimpleNamespace):
    """Attribute container that mimics an argparse namespace."""

    @classmethod
    def build(cls, defaults, overrides):
        unknown = set(overrides) - set(defaults)
        if unknown:
            raise ValueError(f'unknown baseline options: {sorted(unknown)}; known: {sorted(defaults)}')
        merged = dict(defaults)
        merged.update(overrides)
        return cls(**merged)


def pinball(quantiles, target, taus):
    diff = target.unsqueeze(-1) - quantiles
    return torch.maximum(taus * diff, (taus - 1) * diff).mean()


def empirical_quantiles(samples, taus, dim):
    """Quantiles of a sample dimension, moved to the last axis."""
    q = torch.quantile(samples.float(), taus.to(samples.device, torch.float32), dim=dim)
    return q.movedim(0, -1).to(samples.dtype)


def discrete_quantiles(values, probs, taus):
    """Quantiles of a finite distribution with atoms `values` [..., K] and weights `probs` [..., K].

    The cumulative distribution is linearly interpolated between atoms, the
    usual convention for turning a categorical forecast into quantiles.
    """
    order = values.argsort(-1)
    v = values.gather(-1, order)
    p = probs.gather(-1, order)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    cdf = p.cumsum(-1) - 0.5 * p  # mid-point CDF of each atom
    t = taus.to(values).expand(*values.shape[:-1], taus.numel()).contiguous()
    idx = torch.searchsorted(cdf.contiguous(), t).clamp(1, v.shape[-1] - 1)
    lo_c, hi_c = cdf.gather(-1, idx - 1), cdf.gather(-1, idx)
    lo_v, hi_v = v.gather(-1, idx - 1), v.gather(-1, idx)
    w = ((t - lo_c) / (hi_c - lo_c).clamp_min(1e-12)).clamp(0, 1)
    return lo_v + w * (hi_v - lo_v)


def revin_denorm_quantiles(revin, q, ids):
    """Invert a Time-Series-Library style RevIN layer on quantiles q [B, H, Ct, J].

    `revin` holds the statistics of the last 'norm' call over all C channels
    (mean or last, stdev: [B, 1, C]; affine_weight / affine_bias: [C]); `ids`
    selects the target channels.  The map is increasing in q whenever the
    affine weight is positive, so the quantile order is preserved.
    """
    if getattr(revin, 'affine', False):
        w = revin.affine_weight.index_select(0, ids).view(1, 1, -1, 1)
        b = revin.affine_bias.index_select(0, ids).view(1, 1, -1, 1)
        q = (q - b) / (w + revin.eps * revin.eps)
    centre = revin.last if getattr(revin, 'subtract_last', False) else revin.mean
    std = revin.stdev.index_select(2, ids).unsqueeze(-1)
    return q * std + centre.index_select(2, ids).unsqueeze(-1)


def largest_divisor_at_most(n, cap):
    for k in range(min(n, cap), 0, -1):
        if n % k == 0:
            return k
    return 1


class Adapter(nn.Module):
    """Common interface expected by run.py.

    Subclasses implement `predict(x)` -> quantiles [B, H, Ct, J] and
    `official_loss(x, y)` -> scalar.  Methods that are trained with the
    pinball loss through a 17-quantile head (+QH) add it inside official_loss.
    """
    name = 'baseline'
    training_free = False
    source = ''

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer('taus', torch.tensor(cfg.quantiles, dtype=torch.float32))
        self.register_buffer('target_ids', torch.tensor(cfg.target_indices, dtype=torch.long))

    @property
    def n_targets(self):
        return len(self.cfg.target_indices)

    def targets(self, x):
        return x.index_select(2, self.target_ids)

    def forward(self, x, future_cov=None):
        if future_cov is not None and future_cov.numel():
            raise ValueError(f'{self.name} does not use known future covariates in this protocol')
        if self.training and not self.training_free:
            # The loss is computed in losses(); generative models must not sample here.
            q = None
        else:
            q = self.predict(x)
        zeros = x.new_zeros(self.cfg.experts)
        return {'quantiles': q, 'future': None, 'load': zeros, 'balance': x.new_zeros(())}

    def losses(self, x, y, out, **kw):
        total = self.official_loss(x, y)
        q = out.get('quantiles')
        pin = pinball(q, y, self.taus) if q is not None else total.new_zeros(())
        balance = self.head_balance()
        if balance is not None:  # plug-in experiment: load balance of the decoder-side experts (+QE)
            total = total + kw.get('balance_weight', .01) * balance
            return {'total': total, 'pinball': pin, 'balance': balance}
        return {'total': total, 'pinball': pin}

    def head_balance(self):
        """Sum of the load-balance terms left by +QE heads in the last forward pass (None without +QE heads)."""
        terms = []
        for m in self.modules():
            if isinstance(m, QuantileHead) and m.last_balance is not None:
                terms.append(m.last_balance)
                m.last_balance = None
        return sum(terms) if terms else None

    # Hooks called by run.py when present.
    def before_batch(self):
        pass

    def after_step(self):
        pass


class QuantileHead(nn.Module):
    """Per-step states of width d -> 17 ordered quantiles, the output layer of every +QH adapter.

    cfg.plugin_head == 'qh' (default): the shared quantile head, i.e. a single FutureQuantileDecoder, so point forecasters are compared with MoQS under one output layer.
    cfg.plugin_head == 'qe' (plug-in experiment): the decoder-side quantile-function experts of MoQS
        (research_layers.QuantileExpertDecoder): shared median, cfg.experts monotone shape experts with
        hidden width cfg.expert_expansion * d, top-cfg.active gate renormalised to a convex combination.
        A backbone has no MoQS task query, so the gate's task input is
            q[h, c] = MLP([e_group(h // cfg.group_size); e_target(c)])
        (learned step-group and target embeddings, the identity part of the MoQS task query).  The
        load-balance term K * sum_k sg(load_k) * importance_k of the last forward pass is left in
        self.last_balance and added to the loss by Adapter.losses.  experts=1, active=1 with a large
        expansion gives the parameter-matched single-expert control.
    """

    def __init__(self, cfg, width):
        super().__init__()
        self.width = width
        self.kind = getattr(cfg, 'plugin_head', 'qh')
        self.last_balance = None
        if self.kind == 'qh':
            self.decoder = FutureQuantileDecoder(width, cfg.quantiles, max(1, math.gcd(width, cfg.heads)),
                                                 cfg.dropout, cfg.quantile_head)
        elif self.kind == 'qe':
            from moqs.modules.research_layers import QuantileExpertDecoder
            if cfg.routing not in ('task', 'token', 'dense'):
                raise ValueError('plug-in experts support routing task, token or dense')
            n_targets = len(cfg.target_indices)
            self.group_size = cfg.group_size
            self.group_emb = nn.Embedding(math.ceil(cfg.horizon / cfg.group_size), width)
            self.target_emb = nn.Embedding(n_targets, width)
            self.query = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
            self.decoder = QuantileExpertDecoder(width, cfg.quantiles, cfg.experts, cfg.active, 0, cfg.routing,
                                                 cfg.router_noise_std, cfg.dropout, cfg.dispatch,
                                                 cfg.expert_expansion, cfg.gate_grad)
        else:
            raise ValueError(f'unknown plugin_head {self.kind}')

    def task_query(self, B, H, Ct, device):
        steps = torch.arange(H, device=device) // self.group_size
        g = self.group_emb(steps)[:, None, :].expand(H, Ct, self.width)
        c = self.target_emb.weight[None, :, :].expand(H, Ct, self.width)
        return self.query(torch.cat((g, c), -1)).unsqueeze(0).expand(B, H, Ct, self.width)

    def forward(self, state):
        # state: [B, H, Ct, width] -> [B, H, Ct, J]
        if self.kind == 'qh':
            return self.decoder(state)
        B, H, Ct, _ = state.shape
        if Ct != self.target_emb.num_embeddings:
            raise ValueError(f'expected {self.target_emb.num_embeddings} targets, got {Ct}')
        quantiles, info = self.decoder(state, self.task_query(B, H, Ct, state.device))
        K, active = self.decoder.n_experts, info['active']
        if active < K:
            load = info['mask'].mean((0, 1, 2)) / active
            importance = info['routed_prob'].mean((0, 1, 2))
            self.last_balance = K * (load.detach() * importance).sum()
        else:
            self.last_balance = state.new_zeros(())
        return quantiles
