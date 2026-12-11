"""Parameter, FLOP and latency accounting for the expert models.

Definitions (reported in metrics.json and by scripts/benchmark_moe_efficiency.py):
  total_params      every parameter of the model, including training-only branches
                    (causal reference encoder, reconstruction head, auxiliary losses);
  inference_params  parameters touched by one inference forward pass, all K experts included;
  active_params     parameters that one (task, step) token actually uses at inference:
                    inference_params with the K expert MLPs replaced by A of them
                    (the Time-MoE style "activated parameters");
  expert_macs_*     multiply-accumulates of the expert MLPs per (task, step) token,
                    K experts for dense dispatch, A for sparse dispatch;
  flops_*           FLOPs of one forward pass counted by torch.utils.flop_counter
                    (matrix products only; gather/scatter are not counted).
Latency is measured separately, because only a measured time shows whether the
sparse dispatch is faster on a given device and batch size.
"""
import time

import torch
from torch import nn


def _expert_pool(model):
    """(ModuleList of experts, active count, prefix) for the encoder or decoder site, or None."""
    cfg = model.cfg
    active = cfg.experts if cfg.routing in ('dense', 'uniform') else cfg.active
    if cfg.moe_site == 'decoder':
        return model.head.experts, active, 'head.experts.'
    if cfg.moe_site == 'encoder':
        return model.experts, active, 'experts.'
    return None


def _used_parameters(model, x, future_cov=None):
    """Parameters of the modules that run in an eval-mode forward pass."""
    used, hooks = set(), []
    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(lambda m, i, o, name=name: used.add(name)))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(x, future_cov)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    modules = dict(model.named_modules())
    params = {}
    for name in used:
        m = modules[name]
        # attention modules use their output projection without calling it as a module
        atomic = len(list(m.children())) == 0 or isinstance(m, nn.MultiheadAttention)
        for pname, p in m.named_parameters(recurse=atomic):
            full = f'{name}.{pname}' if name else pname
            params[full] = p.numel()
    return params


def parameter_report(model, x, future_cov=None):
    cfg = model.cfg
    used = _used_parameters(model, x, future_cov)
    report = {'total_params': sum(p.numel() for p in model.parameters()),
              'inference_params': sum(used.values()), 'moe_site': cfg.moe_site}
    pool = _expert_pool(model)
    if pool is None:
        report.update(active_params=report['inference_params'], experts=0, active_experts=0, params_per_expert=0)
        return report
    experts, active, prefix = pool
    per_expert = sum(p.numel() for p in experts[0].parameters())
    non_expert = sum(v for k, v in used.items() if not k.startswith(prefix))
    report.update(experts=len(experts), active_experts=active, params_per_expert=per_expert,
                  expert_params_total=per_expert * len(experts),
                  active_params=non_expert + active * per_expert)
    if cfg.moe_site == 'decoder':
        d, e, j = cfg.dim, cfg.expert_expansion, len(cfg.quantiles) - 1
        macs = d * e * d + e * d * j
        report.update(expert_macs_per_token_dense=len(experts) * macs, expert_macs_per_token_sparse=active * macs,
                      dispatch=cfg.dispatch)
    return report


def count_flops(fn):
    """FLOPs of fn() with torch.utils.flop_counter, or None when unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    with torch.no_grad():
        counter = FlopCounterMode(display=False)
        with counter:
            fn()
    return int(counter.get_total_flops())


def measure_latency(fn, device, iters=50, warmup=10):
    """Median and 90th-percentile wall time of fn() in milliseconds."""
    times = []
    with torch.no_grad():
        for i in range(warmup + iters):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            fn()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {'median_ms': times[len(times) // 2], 'p90_ms': times[min(len(times) - 1, int(.9 * len(times)))]}
