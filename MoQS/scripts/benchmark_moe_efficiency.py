"""Dense vs sparse dispatch of the decoder experts: parameters, FLOPs and measured latency.

Both paths share the same weights, so the script first checks that they give the same
quantiles, then times the full forward pass and the expert decoder alone.

Examples
  python scripts/benchmark_moe_efficiency.py --device cuda --experts 16 --active 4 \
      --expansions 2,8,32 --batch-sizes 1,16,64 --horizons 96,336 --out runs/efficiency.csv
  python scripts/benchmark_moe_efficiency.py --checkpoint runs/x/dec_task/seed_42/best.pt --device cuda
"""
import argparse
import copy
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moqs.model import Config, Model  # noqa: E402
from moqs.utils.moe_efficiency import parameter_report, count_flops, measure_latency  # noqa: E402


def ints(text):
    return [int(v) for v in text.split(',') if v]


def build(args, horizon, experts, active, expansion):
    cfg = Config(channels=args.channels, context=args.context, horizon=horizon, patch=args.patch, stride=args.stride,
                 dim=args.dim, heads=args.heads, experts=experts, active=active, group_size=args.group_size,
                 target_chunk=args.target_chunk, moe_site='decoder', routing='task', local_norm=True,
                 pattern_vae=False, state_mode=args.state_mode, dispatch='dense', expert_expansion=expansion)
    return Model(cfg)


def capture_head_inputs(model, x):
    store = {}
    hook = model.head.register_forward_hook(lambda m, i, o: store.update(args=i))
    with torch.no_grad():
        model(x)
    hook.remove()
    return store['args']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='', help='use the config and weights of a trained run instead of a fresh model')
    p.add_argument('--channels', type=int, default=7)
    p.add_argument('--context', type=int, default=96)
    p.add_argument('--horizons', default='96')
    p.add_argument('--patch', type=int, default=8)
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--dim', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--group-size', type=int, default=16)
    p.add_argument('--target-chunk', type=int, default=2)
    p.add_argument('--state-mode', default='parallel', choices=['parallel', 'recurrent', 'rollout'])
    p.add_argument('--experts', default='16', help='comma-separated K values')
    p.add_argument('--active', default='4', help='comma-separated A values, paired with --experts')
    p.add_argument('--expansions', default='2', help='expert hidden width / dim, comma-separated')
    p.add_argument('--batch-sizes', default='1,16,64')
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='')
    a = p.parse_args()
    device = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else 'cpu' if a.device == 'auto' else a.device)
    torch.manual_seed(a.seed)

    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        cfg = Config(**{k: v for k, v in ck['config'].items() if k in Config.__dataclass_fields__})
        if cfg.moe_site != 'decoder':
            raise SystemExit('the checkpoint is not a decoder-expert model')
        base = Model(cfg)
        base.load_state_dict(ck['model'])
        settings = [(base, cfg.horizon, cfg.experts, cfg.active, cfg.expert_expansion)]
    else:
        ks, acts = ints(a.experts), ints(a.active)
        if len(ks) != len(acts):
            raise SystemExit('--experts and --active need the same number of values')
        settings = [(None, h, k, act, e) for h in ints(a.horizons) for k, act in zip(ks, acts) for e in ints(a.expansions)]

    rows = []
    for base, horizon, k, act, expansion in settings:
        dense = (base if base is not None else build(a, horizon, k, act, expansion)).to(device).eval()
        dense.head.dispatch = 'dense'
        sparse = copy.deepcopy(dense)
        sparse.head.dispatch = 'sparse'
        sparse.cfg = copy.deepcopy(dense.cfg)
        sparse.cfg.dispatch = 'sparse'
        channels, context = dense.cfg.channels, dense.cfg.context
        report = parameter_report(dense, torch.randn(2, context, channels, device=device))
        for bs in ints(a.batch_sizes):
            x = torch.randn(bs, context, channels, device=device)
            with torch.no_grad():
                diff = float((dense(x)['quantiles'] - sparse(x)['quantiles']).abs().max())
            head_args = capture_head_inputs(dense, x)
            row = {'horizon': horizon, 'experts': k, 'active': act, 'expansion': expansion, 'batch': bs,
                   'device': str(device), 'max_abs_diff': diff,
                   'tokens': head_args[0].shape[:-1].numel(),
                   'total_params': report['total_params'], 'inference_params': report['inference_params'],
                   'active_params': report['active_params'], 'params_per_expert': report['params_per_expert'],
                   'expert_macs_token_dense': report['expert_macs_per_token_dense'],
                   'expert_macs_token_sparse': report['expert_macs_per_token_sparse']}
            for name, model in (('dense', dense), ('sparse', sparse)):
                row[f'flops_model_{name}'] = count_flops(lambda: model(x))
                row[f'flops_head_{name}'] = count_flops(lambda: model.head(*head_args))
                full = measure_latency(lambda: model(x), device, a.iters, a.warmup)
                head = measure_latency(lambda: model.head(*head_args), device, a.iters, a.warmup)
                row[f'model_ms_{name}'] = round(full['median_ms'], 3)
                row[f'head_ms_{name}'] = round(head['median_ms'], 3)
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                    with torch.no_grad():
                        model(x)
                    row[f'peak_mb_{name}'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
            row['head_speedup'] = round(row['head_ms_dense'] / row['head_ms_sparse'], 3)
            row['model_speedup'] = round(row['model_ms_dense'] / row['model_ms_sparse'], 3)
            rows.append(row)
            print({k2: row[k2] for k2 in ('horizon', 'experts', 'active', 'expansion', 'batch', 'max_abs_diff',
                                          'active_params', 'inference_params', 'head_ms_dense', 'head_ms_sparse',
                                          'head_speedup', 'model_speedup')}, flush=True)
            if diff > 1e-4:
                print(f'warning: dense and sparse outputs differ by {diff:.2e}', file=sys.stderr)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print('written', a.out)


if __name__ == '__main__':
    main()
