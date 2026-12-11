"""Parameters, FLOPs, latency and memory of the settings on every preset dataset (run on the GPU server).

    python scripts/measure_efficiency.py --out runs/efficiency.csv
    python scripts/measure_efficiency.py --datasets ETTh1 weather --horizons 96 --variants dec_task shared
    python scripts/measure_efficiency.py --datasets electricity traffic --horizons 96 --variants dec_task --baselines base_k2vae base_duet_qh

For every dataset (channel count and context of the dataset presets), horizon and setting it builds the model
with the paper settings (--dim, 4 heads, patch = stride = 8, group size 16, 17 quantiles, K = 16, A = 4,
local normalization, core objective) and reports
  total_params / inference_params / active_params   (moe_efficiency.parameter_report)
  gflops_per_window                                 forward FLOPs of one window (torch.utils.flop_counter)
  infer_ms_b1, infer_ms_b32                         median forward latency, batch 1 and batch 32
  train_peak_mb_b4                                  peak GPU memory of one training step at batch 4
                                                    (forward + backward + optimizer step)
Weights are random: none of these numbers depends on training.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moqs.model import Config, Model  # noqa: E402
from moqs.utils.moe_efficiency import parameter_report, count_flops, measure_latency  # noqa: E402

PRESETS = {  # name: (channels, context, horizons, target_chunk)
    'ETTh1': (7, 96, (96, 192, 336, 720), 7), 'ETTh2': (7, 96, (96, 192, 336, 720), 7),
    'ETTm1': (7, 96, (96, 192, 336, 720), 7), 'ETTm2': (7, 96, (96, 192, 336, 720), 7),
    'weather': (21, 96, (96, 192, 336, 720), 21), 'exchange': (8, 96, (96, 192, 336, 720), 8),
    'illness': (7, 36, (24, 36, 48, 60), 7), 'electricity': (321, 96, (96, 192, 336, 720), 64),
    'traffic': (862, 96, (96, 192, 336, 720), 64), 'solar': (137, 96, (96, 192, 336, 720), 64),
}
VARIANTS = {
    'dec_task': dict(moe_site='decoder', routing='task', experts=16, active=4),
    'dec_task_k1_a1_e32': dict(moe_site='decoder', routing='task', experts=1, active=1, expert_expansion=32),
    'shared': dict(moe_site='none'),
    'seg_prompt': dict(moe_site='none', segment_prompt=True),
}


def build(channels, context, horizon, chunk, variant, dim=128):
    base = dict(channels=channels, context=context, horizon=horizon, patch=8, stride=8, dim=dim, heads=4, group_size=16,
                target_chunk=chunk, local_norm=True, pattern_vae=False, experts=16, active=4)
    base.update(VARIANTS[variant])
    return Model(Config(**base))


def measure_baseline(name, C, L, H, device):
    """Parameters, forward latency (batch 1), peak inference memory (batch 1) and peak training memory (batch 4)
    of an official-code baseline under the same protocol."""
    import json as _json
    from baselines.registry import build_baseline
    from moqs.utils.quantile_config import MAIN17
    cfg = Config(channels=C, context=L, horizon=H, patch=8, stride=8, dim=32, heads=4, group_size=16, target_chunk=64,
                 quantiles=MAIN17, local_norm=True, pattern_vae=False, experts=16, active=4)
    row = {'dataset': None, 'channels': C, 'context': L, 'horizon': H, 'variant': name}
    torch.manual_seed(0)
    model = build_baseline(name[len('base_'):] if name.startswith('base_') else name, cfg, {}).to(device)
    row['total_params'] = sum(p.numel() for p in model.parameters())
    model.eval()
    x1 = torch.randn(1, L, C, device=device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    row['infer_ms_b1'] = round(measure_latency(lambda: model(x1), device, 10, 3)['median_ms'], 2)
    if device.type == 'cuda':
        row['infer_peak_mb_b1'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], 1e-3)
    x4, y4 = torch.randn(4, L, C, device=device), torch.randn(4, H, C, device=device)
    out = model(x4)
    model.losses(x4, y4, out)['total'].backward()
    opt.step()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        row['train_peak_mb_b4'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
    del model
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=list(PRESETS))
    p.add_argument('--horizons', nargs='+', type=int, default=None, help='default: every preset horizon')
    p.add_argument('--variants', nargs='+', default=list(VARIANTS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--dim', type=int, default=128, help='hidden dimension d of MoQS')
    p.add_argument('--out', default='')
    p.add_argument('--baselines', nargs='*', default=[], help='also measure these baselines (base_<name> or <name>, '
                   'e.g. base_k2vae base_duet_qh); needs their official code in baselines/official/')
    a = p.parse_args()
    device = torch.device(a.device)
    rows = []
    for name in a.datasets:
        C, L, horizons, chunk = PRESETS[name]
        for H in (a.horizons or horizons):
            for b in a.baselines:
                try:
                    row = measure_baseline(b, C, L, H, device)
                except Exception as e:
                    row = {'channels': C, 'context': L, 'horizon': H, 'variant': b, 'error': f'{type(e).__name__}: {e}'[:200]}
                row['dataset'] = name
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                rows.append(row)
                print(row, flush=True)
    for name in a.datasets:
        C, L, horizons, chunk = PRESETS[name]
        for H in (a.horizons or horizons):
            for variant in a.variants:
                torch.manual_seed(0)
                model = build(C, L, H, chunk, variant, a.dim).to(device)
                row = {'dataset': name, 'channels': C, 'context': L, 'horizon': H, 'variant': variant}
                try:
                    x1 = torch.randn(1, L, C, device=device)
                    rep = parameter_report(model, x1)
                    row.update(total_params=rep['total_params'], inference_params=rep['inference_params'], active_params=rep['active_params'])
                    model.eval()
                    flops = count_flops(lambda: model(x1))
                    row['gflops_per_window'] = round(flops / 1e9, 4) if flops is not None else None
                    row['infer_ms_b1'] = round(measure_latency(lambda: model(x1), device, 20, 5)['median_ms'], 2)
                    x32 = torch.randn(32, L, C, device=device)
                    row['infer_ms_b32'] = round(measure_latency(lambda: model(x32), device, 10, 3)['median_ms'], 2)
                    model.train()
                    opt = torch.optim.AdamW(model.parameters(), 1e-3)
                    x4, y4 = torch.randn(4, L, C, device=device), torch.randn(4, H, C, device=device)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    out = model(x4)
                    loss = model.losses(x4, y4, out, dist_weight=0., diffusion_weight=0., pattern_weight=0., kl_weight=0.)['total']
                    loss.backward()
                    opt.step()
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                        row['train_peak_mb_b4'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
                except torch.cuda.OutOfMemoryError:
                    row['error'] = 'out of memory'
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                rows.append(row)
                print(row, flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print('written', a.out)


if __name__ == '__main__':
    main()
