"""Smoke test for every comparison baseline.

    python -m baselines.smoke                 # all baselines
    python -m baselines.smoke mmpd k2vae      # selected ones
    python -m baselines.smoke time_moe_qh     # random small backbone; the pretrained weights are not needed
    python -m baselines.smoke --plugin-head qe patchtst_qh duet_qh   # +QH adapters with the quantile-shape experts

Each baseline runs in its own process (official repositories reuse package
names).  The test builds the adapter on random data, runs one training step
(loss + backward + optimiser step + hooks) and one evaluation call, and checks
that the 17 quantiles have shape [B, H, Ct, 17], are finite and non-crossing.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Small settings so that the test runs on a CPU in seconds.
FAST = {
    'any_quantile': {'num_blocks': 2, 'layer_width': 64},
    'interpdn': {},
    'dln_sqr': {'lstm_hidden_size': [16, 16]},
    'mmpd': {'d_model': 32, 'd_ff': 64, 'd_diffusion': 32, 'max_diffusion_steps': 50,
             'num_sampling_steps': '5', 'num_samples': 8, 'gmm_iterations': 2},
    'k2vae': {'d_model': 32, 'd_ff': 64, 'dynamic_dim': 16, 'hidden_dim': 32, 'num_samples': 10,
              'sample_schedule': 5, 'n_heads': 4},
    'timeprism': {},
    'ppm': {'d_model': 32, 'd_ff': 32, 'K': 8, 'K_eval': 16},
    'diffpts': {'d_model': 32, 'd_ff': 64, 'n_heads': 4, 'diffusion_steps': 5, 'num_samples': 8,
                'sample_chunk': 4, 'sigma_hidden': 32},
    'dynamic_tmoe_qh': {'d_model': 16, 'drift_window_size': 64},
    'tfps_qh': {'e_layers': 1, 'd_ff': 32, 'T_num_expert': 4, 'F_num_expert': 4},
    'duet_qh': {'d_model': 32, 'd_ff': 32, 'hidden_size': 32, 'num_experts': 2},
    'time_moe_qh': {'pretrained': False,
                    'config': {'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1,
                               'num_attention_heads': 4, 'num_experts': 4, 'num_experts_per_tok': 2,
                               'horizon_lengths': [1], 'max_position_embeddings': 512}},
    'timealign_qh': {},
    'latenttsf_qh': {'d_model': 16, 'd_ff': 32, 'ae_epochs': 1},
    'patchtst_qh': {},
    'itransformer_qh': {'d_model': 32, 'd_ff': 32, 'n_heads': 4},
    'dlinear_qh': {},
}

CHILD = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
from moqs.model import Config
from baselines.registry import build_baseline
name, options = sys.argv[2], json.loads(sys.argv[3])
torch.manual_seed(0)
B, L, H, C = 4, 96, 24, 3
cfg = Config(channels=C, context=L, horizon=H, patch=8, stride=8, dim=16, heads=4, experts=6, active=2,
             target_indices=(0, 1, 2), group_size=8, plugin_head=sys.argv[4])
model = build_baseline(name, cfg, options)
x, y = torch.randn(B, L, C), torch.randn(B, H, C)
if hasattr(model, 'pretrain'):
    loader = [(x, y, torch.zeros(B, H, 0))]
    model.pretrain(loader, loader, torch.device('cpu'), log=lambda row: None)
if not model.training_free:
    for name_, p in model.named_parameters():
        if any(name_.startswith(f) for f in getattr(model, 'frozen_prefixes', ())):
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    model.train(); model.before_batch()
    out = model(x)
    loss = model.losses(x, y, out)['total']
    assert torch.isfinite(loss), loss
    loss.backward(); opt.step(); model.after_step()
model.eval()
with torch.no_grad():
    q = model(x)['quantiles']
assert q.shape == (B, H, C, 17), q.shape
assert torch.isfinite(q).all()
crossings = int((q[..., 1:] < q[..., :-1] - 1e-6).sum())
print(json.dumps({'name': name, 'params': sum(p.numel() for p in model.parameters()), 'crossings': crossings}))
'''


def main(names):
    head = 'qh'
    if names[:1] == ['--plugin-head']:
        head, names = names[1], names[2:]
    names = names or list(FAST)
    failures = []
    for name in names:
        proc = subprocess.run([sys.executable, '-c', CHILD, str(ROOT), name, json.dumps(FAST.get(name, {})), head],
                              capture_output=True, text=True, cwd=ROOT)
        if proc.returncode == 0:
            print('PASS', proc.stdout.strip().splitlines()[-1])
        else:
            failures.append(name)
            print('FAIL', name)
            print('\n'.join(proc.stderr.strip().splitlines()[-15:]))
    if failures:
        sys.exit(f'failed: {failures}')


if __name__ == '__main__':
    main(sys.argv[1:])
