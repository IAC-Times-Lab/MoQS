"""Name -> adapter class for every baseline that run.py can train and evaluate.

Adapters are imported lazily so that the dependencies of one baseline are not
needed to run another.
"""
import importlib

BASELINES = {
    # group: quantile and per-step distribution models
    'any_quantile': ('baselines.adapters.any_quantile', 'AnyQuantile'),
    'interpdn': ('baselines.adapters.interpdn', 'InterPDN'),
    'dln_sqr': ('baselines.adapters.dln_sqr', 'DLNSQR'),
    # group: generative / scenario models
    'mmpd': ('baselines.adapters.mmpd', 'MMPD'),
    'k2vae': ('baselines.adapters.k2vae', 'K2VAE'),
    'timeprism': ('baselines.adapters.timeprism', 'TimePrism'),
    'ppm': ('baselines.adapters.ppm', 'PPM'),
    'diffpts': ('baselines.adapters.diffpts', 'DiffPTS'),
    # group: mixture of experts (+QH)
    'dynamic_tmoe_qh': ('baselines.adapters.dynamic_tmoe', 'DynamicTMoEQH'),
    'tfps_qh': ('baselines.adapters.tfps', 'TFPSQH'),
    'duet_qh': ('baselines.adapters.duet', 'DUETQH'),
    'time_moe_qh': ('baselines.adapters.time_moe', 'TimeMoEQH'),
    # group: future-representation supervision (+QH)
    'timealign_qh': ('baselines.adapters.timealign', 'TimeAlignQH'),
    'latenttsf_qh': ('baselines.adapters.latenttsf', 'LatentTSFQH'),
    # plug-in experiment: point backbones with a per-step state head (+QH, or +QE with --plugin-head qe)
    'patchtst_qh': ('baselines.adapters.plugin_backbones', 'PatchTSTQH'),
    'itransformer_qh': ('baselines.adapters.plugin_backbones', 'ITransformerQH'),
    'dlinear_qh': ('baselines.adapters.plugin_backbones', 'DLinearQH'),
}


def build_baseline(name, cfg, options=None):
    if name not in BASELINES:
        raise ValueError(f'unknown baseline {name}; available: {sorted(BASELINES)}')
    module, cls = BASELINES[name]
    return getattr(importlib.import_module(module), cls)(cfg, **(options or {}))
