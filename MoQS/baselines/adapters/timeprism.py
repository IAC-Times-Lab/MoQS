"""TimePrism (ICLR 2026): scenario-probability forecasting.

Official code: https://github.com/Fifthky/TimePrism  (baselines/official/TimePrism)
The core network TimePrismCore (tsExperiments/models/project_models/TimePrism/
timePrism_network.py) and its relaxed winner-takes-all + score loss are used
unchanged.  The GluonTS wrapper TimePrismNetwork is replaced by the same steps
in plain PyTorch: mean-absolute scaling of the context (scaler_type 'mean'),
normalised targets for the loss and denormalised hypotheses at evaluation.
The 17 quantiles are read exactly from the N*K weighted scenarios returned by
forward_for_evaluation.  Defaults follow configs/model/timePrism.yaml.
"""
import logging

import torch

from baselines.common import (Adapter, Options, discrete_quantiles, enter_official_repo,
                               namespace_package, stub_module)

DEFAULTS = dict(num_hypotheses=16, wta_mode='relaxed-wta', wta_epsilon=0.01, score_loss_lambda=1.0,
                decomp_kernel_size=7, interaction_rank=4, embedding_dimension=0, minimum_scale=1e-10)


def _validated(*args, **kwargs):
    return lambda fn: fn


class _RankedLogger(logging.LoggerAdapter):
    def __init__(self, name, rank_zero_only=True):
        super().__init__(logging.getLogger(name), {})


class TimePrism(Adapter):
    name = 'timeprism'
    source = 'https://github.com/Fifthky/TimePrism'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        stubs = {
            'gluonts': stub_module('gluonts'),
            'gluonts.core': stub_module('gluonts.core'),
            'gluonts.core.component': stub_module('gluonts.core.component', validated=_validated),
            'tsExperiments.data_and_transformation': stub_module(
                'tsExperiments.data_and_transformation', MeanScaler=None, NOPScaler=None,
                MeanStdScaler=None, CenteredMeanScaler=None),
            'utils': stub_module('utils', RankedLogger=_RankedLogger),
        }
        root = enter_official_repo('TimePrism', stubs=stubs)
        for pkg in ('tsExperiments', 'tsExperiments.models', 'tsExperiments.models.project_models',
                    'tsExperiments.models.project_models.TimePrism'):
            namespace_package(pkg, root.joinpath(*pkg.split('.')))
        from tsExperiments.models.project_models.TimePrism.timePrism_network import TimePrismCore
        args = Options(seq_len=cfg.context, pred_len=cfg.horizon, enc_in=self.n_targets,
                       num_hypotheses=o.num_hypotheses, individual=False, decomp_kernel_size=o.decomp_kernel_size,
                       wta_mode_params={'mode': o.wta_mode, 'epsilon': o.wta_epsilon, 'temperature_ini': 1.0},
                       score_loss_lambda=o.score_loss_lambda, num_feat_dynamic_real=0, use_dynamic_features=False,
                       interaction_rank=o.interaction_rank, embedding_dimension=o.embedding_dimension)
        self.net = TimePrismCore(args)

    def _scale(self, x):
        # GluonTS MeanScaler (time-first): mean |x| per series, batch mean for all-zero series
        s = x.abs().mean(1, keepdim=True)
        fallback = s.sum(0, keepdim=True) / (s > 0).sum(0, keepdim=True).clamp_min(1)
        s = torch.where(s > 0, s, fallback)
        return s.clamp_min(self.opt.minimum_scale)

    def _kwargs(self, x):
        B = x.shape[0]
        ind = torch.arange(self.n_targets, device=x.device).expand(B, -1)
        return dict(time_feat=x.new_zeros(B, x.shape[1], 1), target_dimension_indicator=ind)

    def official_loss(self, x, y):
        xt = self.targets(x)
        scale = self._scale(xt)
        self.net(xt / scale, **self._kwargs(xt))
        return self.net.get_loss(y / scale)

    def predict(self, x):
        xt = self.targets(x)
        scale = self._scale(xt)
        hyp, prob = self.net.forward_for_evaluation(xt / scale, **self._kwargs(xt))  # [B, NK, H, C], [B, NK, C]
        hyp = hyp * scale.unsqueeze(1)
        values = hyp.permute(0, 2, 3, 1)  # [B, H, C, NK]
        probs = prob.permute(0, 2, 1).unsqueeze(1).expand_as(values)
        return discrete_quantiles(values, probs, self.taus)
