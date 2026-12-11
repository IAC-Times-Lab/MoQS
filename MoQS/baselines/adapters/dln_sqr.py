"""DLN-SQR (AAAI 2026): LSTM embedding + deep lattice network, monotone in the quantile level.

Official code: https://github.com/Coopez/CDF-Forecasts-with-DLNs  (baselines/official/CDF-Forecasts-with-DLNs/code)
Built as in models/builder.py with input_model='lstm' and output_model='lattice_linear',
lattice features from utils/helper_func.return_features, the training loop of
training/train_loop.py (one random level per sample, pinball loss, then
apply_constraints after every optimiser step) and 17 queried levels at
evaluation.  The official data are min-max scaled to [0, 1], the range the
lattice calibrators expect; here each window is min-max scaled with the range of
its own history (with a margin) and mapped back afterwards.  All input columns
feed the LSTM; the output layer emits H x C_tar values.
"""
import numpy as np
import torch

from baselines.common import Adapter, Options, enter_official_repo, pinball

DEFAULTS = dict(lstm_hidden_size=(128, 128), lattice_num_layers=1, lattice_dim_input=2,
                lattice_num_keypoints=21, lattice_calibration_num_keypoints=61,
                lattice_calibration_num_keypoints_quantile=11, lattice_donwsampled_dim=13,
                lattice_quantile='all', lattice_out_calibration_num_keypoints=21, range_margin=0.5)


class DLNSQR(Adapter):
    name = 'dln_sqr'
    source = 'https://github.com/Coopez/CDF-Forecasts-with-DLNs'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        o.lstm_hidden_size = list(o.lstm_hidden_size)
        self.opt = o
        enter_official_repo('CDF-Forecasts-with-DLNs/code')
        from pytorch_lattice.enums import Monotonicity
        from pytorch_lattice.models.features import NumericalFeature
        from models.LSTM import LSTM
        from models.Calibrated_lattice_model import CalibratedLatticeModel
        hidden = o.lstm_hidden_size[-1]
        # utils/helper_func.return_features with data=None (random calibrator initialisation)
        n_init = 1000
        data = np.random.uniform(0, 1, (n_init, hidden))
        quantiles = np.random.uniform(0, 1, (n_init, 1))
        features = [NumericalFeature(f'feature_{i}', data[:, i], num_keypoints=o.lattice_calibration_num_keypoints)
                    for i in range(hidden)]
        features.append(NumericalFeature('quantiles_0', quantiles[:, 0],
                                         num_keypoints=o.lattice_calibration_num_keypoints_quantile,
                                         monotonicity=Monotonicity.INCREASING))
        self.embed = LSTM(input_size=cfg.channels, hidden_size=o.lstm_hidden_size,
                          num_layers=len(o.lstm_hidden_size), window_size=cfg.context)
        self.lattice = CalibratedLatticeModel(
            features=features, output_min=0, output_max=1, num_layers=o.lattice_num_layers,
            input_dim_per_lattice=o.lattice_dim_input, output_size=cfg.horizon * self.n_targets,
            lattice_keypoints=o.lattice_num_keypoints,
            output_calibration_num_keypoints=o.lattice_out_calibration_num_keypoints,
            model_type='lattice_linear', input_dim=hidden, downsampled_input_dim=o.lattice_donwsampled_dim,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), quantile_distribution=o.lattice_quantile)

    def _range(self, x):
        h = self.targets(x)
        lo, hi = h.min(1, keepdim=True)[0], h.max(1, keepdim=True)[0]
        pad = (hi - lo).clamp_min(1e-3) * self.opt.range_margin
        return lo - pad, (hi - lo) + 2 * pad  # [B, 1, Ct]

    def _decode(self, emb, tau):
        out = self.lattice(torch.cat([emb, tau], dim=-1))  # [B, H*Ct]
        return out.reshape(emb.shape[0], self.cfg.horizon, self.n_targets)

    def predict(self, x):
        lo, span = self._range(x)
        emb = self.embed(x)
        qs = [self._decode(emb, t.expand(x.shape[0], 1)) for t in self.taus.view(-1, 1)]
        return torch.stack(qs, -1) * span.unsqueeze(-1) + lo.unsqueeze(-1)

    def official_loss(self, x, y):
        lo, span = self._range(x)
        tau = torch.rand(x.shape[0], 1, device=x.device)
        pred = self._decode(self.embed(x), tau)
        y01 = (y - lo) / span
        return pinball(pred.unsqueeze(-1), y01, tau.view(-1, 1, 1, 1))

    def after_step(self):
        self.lattice.apply_constraints()
