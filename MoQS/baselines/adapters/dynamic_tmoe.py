"""Dynamic TMoE (ICML 2026) with the shared 17-quantile head (+QH).

Official code: https://github.com/andone-07/Dynamic-TMoE  (baselines/official/Dynamic-TMoE)
The official encoder, temporal MoE layers, drift detector and RevIN are used
unchanged, including the per-batch drift check of exp_long_term_forecasting.py.
Only the projection head (D*P -> H) is replaced by D*P -> H*d plus the
quantile head, and the MSE loss by the pinball loss.  Defaults follow
scripts/ETTh1.sh of the official repository.
"""
import torch
from torch import nn

from baselines.common import Adapter, Options, QuantileHead, enter_official_repo, pinball

DEFAULTS = dict(d_model=128, dropout=0.2, patch_len=48, stride=12, num_temporal_moe_layers=2,
                num_experts=4, num_drift_experts=3, num_rnn_layers=1, top_k=2, cycle_length=24,
                channel_independence=0, use_relation_layer=1, enable_drift_detection=1,
                drift_window_size=5760, drift_history_size=20, drift_k_sigma=3.0,
                drift_pool_strategy='persistent', revin_affine=True, train_epochs=60,
                learning_rate=0.0012, finetune_patience=5)


class DynamicTMoEQH(Adapter):
    name = 'dynamic_tmoe_qh'
    source = 'https://github.com/andone-07/Dynamic-TMoE'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        enter_official_repo('Dynamic-TMoE')
        from models.Dynamic_TMoE import Model
        args = Options(task_name='long_term_forecast', seq_len=cfg.context, pred_len=cfg.horizon,
                       enc_in=cfg.channels, c_out=cfg.channels, **vars(o))
        self.net = Model(args)
        d = cfg.dim
        if self.net.channel_independence:
            self.net.projection_layers = nn.ModuleList(
                [nn.Linear(self.net.head_input_dim, cfg.horizon * d) for _ in range(cfg.channels)])
        else:
            self.net.projection_layer = nn.Linear(self.net.head_input_dim, cfg.horizon * d)
        self.head = QuantileHead(cfg, d)
        if self.net.drift_detection_enabled:
            self.net.enable_drift_detection(window_size=self.net.drift_window_size,
                                            history_size=self.net.drift_history_size,
                                            k_sigma=self.net.drift_k_sigma)

    def before_batch(self):
        # exp_long_term_forecasting.py: drift check before each training step
        net = self.net
        if net.drift_detection_enabled and net.temporal_moe_layers[0].drift_detector is not None:
            with torch.no_grad():
                if net.temporal_moe_layers[0].drift_detector.should_check_drift():
                    net.check_and_handle_drift(train_mode=True)

    def train(self, mode=True):
        super().train(mode)
        if not mode and self.net.drift_detection_enabled:
            # exp_long_term_forecasting.py test(): activate the drift expert pool for evaluation
            for layer in self.net.temporal_moe_layers:
                pool = getattr(layer, 'expert_pool', None)
                if pool is not None and hasattr(pool, 'expert_manager') and not pool.is_drift_pool_enabled():
                    pool.expert_manager.enable_drift_pool()
        return self

    def predict(self, x):
        """Official Model.forecast with the projection replaced (models/Dynamic_TMoE/model.py)."""
        net, cfg = self.net, self.cfg
        B, S, N = x.shape
        x_norm, means, stdev = net.revin_layer.normalize(x)
        enc_out, _ = net.patch_embedding(x_norm.permute(0, 2, 1))
        cycle = torch.zeros(B, dtype=torch.long, device=x.device)  # x_mark_enc is None in this protocol
        hidden = [None] * net.num_temporal_moe_layers
        start = net.global_patch_counter.item()
        BN, P = enc_out.shape[0], enc_out.shape[1]
        for i, layer in enumerate(net.temporal_moe_layers):
            enc_out, _ = layer(enc_out, hidden_state=hidden[i], batch_start_patch_idx=start, patch_cycle_indices=cycle)
        if net.training:
            net.global_patch_counter += BN * P
        P, D = enc_out.shape[1], enc_out.shape[2]
        flat = enc_out.view(B, N, P, D).reshape(B, N, P * D)
        if net.channel_independence:
            state = torch.stack([net.projection_layers[i](flat[:, i]) for i in range(N)], dim=1)
        else:
            state = net.projection_layer(flat)  # [B, N, H*d]
        state = state.reshape(B, N, cfg.horizon, cfg.dim).index_select(1, self.target_ids).permute(0, 2, 1, 3)
        q = self.head(state)  # in the (affine) RevIN space
        ids = self.target_ids
        if net.revin_layer.affine:
            gamma = net.revin_layer.gamma.index_select(0, ids).view(1, 1, -1, 1)
            beta = net.revin_layer.beta.index_select(0, ids).view(1, 1, -1, 1)
            q = (q - beta) / gamma
        return q * stdev.index_select(2, ids).unsqueeze(-1) + means.index_select(2, ids).unsqueeze(-1)

    def official_loss(self, x, y):
        return pinball(self.predict(x), y, self.taus)
