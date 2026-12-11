"""Time-MoE (ICLR 2025), fine-tuned, with the shared 17-quantile head (+QH).

Official code: https://github.com/Time-MoE/Time-MoE  (baselines/official/Time-MoE)
Weights: https://huggingface.co/Maple728/TimeMoE-50M (default) or TimeMoE-200M.
The official decoder-only sparse-MoE backbone time_moe.models.modeling_time_moe.TimeMoeModel
is loaded from the pretrained checkpoint and fine-tuned end to end, as in the
official fine-tuning entry main.py.  Each target column is a separate series,
normalised with its own context mean and standard deviation as in the
official README.  The official objective is the multi-resolution Huber loss of
the lm_heads plus router_aux_loss_factor * load_balancing_loss_func; +QH keeps
the load-balancing term and replaces the point heads and the Huber loss by a
linear map of the last hidden state to H*d followed by the shared quantile
head and the pinball loss.

`pretrained=False` builds a randomly initialised backbone from `config`
(used by the smoke test, which must run offline).  Only the backbone is used,
so the autoregressive generation mixin is replaced by an empty class; this
avoids the transformers-version-specific imports of ts_generation_mixin.py.
"""
import torch
from torch import nn

from baselines.common import (Adapter, Options, QuantileHead, enter_official_repo, namespace_package, pinball,
                               stub_module)

DEFAULTS = dict(model_path='Maple728/TimeMoE-50M', pretrained=True, config={}, eps=1e-5)


class TimeMoEQH(Adapter):
    name = 'time_moe_qh'
    source = 'https://github.com/Time-MoE/Time-MoE'

    def __init__(self, cfg, **overrides):
        super().__init__(cfg)
        o = Options.build(DEFAULTS, overrides)
        self.opt = o
        stubs = {'time_moe.models.ts_generation_mixin':
                 stub_module('time_moe.models.ts_generation_mixin', TSGenerationMixin=type('TSGenerationMixin', (), {}))}
        root = enter_official_repo('Time-MoE', stubs=stubs)
        namespace_package('time_moe', root / 'time_moe')
        namespace_package('time_moe.models', root / 'time_moe' / 'models')
        from time_moe.models.configuration_time_moe import TimeMoeConfig
        from time_moe.models.modeling_time_moe import TimeMoeForPrediction, load_balancing_loss_func
        self.balance_loss = load_balancing_loss_func
        if o.pretrained:
            full = TimeMoeForPrediction.from_pretrained(o.model_path, torch_dtype=torch.float32)
        else:
            full = TimeMoeForPrediction(TimeMoeConfig(**o.config))
        self.config = full.config
        self.backbone = full.model  # the lm_heads are not used under +QH
        if cfg.context > self.config.max_position_embeddings:
            raise ValueError(f'context {cfg.context} exceeds max_position_embeddings {self.config.max_position_embeddings}')
        self.to_state = nn.Linear(self.config.hidden_size, cfg.horizon * cfg.dim)
        self.head = QuantileHead(cfg, cfg.dim)

    def _forward(self, x):
        cfg, o = self.cfg, self.opt
        B, L, _ = x.shape
        series = self.targets(x).permute(0, 2, 1).reshape(-1, L)  # [B*Ct, L]
        mean = series.mean(dim=-1, keepdim=True)
        std = series.std(dim=-1, keepdim=True) + o.eps
        out = self.backbone(input_ids=((series - mean) / std).unsqueeze(-1), use_cache=False, return_dict=True)
        state = self.to_state(out.last_hidden_state[:, -1])  # [B*Ct, H*d]
        state = state.reshape(B, self.n_targets, cfg.horizon, cfg.dim).permute(0, 2, 1, 3)
        q = self.head(state)
        scale = std.reshape(B, 1, self.n_targets, 1)
        shift = mean.reshape(B, 1, self.n_targets, 1)
        return q * scale + shift, out.router_logits

    def predict(self, x):
        return self._forward(x)[0]

    def official_loss(self, x, y):
        q, router_logits = self._forward(x)
        loss = pinball(q, y, self.taus)
        c = self.config
        if c.apply_aux_loss and router_logits:
            aux = self.balance_loss(router_logits, top_k=c.num_experts_per_tok, num_experts=c.num_experts,
                                    attention_mask=None)
            loss = loss + c.router_aux_loss_factor * aux.to(loss.device)
        return loss
