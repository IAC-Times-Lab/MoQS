"""Trainable components for task-conditioned time-series mixture of experts."""
import torch
from torch import nn
from torch.nn import functional as F

from moqs.losses import diversity_penalty, oracle_route_targets, relaxed_wta_loss  # noqa: F401  (re-exported)

class GatedExpert(nn.Module):
    def __init__(self, dim, expansion=4, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, dim * expansion * 2)
        self.down = nn.Linear(dim * expansion, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, dim=-1)
        return self.down(self.drop(F.silu(a) * b))

class FutureQuantileDecoder(nn.Module):
    def __init__(self, dim, levels, heads, dropout, mode="center"):
        super().__init__()
        if mode not in ("center", "lower"): raise ValueError("invalid quantile head mode")
        self.mode = mode
        self.register_buffer('levels', torch.as_tensor(levels, dtype=torch.float32))
        self.quantile_embed = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.context = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, state):
        # Separate quantile queries condition on the same predicted latent state.
        b, h, c, d = state.shape
        t = self.levels.to(state)
        emb = self.quantile_embed(torch.stack((t, torch.sin(torch.pi*t), torch.cos(torch.pi*t)), -1))
        tokens = state.reshape(b*h*c, 1, d) + emb.unsqueeze(0)
        attended = self.context(tokens, tokens, tokens, need_weights=False)[0]
        raw = self.out(self.norm(tokens + attended)).squeeze(-1).reshape(b,h,c,-1)
        if self.mode == "lower":
            return torch.cat((raw[...,:1],raw[...,:1]+F.softplus(raw[...,1:]).cumsum(-1)),dim=-1)
        m = int(torch.argmin((self.levels-.5).abs()))
        center = raw[...,m:m+1]
        left = center - torch.flip(torch.cumsum(torch.flip(F.softplus(raw[...,:m]),[-1]),-1),[-1])
        right = center + torch.cumsum(F.softplus(raw[...,m+1:]),-1)
        return torch.cat((left,center,right),dim=-1)


def monotone_from_raw(raw, median_index, mode="center"):
    """Map unconstrained scores [..., J] to J non-crossing quantiles.

    center: the median score is the anchor; the other levels are reached by
    cumulative positive (softplus) increments to the left and to the right.
    lower: the lowest level is the anchor and the others follow upwards.
    """
    if mode == "lower":
        return torch.cat((raw[..., :1], raw[..., :1] + F.softplus(raw[..., 1:]).cumsum(-1)), dim=-1)
    m = median_index
    center = raw[..., m:m+1]
    left = center - torch.flip(torch.cumsum(torch.flip(F.softplus(raw[..., :m]), [-1]), -1), [-1])
    right = center + torch.cumsum(F.softplus(raw[..., m+1:]), -1)
    return torch.cat((left, center, right), dim=-1)


class QuantileExpertDecoder(nn.Module):
    """Task-conditioned mixture of quantile-function experts around a shared median.

    For a future state s (one target, one step) and its task query q:
        m(s)          shared median,
        Delta_k(s)    expert k's median-anchored shape: Delta_k(0.5) = 0 and
                      non-decreasing in tau (softplus increments to both sides),
        w(s, q)       gate weights over the K experts, top-A sparse, renormalized,
        Q(tau)        = m(s) + sum_k w_k Delta_k(tau)  =  sum_k w_k (m(s) + Delta_k(tau)).
    The weights are a convex combination, so Q is a valid non-crossing
    quantile function with the shared median (Vincentization of the expert
    quantile functions), and by convexity of the pinball loss the mixture's loss
    never exceeds the w-weighted average of the experts' losses.
    routing: 'task' -> gate on [s; q], 'token' -> gate on [s; 0] (the task-specific state still carries the
    task), 'shared' -> gate on [mean over targets of s; 0] (task-agnostic, a state-only gate),
    'dense' -> all experts, gate on [s; q]; 'uniform' -> all experts with equal weights 1/K (no gate).
    dispatch: 'dense'  evaluates every expert and zeroes the unselected ones (reference path);
              'sparse' sends each (task, step) token only to its A selected experts
                       (per-expert gather -> MLP -> weighted scatter-add), so the expert
                       compute is A/K of the dense path.  Both give the same output and
                       the same gradients; only the cost differs.
    expansion: expert hidden width = expansion * dim.
    gate_grad: 'standard'          the gate learns from the prediction loss only through the renormalized
                                   weights of the A selected experts; with A = 1 that weight is always 1, so
                                   the gate receives no gradient from the prediction loss at all;
               'straight_through'  (training only) the forward pass is unchanged, the backward pass uses the
                                   full softmax over all K experts:  w = sg(w_topA) + p - sg(p).  The gate then
                                   receives dL/dp_k = <dL/dQ, Delta_k> for every expert, selected or not, i.e. the
                                   first-order change of the mixture loss when weight moves towards expert k
                                   (relative to the p-weighted average after the softmax Jacobian).  Requires
                                   all K experts in the training forward pass (dense path); the experts
                                   themselves still receive gradient only where they are selected.
    """

    def __init__(self, dim, levels, experts, active, always_on=0, routing="task", noise_std=0.0, dropout=0.1,
                 dispatch="dense", expansion=2, gate_grad="standard"):
        super().__init__()
        if dispatch not in ("dense", "sparse"): raise ValueError("dispatch must be dense or sparse")
        if gate_grad not in ("standard", "straight_through"): raise ValueError("gate_grad must be standard or straight_through")
        self.gate_grad = gate_grad
        if expansion < 1: raise ValueError("expansion must be positive")
        self.register_buffer('levels', torch.as_tensor(levels, dtype=torch.float32))
        self.median_index = int(torch.argmin((self.levels - .5).abs()))
        self.n_experts, self.active, self.always_on = experts, active, always_on
        self.routing, self.noise_std, self.dispatch = routing, noise_std, dispatch
        self.n_inc = n_inc = len(levels) - 1
        self.median = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.gate = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, experts))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, expansion * dim), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(expansion * dim, n_inc))
            for _ in range(experts)])

    def mix_increments(self, state, weights, mask, dispatch=None):
        """sum_k w_k softplus(f_k(s)) over the selected experts, shape [..., J-1]."""
        dispatch = dispatch or self.dispatch
        if dispatch == "dense" or self.routing in ("dense", "uniform"):
            raw = torch.stack([expert(state) for expert in self.experts], dim=-2)       # [..., K, J-1]
            return torch.einsum('...k,...kj->...j', weights, F.softplus(raw))
        lead = state.shape[:-1]
        flat = state.reshape(-1, state.size(-1))
        wf = weights.reshape(-1, self.n_experts)
        mf = mask.reshape(-1, self.n_experts) > 0
        inc = flat.new_zeros(flat.size(0), self.n_inc)
        for k, expert in enumerate(self.experts):
            idx = mf[:, k].nonzero(as_tuple=True)[0]
            if idx.numel():
                contrib = F.softplus(expert(flat.index_select(0, idx))) * wf.index_select(0, idx)[:, k:k + 1]
                inc = inc.index_add(0, idx, contrib)
        return inc.reshape(*lead, self.n_inc)

    def expert_parameters(self):
        """(parameters of one expert, parameters shared by every token: median + gate)."""
        per_expert = sum(p.numel() for p in self.experts[0].parameters())
        shared = sum(p.numel() for p in self.median.parameters()) + sum(p.numel() for p in self.gate.parameters())
        return per_expert, shared

    def assemble(self, center, inc):
        """Quantiles from the median [..., 1] and non-negative increments [..., J-1]."""
        m = self.median_index
        left = center - torch.flip(torch.cumsum(torch.flip(inc[..., :m], [-1]), -1), [-1])
        right = center + torch.cumsum(inc[..., m:], -1)
        return torch.cat((left, center, right), dim=-1)

    def expert_quantiles(self, state, center):
        """Quantile function of every expert on its own, m(s) + Delta_k(s): [..., K, J]."""
        inc = F.softplus(torch.stack([expert(state) for expert in self.experts], dim=-2))
        return self.assemble(center.unsqueeze(-2).expand(*inc.shape[:-1], 1), inc)

    def expert_shapes(self, state):
        """Median-anchored shape of every expert, Delta_k(s) with Delta_k(0.5) = 0: [..., K, J]."""
        inc = F.softplus(torch.stack([expert(state) for expert in self.experts], dim=-2))
        return self.assemble(inc.new_zeros(*inc.shape[:-1], 1), inc)

    def forward(self, state, query):
        from moqs.modules.expert_routing import route_experts
        q = query if self.routing in ("task", "dense") else torch.zeros_like(query)
        # 'shared': the gate sees only the task-agnostic state (mean over the targets at each step), so every
        # target of a window gets the same routing input - a state-only gate
        gate_state = state.mean(-2, keepdim=True).expand_as(state) if self.routing == "shared" else state
        if self.routing == "uniform":
            clean_logits = logits = state.new_zeros(*state.shape[:-1], self.n_experts)
            active = self.n_experts
            probs = weights = routed_prob = torch.full_like(logits, 1.0 / self.n_experts)
            mask = torch.ones_like(logits)
        else:
            clean_logits = logits = self.gate(torch.cat((gate_state, q), -1))
            if self.training and self.noise_std > 0 and self.routing != "dense":
                logits = logits + torch.randn_like(logits) * self.noise_std
            active = self.n_experts if self.routing == "dense" else self.active
            probs, mask, weights, routed_prob = route_experts(logits, active, self.always_on, renormalize=True)
        if self.gate_grad == "straight_through" and self.training and active < self.n_experts:
            st_weights = weights.detach() + probs - probs.detach()                      # same values, dense gate gradient
            inc = self.mix_increments(state, st_weights, torch.ones_like(mask), dispatch="dense")
        else:
            inc = self.mix_increments(state, weights, mask)                              # mixture of increments
        center = self.median(state)
        info = {'logits': logits, 'clean_logits': clean_logits, 'probs': probs, 'mask': mask, 'weights': weights,
                'routed_prob': routed_prob, 'active': active, 'center': center}
        return self.assemble(center, inc), info


def expert_shape_stats(shapes, mask=None):
    """Diversity of the K expert shapes at every token (diagnostics, no gradients needed).

    shapes [..., K, J] are Delta_k (zero at the median).  Per token, with w_k = Delta_k(tau_max) - Delta_k(tau_min)
    the outer width of expert k and wbar the mean of w_k over the K experts:
        pair_rel     mean over pairs i != j of mean_tau |Delta_i - Delta_j|, divided by wbar
                     (0 = identical experts; scale-free);
        selected_rel the same over pairs of the selected experts only (NaN-free: tokens with < 2 selected are skipped);
        shape_cos    mean pairwise cosine of the shape vectors (1 = same shape up to a width factor,
                     so it isolates skew/tail differences from width differences).
    Returns flattened per-token tensors and the per-token widths [N, K].
    """
    K, J = shapes.shape[-2:]
    s = shapes.reshape(-1, K, J)
    width = s[..., -1] - s[..., 0]
    scale = width.mean(-1).clamp_min(1e-8)
    off = ~torch.eye(K, dtype=torch.bool, device=s.device)
    d = torch.cdist(s, s, p=1) / J                                               # [N, K, K] mean |Delta_i - Delta_j|
    pair_rel = (d * off).sum((-1, -2)) / (K * (K - 1)) / scale
    u = F.normalize(s, dim=-1)
    shape_cos = ((u @ u.transpose(-1, -2)) * off).sum((-1, -2)) / (K * (K - 1))
    out = {'pair_rel': pair_rel, 'shape_cos': shape_cos, 'width': width}
    if mask is not None:
        m = (mask.reshape(-1, K) > 0).float()
        pairs = m[:, :, None] * m[:, None, :] * off
        n_pairs = pairs.sum((-1, -2))
        valid = n_pairs > 0
        out['selected_rel'] = ((d * pairs).sum((-1, -2))[valid] / n_pairs[valid] / scale[valid])
    return out


class SegmentQuantileHead(nn.Module):
    """Segment-specific output heads (TimeMosaic-style control, no experts).

    The horizon is split into segments of `group_size` steps; every segment has
    its own linear map from the future state to the J quantile scores, followed
    by the same monotone construction as the shared decoder.
    """

    def __init__(self, dim, levels, horizon, group_size, mode="center"):
        super().__init__()
        segments = -(-horizon // group_size)
        self.register_buffer('levels', torch.as_tensor(levels, dtype=torch.float32))
        self.register_buffer('segment', torch.arange(horizon) // group_size)
        self.median_index = int(torch.argmin((self.levels - .5).abs()))
        self.mode = mode
        self.norm = nn.LayerNorm(dim)
        self.weight = nn.Parameter(torch.randn(segments, dim, len(levels)) * dim ** -.5)
        self.bias = nn.Parameter(torch.zeros(segments, len(levels)))

    def forward(self, state):
        s = self.norm(state)
        raw = torch.einsum('bhcd,hdj->bhcj', s, self.weight[self.segment]) + self.bias[self.segment][None, :, None, :]
        return monotone_from_raw(raw, self.median_index, self.mode)


class LatentRollout(nn.Module):
    """Multi-step latent rollout of the future state (optional, state_mode='rollout').

    u_h is the one-shot (parallel) future state of step h and e_h the step embedding.
    Starting from the target's history summary, the state is rolled forward one step at a time:
        s_0 = N(A(history)),   s_h = T(s_{h-1}, u_h, e_h) = N(s_{h-1} + f([s_{h-1}; u_h; e_h])),
    with N a LayerNorm, so every rolled state lives in the same normalized space as the
    causal reference states z^ref.  The decoder reads s_1..s_H.

    overshoot(): latent multi-step consistency, used only in training.  T is run j = 1..k
    steps from every reference state z^ref_i and the result is pulled towards z^ref_{i+j}:
        L_roll = (1/k) sum_j SmoothL1(T^j(z^ref_i), sg(z^ref_{i+j})),
    so T is trained as a k-step dynamics model of the reference latents rather than only
    one step at a time.  At inference only the history and the one-shot states are used.
    """

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.init = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.step = nn.Sequential(nn.LayerNorm(3 * dim), nn.Linear(3 * dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * dim, dim))
        self.norm = nn.LayerNorm(dim)

    def transition(self, s, u, e):
        return self.norm(s + self.step(torch.cat((s, u, e.expand_as(s)), -1)))

    def forward(self, start, u, e):
        # start [B, Ct, D] history summary; u [B, H, Ct, D] one-shot states; e [H, D] step embeddings
        s = self.norm(self.init(start))
        states = []
        for h in range(u.size(1)):
            s = self.transition(s, u[:, h], e[h])
            states.append(s)
        return torch.stack(states, 1)

    def overshoot(self, ref, u, e, steps):
        H = ref.size(1)
        k = min(steps, H - 1)
        if k < 1:
            return ref.new_zeros(())
        ref = ref.detach()
        s = ref[:, :H - k]
        loss = ref.new_zeros(())
        for j in range(1, k + 1):
            s = self.transition(s, u[:, j:H - k + j], e[j:H - k + j][None, :, None, :])
            loss = loss + F.smooth_l1_loss(s, ref[:, j:H - k + j])
        return loss / k
