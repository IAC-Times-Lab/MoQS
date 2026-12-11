"""Task-conditioned experts for latent multi-quantile forecasting.

moe_site selects where the experts act:
  encoder  experts correct the history tokens per task before task aggregation;
  decoder  experts are median-anchored quantile-function shapes mixed per (task, step) (MoQS);
  none     no experts: task aggregation plus a shared (or segment-specific) decoder.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from moqs.modules.distribution_features import PatchDistributionEncoder
from moqs.modules.research_layers import GatedExpert, FutureQuantileDecoder, QuantileExpertDecoder, SegmentQuantileHead, LatentRollout, expert_shape_stats
from moqs.losses import pinball_loss, future_state_losses, representation_regularization, oracle_route_targets, oracle_route_loss, diversity_penalty, relaxed_wta_loss
from moqs.modules.pattern_mixture import HistoricalPatternMixture
from moqs.modules.temporal_context import MultiScaleContext
from moqs.modules.channel_groups import ChannelGroupBlock
from moqs.modules.future_state import FutureHistoryCrossAttention
from moqs.modules.probabilistic_aux import InterleavedDistributionAux, NeighborDenoisingAux
from moqs.utils.quantile_config import MAIN17, parse_quantiles
from moqs.modules.expert_routing import route_experts

@dataclass
class Config:
    channels: int
    context: int = 96
    horizon: int = 24
    patch: int = 8
    stride: int = 4
    dim: int = 48
    experts: int = 6
    active: int = 2
    always_on: int = 0
    group_size: int = 8
    quantiles: tuple = MAIN17
    target_indices: tuple = ()
    heads: int = 4
    dropout: float = .1
    history_temporal: bool = True
    variable_attention: bool = True
    future_attention: bool = True
    routing: str = 'task'
    router_noise_std: float = 0.0
    quantile_head: str = 'center'
    target_chunk: int = 8
    state_mode: str = 'parallel'
    future_cov_dim: int = 0
    distribution_features: bool = True
    local_norm: bool = False
    local_scale_floor: float = .1
    advanced_head: bool = True
    pattern_mixture: bool = True
    pattern_vae: bool = True
    mixture_components: int = 4
    mixture_em_steps: int = 5
    drift_window: int = 9
    multi_scale: bool = True
    temporal_kernels: tuple = (3, 5, 9)
    target_context: bool = True
    channel_mode: str = "group"
    channel_group_width: int = 4
    channel_group_stride: int = 2
    future_cross: bool = True
    reference_mode: str = "causal"
    distribution_bins: int = 21
    diffusion_steps: int = 50
    diffusion_patch: int = 4
    moe_site: str = "encoder"
    renorm_topk: bool = False
    segment_prompt: bool = False
    prompt_len: int = 4
    dispatch: str = "dense"
    expert_expansion: int = 2
    rollout_steps: int = 4
    gate_grad: str = "standard"
    plugin_head: str = "qh"
    def __post_init__(self):
        self.quantiles=parse_quantiles(self.quantiles); self.target_indices=tuple(self.target_indices) or tuple(range(self.channels)); self.temporal_kernels=tuple(self.temporal_kernels)
        if not (self.context>=self.patch>0 and self.stride>0 and self.channels>0 and self.horizon>0 and 0<self.active<=self.experts and self.group_size>0 and self.target_chunk>0): raise ValueError('Invalid dimensions or expert configuration')
        if self.dim%self.heads: raise ValueError('dim must be divisible by heads')
        if any(i<0 or i>=self.channels for i in self.target_indices) or len(set(self.target_indices))!=len(self.target_indices): raise ValueError('invalid target_indices')
        if not all(0<q<1 for q in self.quantiles) or not all(a<b for a,b in zip(self.quantiles,self.quantiles[1:])) or .5 not in self.quantiles: raise ValueError('sorted unique quantiles in (0,1), including 0.5, required')
        if self.routing not in ('task','token','dense','shared','uniform'): raise ValueError('invalid routing')
        if self.routing=='uniform' and self.moe_site!='decoder': raise ValueError('routing uniform (equal-weight average of all experts) is defined for the decoder experts')
        if self.routing=='shared' and self.moe_site!='decoder': raise ValueError('routing shared (task-agnostic gate) is defined for the decoder experts')
        effective_active=self.experts if self.routing in ('dense','uniform') else self.active
        if not (0<=self.always_on<effective_active): raise ValueError('require 0 <= always_on < effective active expert count')
        if self.router_noise_std < 0 or not math.isfinite(self.router_noise_std):raise ValueError('invalid router noise')
        if self.quantile_head not in ('center','lower'): raise ValueError('invalid quantile_head')
        if self.state_mode not in ('parallel','recurrent','rollout') or self.future_cov_dim < 0: raise ValueError('invalid state mode or future covariate dimension')
        if self.local_scale_floor < 0: raise ValueError('local_scale_floor must be nonnegative')
        if self.channel_mode not in ('group','full') or self.reference_mode not in ('causal','local'):raise ValueError('invalid channel/reference mode')
        if not (0<self.channel_group_stride<=self.channel_group_width):raise ValueError('channel group stride must be between 1 and width')
        if self.moe_site not in ('encoder','decoder','none'):raise ValueError('moe_site must be encoder, decoder or none')
        if self.moe_site=='decoder' and self.quantile_head!='center':raise ValueError('decoder experts are anchored at the median (quantile_head=center)')
        if self.segment_prompt and self.moe_site=='decoder':raise ValueError('segment prompts are a control for the decoder experts; use moe_site encoder or none')
        if self.segment_prompt and (self.state_mode=='recurrent' or not self.future_attention):raise ValueError('segment prompts act inside the parallel future mixer (state_mode parallel or rollout, future_attention on)')
        if self.prompt_len<1:raise ValueError('prompt_len must be positive')
        if self.dispatch not in ('dense','sparse') or self.expert_expansion<1:raise ValueError('dispatch must be dense or sparse, expert_expansion positive')
        if self.state_mode=='rollout' and self.rollout_steps<1:raise ValueError('rollout_steps must be positive')
        if self.gate_grad not in ('standard','straight_through'):raise ValueError('gate_grad must be standard or straight_through')
        if self.plugin_head not in ('qh','qe'):raise ValueError('plugin_head must be qh (shared quantile head) or qe (decoder-side quantile-function experts)')

class AttnBlock(nn.Module):
    def __init__(self,d,heads,drop):
        super().__init__(); self.ln1=nn.LayerNorm(d); self.a=nn.MultiheadAttention(d,heads,dropout=drop,batch_first=True); self.ln2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(drop),nn.Linear(d*2,d));self.drop=nn.Dropout(drop)
    def forward(self,x,attn_mask=None,prefix=None):
        # prefix [P, d]: extra key/value tokens (segment prompts), visible as allowed by attn_mask
        z=self.ln1(x);kv=z if prefix is None else torch.cat((prefix.unsqueeze(0).expand(x.size(0),-1,-1),z),1)
        x=x+self.drop(self.a(z,kv,kv,attn_mask=attn_mask,need_weights=False)[0]);return x+self.drop(self.ff(self.ln2(x)))

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.dim;C=cfg.channels;G=math.ceil(cfg.horizon/cfg.group_size);N=1+(cfg.context-cfg.patch)//cfg.stride
        self.patch_proj=nn.Linear(cfg.patch,d); self.channel_emb=nn.Embedding(C,d); self.pos=nn.Parameter(torch.randn(1,N,1,d)*.02)
        self.distribution_encoder=PatchDistributionEncoder(d)
        self.pattern=HistoricalPatternMixture(d,cfg.mixture_components,cfg.drift_window,cfg.mixture_em_steps,cfg.heads,cfg.dropout,variational=cfg.pattern_vae) if cfg.pattern_mixture else None
        self.local=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.multi_scale=MultiScaleContext(d,cfg.temporal_kernels,cfg.dropout) if cfg.multi_scale else None
        self.temporal=AttnBlock(d,cfg.heads,cfg.dropout);self.variable=AttnBlock(d,cfg.heads,cfg.dropout)
        self.group_channel=ChannelGroupBlock(C,d,cfg.heads,cfg.channel_group_width,cfg.channel_group_stride,cfg.dropout) if cfg.channel_mode=="group" else None
        self.group_emb=nn.Embedding(G,d);self.horizon_emb=nn.Embedding(cfg.horizon,d)
        self.query=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,d));self.qproj=nn.Linear(d,d,bias=False);self.kproj=nn.Linear(d,d,bias=False)
        if cfg.moe_site=='encoder':
            self.gate=nn.Sequential(nn.Linear(2*d+1,d),nn.GELU(),nn.Linear(d,cfg.experts))
            self.experts=nn.ModuleList([GatedExpert(d, expansion=4, dropout=cfg.dropout) for _ in range(cfg.experts)])
        self.segment_prompt=nn.Parameter(torch.randn(G*cfg.prompt_len,d)*.02) if cfg.segment_prompt else None
        self.future=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d));self.future_mixer=AttnBlock(d,cfg.heads,cfg.dropout)
        self.reference_norm=nn.LayerNorm(d)
        self.transition=nn.GRUCell(d,d)
        self.rollout=LatentRollout(d,cfg.dropout) if cfg.state_mode=='rollout' else None
        self.cross_history=FutureHistoryCrossAttention(d,cfg.heads,cfg.dropout) if cfg.future_cross else None
        self.distribution_aux=InterleavedDistributionAux(d,cfg.distribution_bins)
        self.diffusion_aux=NeighborDenoisingAux(d,cfg.diffusion_steps,cfg.diffusion_patch)
        self.cov_proj=nn.Linear(cfg.future_cov_dim,d) if cfg.future_cov_dim else None
        if cfg.moe_site=='decoder':
            self.head=QuantileExpertDecoder(d,cfg.quantiles,cfg.experts,cfg.active,cfg.always_on,cfg.routing,cfg.router_noise_std,cfg.dropout,cfg.dispatch,cfg.expert_expansion,cfg.gate_grad)
        elif cfg.segment_prompt:
            self.head=SegmentQuantileHead(d,cfg.quantiles,cfg.horizon,cfg.group_size,cfg.quantile_head)
        else:
            self.head=FutureQuantileDecoder(d,cfg.quantiles,cfg.heads,cfg.dropout,cfg.quantile_head) if cfg.advanced_head else nn.Linear(d,len(cfg.quantiles))
        self.reconstruct=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1));self.register_buffer('taus',torch.tensor(cfg.quantiles));self.register_buffer('target_ids',torch.tensor(cfg.target_indices,dtype=torch.long))
    def encode(self,x,return_aux=False):
        c=self.cfg; patches=x.unfold(1,c.patch,c.stride); z=self.patch_proj(patches)+self.channel_emb.weight[None,None,:,:]+self.pos
        if c.distribution_features: z=z+self.distribution_encoder(patches)
        z=z+self.local(z);B,N,C,D=z.shape
        aux={}
        if self.pattern is not None: z,aux=self.pattern(x,z,c.patch,c.stride)
        if self.multi_scale is not None: z=self.multi_scale(z)
        if c.history_temporal:
            z=self.temporal(z.permute(0,2,1,3).reshape(B*C,N,D)).reshape(B,C,N,D).permute(0,2,1,3)
        if c.variable_attention:
            z=self.group_channel(z) if self.group_channel is not None else self.variable(z.reshape(B*N,C,D)).reshape(B,N,C,D)
        return (z,aux) if return_aux else z
    def quantile_decode(self,z):
        if self.cfg.advanced_head or self.cfg.segment_prompt: return self.head(z)
        raw=self.head(z);m=self.cfg.quantiles.index(.5)
        if self.cfg.quantile_head=='lower': return torch.cat((raw[...,:1],raw[...,:1]+F.softplus(raw[...,1:]).cumsum(-1)),dim=-1)
        center=raw[...,m:m+1]; down=F.softplus(raw[...,:m]);up=F.softplus(raw[...,m+1:]);left=center-torch.flip(torch.cumsum(torch.flip(down,[-1]),-1),[-1]);right=center+torch.cumsum(up,-1)
        return torch.cat((left,center,right),-1)
    def forward(self,x,future_cov=None):
        c=self.cfg;B,L,C=x.shape
        if (L,C)!=(c.context,c.channels):raise ValueError(f'expected [B,{c.context},{c.channels}], got {tuple(x.shape)}')
        if c.local_norm:
            loc=x.mean(dim=1,keepdim=True).detach();scale=torch.sqrt(x.var(dim=1,keepdim=True,unbiased=False)+1e-5).clamp_min(c.local_scale_floor).detach()
            x=(x-loc)/scale
        else:
            loc=scale=None
        z,pattern_aux=self.encode(x,return_aux=True);B,N,C,D=z.shape
        target_history=z.mean(1).index_select(1,self.target_ids)
        z=z.reshape(B,N*C,D);T=z.size(1);G=math.ceil(c.horizon/c.group_size)
        group=self.group_emb.weight; summary=z.mean(1); target=self.channel_emb(self.target_ids);outs=[];loads=[];routed_loads=[];imps=[];task_loads=[];signatures=[];queries=[];zs=[];entropies=[]
        for start in range(0,target.size(0),c.target_chunk):
            ids=target[start:start+c.target_chunk]; nc=ids.size(0)
            target_ctx=target_history[:,start:start+nc] if c.target_context else torch.zeros_like(target_history[:,start:start+nc])
            q=self.query(torch.cat((group[None,:,None,:].expand(B,G,nc,D),ids[None,None,:,:].expand(B,G,nc,D),summary[:,None,None,:].expand(B,G,nc,D),target_ctx[:,None,:,:].expand(B,G,nc,D)),-1))
            rel=torch.einsum('bgcd,btd->bgct',self.qproj(q),self.kproj(z))/math.sqrt(D); beta=rel.softmax(-1); queries.append(q)
            gi=torch.arange(c.horizon,device=x.device)//c.group_size;h=self.horizon_emb.weight[None,:,None,:].expand(B,-1,nc,-1)
            if c.moe_site!='encoder':
                pooled=torch.einsum('bgct,btd->bgcd',beta,z)
                state=self.future(torch.cat((pooled[:,gi],q[:,gi],h),-1))
                if self.cross_history is not None:state=self.cross_history(state,z)
                outs.append(state);continue
            zexp=z[:,None,None,:,:].expand(B,G,nc,T,D);qexp=q[:,:,:,None,:].expand_as(zexp)
            gate_q=qexp if c.routing=='task' else torch.zeros_like(qexp);gate_rel=rel.unsqueeze(-1) if c.routing=='task' else torch.zeros_like(rel.unsqueeze(-1))
            logits=self.gate(torch.cat((zexp,gate_q,gate_rel),-1))
            route_logits=logits+torch.randn_like(logits)*c.router_noise_std if self.training and c.router_noise_std>0 and c.routing!='dense' else logits
            active=c.experts if c.routing=='dense' else c.active
            prob,mask,weights,routed_prob=route_experts(route_logits,active,c.always_on,renormalize=c.renorm_topk)
            signatures.append(prob.mean(dim=3));zs.append(torch.logsumexp(logits,-1).square().mean());entropies.append(-(prob*prob.clamp_min(1e-12).log()).sum(-1).mean())
            flat=zexp.reshape(-1,D);wf=weights.reshape(-1,c.experts);mf=mask.reshape(-1,c.experts);update=torch.zeros_like(flat)
            for k,expert in enumerate(self.experts):
                chosen=mf[:,k].nonzero(as_tuple=True)[0]
                if chosen.numel(): update=update.index_add(0,chosen,expert(flat.index_select(0,chosen))*wf[chosen,k,None])
            pooled=(beta[...,None]*(zexp+update.reshape(B,G,nc,T,D))).sum(-2)
            state=self.future(torch.cat((pooled[:,gi],q[:,gi],h),-1))
            if self.cross_history is not None:state=self.cross_history(state,z)
            outs.append(state)
            loads.append(mask.mean((0,1,2,3))/active*nc)
            routed_loads.append(mask[...,c.always_on:].mean((0,1,2,3))/(active-c.always_on)*nc)
            imps.append(routed_prob.mean((0,1,2,3))*nc)
            task_loads.append(mask.mean((0,3))/active)
        zf=torch.cat(outs,2);ct=len(c.target_indices)
        if self.cov_proj is not None:
            if future_cov is None or tuple(future_cov.shape)!=(B,c.horizon,c.future_cov_dim): raise ValueError('known future covariates required with shape [B,H,F]')
            zf=zf+self.cov_proj(future_cov)[:,:,None,:]
        elif future_cov is not None and future_cov.numel(): raise ValueError('model was not configured for future covariates')
        if c.state_mode=='recurrent':
            prev=torch.zeros(B*ct,D,device=x.device,dtype=x.dtype); steps=[]
            for h in range(c.horizon):
                prev=self.transition(zf[:,h].reshape(B*ct,D),prev);steps.append(prev.reshape(B,ct,D))
            zf=torch.stack(steps,1)
        elif c.future_attention:
            prefix=mask=None
            if self.segment_prompt is not None:
                # each step sees all future tokens and only the prompts of its own segment (TimeMosaic-style control)
                seg=torch.arange(c.horizon,device=x.device)//c.group_size;owner=torch.arange(G*c.prompt_len,device=x.device)//c.prompt_len
                mask=torch.cat((owner[None,:]!=seg[:,None],torch.zeros(c.horizon,c.horizon,dtype=torch.bool,device=x.device)),1);prefix=self.segment_prompt
            zf=self.future_mixer(zf.permute(0,2,1,3).reshape(B*ct,c.horizon,D),attn_mask=mask,prefix=prefix).reshape(B,ct,c.horizon,D).permute(0,2,1,3)
        proposal=None
        if self.rollout is not None:
            # multi-step latent rollout: the one-shot states drive a step-by-step transition from the history state
            proposal=zf;zf=self.rollout(target_history,proposal,self.horizon_emb.weight)
        zero=zf.new_zeros(())
        routing={}
        if c.moe_site=='encoder':
            load=sum(loads)/ct;routed_load=sum(routed_loads)/ct;importance=sum(imps)/ct
            balance=(c.experts-c.always_on)*(routed_load.detach()*importance).sum()
            routing={'routed_load':routed_load,'routed_importance':importance,'task_load':torch.cat(task_loads,dim=1),'routing_signature':torch.cat(signatures,dim=2),
                     'router_z':sum(zs)/len(zs),'router_entropy':sum(entropies)/len(entropies)}
            quantiles=self.quantile_decode(zf)
        elif c.moe_site=='decoder':
            gi=torch.arange(c.horizon,device=x.device)//c.group_size
            quantiles,info=self.head(zf,torch.cat(queries,2)[:,gi])
            mask,prob,active=info['mask'],info['probs'],info['active']
            load=mask.mean((0,1,2))/active;routed_load=mask[...,c.always_on:].mean((0,1,2))/(active-c.always_on);importance=info['routed_prob'].mean((0,1,2))
            balance=(c.experts-c.always_on)*(routed_load.detach()*importance).sum()
            count=torch.zeros(G,device=x.device).index_add_(0,gi,torch.ones_like(gi,dtype=torch.float))
            task_load=torch.zeros(G,ct,c.experts,device=x.device).index_add_(0,gi,mask.mean(0))/count[:,None,None]/active
            signature=torch.zeros(B,G,ct,c.experts,device=x.device).index_add_(1,gi,prob)/count[None,:,None,None]
            routing={'routed_load':routed_load,'routed_importance':importance,'task_load':task_load,'routing_signature':signature,
                     'router_z':torch.logsumexp(info['logits'],-1).square().mean(),'router_entropy':-(prob*prob.clamp_min(1e-12).log()).sum(-1).mean(),
                     'router_logits':info['clean_logits'],'router_mask':mask,'head_center':info['center']}
        else:
            load=zf.new_zeros(c.experts);balance=zero
            quantiles=self.quantile_decode(zf)
        if c.local_norm:
            qloc=loc.index_select(2,self.target_ids).unsqueeze(-1);qscale=scale.index_select(2,self.target_ids).unsqueeze(-1)
            quantiles=quantiles*qscale+qloc
        extra={'proposal':proposal} if proposal is not None else {}
        return {'quantiles':quantiles,'future':zf,'balance':balance,'load':load,**routing,**pattern_aux,**extra}
    def future_target(self,x,y):
        c=self.cfg;hist=x.index_select(2,self.target_ids);full=torch.cat((hist[:,-(c.patch-1):] if c.patch>1 else hist[:,:0],y),1)
        patches=full.unfold(1,c.patch,1)
        z=self.patch_proj(patches)+self.channel_emb(self.target_ids)[None,None,:,:]
        if c.distribution_features: z=z+self.distribution_encoder(patches)
        z=z+self.local(z)
        if c.reference_mode=="causal":
            B,H,Ct,D=z.shape;mask=torch.ones(H,H,device=z.device,dtype=torch.bool).triu(1)
            z=self.temporal(z.permute(0,2,1,3).reshape(B*Ct,H,D),attn_mask=mask).reshape(B,Ct,H,D).permute(0,2,1,3)
        return self.reference_norm(z)
    def oracle_diagnostics(self,x,y,out):
        """Gate versus oracle on realised targets (decoder experts), as sums over (window, step, target) tokens.

        In the window-local scale: mixture = pinball of the routed mixture, best_selected = best single expert
        among the A selected ones, best_overall = best single expert among all K (the oracle), hit = the oracle
        expert is among the selected ones.  mixture - best_overall is the realised counterpart of the gating
        error G (it can be negative, because a mixture can beat every single expert).
        It also returns expert_loss_sum (per expert, for R_k), weighted (sum of sum_k w_k l_k with the gate weights of the
        forward pass) and jensen_violations (tokens where the mixture loss exceeds the weighted expert loss; 0 up
        to rounding, by convexity of the pinball loss), the realised counterparts of the risk bound R <= min_k R_k - Gamma + E[G].
        """
        c=self.cfg
        if c.local_norm:
            loc=x.mean(dim=1,keepdim=True);scale=torch.sqrt(x.var(dim=1,keepdim=True,unbiased=False)+1e-5).clamp_min(c.local_scale_floor)
            tloc=loc.index_select(2,self.target_ids);tscale=scale.index_select(2,self.target_ids)
            yn=(y-tloc)/tscale;qn=(out['quantiles']-tloc.unsqueeze(-1))/tscale.unsqueeze(-1)
        else:yn,qn=y,out['quantiles']
        tau=self.taus.to(y)
        expert_q=self.head.expert_quantiles(out['future'],out['head_center'])
        _,expert_loss=oracle_route_targets(expert_q,yn,tau)
        diff=yn.unsqueeze(-1)-qn;mixture=torch.maximum(tau*diff,(tau-1)*diff).mean(-1)
        mask=out['router_mask']>0;best=expert_loss.argmin(-1,keepdim=True)
        K=expert_loss.size(-1)
        # risk decomposition: gate weights (top-A renormalized softmax, as in the forward pass)
        w=out['router_logits'].softmax(-1)*mask.float();w=w/w.sum(-1,keepdim=True).clamp_min(1e-12)
        weighted=(w*expert_loss).sum(-1)
        shapes=expert_q-out['head_center'].unsqueeze(-2);st=expert_shape_stats(shapes,mask)
        div={'pair_rel':float(st['pair_rel'].sum()),'shape_cos':float(st['shape_cos'].sum()),'selected_rel':float(st['selected_rel'].sum()),
             'selected_tokens':float(st['selected_rel'].numel()),'rbf_similarity':float(diversity_penalty(shapes,.5))*float(mixture.numel()),
             'expert_shape_sum':shapes.reshape(-1,K,shapes.size(-1)).sum(0).cpu(),'expert_width_sum':st['width'].sum(0).cpu(),
             'mixture_width':float((qn[...,-1]-qn[...,0]).sum())}
        return {**div,'tokens':float(mixture.numel()),'hit':float(mask.gather(-1,best).float().sum()),'mixture':float(mixture.sum()),
                'best_counts':torch.bincount(best.flatten(),minlength=K).cpu(),'selected_counts':mask.reshape(-1,K).sum(0).cpu(),
                'best_selected':float(expert_loss.masked_fill(~mask,float('inf')).min(-1).values.sum()),'best_overall':float(expert_loss.min(-1).values.sum()),
                'expert_loss_sum':expert_loss.reshape(-1,K).double().sum(0).cpu(),'weighted':float(weighted.sum()),
                'jensen_violations':float((mixture>weighted+1e-6).sum())}
    def losses(self,x,y,out,state_weight=.1,recon_weight=.1,var_weight=.01,cov_weight=.01,balance_weight=.01,change_weight=0.,pattern_weight=.01,kl_weight=.001,cosine_weight=.05,dist_weight=.05,diffusion_weight=.05,aux_enabled=True,router_z_weight=0.,rollout_weight=0.,oracle_route_weight=0.,oracle_route_temp=.5,diversity_weight=0.,diversity_bandwidth=.5,wta_weight=0.,wta_epsilon=.05):
        """Training objective.

        Paper objective: quantile loss + future-state supervision (alignment, cosine, reconstruction)
        + variance/covariance regularization + load balance, plus the residual-mixture and distribution
        auxiliaries.  The terms in the last block have zero weight in the paper configuration and are
        enabled only by the corresponding command-line options.
        """
        if self.cfg.local_norm:
            loc=x.mean(dim=1,keepdim=True).detach();scale=torch.sqrt(x.var(dim=1,keepdim=True,unbiased=False)+1e-5).clamp_min(self.cfg.local_scale_floor).detach()
            xn=(x-loc)/scale; yn=(y-loc.index_select(2,self.target_ids))/scale.index_select(2,self.target_ids)
        else: xn,yn=x,y
        tau=self.taus.to(y);zero=y.new_zeros(())
        pinball=pinball_loss(y,out['quantiles'],tau)
        target=self.future_target(xn,yn)
        fs=future_state_losses(out['future'],target,self.reconstruct(target).squeeze(-1),yn,multi_step=y.size(1)>1)
        state,cosine,recon,change=fs['state'],fs['cosine'],fs['recon'],fs['change']
        variance,covariance=representation_regularization(target,out['future'],self.cfg.dim)
        pattern_recon=out.get('pattern_recon',zero); pattern_kl=out.get('pattern_kl',zero)
        if aux_enabled and dist_weight:
            dist_loss,dist_consistency=self.distribution_aux(out['future'],yn)
        else:dist_loss=dist_consistency=zero
        diffusion_loss=self.diffusion_aux(out['future'],yn) if aux_enabled and diffusion_weight else zero
        router_z=out.get('router_z',zero)
        # optional objectives (zero weight in the paper configuration)
        rollout=self.rollout.overshoot(target,out['proposal'],self.horizon_emb.weight,self.cfg.rollout_steps) if self.rollout is not None and rollout_weight else zero
        oracle=oracle_hit=zero
        if oracle_route_weight and self.cfg.moe_site=='decoder' and self.cfg.routing not in ('dense','uniform'):
            a0=self.cfg.always_on
            with torch.no_grad():expert_q=self.head.expert_quantiles(out['future'],out['head_center'])
            oracle,oracle_hit=oracle_route_loss(out['router_logits'][...,a0:],out['router_mask'][...,a0:],expert_q[...,a0:,:],yn,tau,oracle_route_temp)
        diversity=zero
        if diversity_weight and self.cfg.moe_site=='decoder':
            diversity=diversity_penalty(self.head.expert_shapes(out['future'].detach()),diversity_bandwidth)
        wta=wta_winners=zero
        if wta_weight and self.cfg.moe_site=='decoder':
            shapes=self.head.expert_shapes(out['future'].detach());expert_q=out['head_center'].detach().unsqueeze(-2)+shapes
            if self.cfg.local_norm:
                tl=loc.index_select(2,self.target_ids).unsqueeze(-1).unsqueeze(-1);ts=scale.index_select(2,self.target_ids).unsqueeze(-1).unsqueeze(-1)
                expert_q=expert_q*ts+tl
            wta,winner=relaxed_wta_loss(expert_q,y,tau,wta_epsilon)
            wta_winners=(torch.bincount(winner.flatten(),minlength=self.cfg.experts)>0).float().sum().detach()
        total=pinball+state_weight*state+cosine_weight*cosine+recon_weight*recon+var_weight*variance+cov_weight*covariance+balance_weight*out['balance']+change_weight*change+pattern_weight*pattern_recon+kl_weight*pattern_kl+dist_weight*dist_loss+diffusion_weight*diffusion_loss+router_z_weight*router_z+rollout_weight*rollout+oracle_route_weight*oracle+diversity_weight*diversity+wta_weight*wta
        routed=out.get('routed_load')
        diag={'router_z':router_z.detach(),'router_entropy':out.get('router_entropy',zero).detach(),
              'load_cv':(routed.std(unbiased=False)/routed.mean().clamp_min(1e-9)).detach() if routed is not None and routed.numel()>1 else zero,
              'load_max':routed.max().detach() if routed is not None else zero}
        return {'total':total,'pinball':pinball,'state':state,'cosine':cosine,'recon':recon,'variance':variance,'covariance':covariance,'balance':out['balance'],'change':change,'pattern_recon':pattern_recon,'pattern_kl':pattern_kl,'distribution':dist_loss,'distribution_consistency':dist_consistency,'diffusion':diffusion_loss,'rollout':rollout,'oracle_route':oracle,'oracle_hit':oracle_hit,'diversity':diversity,'wta':wta,'wta_distinct_winners':wta_winners,**diag}
