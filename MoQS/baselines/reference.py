"""Protocol-matched baselines, distinct from official model reproductions."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from moqs.model import AttnBlock
from moqs.modules.research_layers import FutureQuantileDecoder
from moqs.modules.pattern_mixture import HistoricalPatternMixture


class Baseline(nn.Module):
    def __init__(self,cfg,kind):
        super().__init__()
        if kind not in ('linear','patch_transformer','pattern_fusion'):
            raise ValueError('unknown baseline')
        self.cfg,self.kind=cfg,kind
        d=cfg.dim; n=1+(cfg.context-cfg.patch)//cfg.stride
        self.patch=nn.Linear(cfg.patch,d)
        self.pos=nn.Parameter(torch.randn(1,n,d)*.02)
        self.var=nn.Embedding(cfg.channels,d)
        self.history=AttnBlock(d,cfg.heads,cfg.dropout)
        self.query=nn.Embedding(cfg.horizon,d)
        self.cross=nn.MultiheadAttention(d,cfg.heads,dropout=cfg.dropout,batch_first=True)
        self.head=FutureQuantileDecoder(d,cfg.quantiles,cfg.heads,cfg.dropout,cfg.quantile_head)
        self.linear=nn.Linear(cfg.context,cfg.horizon*d)
        self.cov=nn.Linear(cfg.future_cov_dim,d) if cfg.future_cov_dim else None
        self.pattern=HistoricalPatternMixture(d,cfg.mixture_components,cfg.drift_window,cfg.mixture_em_steps,cfg.heads,cfg.dropout) if kind=='pattern_fusion' else None
        self.register_buffer('taus',torch.tensor(cfg.quantiles))
        self.register_buffer('target_ids',torch.tensor(cfg.target_indices,dtype=torch.long))

    def forward(self,x,future_cov=None):
        c=self.cfg; B,L,C=x.shape
        if (L,C)!=(c.context,c.channels): raise ValueError('unexpected history shape')
        if c.local_norm:
            loc=x.mean(1,keepdim=True).detach();scale=(x.var(1,keepdim=True,unbiased=False)+1e-5).sqrt().clamp_min(c.local_scale_floor).detach();xn=(x-loc)/scale
        else:loc=scale=None;xn=x
        target=xn.index_select(2,self.target_ids);ct=target.size(2);aux={}
        if self.kind=='linear':
            state=self.linear(target.transpose(1,2)).reshape(B,ct,c.horizon,c.dim).permute(0,2,1,3)
        else:
            p=xn.unfold(1,c.patch,c.stride);N=p.shape[1]
            z=self.patch(p)+self.var.weight[None,None,:,:]+self.pos[:,:,None,:]
            if self.pattern is not None:z,aux=self.pattern(xn,z,c.patch,c.stride)
            z=z.index_select(2,self.target_ids).permute(0,2,1,3).reshape(B*ct,N,c.dim)
            z=self.history(z)
            query=self.query.weight.unsqueeze(0).expand(B*ct,-1,-1)
            state=self.cross(query,z,z,need_weights=False)[0].reshape(B,ct,c.horizon,c.dim).permute(0,2,1,3)
        if self.cov is not None:
            if future_cov is None or tuple(future_cov.shape)!=(B,c.horizon,c.future_cov_dim):raise ValueError('future covariates required')
            state=state+self.cov(future_cov)[:,:,None,:]
        elif future_cov is not None and future_cov.numel():raise ValueError('unexpected future covariates')
        q=self.head(state)
        if c.local_norm:q=q*scale.index_select(2,self.target_ids).unsqueeze(-1)+loc.index_select(2,self.target_ids).unsqueeze(-1)
        return {'quantiles':q,'future':state,'load':x.new_zeros(c.experts),'balance':x.new_zeros(()),**aux}

    def losses(self,x,y,out,pattern_weight=.01,kl_weight=.001,**unused):
        diff=y.unsqueeze(-1)-out['quantiles'];tau=self.taus.to(y)
        pin=torch.maximum(tau*diff,(tau-1)*diff).mean()
        pr=out.get('pattern_recon',pin.new_zeros(()));kl=out.get('pattern_kl',pin.new_zeros(()))
        return {'total':pin+pattern_weight*pr+kl_weight*kl,'pinball':pin,'pattern_recon':pr,'pattern_kl':kl}
