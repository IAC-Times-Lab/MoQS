"""Historical pattern decomposition, per-window GMM, VAE and feature fusion.

An implementable adaptation inspired by QuantileFormer, not author reproduction.
The GMM has M components, independent of the K routed neural experts.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class HistoricalPatternMixture(nn.Module):
    def __init__(self, dim, components=4, drift_window=9, em_steps=5, heads=4, dropout=.1, variational=True):
        super().__init__()
        self.variational=bool(variational)
        if components < 1 or drift_window < 1 or drift_window % 2 != 1 or em_steps < 1:
            raise ValueError('components and em_steps must be positive; drift_window must be positive and odd')
        self.components, self.window, self.em_steps = components, drift_window, em_steps
        self.drift_proj = nn.Linear(3, dim)
        self.component_proj = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.stats_encoder = nn.Sequential(nn.Linear(3 * components, dim), nn.GELU(), nn.Linear(dim, 2 * dim))
        self.stats_decoder = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3 * components))
        self.fusion = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(dim)

    def decompose(self, x):
        # Centered windows use observed history only. No future forecast is used.
        xt=x.transpose(1,2)
        half=self.window//2
        padded=F.pad(xt, (half,half), mode='replicate')
        drift=padded.unfold(-1,self.window,1).median(dim=-1).values
        return drift.transpose(1,2), (xt-drift).transpose(1,2)

    @torch.no_grad()
    def fit_gmm(self, residual):
        # Independent Gaussian EM for each observed window and variable.
        x=residual.transpose(1,2).float(); B,C,L=x.shape; M=self.components
        ordered=x.sort(-1).values
        ids=((torch.arange(M,device=x.device,dtype=torch.float32)+.5)*L/M).long().clamp(max=L-1)
        mean=ordered.index_select(-1,ids)
        var=x.var(-1,unbiased=False,keepdim=True).clamp_min(1e-4).expand(B,C,M).clone()
        mix=torch.full_like(mean,1./M)
        for _ in range(self.em_steps):
            logp=-.5*((x.unsqueeze(-1)-mean.unsqueeze(-2)).square()/var.unsqueeze(-2)+var.unsqueeze(-2).log()+math.log(2*math.pi))+mix.clamp_min(1e-8).log().unsqueeze(-2)
            resp=logp.softmax(-1); nk=resp.sum(-2).clamp_min(1e-6)
            mix=(nk/nk.sum(-1,keepdim=True)).clamp_min(1e-8)
            mean=(resp*x.unsqueeze(-1)).sum(-2)/nk
            var=(resp*(x.unsqueeze(-1)-mean.unsqueeze(-2)).square()).sum(-2)/nk
            var=var.clamp_min(1e-4)
        return torch.cat((mix,mean,var.sqrt()),-1).to(residual.dtype)

    def forward(self, x, tokens, patch, stride):
        drift,residual=self.decompose(x)
        # A single patch representation includes level, local slope and dispersion.
        p=drift.unfold(1,patch,stride)
        rp=residual.unfold(1,patch,stride)
        drift_token=self.drift_proj(torch.stack((p.mean(-1), p[...,-1]-p[...,0], rp.std(-1,unbiased=False)),dim=-1))
        stats=self.fit_gmm(residual)
        if self.variational:
            mu,logvar=self.stats_encoder(stats).chunk(2,-1);logvar=logvar.clamp(-8,8)
            sample=mu+torch.randn_like(mu)*torch.exp(.5*logvar) if self.training else mu
            recon=self.stats_decoder(sample)
            kl=(-.5*(1+logvar-mu.square()-logvar.exp())).mean()
            reconstruction=F.smooth_l1_loss(recon,stats.detach())
        else:
            # Core configuration: the M component tokens alone form the memory.
            sample=None
            kl=reconstruction=tokens.new_zeros(())
        B,N,C,D=tokens.shape
        # Cross-attention over individual mixture components plus the variational latent.
        query=(tokens+drift_token).permute(0,2,1,3).reshape(B*C,N,D)
        M=self.components
        component_stats=torch.stack((stats[...,:M],stats[...,M:2*M],stats[...,2*M:]),-1)
        components=self.component_proj(component_stats)
        if sample is None:
            memory=components.reshape(B*C,M,D)
        else:
            memory=torch.cat((components,sample.unsqueeze(-2)),-2).reshape(B*C,M+1,D)
        fused=self.fusion(query,memory,memory,need_weights=False)[0]
        fused=self.norm(query+fused).reshape(B,C,N,D).permute(0,2,1,3)
        return fused, {'pattern_kl':kl,'pattern_recon':reconstruction,'gmm_stats':stats}
