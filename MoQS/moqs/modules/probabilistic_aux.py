"""Distribution and patch denoising auxiliaries for the future latent state.

These are independently implemented adaptations, not official baselines.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def _categorical_branch(dim,bins):
    return nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,bins))


class InterleavedDistributionAux(nn.Module):
    """Two interleaved discrete supports with cross-resolution consistency."""
    def __init__(self,dim,bins=21,scale=4.,coarse=4):
        super().__init__()
        if bins<3 or scale<=0 or coarse<1:raise ValueError('invalid distribution configuration')
        self.bins=bins;self.scale=scale;self.coarse=coarse
        self.branch_a=_categorical_branch(dim,bins);self.branch_b=_categorical_branch(dim,bins)
        self.coarse_a=_categorical_branch(dim,bins);self.coarse_b=_categorical_branch(dim,bins)
        delta=2.0/bins
        self.register_buffer('support_a',torch.linspace(-1+delta/2,1-delta/2,bins))
        self.register_buffer('support_b',torch.linspace(-1+delta,1,bins))

    def _pair(self,state,target,branch_a,branch_b):
        a=branch_a(state);b=branch_b(state)
        ia=(target[...,None]-self.support_a).abs().argmin(-1)
        ib=(target[...,None]-self.support_b).abs().argmin(-1)
        ca=F.cross_entropy(a.reshape(-1,self.bins),ia.reshape(-1))
        cb=F.cross_entropy(b.reshape(-1,self.bins),ib.reshape(-1))
        ma=(a.softmax(-1)*self.support_a).sum(-1)
        mb=(b.softmax(-1)*self.support_b).sum(-1)
        return (ca+cb)/2,F.smooth_l1_loss(ma,mb),(ma+mb)/2

    def forward(self,state,target):
        b,h,c,d=state.shape;v=torch.tanh(target/self.scale)
        fine_ce,fine_cons,fine_mean=self._pair(state,v,self.branch_a,self.branch_b)
        block=self.coarse;pad=(-h)%block;j=(h+pad)//block
        mask=state.new_ones(1,h,1,1)
        if pad:
            state=F.pad(state,(0,0,0,0,0,pad));v=F.pad(v,(0,0,0,pad));fine_mean=F.pad(fine_mean,(0,0,0,pad));mask=F.pad(mask,(0,0,0,0,0,pad))
        weights=mask.reshape(1,j,block,1,1);denom=weights.sum(2).clamp_min(1)
        cs=(state.reshape(b,j,block,c,d)*weights).sum(2)/denom
        cv=(v.reshape(b,j,block,c)*weights.squeeze(-1)).sum(2)/denom.squeeze(-1)
        fm=(fine_mean.reshape(b,j,block,c)*weights.squeeze(-1)).sum(2)/denom.squeeze(-1)
        coarse_ce,coarse_cons,cm=self._pair(cs,cv,self.coarse_a,self.coarse_b)
        cross_scale=F.smooth_l1_loss(fm,cm)
        consistency=(fine_cons+coarse_cons+cross_scale)/3
        return (fine_ce+coarse_ce)/2+consistency,consistency


class AdaptiveDenoiseBlock(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.norm=nn.LayerNorm(dim,elementwise_affine=False)
        self.condition=nn.Sequential(nn.SiLU(),nn.Linear(dim,3*dim))
        self.ff=nn.Sequential(nn.Linear(dim,2*dim),nn.SiLU(),nn.Linear(2*dim,dim))
    def forward(self,x,condition):
        shift,scale,gate=self.condition(condition).chunk(3,-1)
        return x+torch.sigmoid(gate)*self.ff(self.norm(x)*(1+scale)+shift)


class NeighborDenoisingAux(nn.Module):
    """Conditional patch-noise loss with adjacent noisy patches as context."""
    def __init__(self,dim,steps=50,patch_size=4,depth=2):
        super().__init__()
        if steps<2 or patch_size<1 or depth<1:raise ValueError('invalid denoising configuration')
        self.steps=steps;self.patch_size=patch_size
        beta=torch.linspace(1e-4,.02,steps)
        self.register_buffer('alpha_bar',torch.cumprod(1-beta,dim=0))
        self.time=nn.Sequential(nn.Linear(3,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.noisy_proj=nn.Linear(3*patch_size,dim)
        self.condition_proj=nn.Linear(dim,dim)
        self.blocks=nn.ModuleList([AdaptiveDenoiseBlock(dim) for _ in range(depth)])
        self.out=nn.Linear(dim,patch_size)

    def forward(self,state,target):
        b,h,c,d=state.shape;p=self.patch_size;pad=(-h)%p;j=(h+pad)//p
        values=target.permute(0,2,1)
        latent=state.permute(0,2,1,3)
        mask=target.new_ones(1,1,h)
        if pad:
            values=F.pad(values,(0,pad));latent=F.pad(latent,(0,0,0,pad));mask=F.pad(mask,(0,pad))
        m=mask.reshape(1,1,j,p)
        values=values.reshape(b,c,j,p)
        latent=latent.reshape(b,c,j,p,d)
        latent=(latent*m[...,None]).sum(-2)/m.sum(-1,keepdim=True).clamp_min(1)
        t=torch.randint(self.steps,(b,),device=state.device)
        alpha=self.alpha_bar[t].to(target).view(b,1,1,1)
        noise=torch.randn_like(values)*m
        noisy=(alpha.sqrt()*values+(1-alpha).sqrt()*noise)*m
        left=torch.cat((noisy[:,:,:1],noisy[:,:,:-1]),dim=2)
        right=torch.cat((noisy[:,:,1:],noisy[:,:,-1:]),dim=2)
        emb=self.noisy_proj(torch.cat((left,noisy,right),-1))
        u=t.to(target.dtype)/max(1,self.steps-1)
        time=self.time(torch.stack((u,torch.sin(math.pi*u),torch.cos(math.pi*u)),-1))[:,None,None,:]
        condition=self.condition_proj(latent)+time
        for block in self.blocks:emb=block(emb,condition)
        predicted=self.out(emb)
        return (((predicted-noise)*m).square().sum()/(m.sum()*b*c).clamp_min(1))
