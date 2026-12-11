"""Learned local-to-global context for each observed variable."""
import torch
from torch import nn
from torch.nn import functional as F


class MultiScaleContext(nn.Module):
    """Parallel depthwise convolutions with data-dependent per-token scale mixing."""
    def __init__(self, dim, kernels=(3, 5, 9), dropout=.1):
        super().__init__()
        kernels=tuple(int(k) for k in kernels)
        if not kernels or any(k < 1 or k % 2 == 0 for k in kernels):
            raise ValueError('temporal kernels must be positive odd numbers')
        self.kernels=kernels
        self.norm=nn.LayerNorm(dim)
        self.filters=nn.ModuleList([nn.Conv1d(dim,dim,k,padding=k//2,groups=dim) for k in kernels])
        self.selector=nn.Linear(dim,len(kernels))
        self.out=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*dim,dim))
        self.drop=nn.Dropout(dropout)

    def forward(self, x):
        # [batch, patch, variable, dim] -> temporal convolution per variable.
        b,n,c,d=x.shape
        normalized=self.norm(x).permute(0,2,3,1).reshape(b*c,d,n)
        scale_features=torch.stack([conv(normalized) for conv in self.filters],dim=-1)
        weights=self.selector(self.norm(x)).softmax(-1).permute(0,2,1,3).reshape(b*c,1,n,-1)
        mixed=(scale_features*weights).sum(-1).reshape(b,c,d,n).permute(0,3,1,2)
        return x+self.drop(self.out(mixed))
