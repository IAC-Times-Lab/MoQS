"""Time-aligned channel-group interactions for a numerical history encoder."""
import torch
from torch import nn


def overlapping_groups(channels, width, stride):
    if channels < 1 or width < 1 or stride < 1 or stride > width:
        raise ValueError('require channels, width, stride > 0 and stride <= width')
    w=min(channels,width)
    starts=list(range(0,channels-w+1,stride))
    if not starts or starts[-1] != channels-w:
        starts.append(channels-w)
    return [tuple(range(start,start+w)) for start in starts]


class ChannelGroupBlock(nn.Module):
    """Local channel attention plus gated interaction among group summaries.

    Grouping follows column order. This is a proposed adaptation of the grouped
    communication idea, not a reproduction of TimeCAP's masking or pretraining.
    """
    def __init__(self, channels, dim, heads, width=4, stride=2, dropout=.1):
        super().__init__()
        self.groups=overlapping_groups(channels,width,stride)
        self.channels=channels
        self.router_token=nn.Parameter(torch.randn(1,1,dim)*.02)
        self.intra_norm=nn.LayerNorm(dim)
        self.intra=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.meta_norm=nn.LayerNorm(dim)
        self.meta=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.inject_gate=nn.Linear(2*dim,dim)
        self.ff_norm=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*dim,dim))
        self.drop=nn.Dropout(dropout)
        counts=torch.zeros(channels)
        for group in self.groups:
            counts[list(group)]+=1
        self.register_buffer('counts',counts)

    def forward(self,x):
        if x.ndim!=4 or x.shape[2]!=self.channels:
            raise ValueError('expected [batch, patch, channels, dim]')
        b,n,c,d=x.shape
        local=[];summaries=[]
        for group in self.groups:
            ids=torch.as_tensor(group,device=x.device,dtype=torch.long)
            item=x.index_select(2,ids).reshape(b*n,len(group),d)
            router=self.router_token.expand(b*n,-1,-1)+item.mean(1,keepdim=True)
            item=torch.cat((item,router),dim=1)
            z=self.intra_norm(item)
            item=item+self.drop(self.intra(z,z,z,need_weights=False)[0])
            local.append(item[:,:-1].reshape(b,n,len(group),d))
            summaries.append(item[:,-1].reshape(b,n,d))
        meta=torch.stack(summaries,dim=2)
        groups=len(self.groups)
        flat=self.meta_norm(meta).reshape(b*n,groups,d)
        mixed=self.meta(flat,flat,flat,need_weights=False)[0].reshape(b,n,groups,d)
        meta=meta+self.drop(mixed)
        out=torch.zeros_like(x)
        for i,(group,item) in enumerate(zip(self.groups,local)):
            ids=torch.as_tensor(group,device=x.device,dtype=torch.long)
            context=meta[:,:,i,None,:].expand_as(item)
            gate=torch.sigmoid(self.inject_gate(torch.cat((item,context),-1)))
            combined=item+gate*context
            out=out.index_add(2,ids,combined)
        out=out/self.counts.to(x)[None,None,:,None]
        return out+self.drop(self.ff(self.ff_norm(out)))
