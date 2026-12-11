"""Forecast queries retrieve history memory before temporal state evolution."""
from torch import nn

class FutureHistoryCrossAttention(nn.Module):
    def __init__(self,dim,heads,dropout=.1):
        super().__init__()
        self.query_norm=nn.LayerNorm(dim)
        self.memory_norm=nn.LayerNorm(dim)
        self.cross=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.ff_norm=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*dim,dim))
        self.drop=nn.Dropout(dropout)
    def forward(self,query,memory):
        # query [B,H,Ct,D], memory [B,T,D]. Targets are processed in chunks.
        b,h,c,d=query.shape;t=memory.size(1)
        q=query.permute(0,2,1,3).reshape(b*c,h,d)
        mem=memory[:,None,:,:].expand(b,c,t,d).reshape(b*c,t,d)
        qn=self.query_norm(q);mn=self.memory_norm(mem)
        q=q+self.drop(self.cross(qn,mn,mn,need_weights=False)[0])
        q=q+self.drop(self.ff(self.ff_norm(q)))
        return q.reshape(b,c,h,d).permute(0,2,1,3)
