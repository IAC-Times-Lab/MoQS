"""CSV formats and explicit future-covariate availability."""
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import torch

WORLDTS=('NP','PJM','BE','FR','DE','Energy','Sdwpfm1','Sdwpfm2','Sdwpfh1','Sdwpfh2','Colbun','Rapel')
def read_csv(path, fmt='wide', time_column='date'):
    df=pd.read_csv(path)
    if fmt=='dag':
        if 'cols' not in df: raise ValueError('DAG long-format CSV requires cols column')
        value_columns=[c for c in df.columns if c not in (time_column,'cols')]
        if len(value_columns)!=1: raise ValueError('DAG long format requires exactly one value column besides date and cols')
        value=value_columns[0]; names=list(df['cols'].drop_duplicates())
        parts=[]; ref=None
        for name in names:
            g=df[df['cols']==name].reset_index(drop=True)
            if time_column in g:
                timestamps=pd.to_datetime(g[time_column],errors='raise')
                if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing: raise ValueError('DAG timestamps must be strictly increasing in each series')
                if ref is None: ref=timestamps
                elif not timestamps.equals(ref): raise ValueError('DAG variables must have identical timestamps')
            if parts and len(g)!=len(parts[0]): raise ValueError('DAG variables must have equal length')
            parts.append(g[value].rename(str(name)))
        df=pd.concat(parts,axis=1)
        if ref is not None: df.insert(0,time_column,ref)
    if time_column in df:
        ts=pd.to_datetime(df[time_column],errors='raise')
        if ts.duplicated().any() or not ts.is_monotonic_increasing: raise ValueError('timestamps must be strictly increasing')
    return df

class Windows(Dataset):
    def __init__(self,a,start,end,L,H,stride,targets,future_ids=()):
        self.a=a;self.L=L;self.H=H;self.targets=targets;self.future_ids=list(future_ids)
        self.origins=list(range(max(L,start),end-H+1,stride))
        if not self.origins:raise ValueError(f'No valid windows in [{start},{end})')
    def __len__(self):return len(self.origins)
    def __getitem__(self,i):
        t=self.origins[i]
        return (torch.from_numpy(self.a[t-self.L:t].copy()),torch.from_numpy(self.a[t:t+self.H,self.targets].copy()),torch.from_numpy(self.a[t:t+self.H,self.future_ids].copy()))

class ExplicitWindows(Windows):
    """Windows at given forecast origins (GluonTS rolling test dates, short-term protocol).

    origin t: input rows [t-L, t), target rows [t, t+H)."""
    def __init__(self,a,origins,L,H,targets,future_ids=()):
        self.a=a;self.L=L;self.H=H;self.targets=targets;self.future_ids=list(future_ids)
        self.origins=sorted(int(t) for t in origins)
        if not self.origins:raise ValueError('no forecast origins given')
        bad=[t for t in self.origins if t<L or t+H>len(a)]
        if bad:raise ValueError(f'origins {bad[:5]} need L={L} rows before and H={H} rows after (series length {len(a)})')

